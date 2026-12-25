//! How a DNG's (or another TIFF's) image is cut into tiles or strips, and reading them all.

use crate::bits::packed;
use crate::codecs::{inflate, jpeg, tiles, vc5};
use crate::develop::demosaic::Cfa;
use crate::geometry;
use crate::tiff::tags::*;
use crate::tiff::{Ifd, Tiff};
use crate::{Error, Result};
use rayon::prelude::*;

pub(crate) const ROWS_PER_STRIP: u16 = 278;
pub(crate) const TILE_LENGTH: u16 = 323;
pub(crate) const LOSSY_JPEG: u32 = 34892;
/// DNG 1.7's JPEG XL.
pub(crate) const JPEG_XL: u32 = 52546;
pub(crate) const DEFLATE: u32 = 8;

/// How the main image is cut up: tiles, or strips as full-width tiles.
pub(crate) struct Layout {
    pub tile_w: usize,
    pub tile_h: usize,
    pub across: usize,
    /// Rows of the image.
    pub height: usize,
    pub offsets: Vec<f64>,
    pub counts: Vec<f64>,
}

impl Layout {
    /// The layout, refusing tiles of over `max_pixels` before anything is allocated for them.
    pub(crate) fn of(
        tiff: &Tiff,
        raw: &Ifd,
        width: usize,
        height: usize,
        max_pixels: usize,
    ) -> Result<Self> {
        let (tile_w, tile_h, offsets, counts) = match tiff.get(raw, TILE_OFFSETS)? {
            Some(offsets) => (
                tiff.uint(raw, TILE_WIDTH)? as usize,
                tiff.uint(raw, TILE_LENGTH)? as usize,
                offsets,
                tiff.need(raw, TILE_BYTE_COUNTS)?,
            ),
            None => {
                let rows = tiff.uint_or(raw, ROWS_PER_STRIP, u32::MAX)? as usize;
                (
                    width,
                    rows.min(height),
                    tiff.need(raw, STRIP_OFFSETS)?,
                    tiff.need(raw, STRIP_BYTE_COUNTS)?,
                )
            }
        };
        if tile_w == 0 || tile_h == 0 {
            return Err("DNG has a zero tile size".into());
        }
        if tile_w
            .checked_mul(tile_h)
            .is_none_or(|pixels| pixels > max_pixels)
        {
            return Err(Error::TooLarge("DNG tile is too large".into()));
        }
        let across = width.div_ceil(tile_w);
        let down = height.div_ceil(tile_h);
        if offsets.len() < across * down || counts.len() < across * down {
            return Err("DNG lists fewer tiles than its size needs".into());
        }
        Ok(Self {
            tile_w,
            tile_h,
            across,
            height,
            offsets,
            counts,
        })
    }

    /// Tile `t`'s position, and the rows and samples per row of it inside the image.
    fn place(
        &self,
        t: usize,
        width: usize,
        height: usize,
        cpp: usize,
    ) -> (usize, usize, usize, usize) {
        let (x0, y0) = (t % self.across * self.tile_w, t / self.across * self.tile_h);
        let rows = self.tile_h.min(height - y0);
        let cols = self.tile_w.min(width - x0) * cpp;
        (x0, y0, rows, cols)
    }

    /// Give `decode` each tile's number and its place in `data`, an image of rows of tiles
    /// `cpp` samples to a pixel: the part of every row that it covers. They run on every core;
    /// the first tile (in order) that fails gives the error.
    pub(crate) fn each_tile(
        &self,
        data: &mut [u16],
        cpp: usize,
        decode: impl Fn(usize, &mut [&mut [u16]], &mut jpeg::Scratch) -> Result<()> + Sync,
    ) -> Result<()> {
        let width = data.len() / self.height.max(1);
        let bands: Vec<Vec<Vec<&mut [u16]>>> = data
            .par_chunks_mut((self.tile_h * width).max(1))
            .map(|band| {
                let mut tiles: Vec<_> = (0..self.across)
                    .map(|_| Vec::with_capacity(self.tile_h))
                    .collect();
                for row in band.chunks_mut(width) {
                    for (tile, part) in tiles.iter_mut().zip(row.chunks_mut(self.tile_w * cpp)) {
                        tile.push(part);
                    }
                }
                tiles
            })
            .collect();
        let tiles: Vec<_> = bands.into_iter().flatten().collect();
        tiles
            .into_par_iter()
            .enumerate()
            .map_init(jpeg::Scratch::default, |scratch, (t, mut lines)| {
                decode(t, &mut lines, scratch)
            })
            .collect::<Vec<_>>()
            .into_iter()
            .collect()
    }
}

/// A JPEG XL tile of up to `w` x `h` pixels of `cpp` samples: the integers its samples code,
/// `w * cpp` to a row. Its own size is checked before anything is decoded.
pub(crate) fn jpeg_xl(tile: &[u8], w: usize, h: usize, cpp: usize) -> Result<Vec<u16>> {
    use jxl_oxide::{AllocTracker, JxlImage, image::BitDepth};
    let failed = |e: Box<dyn std::error::Error + Send + Sync>| {
        format!("DNG JPEG XL tile does not decode: {e}")
    };
    // A few bytes can declare a frame of gigabytes: room for sixteen 32-bit copies of the
    // tile's samples, and 64 MiB for what does not grow with them.
    let samples = w.saturating_mul(h).saturating_mul(cpp);
    let limit = samples.saturating_mul(64).saturating_add(1 << 26);
    let image = JxlImage::builder()
        .alloc_tracker(AllocTracker::with_limit(limit))
        .read(tile)
        .map_err(failed)?;
    let (tw, th) = (image.width() as usize, image.height() as usize);
    if tw != w || th > h || image.pixel_format().channels() != cpp {
        return Err(format!("DNG JPEG XL tile of {tw}x{th} does not fit its {w}x{h} place").into());
    }
    let BitDepth::IntegerSample { bits_per_sample } = image.image_header().metadata.bit_depth
    else {
        return Err(Error::Unsupported(
            "DNG JPEG XL tile of float samples is not supported".into(),
        ));
    };
    let pixels = image.render_frame(0).map_err(failed)?.image_all_channels();
    if pixels.channels() != cpp {
        return Err(Error::Unsupported(
            "DNG JPEG XL tile has extra channels".into(),
        ));
    }
    let top = ((1u64 << bits_per_sample.min(16)) - 1) as f32;
    Ok(pixels
        .buf()
        .iter()
        .map(|&v| (v * top).round().clamp(0.0, 65535.0) as u16)
        .collect())
}

/// Decode every tile (or strip) into one interleaved buffer of stored sample values.
#[allow(clippy::too_many_arguments)]
pub(crate) fn read_tiles(
    tiff: &Tiff,
    layout: &Layout,
    width: usize,
    height: usize,
    cpp: usize,
    compression: u32,
    bits: u32,
    photometric: u32,
    dng_1_0: bool,
    // The predictor of floating-point samples, and what to multiply them by.
    float: Option<(u32, f32)>,
    cfa: Option<Cfa>,
) -> Result<Vec<u16>> {
    let total = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(cpp))
        .ok_or_else(|| Error::TooLarge("DNG is too large".into()))?;
    let row_len = layout.tile_w * cpp;
    let stored = |t: usize| -> Result<(usize, &[u8])> {
        let (start, len) = (layout.offsets[t] as usize, layout.counts[t] as usize);
        let tile = start
            .checked_add(len)
            .and_then(|end| tiff.bytes.get(start..end))
            .ok_or("DNG tile lies outside the file")?;
        Ok((start, tile))
    };
    if compression == LOSSLESS_JPEG {
        // A tile's lossless stream is its samples in row order, however the encoder split them
        // into JPEG rows and components. A last strip may hold only the rows left in the image.
        let expected = |rows: usize| row_len * rows..=row_len * layout.tile_h;
        if layout.across == 1 && layout.tile_w == width && height <= layout.tile_h {
            let mut data = jpeg::decode_lossless(stored(0)?.1, expected(height), dng_1_0)?;
            data.truncate(total);
            return Ok(data);
        }
        let mut data = vec![0u16; total];
        layout.each_tile(&mut data, cpp, |t, lines, scratch| {
            let tile = stored(t)?.1;
            jpeg::lossless_runs(tile, expected(lines.len()), dng_1_0, scratch, |at, run| {
                // To the end of the tile's row, then whole rows of it.
                let (y, x) = (at / row_len, at % row_len);
                let (first, rest) = run.split_at(run.len().min(row_len - x));
                let rows = std::iter::once((x, first)).chain(rest.chunks(row_len).map(|r| (0, r)));
                for ((x, row), line) in rows.zip(lines.iter_mut().skip(y)) {
                    let n = row.len().min(line.len().saturating_sub(x));
                    if n > 0 {
                        line[x..][..n].copy_from_slice(&row[..n]);
                    }
                }
            })
        })?;
        return Ok(data);
    }
    // A tile's samples, their row stride, and where they go: x, y, rows and columns.
    type Decoded = (Vec<u16>, usize, (usize, usize, usize, usize));
    let decode = |t: usize| -> Result<Decoded> {
        let (_, tile) = stored(t)?;
        let (x0, y0, rows, cols) = layout.place(t, width, height, cpp);
        let (samples, src_stride) = match compression {
            UNCOMPRESSED | DEFLATE if let Some((predictor, scale)) = float => {
                let floats = FloatTile {
                    deflated: compression == DEFLATE,
                    predictor,
                    scale,
                    bytes: bits as usize / 8,
                    cpp,
                    little: tiff.little,
                };
                (floats.decode(tile, row_len, rows)?, row_len)
            }
            LOSSY_JPEG if photometric == LINEAR_RAW && cpp == 3 && bits == 8 => {
                jpeg::decode_baseline(tile, layout.tile_w, layout.tile_h)?
            }
            JPEG_XL => (jpeg_xl(tile, layout.tile_w, layout.tile_h, cpp)?, row_len),
            vc5::COMPRESSION if cpp == 1 => {
                let red_first = match cfa.map(|c| [c.at(0, 0), c.at(0, 1), c.at(1, 0)]) {
                    Some([0, 1, 1]) => true,
                    Some([1, 2, 0]) => false,
                    _ => {
                        return Err(Error::Unsupported(
                            "VC-5 DNG is neither RGGB nor GBRG".into(),
                        ));
                    }
                };
                (
                    vc5::decode(tile, layout.tile_w, layout.tile_h, red_first)?,
                    row_len,
                )
            }
            c => {
                return Err(Error::Unsupported(format!(
                    "DNG compression {c} is not supported"
                )));
            }
        };
        Ok((samples, src_stride, (x0, y0, rows, cols)))
    };
    let plainly = compression == UNCOMPRESSED && float.is_none();
    if !plainly && layout.across == 1 && layout.tile_w == width && height <= layout.tile_h {
        // One tile, which is the image.
        let (mut samples, stride, _) = decode(0)?;
        if stride == width * cpp && samples.len() >= total {
            samples.truncate(total);
            return Ok(samples);
        }
        return Err("DNG tile decoded smaller than its declared size".into());
    }
    let mut data = vec![0u16; total];
    // A band of uncompressed tiles goes straight into its rows of `data`, each row by itself.
    let plain = |band: usize, out: &mut [u16]| -> Result<()> {
        let row_bytes = geometry::row_bytes(row_len, bits as usize)
            .ok_or_else(|| Error::TooLarge("DNG row is too long".into()))?;
        let short = "uncompressed DNG tile is shorter than its rows";
        let tiles = (band * layout.across..(band + 1) * layout.across)
            .map(|t| {
                let (start, tile) = stored(t)?;
                let (x0, _, rows, cols) = layout.place(t, width, height, cpp);
                let need = row_bytes.checked_mul(rows).ok_or(short)?;
                // A count short of the rows, with the rows still in the file after it, is a
                // miscounted strip (Hasselblad L2D-20c): read the rows.
                let tile = match tiff.bytes.get(start..start.saturating_add(need)) {
                    Some(whole) if tile.len() < need => whole,
                    _ => tile,
                };
                Ok((tile.get(..need).ok_or(short)?, x0 * cpp, cols))
            })
            .collect::<Result<Vec<_>>>()?;
        out.par_chunks_mut(width * cpp)
            .with_min_len(16)
            .enumerate()
            .try_for_each(|(y, line)| {
                tiles.iter().try_for_each(|&(tile, x, cols)| {
                    let row = &tile[y * row_bytes..][..row_bytes];
                    unpack_row(row, bits, tiff.little, &mut line[x..][..cols])
                })
            })
            .ok_or_else(|| short.into())
    };
    // Each band of tile rows owns its rows of `data`; its tiles decode in parallel too. The
    // first error in tile order is the one reported, as when tiles decoded one by one.
    let band_len = (layout.tile_h * width * cpp).max(1);
    data.par_chunks_mut(band_len)
        .enumerate()
        .map(|(band, out)| -> Result<()> {
            if plainly {
                return plain(band, out);
            }
            let tiles: Vec<_> = (band * layout.across..(band + 1) * layout.across)
                .into_par_iter()
                .map(decode)
                .collect();
            for tile in tiles {
                let (samples, src_stride, (x0, y0, rows, cols)) = tile?;
                let offset = ((y0 - band * layout.tile_h) * width + x0) * cpp;
                if !tiles::copy_rows(&samples, src_stride, out, offset, width * cpp, rows, cols) {
                    return Err("DNG tile decoded smaller than its declared size".into());
                }
            }
            Ok(())
        })
        .collect::<Vec<_>>()
        .into_iter()
        .collect::<Result<()>>()?;
    Ok(data)
}

/// How a tile of floating-point samples is stored.
pub(crate) struct FloatTile {
    pub(super) deflated: bool,
    /// 1, or one of [`FLOAT_PREDICTORS`].
    pub(super) predictor: u32,
    pub(super) scale: f32,
    /// 2, 3 or 4: half, DNG's 24-bit and single floats.
    pub(super) bytes: usize,
    /// Samples per pixel, the step of the differencing.
    pub(super) cpp: usize,
    pub(super) little: bool,
}

impl FloatTile {
    /// `rows` rows of `row_len` samples, rounded to whole stored units.
    pub(super) fn decode(&self, tile: &[u8], row_len: usize, rows: usize) -> Result<Vec<u16>> {
        let row_bytes = row_len * self.bytes;
        let need = row_bytes * rows;
        let inflated;
        let data = if self.deflated {
            inflated = inflate::zlib(tile, need)?;
            &inflated[..]
        } else {
            tile
        };
        if data.len() < need {
            return Err("floating-point DNG tile is shorter than its rows".into());
        }
        let mut out = Vec::with_capacity(row_len * rows);
        let mut row = vec![0u8; row_bytes];
        for stored in data[..need].chunks_exact(row_bytes) {
            row.copy_from_slice(stored);
            if let Some(k) = FLOAT_PREDICTORS.iter().position(|&p| p == self.predictor) {
                // Bytes were differenced along the row, then split into planes of each
                // sample's bytes, most significant plane first.
                let stride = self.cpp << k;
                for i in stride..row_bytes {
                    row[i] = row[i].wrapping_add(row[i - stride]);
                }
                out.extend((0..row_len).map(|j| {
                    let v =
                        (0..self.bytes).fold(0u32, |v, b| v << 8 | u32::from(row[b * row_len + j]));
                    self.to_u16(v)
                }));
            } else {
                out.extend(row.chunks_exact(self.bytes).map(|s| {
                    let v = if self.little {
                        s.iter().rev().fold(0u32, |v, &b| v << 8 | u32::from(b))
                    } else {
                        s.iter().fold(0u32, |v, &b| v << 8 | u32::from(b))
                    };
                    self.to_u16(v)
                }));
            }
        }
        Ok(out)
    }

    /// A stored float's bits as a sample: scaled, rounded, held to 0..=65535, NaN as 0.
    pub(super) fn to_u16(&self, v: u32) -> u16 {
        let f = match self.bytes {
            4 => f32::from_bits(v),
            // 1 sign bit, then 5 exponent and 10 mantissa bits, or 7 and 16.
            n => {
                let (e_bits, m_bits) = if n == 2 { (5, 10) } else { (7, 16) };
                let bias = (1 << (e_bits - 1)) - 1;
                let e = (v >> m_bits) & ((1 << e_bits) - 1);
                let m = (v & ((1 << m_bits) - 1)) as f32 / (1 << m_bits) as f32;
                let magnitude = match e {
                    0 => m * 2f32.powi(1 - bias),
                    e if e == (1 << e_bits) - 1 => f32::NAN,
                    e => (1.0 + m) * 2f32.powi(e as i32 - bias),
                };
                if v >> (e_bits + m_bits) & 1 == 1 {
                    -magnitude
                } else {
                    magnitude
                }
            }
        };
        (f * self.scale).round().clamp(0.0, 65535.0) as u16
    }
}

/// The first samples of an uncompressed row: bytes as they are, 16-bit words in the file's
/// byte order, and other depths bit-packed most significant first. `None` for a depth that
/// is not 1 to 16 bits.
pub(crate) fn unpack_row(row: &[u8], bits: u32, little: bool, out: &mut [u16]) -> Option<()> {
    let words = row.as_chunks::<2>().0;
    match bits {
        8 => out.iter_mut().zip(row).for_each(|(v, &b)| *v = b.into()),
        16 if little => out
            .iter_mut()
            .zip(words)
            .for_each(|(v, &b)| *v = u16::from_le_bytes(b)),
        16 => out
            .iter_mut()
            .zip(words)
            .for_each(|(v, &b)| *v = u16::from_be_bytes(b)),
        _ => return packed::unpack_row(row, bits, out).then_some(()),
    }
    Some(())
}
