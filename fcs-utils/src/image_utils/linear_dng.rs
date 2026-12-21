//! Linear (already demosaiced) DNGs that rawler 0.8 gets wrong: 8-bit lossless-JPEG tiles,
//! which it refuses ("ljpeg: sof.precision 8"), and lossy DNG (compression 34892,
//! baseline-JPEG tiles), whose brightest colours it decodes as green specks. Adobe's
//! reduced-size and lossy DNG exports are of these kinds.
//!
//! The tiles are decoded here and written back into a copy of the file uncompressed, so
//! rawler still reads the other tags, the colour and the levels itself. A linearization
//! table is applied here too: rawler dithers between table entries, and at a top entry near
//! 65535 the dither overflows 16 bits, so a saturated channel wraps to black and bright
//! yellow comes out as green specks. Every read and write is
//! bounds-checked: the file is untrusted input.

use super::huffman::{Bits, Huffman};
use super::{tiff_reads, tiles};

const LINEAR_RAW: u32 = 34892;
const LOSSLESS_JPEG: u32 = 7;
const LOSSY_JPEG: u32 = 34892;
const UNCOMPRESSED: u32 = 1;
/// Refuse absurd dimensions before allocating: the largest pixel-shift cameras are ~400 MP.
const MAX_PIXELS: usize = 600_000_000;

const NEW_SUBFILE_TYPE: u16 = 254;
const IMAGE_WIDTH: u16 = 256;
const IMAGE_LENGTH: u16 = 257;
const BITS_PER_SAMPLE: u16 = 258;
const COMPRESSION: u16 = 259;
const PHOTOMETRIC: u16 = 262;
const STRIP_OFFSETS: u16 = 273;
const SAMPLES_PER_PIXEL: u16 = 277;
const ROWS_PER_STRIP: u16 = 278;
const STRIP_BYTE_COUNTS: u16 = 279;
const TILE_WIDTH: u16 = 322;
const TILE_LENGTH: u16 = 323;
const TILE_OFFSETS: u16 = 324;
const TILE_BYTE_COUNTS: u16 = 325;
const SUB_IFDS: u16 = 330;
const LINEARIZATION_TABLE: u16 = 50712;
const WHITE_LEVEL: u16 = 50717;

/// `bytes` rewritten with uncompressed tiles if it is a DNG of the kind described above;
/// `Ok(None)` leaves it to rawler unchanged.
pub(super) fn uncompress(bytes: &[u8]) -> Result<Option<Vec<u8>>, String> {
    uncompress_within(bytes, MAX_PIXELS)
}

/// [`uncompress`], refusing images over `max_pixels`; the fuzz target sets a small limit.
pub(super) fn uncompress_within(
    bytes: &[u8],
    max_pixels: usize,
) -> Result<Option<Vec<u8>>, String> {
    let Some(tiff) = Tiff::new(bytes) else {
        return Ok(None);
    };
    let ifd0 = tiff.ifd(tiff.first_ifd)?;
    let Some(raw) = main_image(&tiff, &ifd0)? else {
        return Ok(None);
    };

    let compression = tiff.uint(&raw, COMPRESSION)?;
    let ours = tiff.uint(&raw, PHOTOMETRIC)? == LINEAR_RAW
        && tiff.uint(&raw, BITS_PER_SAMPLE)? == 8
        && (compression == LOSSY_JPEG || compression == LOSSLESS_JPEG);
    if !ours {
        return Ok(None);
    }

    let width = tiff.uint(&raw, IMAGE_WIDTH)? as usize;
    let height = tiff.uint(&raw, IMAGE_LENGTH)? as usize;
    let cpp = tiff.uint(&raw, SAMPLES_PER_PIXEL)? as usize;
    if cpp != 3 {
        return Err(format!(
            "linear DNG with {cpp} samples per pixel is not supported"
        ));
    }
    if width == 0 || height == 0 || width.saturating_mul(height) > max_pixels {
        return Err(format!("linear DNG has unsupported size {width}x{height}"));
    }

    let layout = Layout::of(&tiff, &raw, width, height, max_pixels)?;
    let mut data = read_tiles(&tiff, &layout, width, height, compression)?;

    let table = tiff.get(&raw, LINEARIZATION_TABLE)?.unwrap_or_default();
    let linearized = !table.is_empty();
    if let Some(&last) = table.last() {
        for v in &mut data {
            *v = table.get(*v as usize).copied().unwrap_or(last) as u16;
        }
    }
    let mut out = write_uncompressed(&tiff, &raw, &layout, width, height, &data, linearized)?;
    if linearized {
        // The samples now hold the table's 16-bit output, so the table must not be applied
        // again. Without a WhiteLevel tag, white is the table's top (as dcraw and the decoder
        // before rawler read it), not the 65535 rawler would assume from 16 bits, so the
        // table's entry becomes a WhiteLevel holding it.
        for i in 0..tiff.need(&raw, BITS_PER_SAMPLE)?.len() {
            tiff.put(&mut out, &raw, BITS_PER_SAMPLE, i, 16)?;
        }
        if raw.has(WHITE_LEVEL) {
            tiff.clear(&mut out, &raw, LINEARIZATION_TABLE)?;
        } else {
            let top = table.iter().copied().fold(0.0, f64::max) as u32;
            tiff.retag(&mut out, &raw, LINEARIZATION_TABLE, WHITE_LEVEL, top)?;
        }
    }
    Ok(Some(out))
}

/// The full-resolution image: IFD0 or one of its SubIFDs, whichever has NewSubFileType 0.
fn main_image(tiff: &Tiff, ifd0: &Ifd) -> Result<Option<Ifd>, String> {
    let is_main = |ifd: &Ifd| -> Result<bool, String> {
        let kind = tiff.get(ifd, NEW_SUBFILE_TYPE)?;
        Ok(kind.and_then(|v| v.first().copied()).unwrap_or(0.0) == 0.0)
    };
    if is_main(ifd0)? && ifd0.has(COMPRESSION) {
        return Ok(Some(ifd0.clone()));
    }
    for offset in tiff.get(ifd0, SUB_IFDS)?.unwrap_or_default() {
        let sub = tiff.ifd(offset as usize)?;
        if is_main(&sub)? && sub.has(COMPRESSION) {
            return Ok(Some(sub));
        }
    }
    Ok(None)
}

/// How the main image is cut up: tiles, or strips as full-width tiles.
struct Layout {
    tile_w: usize,
    tile_h: usize,
    across: usize,
    down: usize,
    offsets: Vec<f64>,
    counts: Vec<f64>,
    strips: bool,
}

impl Layout {
    /// The layout, refusing tiles of over `max_pixels` before anything is allocated for them.
    fn of(
        tiff: &Tiff,
        raw: &Ifd,
        width: usize,
        height: usize,
        max_pixels: usize,
    ) -> Result<Self, String> {
        let (tile_w, tile_h, offsets, counts, strips) = match tiff.get(raw, TILE_OFFSETS)? {
            Some(offsets) => (
                tiff.uint(raw, TILE_WIDTH)? as usize,
                tiff.uint(raw, TILE_LENGTH)? as usize,
                offsets,
                tiff.need(raw, TILE_BYTE_COUNTS)?,
                false,
            ),
            None => {
                let rows = tiff
                    .get(raw, ROWS_PER_STRIP)?
                    .and_then(|v| v.first().copied())
                    .map_or(height, |r| r as usize);
                (
                    width,
                    rows.min(height),
                    tiff.need(raw, STRIP_OFFSETS)?,
                    tiff.need(raw, STRIP_BYTE_COUNTS)?,
                    true,
                )
            }
        };
        if tile_w == 0 || tile_h == 0 {
            return Err("linear DNG has a zero tile size".into());
        }
        if tile_w
            .checked_mul(tile_h)
            .is_none_or(|pixels| pixels > max_pixels)
        {
            return Err("linear DNG tile is too large".into());
        }
        let across = width.div_ceil(tile_w);
        let down = height.div_ceil(tile_h);
        if offsets.len() < across * down || counts.len() < across * down {
            return Err("linear DNG lists fewer tiles than its size needs".into());
        }
        Ok(Self {
            tile_w,
            tile_h,
            across,
            down,
            offsets,
            counts,
            strips,
        })
    }

    /// Tile `t`'s position, and the rows and samples per row of it inside the image.
    fn place(&self, t: usize, width: usize, height: usize) -> (usize, usize, usize, usize) {
        let (x0, y0) = (t % self.across * self.tile_w, t / self.across * self.tile_h);
        let rows = self.tile_h.min(height - y0);
        let cols = self.tile_w.min(width - x0) * 3;
        (x0, y0, rows, cols)
    }
}

/// Decode every tile (or strip) into one interleaved RGB buffer of raw sample values.
fn read_tiles(
    tiff: &Tiff,
    layout: &Layout,
    width: usize,
    height: usize,
    compression: u32,
) -> Result<Vec<u16>, String> {
    let tile_samples = layout.tile_w * layout.tile_h * 3;
    let mut data = vec![0u16; width * height * 3];
    for t in 0..layout.across * layout.down {
        let (start, len) = (layout.offsets[t] as usize, layout.counts[t] as usize);
        let tile = start
            .checked_add(len)
            .and_then(|end| tiff.bytes.get(start..end))
            .ok_or("linear DNG tile lies outside the file")?;
        let (samples, row_len) = if compression == LOSSLESS_JPEG {
            // A tile's lossless stream is its samples in row order, however the encoder
            // split them into JPEG rows and components.
            let samples = decode_lossless_jpeg(tile, tile_samples)?;
            (samples, layout.tile_w * 3)
        } else {
            decode_baseline_jpeg(tile, layout.tile_w, layout.tile_h)?
        };

        let (x0, y0, rows, cols) = layout.place(t, width, height);
        let offset = (y0 * width + x0) * 3;
        if !tiles::copy_rows(&samples, row_len, &mut data, offset, width * 3, rows, cols) {
            return Err("linear DNG tile decoded smaller than its declared size".into());
        }
    }
    Ok(data)
}

fn decode_baseline_jpeg(
    tile: &[u8],
    tile_w: usize,
    tile_h: usize,
) -> Result<(Vec<u16>, usize), String> {
    let failed = |e: std::io::Error| format!("lossy DNG tile: {e}");
    let header = mozjpeg::Decompress::new_mem(tile).map_err(failed)?;
    // Decoding allocates the JPEG's own size, which a crafted file can make enormous.
    if header.width() > tile_w || header.height() > tile_h {
        return Err("lossy DNG tile is larger than its declared size".into());
    }
    let mut started = header.rgb().map_err(failed)?;
    let width = started.width();
    let pixels: Vec<u8> = started.read_scanlines().map_err(failed)?;
    started.finish().map_err(failed)?;
    Ok((pixels.into_iter().map(u16::from).collect(), width * 3))
}

/// A copy of the file with `data` appended as uncompressed tiles, 16-bit in the file's byte
/// order if `wide` and 8-bit otherwise, the tile offsets and byte counts pointed at them and
/// Compression set to none. Tiles are padded to full size;
/// strips stop at the image's last row, as TIFF readers expect.
fn write_uncompressed(
    tiff: &Tiff,
    raw: &Ifd,
    layout: &Layout,
    width: usize,
    height: usize,
    data: &[u16],
    wide: bool,
) -> Result<Vec<u8>, String> {
    let (offsets_tag, counts_tag) = if layout.strips {
        (STRIP_OFFSETS, STRIP_BYTE_COUNTS)
    } else {
        (TILE_OFFSETS, TILE_BYTE_COUNTS)
    };
    let row_len = layout.tile_w * 3 * if wide { 2 } else { 1 };
    let mut out = tiff.bytes.to_vec();
    for t in 0..layout.across * layout.down {
        let (x0, y0, rows, cols) = layout.place(t, width, height);
        let stored_rows = if layout.strips { rows } else { layout.tile_h };
        let start = out.len();
        for r in 0..stored_rows {
            let at = ((y0 + r) * width + x0) * 3;
            if r < rows {
                for &v in &data[at..at + cols] {
                    match (wide, tiff.little) {
                        (false, _) => out.push(v as u8),
                        (true, true) => out.extend(v.to_le_bytes()),
                        (true, false) => out.extend(v.to_be_bytes()),
                    }
                }
            }
            out.resize(start + (r + 1) * row_len, 0);
        }
        let len = out.len() - start;
        tiff.put(&mut out, raw, offsets_tag, t, start)?;
        tiff.put(&mut out, raw, counts_tag, t, len)?;
    }
    tiff.put(&mut out, raw, COMPRESSION, 0, UNCOMPRESSED as usize)?;
    Ok(out)
}

#[derive(Clone, Copy)]
struct Entry {
    tag: u16,
    kind: u16,
    count: usize,
    /// Offset of the entry's 4-byte value field.
    field: usize,
}

#[derive(Clone)]
struct Ifd(Vec<Entry>);

impl Ifd {
    fn find(&self, tag: u16) -> Option<Entry> {
        self.0.iter().copied().find(|e| e.tag == tag)
    }

    fn has(&self, tag: u16) -> bool {
        self.find(tag).is_some()
    }
}

struct Tiff<'a> {
    bytes: &'a [u8],
    little: bool,
    first_ifd: usize,
}

impl<'a> Tiff<'a> {
    fn new(bytes: &'a [u8]) -> Option<Self> {
        let little = match bytes.get(0..2)? {
            b"II" => true,
            b"MM" => false,
            _ => return None,
        };
        let mut tiff = Tiff {
            bytes,
            little,
            first_ifd: 0,
        };
        if tiff.u16_at(2)? != 42 {
            return None;
        }
        tiff.first_ifd = tiff.u32_at(4)? as usize;
        Some(tiff)
    }

    fn u16_at(&self, at: usize) -> Option<u16> {
        tiff_reads::word(self.bytes, at, 2, self.little).map(|v| v as u16)
    }

    fn u32_at(&self, at: usize) -> Option<u32> {
        tiff_reads::word(self.bytes, at, 4, self.little)
    }

    fn ifd(&self, at: usize) -> Result<Ifd, String> {
        let bad = || format!("DNG directory at {at} lies outside the file");
        let n = self.u16_at(at).ok_or_else(bad)? as usize;
        (0..n)
            .map(|i| {
                // Saturating: a directory near usize::MAX is refused by the reads, not wrapped.
                let e = at.saturating_add(2 + i * 12);
                Ok(Entry {
                    tag: self.u16_at(e).ok_or_else(bad)?,
                    kind: self.u16_at(e.saturating_add(2)).ok_or_else(bad)?,
                    count: self.u32_at(e.saturating_add(4)).ok_or_else(bad)? as usize,
                    field: e.saturating_add(8),
                })
            })
            .collect::<Result<_, _>>()
            .map(Ifd)
    }

    /// A numeric tag's values; `None` when the tag is absent. The verified `tiff_reads`
    /// does every read; this only reinterprets its words by the tag's type.
    fn get(&self, ifd: &Ifd, tag: u16) -> Result<Option<Vec<f64>>, String> {
        let Some(e) = ifd.find(tag) else {
            return Ok(None);
        };
        let bad = || format!("DNG tag {tag} lies outside the file");
        // Word width, and words per value: rationals and doubles are two 32-bit words.
        let (width, per_value) = match e.kind {
            1 | 2 | 6 | 7 => (1usize, 1usize),
            3 | 8 => (2, 1),
            4 | 9 | 11 => (4, 1),
            5 | 10 | 12 => (4, 2),
            k => return Err(format!("DNG tag {tag} has unknown type {k}")),
        };
        let n = e.count.checked_mul(per_value).ok_or_else(bad)?;
        let start = if n.checked_mul(width).ok_or_else(bad)? <= 4 {
            e.field
        } else {
            self.u32_at(e.field).ok_or_else(bad)? as usize
        };
        let w = tiff_reads::words(self.bytes, start, width, n, self.little).ok_or_else(bad)?;
        let pairs = w.as_chunks::<2>().0.iter();
        let values: Vec<f64> = match e.kind {
            1 | 2 | 3 | 4 | 7 => w.iter().map(|&v| f64::from(v)).collect(),
            6 => w.iter().map(|&v| f64::from(v as u8 as i8)).collect(),
            8 => w.iter().map(|&v| f64::from(v as u16 as i16)).collect(),
            9 => w.iter().map(|&v| f64::from(v as i32)).collect(),
            11 => w.iter().map(|&v| f64::from(f32::from_bits(v))).collect(),
            5 => pairs.map(|p| f64::from(p[0]) / f64::from(p[1])).collect(),
            10 => pairs
                .map(|p| f64::from(p[0] as i32) / f64::from(p[1] as i32))
                .collect(),
            _ => pairs
                .map(|p| {
                    // The first word holds the low half in little-endian files, the high in big.
                    let (low, high) = if self.little {
                        (p[0], p[1])
                    } else {
                        (p[1], p[0])
                    };
                    f64::from_bits(u64::from(high) << 32 | u64::from(low))
                })
                .collect(),
        };
        Ok(Some(values))
    }

    fn need(&self, ifd: &Ifd, tag: u16) -> Result<Vec<f64>, String> {
        self.get(ifd, tag)?
            .ok_or_else(|| format!("linear DNG lacks tag {tag}"))
    }

    fn uint(&self, ifd: &Ifd, tag: u16) -> Result<u32, String> {
        let v = self.need(ifd, tag)?;
        v.first()
            .map(|&x| x as u32)
            .ok_or_else(|| format!("DNG tag {tag} is empty"))
    }

    /// Set `tag`'s value count to zero in `out`, this file's rewritten copy, so it reads as empty.
    fn clear(&self, out: &mut [u8], ifd: &Ifd, tag: u16) -> Result<(), String> {
        let e = ifd
            .find(tag)
            .ok_or_else(|| format!("linear DNG lacks tag {tag}"))?;
        e.field
            .checked_sub(4)
            .and_then(|at| out.get_mut(at..at + 4))
            .ok_or_else(|| format!("DNG tag {tag} lies outside the file"))?
            .fill(0);
        Ok(())
    }

    /// Turn `tag`'s entry in `out`, this file's rewritten copy, into tag `to` with the one LONG
    /// `value`. rawler keys a directory's entries by tag, so their order does not matter.
    fn retag(
        &self,
        out: &mut [u8],
        ifd: &Ifd,
        tag: u16,
        to: u16,
        value: u32,
    ) -> Result<(), String> {
        let e = ifd
            .find(tag)
            .ok_or_else(|| format!("linear DNG lacks tag {tag}"))?;
        let (to, kind, count, value) = if self.little {
            (
                to.to_le_bytes(),
                4u16.to_le_bytes(),
                1u32.to_le_bytes(),
                value.to_le_bytes(),
            )
        } else {
            (
                to.to_be_bytes(),
                4u16.to_be_bytes(),
                1u32.to_be_bytes(),
                value.to_be_bytes(),
            )
        };
        let entry = e
            .field
            .checked_sub(8)
            .and_then(|at| out.get_mut(at..at + 12))
            .ok_or_else(|| format!("DNG tag {tag} lies outside the file"))?;
        entry[..2].copy_from_slice(&to);
        entry[2..4].copy_from_slice(&kind);
        entry[4..8].copy_from_slice(&count);
        entry[8..].copy_from_slice(&value);
        Ok(())
    }

    /// Overwrite value `index` of the integer tag `tag` in `out`, this file's rewritten copy,
    /// keeping the tag's type; a value its type cannot hold is an error.
    fn put(
        &self,
        out: &mut [u8],
        ifd: &Ifd,
        tag: u16,
        index: usize,
        value: usize,
    ) -> Result<(), String> {
        let e = ifd
            .find(tag)
            .ok_or_else(|| format!("linear DNG lacks tag {tag}"))?;
        let bad = || format!("DNG tag {tag} lies outside the file");
        let width = match e.kind {
            3 => 2,
            4 => 4,
            k => return Err(format!("DNG tag {tag} has type {k}, not SHORT or LONG")),
        };
        if index >= e.count {
            return Err(bad());
        }
        let start = if e.count.saturating_mul(width) <= 4 {
            e.field
        } else {
            self.u32_at(e.field).ok_or_else(bad)? as usize
        };
        let value = u32::try_from(value)
            .ok()
            .filter(|&v| width == 4 || v <= u32::from(u16::MAX))
            .ok_or_else(|| format!("DNG tag {tag} cannot hold {value}"))?;
        let word = if self.little {
            value.to_le_bytes()
        } else {
            value.to_be_bytes()
        };
        let word = match (width, self.little) {
            (4, _) => &word[..],
            (_, true) => &word[..2],
            _ => &word[2..],
        };
        start
            .checked_add(index * width)
            .and_then(|at| out.get_mut(at..at + width))
            .ok_or_else(bad)?
            .copy_from_slice(word);
        Ok(())
    }
}

/// Decode one lossless (SOF3) Huffman JPEG into its samples in stream order: rows of
/// interleaved components. Any precision from 2 to 16 bits; sampling must be 1x1 and the
/// whole image one interleaved scan, as DNG requires. Errors unless it holds exactly
/// `expected` samples.
fn decode_lossless_jpeg(data: &[u8], expected: usize) -> Result<Vec<u16>, String> {
    // Every sample costs at least a one-bit Huffman code. Without this a crafted tile could
    // claim billions of samples, and failing to allocate them aborts instead of erroring.
    if expected / 8 > data.len() {
        return Err("lossless JPEG claims more samples than its data can hold".into());
    }
    let short = || "lossless JPEG is truncated".to_string();
    if data.get(0..2) != Some(&[0xFF, 0xD8][..]) {
        return Err("lossless JPEG lacks its start marker".into());
    }
    let mut tables: [Option<Huffman>; 4] = Default::default();
    let mut frame: Option<(u8, usize, usize, usize)> = None; // precision, height, width, components
    let mut pos = 2;
    loop {
        while data.get(pos) == Some(&0xFF) && data.get(pos + 1) == Some(&0xFF) {
            pos += 1; // fill bytes
        }
        if data.get(pos) != Some(&0xFF) {
            return Err("lossless JPEG marker expected".into());
        }
        let marker = *data.get(pos + 1).ok_or_else(short)?;
        let len = data
            .get(pos + 2..pos + 4)
            .map(|b| usize::from(u16::from_be_bytes([b[0], b[1]])))
            .ok_or_else(short)?;
        let seg = data.get(pos + 4..pos + 2 + len.max(2)).ok_or_else(short)?;
        pos += 2 + len;
        match marker {
            0xC4 => {
                let mut s = seg;
                while let [class_id, rest @ ..] = s {
                    let counts: [u8; 16] = rest.get(..16).ok_or_else(short)?.try_into().unwrap();
                    let n: usize = counts.iter().map(|&c| usize::from(c)).sum();
                    let symbols = rest.get(16..16 + n).ok_or_else(short)?;
                    if class_id >> 4 == 0 {
                        let slot = tables
                            .get_mut(usize::from(class_id & 15))
                            .ok_or("lossless JPEG table id out of range")?;
                        *slot = Some(
                            Huffman::new(&counts, symbols)
                                .ok_or("lossless JPEG Huffman table is invalid")?,
                        );
                    }
                    s = &rest[16 + n..];
                }
            }
            0xC3 => {
                let &[precision, h1, h0, w1, w0, n, ref comps @ ..] = seg else {
                    return Err(short());
                };
                let n = usize::from(n);
                if !(2..=16).contains(&precision) || !(1..=4).contains(&n) {
                    return Err("lossless JPEG frame header is invalid".into());
                }
                if comps.len() < n * 3 || comps.chunks(3).take(n).any(|c| c[1] != 0x11) {
                    return Err("lossless JPEG with subsampled components is not supported".into());
                }
                let (h, w) = (u16::from_be_bytes([h1, h0]), u16::from_be_bytes([w1, w0]));
                frame = Some((precision, usize::from(h), usize::from(w), n));
            }
            0xC0..=0xCF if marker != 0xC8 && marker != 0xCC => {
                return Err(format!("JPEG frame type {marker:#X} is not lossless"));
            }
            0xDD if seg.get(..2) != Some(&[0, 0][..]) => {
                // shortcut: no restart-interval support; add it if a real DNG needs it.
                return Err("lossless JPEG restart intervals are not supported".into());
            }
            0xDA => {
                let (precision, height, width, n) =
                    frame.ok_or("lossless JPEG scan before its frame header")?;
                if seg.first() != Some(&(n as u8)) || seg.len() < 1 + 2 * n + 3 {
                    return Err("lossless JPEG must be a single interleaved scan".into());
                }
                let comp_tables = (0..n)
                    .map(|c| {
                        tables
                            .get(usize::from(seg[2 + 2 * c] >> 4))
                            .and_then(Option::as_ref)
                            .ok_or("lossless JPEG scan names a missing table")
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let predictor = seg[1 + 2 * n];
                let point_transform = u32::from(seg[3 + 2 * n] & 15);
                if !(1..=7).contains(&predictor) || point_transform >= u32::from(precision) {
                    return Err("lossless JPEG scan header is invalid".into());
                }
                if width * height * n != expected {
                    return Err(format!(
                        "lossless JPEG holds {} samples where {expected} were expected",
                        width * height * n
                    ));
                }
                let initial = 1u16 << (u32::from(precision) - point_transform - 1);
                return decode_scan(
                    &mut Bits::new(&data[pos.min(data.len())..]),
                    &comp_tables,
                    width,
                    expected,
                    predictor,
                    initial,
                    point_transform,
                );
            }
            0xD9 => return Err("lossless JPEG has no scan".into()),
            _ => {} // APPn, COM, DQT and the like
        }
    }
}

fn decode_scan(
    bits: &mut Bits,
    tables: &[&Huffman],
    width: usize,
    total: usize,
    predictor: u8,
    initial: u16,
    point_transform: u32,
) -> Result<Vec<u16>, String> {
    let n = tables.len();
    let stride = width * n;
    let mut out = vec![0u16; total];
    // A row's differences are decoded first, then its samples rebuilt by the verified
    // `reconstruct_row`; the categories below keep every difference in (-32768, 32768].
    let mut diffs = vec![0i32; stride];
    for row in 0..total / stride {
        for (k, slot) in diffs.iter_mut().enumerate() {
            *slot = decode_difference(tables[k % n], bits)?;
        }
        tiles::reconstruct_row(&mut out, row, stride, n, predictor, initial, &diffs);
    }
    if point_transform > 0 {
        out.iter_mut().for_each(|v| *v <<= point_transform);
    }
    Ok(out)
}

/// One Huffman-coded difference, as T.81 Annex H codes it.
fn decode_difference(table: &Huffman, bits: &mut Bits) -> Result<i32, String> {
    let symbol = table
        .decode_symbol(bits)
        .ok_or("lossless JPEG holds an invalid Huffman code")?;
    Ok(match symbol {
        0 => 0,
        16 => 32768,
        s @ 1..=15 => {
            let v = bits.take(u32::from(s)) as i32;
            if v < 1 << (s - 1) {
                v - (1 << s) + 1
            } else {
                v
            }
        }
        s => return Err(format!("lossless JPEG difference category {s} is invalid")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A lossless-JPEG encoder written straight from T.81, independent of the decoder:
    /// every difference category gets a 5-bit code equal to its number.
    fn encode(
        samples: &[u16],
        width: usize,
        comps: usize,
        precision: u8,
        predictor: u8,
    ) -> Vec<u8> {
        let height = samples.len() / (width * comps);
        let mut out = vec![0xFF, 0xD8];
        let mut segment = |marker: u8, body: &[u8]| {
            out.extend([0xFF, marker]);
            out.extend(((body.len() + 2) as u16).to_be_bytes());
            out.extend(body);
        };
        let mut dht = vec![0x00, 0, 0, 0, 0, 17];
        dht.extend([0; 11]);
        dht.extend(0..=16u8);
        segment(0xC4, &dht);
        let mut sof = vec![precision];
        sof.extend((height as u16).to_be_bytes());
        sof.extend((width as u16).to_be_bytes());
        sof.push(comps as u8);
        (0..comps).for_each(|c| sof.extend([c as u8 + 1, 0x11, 0]));
        segment(0xC3, &sof);
        let mut sos = vec![comps as u8];
        (0..comps).for_each(|c| sos.extend([c as u8 + 1, 0x00]));
        sos.extend([predictor, 0, 0]);
        segment(0xDA, &sos);

        let mut w = Writer::default();
        let px =
            |row: usize, col: usize, c: usize| i32::from(samples[(row * width + col) * comps + c]);
        for row in 0..height {
            for col in 0..width {
                for c in 0..comps {
                    let predicted = if row == 0 && col == 0 {
                        1 << (precision - 1)
                    } else if row == 0 {
                        px(row, col - 1, c)
                    } else if col == 0 {
                        px(row - 1, col, c)
                    } else {
                        let (a, b, d) = (
                            px(row, col - 1, c),
                            px(row - 1, col, c),
                            px(row - 1, col - 1, c),
                        );
                        match predictor {
                            1 => a,
                            2 => b,
                            3 => d,
                            4 => a + b - d,
                            5 => a + (b - d).div_euclid(2),
                            6 => b + (a - d).div_euclid(2),
                            _ => (a + b) / 2,
                        }
                    };
                    // Differences are taken modulo 2^16, into (-32768, 32768].
                    let mut diff = (px(row, col, c) - predicted).rem_euclid(65536);
                    if diff > 32768 {
                        diff -= 65536;
                    }
                    let category = 32 - diff.unsigned_abs().leading_zeros();
                    w.put(category, 5);
                    if (1..16).contains(&category) {
                        let extra = if diff > 0 {
                            diff
                        } else {
                            diff + (1 << category) - 1
                        };
                        w.put(extra as u32, category);
                    }
                }
            }
        }
        if w.nbits > 0 {
            w.put((1 << (8 - w.nbits)) - 1, 8 - w.nbits);
        }
        let bytes = w.bytes;
        out.extend(bytes);
        out.extend([0xFF, 0xD9]);
        out
    }

    #[derive(Default)]
    struct Writer {
        acc: u64,
        nbits: u32,
        bytes: Vec<u8>,
    }

    impl Writer {
        fn put(&mut self, value: u32, n: u32) {
            self.acc = (self.acc << n) | u64::from(value);
            self.nbits += n;
            while self.nbits >= 8 {
                self.nbits -= 8;
                let byte = (self.acc >> self.nbits) as u8;
                self.bytes.push(byte);
                if byte == 0xFF {
                    self.bytes.push(0); // byte stuffing
                }
            }
        }
    }

    fn pseudo_random(len: usize, max: u16) -> Vec<u16> {
        let mut state = 0x2545_F491_u32;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 16) % (u32::from(max) + 1)) as u16
            })
            .collect()
    }

    #[test]
    fn lossless_jpeg_round_trips_every_predictor() {
        for predictor in 1..=7 {
            for (comps, precision) in [(3, 8), (1, 12), (2, 16)] {
                let (width, height) = (7, 5);
                let max = ((1u32 << precision) - 1) as u16;
                let mut samples = pseudo_random(width * height * comps, max);
                samples[0] = max; // extremes stress the difference categories
                samples[1] = 0;
                let encoded = encode(&samples, width, comps, precision, predictor);
                let decoded = decode_lossless_jpeg(&encoded, samples.len())
                    .unwrap_or_else(|e| panic!("predictor {predictor}, {comps}x{precision}: {e}"));
                assert_eq!(
                    decoded, samples,
                    "predictor {predictor}, {comps}x{precision}"
                );
            }
        }
    }

    #[test]
    fn malformed_lossless_jpeg_errors_instead_of_panicking() {
        let samples = pseudo_random(4 * 3 * 3, 255);
        let encoded = encode(&samples, 4, 3, 8, 1);
        assert!(decode_lossless_jpeg(&encoded, samples.len() + 1).is_err());
        // Every cut inside the headers must fail; past them it is truncated entropy data,
        // which decodes to garbage but must still not panic.
        let scan = encoded.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap() + 2 + 12;
        for cut in 0..encoded.len() {
            let result = decode_lossless_jpeg(&encoded[..cut], samples.len());
            if cut < scan {
                assert!(result.is_err(), "cut {cut}");
            }
        }
    }

    #[test]
    fn non_tiff_bytes_are_left_to_rawler() {
        assert!(matches!(uncompress(b"not a tiff at all"), Ok(None)));
    }

    const DNG_VERSION: u16 = 50706;

    /// A little-endian linear DNG of `width` x `height` RGB pixels in `tile` x `tile` 8-bit
    /// lossless-JPEG tiles, sample (x, y, c) holding `(y * width + x) * 3 + c`; `with_table`
    /// adds a linearization table that doubles every value, and `white_level` a WhiteLevel
    /// tag. With `strips`, the tiles are full-width strips of `tile` rows instead.
    fn tiny_dng(
        width: usize,
        height: usize,
        tile: usize,
        with_table: bool,
        strips: bool,
        white_level: Option<u32>,
    ) -> Vec<u8> {
        let tile_w = if strips { width } else { tile };
        let mut tiles = Vec::new();
        for ty in 0..height.div_ceil(tile) {
            for tx in 0..width.div_ceil(tile_w) {
                let mut samples = vec![0u16; tile_w * tile * 3];
                for (i, s) in samples.iter_mut().enumerate() {
                    let (x, y, c) = (
                        tx * tile_w + i / 3 % tile_w,
                        ty * tile + i / 3 / tile_w,
                        i % 3,
                    );
                    if x < width && y < height {
                        *s = ((y * width + x) * 3 + c) as u16;
                    }
                }
                tiles.push(encode(&samples, tile_w, 3, 8, 1));
            }
        }

        let entries =
            12 + usize::from(with_table) + usize::from(white_level.is_some()) - usize::from(strips);
        let offsets_at = 8 + 2 + 12 * entries + 4;
        let counts_at = offsets_at + 4 * tiles.len();
        let table_at = counts_at + 4 * tiles.len();
        let mut data_at = table_at + 512;
        let tile_at: Vec<u32> = tiles
            .iter()
            .map(|t| {
                data_at += t.len();
                (data_at - t.len()) as u32
            })
            .collect();

        let n = tiles.len() as u32;
        // One LONG fits in the entry itself, so a single tile's offset and length sit there.
        let (offsets, counts) = if n == 1 {
            (tile_at[0], tiles[0].len() as u32)
        } else {
            (offsets_at as u32, counts_at as u32)
        };
        // (tag, type, count, value or offset), in ascending tag order as TIFF requires.
        let mut fields = vec![
            (NEW_SUBFILE_TYPE, 4u16, 1u32, 0u32),
            (IMAGE_WIDTH, 4, 1, width as u32),
            (IMAGE_LENGTH, 4, 1, height as u32),
            (BITS_PER_SAMPLE, 3, 1, 8),
            (COMPRESSION, 3, 1, LOSSLESS_JPEG),
            (PHOTOMETRIC, 3, 1, LINEAR_RAW),
            (SAMPLES_PER_PIXEL, 3, 1, 3),
            (DNG_VERSION, 1, 4, u32::from_le_bytes([1, 4, 0, 0])),
        ];
        if strips {
            fields.extend([
                (STRIP_OFFSETS, 4, n, offsets),
                (ROWS_PER_STRIP, 4, 1, tile as u32),
                (STRIP_BYTE_COUNTS, 4, n, counts),
            ]);
        } else {
            fields.extend([
                (TILE_WIDTH, 4, 1, tile as u32),
                (TILE_LENGTH, 4, 1, tile as u32),
                (TILE_OFFSETS, 4, n, offsets),
                (TILE_BYTE_COUNTS, 4, n, counts),
            ]);
        }
        if with_table {
            fields.push((LINEARIZATION_TABLE, 3, 256, table_at as u32));
        }
        if let Some(white) = white_level {
            fields.push((WHITE_LEVEL, 4, 1, white));
        }
        fields.sort_by_key(|f| f.0);
        assert_eq!(fields.len(), entries);

        let mut out = b"II*\0\x08\0\0\0".to_vec();
        out.extend((entries as u16).to_le_bytes());
        for (tag, kind, count, value) in fields {
            out.extend(tag.to_le_bytes());
            out.extend(kind.to_le_bytes());
            out.extend(count.to_le_bytes());
            out.extend(value.to_le_bytes());
        }
        out.extend([0; 4]); // no next IFD
        out.extend(tile_at.iter().flat_map(|at| at.to_le_bytes()));
        out.extend(tiles.iter().flat_map(|t| (t.len() as u32).to_le_bytes()));
        out.extend((0..256u16).flat_map(|v| (v * 2).to_le_bytes()));
        tiles.iter().for_each(|t| out.extend(t));
        out
    }

    /// rawler's reading of a rewritten file: its size, samples per pixel, samples and the
    /// first channel's white level.
    fn rawler_reads(bytes: &[u8]) -> (usize, usize, usize, Vec<u16>, u32) {
        let source = rawler::rawsource::RawSource::new_from_slice(bytes);
        let raw = rawler::decode(&source, &rawler::decoders::RawDecodeParams::default())
            .expect("rawler reads the rewritten DNG");
        let rawler::RawImageData::Integer(data) = raw.data else {
            panic!("integer samples expected");
        };
        (raw.width, raw.height, raw.cpp, data, raw.whitelevel.0[0])
    }

    #[test]
    fn tiles_and_strips_are_stitched_clipped_and_handed_to_rawler() {
        // 5x3 in 2x2 tiles: a 3x2 grid whose last column and row are clipped. As strips,
        // two of two rows, the second cut short by the image's last row.
        let (width, height) = (5, 3);
        let stored: Vec<u16> = (0..width * height * 3).map(|v| v as u16).collect();
        for strips in [false, true] {
            for with_table in [false, true] {
                let mut bytes = tiny_dng(width, height, 2, with_table, strips, None);
                let rewritten = uncompress(&bytes)
                    .unwrap()
                    .expect("a linear DNG this rewrite takes");
                let (w, h, cpp, data, white) = rawler_reads(&rewritten);
                assert_eq!((w, h, cpp), (width, height, 3));
                // The table is applied exactly, as 16-bit samples, and not again by rawler.
                let expected: Vec<u16> = if with_table {
                    stored.iter().map(|v| v * 2).collect()
                } else {
                    stored.clone()
                };
                assert_eq!(data, expected, "strips {strips}, with_table {with_table}");
                // White is the table's top without a WhiteLevel tag, else 8 bits' maximum.
                assert_eq!(white, if with_table { 510 } else { 255 });

                // A tile cut short of its declared length is an error, not a panic.
                bytes.truncate(bytes.len() - 20);
                assert!(uncompress(&bytes).is_err());
            }
        }
    }

    #[test]
    fn a_white_level_tag_survives_the_rewrite() {
        // With its own WhiteLevel the table is only emptied, and that level stays.
        let rewritten = uncompress(&tiny_dng(5, 3, 2, true, false, Some(400)))
            .unwrap()
            .expect("a linear DNG this rewrite takes");
        let (.., data, white) = rawler_reads(&rewritten);
        assert_eq!((data[1], white), (2, 400), "table applied once, level kept");
    }

    /// `tiny_dng`'s 5x3 RGB in 2x2 lossless tiles with value `index` of `tag` set to `value`.
    fn tiny_dng_with(tag: u16, index: usize, value: usize) -> Vec<u8> {
        let mut bytes = tiny_dng(5, 3, 2, false, false, None);
        let tiff = Tiff::new(&bytes).unwrap();
        let ifd = tiff.ifd(tiff.first_ifd).unwrap();
        let mut out = bytes.clone();
        tiff.put(&mut out, &ifd, tag, index, value).unwrap();
        bytes.copy_from_slice(&out);
        bytes
    }

    #[test]
    fn only_8_bit_jpeg_compressed_linear_dngs_are_rewritten() {
        // A colour-filter DNG, a 16-bit one, and an uncompressed one are rawler's to read.
        for (tag, value) in [
            (PHOTOMETRIC, 32803),
            (BITS_PER_SAMPLE, 16),
            (COMPRESSION, 1),
        ] {
            let bytes = tiny_dng_with(tag, 0, value);
            assert!(
                matches!(uncompress(&bytes), Ok(None)),
                "tag {tag} = {value} must be left to rawler"
            );
        }
    }

    #[test]
    fn a_zero_tile_side_is_refused() {
        for tag in [TILE_WIDTH, TILE_LENGTH] {
            let err = uncompress(&tiny_dng_with(tag, 0, 0)).unwrap_err();
            assert!(err.contains("zero tile size"), "{tag}: {err}");
        }
    }

    #[test]
    fn a_tile_of_exactly_the_pixel_limit_is_taken() {
        // Strips of three rows make one 5x3 tile: 15 pixels, at a limit of 15 and over 14.
        let bytes = tiny_dng(5, 3, 3, false, true, None);
        assert!(matches!(uncompress_within(&bytes, 15), Ok(Some(_))));
        let err = uncompress_within(&tiny_dng(7, 3, 3, false, true, None), 15).unwrap_err();
        assert!(err.contains("unsupported size"), "{err}");
        // A 3x3 tile (9 pixels) over a limit of 8, the image itself (5x1) under it.
        let err = uncompress_within(&tiny_dng(5, 1, 3, false, false, None), 8).unwrap_err();
        assert!(err.contains("tile is too large"), "{err}");
    }

    #[test]
    fn fewer_tile_offsets_or_byte_counts_than_the_grid_are_refused() {
        // 5x3 in 2x2 tiles is a 3x2 grid of six. Listing five of either is an error, not an
        // out-of-bounds read.
        for tag in [TILE_OFFSETS, TILE_BYTE_COUNTS] {
            let mut bytes = tiny_dng(5, 3, 2, false, false, None);
            let tiff = Tiff::new(&bytes).unwrap();
            let entry = tiff.ifd(tiff.first_ifd).unwrap().find(tag).unwrap();
            bytes[entry.field - 4..entry.field].copy_from_slice(&5u32.to_le_bytes());
            let err = uncompress(&bytes).unwrap_err();
            assert!(err.contains("fewer tiles"), "{tag}: {err}");
        }
    }

    #[test]
    fn put_keeps_the_tag_type_and_refuses_values_it_cannot_hold() {
        let bytes = tiny_dng(5, 3, 2, false, false, None);
        let tiff = Tiff::new(&bytes).unwrap();
        let ifd = tiff.ifd(tiff.first_ifd).unwrap();
        let mut out = bytes.clone();
        // Compression is an inline SHORT; the six tile offsets an out-of-line LONG array.
        tiff.put(&mut out, &ifd, COMPRESSION, 0, 1).unwrap();
        tiff.put(&mut out, &ifd, TILE_OFFSETS, 5, 70_000).unwrap();
        let rewritten = Tiff::new(&out).unwrap();
        assert_eq!(rewritten.uint(&ifd, COMPRESSION).unwrap(), 1);
        assert_eq!(rewritten.need(&ifd, TILE_OFFSETS).unwrap()[5], 70_000.0);
        assert_eq!(
            rewritten.uint(&ifd, PHOTOMETRIC).unwrap(),
            LINEAR_RAW,
            "neighbour intact"
        );

        let err = tiff
            .put(&mut out, &ifd, COMPRESSION, 0, 70_000)
            .unwrap_err();
        assert!(err.contains("cannot hold"), "{err}");
        assert!(
            tiff.put(&mut out, &ifd, TILE_OFFSETS, 6, 0).is_err(),
            "index past the count"
        );
    }

    #[test]
    fn crafted_sizes_are_refused_before_allocating() {
        // A tile size whose sample count overflows. TILE_WIDTH and TILE_LENGTH are the
        // eighth and ninth IFD entries; each value sits 8 bytes into its entry.
        let mut bytes = tiny_dng(5, 3, 2, false, false, None);
        for entry in [7, 8] {
            let at = 10 + 12 * entry + 8;
            bytes[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        }
        let err = uncompress(&bytes).unwrap_err();
        assert!(err.contains("tile is too large"), "{err}");

        // A lossless stream whose header claims 65535x65535 pixels: refused instead of
        // allocating 51 GB, which would abort the process.
        let mut stream = encode(&[0; 12], 2, 3, 8, 1);
        let sof = stream.windows(2).position(|w| w == [0xFF, 0xC3]).unwrap();
        stream[sof + 5..sof + 9].copy_from_slice(&[0xFF; 4]);
        let err = decode_lossless_jpeg(&stream, 65535 * 65535 * 3).unwrap_err();
        assert!(err.contains("more samples"), "{err}");

        // A lossy tile larger than its declared tile size is refused before decoding.
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new(&mut jpeg)
            .encode(&[128; 16 * 16 * 3], 16, 16, image::ExtendedColorType::Rgb8)
            .unwrap();
        assert!(decode_baseline_jpeg(&jpeg, 16, 16).is_ok());
        assert!(decode_baseline_jpeg(&jpeg, 8, 16).is_err());
    }
}
