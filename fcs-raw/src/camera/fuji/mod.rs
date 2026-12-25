//! Fujifilm's RAF: a header naming a JPEG preview, a table of tagged values (sizes, crop,
//! filter) and the raw section, which in all but the oldest files is a TIFF whose
//! directory 0xF000 describes the samples. The oldest hold bare 16-bit samples, most of them
//! from SuperCCD sensors, whose photosites lie on a grid turned 45 degrees.

mod raf_lines;
mod rafc;

use crate::camera::{self, Image};
use crate::develop::DEFAULT_TONE_CURVE;
use crate::develop::fit;
use crate::tiff::Tiff;
use crate::{Cfa, Error, Raw, Result};

const MAGIC: &[u8] = b"FUJIFILMCCD-RAW ";

const RAW_SIZE: u16 = 0x100;
const CROP_ORIGIN: u16 = 0x110;
const CROP_SIZE: u16 = 0x111;
const SENSOR_SIZE: u16 = 0x121;
const LAYOUT: u16 = 0x130;
const XTRANS: u16 = 0x131;
const BLACK: u16 = 0x4000;

const RAF_DIRECTORY: u16 = 0xF000;
const RAF_WIDTH: u16 = 0xF001;
const RAF_HEIGHT: u16 = 0xF002;
const RAF_BITS: u16 = 0xF003;
const RAF_OFFSET: u16 = 0xF007;
const RAF_LENGTH: u16 = 0xF008;
const RAF_BLACK: u16 = 0xF00A;

const ORIENTATION: u16 = 274;

pub(crate) fn is_raf(bytes: &[u8]) -> bool {
    bytes.starts_with(MAGIC)
}

fn be32(bytes: &[u8], at: usize) -> Option<usize> {
    Some(u32::from_be_bytes(bytes.get(at..at + 4)?.try_into().ok()?) as usize)
}

/// The header's table: a count, then tag, size and value, all big-endian.
fn tags(table: &[u8]) -> Vec<(u16, &[u8])> {
    let mut out = Vec::new();
    let mut at = 4;
    let n = be32(table, 0).unwrap_or(0).min(1024);
    while out.len() < n {
        let Some(head) = table.get(at..at + 4) else {
            break;
        };
        let tag = u16::from_be_bytes([head[0], head[1]]);
        let size = usize::from(u16::from_be_bytes([head[2], head[3]]));
        let Some(value) = table.get(at + 4..at + 4 + size) else {
            break;
        };
        out.push((tag, value));
        at += 4 + size;
    }
    out
}

/// A tag holding two big-endian u16s.
fn pair(tags: &[(u16, &[u8])], tag: u16) -> Option<(u32, u32)> {
    let (_, v) = tags.iter().find(|(t, _)| *t == tag)?;
    let v = v.get(..4)?;
    Some((
        u32::from(u16::from_be_bytes([v[0], v[1]])),
        u32::from(u16::from_be_bytes([v[2], v[3]])),
    ))
}

/// The orientation in a JPEG's EXIF, or 1.
pub(crate) fn jpeg_orientation(jpeg: &[u8]) -> u32 {
    let mut at = 2;
    while let Some(&[0xFF, marker, hi, lo]) = jpeg.get(at..at + 4) {
        let len = usize::from(u16::from_be_bytes([hi, lo]));
        if marker == 0xE1
            && let Some(seg) = jpeg.get(at + 4..at + 2 + len)
            && let Some(body) = seg.strip_prefix(b"Exif\0\0")
            && let Some(tiff) = Tiff::new(body)
            && let Ok(ifd0) = tiff.ifd(tiff.first_ifd)
        {
            return tiff.uint_or(&ifd0, ORIENTATION, 1).unwrap_or(1);
        }
        if marker == 0xDA {
            break;
        }
        at += 2 + len;
    }
    1
}

pub(crate) fn decode_within(bytes: &[u8], max_pixels: usize) -> Result<Raw> {
    let bad = || "Fujifilm RAF header is damaged";
    let section = |at: usize| -> Option<&[u8]> {
        let (off, len) = (be32(bytes, at)?, be32(bytes, at + 4)?);
        bytes.get(off..off.checked_add(len)?)
    };
    let preview = section(84).filter(|j| j.starts_with(&[0xFF, 0xD8]));
    let table = tags(section(92).ok_or_else(bad)?);
    // A file cut short keeps what it has of its raw section: the decoders read the rest as
    // damage (compressed stripes come back partial).
    let raw = be32(bytes, 100)
        .zip(be32(bytes, 104))
        .and_then(|(off, len)| bytes.get(off..off.saturating_add(len).min(bytes.len())))
        .ok_or_else(bad)?;
    let previews: Vec<&[u8]> = preview.into_iter().collect();
    let orientation = preview.map_or(1, jpeg_orientation);
    if !matches!(raw.get(..2), Some(b"II" | b"MM")) {
        // The camera's name follows the magic and version.
        let tiles = if bytes.get(28..41) == Some(b"DBP for GX680") {
            8
        } else {
            1
        };
        // The F700 stores twice the samples its section's length claims, to the file's end.
        let rest = be32(bytes, 100).and_then(|o| bytes.get(o..)).unwrap_or(raw);
        let (image, wide) = bare(raw, rest, &table, tiles, max_pixels)?;
        let mut raw = camera::finish(image, &previews, orientation);
        if let Some(wide) = wide {
            widen(&mut raw, wide);
        }
        return Ok(raw);
    }
    let tiff = Tiff::new(raw).ok_or_else(bad)?;
    let ifd0 = tiff.ifd(tiff.first_ifd)?;
    let dir = tiff.ifd(tiff.uint(&ifd0, RAF_DIRECTORY)? as usize)?;
    let (w, h) = (
        tiff.uint(&dir, RAF_WIDTH)? as usize,
        tiff.uint(&dir, RAF_HEIGHT)? as usize,
    );
    if w == 0 || h == 0 || w.saturating_mul(h) > max_pixels {
        return Err(Error::size("Fujifilm RAW", w, h, max_pixels));
    }
    let bits = tiff.uint(&dir, RAF_BITS)?;
    let (off, len) = (
        tiff.uint(&dir, RAF_OFFSET)? as usize,
        tiff.uint(&dir, RAF_LENGTH)? as usize,
    );
    let samples = raw
        .get(off..off.saturating_add(len).min(raw.len()))
        .ok_or("Fujifilm RAW data lies outside the file")?;
    let xtrans = table.iter().any(|(t, _)| *t == XTRANS);
    let short = samples.len() < w * h * bits as usize / 8;
    // Packed samples: most significant first in little-endian 32-bit words, but least
    // significant first in some 12-bit files (X-Pro1), so the two are compared.
    let samples = || -> Result<(Vec<u16>, bool)> {
        if short && samples.starts_with(b"IS") {
            compressed_layout(&table, xtrans)?;
            rafc::decode(samples, w, h, bits, xtrans)
        } else if short {
            Err(Error::Unsupported(
                "Fujifilm RAF data is compressed in a way fcs-raw does not read".into(),
            ))
        } else if samples.len() < w * h * 2 && matches!(bits, 12 | 14) {
            let candidates = [camera::Packing::Msb32, camera::Packing::Lsb]
                .map(|p| (p, crate::geometry::row_bytes(w, bits as usize).unwrap_or(0)));
            let data = camera::unpack_among(samples, w, h, bits, "Fujifilm", &candidates, false)?;
            Ok((data, false))
        } else {
            Ok((
                camera::unpack_choose(samples, w, h, bits, "Fujifilm", !xtrans)?,
                false,
            ))
        }
    };
    // The preview the raw is fitted to decodes alongside it.
    let fitting = fit::Previews::new(&previews, &[], &DEFAULT_TONE_CURVE);
    let (data, ()) = rayon::join(samples, || fitting.prefetch());
    let (data, partial) = data?;
    let crop = crop_of(&table, w, h);
    let black = camera::masked_black(&data, w, crop).or_else(|| {
        let v = tiff.get(&dir, RAF_BLACK).ok()??;
        Some([*v.first()?, *v.get(1)?, *v.get(2)?, *v.get(3)?].map(|b| b as f32))
    });
    // X-Trans: the 6x6 pattern from the sensor's corner, stored last cell first.
    let cfa = table.iter().find(|(t, _)| *t == XTRANS).and_then(|(_, p)| {
        let reversed: Vec<u8> = p.iter().rev().copied().collect();
        Cfa::new(6, 6, &reversed)
    });
    let image = Image {
        width: w,
        height: h,
        data,
        cfa,
        hint: None,
        area: (0, 0, w as u32, h as u32),
        crop,
        black,
        white: None,
    };
    let raw = camera::finish_fitted(image, &fitting, orientation);
    Ok(Raw { partial, ..raw })
}

/// The compressor fixes where the colours lie: one X-Trans arrangement, or a Bayer pattern
/// with its greens on the anti-diagonal (RGGB or BGGR; swapping red and blue only relabels).
fn compressed_layout(table: &[(u16, &[u8])], xtrans: bool) -> Result<()> {
    let find = |tag| table.iter().find(|(t, _)| *t == tag).map(|(_, v)| *v);
    let fits = if xtrans {
        find(XTRANS).is_some_and(|l| {
            l.iter()
                .rev()
                .copied()
                .eq(rafc::XTRANS.iter().flatten().map(|&c| c as u8))
        })
    } else {
        // Each cell's low two bits name its colour; 1 and 3 are both green.
        find(LAYOUT).is_none_or(|l| {
            let colours: Vec<u8> = l
                .iter()
                .rev()
                .map(|&c| if c & 3 == 3 { 1 } else { c & 3 })
                .collect();
            matches!(colours.as_slice(), [0, 1, 1, 2] | [2, 1, 1, 0])
        })
    };
    if fits {
        Ok(())
    } else {
        Err(Error::Unsupported(
            "Fujifilm compressed RAF has a colour layout fcs-raw does not read".into(),
        ))
    }
}

/// The crop the table gives, or the whole frame.
fn crop_of(table: &[(u16, &[u8])], w: usize, h: usize) -> crate::geometry::Rect {
    let full = (0, 0, w as u32, h as u32);
    match (pair(table, CROP_ORIGIN), pair(table, CROP_SIZE)) {
        (Some((y, x)), Some((ch, cw))) => {
            crate::geometry::default_crop(w as u32, h as u32, x, y, cw, ch).unwrap_or(full)
        }
        _ => full,
    }
}

/// Samples stored as `tiles` columns of tiles, each whole tile after the last, put back in
/// rows. The DBP for GX680 stores eight (688 wide), as LibRaw reads it; no other file in the
/// corpus does, and neither its samples nor its table told it apart from them.
fn untile(data: Vec<u16>, w: usize, h: usize, tiles: usize) -> Vec<u16> {
    if tiles <= 1 || !w.is_multiple_of(tiles) {
        return data;
    }
    let tw = w / tiles;
    (0..h)
        .flat_map(|y| (0..w).map(move |x| (x / tw) * tw * h + y * tw + x % tw))
        .map(|i| data[i])
        .collect()
}

/// How a SuperCCD's samples are stored: a stored row to each of the sensor's rows, two
/// stored rows to one (most compacts), or two stored columns to one (the S2 Pro).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Lines {
    Rows,
    Pairs,
    Columns,
}

/// A bare raw section: 16-bit samples, sized by the table. On a turned (SuperCCD) sensor,
/// which byte 1 of the layout tag marks by bit 3 clear (so in all 16 of the corpus, and
/// set in its two others), they come back as upright RGB.
fn bare(
    raw: &[u8],
    rest: &[u8],
    table: &[(u16, &[u8])],
    tiles: usize,
    max_pixels: usize,
) -> Result<(Image, Option<Image>)> {
    let (h, w) = pair(table, RAW_SIZE).ok_or("Fujifilm RAF gives no raw size")?;
    let (w, h) = (w as usize, h as usize);
    if w == 0 || h == 0 || w.saturating_mul(h) > max_pixels {
        return Err(Error::size("Fujifilm RAW", w, h, max_pixels));
    }
    let data = untile(
        camera::unpack_choose(raw, w, h, 16, "Fujifilm", false)?,
        w,
        h,
        tiles,
    );
    // Black per filter position: the masked borders around these frames are fills.
    let black = table.iter().find(|(t, _)| *t == BLACK).and_then(|(_, v)| {
        let at = |i: usize| {
            Some(f32::from(u16::from_be_bytes([
                *v.get(2 * i)?,
                *v.get(2 * i + 1)?,
            ])))
        };
        Some([at(0)?, at(1)?, at(2)?, at(3)?])
    });
    let layout = table.iter().find(|(t, _)| *t == LAYOUT);
    let turned = layout
        .and_then(|(_, v)| v.get(1))
        .is_some_and(|b| b & 8 == 0);
    if !turned {
        let crop = crop_of(table, w, h);
        return Ok((
            Image {
                width: w,
                height: h,
                black,
                data,
                // RGGB from the corner, as LibRaw reads both in the corpus (S5500, S200EXR, whose
                // samples mislead the guess).
                cfa: Some(Cfa::bayer([0, 1, 1, 2])),
                hint: None,
                area: (0, 0, w as u32, h as u32),
                crop,
                white: None,
            },
            None,
        ));
    }
    let (lh, lw) = pair(table, SENSOR_SIZE).ok_or("Fujifilm SuperCCD RAF gives no sensor size")?;
    // SuperCCD SR (F700): each site's second, less sensitive photodiode fills alternate rows.
    // The file holds both (twice the rows the table gives, little-endian). LibRaw keeps only
    // the main photodiodes; we merge in the second for highlights the main one clipped.
    let level = |parity: usize| -> u64 {
        (parity..h)
            .step_by(2 * 7)
            .flat_map(|y| data[y * w..(y + 1) * w].iter().step_by(5))
            .map(|&v| u64::from(v))
            .sum()
    };
    let black = black.map_or(0.0, |b| b.iter().sum::<f32>() / 4.0);
    let fit = || "Fujifilm SuperCCD RAF's sizes do not fit its samples";
    let turn = |data: &[u16]| upright(data, w, h, lw as usize / 2, lh as usize, black);
    if 4 * level(1) < level(0) {
        let (main, second) =
            photodiodes(rest, w, h).ok_or("Fujifilm SuperCCD SR RAF data ends early")?;
        let wide = turn(&merged(&main, &second, w, black, 2)).ok_or_else(fit)?;
        return Ok((turn(&main).ok_or_else(fit)?, Some(wide)));
    }
    Ok((turn(&data).ok_or_else(fit)?, None))
}

/// `raw`, fitted to the preview from the main photodiodes alone, given `wide`'s samples with
/// the second's highlights: exposed so its mid-tones land where they did, the highlights the
/// main ones clipped rolling off above the knee instead. (Fitting `wide` itself would set
/// the recovered highlights against the preview's tone-compressed ones and darken it all.)
fn widen(raw: &mut Raw, wide: Image) {
    let (Some(white), true) = (wide.white, wide.data.len() == raw.data.len()) else {
        return;
    };
    raw.exposure += (white / raw.white[0]).log2();
    raw.white = [white; 3];
    raw.data = wide.data;
}

/// SuperCCD SR's `w x h` main and second photodiodes: the even and odd rows of `2h`
/// little-endian rows.
fn photodiodes(rest: &[u8], w: usize, h: usize) -> Option<(Vec<u16>, Vec<u16>)> {
    let both = rest.get(..w.checked_mul(h)?.checked_mul(4)?)?;
    let words: Vec<u16> = both
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect();
    let rows = |parity: usize| -> Vec<u16> {
        words
            .chunks_exact(w)
            .skip(parity)
            .step_by(2)
            .flatten()
            .copied()
            .collect()
    };
    Some((rows(0), rows(1)))
}

/// The main photodiodes, with highlights from the second, `k` times less sensitive.
///
/// Measured on the F700: the second sits at the same site and is linear, but `k` depends on
/// the site's colour (12.9, 15.3 and 17.2), which repeats every four rows and `cols` columns
/// (two as the F700 stores them), so it is measured per class from the main photodiode's mid-tones. The main one compresses
/// above about 82% of its clip, so the second takes over between 50% and 75%. Fujifilm sold
/// the sensor as four times the range: values are held to four times the main clip, which
/// keeps them in 16 bits and the main photodiode's precision whole.
pub(crate) fn merged(main: &[u16], second: &[u16], w: usize, black: f32, cols: usize) -> Vec<u16> {
    let clip = f32::from(main.iter().copied().max().unwrap_or(0)) - black;
    let class = |i: usize| (i / w % 4) * cols + i % w % cols;
    let mut ratios = vec![Vec::<f32>::new(); 4 * cols];
    for (i, (&m, &s)) in main.iter().zip(second).enumerate() {
        let (m, s) = (f32::from(m) - black, f32::from(s) - black);
        if (0.1 * clip..0.5 * clip).contains(&m) && s > 0.0 {
            ratios[class(i)].push(m / s);
        }
    }
    // A class with too few mid-tones to measure keeps its main photodiode alone.
    let middle = |r: &mut Vec<f32>| {
        (r.len() >= 256).then(|| {
            let mid = r.len() / 2;
            *r.select_nth_unstable_by(mid, f32::total_cmp).1
        })
    };
    let k: Vec<Option<f32>> = ratios.iter_mut().map(middle).collect();
    let (from, to, top) = (0.5 * clip, 0.75 * clip, 4.0 * clip + black);
    main.iter()
        .zip(second)
        .enumerate()
        .map(|(i, (&m, &s))| {
            let mf = f32::from(m) - black;
            let Some(k) = k[class(i)].filter(|_| mf > from) else {
                return m;
            };
            let t = ((mf - from) / (to - from)).min(1.0);
            let wide = (f32::from(s) - black) * k;
            ((1.0 - t) * mf + t * wide + black)
                .clamp(0.0, top.min(65535.0))
                .round() as u16
        })
        .collect()
}

/// The site under a cell of the turned grid: the sensor's row and column, or with two
/// stored rows to one, the stored row and column (see [`upright`]).
fn site(lines: Lines, fw: usize, hh: usize, row: isize, col: isize) -> Option<(usize, usize)> {
    let fw = fw as isize;
    let ((r, c), (rows, cols)) = match lines {
        Lines::Rows => {
            let c = col + fw - 1 - row;
            ((col - (c + 1).div_euclid(2), c), (hh, 2 * fw as usize))
        }
        _ => {
            let r = row + col - (fw - 1);
            ((r, col - (r + 1).div_euclid(2)), (2 * hh, fw as usize))
        }
    };
    (r >= 0 && c >= 0 && (r as usize) < rows && (c as usize) < cols)
        .then_some((r as usize, c as usize))
}

/// A SuperCCD's samples, `w` x `h` as stored, put upright. Its sensor, `2 * fw` sites by
/// `hh` rows, is centred in what is stored. Turned 45 degrees, each site is a cell of a
/// Bayer grid (GBRG, as LibRaw has it) `fw + hh` wide: for the sensor's row `r` and
/// column `c`, row `fw - 1 + r - c / 2` and column `r + (c + 1) / 2` (with two stored rows
/// to one, row `r` of the stored pair and column `c`: row `fw - 1 - c + r / 2` and column
/// `c + (r + 1) / 2`). Both measured from LibRaw's unrotated output. Each upright pixel is
/// sampled between cells, demosaiced from its 3x3 neighbours, one cell apart.
pub(crate) fn upright(
    data: &[u16],
    w: usize,
    h: usize,
    fw: usize,
    hh: usize,
    black: f32,
) -> Option<Image> {
    let lines = if w >= 2 * fw && h >= hh {
        Lines::Rows
    } else if w >= fw && h >= 2 * hh {
        Lines::Pairs
    } else if h >= fw && w >= 2 * hh {
        Lines::Columns
    } else {
        return None;
    };
    if fw == 0 || hh == 0 {
        return None;
    }
    // The stored frame's corner and size, and the sample at row `r`, column `c` of the
    // sensor (or of the stored pair).
    let (cw, ch) = match lines {
        Lines::Rows => (2 * fw, hh),
        Lines::Pairs => (fw, 2 * hh),
        Lines::Columns => (2 * hh, fw),
    };
    let (x0, y0) = ((w - cw) / 2, (h - ch) / 2);
    let at = |r: usize, c: usize| match lines {
        Lines::Columns => data[(y0 + c) * w + x0 + r],
        _ => data[(y0 + r) * w + x0 + c],
    };
    let (width, height) = (fw + hh, fw + hh - 1);
    let cell = |row: isize, col: isize| -> Option<f32> {
        if row < 0 || col < 0 || row >= height as isize || col >= width as isize {
            return None;
        }
        let (r, c) = site(lines, fw, hh, row, col)?;
        Some((f32::from(at(r, c)) - black).max(0.0))
    };
    let colour = |row: isize, col: isize| [[1, 2], [0, 1]][(row & 1) as usize][(col & 1) as usize];
    let rgb = |row: isize, col: isize| -> Option<[f32; 3]> {
        cell(row, col)?;
        let mut sum = [0.0f32; 3];
        let mut n = [0u32; 3];
        for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(v) = cell(row + dy, col + dx) {
                    let k = colour(row + dy, col + dx);
                    // A cell's own colour is its own value.
                    if (dy, dx) == (0, 0) {
                        sum[k] = v;
                        n[k] = u32::MAX;
                    } else if n[k] != u32::MAX {
                        sum[k] += v;
                        n[k] += 1;
                    }
                }
            }
        }
        Some(std::array::from_fn(|k| match n[k] {
            u32::MAX => sum[k],
            0 => 0.0,
            n => sum[k] / n as f32,
        }))
    };
    let half = std::f64::consts::FRAC_1_SQRT_2;
    let (wo, ho) = (
        ((fw - 1) as f64 / half) as usize,
        ((hh - 1) as f64 / half) as usize,
    );
    let mut out = Vec::with_capacity(wo * ho * 3);
    for v in 0..ho {
        for u in 0..wo {
            // Turned on its side, the sensor comes out mirrored: read its rows from the end.
            let u = if lines == Lines::Columns {
                wo - 1 - u
            } else {
                u
            };
            let row = (fw - 1) as f64 + (v as f64 - u as f64) * half;
            let col = (u + v) as f64 * half;
            let (r0, c0) = (row.floor(), col.floor());
            let (fr, fc) = ((row - r0) as f32, (col - c0) as f32);
            let mut px = [0.0f32; 3];
            let mut weight = 0.0;
            for (dr, dc, wgt) in [
                (0, 0, (1.0 - fr) * (1.0 - fc)),
                (0, 1, (1.0 - fr) * fc),
                (1, 0, fr * (1.0 - fc)),
                (1, 1, fr * fc),
            ] {
                if let Some(c) = rgb(r0 as isize + dr, c0 as isize + dc) {
                    px.iter_mut().zip(c).for_each(|(p, c)| *p += wgt * c);
                    weight += wgt;
                }
            }
            out.extend(px.map(|p| (p / weight.max(f32::EPSILON)).round() as u16));
        }
    }
    let peak = (y0..y0 + ch)
        .flat_map(|y| &data[y * w + x0..y * w + x0 + cw])
        .max()
        .copied()
        .unwrap_or(0);
    let white = ((1u32 << (16 - peak.leading_zeros())) - 1) as f32 - black;
    Some(Image {
        width: wo,
        height: ho,
        data: out,
        cfa: None,
        hint: None,
        area: (0, 0, wo as u32, ho as u32),
        crop: (0, 0, wo as u32, ho as u32),
        black: None,
        white: Some(white),
    })
}

#[cfg(test)]
pub(crate) mod tests {
    pub(crate) fn fuzz_seeds() -> Vec<(&'static str, Vec<u8>)> {
        vec![("compressed.raf", compressed_raf())]
    }

    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn the_header_table_is_read_until_its_count() {
        let mut t = 3u32.to_be_bytes().to_vec();
        t.extend([0x01, 0x00, 0, 4, 0x0f, 0xae, 0x17, 0x80]);
        t.extend([0x01, 0x10, 0, 2, 7, 8]);
        // The third runs past the end and is dropped.
        t.extend([0x01, 0x11, 0, 9, 1]);
        let got = tags(&t);
        expect_that!(got.len(), eq(2));
        expect_that!(pair(&got, 0x100), some(eq((4014, 6016))));
        expect_that!(pair(&got, CROP_ORIGIN), none());
    }

    #[gtest]
    fn orientation_comes_from_the_previews_exif() {
        // A big-endian TIFF with one entry: orientation 6.
        let mut tiff = b"MM\0\x2a\0\0\0\x08\0\x01".to_vec();
        tiff.extend([0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, 6, 0, 0, 0, 0, 0, 0]);
        let mut app1 = b"Exif\0\0".to_vec();
        app1.extend(&tiff);
        let mut jpeg = vec![0xFF, 0xD8, 0xFF, 0xE1];
        jpeg.extend(((app1.len() + 2) as u16).to_be_bytes());
        jpeg.extend(&app1);
        jpeg.extend([0xFF, 0xDA, 0, 2]);
        expect_that!(jpeg_orientation(&jpeg), eq(6));
        expect_that!(jpeg_orientation(&[0xFF, 0xD8, 0xFF, 0xDA, 0, 2]), eq(1));
    }

    proptest::proptest! {
        /// Every site has the cell LibRaw puts it in (measured on an S3 Pro and an E550).
        #[test]
        fn sites_are_found_from_their_cells(fw in 2usize..60, hh in 2usize..60, a in 0usize..10_000, b in 0usize..10_000) {
            let (r, c) = (a % hh, b % (2 * fw));
            let (row, col) = (fw - 1 + r - c / 2, r + c.div_ceil(2));
            proptest::prop_assert_eq!(site(Lines::Rows, fw, hh, row as isize, col as isize), Some((r, c)));
            let (r, c) = (a % (2 * hh), b % fw);
            let (row, col) = (fw - 1 - c + r / 2, c + r.div_ceil(2));
            proptest::prop_assert_eq!(site(Lines::Pairs, fw, hh, row as isize, col as isize), Some((r, c)));
        }
    }

    #[gtest]
    fn cells_off_the_sensor_have_no_site() {
        // The turned grid's corner holds no site in either layout.
        expect_that!(site(Lines::Rows, 7, 5, 0, 0), none());
        expect_that!(site(Lines::Pairs, 7, 5, 0, 0), none());
        expect_that!(site(Lines::Pairs, 7, 5, 6, 0), some(eq((0, 0))));
    }

    #[gtest]
    fn tiles_are_put_back_in_rows() {
        // Two tiles of 2x3: the left one stored first.
        let stored = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        expect_that!(
            untile(stored.clone(), 4, 3, 2),
            eq(&vec![1, 2, 7, 8, 3, 4, 9, 10, 5, 6, 11, 12])
        );
        expect_that!(untile(stored.clone(), 4, 3, 1), eq(&stored));
    }

    #[rstest::rstest]
    #[case::rows(Lines::Rows, 2 * 40 + 6, 24 + 4)]
    #[case::pairs(Lines::Pairs, 40 + 6, 2 * 24 + 4)]
    #[case::columns(Lines::Columns, 2 * 24 + 4, 40 + 6)]
    fn an_even_sensor_comes_out_upright_and_even(
        #[case] lines: Lines,
        #[case] w: usize,
        #[case] h: usize,
    ) {
        let (fw, hh) = (40, 24);
        // A frame of 7 around the sensor, whose sites all read 1000 over a black of 100.
        let mut data = vec![7u16; w * h];
        let (cw, ch) = match lines {
            Lines::Rows => (2 * fw, hh),
            Lines::Pairs => (fw, 2 * hh),
            Lines::Columns => (2 * hh, fw),
        };
        let (x0, y0) = ((w - cw) / 2, (h - ch) / 2);
        for y in y0..y0 + ch {
            data[y * w + x0..y * w + x0 + cw].fill(1100);
        }
        let image = upright(&data, w, h, fw, hh, 100.0).unwrap();
        let (wo, ho) = (
            ((fw - 1) as f64 * 2f64.sqrt()) as usize,
            ((hh - 1) as f64 * 2f64.sqrt()) as usize,
        );
        assert_that!((image.width, image.height), eq((wo, ho)));
        assert_that!(image.data.iter().all(|&v| v == 1000), eq(true));
        assert_that!(image.white, some(eq(2047.0 - 100.0)));
    }

    /// A RAF holding rafc's two-stripe, 780x18 compressed test stream.
    fn compressed_raf() -> Vec<u8> {
        let stream = rafc::tests::compressed(14, false, None);
        let entry = |tag: u16, value: u32| {
            [
                tag.to_le_bytes().as_slice(),
                &4u16.to_le_bytes(),
                &1u32.to_le_bytes(),
                &value.to_le_bytes(),
            ]
            .concat()
        };
        let mut tiff = b"II*\0\x08\0\0\0".to_vec();
        tiff.extend([1, 0]);
        tiff.extend(entry(RAF_DIRECTORY, 26));
        tiff.extend([0; 4]);
        tiff.extend([5, 0]);
        for (tag, v) in [
            (RAF_WIDTH, 780),
            (RAF_HEIGHT, 18),
            (RAF_BITS, 14),
            (RAF_OFFSET, 92),
        ] {
            tiff.extend(entry(tag, v));
        }
        tiff.extend(entry(RAF_LENGTH, stream.len() as u32));
        tiff.extend([0; 4]);
        tiff.extend(&stream);
        let mut file = MAGIC.to_vec();
        file.resize(84, b'0');
        // No preview; an empty tag table at 108; the raw section after it.
        for v in [0u32, 0, 108, 4, 112, tiff.len() as u32] {
            file.extend(v.to_be_bytes());
        }
        file.extend([0; 4]);
        file.extend(tiff);
        file
    }

    #[gtest]
    fn a_compressed_raf_cut_short_comes_back_partial() {
        let file = compressed_raf();
        let whole = decode_within(&file, 1 << 20).unwrap();
        expect_that!(
            (whole.width, whole.height, whole.partial),
            eq((780, 18, false))
        );
        // Cut inside the second stripe: the first is kept, the image flagged.
        let cut = decode_within(&file[..file.len() - 40], 1 << 20).unwrap();
        expect_that!(cut.partial, eq(true));
        expect_that!(cut.data[..768], eq(&whole.data[..768]));
    }

    #[gtest]
    fn only_raf_magic_is_taken() {
        expect_that!(is_raf(b"FUJIFILMCCD-RAW 0201"), eq(true));
        expect_that!(is_raf(b"FUJIFILM"), eq(false));
    }

    /// The table's X-Trans cells: the compressor's arrangement, stored last cell first.
    fn stored_xtrans() -> Vec<u8> {
        rafc::XTRANS
            .iter()
            .flatten()
            .rev()
            .map(|&c| c as u8)
            .collect()
    }

    #[rstest::rstest]
    #[case::the_compressors_xtrans(Some(stored_xtrans()), None, true)]
    #[case::xtrans_with_red_and_blue_swapped(
        Some(stored_xtrans().iter().map(|&c| [2, 1, 0][c as usize]).collect()),
        None,
        false
    )]
    #[case::bayer_unstated(None, None, true)]
    // Stored last cell first: these read RGGB, BGGR (green as 3), GRBG.
    #[case::rggb(None, Some(vec![2, 1, 1, 0]), true)]
    #[case::bggr(None, Some(vec![0, 3, 1, 2]), true)]
    #[case::grbg(None, Some(vec![1, 2, 0, 1]), false)]
    fn compressed_files_must_have_the_compressors_layout(
        #[case] xtrans: Option<Vec<u8>>,
        #[case] layout: Option<Vec<u8>>,
        #[case] fits: bool,
    ) {
        let mut table: Vec<(u16, &[u8])> = Vec::new();
        if let Some(x) = &xtrans {
            table.push((XTRANS, x));
        }
        if let Some(l) = &layout {
            table.push((LAYOUT, l));
        }
        assert_that!(
            compressed_layout(&table, xtrans.is_some()).is_ok(),
            eq(fits)
        );
    }

    #[gtest]
    fn superccd_sr_rows_alternate_main_and_second_photodiodes() {
        let rows: [[u16; 3]; 4] = [[1, 2, 3], [91, 92, 93], [4, 5, 6], [94, 95, 96]];
        let bytes: Vec<u8> = rows
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let want = (vec![1, 2, 3, 4, 5, 6], vec![91, 92, 93, 94, 95, 96]);
        expect_that!(photodiodes(&bytes, 3, 2), some(eq(&want)));
        expect_that!(photodiodes(&bytes[..bytes.len() - 1], 3, 2), none());
    }

    #[gtest]
    fn superccd_sr_highlights_come_from_the_second_photodiode() {
        // 16 x 4096 sites over black 100 (enough mid-tones in every class to measure): the second photodiode at 1/12 and 1/16
        // in a checkerboard, the main one clipping at 4100 (4000 above black).
        let (w, h, black) = (16usize, 4096usize, 100.0);
        let k = |i: usize| {
            if (i / w + i).is_multiple_of(2) {
                12.0
            } else {
                16.0
            }
        };
        // Multiples of 48, so both second photodiodes read them exactly.
        let light: Vec<f32> = (0..w * h).map(|i| (i * 37 % 400) as f32 * 48.0).collect();
        let main: Vec<u16> = light
            .iter()
            .map(|&l| (l.min(4000.0) + black) as u16)
            .collect();
        let second: Vec<u16> = light
            .iter()
            .enumerate()
            .map(|(i, &l)| (l / k(i) + black).round() as u16)
            .collect();
        let out = merged(&main, &second, w, black, 2);
        for (i, &l) in light.iter().enumerate() {
            let want = l.min(16000.0) + black;
            if l < 2000.0 {
                // Mid-tones are the main photodiode's, untouched.
                assert_that!(out[i], eq(main[i]));
            } else {
                // Highlights follow the light past the main clip, to four times it.
                assert_that!((f32::from(out[i]) - want).abs(), le(k(i)));
            }
        }
    }
}
