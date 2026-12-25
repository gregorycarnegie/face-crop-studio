//! Headerless sensor dumps: CHDK's Canon CRW/CR2 files and action cameras' RAW files hold
//! nothing but samples. No table of cameras is kept: the width, height, depth and packing
//! are whichever the file's length allows that reads most like an image, the way
//! [`camera::unpack_guess`] chooses a packing, and the masked borders are read from the
//! samples.

use std::borrow::Cow;

use crate::Raw;
use crate::camera::{self, Image, Packing};
use crate::geometry::Rect;
use crate::{Cfa, Error, Result};

/// The depths and packings dumps use: CHDK packs 10, 12 and 14 bits most significant first
/// in little-endian words; action cameras write 16-bit words, packed 12-bit or (Xiro's
/// Xplorer V drone) packed 10-bit; Kodak's compacts write bytes.
const LAYOUTS: [(u32, Packing); 11] = [
    (8, Packing::Msb),
    (10, Packing::Msb16),
    (12, Packing::Msb16),
    (14, Packing::Msb16),
    (16, Packing::Le16),
    (16, Packing::Be16),
    (10, Packing::Msb),
    (12, Packing::Msb),
    (12, Packing::Lsb),
    // Minolta's DiMAGE Z2: most significant bits first in little-endian 32-bit words.
    (12, Packing::Msb32),
    (10, Packing::Lsb),
];

/// Bytes after the last row that a frame may leave over when no frame fits the file exactly
/// (the DiMAGE Z2 has 848).
const MAX_TRAILER: usize = 1024;

/// Widest frame tried, in tenths of its height (16:9 is 17.8).
const MAX_ASPECT: usize = 18;

/// The highest score (summed over three bands) a frame may have and still be taken: the
/// right frames of the corpus's dumps score under 210,000, wrong ones over 750,000.
const MAX_SCORE: u64 = 400_000;
/// The same for a frame that leaves bytes over: few fit so, so a detailed, noisy shot may
/// score higher (the DiMAGE Z2, 730 000; the next best frame of it, 850 000).
const MAX_TRAILER_SCORE: u64 = 800_000;

/// Decode a file that is nothing but samples, refusing images over `max_pixels`.
pub(crate) fn decode_within(bytes: &[u8], max_pixels: usize) -> Result<Raw> {
    let unknown = || Error::Unrecognized("not a RAW format fcs-raw knows".into());
    if let Some(raw) = crate::camera::minolta::rd175(bytes) {
        return Ok(raw);
    }
    let (body, (w, h, stride, bits, packing), cfa, hint) =
        if let Some((body, frame, hint)) = broadcom(bytes, max_pixels) {
            (Cow::Borrowed(body), frame, None, hint)
        } else if bytes.starts_with(&[0xFF, 0xD8]) {
            // A JPEG is not a dump, even when its length happens to fit one (TIFFs never get
            // here).
            return Err(unknown());
        } else if let Some((body, frame, cfa)) = kodak_header(bytes, max_pixels) {
            (Cow::Borrowed(body), frame, cfa, None)
        } else if let Some((body, frame)) = choose(bytes, max_pixels) {
            (body, frame, None, None)
        } else {
            return ycbcr(bytes, max_pixels).ok_or_else(unknown);
        };
    let mut data = camera::unpack_as(&body, w, h, bits, packing, stride, "headerless")?;
    let mut white = ((1u32 << bits) - 1) as f32;
    if bits == 8 {
        data.iter_mut().for_each(|v| *v = expand8(*v));
        white = f32::from(expand8(255));
    } else if bits == 16 {
        // Fewer bits held high in the words (GITUP's G3 Duo keeps 10): shift them down.
        let shift = data.iter().fold(0, |a, &v| a | v).trailing_zeros().min(8);
        data.iter_mut().for_each(|v| *v >>= shift);
        white = f32::from(u16::MAX >> shift);
    }
    if cfa.is_none() && !filtered(&data, w, h) {
        return ycbcr(bytes, max_pixels).ok_or_else(|| {
            Error::Unrecognized("headerless file's samples show no colour filter".into())
        });
    }
    let area = dark_edges(&data, w, h);
    let image = Image {
        width: w,
        height: h,
        black: camera::masked_black(&data, w, area).or_else(|| Some([floor(&data); 4])),
        data,
        cfa,
        // Samples tell which diagonal is green, not which of the others is red. With greens
        // on the anti-diagonal the guess is RGGB; on the main one, Canon's sensors are GBRG.
        // shortcut: a guess for dumps with another filter, until one is seen.
        hint: hint.or(Some([1, 2, 0, 1])),
        area,
        crop: (0, 0, area.2, area.3),
        white: Some(white),
    };
    Ok(camera::finish(image, &[], 1))
}

/// The Raspberry Pi camera's JPEG with its sensor's samples appended: a block from "BRCM"
/// to the end, 32768 bytes of header, then rows of MIPI-packed samples (and a few rows
/// more). The header holds the row stride (byte 160, u32), width and height (208, u16),
/// filter order (240) and depth (246).
fn broadcom(bytes: &[u8], max_pixels: usize) -> Option<Found<'_, [u8; 4]>> {
    const HEADER: usize = 32768;
    if !bytes.starts_with(&[0xFF, 0xD8]) {
        return None;
    }
    let at = bytes.windows(4).rposition(|m| m == b"BRCM")?;
    let block = &bytes[at..];
    let u16_at = |o: usize| Some(u16::from_le_bytes(block.get(o..o + 2)?.try_into().ok()?));
    let stride = u32::from_le_bytes(block.get(160..164)?.try_into().ok()?) as usize;
    let (w, h) = (usize::from(u16_at(208)?), usize::from(u16_at(210)?));
    let bits = u32::from(u16_at(246)?);
    let body = block.get(HEADER..)?;
    let fits = matches!(bits, 10 | 12)
        && w > 0
        && w.saturating_mul(h) <= max_pixels
        && Packing::Mipi
            .row_bytes(w, bits)
            .is_some_and(|n| n <= stride)
        && stride.checked_mul(h).is_some_and(|n| n <= body.len());
    // Order 3 is BGGR (LibRaw's reading of the IMX219), 0 is GBRG (the OV5647's wooden fan
    // blades come out brown so). Others are left to the samples.
    let hint = match u16_at(240)? {
        0 => Some([1, 2, 0, 1]),
        3 => Some([2, 1, 1, 0]),
        _ => None,
    };
    fits.then_some((body, (w, h, stride, bits, Packing::Mipi), hint))
}

/// Kodak's compacts (C603) put a small header before 8-bit samples: "KodakCommonInfo", then
/// at byte 84 its length (u32), the width and height (u16) and the filter as letters.
fn kodak_header(bytes: &[u8], max_pixels: usize) -> Option<Found<'_, Cfa>> {
    if !bytes.starts_with(b"KodakCommonInfo") {
        return None;
    }
    let u16_at = |at: usize| {
        Some(usize::from(u16::from_le_bytes(
            bytes.get(at..at + 2)?.try_into().ok()?,
        )))
    };
    let len = u16_at(84)? | u16_at(86)? << 16;
    let (w, h) = (u16_at(88)?, u16_at(90)?);
    let cfa = camera::filter_letters(bytes.get(92..96)?)?;
    let body = bytes.get(len..)?;
    (w > 0 && w.saturating_mul(h) <= max_pixels && body.len() >= w * h)
        .then(|| (body, (w, h, w, 8, Packing::Msb), Some(Cfa::bayer(cfa))))
}

/// 8-bit dump samples are companded: exponential down from 65536 at 255 by a measured rate
/// a step, until it meets the line through zero that touches it (at 1 / the rate, about 70).
/// Measured from LibRaw's readings of Kodak's C330 and C603, which it matches exactly.
pub(crate) fn expand8(v: u16) -> u16 {
    const RATE: f64 = 0.014_309_798_5;
    let x = f64::from(v);
    let level = if x < 1.0 / RATE {
        x * 65536.0 * RATE * (1.0 - 255.0 * RATE).exp()
    } else {
        65536.0 * (RATE * (x - 255.0)).exp()
    };
    level.min(65535.0) as u16
}

/// How Kodak's compacts (C330, C603) lay out the Y, Cb, Cr bytes they save beside their raws.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Chroma {
    /// Rows of Y Cb Y Cr (4:2:2): `2w` bytes a row.
    Pairs,
    /// Pairs of rows as a row of Y, a row of Cb Cr for both, the second row of Y (4:2:0):
    /// `3w` bytes for two rows.
    Shared,
}

/// A file of Y, Cb, Cr bytes, as RGB. The width is whichever makes each layout's stored rows
/// most like the next; the layout, whichever reads chroma nearest neutral. Some files keep
/// other data in the last third of every block of stored rows (the C330's "4:2:0" files, 16
/// rows after every 32); that is dropped, as are columns at the right past a seam (the
/// C330's last 16).
fn ycbcr(bytes: &[u8], max_pixels: usize) -> Option<Raw> {
    let mut best: Option<(u64, usize, Chroma)> = None;
    for chroma in [Chroma::Pairs, Chroma::Shared] {
        let (unit, lines) = match chroma {
            Chroma::Pairs => (2, 1),
            Chroma::Shared => (3, 2),
        };
        let fits = (16..=8192).step_by(16).filter(|&w| {
            let rows = bytes.len() / (unit * w);
            bytes.len().is_multiple_of(unit * w)
                && w.saturating_mul(rows * lines) <= max_pixels
                && (w..=9 * w).contains(&(3 * rows * lines))
        });
        let Some(w) = fits.min_by_key(|&w| stored_apart(bytes, unit * w)) else {
            continue;
        };
        // How far from neutral its chroma reads, in 1/256ths.
        let off = (0..bytes.len() / (unit * w))
            .step_by(7)
            .flat_map(|r| {
                let row = &bytes[r * unit * w..(r + 1) * unit * w];
                match chroma {
                    Chroma::Pairs => row[1..].iter().step_by(2 * 7),
                    Chroma::Shared => row[w..2 * w].iter().step_by(7),
                }
            })
            .map(|&c| u64::from(c.abs_diff(128)));
        let (n, sum) = off.fold((0u64, 0u64), |(n, s), d| (n + 1, s + d));
        let off = 256 * sum / n.max(1);
        if best.is_none_or(|b| off < b.0) {
            best = Some((off, w, chroma));
        }
    }
    let (off, w, chroma) = best?;
    let unit = if chroma == Chroma::Pairs {
        2 * w
    } else {
        3 * w
    };
    // Chroma within 32 of neutral on average (Xiro's raw reads 69).
    if off > 32 * 256 {
        return None;
    }
    let stored: Vec<&[u8]> = bytes.chunks_exact(unit).collect();
    let apart: Vec<u64> = stored.windows(2).map(|p| row_apart(p[0], p[1])).collect();
    let mut sorted = apart.clone();
    sorted.sort_unstable();
    // The lower quartile: other data may be a third of the rows.
    let typical = sorted.get(sorted.len() / 4).copied().unwrap_or(0).max(256);
    // Rows closer to the next than noise is.
    if typical > 12 * 256 {
        return None;
    }
    let odd = |i: usize| {
        let before = i.checked_sub(1).map_or(u64::MAX, |j| apart[j]);
        let after = apart.get(i).copied().unwrap_or(u64::MAX);
        before.min(after) > 4 * typical
    };
    let keep = match other_rows(stored.len(), odd) {
        Some(block) => (0..stored.len())
            .map(|i| {
                let len = block.min(stored.len() - i / block * block);
                i % block < len * 2 / 3
            })
            .collect(),
        None => vec![true; stored.len()],
    };
    let kept: Vec<&[u8]> = stored
        .iter()
        .zip(&keep)
        .filter(|p| *p.1)
        .map(|p| *p.0)
        .collect();
    let mut rgb = Vec::with_capacity(kept.len() * unit * 2);
    let mut push = |y: u8, cb: u8, cr: u8| {
        let (cb, cr) = (i32::from(cb) - 128, i32::from(cr) - 128);
        let g = i32::from(y) - ((cb + cr + 2) >> 2);
        for v in [g + cr, g, g + cb] {
            rgb.push(expand8(v.clamp(0, 255) as u16));
        }
    };
    for row in &kept {
        match chroma {
            Chroma::Pairs => {
                for q in row.as_chunks::<4>().0 {
                    push(q[0], q[1], q[3]);
                    push(q[2], q[1], q[3]);
                }
            }
            Chroma::Shared => {
                let (luma, shared) = (&row[..w], &row[w..2 * w]);
                for line in [luma, &row[2 * w..]] {
                    for (x, &y) in line.iter().enumerate() {
                        push(y, shared[x & !1], shared[x | 1]);
                    }
                }
            }
        }
    }
    let h = rgb.len() / (3 * w);
    let keep = seam(&rgb, w, h);
    if keep < w {
        rgb = rgb
            .chunks_exact(3 * w)
            .flat_map(|r| &r[..3 * keep])
            .copied()
            .collect();
    }
    let image = Image {
        width: keep,
        height: h,
        data: rgb,
        cfa: None,
        hint: None,
        area: (0, 0, keep as u32, h as u32),
        crop: (0, 0, keep as u32, h as u32),
        black: None,
        white: Some(65535.0),
    };
    Some(camera::finish(image, &[], 1))
}

/// The length of the blocks whose last third holds other data, if runs of `odd` rows (four or
/// more) start two thirds into blocks of one length, at least three times over and for three
/// runs in four (a first row of other data may read like the image).
fn other_rows(n: usize, odd: impl Fn(usize) -> bool) -> Option<usize> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i < n {
        let j = (i..n).find(|&j| !odd(j)).unwrap_or(n);
        if j - i >= 4 {
            starts.push(i);
        }
        i = j.max(i + 1);
    }
    let block = starts.get(1)? - starts.first()?;
    let on = starts
        .iter()
        .filter(|&&s| s % block == block * 2 / 3)
        .count();
    let periodic = block % 3 == 0 && on >= 3 && 4 * on >= 3 * starts.len();
    periodic.then_some(block)
}

/// How far apart bytes `stride` apart read, in 1/256ths, on average.
fn stored_apart(bytes: &[u8], stride: usize) -> u64 {
    let n = bytes.len().saturating_sub(stride);
    let (count, sum) = (0..n)
        .step_by((n / 20_000).max(1))
        .fold((0u64, 0u64), |(c, s), i| {
            (c + 1, s + u64::from(bytes[i].abs_diff(bytes[i + stride])))
        });
    256 * sum / count.max(1)
}

/// How far apart two stored rows read, in 1/256ths, on average.
fn row_apart(a: &[u8], b: &[u8]) -> u64 {
    let sum: u64 = a
        .iter()
        .zip(b)
        .step_by(3)
        .map(|(&p, &q)| u64::from(p.abs_diff(q)))
        .sum();
    256 * sum / (a.len() as u64 / 3).max(1)
}

/// The columns of an RGB image to keep: all, or those before a seam in its last 64, where
/// neighbouring columns' greens part four times as far as any of the eight before.
fn seam(rgb: &[u16], w: usize, h: usize) -> usize {
    let green = |x: usize, y: usize| rgb[(y * w + x) * 3 + 1];
    let parted: Vec<u64> = (0..w.saturating_sub(1))
        .map(|x| {
            (0..h)
                .step_by((h / 64).max(1))
                .map(|y| u64::from(green(x, y).abs_diff(green(x + 1, y))))
                .sum()
        })
        .collect();
    (w.saturating_sub(64).max(8)..parted.len())
        .find(|&x| parted[x] > 4 * parted[x - 8..x].iter().max().unwrap_or(&0).max(&1))
        .map_or(w, |x| x + 1)
}

/// A frame: width, height, row stride in bytes, depth and packing.
type Frame = (usize, usize, usize, u32, Packing);

/// Samples a header located: where they start, their frame, and what it says of the filter.
type Found<'a, F> = (&'a [u8], Frame, Option<F>);

/// Every frame whose rows fill the length exactly: a height dividing it, the widest
/// even width a row holds (rows may carry a few bytes of padding), landscape and at most
/// [`MAX_ASPECT`] tenths wide.
/// Frames whose rows fill `len` bytes, or leave at most `trailer` over: then only rows
/// with no padding, as a trailer lets nearly every height fit otherwise.
fn candidates(len: usize, max_pixels: usize, trailer: usize) -> Vec<Frame> {
    let mut out = Vec::new();
    for (bits, packing) in LAYOUTS {
        let mut h = 2;
        while h * h * bits as usize <= len * 8 {
            if len % h <= trailer {
                let stride = len / h;
                let mut w = (stride * 8 / bits as usize) & !1;
                while w > 0 && packing.row_bytes(w, bits).is_none_or(|n| n > stride) {
                    w -= 2;
                }
                let pad = if trailer == 0 { 16 } else { 1 };
                if w >= 16
                    && packing.row_bytes(w, bits).is_some_and(|n| stride - n < pad)
                    && w * 10 <= h * MAX_ASPECT
                    && w.saturating_mul(h) <= max_pixels
                {
                    out.push((w, h, stride, bits, packing));
                }
            }
            h += 1;
        }
    }
    out
}

/// The frame among [`candidates`] whose samples read most like an image, unless even that
/// one reads as noise or scores over [`MAX_SCORE`]. Failing an exact fit, the file may be
/// two [`fields`], or an image with other data after it.
fn choose(bytes: &[u8], max_pixels: usize) -> Option<(Cow<'_, [u8]>, Frame)> {
    if let Some(frame) = choose_among(bytes, candidates(bytes.len(), max_pixels, 0), MAX_SCORE) {
        return Some((Cow::Borrowed(bytes), frame));
    }
    let frame = choose_among(
        bytes,
        candidates(bytes.len(), max_pixels, MAX_TRAILER),
        MAX_TRAILER_SCORE,
    )?;
    if let Some(body) = fields(bytes, frame) {
        return Some((Cow::Owned(body), frame));
    }
    Some((
        Cow::Borrowed(bytes),
        (frame.0, image_end(bytes, frame), frame.2, frame.3, frame.4),
    ))
}

/// Whether a frame's file is two fields, the even rows then the odd, each followed by
/// the same few bytes over (the DiMAGE Z2's 424), and if so its rows put back in order.
/// They are fields if each row of the second half matches the row of the first half it
/// would follow at least twice as well as a row a quarter of the first half away.
fn fields(bytes: &[u8], (w, h, stride, bits, packing): Frame) -> Option<Vec<u8>> {
    let rows = h / 2;
    let gap = bytes.len().checked_sub(h * stride)? / 2;
    let (first, second) = bytes.split_at_checked(rows * stride + gap)?;
    let row = |field: &[u8], y: usize| packing.unpack_row(field.get(y * stride..)?, w, bits);
    // Greens sit diagonally: a row's samples against the next row's one to the right,
    // every other one, in whichever phase pairs green with green.
    let apart = |a: &[u16], b: &[u16]| -> u64 {
        let phase = |p| a.iter().zip(&b[1..]).skip(p).step_by(2);
        (0..2)
            .map(|p| phase(p).map(|(&x, &y)| u64::from(x.abs_diff(y))).sum())
            .min()
            .unwrap_or(0)
    };
    let near = |a: &[u16], b: &[u16]| apart(a, b).min(apart(b, a));
    let (mut close, mut far) = (0, 0);
    for y in (0..rows * 3 / 4).step_by((rows / 64).max(1)) {
        let b = row(second, y)?;
        close += near(&row(first, y)?, &b);
        far += near(&row(first, y + rows / 4)?, &b);
    }
    if h % 2 != 0 || 2 * close > far {
        return None;
    }
    let mut body = Vec::with_capacity(h * stride);
    for y in 0..rows {
        body.extend_from_slice(first.get(y * stride..(y + 1) * stride)?);
        body.extend_from_slice(second.get(y * stride..(y + 1) * stride)?);
    }
    Some(body)
}

/// Where the image of a frame ends: the first row in its lower half that differs from the
/// row two above (the same filter colour) by over three times as much as the rows before
/// did; other data follows (the SJ6 LEGEND's image ends 2.3 MB before the file does).
fn image_end(bytes: &[u8], (w, h, stride, bits, packing): Frame) -> usize {
    let row = |y: usize| packing.unpack_row(bytes.get(y * stride..)?, w, bits);
    let mut recent = Vec::new();
    for y in (0..h.saturating_sub(2)).step_by(2) {
        let (Some(a), Some(b)) = (row(y), row(y + 2)) else {
            return y + 2;
        };
        let d = a
            .iter()
            .zip(&b)
            .step_by(7)
            .map(|(&p, &q)| u64::from(p.abs_diff(q)))
            .sum::<u64>();
        let before = recent.iter().rev().take(16).sum::<u64>() / recent.len().clamp(1, 16) as u64;
        if y > h / 2 && recent.len() >= 16 && d > 3 * before.max(1) {
            return y + 2;
        }
        recent.push(d);
    }
    h
}

/// [`choose`] among the frames given, refusing a best that scores over `max_score`.
fn choose_among(bytes: &[u8], frames: Vec<Frame>, max_score: u64) -> Option<Frame> {
    let mut best: Option<(u64, Frame, bool)> = None;
    for frame @ (w, h, stride, bits, packing) in frames {
        let band = h.min(16);
        let mut score = 0;
        let mut noisy = 0;
        let (mut any, mut top) = (0u16, 0u16);
        for quarter in 1..=3 {
            let first = (h - band) * quarter / 4;
            let mut v = Vec::with_capacity(w * band);
            for y in first..first + band {
                v.extend(packing.unpack_row(bytes.get(y * stride..)?, w, bits)?);
            }
            score += camera::rough_score(&v, w, band);
            noisy += usize::from(camera::looks_like_noise(&v, w, band));
            (any, top) = v.iter().fold((any, top), |(a, t), &s| (a | s, t.max(s)));
        }
        // A 16-bit dump holds fewer bits, high in its words or low: words that use all 16
        // are something else (Kodak's YUV files).
        if bits == 16 && any & 1 != 0 && top >= 1 << 14 {
            continue;
        }
        if best.is_none_or(|(s, _, _)| score < s) {
            best = Some((score, frame, noisy >= 2 || score > max_score));
        }
    }
    best.filter(|&(_, _, refused)| !refused)
        .map(|(_, frame, _)| frame)
}

/// Whether the samples show a 2x2 filter: its colours vary by different amounts, so their
/// spreads differ by a quarter or more (1.26 at least in the corpus's dumps), where a
/// misread frame or YUV read as samples spreads alike (1.12 at most); and along a row the
/// samples two apart, the nearest of one colour, differ least (at most 0.97 of those four
/// or six apart), where YUV's bytes repeat every four or six (1.6 at least).
fn filtered(data: &[u16], w: usize, h: usize) -> bool {
    let mut apart = [0u64; 3];
    for y in (h / 8..h * 7 / 8).step_by((h / 150).max(1)) {
        let row = &data[y * w..(y + 1) * w];
        for x in w / 8..(w * 7 / 8).min(w.saturating_sub(6)) {
            for (acc, d) in apart.iter_mut().zip([2, 4, 6]) {
                *acc += u64::from(row[x].abs_diff(row[x + d]));
            }
        }
    }
    if apart[0] * 5 > apart[1].min(apart[2]) * 6 {
        return false;
    }
    let mut sum = [0f64; 4];
    let mut sq = [0f64; 4];
    let mut n = 0f64;
    for y in (h / 8..(h * 7 / 8).saturating_sub(1)).step_by(2 * (h / 200).max(1)) {
        for x in (w / 8..(w * 7 / 8).saturating_sub(1)).step_by(2 * (w / 200).max(1)) {
            for (i, at) in [
                y * w + x,
                y * w + x + 1,
                (y + 1) * w + x,
                (y + 1) * w + x + 1,
            ]
            .into_iter()
            .enumerate()
            {
                let v = f64::from(data[at]);
                sum[i] += v;
                sq[i] += v * v;
            }
            n += 1.0;
        }
    }
    let spread = [0, 1, 2, 3].map(|i| {
        (sq[i] / n.max(1.0) - (sum[i] / n.max(1.0)).powi(2))
            .max(0.0)
            .sqrt()
    });
    let (lo, hi) = spread
        .iter()
        .fold((f64::INFINITY, 0f64), |(l, h), &s| (l.min(s), h.max(s)));
    hi > lo * 1.15
}

/// Black for a dump with no masked border: the level a thousandth of the samples are
/// darker than, dead ones (zero) aside.
/// shortcut: a scene with no shadows reads its darkest tone as black, until a better
/// estimate is needed.
fn floor(data: &[u16]) -> f32 {
    let mut sample: Vec<u16> = data
        .iter()
        .step_by(97)
        .copied()
        .filter(|&v| v > 0)
        .collect();
    let k = sample.len() / 1000;
    if sample.is_empty() {
        return 0.0;
    }
    sample.select_nth_unstable(k);
    f32::from(sample[k])
}

/// The area inside the masked borders: from each edge, the run of columns (or rows) that
/// stay at the darkest level, and one more where the sensor bleeds; at most a sixteenth of
/// the width and a twenty-fourth of the height a side, so a dark scene loses little.
pub(crate) fn dark_edges(data: &[u16], w: usize, h: usize) -> Rect {
    let mean = |it: &mut dyn Iterator<Item = u16>| {
        let (s, n) = it.fold((0u64, 0u64), |(s, n), v| (s + u64::from(v), n + 1));
        s as f64 / n.max(1) as f64
    };
    let cols: Vec<f64> = (0..w)
        .map(|x| mean(&mut (0..h).step_by(8).map(|y| data[y * w + x])))
        .collect();
    let rows: Vec<f64> = (0..h)
        .map(|y| mean(&mut data[y * w..(y + 1) * w].iter().step_by(8).copied()))
        .collect();
    let run = |means: &mut dyn Iterator<Item = f64>, lo: f64, cap: usize| {
        let n = means
            .take(cap)
            .take_while(|&m| m <= lo + (lo * 0.02).max(16.0))
            .count();
        if n == 0 { 0 } else { (n + 1).min(cap) }
    };
    let lo = |means: &[f64]| means.iter().copied().fold(f64::INFINITY, f64::min);
    let (lc, lr) = (lo(&cols), lo(&rows));
    let left = run(&mut cols.iter().copied(), lc, w / 16);
    let right = run(&mut cols.iter().rev().copied(), lc, w / 16);
    let top = run(&mut rows.iter().copied(), lr, h / 24);
    let bottom = run(&mut rows.iter().rev().copied(), lr, h / 24);
    // Keep the filter's phase: the area starts on an even column and row.
    let (left, top) = (left.next_multiple_of(2), top.next_multiple_of(2));
    (
        left as u32,
        top as u32,
        (w - left - right) as u32,
        (h - top - bottom) as u32,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    /// A smooth Bayer-like frame: a gradient with the filter's levels, masked columns at
    /// the left.
    fn frame(w: usize, h: usize, masked: usize) -> Vec<u16> {
        let mut v = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                // The filter's colours scaled apart, as a sensor's are.
                let level = (100 + (x * 3 + y * 2) as u16 % 500) / 10
                    * [10, 16, 16, 7][(y & 1) * 2 + (x & 1)];
                v.push(if x < masked {
                    32 + ((x + y) % 3) as u16
                } else {
                    level
                });
            }
        }
        v
    }

    /// Pack 10-bit samples as CHDK does.
    fn chdk10(samples: &[u16]) -> Vec<u8> {
        let mut bytes = Vec::new();
        let (mut acc, mut have) = (0u32, 0);
        for &s in samples {
            acc = acc << 10 | u32::from(s);
            have += 10;
            while have >= 8 {
                bytes.push((acc >> (have - 8)) as u8);
                have -= 8;
            }
        }
        bytes
            .chunks(2)
            .flat_map(|p| p.iter().rev().copied().collect::<Vec<_>>())
            .collect()
    }

    #[gtest]
    fn a_chdk_dump_finds_its_frame_and_borders() {
        let (w, h) = (480, 300);
        let samples = frame(w, h, 24);
        let raw = decode_within(&chdk10(&samples), usize::MAX).unwrap();
        expect_that!((raw.width, raw.height), eq((w, h)));
        expect_that!(raw.active_area.0, eq(26));
        expect_that!(raw.active_area.2, eq(w as u32 - 26));
    }

    #[gtest]
    fn a_packed_ten_bit_dump_reads_least_significant_first() {
        // Xiro's Xplorer V: 4320x3240 at 10 bits, least significant first, nothing else.
        let (w, h) = (480, 300);
        let samples = frame(w, h, 24);
        let bytes: Vec<u8> = samples
            .chunks(4)
            .flat_map(|g| {
                let word = g.iter().rev().fold(0u64, |a, &s| a << 10 | u64::from(s));
                word.to_le_bytes().into_iter().take(5)
            })
            .collect();
        let raw = decode_within(&bytes, usize::MAX).unwrap();
        expect_that!((raw.width, raw.height), eq((w, h)));
        expect_that!(raw.data, eq(&samples));
    }

    #[gtest]
    fn containers_and_noise_are_refused() {
        expect_that!(
            decode_within(&[0xFF, 0xD8, 0xFF, 0xE0], usize::MAX),
            err(anything())
        );
        let mut state = 0x1234_5678u32;
        let noise: Vec<u8> = (0..360 * 240 * 2)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u8
            })
            .collect();
        expect_that!(decode_within(&noise, usize::MAX), err(anything()));
    }

    #[gtest]
    fn mipi_groups_put_low_bits_last() {
        // Four 10-bit samples: high bytes, then two low bits each from the first up.
        let row = [0x12, 0x34, 0x56, 0x78, 0b11_10_01_00];
        expect_that!(
            Packing::Mipi.unpack_row(&row, 4, 10),
            some(eq(&vec![
                0x12 << 2,
                0x34 << 2 | 1,
                0x56 << 2 | 2,
                0x78 << 2 | 3
            ]))
        );
        // Two 12-bit samples in three bytes; a short last group is cut to the width.
        let row = [0xAB, 0xCD, 0x21];
        expect_that!(
            Packing::Mipi.unpack_row(&row, 2, 12),
            some(eq(&vec![0xAB1, 0xCD2]))
        );
        expect_that!(
            Packing::Mipi.unpack_row(&row, 1, 12),
            some(eq(&vec![0xAB1]))
        );
        expect_that!(Packing::Mipi.unpack_row(&row, 2, 8), none());
    }

    #[gtest]
    fn a_pi_jpeg_opens_as_its_samples_not_its_picture() -> crate::Result<()> {
        // 16x16 at 12 bits, MIPI-packed (two high bytes, then their low nibbles), BGGR.
        let mut block = vec![0u8; 32768];
        block[..4].copy_from_slice(b"BRCM");
        block[160] = 24;
        block[208] = 16;
        block[210] = 16;
        block[240] = 3;
        block[246] = 12;
        // A filter over a gradient: each channel's own spread.
        for y in 0..16u32 {
            let base = if y % 2 == 0 { [120, 30] } else { [30, 6] };
            for x in (0..16u32).step_by(2) {
                let lit = |b: u32, x: u32| (b * (16 + x + y) / 16) as u8;
                block.extend([lit(base[0], x), lit(base[1], x + 1), 0]);
            }
        }
        let mut file = vec![0xFF, 0xD8, 0xFF, 0xD9];
        file.extend(&block);
        let raw = crate::decode(&file)?;
        expect_that!(
            (raw.width, raw.height, raw.cfa.is_some()),
            eq((16, 16, true))
        );
        Ok(())
    }

    #[gtest]
    fn headers_give_their_frames() {
        // A Broadcom block: stride 8, 6x2 at 10 bits, order 3 (BGGR).
        let mut block = vec![0u8; 32768 + 8 * 2];
        block[..4].copy_from_slice(b"BRCM");
        block[160] = 8;
        block[208] = 6;
        block[210] = 2;
        block[240] = 3;
        block[246] = 10;
        let mut file = vec![0xFF, 0xD8, 0xFF, 0xD9];
        file.extend(&block);
        let (body, frame, hint) = broadcom(&file, usize::MAX).unwrap();
        expect_that!(body.len(), eq(16));
        expect_that!(frame, eq((6, 2, 8, 10, Packing::Mipi)));
        expect_that!(hint, some(eq([2, 1, 1, 0])));
        expect_that!(broadcom(&file, 11), none());

        // Kodak's: header length, 4x2, RGGB.
        let mut file = b"KodakCommonInfo".to_vec();
        file.resize(100, 0);
        file[84] = 100;
        file[88] = 4;
        file[90] = 2;
        file[92..96].copy_from_slice(b"RGGB");
        file.extend([7u8; 8]);
        let (body, frame, cfa) = kodak_header(&file, usize::MAX).unwrap();
        expect_that!(body, eq(&[7u8; 8][..]));
        expect_that!(frame, eq((4, 2, 4, 8, Packing::Msb)));
        expect_that!(cfa, some(eq(Cfa::bayer([0, 1, 1, 2]))));
        file[93] = b'X';
        expect_that!(kodak_header(&file, usize::MAX), none());
    }

    #[gtest]
    fn eight_bit_samples_expand_to_sixteen() {
        // LibRaw's readings of a Kodak C330.
        expect_that!(
            [0, 1, 70, 128, 254, 255].map(expand8),
            eq([0, 66, 4642, 10646, 64604, 65535])
        );
        expect_that!((1..256).all(|v| expand8(v) > expand8(v - 1)), eq(true));
    }

    fn le16(samples: &[u16]) -> Vec<u8> {
        samples.iter().flat_map(|s| s.to_le_bytes()).collect()
    }

    #[gtest]
    fn two_fields_are_interleaved_and_one_image_is_not() {
        let (w, h, gap) = (96, 64, [7u8; 6]);
        let image = le16(&frame(w, h, 0));
        let rows: Vec<&[u8]> = image.chunks(2 * w).collect();
        let mut stored = Vec::new();
        for parity in 0..2 {
            stored.extend(rows.iter().skip(parity).step_by(2).flat_map(|r| r.iter()));
            stored.extend(gap);
        }
        let shape = (w, h, 2 * w, 16, Packing::Le16);
        expect_that!(fields(&stored, shape), some(eq(&image)));
        let trailed = [&image[..], &gap, &gap].concat();
        expect_that!(fields(&trailed, shape), none());
    }

    #[gtest]
    fn an_image_ends_where_its_rows_stop_matching() {
        let (w, h) = (96, 64);
        let mut bytes = le16(&frame(w, h, 0));
        bytes.extend(le16(&vec![4000; w * 16]));
        expect_that!(
            image_end(&bytes, (w, h + 16, 2 * w, 16, Packing::Le16)),
            eq(h)
        );
    }

    /// A smooth luma ramp, brighter past `seam` columns, with Cb 120 and Cr 140.
    fn luma(x: usize, y: usize, seam: usize) -> u8 {
        (40 + x / 4 + y / 4 + if x >= seam { 40 } else { 0 }) as u8
    }

    /// The RGB `ycbcr` should make of luma `y` with Cb 120 and Cr 140.
    fn tinted(y: u8) -> [u16; 3] {
        let g = u16::from(y) - 1;
        [expand8(g + 12), expand8(g), expand8(g - 8)]
    }

    #[gtest]
    fn paired_chroma_drops_other_rows_and_a_seam() {
        let (w, seam) = (128, 112);
        let mut state = 0x2468_ace1u32;
        let mut noise = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as u8
        };
        let mut bytes = Vec::new();
        let mut y = 0;
        // Three blocks of 32 image rows and 16 of other data, then 16 and 8.
        for (image, other) in [(32, 16), (32, 16), (32, 16), (16, 8)] {
            for _ in 0..image {
                for x in (0..w).step_by(2) {
                    bytes.extend([luma(x, y, seam), 120, luma(x + 1, y, seam), 140]);
                }
                y += 1;
            }
            bytes.extend((0..other * 2 * w).map(|_| noise()));
        }
        let raw = ycbcr(&bytes, usize::MAX).unwrap();
        expect_that!((raw.width, raw.height, raw.cpp), eq((seam, 112, 3)));
        let at = |x: usize, y: usize| &raw.data[(y * seam + x) * 3..][..3];
        expect_that!(at(5, 100), eq(&tinted(luma(5, 100, seam))[..]));
        expect_that!(at(seam - 1, 40), eq(&tinted(luma(seam - 1, 40, seam))[..]));
    }

    #[gtest]
    fn shared_chroma_serves_two_rows() {
        let (w, h) = (128, 60);
        let mut bytes = Vec::new();
        for pair in 0..h / 2 {
            bytes.extend((0..w).map(|x| luma(x, 2 * pair, w)));
            bytes.extend((0..w / 2).flat_map(|_| [120, 140]));
            bytes.extend((0..w).map(|x| luma(x, 2 * pair + 1, w)));
        }
        let raw = ycbcr(&bytes, usize::MAX).unwrap();
        expect_that!((raw.width, raw.height, raw.cpp), eq((w, h, 3)));
        for (x, y) in [(0, 0), (7, 33), (127, 59)] {
            let i = (y * w + x) * 3;
            expect_that!(raw.data[i..i + 3], eq(&tinted(luma(x, y, w))[..]));
        }
        let mut state = 0x1357_9bdfu32;
        let noise: Vec<u8> = (0..w * h * 2)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u8
            })
            .collect();
        expect_that!(ycbcr(&noise, usize::MAX), none());
    }

    #[gtest]
    fn frames_fit_the_length_exactly() {
        let len = 3152 * 2340 * 10 / 8;
        for (w, h, stride, bits, packing) in candidates(len, usize::MAX, 0) {
            expect_that!(stride * h, eq(len));
            expect_that!(packing.row_bytes(w, bits), some(le(stride)));
        }
        expect_that!(
            candidates(len, usize::MAX, 0),
            contains(eq(&(3152, 2340, 3940, 10, Packing::Msb16)))
        );
        // With a trailer, unpadded rows only: the DiMAGE Z2's 2288 samples in 3432 bytes.
        let z2 = 3432 * 1710 + 848;
        expect_that!(
            candidates(z2, usize::MAX, 0),
            not(contains(eq(&(2288, 1710, 3432, 12, Packing::Msb32))))
        );
        let trailing = candidates(z2, usize::MAX, MAX_TRAILER);
        expect_that!(
            trailing,
            contains(eq(&(2288, 1710, 3432, 12, Packing::Msb32)))
        );
        for (w, h, stride, bits, packing) in trailing {
            expect_that!(z2 - stride * h, le(MAX_TRAILER));
            expect_that!(packing.row_bytes(w, bits), some(eq(stride)));
        }
        // A row of 2346 12-bit samples padded to 3520 bytes (Pentax Optio S4).
        expect_that!(
            candidates(3520 * 1736, usize::MAX, 0),
            contains(eq(&(2346, 1736, 3520, 12, Packing::Lsb)))
        );
    }
}
