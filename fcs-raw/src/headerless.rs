//! Headerless sensor dumps: CHDK's Canon CRW/CR2 files and action cameras' RAW files hold
//! nothing but samples. No table of cameras is kept: the width, height, depth and packing
//! are whichever the file's length allows that reads most like an image, the way
//! [`camera::unpack_guess`] chooses a packing, and the masked borders are read from the
//! samples.

use crate::camera::{self, Image, Packing};
use crate::dng::Raw;
use crate::geometry::Rect;
use crate::{Cfa, Result};

/// The depths and packings dumps use: CHDK packs 10, 12 and 14 bits most significant first
/// in little-endian words; action cameras write 16-bit words or packed 12-bit; Kodak's
/// compacts write bytes.
const LAYOUTS: [(u32, Packing); 9] = [
    (8, Packing::Msb),
    (10, Packing::Msb16),
    (12, Packing::Msb16),
    (14, Packing::Msb16),
    (16, Packing::Le16),
    (16, Packing::Be16),
    (10, Packing::Msb),
    (12, Packing::Msb),
    (12, Packing::Lsb),
];

/// Widest frame tried, in tenths of its height (16:9 is 17.8).
const MAX_ASPECT: usize = 18;

/// The highest score (summed over three bands) a frame may have and still be taken: the
/// right frames of the corpus's dumps score under 210,000, wrong ones over 750,000.
const MAX_SCORE: u64 = 400_000;

/// Decode a file that is nothing but samples, refusing images over `max_pixels`.
pub(crate) fn decode_within(bytes: &[u8], max_pixels: usize) -> Result<Raw> {
    let unknown = "not a RAW format fcs-raw knows";
    let (body, (w, h, stride, bits, packing), cfa, hint) =
        if let Some((body, frame, hint)) = broadcom(bytes, max_pixels) {
            (body, frame, None, hint)
        } else if bytes.starts_with(&[0xFF, 0xD8]) {
            // A JPEG is not a dump, even when its length happens to fit one (TIFFs never get
            // here).
            return Err(unknown.into());
        } else if let Some((body, frame, cfa)) = kodak_header(bytes, max_pixels) {
            (body, frame, cfa, None)
        } else {
            (bytes, choose(bytes, max_pixels).ok_or(unknown)?, None, None)
        };
    let mut data = camera::unpack_as(body, w, h, bits, packing, stride, "headerless")?;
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
        return Err("headerless file's samples show no colour filter".into());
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
    let colour = |c: &u8| match c {
        b'R' => Some(0),
        b'G' => Some(1),
        b'B' => Some(2),
        _ => None,
    };
    let letters = bytes.get(92..96)?;
    let cfa = <[u8; 4]>::try_from(letters.iter().map(colour).collect::<Option<Vec<u8>>>()?).ok()?;
    let body = bytes.get(len..)?;
    (w > 0 && w.saturating_mul(h) <= max_pixels && body.len() >= w * h)
        .then(|| (body, (w, h, w, 8, Packing::Msb), Some(Cfa::bayer(cfa))))
}

/// 8-bit dump samples are companded: linear to 64 steps of 66, then rising 2.5 times every
/// 64 to nearly 16 bits. Fitted to LibRaw's reading of Kodak's C603 within half a percent.
fn expand8(v: u16) -> u16 {
    let x = f64::from(v);
    let level = if x <= 64.0 {
        66.31 * x
    } else {
        4244.0 * 2.5f64.powf((x - 64.0) / 64.0)
    };
    level.round().min(65535.0) as u16
}

/// A frame: width, height, row stride in bytes, depth and packing.
type Frame = (usize, usize, usize, u32, Packing);

/// Samples a header located: where they start, their frame, and what it says of the filter.
type Found<'a, F> = (&'a [u8], Frame, Option<F>);

/// Every frame whose rows fill the length exactly: a height dividing it, the widest
/// even width a row holds (rows may carry a few bytes of padding), landscape and at most
/// [`MAX_ASPECT`] tenths wide.
fn candidates(len: usize, max_pixels: usize) -> Vec<Frame> {
    let mut out = Vec::new();
    for (bits, packing) in LAYOUTS {
        let mut h = 2;
        while h * h * bits as usize <= len * 8 {
            if len.is_multiple_of(h) {
                let stride = len / h;
                let mut w = (stride * 8 / bits as usize) & !1;
                while w > 0 && packing.row_bytes(w, bits).is_none_or(|n| n > stride) {
                    w -= 2;
                }
                if w >= 16
                    && packing.row_bytes(w, bits).is_some_and(|n| stride - n < 16)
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
/// one reads as noise or scores over [`MAX_SCORE`].
fn choose(bytes: &[u8], max_pixels: usize) -> Option<Frame> {
    let mut best: Option<(u64, Frame, bool)> = None;
    for frame @ (w, h, stride, bits, packing) in candidates(bytes.len(), max_pixels) {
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
            best = Some((score, frame, noisy >= 2 || score > MAX_SCORE));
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
fn dark_edges(data: &[u16], w: usize, h: usize) -> Rect {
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
        expect_that!([0, 64, 255].map(expand8), eq([0, 4244, 65370]));
        expect_that!((1..256).all(|v| expand8(v) > expand8(v - 1)), eq(true));
    }

    #[gtest]
    fn frames_fit_the_length_exactly() {
        let len = 3152 * 2340 * 10 / 8;
        for (w, h, stride, bits, packing) in candidates(len, usize::MAX) {
            expect_that!(stride * h, eq(len));
            expect_that!(packing.row_bytes(w, bits), some(le(stride)));
        }
        expect_that!(
            candidates(len, usize::MAX),
            contains(eq(&(3152, 2340, 3940, 10, Packing::Msb16)))
        );
        // A row of 2346 12-bit samples padded to 3520 bytes (Pentax Optio S4).
        expect_that!(
            candidates(3520 * 1736, usize::MAX),
            contains(eq(&(2346, 1736, 3520, 12, Packing::Lsb)))
        );
    }
}
