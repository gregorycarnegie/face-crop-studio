//! Sony's compressed ARW (TIFF compression 32767 at one byte a pixel). Each row is cut into
//! runs of 32 pixels, each two blocks of 16 bytes: the run's even columns, then its odd
//! ones. A block is a little-endian 128-bit word holding its 11-bit largest and smallest
//! samples, their places among the 16, and 7-bit steps above the smallest for the other 14,
//! scaled up as far as the block's range needs. Samples then pass through a curve from
//! tag 0x7010 that widens them to 14 bits.

pub(crate) mod arw6;
mod arw6_curve;
#[cfg(test)]
pub(crate) mod arw6_testenc;
mod lines;
mod llvc;
pub(crate) mod srf;

use crate::bits::huffman::Huffman;
use crate::bits::rows::Fault;
use crate::camera::{Image, strips};
use crate::codecs::jpeg::{self, lossless_frame};
use crate::dng::Layout;
use crate::tiff::tags::*;
use crate::tiff::{Ifd, Tiff};
use crate::{Error, Result};
use lines::sony_columns;
use rayon::prelude::*;

pub(crate) const SONY_CURVE: u16 = 0x7010;

/// Where the DSLR-A100 keeps Minolta's MRW blocks.
pub(crate) const DNG_PRIVATE_DATA: u16 = 0xc634;

/// The column-scanned format's code, measured from corpus files as Nikon's were: JPEG
/// categories under a canonical code with every bit inverted. The all-zero code never
/// occurred; it reads as no change, which zero padding then is.
const COLUMNS: ([u8; 16], &[u8]) = (
    [0, 2, 3, 1, 1, 1, 1, 1, 1, 1, 2, 0, 0, 0, 0, 0],
    &[1, 2, 0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0],
);

/// The older format of compression 32767, at no fixed size: Huffman-coded differences
/// down each column from the right, the even rows then the odd ones, under one running
/// sum. The stream holds `rows` rows (eight more than the TIFF says).
pub(crate) fn decode_columns(data: &[u8], w: usize, rows: usize) -> Result<Vec<u16>> {
    let table = Huffman::new(&COLUMNS.0, COLUMNS.1).ok_or("Sony Huffman table is invalid")?;
    // Proved in lines.rs.
    sony_columns(data, w, rows, &table).map_err(|f| {
        match f {
            Fault::Code => "Sony RAW holds a code its table lacks",
            Fault::Short => "Sony RAW data ends early",
            Fault::Size => return Error::TooLarge("Sony RAW is too large".into()),
        }
        .into()
    })
}

/// The curve: four knees from tag 0x7010 split 0..=4095 into five runs that climb by 1, 2,
/// 4, 8 and 16 a step.
pub(crate) fn curve(knees: [u16; 4]) -> Vec<u16> {
    let mut points = [0usize, 0, 0, 0, 0, 4095];
    for (p, k) in points[1..5].iter_mut().zip(knees) {
        *p = usize::from(k >> 2 & 0xfff);
    }
    let mut out: Vec<u16> = (0..=4095).collect();
    for i in 0..5 {
        for j in points[i] + 1..=points[i + 1].min(4095) {
            out[j] = out[j - 1].saturating_add(1 << i);
        }
    }
    out
}

/// One block's 16 samples, before the curve.
fn block(bytes: &[u8; 16]) -> [u16; 16] {
    let v = u128::from_le_bytes(*bytes);
    let max = (v & 0x7ff) as u16;
    let min = (v >> 11 & 0x7ff) as u16;
    let (imax, imin) = ((v >> 22 & 15) as usize, (v >> 26 & 15) as usize);
    let mut shift = 0;
    while shift < 4 && 0x80 << shift <= i32::from(max) - i32::from(min) {
        shift += 1;
    }
    let mut out = [0u16; 16];
    let mut at = 30;
    for (i, s) in out.iter_mut().enumerate() {
        *s = if i == imax {
            max
        } else if i == imin {
            min
        } else {
            // A damaged block naming one place for both reads a fifteenth step past its end.
            let step = (v.checked_shr(at).unwrap_or(0) & 0x7f) as u16;
            at += 7;
            ((step << shift) + min).min(0x7ff)
        };
    }
    out
}

/// Decode `w`x`h` samples from `data`, mapping each through `curve`.
pub(crate) fn decode(data: &[u8], w: usize, h: usize, curve: &[u16]) -> Result<Vec<u16>> {
    if !w.is_multiple_of(32) || data.len() < w.saturating_mul(h) || curve.len() < 4096 {
        return Err("Sony compressed RAW is shorter than its rows".into());
    }
    let mut out = vec![0u16; w * h];
    // Rows are coded independently.
    out.par_chunks_exact_mut(w)
        .zip(data.par_chunks_exact(w))
        .for_each(|(row, src)| {
            let runs = row.as_chunks_mut::<32>().0.iter_mut();
            for (run, bytes) in runs.zip(src.as_chunks::<32>().0) {
                for (parity, half) in bytes.as_chunks::<16>().0.iter().enumerate() {
                    let samples = block(half);
                    for (i, s) in samples.into_iter().enumerate() {
                        run[2 * i + parity] = curve[usize::from(s) << 1];
                    }
                }
            }
        });
    Ok(out)
}

/// Lossless tiles whose JPEG holds each 2x2 filter quad as one four-component sample, half
/// the tile's width and height (Sony); `None` when the first tile is not laid out so.
pub(crate) fn quad_tiles(
    tiff: &Tiff,
    layout: &Layout,
    w: usize,
    h: usize,
) -> Result<Option<Vec<u16>>> {
    let tile = |t: usize| -> Result<&[u8]> {
        let (start, len) = (layout.offsets[t] as usize, layout.counts[t] as usize);
        start
            .checked_add(len)
            .and_then(|end| tiff.bytes.get(start..end))
            .ok_or_else(|| "RAW tile lies outside the file".into())
    };
    let (tw, th) = (layout.tile_w, layout.tile_h);
    if lossless_frame(tile(0)?) != Some((th / 2, tw / 2, 4, 1)) || tw % 2 == 1 || th % 2 == 1 {
        return Ok(None);
    }
    let mut data = vec![0u16; w * h];
    layout.each_tile(&mut data, 1, |t, lines, scratch| {
        jpeg::lossless_runs(tile(t)?, tw * th..=tw * th, false, scratch, |at, run| {
            let rows = lines.chunks_mut(2).skip(at / (2 * tw));
            for (quads, pair) in run.chunks_exact(2 * tw).zip(rows) {
                for (c, line) in pair.iter_mut().enumerate() {
                    let ends = quads
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|q| [q[2 * c], q[2 * c + 1]]);
                    for (out, two) in line.chunks_mut(2).zip(ends) {
                        out.copy_from_slice(&two[..out.len()]);
                    }
                }
            }
        })
    })?;
    Ok(Some(data))
}

/// Sony's DSLR-A100: its SubIFDs tag points at the column-scanned samples themselves, and
/// DNGPrivateData at Minolta's blocks ("\0MRI", then named blocks, little-endian lengths),
/// whose "\0PRD" holds an 8-byte version and then the sensor's height and width.
pub(crate) fn a100(tiff: &Tiff, ifd0: &Ifd, max_pixels: usize) -> Result<Image> {
    let none = "SONY file has no raw image fcs-raw can find";
    // Four BYTEs holding a pointer in the file's byte order.
    let at = match tiff.bytes_of(ifd0, DNG_PRIVATE_DATA)? {
        Some(&[a, b, c, d]) if tiff.little => u32::from_le_bytes([a, b, c, d]),
        Some(&[a, b, c, d]) => u32::from_be_bytes([a, b, c, d]),
        _ => return Err(none.into()),
    } as usize;
    let blocks = tiff
        .bytes
        .get(at..)
        .filter(|b| b.starts_with(b"\0MRI"))
        .ok_or(none)?;
    let mut p = 8;
    let prd = loop {
        let name = blocks.get(p..p + 4).ok_or(none)?;
        let len = blocks.get(p + 4..p + 8).ok_or(none)?;
        let len = u32::from_le_bytes([len[0], len[1], len[2], len[3]]);
        if name == b"\0PRD" {
            break blocks.get(p + 8..p + 8 + len as usize).ok_or(none)?;
        }
        p += 8 + len as usize;
    };
    let word = |i: usize| {
        prd.get(i..i + 2)
            .map(|b| usize::from(u16::from_le_bytes([b[0], b[1]])))
    };
    let (rows, w) = (word(8).ok_or(none)?, word(10).ok_or(none)?);
    if w == 0 || rows == 0 || w.saturating_mul(rows) > max_pixels {
        return Err(Error::size("SONY RAW", w, rows, max_pixels));
    }
    let data = tiff
        .bytes
        .get(tiff.uint(ifd0, SUB_IFDS)? as usize..)
        .ok_or(none)?;
    Ok(Image {
        width: w,
        height: rows,
        data: decode_columns(data, w, rows)?,
        cfa: None,
        hint: None,
        area: (0, 0, w as u32, rows as u32),
        crop: (0, 0, w as u32, rows as u32),
        black: None,
        white: Some(4095.0),
    })
}

/// The `w`x`h` samples of a directory in Sony's block code, through its curve.
pub(crate) fn blocks(tiff: &Tiff, raw: &Ifd, ifd0: &Ifd, w: usize, h: usize) -> Result<Vec<u16>> {
    // Without the tag, knees at the top leave the curve the identity.
    let knees = [raw, ifd0]
        .into_iter()
        .find_map(|ifd| {
            let k = tiff.get(ifd, SONY_CURVE).ok()??;
            Some([k.first()?, k.get(1)?, k.get(2)?, k.get(3)?].map(|&v| v as u16))
        })
        .unwrap_or([0x3ffc; 4]);
    decode(&strips(tiff, raw)?, w, h, &curve(knees))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::msb::Bits;
    use googletest::prelude::*;
    use proptest::prelude::*;

    /// A block of `max`, `min` at their places, and `steps` for the rest.
    fn pack(max: u16, min: u16, imax: usize, imin: usize, steps: &[u8; 14]) -> [u8; 16] {
        let mut v = u128::from(max) | u128::from(min) << 11;
        v |= (imax as u128) << 22 | (imin as u128) << 26;
        for (k, &s) in steps.iter().enumerate() {
            v |= u128::from(s & 0x7f) << (30 + 7 * k);
        }
        v.to_le_bytes()
    }

    #[gtest]
    fn a_block_scales_its_steps_to_its_range() {
        let steps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 127];
        // A range of 300 needs steps of 4 (shift 2) to reach it.
        let got = block(&pack(1300, 1000, 3, 0, &steps));
        expect_that!(got[0], eq(1000));
        expect_that!(got[3], eq(1300));
        expect_that!(got[1], eq(1000));
        expect_that!(got[2], eq(1004));
        expect_that!(got[4], eq(1008));
        // The last step overshoots the 11-bit ceiling only when the range allows it.
        expect_that!(got[15], eq(1000 + (127 << 2)));
        let narrow = block(&pack(1100, 1000, 15, 14, &steps));
        expect_that!(narrow[1], eq(1001));
        expect_that!(narrow[13], eq(1000 + 127));
    }

    #[gtest]
    fn steps_saturate_at_eleven_bits() {
        let got = block(&pack(2047, 100, 0, 1, &[127; 14]));
        expect_that!(got[2], eq(2047));
    }

    #[gtest]
    fn the_curve_climbs_faster_past_each_knee() {
        // Knees at 1000, 2000, 3000 and 3500 (given four times larger).
        let c = curve([4000, 8000, 12000, 14000]);
        expect_that!(c[1000], eq(1000));
        expect_that!(c[1001], eq(1002));
        expect_that!(c[2001], eq(1000 + 2000 + 4));
        expect_that!(c[4095], eq(1000 + 2000 + 4000 + 4000 + 595 * 16));
    }

    proptest! {
        #[test]
        fn runs_interleave_their_two_blocks(seed in any::<[u8; 32]>()) {
            let w = 32;
            let identity: Vec<u16> = (0..8192).collect();
            let got = decode(&seed, w, 1, &identity).unwrap();
            let even = block(seed[..16].try_into().unwrap());
            let odd = block(seed[16..].try_into().unwrap());
            for i in 0..16 {
                prop_assert_eq!(got[2 * i], even[i] << 1);
                prop_assert_eq!(got[2 * i + 1], odd[i] << 1);
            }
        }
    }

    proptest! {
        #[test]
        fn columns_round_trip(samples in prop::collection::vec(0u16..4096, 5 * 6)) {
            let (w, rows) = (5, 6);
            // The canonical codes, every bit inverted.
            let (counts, symbols) = COLUMNS;
            let (mut code, mut k, mut codes) = (0u32, 0, Vec::new());
            for (l, &c) in counts.iter().enumerate() {
                for _ in 0..c {
                    codes.push((symbols[k], !code & ((1 << (l + 1)) - 1), l as u32 + 1));
                    code += 1;
                    k += 1;
                }
                code <<= 1;
            }
            let mut bits: Vec<bool> = Vec::new();
            let mut put = |v: u32, n: u32| bits.extend((0..n).rev().map(|i| v >> i & 1 == 1));
            let mut prev = 0i32;
            for col in (0..w).rev() {
                for row in (0..rows).step_by(2).chain((1..rows).step_by(2)) {
                    let d = i32::from(samples[row * w + col]) - prev;
                    prev += d;
                    let n = 32 - d.unsigned_abs().leading_zeros();
                    let &(_, c, len) = codes.iter().find(|c| u32::from(c.0) == n).unwrap();
                    put(c, len);
                    put(if d < 0 { (d + (1 << n) - 1) as u32 } else { d as u32 }, n);
                }
            }
            let bytes: Vec<u8> = bits
                .chunks(8)
                .map(|c| c.iter().enumerate().fold(0, |b, (i, &x)| b | u8::from(x) << (7 - i)))
                .collect();
            prop_assert_eq!(decode_columns(&bytes, w, rows).unwrap(), samples);
        }
    }

    #[gtest]
    fn a_column_table_matches_the_measured_codes() {
        // As the stream showed them: category 2 is 10, 0 is 011, 12 is ten zeros then 1.
        let mut stream = Bits::new(&[0b1001_1000, 0b0000_0001, 0]);
        let table = Huffman::new(&COLUMNS.0, COLUMNS.1).unwrap();
        let (len, cat) = table.decode_window(!stream.peek16()).unwrap();
        expect_that!((len, cat), eq((2, 2)));
        stream.consume(len);
        let (len, cat) = table.decode_window(!stream.peek16()).unwrap();
        expect_that!((len, cat), eq((3, 0)));
        stream.consume(len);
        expect_that!(table.decode_window(!stream.peek16()), some(eq((11, 12))));
    }

    #[gtest]
    fn short_data_is_refused() {
        let c = curve([0; 4]);
        expect_that!(decode(&[0; 31], 32, 1, &c), err(anything()));
        expect_that!(decode(&[0; 30], 30, 1, &c), err(anything()));
    }
}
