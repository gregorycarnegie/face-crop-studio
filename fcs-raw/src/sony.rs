//! Sony's compressed ARW (TIFF compression 32767 at one byte a pixel). Each row is cut into
//! runs of 32 pixels, each two blocks of 16 bytes: the run's even columns, then its odd
//! ones. A block is a little-endian 128-bit word holding its 11-bit largest and smallest
//! samples, their places among the 16, and 7-bit steps above the smallest for the other 14,
//! scaled up as far as the block's range needs. Samples then pass through a curve from
//! tag 0x7010 that widens them to 14 bits.

use crate::Result;
use crate::huffman::Huffman;
use crate::msb_bits::Bits;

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
    let mut out = vec![0u16; w.checked_mul(rows).ok_or("Sony RAW is too large")?];
    let mut stream = Bits::new(data);
    let mut sum = 0i32;
    for col in (0..w).rev() {
        for row in (0..rows).step_by(2).chain((1..rows).step_by(2)) {
            let (len, cat) = table
                .decode_window(!stream.peek16())
                .ok_or("Sony RAW holds a code its table lacks")?;
            stream.consume(len);
            let n = u32::from(cat);
            let mut diff = stream.take(n) as i32;
            if n > 0 && diff < 1 << (n - 1) {
                diff -= (1 << n) - 1;
            }
            sum = (sum + diff).clamp(0, 4095);
            out[row * w + col] = sum as u16;
        }
        if stream.overran() && col > w / 4 {
            return Err("Sony RAW data ends early".into());
        }
    }
    Ok(out)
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
    for (row, src) in out.chunks_exact_mut(w).zip(data.chunks_exact(w)) {
        let runs = row.as_chunks_mut::<32>().0.iter_mut();
        for (run, bytes) in runs.zip(src.as_chunks::<32>().0) {
            for (parity, half) in bytes.as_chunks::<16>().0.iter().enumerate() {
                let samples = block(half);
                for (i, s) in samples.into_iter().enumerate() {
                    run[2 * i + parity] = curve[usize::from(s) << 1];
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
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
