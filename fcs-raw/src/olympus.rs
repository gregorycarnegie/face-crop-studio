//! Olympus (and OM System) compressed ORF: an adaptive code over a predicted value.
//!
//! Format semantics from public descriptions, checked bit for bit against LibRaw's output;
//! no code is taken from another decoder.

use crate::Result;
use crate::camera::{self, Packing};
use crate::msb_bits::Bits;

/// What comes before the bit stream: seven bytes, or eight in the OM-1 Mark II's 14-bit
/// high-resolution files (its code is the same).
const PREAMBLES: [&[u8]; 2] = [&[0, 0, 0, 0, 1, 0, 0], &[0, 0, 0, 0, 0, 1, 0, 0]];

/// The state each column parity keeps along a row.
#[derive(Default, Clone, Copy)]
struct Carry {
    /// The last magnitude read.
    magnitude: i32,
    /// A running average of the differences.
    average: i32,
    /// How many small magnitudes in a row.
    small: i32,
}

impl Carry {
    /// How many low bits follow the unary part.
    fn bits(&self) -> u32 {
        let wide = if self.small < 3 { 2 } else { 0 };
        let mut n = 2 + wide;
        while n < 16 && (self.magnitude & 0xffff) >> (n + wide) != 0 {
            n += 1;
        }
        n
    }

    /// Records a magnitude and its sign; gives the difference it codes.
    fn update(&mut self, magnitude: i32, negative: bool) -> i32 {
        self.magnitude = magnitude;
        let diff = (if negative { !magnitude } else { magnitude }) + self.average;
        self.average = (diff * 3 + self.average) >> 5;
        self.small = if magnitude > 16 { 0 } else { self.small + 1 };
        diff
    }
}

/// The prediction for a sample from its same-colour neighbours (two away).
fn predict(left: Option<i32>, up: Option<i32>, corner: Option<i32>) -> i32 {
    match (left, up, corner) {
        (Some(w), Some(n), Some(nw)) => {
            if (w < nw && nw < n) || (n < nw && nw < w) {
                if (w - nw).abs() > 32 || (n - nw).abs() > 32 {
                    w + n - nw
                } else {
                    (w + n) >> 1
                }
            } else if (w - nw).abs() > (n - nw).abs() {
                w
            } else {
                n
            }
        }
        (Some(w), None, _) => w,
        (None, Some(n), _) => n,
        _ => 0,
    }
}

/// The `w` x `h` samples of a compressed ORF strip.
pub(crate) fn decode(data: &[u8], w: usize, h: usize) -> Result<Vec<u16>> {
    let stream = PREAMBLES
        .iter()
        .find_map(|p| data.strip_prefix(*p))
        .ok_or("this Olympus RAW compression is not supported yet")?;
    let mut bits = Bits::new(stream);
    let mut out = vec![0i32; w * h];
    for y in 0..h {
        let mut carry = [Carry::default(); 2];
        for x in 0..w {
            let c = &mut carry[x & 1];
            let n = c.bits();
            let head = u32::from(bits.peek16() >> 1);
            let negative = head >> 14 != 0;
            let low = (head >> 12 & 3) as i32;
            let zeros = (head & 0xfff).leading_zeros() - 20;
            let high = if zeros == 12 {
                bits.consume(15);
                bits.take(16 - n) >> 1
            } else {
                bits.consume(zeros + 4);
                zeros
            };
            let magnitude = (high << n | bits.take(n)) as i32;
            let diff = c.update(magnitude, negative);
            let at = |dy: usize, dx: usize| -> Option<i32> {
                Some(out[(y.checked_sub(dy)?) * w + x.checked_sub(dx)?])
            };
            let pred = predict(at(0, 2), at(2, 0), at(2, 2));
            out[y * w + x] = pred + (diff << 2 | low);
        }
        if bits.overran() && y < h * 3 / 4 {
            return Err("Olympus RAW data ends early".into());
        }
    }
    Ok(out.into_iter().map(|v| v.clamp(0, 0xffff) as u16).collect())
}

/// The `w` x `h` 12-bit samples of an older Olympus raw (C5050Z, SP-series) stored as two
/// fields: the even rows, then from the next 2048-byte boundary the odd rows.
pub(crate) fn fields(data: &[u8], w: usize, h: usize) -> Result<Vec<u16>> {
    let row = w * 3 / 2;
    let even = h.div_ceil(2);
    let second = (even * row).next_multiple_of(2048);
    let unpack =
        |bytes: &[u8], rows| camera::unpack_as(bytes, w, rows, 12, Packing::Msb, row, "Olympus");
    let first = unpack(data, even)?;
    let odd = unpack(
        data.get(second..).ok_or("Olympus RAW data ends early")?,
        h / 2,
    )?;
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        let (field, at) = if y % 2 == 0 {
            (&first, y / 2)
        } else {
            (&odd, y / 2)
        };
        out.extend_from_slice(&field[at * w..(at + 1) * w]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use proptest::prelude::*;

    /// MSB-first bit writer.
    #[derive(Default)]
    struct Writer {
        bytes: Vec<u8>,
        acc: u64,
        n: u32,
    }

    impl Writer {
        fn put(&mut self, v: u32, n: u32) {
            for i in (0..n).rev() {
                self.acc = self.acc << 1 | u64::from(v >> i & 1);
                self.n += 1;
                if self.n == 8 {
                    self.bytes.push(self.acc as u8);
                    (self.acc, self.n) = (0, 0);
                }
            }
        }

        fn finish(mut self) -> Vec<u8> {
            self.put(0, (8 - self.n) % 8);
            self.bytes.extend([0; 8]);
            self.bytes
        }
    }

    /// The inverse of [`decode`], for samples the code can hold, after `preamble`.
    fn encode(samples: &[i32], w: usize, h: usize, preamble: &[u8]) -> Vec<u8> {
        let mut out = Writer::default();
        out.bytes.extend(preamble);
        for y in 0..h {
            let mut carry = [Carry::default(); 2];
            for x in 0..w {
                let c = &mut carry[x & 1];
                let n = c.bits();
                let at = |dy: usize, dx: usize| -> Option<i32> {
                    Some(samples[(y.checked_sub(dy)?) * w + x.checked_sub(dx)?])
                };
                let residual = samples[y * w + x] - predict(at(0, 2), at(2, 0), at(2, 2));
                let (diff, low) = (residual >> 2, residual & 3);
                let signed = diff - c.average;
                let negative = signed < 0;
                let magnitude = if negative { !signed } else { signed };
                let high = (magnitude >> n) as u32;
                out.put(u32::from(negative), 1);
                out.put(low as u32, 2);
                if high < 12 {
                    out.put(1, high + 1);
                } else {
                    out.put(0, 12);
                    out.put(high << 1, 16 - n);
                }
                out.put(magnitude as u32 & ((1 << n) - 1), n);
                assert_eq!(c.update(magnitude, negative), diff);
            }
        }
        out.finish()
    }

    #[gtest]
    fn predicts_from_the_flatter_neighbour_or_the_gradient() {
        expect_that!(predict(None, None, None), eq(0));
        expect_that!(predict(Some(7), None, None), eq(7));
        expect_that!(predict(None, Some(9), None), eq(9));
        // The corner between the two: average when close, the gradient when far.
        expect_that!(predict(Some(10), Some(30), Some(20)), eq(20));
        expect_that!(predict(Some(10), Some(130), Some(50)), eq(90));
        expect_that!(predict(Some(10), Some(130), Some(100)), eq(40));
        // Otherwise the neighbour further from the corner.
        expect_that!(predict(Some(50), Some(30), Some(20)), eq(50));
        expect_that!(predict(Some(25), Some(90), Some(20)), eq(90));
    }

    #[gtest]
    fn refuses_a_strip_shorter_than_its_header() {
        expect_that!(decode(&[0; 3], 4, 4), err(anything()));
    }

    #[gtest]
    fn interleaves_the_two_fields() {
        // Four 2-sample rows: even rows 0x111 0x222 and 0x333 0x444, odd rows 0x555 0x666.
        let mut data = vec![0x11, 0x12, 0x22, 0x33, 0x34, 0x44];
        data.resize(2048, 0);
        data.extend([0x55, 0x56, 0x66, 0x55, 0x56, 0x66]);
        let got = fields(&data, 2, 4).unwrap();
        expect_that!(
            got,
            eq(&[0x111, 0x222, 0x555, 0x666, 0x333, 0x444, 0x555, 0x666])
        );
        expect_that!(fields(&data[..2048], 2, 4), err(anything()));
    }

    #[gtest]
    fn refuses_another_preamble() {
        let mut bytes = encode(&[5; 16], 4, 4, PREAMBLES[0]);
        bytes[5] = 1;
        expect_that!(decode(&bytes, 4, 4), err(anything()));
    }

    #[gtest]
    fn refuses_a_stream_that_ends_early() {
        let samples: Vec<i32> = (0..64 * 16).map(|i| i * 37 % 4001).collect();
        let bytes = encode(&samples, 64, 16, PREAMBLES[0]);
        expect_that!(decode(&bytes[..bytes.len() / 4], 64, 16), err(anything()));
    }

    proptest! {
        #[test]
        fn round_trips(
            (w, h, samples) in (2usize..24, 2usize..12).prop_flat_map(|(w, h)| {
                (Just(w), Just(h), proptest::collection::vec(0i32..16384, w * h))
            }),
            preamble in 0usize..2,
        ) {
            let bytes = encode(&samples, w, h, PREAMBLES[preamble]);
            let want: Vec<u16> = samples.iter().map(|&v| v as u16).collect();
            prop_assert_eq!(decode(&bytes, w, h).unwrap(), want);
        }
    }
}
