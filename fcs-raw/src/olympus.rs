//! Olympus (and OM System) compressed ORF: an adaptive code over a predicted value.
//!
//! Format semantics from public descriptions, checked bit for bit against LibRaw's output;
//! no code is taken from another decoder.

use crate::Result;
use crate::camera::{self, Packing};
use crate::msb_bits::Bits;
use crate::msb_lines::{area, olympus_lines, olympus_place};
use rayon::prelude::*;

/// What comes before the bit stream: seven bytes, or eight in the OM-1 Mark II's 14-bit
/// high-resolution files (its code is the same).
const PREAMBLES: [&[u8]; 2] = [&[0, 0, 0, 0, 1, 0, 0], &[0, 0, 0, 0, 0, 1, 0, 0]];

/// The `w` x `h` samples of a compressed ORF strip.
pub(crate) fn decode(data: &[u8], w: usize, h: usize) -> Result<Vec<u16>> {
    let stream = PREAMBLES
        .iter()
        .find_map(|p| data.strip_prefix(*p))
        .ok_or("this Olympus RAW compression is not supported yet")?;
    let total = area(w, h).ok_or("Olympus RAW is too large")?;
    // The stream is one chain, but a band's prediction needs only rows above it: predict
    // one band while the next is read. Both halves are proved in msb_lines.rs.
    const BAND: usize = 64;
    let band = |b: usize| (b * BAND, BAND.min(h - b * BAND));
    let bands = h.div_ceil(BAND);
    let short = || "Olympus RAW data ends early".into();
    let mut bits = Bits::new(stream);
    let mut out = vec![0i32; total];
    let (mut lines, mut next) = (Vec::new(), Vec::new());
    if bands > 0 {
        let (first, rows) = band(0);
        lines.resize(w * rows, 0);
        if !olympus_lines(&mut bits, &mut lines, w, first, rows, h) {
            return Err(short());
        }
    }
    for b in 0..bands {
        let (read, ()) = rayon::join(
            || {
                b + 1 >= bands || {
                    let (first, rows) = band(b + 1);
                    next.resize(w * rows, 0);
                    olympus_lines(&mut bits, &mut next, w, first, rows, h)
                }
            },
            || {
                let (first, rows) = band(b);
                olympus_place(&mut out, &lines, w, first, rows)
            },
        );
        if !read {
            return Err(short());
        }
        std::mem::swap(&mut lines, &mut next);
    }
    Ok(out.par_iter().map(|&v| v.clamp(0, 0xffff) as u16).collect())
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
pub(crate) mod tests {
    /// A 64x16 stream for the fuzzer's seeds.
    pub(crate) fn fuzz_strip() -> Vec<u8> {
        let samples: Vec<i32> = (0..64 * 16).map(|i| 500 + i % 64 * 3).collect();
        encode(&samples, 64, 16, PREAMBLES[0])
    }

    use super::*;
    use crate::msb_lines::{Carry, olympus_predict as predict};
    use googletest::prelude::*;
    use proptest::prelude::*;

    #[gtest]
    fn the_low_bit_count_is_the_fewest_that_hold_the_last_magnitude() {
        for magnitude in 0..=0x1ffff {
            for small in [0, 2, 3, 9] {
                let wide = if small < 3 { 2 } else { 0 };
                let mut want = 2 + wide;
                while want < 16 && (magnitude & 0xffff) as u32 >> (want + wide) != 0 {
                    want += 1;
                }
                let c = Carry {
                    magnitude,
                    average: 0,
                    small,
                };
                assert_eq!(c.bits(), want, "magnitude {magnitude} small {small}");
            }
        }
    }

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
            let mut carry = [Carry::new(); 2];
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
