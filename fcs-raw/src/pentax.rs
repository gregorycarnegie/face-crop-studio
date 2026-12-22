//! Pentax's compression 65535: lossless-JPEG-style differences under a Huffman code the
//! maker note gives (tag 0x220), each sample predicted from the one two columns left.
//!
//! Format semantics from public descriptions, checked bit for bit against LibRaw's output;
//! no code is taken from another decoder.

use crate::Result;
use crate::msb_bits::{Bits, difference};

/// The bits of a stored code: each is left-aligned in 12.
const CODE_BITS: u32 = 12;

/// The code from tag 0x220, in the maker note's byte order, as a table from the next 12
/// bits to (length, category).
fn table(tag: &[u8], little: bool) -> Option<Vec<(u8, u8)>> {
    let word = |at: usize| -> Option<u16> {
        let b: [u8; 2] = tag.get(at..at + 2)?.try_into().ok()?;
        Some(if little {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        })
    };
    let depth = usize::from((word(0)? + 12) & 15);
    let mut out = vec![(0u8, 0u8); 1 << CODE_BITS];
    for i in 0..depth {
        let code = u32::from(word(14 + 2 * i)?) & 0xfff;
        let len = u32::from(*tag.get(14 + 2 * depth + i)?);
        if !(1..=CODE_BITS).contains(&len) {
            return None;
        }
        let free = CODE_BITS - len;
        let first = (code >> free << free) as usize;
        out[first..first + (1 << free)].fill((len as u8, i as u8));
    }
    Some(out)
}

/// The `w` x `h` samples of a compressed strip, given tag 0x220.
pub(crate) fn decode(
    data: &[u8],
    w: usize,
    h: usize,
    tag: &[u8],
    little: bool,
) -> Result<Vec<u16>> {
    let codes = table(tag, little).ok_or("Pentax RAW Huffman table is damaged")?;
    let mut stream = Bits::new(data);
    let mut out = Vec::with_capacity(w * h);
    let mut up = [[0i32; 2]; 2];
    for y in 0..h {
        let mut left = [0i32; 2];
        for x in 0..w {
            let (len, n) = codes[usize::from(stream.peek16() >> (16 - CODE_BITS))];
            if len == 0 {
                return Err("Pentax RAW holds a code its table lacks".into());
            }
            stream.consume(u32::from(len));
            let diff = difference(&mut stream, u32::from(n), 0)
                .ok_or("Pentax RAW holds a code its table lacks")?;
            // The first two columns follow the samples two rows up; the rest two left.
            let v = if x < 2 {
                up[y & 1][x] += diff;
                left[x] = up[y & 1][x];
                left[x]
            } else {
                left[x & 1] += diff;
                left[x & 1]
            };
            out.push(v.clamp(0, 0xffff) as u16);
        }
        if stream.overran() && y < h * 3 / 4 {
            return Err("Pentax RAW data ends early".into());
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use proptest::prelude::*;

    /// The K10D's tag 0x220: 13 categories, big-endian.
    const K10D: &str = "000100000016002800490023004d0f000c00080000000400\
                        0a000e000f800fc00fe00ff00ff80ffc05030302020304060708090a0a";

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    /// The inverse of [`decode`] under the K10D's code.
    fn encode(samples: &[i32], w: usize, h: usize) -> Vec<u8> {
        let tag = hex(K10D);
        let (codes, lens) = (&tag[14..40], &tag[40..53]);
        let mut bits = String::new();
        let mut up = [[0i32; 2]; 2];
        for y in 0..h {
            let mut left = [0i32; 2];
            for x in 0..w {
                let v = samples[y * w + x];
                let pred = if x < 2 { up[y & 1][x] } else { left[x & 1] };
                let diff = v - pred;
                let n = 32 - diff.unsigned_abs().leading_zeros();
                let code = u16::from_be_bytes([codes[2 * n as usize], codes[2 * n as usize + 1]]);
                let len = u32::from(lens[n as usize]);
                bits += &format!("{:012b}", code)[..len as usize];
                if n > 0 {
                    let stored = if diff < 0 { diff + (1 << n) - 1 } else { diff };
                    bits += &format!("{:0w$b}", stored, w = n as usize);
                }
                if x < 2 {
                    up[y & 1][x] = v;
                    left[x] = v;
                } else {
                    left[x & 1] = v;
                }
            }
        }
        bits += "00000000";
        let mut out: Vec<u8> = (0..bits.len() / 8)
            .map(|i| u8::from_str_radix(&bits[i * 8..i * 8 + 8], 2).unwrap())
            .collect();
        out.extend([0; 8]);
        out
    }

    #[gtest]
    fn reads_the_code_from_the_tag() {
        let t = table(&hex(K10D), false).unwrap();
        // Category 3 is "00", 4 is "01", 0 is "11110", 12 is "1111111111".
        expect_that!(t[0b0000_0000_0000], eq((2, 3)));
        expect_that!(t[0b0111_1111_1111], eq((2, 4)));
        expect_that!(t[0b1111_0000_0000], eq((5, 0)));
        expect_that!(t[0b1111_1111_1100], eq((10, 12)));
        // A length past 12 bits is damage.
        let mut bad = hex(K10D);
        bad[40] = 13;
        expect_that!(table(&bad, false), none());
    }

    #[gtest]
    fn refuses_short_data_and_a_damaged_table() {
        let samples = vec![700; 64 * 16];
        let bytes = encode(&samples, 64, 16);
        expect_that!(
            decode(&bytes[..bytes.len() / 8], 64, 16, &hex(K10D), false),
            err(anything())
        );
        expect_that!(
            decode(&bytes, 64, 16, &hex(K10D)[..30], false),
            err(anything())
        );
    }

    proptest! {
        #[test]
        fn round_trips(
            (w, h, samples) in (2usize..20, 1usize..8).prop_flat_map(|(w, h)| {
                (Just(w), Just(h), proptest::collection::vec(0i32..4096, w * h))
            })
        ) {
            let bytes = encode(&samples, w, h);
            let want: Vec<u16> = samples.iter().map(|&v| v as u16).collect();
            prop_assert_eq!(decode(&bytes, w, h, &hex(K10D), false).unwrap(), want);
        }
    }
}
