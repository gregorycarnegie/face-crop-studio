//! Pentax's compression 65535: lossless-JPEG-style differences under a Huffman code the
//! maker note gives (tag 0x220), each sample predicted from the one two columns left.
//!
//! Format semantics from public descriptions, checked bit for bit against LibRaw's output;
//! no code is taken from another decoder.

mod lines;

use crate::bits::chain_runs::{Far, Steps};
use crate::bits::chains::{self, Stored};
use crate::bits::msb::steps;
use crate::bits::rows::Fault;
use crate::camera::strips;
use crate::tiff::tags::*;
use crate::tiff::{Ifd, Tiff};
use crate::{Error, Result};
use lines::{pentax, pentax_row, pentax_table};
use rayon::prelude::*;

pub(crate) const PENTAX_HUFFMAN: u16 = 0x220;

/// The `w` x `h` samples of a compressed strip, given tag 0x220; the loop is proved in
/// lines.rs.
pub(crate) fn decode(
    data: &[u8],
    w: usize,
    h: usize,
    tag: &[u8],
    little: bool,
) -> Result<Vec<u16>> {
    let codes = pentax_table(tag, little).ok_or("Pentax RAW Huffman table is damaged")?;
    if let Some(out) = on_every_core(data, w, h, &codes) {
        return Ok(out);
    }
    pentax(data, w, h, &codes).map_err(|f| {
        match f {
            Fault::Code => "Pentax RAW holds a code its table lacks",
            Fault::Short => "Pentax RAW data ends early",
            Fault::Size => return Error::TooLarge("Pentax RAW is too large".into()),
        }
        .into()
    })
}

/// What [`pentax`] reads of an undamaged stream, its differences read on every core and its
/// rows rebuilt from them; `None` for any other.
fn on_every_core(data: &[u8], w: usize, h: usize, codes: &Vec<(u8, u8)>) -> Option<Vec<u16>> {
    let total = w.checked_mul(h).filter(|&n| n > 0)?;
    let steps = steps(codes);
    let table = Steps {
        steps: vec![&steps],
        far: Far::Pentax(codes),
    };
    let n = w.min(2);
    let mut out = vec![0u16; total];
    let mut left = &mut out[..];
    // Those of the next row's kind, then of the other's.
    let mut up = [[0i32; 2]; 2];
    let whole = chains::rows(&table, Stored::Plain(data), total, w, |count, diffs| {
        // Each row's first two samples add up down the image, even rows and odd ones apart.
        let mut starts = Vec::with_capacity(count);
        for first in diffs.columns(count, w, n).chunks_exact(n) {
            for (v, &d) in up[0].iter_mut().zip(first) {
                *v = v.wrapping_add(i32::from(d));
            }
            starts.push(up[0]);
            up.swap(0, 1);
        }
        let rows = left.split_off_mut(..count * w)?;
        rows.par_chunks_exact_mut(w)
            .zip(starts)
            .enumerate()
            .for_each(|(y, (row, start))| {
                diffs.copy(y * w, row);
                pentax_row(row, start);
            });
        Some(())
    })?;
    // Data that runs out before three quarters down is damaged.
    (whole >= h * 3 / 4 * w).then_some(out)
}

/// Pentax's maker note: "AOC\0" and a byte order, then a directory whose offsets count
/// from the file's start; or "PENTAX \0" and a byte order, offsets from the note's start.
pub(crate) fn note<'a>(tiff: &Tiff<'a>, ifd0: &Ifd) -> Option<(Tiff<'a>, Ifd)> {
    let exif = tiff.ifd(tiff.uint(ifd0, EXIF_IFD).ok()? as usize).ok()?;
    let (at, note) = tiff.bytes_at(&exif, MAKER_NOTE).ok()??;
    let (bytes, order, first_ifd) = if note.starts_with(b"AOC\0") {
        (tiff.bytes, note.get(4..6)?, at + 6)
    } else if note.starts_with(b"PENTAX \0") {
        (note, note.get(8..10)?, 10)
    } else {
        return None;
    };
    let inner = Tiff {
        bytes,
        little: order == b"II",
        first_ifd,
    };
    let ifd = inner.ifd(first_ifd).ok()?;
    Some((inner, ifd))
}

/// The `w`x`h` samples of a directory of compression 65535.
pub(crate) fn samples(tiff: &Tiff, ifd0: &Ifd, raw: &Ifd, w: usize, h: usize) -> Result<Vec<u16>> {
    let (note, ifd) = note(tiff, ifd0).ok_or("Pentax compressed RAW lacks its maker note")?;
    let table = note
        .bytes_of(&ifd, PENTAX_HUFFMAN)?
        .ok_or("Pentax compressed RAW lacks its Huffman table")?;
    decode(&strips(tiff, raw)?, w, h, table, note.little)
}

#[cfg(test)]
pub(crate) mod tests {
    /// A 64x16 stream and the Huffman tag it is coded under, for the fuzzer's seeds.
    pub(crate) fn fuzz_strip(h: usize, step: i32) -> (Vec<u8>, Vec<u8>) {
        let samples: Vec<i32> = (0..64 * h as i32).map(|i| 700 + i * step % 192).collect();
        (encode(&samples, 64, h), hex(K10D))
    }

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
        let t = pentax_table(&hex(K10D), false).unwrap();
        // Category 3 is "00", 4 is "01", 0 is "11110", 12 is "1111111111".
        expect_that!(t[0b0000_0000_0000], eq((2, 3)));
        expect_that!(t[0b0111_1111_1111], eq((2, 4)));
        expect_that!(t[0b1111_0000_0000], eq((5, 0)));
        expect_that!(t[0b1111_1111_1100], eq((10, 12)));
        // A length past 12 bits is damage.
        let mut bad = hex(K10D);
        bad[40] = 13;
        expect_that!(pentax_table(&bad, false), none());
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
