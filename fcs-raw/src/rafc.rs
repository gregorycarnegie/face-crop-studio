// Ported from craft-libs (<https://github.com/storytold/craft-libs>, crates/raw/src/rafc.rs at
// a72d6f398c5857551f483750cafea9fe45b44de8), under its MIT licence (it is MIT OR Apache-2.0).
// Modified for fcs-raw (2026): its error and limit types, and no header-only mode.
//
// MIT License
//
// Copyright (c) 2026 ArtCraft Team and the craft-libs contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Fujifilm's striped predictive RAW compression.
//!
//! Clean-room implementation: Fabian's prose description of lossless RAF compression
//! (<https://capnfabs.net/posts/fuji-raf-compression-algorithm/>) supplied the broad structure;
//! headers, colour-vector placement, predictors, contexts and adaptation were recovered
//! from sample bytes and black-box comparisons of decoded sensor arrays. No other RAW
//! decoder's source was consulted. See craft-libs' crates/raw/docs/raf-compression.md for its
//! verification.

pub(crate) use crate::raf_lines::XTRANS;
use crate::raf_lines::{self, BLOCK, Fault};
use crate::{Error, Result};

fn corrupt(why: &str) -> Error {
    Error::from(format!("Fujifilm compressed RAF: {why}"))
}

fn fault(f: Fault) -> Error {
    corrupt(match f {
        Fault::Short => "truncated entropy stream",
        Fault::Escape => "invalid residual escape",
        Fault::Range => "residual outside sample range",
        Fault::Large => "image too large",
        Fault::Quantizer => "truncated quantizer table",
    })
}

fn be16(src: &[u8], at: usize) -> Result<usize> {
    let s = src
        .get(at..at.saturating_add(2))
        .ok_or_else(|| corrupt("truncated header"))?;
    let [a, b] = s else {
        return Err(corrupt("truncated header"));
    };
    Ok(u16::from_be_bytes([*a, *b]) as usize)
}

struct Stripe<'a> {
    bytes: &'a [u8],
    quantizers: Option<&'a [u8]>,
    width: usize,
}

pub(crate) fn decode(
    src: &[u8],
    width: usize,
    height: usize,
    bits: u32,
    xtrans: bool,
) -> Result<(Vec<u16>, bool)> {
    let h = src.get(..16).ok_or_else(|| corrupt("truncated header"))?;
    if !h.starts_with(b"IS") {
        return Err(corrupt("missing compression signature"));
    }
    let flag = h
        .get(2)
        .copied()
        .ok_or_else(|| corrupt("truncated header"))?;
    if flag > 1 {
        return Err(corrupt("invalid compression flag"));
    }
    let sensor = h
        .get(3)
        .copied()
        .ok_or_else(|| corrupt("truncated header"))?;
    if sensor != if xtrans { 16 } else { 0 } {
        return Err(corrupt("compression sensor type disagrees with CFA"));
    }
    if !matches!(bits, 12 | 14 | 16) {
        return Err(format!("Fujifilm compressed RAF at {bits} bits is not supported").into());
    }
    let count = h
        .get(13)
        .copied()
        .ok_or_else(|| corrupt("truncated header"))? as usize;
    if h.get(4).copied() != Some(bits as u8)
        || be16(h, 5)? != height
        || be16(h, 9)? != width
        || count == 0
        || count != width.div_ceil(BLOCK)
        || be16(h, 7)? != count * BLOCK
        || be16(h, 11)? != BLOCK
        || height == 0
        || !height.is_multiple_of(6)
        || be16(h, 14)? != height / 6
    {
        return Err(corrupt("inconsistent compression dimensions"));
    }
    let n = width
        .checked_mul(height)
        .ok_or_else(|| corrupt("image too large"))?;
    let table_end = 16 + count * 4;
    let mut offset = table_end.div_ceil(16) * 16;
    let quantizer_start = offset;
    let quantizer_stride = (height / 6).div_ceil(16) * 16;
    if flag == 0 {
        offset += quantizer_stride * count;
        if src.get(quantizer_start..offset).is_none() {
            return Err(corrupt("truncated quantizer tables"));
        }
    }
    let mut stripes = Vec::with_capacity(count);
    for i in 0..count {
        let entry = src
            .get(16 + i * 4..20 + i * 4)
            .ok_or_else(|| corrupt("truncated stripe size table"))?;
        let [a, b, c, d] = entry else {
            return Err(corrupt("truncated stripe size table"));
        };
        let size = u32::from_be_bytes([*a, *b, *c, *d]) as usize;
        let end = offset
            .checked_add(size)
            .ok_or_else(|| corrupt("stripe size overflow"))?;
        // A file cut short leaves its last stripes short or empty: damage, as below.
        let bytes = &src[offset.min(src.len())..end.min(src.len())];
        let quantizers = if flag == 0 {
            Some(
                src.get(
                    quantizer_start + i * quantizer_stride
                        ..quantizer_start + i * quantizer_stride + height / 6,
                )
                .ok_or_else(|| corrupt("truncated quantizer table"))?,
            )
        } else {
            None
        };
        stripes.push(Stripe {
            bytes,
            quantizers,
            width: (width - i * BLOCK).min(BLOCK),
        });
        offset = end;
    }
    // The stripes are independent: a thread each (a few to a dozen).
    let decoded: Vec<(Vec<u16>, usize)> = std::thread::scope(|scope| {
        let jobs: Vec<_> = stripes
            .iter()
            .map(|s| scope.spawn(move || decode_stripe(s, height, bits, xtrans)))
            .collect();
        jobs.into_iter()
            .map(|j| j.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
            .collect::<Result<_>>()
    })?;
    if decoded.iter().all(|(_, rows)| *rows == 0) {
        return Err(corrupt("no stripe decodes"));
    }
    let partial = decoded.iter().any(|(_, rows)| *rows < height);
    let mut output = vec![0; n];
    for (i, (stripe, (data, _))) in stripes.iter().zip(&decoded).enumerate() {
        for (row, samples) in output
            .chunks_exact_mut(width)
            .zip(data.chunks_exact(stripe.width))
        {
            row.get_mut(i * BLOCK..i * BLOCK + stripe.width)
                .ok_or_else(|| corrupt("invalid stripe placement"))?
                .copy_from_slice(samples);
        }
    }
    let complete = |j: usize| decoded.get(j).is_some_and(|(_, rows)| *rows == height);
    for (i, (stripe, (_, rows))) in stripes.iter().zip(&decoded).enumerate() {
        if *rows == height {
            continue;
        }
        let (x0, x1) = (i * BLOCK, i * BLOCK + stripe.width);
        let seam = if i > 0 && complete(i - 1) {
            x0
        } else if complete(i + 1) {
            x1
        } else {
            continue;
        };
        let cut = trusted_rows(&output, width, seam, if xtrans { 6 } else { 2 }, *rows);
        for row in output.chunks_exact_mut(width).take(*rows).skip(cut) {
            row[x0..x1].fill(0);
        }
    }
    Ok((output, partial))
}

/// How many of a damaged stripe's `rows` to keep: corrupt bytes can decode for hundreds of
/// rows before a code breaks (a GFX100S II file: 150 groups of vertical streaks), so walk
/// back while the stripe's edge breaks from a complete neighbour's, 24 rows at a time.
/// `seam` is the first column right of the edge; `d` the distance between same-colour columns.
fn trusted_rows(image: &[u16], width: usize, seam: usize, d: usize, rows: usize) -> usize {
    if seam < 3 * d || seam + 3 * d > width {
        return rows;
    }
    let step =
        |x: usize, y: usize| u64::from(image[y * width + x].abs_diff(image[y * width + x + d]));
    let mut cut = rows;
    while cut >= 24 {
        let (mut across, mut beside) = (0, 0);
        for y in cut - 24..cut {
            across += (seam - d..seam).map(|x| step(x, y)).sum::<u64>();
            beside += (seam - 3 * d..seam - d)
                .chain(seam..seam + 2 * d)
                .map(|x| step(x, y))
                .sum::<u64>();
        }
        // beside has four times the pairs; in that file an intact edge measured at most 2.9
        // times their mean, the streaks 3.3 within 48 rows of their start and up to 9 later
        if across * 4 <= beside * 3 {
            break;
        }
        cut -= 6;
    }
    cut
}

/// A stripe's samples and how many of its rows they are: on damage, the rows decoded
/// before it (each six-row group is checked only as a whole).
fn decode_stripe(
    stripe: &Stripe<'_>,
    height: usize,
    bits: u32,
    xtrans: bool,
) -> Result<(Vec<u16>, usize)> {
    raf_lines::stripe(
        stripe.bytes,
        stripe.quantizers,
        stripe.width,
        height,
        bits,
        xtrans,
    )
    .map_err(fault)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raf_lines::{Bits, MASKS, even_prediction};
    use proptest::prelude::*;

    /// A one-byte stripe declaring the tallest height the header can carry fails as corrupt (its capacity hint is
    /// capped at the stripe's bits, not the declared height × 768 samples).
    #[test]
    fn a_tiny_stripe_with_a_huge_height_decodes_nothing() {
        let stripe = Stripe {
            bytes: &[0],
            quantizers: None,
            width: BLOCK,
        };
        for xtrans in [false, true] {
            let (samples, rows) = decode_stripe(&stripe, 65532, 14, xtrans).unwrap();
            assert_eq!((samples.len(), rows), (0, 0), "xtrans {xtrans}");
        }
    }

    /// Procedural zero residuals: no camera media or encoder dependency.
    fn zero_stream(bits: u32, xtrans: bool, quantizers: Option<&[u8]>) -> Vec<u8> {
        let groups = quantizers.map_or(3, <[u8]>::len);
        let mut main = [[(1u32 << (bits - 6), 1u32); 2]; 3];
        let mut fine = main;
        let mut previous = None;
        let mut stream = Vec::new();
        for group in 0..groups {
            let q = quantizers.map_or(0, |q| q[group]);
            if previous != Some(q) {
                main = [[(1u32 << (bits - 6), 1u32); 2]; 3];
                previous = Some(q);
            }
            for (pair, masks) in MASKS.iter().enumerate() {
                let width = if xtrans { 512 } else { 384 };
                for even in (0usize..width + 8).step_by(2) {
                    for (parity, column) in [(0, Some(even)), (1, even.checked_sub(7))] {
                        let Some(column) = column.filter(|&x| x < width) else {
                            continue;
                        };
                        for mask in masks {
                            if xtrans && (mask >> (column % 4)) & 1 == 0 {
                                continue;
                            }
                            let (sum, count) =
                                &mut if q == 0 { &mut main } else { &mut fine }[pair % 3][parity];
                            let k = 32 - (sum.saturating_sub(1) / *count).leading_zeros();
                            stream.push(true);
                            stream.extend(std::iter::repeat_n(false, k as usize));
                            if *count == 64 {
                                *sum /= 2;
                                *count /= 2;
                            }
                            *count += 1;
                        }
                    }
                }
            }
        }
        stream
            .chunks(8)
            .map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .fold(0, |b, (i, bit)| b | (u8::from(*bit) << (7 - i)))
            })
            .collect()
    }

    fn compressed(bits: u32, xtrans: bool, quantizers: Option<&[u8]>) -> Vec<u8> {
        let groups = quantizers.map_or(3, <[u8]>::len);
        let stream = zero_stream(bits, xtrans, quantizers);
        // Two stripes; the second is mostly padding, which must never enter the output.
        let mut out = b"IS".to_vec();
        out.extend_from_slice(&[
            u8::from(quantizers.is_none()),
            if xtrans { 16 } else { 0 },
            bits as u8,
        ]);
        for v in [groups as u16 * 6, 1536, 780, 768] {
            out.extend_from_slice(&v.to_be_bytes());
        }
        out.push(2);
        out.extend_from_slice(&(groups as u16).to_be_bytes());
        for _ in 0..2 {
            out.extend_from_slice(&(stream.len() as u32).to_be_bytes());
        }
        out.resize(32, 0);
        if let Some(q) = quantizers {
            for _ in 0..2 {
                out.extend_from_slice(q);
                out.resize(out.len() + q.len().div_ceil(16) * 16 - q.len(), 0);
            }
        }
        out.extend_from_slice(&stream);
        out.extend_from_slice(&stream);
        out
    }

    #[test]
    fn lossless_and_lossy_bayer_and_xtrans_stripes() {
        for bits in [12, 14, 16] {
            for xtrans in [false, true] {
                for q in [None, Some([2, 0, 5].as_slice())] {
                    let src = compressed(bits, xtrans, q);
                    let out = decode(&src, 780, 18, bits, xtrans).unwrap();
                    assert_eq!(out, (vec![0; 780 * 18], false));
                }
            }
        }
    }

    #[test]
    fn malformed_headers_and_truncated_entropy_are_errors() {
        let valid = compressed(14, true, Some(&[1, 2, 0]));
        for len in 0..96 {
            assert!(
                decode(&valid[..len], 780, 18, 14, true).is_err(),
                "length {len}"
            );
        }
        for at in [2, 3, 4, 5, 7, 9, 11, 13, 14] {
            let mut src = valid.clone();
            src[at] ^= 0xff;
            assert!(decode(&src, 780, 18, 14, true).is_err(), "header byte {at}");
        }
        // A stripe size past the end of the file reads as the file cut short.
        let mut src = valid.clone();
        src[16] ^= 0xff;
        assert!(decode(&src, 780, 18, 14, true).unwrap().1);
        assert!(decode(&valid, usize::MAX, usize::MAX, 14, true).is_err());
        let mut reader = Bits::new(&[0; 64]);
        assert!(reader.residual(0, 14, 16384, 41).is_err());
    }

    /// Bright streaks from row 60 of a stripe right of column 8, over a smooth ramp: kept up to the
    /// last 24 rows that still meet their neighbour, the window that first sees streaks dropped.
    #[test]
    fn rows_whose_edge_breaks_from_the_neighbour_are_not_trusted() {
        let (width, rows) = (16, 120);
        let mut image: Vec<u16> = (0..width * rows)
            .map(|i| 1000 + (i % width) as u16 * 3)
            .collect();
        for (y, row) in image.chunks_exact_mut(width).enumerate().skip(60) {
            for (x, v) in row.iter_mut().enumerate().skip(8) {
                *v = 3000 + ((x + y / 7) % 3) as u16 * 40;
            }
        }
        assert_eq!(trusted_rows(&image, width, 8, 2, rows), 60);
        assert_eq!(trusted_rows(&image, width, 8, 2, 54), 54);
        // too narrow a neighbour to judge by
        assert_eq!(trusted_rows(&image, width, 4, 2, rows), rows);
    }

    #[test]
    fn damage_keeps_the_groups_before_it() {
        let valid = compressed(14, false, Some(&[1, 2, 0]));
        let (full, partial) = decode(&valid, 780, 18, 14, false).unwrap();
        assert!(!partial);
        // The second stripe cut short by the end of the file: flagged, the first intact.
        let stream = (valid.len() - 96) / 2;
        let (out, partial) =
            decode(&valid[..valid.len() - stream / 2], 780, 18, 14, false).unwrap();
        assert!(partial);
        assert_eq!(out, full);
        // Ones where the first stripe's codes should be: an escape out of range at once.
        let mut damaged = valid.clone();
        damaged[96..96 + stream / 2].fill(0);
        let (_, partial) = decode(&damaged, 780, 18, 14, false).unwrap();
        assert!(partial);
        // With no stripe left there is no image.
        assert!(decode(&valid[..96], 780, 18, 14, false).is_err());
    }

    #[test]
    fn residual_sign_wrap_and_escape() {
        // Ordinary codes 0, 1, 2, 3 with k=2; then the escape for -8192.
        let mut stream = vec![
            true, false, false, true, false, true, true, true, false, true, true, true,
        ];
        stream.extend(std::iter::repeat_n(false, 41));
        stream.push(true);
        let escaped = 16382u32;
        stream.extend((0..14).rev().map(|i| (escaped >> i) & 1 != 0));
        let bytes: Vec<u8> = stream
            .chunks(8)
            .map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .fold(0, |b, (i, bit)| b | (u8::from(*bit) << (7 - i)))
            })
            .collect();
        let mut reader = Bits::new(&bytes);
        for delta in [0, -1, 1, -2, -8192] {
            assert_eq!(reader.residual(2, 14, 16384, 41).unwrap(), delta);
        }
        assert_eq!(even_prediction(1112, 858, 1104, 1152), 983);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]
        #[test]
        fn malformed_streams_never_panic(data in prop::collection::vec(any::<u8>(), 0..2048), quantizer in any::<u8>(), bits in prop::sample::select(vec![12,14,16]), xtrans in any::<bool>()) {
            let mut src = compressed(bits, xtrans, Some(&[quantizer]));
            let start = 64;
            src.truncate(start);
            for i in [16, 20] { src[i..i+4].copy_from_slice(&(data.len() as u32).to_be_bytes()); }
            src.extend_from_slice(&data);
            src.extend_from_slice(&data);
            let _ = decode(&src, 780, 6, bits, xtrans);
        }

        /// The word-at-a-time reader returns what reading bit by bit returns, and fails where it fails: long zero
        /// runs, the escape limit and the end of the stream included.
        #[test]
        fn bit_reader_matches_reading_bit_by_bit(
            data in prop::collection::vec(prop_oneof![3 => Just(0u8), 1 => any::<u8>()], 0..64),
            reads in prop::collection::vec((any::<bool>(), 0u32..=24, 0u32..=63), 1..200),
        ) {
            let bit = |i: usize| data.get(i / 8).map(|b| (b >> (7 - i % 8)) & 1 == 1);
            let mut at = 0usize;
            let mut reader = Bits::new(&data);
            for (prefix, n, limit) in reads {
                let expected = if prefix {
                    let mut zeros = 0;
                    loop {
                        let Some(b) = bit(at) else { break Err("truncated") };
                        at += 1;
                        if b {
                            break Ok(zeros);
                        }
                        zeros += 1;
                        if zeros > limit {
                            break Err("escape");
                        }
                    }
                } else if at + n as usize > data.len() * 8 {
                    Err("truncated")
                } else {
                    let value = (0..n as usize).fold(0, |v, i| (v << 1) | u32::from(bit(at + i) == Some(true)));
                    at += n as usize;
                    Ok(value)
                };
                let actual = if prefix { reader.zeros(limit) } else { reader.get(n) }.map_err(fault);
                match (expected, actual) {
                    (Ok(want), Ok(got)) => prop_assert_eq!(want, got),
                    (Err(want), Err(got)) => {
                        prop_assert!(got.to_string().contains(want), "{got}");
                        break;
                    }
                    (want, got) => prop_assert!(false, "expected {want:?}, got {got:?}"),
                }
            }
        }
    }
}
