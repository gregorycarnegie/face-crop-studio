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

pub(crate) use crate::camera::fuji::raf_lines::XTRANS;
use crate::camera::fuji::raf_lines::{BLOCK, Groups, place};
use crate::{Error, Result};

fn corrupt(why: &str) -> Error {
    Error::from(format!("Fujifilm compressed RAF: {why}"))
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
        return Err(Error::Unsupported(format!(
            "Fujifilm compressed RAF at {bits} bits is not supported"
        )));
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
        .ok_or_else(|| Error::TooLarge("Fujifilm compressed RAF: image too large".into()))?;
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
    // Each stripe's own part of every row.
    let mut output = vec![0; n];
    let mut parts: Vec<Vec<&mut [u16]>> =
        stripes.iter().map(|_| Vec::with_capacity(height)).collect();
    for row in output.chunks_exact_mut(width) {
        for (part, rows) in row.chunks_mut(BLOCK).zip(&mut parts) {
            rows.push(part);
        }
    }
    // The stripes are independent: a thread each (a few to a dozen).
    let decoded: Vec<usize> = std::thread::scope(|scope| {
        let jobs: Vec<_> = stripes
            .iter()
            .zip(parts)
            .map(|(s, rows)| scope.spawn(move || decode_stripe(s, rows, bits, xtrans)))
            .collect();
        jobs.into_iter()
            .map(|j| j.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
            .collect()
    });
    if decoded.iter().all(|rows| *rows == 0) {
        return Err(corrupt("no stripe decodes"));
    }
    let partial = decoded.iter().any(|rows| *rows < height);
    let complete = |j: usize| decoded.get(j).is_some_and(|rows| *rows == height);
    for (i, (stripe, rows)) in stripes.iter().zip(&decoded).enumerate() {
        if *rows == height {
            continue;
        }
        let (x0, x1) = (i * BLOCK, i * BLOCK + stripe.width);
        let seams: Vec<usize> = [
            (i > 0 && complete(i - 1)).then_some(x0),
            complete(i + 1).then_some(x1),
        ]
        .into_iter()
        .flatten()
        .collect();
        let cut = trusted_rows(&output, width, &seams, if xtrans { 6 } else { 2 }, *rows);
        for row in output.chunks_exact_mut(width).take(*rows).skip(cut) {
            row[x0..x1].fill(0);
        }
    }
    Ok((output, partial))
}

/// How many of a damaged stripe's `rows` to keep: corrupt bytes can decode for hundreds of
/// rows before a code breaks (a GFX100S II file: 150 groups of vertical streaks), so walk
/// back while the stripe's edges break from its complete neighbours', 24 rows at a time.
/// `seams` are the first columns right of those edges; `d` the distance between same-colour
/// columns. With two, both must break: a real edge lies on one stripe boundary now and then
/// (a test chart's patch on the X-T4's), on both of one stripe's almost never. Measured on
/// the corpus's 46 intact compressed RAFs as if each stripe failed at every group: with two
/// seams no rollback past 12 rows; with one (an edge stripe, or a damaged neighbour) 0.0-2.3%
/// of failure points lose rows, up to 252 on X-Trans, 48 on Bayer. So one seam on X-Trans
/// rolls back at most 48 rows; on Bayer it stays unbounded, as corruption trials there decode
/// thousands of rows of garbage and no intact file lost more than 48.
fn trusted_rows(image: &[u16], width: usize, seams: &[usize], d: usize, rows: usize) -> usize {
    let seams: Vec<usize> = seams
        .iter()
        .copied()
        .filter(|&s| s >= 3 * d && s + 3 * d <= width)
        .collect();
    if seams.is_empty() {
        return rows;
    }
    let step =
        |x: usize, y: usize| u64::from(image[y * width + x].abs_diff(image[y * width + x + d]));
    let breaks = |seam: usize, y0: usize| {
        let (mut across, mut beside) = (0, 0);
        for y in y0..y0 + 24 {
            across += (seam - d..seam).map(|x| step(x, y)).sum::<u64>();
            beside += (seam - 3 * d..seam - d)
                .chain(seam..seam + 2 * d)
                .map(|x| step(x, y))
                .sum::<u64>();
        }
        // beside has four times the pairs; on the GFX100S II an intact edge measured at most
        // 2.9 times their mean, the streaks 3.3 within 48 rows of their start and up to 9 later
        across * 4 > beside * 3
    };
    let floor = if seams.len() == 1 && d == 6 {
        rows.saturating_sub(48)
    } else {
        0
    };
    let mut cut = rows;
    while cut >= 24 && cut > floor && seams.iter().all(|&s| breaks(s, cut - 24)) {
        cut -= 6;
    }
    cut
}

/// Decodes a stripe into its part of the image's rows, and returns how many of them it filled:
/// on damage, those before it (each six-row group is checked only as a whole).
fn decode_stripe(stripe: &Stripe<'_>, mut rows: Vec<&mut [u16]>, bits: u32, xtrans: bool) -> usize {
    let mut groups = Groups::new(stripe.bytes, bits, xtrans);
    // Six columns of the image are this many of each colour line.
    let (stride, step) = (groups.size + 2, if xtrans { 4 } else { 3 });
    for (i, group) in rows.as_chunks_mut::<6>().0.iter_mut().enumerate() {
        let near = stripe.quantizers.map_or(0, |q| q[i]);
        if !groups.next(u32::from(near)) {
            return 6 * i;
        }
        for (y, row) in group.iter_mut().enumerate() {
            let lines: [&[u16]; 6] =
                std::array::from_fn(|x| &groups.buf[place(xtrans, y, x, stride)..]);
            for (k, six) in row.chunks_mut(6).enumerate() {
                for (out, line) in six.iter_mut().zip(lines) {
                    *out = line[k * step];
                }
            }
        }
    }
    rows.len()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::camera::fuji::raf_lines::{Bits, Fault, MASKS, even_prediction};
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
            let rows = std::iter::repeat_with(|| &mut [][..]).take(65532).collect();
            assert_eq!(
                decode_stripe(&stripe, rows, 14, xtrans),
                0,
                "xtrans {xtrans}"
            );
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

    pub(crate) fn compressed(bits: u32, xtrans: bool, quantizers: Option<&[u8]>) -> Vec<u8> {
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
        assert_eq!(reader.code(0, 14, 41), u32::MAX);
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
        assert_eq!(trusted_rows(&image, width, &[8], 2, rows), 60);
        assert_eq!(trusted_rows(&image, width, &[8], 2, 54), 54);
        // too narrow a neighbour to judge by, or none
        assert_eq!(trusted_rows(&image, width, &[4], 2, rows), rows);
        assert_eq!(trusted_rows(&image, width, &[], 2, rows), rows);
    }

    /// Three 24-column stripes of textured ramp, 150 rows; the middle one's columns from
    /// `onset` set to `streak(x, y)` when it is given, and a vertical step of `edge` on the
    /// boundary at column 24.
    fn three_stripes(onset: usize, edge: u16, streak: Option<fn(usize, usize) -> u16>) -> Vec<u16> {
        (0..72 * 150)
            .map(|i| {
                let (x, y) = (i % 72, i / 72);
                let texture = ((x * 7919 + y * 104_729) % 23) as u16;
                match streak {
                    Some(f) if y >= onset && (24..48).contains(&x) => f(x, y),
                    _ => 1000 + x as u16 * 3 + texture + if x >= 24 { edge } else { 0 },
                }
            })
            .collect()
    }

    proptest! {
        /// Streaks from any group, decoding on for up to 60 rows: rolled back to within one
        /// window of their start, never into the rows before it, Bayer or X-Trans.
        #[test]
        fn streaks_on_both_edges_roll_back_to_their_start(
            group in 4usize..18,
            more in 0usize..11,
            d in prop::sample::select(vec![2usize, 6]),
        ) {
            let onset = group * 6;
            let rows = (onset + more * 6).min(150);
            let image = three_stripes(onset, 0, Some(|x, y| 3000 + ((x + y / 7) % 3) as u16 * 40));
            let cut = trusted_rows(&image, 72, &[24, 48], d, rows);
            prop_assert!(onset <= cut && cut <= onset + 24 && cut <= rows, "{onset} {rows} {cut}");
        }
    }

    /// A real step on one stripe boundary looks like damage there; with the far boundary
    /// intact the stripe keeps its rows, with that boundary alone it cannot tell.
    #[test]
    fn a_real_edge_on_one_boundary_is_not_damage_when_the_other_agrees() {
        let image = three_stripes(150, 2000, None);
        for d in [2, 6] {
            assert_eq!(trusted_rows(&image, 72, &[24, 48], d, 120), 120);
            assert!(trusted_rows(&image, 72, &[24], d, 120) < 120);
        }
        // One X-Trans seam rolls back at most 48 rows.
        assert_eq!(trusted_rows(&image, 72, &[24], 6, 120), 72);
        // Streaks that meet the right neighbour are not rolled back either.
        let image = three_stripes(
            60,
            0,
            Some(|x, y| {
                if x < 36 {
                    3000
                } else {
                    1000 + x as u16 * 3 + ((x * 7919 + y * 104_729) % 23) as u16
                }
            }),
        );
        assert_eq!(trusted_rows(&image, 72, &[24, 48], 2, 120), 120);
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
    fn residual_codes_and_escape() {
        // Ordinary codes 0, 1, 2, 3 with k=2; then the escape for 16383.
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
        for code in [0, 1, 2, 3, 16383] {
            assert_eq!(reader.code(2, 14, 41), code);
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
                        let Some(b) = bit(at) else { break Err(Fault::Short) };
                        at += 1;
                        if b {
                            break Ok(zeros);
                        }
                        zeros += 1;
                        if zeros > limit {
                            break Err(Fault::Escape);
                        }
                    }
                } else if at + n as usize > data.len() * 8 {
                    Err(Fault::Short)
                } else {
                    let value = (0..n as usize).fold(0, |v, i| (v << 1) | u32::from(bit(at + i) == Some(true)));
                    at += n as usize;
                    Ok(value)
                };
                let actual = if prefix { reader.zeros(limit) } else { reader.get(n) };
                match (expected, actual) {
                    (Ok(want), Ok(got)) => prop_assert_eq!(want, got),
                    (Err(want), Err(got)) => {
                        prop_assert_eq!(want, got);
                        break;
                    }
                    (want, got) => prop_assert!(false, "expected {want:?}, got {got:?}"),
                }
            }
        }
    }
}
