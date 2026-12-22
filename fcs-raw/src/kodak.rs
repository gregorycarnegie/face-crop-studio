//! Kodak's compressed DCR (compression 65000), and the DC120's rotated rows.

use crate::Result;

/// Compression 65000: each row in blocks of up to 256 samples, read on from one block to the
/// next. A block opens with a 4-bit length per sample (rounded up to four samples), two to a
/// byte, low half first. If any length exceeds 12 the block is stored: every eight samples
/// as six 16-bit words in the file's byte order, whose low 12 bits are six samples and whose
/// top nibbles make the other two. Otherwise the differences follow, low bits first in
/// 16-bit big-endian words (two bytes on their own first when the rounded count is not a
/// multiple of eight), signed as lossless JPEG signs them, each added to the last sample of
/// its column parity in the block.
pub(crate) fn decode_65000(data: &[u8], w: usize, h: usize, little: bool) -> Result<Vec<u16>> {
    fn take<'d>(data: &'d [u8], at: &mut usize, n: usize) -> Result<&'d [u8]> {
        let bytes = data.get(*at..*at + n).ok_or("Kodak RAW data ends early")?;
        *at += n;
        Ok(bytes)
    }
    let mut at = 0usize;
    let mut out = Vec::with_capacity(w * h);
    for _ in 0..h {
        for col in (0..w).step_by(256) {
            let n = 256.min(w - col);
            let size = n.next_multiple_of(4);
            let lens: Vec<u32> = data
                .get(at..at + size / 2)
                .ok_or("Kodak RAW data ends early")?
                .iter()
                .flat_map(|&c| [c & 15, c >> 4])
                .map(u32::from)
                .collect();
            let mut block = Vec::with_capacity(size + 8);
            if lens.iter().any(|&l| l > 12) {
                for _ in (0..size).step_by(8) {
                    let words: Vec<u16> = take(data, &mut at, 12)?
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&b| {
                            if little {
                                u16::from_le_bytes(b)
                            } else {
                                u16::from_be_bytes(b)
                            }
                        })
                        .collect();
                    let top = |a: usize| {
                        words[a] >> 12 << 8 | words[a + 2] >> 12 << 4 | words[a + 4] >> 12
                    };
                    block.extend([top(0), top(1)]);
                    block.extend(words.iter().map(|v| v & 0xfff));
                }
            } else {
                at += size / 2;
                let (mut buf, mut have) = (0u64, 0u32);
                if size % 8 == 4 {
                    let b = take(data, &mut at, 2)?;
                    buf = u64::from(b[0]) << 8 | u64::from(b[1]);
                    have = 16;
                }
                let mut pred = [0i32; 2];
                for (i, &len) in lens.iter().enumerate() {
                    if have < len {
                        let b = take(data, &mut at, 4)?;
                        buf |= u64::from(u32::from_be_bytes([b[2], b[3], b[0], b[1]])) << have;
                        have += 32;
                    }
                    let mut diff = (buf & ((1 << len) - 1)) as i32;
                    buf >>= len;
                    have -= len;
                    if len > 0 && diff >> (len - 1) == 0 {
                        diff -= (1 << len) - 1;
                    }
                    pred[i & 1] += diff;
                    block.push(pred[i & 1] as u16);
                }
            }
            out.extend(&block[..n]);
        }
    }
    Ok(out)
}

/// The DC120's sensor: 848 by 976 pixels, a byte each, under a directory that says
/// 1280 by 960 (its pixels are half again as wide as tall).
pub(crate) const DC120: (usize, usize) = (848, 976);

/// The DC120's rows are each stored turned left by a multiple of the row's number, the
/// multiplier going by the row's place in fours (measured against LibRaw's reading).
pub(crate) fn dc120(data: &[u8]) -> Option<Vec<u16>> {
    const TURN: [usize; 4] = [50, 20, 25, 120];
    let (w, h) = DC120;
    let rows = data.get(..w * h)?.chunks_exact(w);
    let mut out = Vec::with_capacity(w * h);
    for (y, row) in rows.enumerate() {
        let turn = TURN[y % 4] * y % w;
        out.extend((0..w).map(|x| u16::from(row[(x + w - turn) % w])));
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use proptest::prelude::*;

    #[gtest]
    fn dc120_rows_are_turned_back() {
        let (w, h) = DC120;
        // Each row's samples count up from its own start, stored turned left.
        let mut data = vec![0u8; w * h];
        for y in [0, 1, 2, 3, 34, 975] {
            let turn = [50, 20, 25, 120][y % 4] * y % w;
            for x in 0..w {
                data[y * w + (x + w - turn) % w] = (x % 251) as u8;
            }
        }
        let out = dc120(&data).unwrap();
        for y in [0, 1, 2, 3, 34, 975] {
            let want: Vec<u16> = (0..w).map(|x| (x % 251) as u16).collect();
            expect_that!(out[y * w..(y + 1) * w], eq(&want[..]));
        }
        expect_that!(dc120(&data[1..]), none());
    }

    /// Code rows as compression 65000, storing block `k` whole when `stored[k % len]`.
    fn encode(samples: &[u16], w: usize, stored: &[bool], little: bool) -> Vec<u8> {
        let mut data = Vec::new();
        let mut k = 0;
        for row in samples.chunks(w) {
            for block in row.chunks(256) {
                let size = block.len().next_multiple_of(4);
                let mut padded = block.to_vec();
                padded.resize(size.next_multiple_of(8), 0);
                if stored[k % stored.len()] {
                    for e in padded.chunks(8) {
                        let words: Vec<u16> = (0..6)
                            .map(|j| e[2 + j] | (e[j % 2] >> (8 - 4 * (j as u16 / 2)) & 15) << 12)
                            .collect();
                        for v in words {
                            data.extend(if little {
                                v.to_le_bytes()
                            } else {
                                v.to_be_bytes()
                            });
                        }
                    }
                } else {
                    let mut pred = [0i32; 2];
                    let diffs: Vec<i32> = (0..size)
                        .map(|i| {
                            let v = i32::from(padded[i]);
                            let d = v - pred[i & 1];
                            pred[i & 1] = v;
                            d
                        })
                        .collect();
                    let lens: Vec<u32> = diffs
                        .iter()
                        .map(|d| 32 - d.unsigned_abs().leading_zeros())
                        .collect();
                    data.extend(lens.chunks(2).map(|p| (p[0] | p[1] << 4) as u8));
                    let mut bits = Vec::new();
                    for (&d, &n) in diffs.iter().zip(&lens) {
                        let v = if d < 0 { d + (1 << n) - 1 } else { d } as u32;
                        bits.extend((0..n).map(|b| v >> b & 1));
                    }
                    let mut rest = &bits[..];
                    if size % 8 == 4 {
                        let (head, tail) = rest.split_at(16.min(rest.len()));
                        let v = head.iter().enumerate().fold(0u32, |a, (b, &x)| a | x << b);
                        data.extend([(v >> 8) as u8, v as u8]);
                        rest = tail;
                    }
                    for c in rest.chunks(32) {
                        let w = c.iter().enumerate().fold(0u32, |a, (b, &x)| a | x << b);
                        data.extend([(w >> 8) as u8, w as u8, (w >> 24) as u8, (w >> 16) as u8]);
                    }
                }
                k += 1;
            }
        }
        data
    }

    proptest! {
        #[test]
        fn blocks_round_trip(
            w in 1usize..600,
            h in 1usize..3,
            seed in proptest::collection::vec(0u16..4096, 1..40),
            little in any::<bool>(),
        ) {
            let samples: Vec<u16> = (0..w * h).map(|i| seed[(i * 7 + i / 5) % seed.len()]).collect();
            let data = encode(&samples, w, &[false], little);
            prop_assert_eq!(decode_65000(&data, w, h, little).unwrap(), samples);
        }
    }

    #[gtest]
    fn stored_blocks_and_short_data() {
        // A stored block is told apart by a length over 12 among its first bytes: the first
        // byte's low half is the top of the third sample.
        let samples: Vec<u16> = (0..16)
            .map(|i| [0x111, 0x222, 0xeee, 0x333][i % 4])
            .collect();
        let data = encode(&samples, 16, &[true], false);
        expect_that!(data[0] & 15, gt(12));
        expect_that!(decode_65000(&data, 16, 1, false).unwrap(), eq(&samples));
        expect_that!(
            decode_65000(&data[..5], 16, 1, false)
                .unwrap_err()
                .to_string(),
            contains_substring("ends early")
        );
        let coded = encode(&[4000; 300], 300, &[false], true);
        expect_that!(
            decode_65000(&coded[..coded.len() - 1], 300, 1, true)
                .unwrap_err()
                .to_string(),
            contains_substring("ends early")
        );
    }
}
