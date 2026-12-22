//! Samsung's compressed SRW codecs.

use crate::Result;
use crate::phaseone::Words;

/// Compression 32770 with a table of row starts. Each row is coded alone, from its start
/// in `data`, in Phase One's bit order. Sixteen columns at a time: a direction bit, then
/// four 2-bit changes to four bit lengths (3: a new 4-bit length, 2: one shorter, 1: one
/// longer), then sixteen signed differences, the eight even columns first. The lengths
/// serve the even columns of the group's first and second halves, then the odd ones; they
/// start at 7 in the first two rows and 4 after. A difference adds to a sample above (the
/// row above for even columns, two above for odd) or, the direction bit clear, to the
/// previous group's last even or odd sample, 128 at a row's start. Last, each 2x2 block's
/// top-right and bottom-left samples trade places.
pub(crate) fn decode_v1(data: &[u8], starts: &[u32], w: usize, h: usize) -> Result<Vec<u16>> {
    if starts.len() < h {
        return Err("Samsung RAW row table is short".into());
    }
    // A last group runs past the row into the next one's first columns, which that row
    // then overwrites; the buffer has room for the very last row's.
    let mut out = vec![0u16; w * h + 16];
    for (row, &start) in starts[..h].iter().enumerate() {
        let coded = data
            .get(start as usize..)
            .ok_or("Samsung RAW row lies outside the file")?;
        let mut bits = Words::new(coded);
        let mut len = [if row < 2 { 7 } else { 4 }; 4];
        for col in (0..w).step_by(16) {
            let up = bits.take(1) == 1;
            let ops = [0; 4].map(|_| bits.take(2));
            for (l, op) in len.iter_mut().zip(ops) {
                match op {
                    3 => *l = bits.take(4),
                    2 => *l = l.wrapping_sub(1),
                    1 => *l += 1,
                    _ => {}
                }
            }
            for c in (0..16).step_by(2).chain((1..16).step_by(2)) {
                let n = len[(c & 1) << 1 | c >> 3].min(32);
                let diff = match n {
                    0 => 0,
                    n => (bits.take(n) << (32 - n)) as i32 >> (32 - n),
                };
                let i = row * w + col + c;
                let even = c % 2 == 0;
                let pred = if up {
                    i.checked_sub(if even { w } else { 2 * w })
                        .map_or(0, |j| out[j])
                } else if col > 0 {
                    out[row * w + col - if even { 2 } else { 1 }]
                } else {
                    128
                };
                out[i] = (i32::from(pred) + diff) as u16;
            }
        }
        if bits.read() > coded.len() + 8 {
            return Err("Samsung RAW data ends early".into());
        }
    }
    out.truncate(w * h);
    for row in (0..h.saturating_sub(1)).step_by(2) {
        for col in (0..w.saturating_sub(1)).step_by(2) {
            out.swap(row * w + col + 1, (row + 1) * w + col);
        }
    }
    Ok(out)
}

/// Compression 32772's code for each difference's bit length 0..=12: no table is stored in
/// the file, so these were measured, by fitting codes to LibRaw's output for the NX mini
/// until every sample of the image decoded. As (code, its length in bits).
const V2_CODES: [(u16, u8); 13] = [
    (0b11_0100, 6),
    (0b1_1011, 5),
    (0b1111, 4),
    (0b1100, 4),
    (0b000, 3),
    (0b10, 2),
    (0b01, 2),
    (0b001, 3),
    (0b1110, 4),
    (0b110_1010, 7),
    (0b1101_0110, 8),
    (0b1_1010_1110, 9),
    (0b11_0101_1110, 10),
];

/// Compression 32772: every sample a Huffman-coded difference ([`V2_CODES`], then the
/// difference's bits as lossless JPEG has them), most significant bit first. Each adds to
/// the sample two columns back; a row's first two to the first two of the row two above,
/// zero at the top.
pub(crate) fn decode_v2(data: &[u8], w: usize, h: usize) -> Result<Vec<u16>> {
    let mut lut = [(0u8, 0u8); 1024];
    for (cat, &(code, len)) in V2_CODES.iter().enumerate() {
        let first = usize::from(code) << (10 - len);
        lut[first..first + (1 << (10 - len))].fill((len, cat as u8));
    }
    // The `n` (at most 24) bits from bit `at` on, zeros past the end.
    let peek = |at: usize, n: u32| -> u32 {
        let window = (0..4).fold(0u32, |v, i| {
            v << 8 | u32::from(data.get(at / 8 + i).copied().unwrap_or(0))
        });
        ((u64::from(window) << (at % 8)) >> (32 - n)) as u32 & ((1 << n) - 1)
    };
    let mut at = 0usize;
    let mut out = Vec::with_capacity(w * h);
    let mut first = [[0i32; 2]; 2];
    let mut last = [0i32; 2];
    for row in 0..h {
        for col in 0..w {
            let (len, cat) = lut[peek(at, 10) as usize];
            if len == 0 {
                return Err("Samsung RAW has an invalid code".into());
            }
            let cat = u32::from(cat);
            let v = peek(at + usize::from(len), cat) as i32;
            at += usize::from(len) + cat as usize;
            let diff = if cat > 0 && v < 1 << (cat - 1) {
                v - (1 << cat) + 1
            } else {
                v
            };
            if col < 2 {
                first[row & 1][col] += diff;
                last[col] = first[row & 1][col];
            } else {
                last[col & 1] += diff;
            }
            out.push(last[col & 1] as u16);
        }
        if at > data.len() * 8 + 64 {
            return Err("Samsung RAW data ends early".into());
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use proptest::prelude::*;

    /// Bits first-first into little-endian 32-bit words, as [`Words`] reads them.
    #[derive(Default)]
    struct Bits(Vec<bool>);

    impl Bits {
        fn put(&mut self, n: u32, v: u32) {
            self.0.extend((0..n).rev().map(|i| v >> i & 1 == 1));
        }

        fn words(mut self) -> Vec<u8> {
            while !self.0.len().is_multiple_of(32) {
                self.0.push(false);
            }
            self.0
                .chunks(32)
                .flat_map(|w| {
                    w.iter()
                        .fold(0u32, |a, &b| a << 1 | u32::from(b))
                        .to_le_bytes()
                })
                .collect()
        }
    }

    /// Code `stored` (samples before the 2x2 swap) as the decoder reads it, choosing each
    /// group's direction and length changes from `choices`.
    fn encode(stored: &[u16], w: usize, h: usize, choices: &[u8]) -> (Vec<u8>, Vec<u32>) {
        let mut pick = choices.iter().cycle().copied();
        let (mut data, mut starts) = (Vec::new(), Vec::new());
        for row in 0..h {
            starts.push(data.len() as u32);
            let mut bits = Bits::default();
            let mut len = [if row < 2 { 7u32 } else { 4 }; 4];
            for col in (0..w).step_by(16) {
                let up = row >= 2 && pick.next().unwrap() % 2 == 1;
                let diffs: Vec<i32> = (0..16)
                    .map(|c| {
                        let i = row * w + col + c;
                        let pred = match (up, c % 2 == 0) {
                            (true, true) => stored[i - w],
                            (true, false) => stored[i - 2 * w],
                            _ if col == 0 => 128,
                            (false, true) => stored[row * w + col - 2],
                            (false, false) => stored[row * w + col - 1],
                        };
                        i32::from(stored[i]) - i32::from(pred)
                    })
                    .collect();
                // The signed width each length class needs.
                let need = [0usize, 1, 2, 3].map(|k| {
                    (0..16)
                        .filter(|&c| (c & 1) << 1 | c >> 3 == k)
                        .map(|c| match diffs[c] {
                            0 => 0,
                            d => {
                                33 - d.unsigned_abs().leading_zeros()
                                    - u32::from(d < 0 && d.unsigned_abs().is_power_of_two())
                            }
                        })
                        .max()
                        .unwrap()
                });
                bits.put(1, u32::from(up));
                // All four changes come first, then the new lengths of those that set one.
                let mut fresh = Vec::new();
                for (l, n) in len.iter_mut().zip(need) {
                    let op = match pick.next().unwrap() % 4 {
                        0 if *l >= n && *l <= 15 => 0,
                        1 if *l + 1 >= n && *l < 15 => 1,
                        2 if *l > n => 2,
                        _ => 3,
                    };
                    bits.put(2, op);
                    match op {
                        3 => {
                            *l = (u32::from(pick.next().unwrap() % 3) + n).min(15);
                            fresh.push(*l);
                        }
                        2 => *l -= 1,
                        1 => *l += 1,
                        _ => {}
                    }
                }
                for l in fresh {
                    bits.put(4, l);
                }
                for c in (0..16).step_by(2).chain((1..16).step_by(2)) {
                    let n = len[(c & 1) << 1 | c >> 3];
                    if n > 0 {
                        bits.put(n, diffs[c] as u32 & ((1 << n) - 1));
                    }
                }
            }
            data.extend(bits.words());
        }
        (data, starts)
    }

    proptest! {
        #[test]
        fn rows_round_trip(
            groups in 1usize..3,
            h in 1usize..6,
            seed in proptest::collection::vec(0u16..4096, 16),
            choices in proptest::collection::vec(any::<u8>(), 1..40),
        ) {
            let w = groups * 16;
            let stored: Vec<u16> = (0..w * h)
                .map(|i| seed[i % 16].wrapping_add((i / 16 * 37) as u16) % 4096)
                .collect();
            let (data, starts) = encode(&stored, w, h, &choices);
            let mut want = stored.clone();
            for row in (0..h.saturating_sub(1)).step_by(2) {
                for col in (0..w).step_by(2) {
                    want.swap(row * w + col + 1, (row + 1) * w + col);
                }
            }
            prop_assert_eq!(decode_v1(&data, &starts, w, h).unwrap(), want);
        }
    }

    /// Code samples as compression 32772 does, most significant bit first.
    fn encode_v2(samples: &[u16], w: usize) -> Vec<u8> {
        let mut bits = Vec::new();
        let mut put = |n: u32, v: u32| bits.extend((0..n).rev().map(|i| v >> i & 1 == 1));
        for (i, &v) in samples.iter().enumerate() {
            let (row, col) = (i / w, i % w);
            let pred = match (row < 2, col < 2) {
                (true, true) => 0,
                (false, true) => samples[i - 2 * w],
                _ => samples[i - 2],
            };
            let diff = i32::from(v) - i32::from(pred);
            let cat = 32 - diff.unsigned_abs().leading_zeros();
            let (code, len) = V2_CODES[cat as usize];
            put(u32::from(len), u32::from(code));
            put(
                cat,
                if diff < 0 {
                    (diff + (1 << cat) - 1) as u32
                } else {
                    diff as u32
                },
            );
        }
        bits.chunks(8)
            .map(|b| {
                b.iter()
                    .enumerate()
                    .fold(0u8, |a, (k, &x)| a | u8::from(x) << (7 - k))
            })
            .collect()
    }

    proptest! {
        #[test]
        fn coded_samples_round_trip(
            w in 2usize..12,
            h in 1usize..5,
            seed in proptest::collection::vec(0u16..4096, 1..30),
        ) {
            let samples: Vec<u16> = (0..w * h).map(|i| seed[i % seed.len()]).collect();
            prop_assert_eq!(decode_v2(&encode_v2(&samples, w), w, h).unwrap(), samples);
        }
    }

    #[gtest]
    fn unused_codes_and_short_data_are_refused() {
        // 1101011111 is the one 10-bit code no category has.
        expect_that!(
            decode_v2(&[0b1101_0111, 0b1100_0000], 2, 1)
                .unwrap_err()
                .to_string(),
            contains_substring("invalid code")
        );
        let data = encode_v2(&[3000; 400], 20);
        expect_that!(
            decode_v2(&data[..2], 20, 20).unwrap_err().to_string(),
            contains_substring("ends early")
        );
    }

    #[gtest]
    fn damaged_tables_and_rows_are_refused() {
        let (data, starts) = encode(&[500; 64], 16, 4, &[0]);
        expect_that!(
            decode_v1(&data, &starts[..3], 16, 4)
                .unwrap_err()
                .to_string(),
            contains_substring("table is short")
        );
        expect_that!(
            decode_v1(&data, &[0, 0, 0, 99_999], 16, 4)
                .unwrap_err()
                .to_string(),
            contains_substring("outside")
        );
        expect_that!(
            decode_v1(&data[..4], &starts, 16, 4)
                .unwrap_err()
                .to_string(),
            contains_substring("ends early")
        );
    }
}
