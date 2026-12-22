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
