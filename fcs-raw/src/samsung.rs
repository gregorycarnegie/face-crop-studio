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

/// Compression 32773's stream: a 14-byte header (option bits at byte 9, a starting value
/// at bytes 12-13), then rows in Phase One's bit order, each from the next 16-byte boundary.
/// A row runs in 16-column blocks, even columns then odd (the other way round on odd rows),
/// and blocks past the last whole one are not coded. A block may change the step every 64
/// columns, the predictor and the four bit lengths of its quarters; a difference is scaled
/// by the step and added to the predictor: the previous block's last sample of the colour,
/// or the mean of two of the colour's samples above (`V3_PICKS`). Samples are held to
/// `bits`.
pub(crate) fn decode_v3(data: &[u8], w: usize, h: usize, bits: u32) -> Result<Vec<u16>> {
    let top = (1i64 << bits.min(16)) - 1;
    let short = "Samsung RAW data ends early";
    let header = data.get(..14).ok_or(short)?;
    let opt = header[9];
    let init = i64::from(u16::from_le_bytes([header[12], header[13]]));
    let mut out = vec![0u16; w * h];
    let mut at = 14usize;
    for row in 0..h {
        at = at.next_multiple_of(16);
        let coded = data.get(at..).ok_or(short)?;
        let mut bits = Words::new(coded);
        let mut step = 0i64;
        let mut mode = 7usize;
        // The last two lengths given to each of three kinds of quarter.
        let mut history = [[if row < 2 { 7u32 } else { 4 }; 2]; 3];
        let mut len = [history[0][0]; 4];
        for tab in (0..(w + 1).saturating_sub(16)).step_by(16) {
            if opt & 4 == 0 && tab % 64 == 0 {
                step = match bits.take(2) {
                    0 => step,
                    1 => step - 2,
                    2 => step + 2,
                    _ => i64::from(bits.take(12)),
                };
            }
            if opt & 2 != 0 {
                mode = if bits.take(1) == 1 { 3 } else { 7 };
            } else if bits.take(1) == 0 {
                mode = bits.take(3) as usize;
            }
            if opt & 1 != 0 || bits.take(1) == 0 {
                let codes = [0; 4].map(|_| bits.take(2));
                for (c, code) in codes.into_iter().enumerate() {
                    let kind = ((row & 1) << 1 | (c & 1)) % 3;
                    let was = history[kind][0];
                    len[c] = match code {
                        0 => was,
                        1 => was.wrapping_add(1),
                        2 => was.wrapping_sub(1),
                        _ => bits.take(4),
                    };
                    history[kind] = [history[kind][1], len[c]];
                }
            }
            for c in 0..16 {
                let col = tab + ((c & 7) << 1 ^ c >> 3 ^ row & 1);
                let pred = if mode == 7 || row < 2 {
                    if tab > 0 {
                        i64::from(out[row * w + tab - 2 + (col & 1)])
                    } else {
                        init
                    }
                } else {
                    // A green's neighbours are in the row above, the next column over on
                    // even rows and the previous on odd ones; red and blue's two rows up.
                    let base = if col & 1 == row & 1 {
                        ((row - 1) * w + col + 1 - 2 * (row & 1)) as isize
                    } else {
                        ((row - 2) * w + col) as isize
                    };
                    let [a, b] = V3_PICKS[mode].map(|d| {
                        let i = base + d;
                        usize::try_from(i)
                            .ok()
                            .and_then(|i| out.get(i))
                            .map_or(0, |&v| i64::from(v))
                    });
                    (a + b + 1) >> 1
                };
                let n = len[c >> 2].min(32);
                let mut diff = i64::from(bits.take(n));
                if n > 0 && diff >> (n - 1) != 0 {
                    diff -= 1 << n;
                }
                // The lossy modes overshoot: held to the bit depth, as LibRaw holds them.
                out[row * w + col] = (pred + diff * (step * 2 + 1) + step).clamp(0, top) as u16;
            }
        }
        at += bits.read();
        if at > data.len() + 16 {
            return Err(short.into());
        }
    }
    Ok(out)
}

/// For predictors 0 to 6, the two columns (relative to the sample) whose mean it takes.
const V3_PICKS: [[isize; 2]; 7] = [[-4, -4], [-2, -2], [-2, 0], [0, 0], [0, 2], [2, 2], [4, 4]];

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
    fn short_v3_streams_are_refused() {
        expect_that!(
            decode_v3(&[0; 13], 16, 1, 12).unwrap_err().to_string(),
            contains_substring("ends early")
        );
        let (data, _) = encode_v3(64, 4, 0, &[5, 9, 2]);
        expect_that!(
            decode_v3(&data[..40], 64, 4, 12).unwrap_err().to_string(),
            contains_substring("ends early")
        );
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

    /// Code an image as compression 32773, choosing options, steps, predictors, lengths and
    /// differences from `pick`, and return the stream with the samples it decodes to.
    fn encode_v3(w: usize, h: usize, opt: u8, choices: &[u8]) -> (Vec<u8>, Vec<u16>) {
        let mut pick = choices.iter().cycle().map(|&c| u32::from(c));
        let init = 2000i64;
        let mut data = vec![0u8; 16];
        data[9] = opt;
        data[12..14].copy_from_slice(&(init as u16).to_le_bytes());
        let mut out = vec![0u16; w * h];
        for row in 0..h {
            let mut bits = Bits::default();
            let mut step = 0i64;
            let mut mode = 7usize;
            let mut history = [[if row < 2 { 7u32 } else { 4 }; 2]; 3];
            let mut len = [history[0][0]; 4];
            for tab in (0..(w + 1).saturating_sub(16)).step_by(16) {
                if opt & 4 == 0 && tab % 64 == 0 {
                    match pick.next().unwrap() % 4 {
                        1 if step >= 2 => {
                            bits.put(2, 1);
                            step -= 2;
                        }
                        2 => {
                            bits.put(2, 2);
                            step += 2;
                        }
                        3 => {
                            step = i64::from(pick.next().unwrap() % 4);
                            bits.put(2, 3);
                            bits.put(12, step as u32);
                        }
                        _ => bits.put(2, 0),
                    }
                }
                if opt & 2 != 0 {
                    let b = pick.next().unwrap() % 2;
                    bits.put(1, b);
                    mode = if b == 1 { 3 } else { 7 };
                } else if pick.next().unwrap() % 2 == 0 {
                    bits.put(1, 0);
                    mode = (pick.next().unwrap() % 8) as usize;
                    bits.put(3, mode as u32);
                } else {
                    bits.put(1, 1);
                }
                if opt & 1 != 0 || pick.next().unwrap() % 2 == 0 {
                    if opt & 1 == 0 {
                        bits.put(1, 0);
                    }
                    let mut fresh = Vec::new();
                    for (c, slot) in len.iter_mut().enumerate() {
                        let kind = ((row & 1) << 1 | (c & 1)) % 3;
                        let was = history[kind][0];
                        let code = match pick.next().unwrap() % 4 {
                            1 if was < 9 => 1,
                            2 if was > 2 => 2,
                            0 if (2..=9).contains(&was) => 0,
                            _ => 3,
                        };
                        bits.put(2, code);
                        *slot = match code {
                            0 => was,
                            1 => was + 1,
                            2 => was - 1,
                            _ => {
                                let l = 2 + pick.next().unwrap() % 7;
                                fresh.push(l);
                                l
                            }
                        };
                        history[kind] = [history[kind][1], *slot];
                    }
                    for l in fresh {
                        bits.put(4, l);
                    }
                } else if opt & 1 == 0 {
                    bits.put(1, 1);
                }
                for c in 0..16 {
                    let col = tab + ((c & 7) << 1 ^ c >> 3 ^ row & 1);
                    let pred = if mode == 7 || row < 2 {
                        if tab > 0 {
                            i64::from(out[row * w + tab - 2 + (col & 1)])
                        } else {
                            init
                        }
                    } else {
                        let base = if col & 1 == row & 1 {
                            ((row - 1) * w + col + 1 - 2 * (row & 1)) as isize
                        } else {
                            ((row - 2) * w + col) as isize
                        };
                        let [a, b] = V3_PICKS[mode].map(|d| {
                            usize::try_from(base + d)
                                .ok()
                                .and_then(|i| out.get(i))
                                .map_or(0, |&v| i64::from(v))
                        });
                        (a + b + 1) >> 1
                    };
                    // A difference that pulls toward the start value, within its length.
                    let n = len[c >> 2];
                    let half = 1i64 << (n - 1);
                    let scale = step * 2 + 1;
                    let noise = i64::from(pick.next().unwrap() % 3) - 1;
                    let d = ((init - pred) / scale + noise).clamp(-half, half - 1);
                    bits.put(n, (d & ((1 << n) - 1)) as u32);
                    out[row * w + col] = (pred + d * scale + step) as u16;
                }
            }
            data.extend(bits.words());
            data.resize(data.len().next_multiple_of(16), 0);
        }
        (data, out)
    }

    proptest! {
        #[test]
        fn blocks_round_trip(
            blocks in 1usize..6,
            extra in 0usize..3,
            h in 1usize..6,
            opt in 0u8..8,
            choices in proptest::collection::vec(any::<u8>(), 1..64),
        ) {
            let w = blocks * 16 + extra;
            let (data, want) = encode_v3(w, h, opt, &choices);
            prop_assert_eq!(decode_v3(&data, w, h, 12).unwrap(), want);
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
