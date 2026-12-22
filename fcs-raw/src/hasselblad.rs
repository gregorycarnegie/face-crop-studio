//! Hasselblad's 3FR and FFF: a lossless-JPEG frame whose scan names predictor 8 and no
//! Huffman table. Samples are coded in pairs, two lengths then two differences, each added
//! to the last sample of its column parity, from 32768 at every row's start. Bits run
//! most significant first through little-endian 32-bit words, without byte stuffing.
//! The code was measured against LibRaw's output on three models (H5D-40, CFV-50, X2D).

use crate::Result;
use crate::phaseone::Words;

/// The code when the stream has no table (most files): codes per length, 1 to 16 bits,
/// and the difference lengths they stand for, in order.
const COUNTS: [u8; 16] = [0, 2, 1, 4, 2, 3, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
const SYMBOLS: [u8; 17] = [6, 7, 5, 4, 8, 9, 10, 3, 11, 1, 2, 12, 0, 13, 14, 15, 16];

/// A predictor-8 scan: its entropy-coded data and the Huffman code it uses.
pub(crate) struct Scan<'a> {
    data: &'a [u8],
    counts: [u8; 16],
    symbols: Vec<u8>,
}

impl Scan<'_> {
    /// Whether the stream brought its own table rather than using the default.
    pub(crate) fn has_table(&self) -> bool {
        self.counts != COUNTS || self.symbols != SYMBOLS
    }
}

/// `stream`'s scan when its scan header names predictor 8, with the stream's own table 0
/// (the H4D writes one) or else the default.
pub(crate) fn pairs_scan(stream: &[u8]) -> Option<Scan<'_>> {
    if stream.get(..2) != Some(&[0xFF, 0xD8]) {
        return None;
    }
    let (mut counts, mut symbols) = (COUNTS, SYMBOLS.to_vec());
    let mut pos = 2;
    loop {
        while stream.get(pos..pos + 2) == Some(&[0xFF, 0xFF]) {
            pos += 1; // fill bytes
        }
        let &[0xFF, marker, l1, l0] = stream.get(pos..pos + 4)? else {
            return None;
        };
        let len = usize::from(u16::from_be_bytes([l1, l0]));
        let seg = stream.get(pos + 4..pos + 2 + len.max(2))?;
        match marker {
            0xC4 if seg.first() == Some(&0) => {
                counts = seg.get(1..17)?.try_into().ok()?;
                let n = counts.iter().map(|&c| usize::from(c)).sum::<usize>();
                symbols = seg.get(17..17 + n)?.to_vec();
            }
            0xDA => {
                let n = usize::from(*seg.first()?);
                return (seg.get(1 + 2 * n) == Some(&8)).then(|| Scan {
                    data: &stream[pos + 2 + len..],
                    counts,
                    symbols,
                });
            }
            _ => {}
        }
        pos += 2 + len;
    }
}

/// `w` x `h` samples from a predictor-8 scan.
pub(crate) fn decode(scan: &Scan, w: usize, h: usize) -> Result<Vec<u16>> {
    // (length, symbol) for every 16-bit prefix; a length of 0 marks no code.
    let mut lookup = vec![(0u32, 0u8); 1 << 16];
    let (mut code, mut next) = (0usize, 0);
    for (len, &count) in (1..=16).zip(&scan.counts) {
        let span = 1 << (16 - len);
        for &symbol in scan
            .symbols
            .get(next..next + usize::from(count))
            .unwrap_or_default()
        {
            lookup
                .get_mut(code * span..(code + 1) * span)
                .ok_or("Hasselblad RAW Huffman table is invalid")?
                .fill((len, symbol.min(16)));
            code += 1;
        }
        next += usize::from(count);
        code <<= 1;
    }
    let mut bits = Words::new(scan.data);
    let mut out = vec![0u16; w * h];
    for row in out.chunks_exact_mut(w.max(1)) {
        let mut pred = [32768i32; 2];
        for x in (0..w).step_by(2) {
            let mut len = [0u32; 2];
            for l in &mut len {
                let (n, symbol) = lookup[bits.peek(16) as usize];
                if n == 0 {
                    return Err("Hasselblad RAW holds an invalid Huffman code".into());
                }
                bits.take(n);
                *l = u32::from(symbol);
            }
            for (k, &n) in len.iter().enumerate() {
                let v = bits.take(n) as i32;
                let diff = match n {
                    0 => 0,
                    16 if v == 0xFFFF => -32768,
                    _ if v < 1 << (n - 1) => v - (1 << n) + 1,
                    _ => v,
                };
                pred[k] = (pred[k] + diff) & 0xFFFF;
                if let Some(slot) = row.get_mut(x + k) {
                    *slot = pred[k] as u16;
                }
            }
        }
        if bits.read() > scan.data.len() + 8 {
            return Err("Hasselblad RAW data ends early".into());
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use proptest::prelude::*;

    /// The canonical code of `counts` and `symbols`: (code, length) per symbol.
    fn codes(counts: &[u8; 16], symbols: &[u8]) -> Vec<Option<(u32, u32)>> {
        let mut out = vec![None; 17];
        let (mut code, mut next) = (0u32, 0);
        for (len, &count) in (1..=16).zip(counts) {
            for &s in &symbols[next..next + usize::from(count)] {
                out[usize::from(s)] = Some((code, len));
                code += 1;
            }
            next += usize::from(count);
            code <<= 1;
        }
        out
    }

    /// A predictor-8 stream of `rows` of samples, with a table segment when `table` is given.
    fn encode(rows: &[Vec<u16>], table: Option<(&[u8; 16], &[u8])>) -> Vec<u8> {
        let (counts, symbols) = table.unwrap_or((&COUNTS, &SYMBOLS));
        let code = codes(counts, symbols);
        let mut bits: Vec<bool> = Vec::new();
        let mut put = |v: u32, n: u32| (0..n).rev().for_each(|i| bits.push(v >> i & 1 == 1));
        for row in rows {
            let mut pred = [32768i32; 2];
            for pair in row.chunks(2) {
                let mut fields = Vec::new();
                for (k, &v) in pair.iter().enumerate() {
                    let mut diff = (i32::from(v) - pred[k]).rem_euclid(65536);
                    if diff >= 32768 {
                        diff -= 65536;
                    }
                    pred[k] = i32::from(v);
                    let n = 32 - diff.unsigned_abs().leading_zeros();
                    let extra = match n {
                        16 => 0xFFFF,
                        _ if diff < 0 => (diff + (1 << n) - 1) as u32,
                        _ => diff as u32,
                    };
                    fields.push((n, extra));
                }
                for &(n, _) in &fields {
                    let (c, len) = code[n as usize].unwrap();
                    put(c, len);
                }
                for &(n, extra) in &fields {
                    put(extra, n);
                }
            }
        }
        while !bits.len().is_multiple_of(32) {
            bits.push(false);
        }
        let mut out = vec![
            0xFF, 0xD8, 0xFF, 0xC3, 0, 11, 16, 0, 0, 0, 0, 1, 0, 0x11, 0, 0xFF, 0xFF,
        ];
        if let Some((counts, symbols)) = table {
            out.extend([0xFF, 0xC4]);
            out.extend(((3 + 16 + symbols.len()) as u16).to_be_bytes());
            out.push(0);
            out.extend(counts);
            out.extend(symbols);
        }
        out.extend([0xFF, 0xDA, 0, 8, 1, 0, 0, 8, 0, 0]);
        for word in bits.chunks(32) {
            let w = word.iter().fold(0u32, |a, &b| a << 1 | u32::from(b));
            out.extend(w.to_le_bytes());
        }
        out
    }

    proptest! {
        #[test]
        fn pairs_round_trip(
            w in (1usize..5).prop_map(|n| n * 2), // pairs, as every camera's width
            h in 1usize..4,
            own_table in any::<bool>(),
            seed in any::<u64>(),
        ) {
            let mut state = seed | 1;
            let rows: Vec<Vec<u16>> = (0..h)
                .map(|_| (0..w).map(|_| {
                    state ^= state << 13; state ^= state >> 7; state ^= state << 17;
                    state as u16
                }).collect())
                .collect();
            // The H4D's own table: the same lengths in another order.
            let own: ([u8; 16], [u8; 17]) = ([0, 2, 2, 3, 1, 0, 3, 1, 1, 0, 4, 0, 0, 0, 0, 0],
                [7, 8, 6, 9, 4, 5, 10, 3, 1, 2, 11, 0, 12, 13, 14, 15, 16]);
            let stream = encode(&rows, own_table.then_some((&own.0, &own.1[..])));
            let scan = pairs_scan(&stream).unwrap();
            prop_assert_eq!(scan.has_table(), own_table);
            prop_assert_eq!(decode(&scan, w, h).ok(), Some(rows.concat()));
        }
    }

    #[gtest]
    fn other_predictors_and_damage_are_refused() {
        let mut stream = encode(&[vec![1, 2, 3, 4]], None);
        let sos = stream.windows(2).position(|m| m == [0xFF, 0xDA]).unwrap();
        stream[sos + 7] = 1; // the predictor
        expect_that!(pairs_scan(&stream).is_none(), eq(true));
        expect_that!(pairs_scan(&[0xFF, 0xD8, 0xFF]).is_none(), eq(true));
        // A stream that stops: rows of zero bits are code 00, length 6, not the end.
        let scan = Scan {
            data: &[],
            counts: COUNTS,
            symbols: SYMBOLS.to_vec(),
        };
        let err = decode(&scan, 64, 4).err().map(|e| e.to_string());
        expect_that!(err, some(contains_substring("ends early")));
    }
}
