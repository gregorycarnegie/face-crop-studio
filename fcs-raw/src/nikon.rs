//! Nikon's compressed NEF (TIFF compression 34713). Each sample is a Huffman-coded JPEG
//! difference from the sample two columns left; a row's first two take theirs from the
//! same column two rows up, starting from values in maker-note tag 0x96. Lossy files then
//! map the result through a curve from the same tag, and some change table at a row the
//! tag names, to one whose larger differences drop low bits.
//!
//! The tables were measured, not copied: given the samples a black-box decoder returns,
//! each pixel's difference and its bits are known, and the code before them is what the
//! stream holds. Codes no corpus file used (categories its curve cannot reach) fill each
//! table's code space with the likeliest category, so that damaged data still decodes.

use crate::Result;
use crate::huffman::Huffman;

/// Counts of codes of length 1..=16, and the symbols in code order: a JPEG category in
/// the low nibble, and in the high one how many low bits the difference dropped.
type Table = ([u8; 16], &'static [u8]);

const LOSSLESS_12: Table = (
    [0, 1, 4, 2, 3, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    &[5, 4, 6, 3, 7, 2, 8, 1, 9, 0, 10, 11, 12],
);
const LOSSLESS_14: Table = (
    [0, 1, 4, 2, 2, 3, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0],
    &[7, 6, 8, 5, 9, 4, 10, 3, 11, 12, 2, 0, 1, 13, 14],
);
// Unused: 11 and 12 here (a curve domain under 1024 keeps differences below them), 13
// in the 14-bit table, 0x5b and 0x6d in the split ones.
const LOSSY_12: Table = (
    [0, 1, 5, 1, 1, 1, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0],
    &[5, 4, 3, 6, 2, 7, 1, 0, 8, 9, 11, 10, 12],
);
const LOSSY_14: Table = (
    [0, 1, 4, 3, 1, 1, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0],
    &[5, 6, 4, 7, 8, 3, 9, 2, 1, 0, 10, 11, 12, 13],
);
/// The tables lossy streams change to at their split row.
const SPLIT_12: Table = (
    [0, 1, 5, 1, 1, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0],
    &[0x39, 0x5a, 0x38, 0x27, 0x16, 5, 4, 3, 2, 1, 0, 0x5b],
);
const SPLIT_14: Table = (
    [0, 1, 5, 1, 1, 1, 1, 1, 1, 2, 0, 0, 0, 0, 0, 0],
    &[8, 0x5c, 0x4b, 0x3a, 0x29, 7, 6, 5, 4, 3, 2, 1, 0, 0x6d],
);

/// The version byte of tag 0x96 that marks a lossless file.
const LOSSLESS: u8 = 0x46;

/// Where tag 0x96 gives the row a lossy stream changes table at.
const SPLIT: usize = 562;

/// MSB-first bits with no byte stuffing, reading zeros past the end.
pub(crate) struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    count: u32,
}

impl<'a> Bits<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Bits {
            data,
            pos: 0,
            buf: 0,
            count: 0,
        }
    }

    fn fill(&mut self) {
        while self.count <= 56 {
            let b = self.data.get(self.pos).copied().unwrap_or(0);
            self.pos += 1;
            self.buf |= u64::from(b) << (56 - self.count);
            self.count += 8;
        }
    }

    pub(crate) fn peek16(&mut self) -> u16 {
        self.fill();
        (self.buf >> 48) as u16
    }

    pub(crate) fn consume(&mut self, n: u32) {
        self.buf <<= n;
        self.count -= n;
    }

    pub(crate) fn take(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        self.fill();
        let v = (self.buf >> (64 - n)) as u32;
        self.consume(n);
        v
    }

    /// Whether the reads so far went past the data.
    pub(crate) fn overran(&self) -> bool {
        self.pos.saturating_sub(self.count as usize / 8) > self.data.len()
    }
}

/// The curve of a lossy file: tag 0x96 holds `n` points every `step` raw values, where
/// `step` is the first gap (the curve starts as the identity), joined by straight lines.
fn curve(points: &[u16]) -> Option<Vec<u16>> {
    let (&first, &second) = (points.first()?, points.get(1)?);
    let step = usize::from(second.checked_sub(first)?);
    if step == 0 || step * (points.len() - 1) > 1 << 16 {
        return None;
    }
    let mut out = Vec::with_capacity(step * (points.len() - 1) + 1);
    for pair in points.windows(2) {
        let (a, b) = (pair[0] as usize, pair[1] as usize);
        out.extend((0..step).map(|f| ((a * (step - f) + b * f) / step) as u16));
    }
    out.push(*points.last()?);
    Some(out)
}

/// The difference of category `n` that dropped `shift` low bits, which read back as a
/// half (binary 10...); a dropped difference that was negative was offset by 2^n, not
/// 2^n - 1 as JPEG's are.
pub(crate) fn difference(stream: &mut Bits, n: u32, shift: u32) -> Option<i32> {
    if n == 0 {
        return Some(0);
    }
    let v = stream.take(n.checked_sub(shift)?) as i32;
    if shift == 0 {
        return Some(if v >> (n - 1) != 0 {
            v
        } else {
            v - (1 << n) + 1
        });
    }
    let v = v << shift | 1 << (shift - 1);
    Some(if v >> (n - 1) != 0 { v } else { v - (1 << n) })
}

/// Decode `w`x`h` samples of `bits` depth from `data`, given tag 0x96 `meta` in the maker
/// note's byte order, and whether damage cut them short: the rows from the damage on are
/// zeros. The stream has no markers to resync at, so damage shows as a code the table lacks or
/// a sample past the depth, which no camera writes.
pub(crate) fn decode(
    data: &[u8],
    w: usize,
    h: usize,
    bits: u32,
    meta: &[u8],
    little: bool,
) -> Result<(Vec<u16>, bool)> {
    let u16_at = |at: usize| -> Option<u16> {
        let b = [*meta.get(at)?, *meta.get(at + 1)?];
        Some(if little {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        })
    };
    let bad = || "Nikon RAW has a damaged compression header (maker-note tag 0x96)";
    let lossless = *meta.first().ok_or_else(bad)? == LOSSLESS;
    let (first, after) = match (lossless, bits) {
        (true, 12) => (LOSSLESS_12, LOSSLESS_12),
        (true, 14) => (LOSSLESS_14, LOSSLESS_14),
        (false, 12) => (LOSSY_12, SPLIT_12),
        (false, 14) => (LOSSY_14, SPLIT_14),
        _ => return Err(format!("Nikon compressed RAW at {bits} bits is not supported").into()),
    };
    let build = |(counts, symbols): Table| Huffman::new(&counts, symbols);
    let (first, after) = build(first)
        .zip(build(after))
        .ok_or("Nikon Huffman table is invalid")?;
    let mut vpred = [[0i32; 2]; 2];
    for (i, v) in vpred.iter_mut().flatten().enumerate() {
        *v = i32::from(u16_at(2 + 2 * i).ok_or_else(bad)? as i16);
    }
    let mut split = h;
    let map = if lossless {
        None
    } else {
        let n = usize::from(u16_at(10).ok_or_else(bad)?);
        let points: Option<Vec<u16>> = (0..n).map(|i| u16_at(12 + 2 * i)).collect();
        // Past a short curve, the row where the stream changes table (0 when it never does).
        if 12 + 2 * n <= SPLIT
            && let Some(row) = u16_at(SPLIT)
        {
            split = usize::from(row);
        }
        Some(curve(&points.ok_or_else(bad)?).ok_or_else(bad)?)
    };
    let top = map
        .as_ref()
        .map_or((1i32 << bits) - 1, |m| m.len() as i32 - 1);
    let mut out = vec![0u16; w.checked_mul(h).ok_or("Nikon RAW is too large")?];
    let mut stream = Bits::new(data);
    let mut good = h; // the rows before the damage
    'rows: for y in 0..h {
        let table = if y < split || split == 0 {
            &first
        } else {
            &after
        };
        let row = &mut out[y * w..(y + 1) * w];
        let mut hpred = [0i32; 2];
        for x in 0..w {
            let Some((len, symbol)) = table.decode_window(stream.peek16()) else {
                good = y;
                break 'rows;
            };
            stream.consume(len);
            let Some(diff) =
                difference(&mut stream, u32::from(symbol & 15), u32::from(symbol >> 4))
            else {
                good = y;
                break 'rows;
            };
            let v = if x < 2 {
                vpred[y & 1][x] += diff;
                hpred[x] = vpred[y & 1][x];
                hpred[x]
            } else {
                hpred[x & 1] += diff;
                hpred[x & 1]
            };
            // Lossy streams code past their curve's end (Z 6_2), never past the depth.
            if !(0..1 << bits).contains(&v) {
                good = y;
                break 'rows;
            }
            row[x] = v.min(top) as u16;
        }
        if stream.overran() && y < h * 3 / 4 {
            good = y;
            break;
        }
    }
    if good == 0 {
        return Err("Nikon RAW data is damaged from its first row".into());
    }
    if let Some(map) = map {
        for v in &mut out {
            *v = map[usize::from(*v)];
        }
    }
    out[good * w..].fill(0);
    Ok((out, good < h))
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use proptest::prelude::*;
    use rstest::rstest;

    /// Each category's code, rebuilt the canonical way (JPEG Annex C).
    fn codes((counts, symbols): Table) -> Vec<(u8, u32, u32)> {
        let (mut code, mut k, mut out) = (0u32, 0, Vec::new());
        for (l, &c) in counts.iter().enumerate() {
            for _ in 0..c {
                out.push((symbols[k], code, l as u32 + 1));
                code += 1;
                k += 1;
            }
            code <<= 1;
        }
        out
    }

    /// Append `diffs` coded with `table` to `bits`; a difference whose category drops low
    /// bits must hold the half they read back as.
    fn put_diffs(bits: &mut Vec<bool>, table: Table, diffs: &[i32]) {
        let codes = codes(table);
        let mut put = |v: u32, n: u32| bits.extend((0..n).rev().map(|i| v >> i & 1 == 1));
        for &d in diffs {
            let n = 32 - d.unsigned_abs().leading_zeros();
            let &(symbol, code, len) = codes.iter().find(|c| u32::from(c.0 & 15) == n).unwrap();
            let shift = u32::from(symbol >> 4);
            put(code, len);
            if shift == 0 {
                put(
                    if d < 0 {
                        (d + (1 << n) - 1) as u32
                    } else {
                        d as u32
                    },
                    n,
                );
            } else {
                let enc = if d < 0 { d + (1 << n) } else { d } as u32;
                assert_eq!(
                    enc & ((1 << shift) - 1),
                    1 << (shift - 1),
                    "{d} drops other bits"
                );
                put(enc >> shift, n - shift);
            }
        }
    }

    fn pack(bits: &[bool]) -> Vec<u8> {
        bits.chunks(8)
            .map(|c| {
                c.iter()
                    .enumerate()
                    .fold(0, |b, (i, &x)| b | u8::from(x) << (7 - i))
            })
            .collect()
    }

    fn encode(table: Table, diffs: &[i32]) -> Vec<u8> {
        let mut bits = Vec::new();
        put_diffs(&mut bits, table, diffs);
        pack(&bits)
    }

    #[rstest]
    fn every_table_fills_its_code_space(
        #[values(LOSSLESS_12, LOSSLESS_14, LOSSY_12, LOSSY_14, SPLIT_12, SPLIT_14)] table: Table,
    ) {
        let kraft: f64 = table
            .0
            .iter()
            .enumerate()
            .map(|(l, &c)| f64::from(c) / f64::from(1u32 << (l + 1)))
            .sum();
        assert_that!(kraft, eq(1.0));
        assert_that!(Huffman::new(&table.0, table.1).is_some(), eq(true));
        let used: usize = table.0.iter().map(|&c| usize::from(c)).sum();
        assert_that!(table.1.len(), eq(used));
    }

    #[gtest]
    fn codes_match_the_measured_ones() {
        // A few as the stream showed them: (category, bits).
        let lossless = codes(LOSSLESS_12);
        for (cat, code, len) in [(5u8, 0b00, 2), (0, 0b11110, 5), (12, 0b1111111, 7)] {
            expect_that!(lossless.contains(&(cat, code, len)), eq(true), "{cat}");
        }
        expect_that!(codes(LOSSY_14).contains(&(12, 0b111111110, 9)), eq(true));
        expect_that!(codes(LOSSY_12).contains(&(10, 0b111111110, 9)), eq(true));
        expect_that!(codes(SPLIT_12).contains(&(0x5a, 0b010, 3)), eq(true));
        expect_that!(codes(SPLIT_14).contains(&(0, 0b1111111110, 10)), eq(true));
    }

    #[gtest]
    fn a_lossy_stream_changes_table_at_its_split_row() {
        // An identity curve over 0..=1024, and the split at row 1 of 2.
        let points: Vec<u16> = (0..=16).map(|i| i * 64).collect();
        let mut m = meta(false, [100, 100, 500, 500], &points);
        m.resize(SPLIT + 2, 0);
        m[SPLIT..].copy_from_slice(&1u16.to_be_bytes());
        let mut bits = Vec::new();
        put_diffs(&mut bits, LOSSY_12, &[2, -1, 3, 4, -2, -3]);
        // 268 and -380 are category 9, which drops three low bits after the split.
        put_diffs(&mut bits, SPLIT_12, &[268, -5, 1, 0, -380, 7]);
        let (got, _) = decode(&pack(&bits), 6, 2, 12, &m, false).unwrap();
        expect_that!(
            got,
            eq(&vec![
                102, 99, 105, 103, 103, 100, 768, 495, 769, 495, 389, 502
            ])
        );
    }

    #[gtest]
    fn a_curve_runs_straight_between_its_points() {
        expect_that!(
            curve(&[0, 4, 8, 16]).unwrap(),
            eq(&vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16])
        );
        expect_that!(curve(&[0, 1, 2, 5]).unwrap(), eq(&vec![0, 1, 2, 5]));
        expect_that!(curve(&[4, 4]), none());
    }

    fn meta(lossless: bool, vpred: [i16; 4], points: &[u16]) -> Vec<u8> {
        let mut m = vec![if lossless { LOSSLESS } else { 0x44 }, 0x20];
        m.extend(vpred.iter().flat_map(|v| v.to_be_bytes()));
        m.extend((points.len() as u16).to_be_bytes());
        m.extend(points.iter().flat_map(|v| v.to_be_bytes()));
        m
    }

    proptest! {
        #[test]
        fn lossless_samples_round_trip(
            fourteen in any::<bool>(),
            samples in prop::collection::vec(0u16..4096, 6 * 4),
        ) {
            let (w, h, bits) = (6, 4, if fourteen { 14 } else { 12 });
            let samples: Vec<u16> = samples.iter().map(|&s| s << (bits - 12)).collect();
            let vpred = [512i16, 300, 700, 9];
            // The differences the encoder would see.
            let mut diffs = Vec::new();
            let mut up = [[512, 300], [700, 9]];
            for y in 0..h {
                for x in 0..w {
                    let s = i32::from(samples[y * w + x]);
                    let p = if x < 2 { up[y & 1][x] } else { i32::from(samples[y * w + x - 2]) };
                    if x < 2 { up[y & 1][x] = s; }
                    diffs.push(s - p);
                }
            }
            let table = if fourteen { LOSSLESS_14 } else { LOSSLESS_12 };
            let got = decode(&encode(table, &diffs), w, h, bits, &meta(true, vpred, &[]), false);
            prop_assert_eq!(got.unwrap(), (samples, false));
        }
    }

    #[gtest]
    fn lossy_samples_pass_through_the_curve() {
        // Raw values 0..=8 on a curve doubling past 4; one row, little-endian header.
        let points = [0u16, 2, 4, 8, 12];
        let mut m = meta(false, [3, 3, 3, 3], &points);
        for pair in m[2..].chunks_mut(2) {
            pair.swap(0, 1);
        }
        let diffs = [2, -1, 3, 4, -2, -3];
        let (got, _) = decode(&encode(LOSSY_12, &diffs), 6, 1, 12, &m, true).unwrap();
        // Raw 5, 2, 8, 6, 6, 3 through 0,1,2,3,4,6,8,10,12.
        expect_that!(got, eq(&vec![6, 2, 12, 8, 8, 3]));
    }

    #[gtest]
    fn damage_keeps_the_rows_before_it() {
        // Two good rows, then a difference that takes the third's first sample below zero.
        let mut diffs = vec![0; 12];
        diffs.extend([-600, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let m = meta(true, [500, 500, 500, 500], &[]);
        let got = decode(&encode(LOSSLESS_12, &diffs), 6, 4, 12, &m, false);
        let mut want = vec![500u16; 12];
        want.resize(24, 0);
        expect_that!(got, ok(eq(&(want, true))));
        // Damage in the first row leaves nothing.
        expect_that!(
            decode(&encode(LOSSLESS_12, &diffs[12..]), 6, 2, 12, &m, false),
            err(anything())
        );
    }

    #[gtest]
    fn damaged_headers_are_refused() {
        expect_that!(decode(&[0; 8], 2, 2, 12, &[], false), err(anything()));
        expect_that!(
            decode(&[0; 8], 2, 2, 16, &meta(true, [0; 4], &[]), false),
            err(anything())
        );
        expect_that!(
            decode(&[], 4, 64, 12, &meta(true, [0; 4], &[]), false),
            err(anything())
        );
    }
}
