//! Panasonic (and Leica) RW2, RWL and RAW: a TIFF with its own magic number whose raw
//! image is described by Panasonic's tags in IFD0, and coded by one of several generations
//! of Panasonic's compressor (tag 0x2d).

use crate::msb_bits::Bits as Bits8;
use crate::{Error, Result};

/// The bit reader of Panasonic's 2007-2017 compressor: the data is cut into 16 KiB blocks,
/// each stored with its two parts swapped at `split`, and read as one little-endian
/// bitstream addressed backwards from the block's end, in 16-byte groups read forwards.
struct Bits<'a> {
    data: &'a [u8],
    next: usize,
    split: usize,
    block: Vec<u8>,
    /// Bit position in the block, counting down; 0 when the next read needs a new block.
    at: u32,
}

const BLOCK: usize = 0x4000;

impl<'a> Bits<'a> {
    fn new(data: &'a [u8], split: usize) -> Self {
        Self {
            data,
            next: 0,
            split: split.min(BLOCK),
            block: vec![0; BLOCK + 2],
            at: 0,
        }
    }

    /// The next `n` bits, at most 9 (two bytes less the bit offset; the format reads 2, 4
    /// and 8); zeros past the end of the data.
    fn take(&mut self, n: u32) -> u32 {
        if self.at == 0 {
            let (head, tail) = (BLOCK - self.split, self.split);
            let source = self.data.get(self.next..).unwrap_or_default();
            let part = |from: usize, len: usize| {
                source
                    .get(from..)
                    .map_or(&[][..], |s| &s[..len.min(s.len())])
            };
            let (first, second) = (part(0, head), part(head, tail));
            self.block.fill(0);
            self.block[tail..tail + first.len()].copy_from_slice(first);
            self.block[..second.len()].copy_from_slice(second);
            self.next = self.next.saturating_add(BLOCK);
        }
        self.at = self.at.wrapping_sub(n) & (BLOCK as u32 * 8 - 1);
        let byte = ((self.at >> 3) ^ 0x3ff0) as usize;
        let word = u32::from(self.block[byte]) | u32::from(self.block[byte + 1]) << 8;
        (word >> (self.at & 7)) & ((1 << n) - 1)
    }
}

/// Decode `width` x `height` samples of the 2007-2017 compressor (RawFormat 1 to 4): in
/// groups of 14 pixels, two interleaved channels each start with a 12-bit value and then
/// change by 8-bit steps scaled by a shift that every third pixel sets.
pub(crate) fn decode_v4(data: &[u8], width: usize, height: usize, split: usize) -> Vec<u16> {
    let mut bits = Bits::new(data, split);
    let mut out = Vec::with_capacity(width * height);
    let mut shift = 0u32;
    for _ in 0..height {
        let (mut pred, mut started) = ([0i32; 2], [0u32; 2]);
        for col in 0..width {
            let i = col % 14;
            let c = i & 1;
            if i == 0 {
                (pred, started) = ([0; 2], [0; 2]);
            }
            if i % 3 == 2 {
                shift = 4 >> (3 - bits.take(2));
            }
            if started[c] != 0 {
                let step = bits.take(8) as i32;
                if step != 0 {
                    pred[c] -= 0x80 << shift;
                    if pred[c] < 0 || shift == 4 {
                        pred[c] &= (1 << shift) - 1;
                    }
                    pred[c] += step << shift;
                }
            } else {
                started[c] = bits.take(8);
                if started[c] != 0 || i > 11 {
                    pred[c] = (started[c] << 4 | bits.take(4)) as i32;
                }
            }
            out.push(pred[c].clamp(0, 0xFFFF) as u16);
        }
    }
    out
}

/// Samples packed whole into little-endian 128-bit words, low bits first: ten of 12 bits
/// or nine of 14 a word (the RAW files around 2007 and RawFormat 5). `split` swaps each
/// 16 KiB block's parts as [`Bits`] does (0 for none); with `row_aligned` every row starts
/// a new word, otherwise samples run on from row to row.
pub(crate) fn decode_packed(
    data: &[u8],
    width: usize,
    height: usize,
    bits: u32,
    split: usize,
    row_aligned: bool,
) -> Vec<u16> {
    let per_word = (128 / bits.max(1)) as usize;
    let split = split.min(BLOCK);
    // The file offset of byte `q` of the logical stream.
    let byte_at = |q: usize| {
        let (block, within) = (q / BLOCK, q % BLOCK);
        block * BLOCK
            + if within >= split {
                within - split
            } else {
                within + BLOCK - split
            }
    };
    let word = |k: usize| -> u128 {
        let mut b = [0u8; 16];
        for (i, v) in b.iter_mut().enumerate() {
            *v = data.get(byte_at(k * 16 + i)).copied().unwrap_or(0);
        }
        u128::from_le_bytes(b)
    };
    let stride = if row_aligned {
        width.div_ceil(per_word) * per_word
    } else {
        width
    };
    let mask = (1u128 << bits) - 1;
    let mut out = Vec::with_capacity(width * height);
    let mut cached = (usize::MAX, 0u128);
    for row in 0..height {
        for col in 0..width {
            let n = row * stride + col;
            let k = n / per_word;
            if cached.0 != k {
                cached = (k, word(k));
            }
            out.push((cached.1 >> (bits as usize * (n % per_word)) & mask) as u16);
        }
    }
    out
}

/// RawFormat 6: 16-byte blocks read from their top bit down, of 11 samples at 14 bits or
/// 14 at 12. Two whole samples open a block, one per filter colour of the row; then come
/// groups of a 2-bit scale and three values. Scale 3 marks values that are whole samples
/// over 16; otherwise a value is shifted up by the scale, and when the last sample of its
/// colour lies above the scale's midpoint, the value is a step from that sample. Samples
/// are stored 15 above zero. (Measured against LibRaw's output on the corpus.)
pub(crate) fn decode_v6(data: &[u8], width: usize, height: usize, bits: u32) -> Vec<u16> {
    let (value_bits, groups) = if bits == 12 { (8, 4) } else { (10, 3) };
    let mut out = Vec::with_capacity(width * height + 13);
    for block in data.as_chunks::<16>().0 {
        if out.len() >= width * height {
            break;
        }
        let word = u128::from_le_bytes(*block);
        let mut at = 128;
        let mut take = |n: u32| {
            at -= n;
            (word >> at) as u32 & ((1 << n) - 1)
        };
        let mut last = [take(bits), take(bits)];
        out.extend(last);
        for g in 0..groups {
            let code = take(2);
            let shift = if code == 3 { 4 } else { code };
            let mid = 1 << (value_bits - 1 + shift);
            for j in 0..3 {
                let c = (g * 3 + j) % 2;
                let mut v = take(value_bits) << shift;
                if code != 3 && last[c] > mid {
                    v += last[c] - mid;
                }
                last[c] = v;
                out.push(v);
            }
        }
    }
    out.truncate(width * height);
    out.resize(width * height, 15);
    out.iter()
        .map(|&v| v.saturating_sub(15).min(0xffff) as u16)
        .collect()
}

/// The Huffman code of Panasonic's 2021 compressor (tag 0x40): a little-endian count, then a
/// `(length, code)` pair per symbol, as a lookup by the next 16 bits giving `(length, symbol)`.
fn v8_codes(table: &[u8]) -> Result<Vec<(u32, u32)>> {
    let bad = || Error::from("Panasonic raw format 8 has a malformed Huffman table");
    let word = |i: usize| {
        table
            .get(i..i + 2)
            .map(|b| u32::from(u16::from_le_bytes([b[0], b[1]])))
    };
    let n = word(0).ok_or_else(bad)? as usize;
    // A symbol is a difference's bit count, so no more than 17 (0 to 16 bits).
    if n == 0 || n > 17 {
        return Err(bad());
    }
    let mut codes = Vec::with_capacity(n);
    for symbol in 0..n {
        let (len, code) = (
            word(2 + 4 * symbol).ok_or_else(bad)?,
            word(4 + 4 * symbol).ok_or_else(bad)?,
        );
        if !(1..=16).contains(&len) || code >> len != 0 {
            return Err(bad());
        }
        codes.push((len, code, symbol as u32));
    }
    // The 14-bit cameras' table is not prefix free: (8, 0xff) begins both 12-bit codes,
    // which read bit by bit can never be reached. Writing the longest codes first lets the
    // shorter ones win, as they do there.
    codes.sort_by_key(|&(len, _, _)| std::cmp::Reverse(len));
    let mut lut = vec![(0, 0); 1 << 16];
    for (len, code, symbol) in codes {
        let first = (code << (16 - len)) as usize;
        lut[first..first + (1 << (16 - len))].fill((len, symbol));
    }
    Ok(lut)
}

/// A tag's array: a little-endian count, then that many words of `N` bytes.
fn v8_array<const N: usize>(tag: &[u8]) -> Option<Vec<usize>> {
    let n = usize::from(u16::from_le_bytes([*tag.first()?, *tag.get(1)?]));
    let words = tag.get(2..2 + n * N)?.as_chunks::<N>().0;
    Some(
        words
            .iter()
            .map(|w| w.iter().rev().fold(0, |v, &b| v << 8 | usize::from(b)))
            .collect(),
    )
}

/// Decode Panasonic's 2021 compressor (RawFormat 8), worked out from LibRaw's output: the
/// image is cut into full-height strips side by side (tags 0x44, 0x46-0x48: offsets, lengths
/// in bits, widths, heights). Each strip is coded two rows at a time, column by column, the
/// top sample first; a sample is the one two columns left in its row plus a JPEG-style
/// difference whose bit count is Huffman coded (tag 0x40), and the first two of each row
/// start from the samples two rows up. Bits are read least significant first within bytes.
/// Damage comes back flagged partial, with zeros for what is lost: a strip the end of the
/// file cuts short keeps the rows read before its data ran out, but one that has all the
/// bytes it declares and still runs out is damaged somewhere unknown and none of it is kept.
/// With every strip lost there is no image.
pub(crate) fn decode_v8<'a>(
    file: &'a [u8],
    tag: impl Fn(u16) -> Result<&'a [u8]>,
    width: usize,
    height: usize,
) -> Result<(Vec<u16>, bool)> {
    let lut = v8_codes(tag(0x40)?)?;
    let bad = || Error::from("Panasonic raw format 8 has malformed strips");
    let [offsets, lengths] = [0x44, 0x46].map(|t| tag(t).map(v8_array::<4>));
    let [widths, heights] = [0x47, 0x48].map(|t| tag(t).map(v8_array::<2>));
    let (offsets, lengths, widths, heights) = (
        offsets?.ok_or_else(bad)?,
        lengths?.ok_or_else(bad)?,
        widths?.ok_or_else(bad)?,
        heights?.ok_or_else(bad)?,
    );
    let n = offsets.len();
    if [lengths.len(), widths.len(), heights.len()] != [n; 3]
        || widths.iter().sum::<usize>() != width
        || heights.iter().any(|&h| h != height)
        || widths.iter().any(|&w| w < 2 || !w.is_multiple_of(2))
        || !height.is_multiple_of(2)
    {
        return Err(bad());
    }
    let mut out = vec![0u16; width * height];
    let (mut partial, mut lost) = (false, 0);
    let mut left = 0;
    for k in 0..n {
        let data = file
            .get(offsets[k]..)
            .ok_or("Panasonic raw data lies outside the file")?;
        let cut_by_file = data.len() < lengths[k].div_ceil(8);
        let data = &data[..data.len().min(lengths[k].div_ceil(8))];
        let reversed: Vec<u8> = data.iter().map(|b| b.reverse_bits()).collect();
        let mut bits = Bits8::new(&reversed);
        let mut cut = None;
        'rows: for y0 in (0..height).step_by(2) {
            let mut pred = [[0i32; 2]; 2];
            if y0 > 0 {
                for (dy, p) in pred.iter_mut().enumerate() {
                    let row = (y0 - 2 + dy) * width + left;
                    *p = [i32::from(out[row]), i32::from(out[row + 1])];
                }
            }
            for x in 0..widths[k] {
                for (dy, p) in pred.iter_mut().enumerate() {
                    let (len, s) = lut[usize::from(bits.peek16())];
                    if len == 0 {
                        if bits.overran() {
                            cut = Some(y0);
                            break 'rows;
                        }
                        return Err("Panasonic raw format 8 data is corrupt".into());
                    }
                    bits.consume(len);
                    let mut v = bits.take(s) as i32;
                    if s > 0 && v >> (s - 1) == 0 {
                        v -= (1 << s) - 1;
                    }
                    p[x & 1] += v;
                    out[(y0 + dy) * width + left + x] = p[x & 1].clamp(0, 0xffff) as u16;
                }
            }
            if bits.overran() {
                cut = Some(y0);
                break;
            }
        }
        if let Some(y0) = cut {
            let y0 = if cut_by_file { y0 } else { 0 };
            partial = true;
            lost += usize::from(y0 == 0);
            for row in out[y0 * width..].chunks_exact_mut(width) {
                row[left..left + widths[k]].fill(0);
            }
        }
        left += widths[k];
    }
    if lost == n {
        return Err("Panasonic raw data ends early".into());
    }
    Ok((out, partial))
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    /// The inverse of [`Bits`] for one block: write values where the reader will read them.
    struct Writer {
        block: Vec<u8>,
        at: u32,
        split: usize,
    }

    impl Writer {
        fn new(split: usize) -> Self {
            Self {
                block: vec![0; BLOCK + 2],
                at: 0,
                split,
            }
        }

        fn put(&mut self, n: u32, v: u32) {
            self.at = self.at.wrapping_sub(n) & (BLOCK as u32 * 8 - 1);
            let byte = ((self.at >> 3) ^ 0x3ff0) as usize;
            let word = (v & ((1 << n) - 1)) << (self.at & 7);
            self.block[byte] |= word as u8;
            self.block[byte + 1] |= (word >> 8) as u8;
        }

        /// The block as stored: its two parts swapped back at `split`.
        fn finish(self) -> Vec<u8> {
            let tail = self.split;
            [&self.block[tail..BLOCK], &self.block[..tail]].concat()
        }
    }

    #[gtest]
    fn bits_are_read_where_the_format_puts_them_across_blocks() {
        // Two blocks of noise; the reference unswaps each block and reads bit by bit.
        let data: Vec<u8> = (0..2 * BLOCK as u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 11) as u8)
            .collect();
        let split = 0x2008;
        let unswapped: Vec<Vec<u8>> = data
            .chunks(BLOCK)
            .map(|b| [&b[BLOCK - split..], &b[..BLOCK - split]].concat())
            .collect();
        let mut r = Bits::new(&data, split);
        let mut at = 0u32;
        let mut block = 0;
        // Reads totalling 128 bits a group, as every 14-pixel group of the format does.
        let pattern = [2u32, 2, 4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8];
        assert_eq!(pattern.iter().sum::<u32>(), 128);
        for k in 0..30_000usize {
            let n = pattern[k % pattern.len()];
            if at == 0 && k > 0 {
                block += 1;
            }
            at = at.wrapping_sub(n) & (BLOCK as u32 * 8 - 1);
            let first = (((at >> 3) ^ 0x3ff0) * 8 + (at & 7)) as usize;
            let bit = |i: usize| {
                unswapped[block]
                    .get(i / 8)
                    .map_or(0, |&b| u32::from(b >> (i % 8)) & 1)
            };
            let want = (0..n as usize).map(|j| bit(first + j) << j).sum::<u32>();
            expect_that!(r.take(n), eq(want), "read {k}");
        }
        expect_that!(block, eq(1));
    }

    #[gtest]
    fn a_row_of_starts_and_steps_decodes() {
        // One row of 14: every channel starts at once (nonzero high byte), then steps.
        let mut w = Writer::new(0x2008);
        let mut want = Vec::new();
        let mut pred = [0i32; 2];
        for i in 0..14usize {
            if i % 3 == 2 {
                w.put(2, 3); // shift 4 >> 0 = 4
            }
            let c = i & 1;
            if i < 2 {
                w.put(8, 0x40 + c as u32);
                w.put(4, 5);
                pred[c] = ((0x40 + c as i32) << 4) | 5;
            } else {
                let shift = 4;
                w.put(8, 0x90);
                pred[c] -= 0x80 << shift;
                pred[c] &= (1 << shift) - 1;
                pred[c] += 0x90 << shift;
            }
            want.push(pred[c] as u16);
        }
        let data = w.finish();
        assert_that!(decode_v4(&data, 14, 1, 0x2008), eq(&want));
    }

    /// Fields packed from a 16-byte block's top bit down, as RawFormat 6 stores them.
    fn v6_block(fields: &[(u32, u32)]) -> Vec<u8> {
        let mut at = 128;
        let mut word = 0u128;
        for &(n, v) in fields {
            at -= n;
            word |= u128::from(v) << at;
        }
        word.to_le_bytes().to_vec()
    }

    #[gtest]
    fn v6_blocks_decode_as_libraw_reads_them() {
        // Blocks seen in DC-GH5M2 and DC-S1H files, with LibRaw's samples for them: steps
        // from samples above the midpoint, values taken whole below it and at scale 3.
        let v12 = |b: [u32; 2], g: [(u32, [u32; 3]); 4]| {
            let mut f = vec![(12, b[0]), (12, b[1])];
            for (s, vs) in g {
                f.push((2, s));
                f.extend(vs.map(|v| (8, v)));
            }
            v6_block(&f)
        };
        let data = [
            v12(
                [448, 934],
                [
                    (1, [110, 45, 93]),
                    (2, [61, 66, 118]),
                    (0, [160, 227, 168]),
                    (1, [201, 138, 142]),
                ],
            ),
            v12(
                [1440, 3502],
                [
                    (0, [233, 117, 78]),
                    (2, [95, 110, 45]),
                    (3, [76, 152, 56]),
                    (3, [108, 42, 61]),
                ],
            ),
        ]
        .concat();
        expect_that!(
            decode_v6(&data, 14, 2, 12),
            eq(&[
                433, 919, 397, 753, 327, 485, 249, 457, 281, 556, 321, 702, 341, 730, //
                1425, 3487, 1530, 3476, 1480, 3344, 1408, 3012, 1201, 2417, 881, 1713, 657, 961,
            ])
        );
        let mut f = vec![(14, 1121), (14, 1760)];
        for vs in [[509, 512, 511], [505, 507, 511], [525, 507, 516]] {
            f.push((2, 0));
            f.extend(vs.map(|v| (10, v)));
        }
        expect_that!(
            decode_v6(&v6_block(&f), 11, 1, 14),
            eq(&[
                1106, 1745, 1103, 1745, 1102, 1738, 1097, 1737, 1110, 1732, 1114
            ])
        );
        // Short data leaves the rest at zero rather than failing.
        expect_that!(decode_v6(&[], 3, 1, 14), eq(&[0, 0, 0]));
    }

    #[rstest::rstest]
    #[case::twelve_row_aligned(12, 0, true)]
    #[case::fourteen_running_on(14, 0, false)]
    #[case::twelve_swapped(12, 0x1ff8, false)]
    fn packed_words_unpack(#[case] bits: u32, #[case] split: usize, #[case] aligned: bool) {
        let (w, h) = (23usize, 900usize);
        let samples: Vec<u16> = (0..w * h)
            .map(|i| ((i * 37 + i / w * 5) % (1 << bits)) as u16)
            .collect();
        let per_word = 128 / bits as usize;
        let stride = if aligned {
            w.div_ceil(per_word) * per_word
        } else {
            w
        };
        let words = (stride * h).div_ceil(per_word);
        let mut stream = vec![0u8; (words * 16).next_multiple_of(BLOCK)];
        for (n, &v) in (0..h)
            .flat_map(|r| (0..w).map(move |c| r * stride + c))
            .zip(&samples)
        {
            let (k, j) = (n / per_word, n % per_word);
            let mut word = u128::from_le_bytes(stream[k * 16..k * 16 + 16].try_into().unwrap());
            word |= u128::from(v) << (bits as usize * j);
            stream[k * 16..k * 16 + 16].copy_from_slice(&word.to_le_bytes());
        }
        // Stored with each block's parts swapped back.
        let stored: Vec<u8> = stream
            .chunks(BLOCK)
            .flat_map(|b| [&b[split..], &b[..split]].concat())
            .collect();
        assert_that!(
            decode_packed(&stored, w, h, bits, split, aligned),
            eq(&samples)
        );
    }

    /// The table of Panasonic's 14-bit cameras, as `(length, code)` per symbol.
    const V8_TABLE: [(u16, u16); 17] = [
        (6, 62),
        (7, 126),
        (6, 61),
        (5, 28),
        (4, 12),
        (3, 4),
        (3, 2),
        (2, 0),
        (3, 3),
        (3, 5),
        (4, 13),
        (5, 29),
        (6, 60),
        (8, 254),
        (8, 255),
        (12, 4094),
        (12, 4095),
    ];

    fn v8_table(table: &[(u16, u16)]) -> Vec<u8> {
        let mut out = (table.len() as u16).to_le_bytes().to_vec();
        for &(len, code) in table {
            out.extend(len.to_le_bytes());
            out.extend(code.to_le_bytes());
        }
        out
    }

    /// A format 8 file: its tags and data, coded from `samples` (`width` wide) in strips of
    /// `widths`, the inverse of [`decode_v8`].
    fn v8_file(samples: &[u16], width: usize, widths: &[usize]) -> (Vec<u8>, Vec<(u16, Vec<u8>)>) {
        let height = samples.len() / width;
        let mut file = vec![0u8; 8];
        let (mut offsets, mut lengths) = (Vec::new(), Vec::new());
        let mut left = 0;
        for &w in widths {
            let mut bits: Vec<bool> = Vec::new();
            let mut put = |n: u32, v: u32| bits.extend((0..n).rev().map(|i| v >> i & 1 == 1));
            for y0 in (0..height).step_by(2) {
                let mut pred = [[0i32; 2]; 2];
                if y0 > 0 {
                    for (dy, p) in pred.iter_mut().enumerate() {
                        let row = (y0 - 2 + dy) * width + left;
                        *p = [i32::from(samples[row]), i32::from(samples[row + 1])];
                    }
                }
                for x in 0..w {
                    for (dy, p) in pred.iter_mut().enumerate() {
                        let v = i32::from(samples[(y0 + dy) * width + left + x]);
                        let d = v - p[x & 1];
                        p[x & 1] = v;
                        let s = 32 - d.unsigned_abs().leading_zeros();
                        let (len, code) = V8_TABLE[s as usize];
                        put(u32::from(len), u32::from(code));
                        put(
                            s,
                            if d < 0 {
                                (d + (1 << s) - 1) as u32
                            } else {
                                d as u32
                            },
                        );
                    }
                }
            }
            offsets.push(file.len() as u32);
            lengths.push(bits.len() as u32);
            // Least significant bit first within each byte.
            file.extend(bits.chunks(8).map(|b| {
                b.iter()
                    .enumerate()
                    .fold(0u8, |a, (i, &on)| a | u8::from(on) << i)
            }));
            left += w;
        }
        let array = |words: Vec<Vec<u8>>| {
            let mut out = (words.len() as u16).to_le_bytes().to_vec();
            out.extend(words.concat());
            out
        };
        let tags = vec![
            (0x40, v8_table(&V8_TABLE)),
            (
                0x44,
                array(offsets.iter().map(|o| o.to_le_bytes().to_vec()).collect()),
            ),
            (
                0x46,
                array(lengths.iter().map(|o| o.to_le_bytes().to_vec()).collect()),
            ),
            (
                0x47,
                array(
                    widths
                        .iter()
                        .map(|&w| (w as u16).to_le_bytes().to_vec())
                        .collect(),
                ),
            ),
            (
                0x48,
                array(
                    widths
                        .iter()
                        .map(|_| (height as u16).to_le_bytes().to_vec())
                        .collect(),
                ),
            ),
        ];
        (file, tags)
    }

    fn v8_decode(
        file: &[u8],
        tags: &[(u16, Vec<u8>)],
        width: usize,
        height: usize,
    ) -> crate::Result<Vec<u16>> {
        v8_decoded(file, tags, width, height).map(|(samples, _)| samples)
    }

    fn v8_decoded(
        file: &[u8],
        tags: &[(u16, Vec<u8>)],
        width: usize,
        height: usize,
    ) -> crate::Result<(Vec<u16>, bool)> {
        decode_v8(
            file,
            |t| {
                tags.iter()
                    .find(|(k, _)| *k == t)
                    .map(|(_, v)| v.as_slice())
                    .ok_or_else(|| "missing".into())
            },
            width,
            height,
        )
    }

    proptest::proptest! {
        #[test]
        fn format_8_strips_decode_what_was_coded(
            halves in proptest::collection::vec(1usize..7, 1..4),
            pairs in 1usize..4,
            seed in proptest::prelude::any::<u64>(),
        ) {
            let widths: Vec<usize> = halves.iter().map(|h| h * 2).collect();
            let (width, height) = (widths.iter().sum::<usize>(), pairs * 2);
            // Smooth runs and 14-bit jumps, so every symbol up to 14 bits is used.
            let samples: Vec<u16> = (0..width * height as u64 as usize)
                .map(|i| {
                    let r = seed.wrapping_add(i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40;
                    (if r % 3 == 0 { r % 16384 } else { 8000 + r % 37 }) as u16
                })
                .collect();
            let (file, tags) = v8_file(&samples, width, &widths);
            proptest::prop_assert_eq!(v8_decode(&file, &tags, width, height).unwrap(), samples);
        }
    }

    #[gtest]
    fn a_format_8_code_that_another_begins_shadows_it() {
        let lut = v8_codes(&v8_table(&V8_TABLE)).unwrap();
        // (8, 0xff) begins both 12-bit codes, so a read of twelve ones finds it, not them.
        expect_that!(lut[0xfff0], eq((8, 14)));
        expect_that!(lut[0xff00], eq((8, 14)));
        expect_that!(lut[0x0000], eq((2, 7)));
        expect_that!(lut.iter().any(|&(len, _)| len == 12), eq(false));
    }

    #[rstest::rstest]
    #[case::too_many_symbols(v8_table(&[(4, 1); 18]))]
    #[case::no_symbols(v8_table(&[]))]
    #[case::zero_length(v8_table(&[(0, 0), (1, 1)]))]
    #[case::code_too_long_for_its_length(v8_table(&[(2, 4), (1, 0)]))]
    #[case::cut(v8_table(&V8_TABLE)[..20].to_vec())]
    fn malformed_format_8_tables_are_refused(#[case] table: Vec<u8>) {
        assert_that!(
            v8_codes(&table).unwrap_err().to_string(),
            contains_substring("malformed Huffman table")
        );
    }

    #[rstest::rstest]
    #[case::widths_short_of_the_image(14, 4, "malformed strips")]
    #[case::odd_height(10, 3, "malformed strips")]
    fn format_8_strips_must_tile_the_image(
        #[case] width: usize,
        #[case] height: usize,
        #[case] error: &str,
    ) {
        let samples = vec![9u16; 10 * 4];
        let (file, tags) = v8_file(&samples, 10, &[6, 4]);
        assert_that!(
            v8_decode(&file, &tags, width, height)
                .unwrap_err()
                .to_string(),
            contains_substring(error)
        );
    }

    #[gtest]
    fn format_8_data_cut_short_keeps_the_rows_before_the_cut() {
        let samples: Vec<u16> = (0..10 * 8).map(|i| (i * 977 % 16384) as u16).collect();
        let (mut file, tags) = v8_file(&samples, 10, &[6, 4]);
        let (full, _) = v8_decoded(&file, &tags, 10, 8).unwrap();
        expect_that!(full, eq(&samples));
        // Half of the last strip's data is gone: its first rows survive, the rest are zero.
        let offsets = &tags.iter().find(|(k, _)| *k == 0x44).unwrap().1;
        let start = u32::from_le_bytes(offsets[6..10].try_into().unwrap()) as usize;
        file.truncate(start + (file.len() - start) / 2);
        let (cut, partial) = v8_decoded(&file, &tags, 10, 8).unwrap();
        expect_that!(partial, eq(true));
        let rows = |v: &[u16], range: std::ops::Range<usize>| -> Vec<Vec<u16>> {
            v.chunks(10).map(|r| r[range.clone()].to_vec()).collect()
        };
        expect_that!(rows(&cut, 0..6), eq(&rows(&samples, 0..6)));
        let kept = rows(&cut, 6..10)
            .iter()
            .zip(rows(&samples, 6..10))
            .take_while(|(a, b)| *a == b)
            .count();
        expect_that!(kept, ge(2));
        expect_that!(kept, lt(8));
        expect_that!(kept % 2, eq(0));
        expect_that!(rows(&cut, 6..10)[kept..].concat(), each(eq(&0)));
        // A strip declaring fewer bits than its rows need is damaged: none of it is kept.
        let (file, mut tags) = v8_file(&samples, 10, &[6, 4]);
        let lengths = &mut tags.iter_mut().find(|(k, _)| *k == 0x46).unwrap().1;
        let half = u32::from_le_bytes(lengths[6..10].try_into().unwrap()) / 2;
        lengths[6..10].copy_from_slice(&half.to_le_bytes());
        let (lost, partial) = v8_decoded(&file, &tags, 10, 8).unwrap();
        expect_that!(partial, eq(true));
        expect_that!(rows(&lost, 0..6), eq(&rows(&samples, 0..6)));
        expect_that!(rows(&lost, 6..10).concat(), each(eq(&0)));
        // With every strip lost there is no image.
        let lengths = &mut tags.iter_mut().find(|(k, _)| *k == 0x46).unwrap().1;
        let half = u32::from_le_bytes(lengths[2..6].try_into().unwrap()) / 2;
        lengths[2..6].copy_from_slice(&half.to_le_bytes());
        expect_that!(
            v8_decode(&file, &tags, 10, 8).unwrap_err().to_string(),
            contains_substring("ends early")
        );
        // A strip starting past the end of the file is still refused.
        let offsets = &mut tags.iter_mut().find(|(k, _)| *k == 0x44).unwrap().1;
        offsets[6..10].copy_from_slice(&u32::MAX.to_le_bytes());
        expect_that!(
            v8_decode(&file, &tags, 10, 8).unwrap_err().to_string(),
            contains_substring("outside the file")
        );
    }

    #[gtest]
    fn a_format_8_code_outside_the_table_is_refused() {
        let (_, mut tags) = v8_file(&[9; 4], 2, &[2]);
        // Codes 0 and 10 only: a run of ones matches neither.
        tags[0].1 = v8_table(&[(1, 0), (2, 2)]);
        let file = [0xffu8; 16];
        tags[1].1 = [1u16.to_le_bytes().to_vec(), 0u32.to_le_bytes().to_vec()].concat();
        tags[2].1 = [1u16.to_le_bytes().to_vec(), 128u32.to_le_bytes().to_vec()].concat();
        expect_that!(
            v8_decode(&file, &tags, 2, 2).unwrap_err().to_string(),
            contains_substring("corrupt")
        );
    }
}
