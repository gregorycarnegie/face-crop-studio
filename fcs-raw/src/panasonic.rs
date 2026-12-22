//! Panasonic (and Leica) RW2, RWL and RAW: a TIFF with its own magic number whose raw
//! image is described by Panasonic's tags in IFD0, and coded by one of several generations
//! of Panasonic's compressor (tag 0x2d).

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
}
