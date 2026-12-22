//! bzip2 streams (blocks of Huffman-coded move-to-front indices over a Burrows-Wheeler
//! transform, with run lengths before and after), so that a RAW file someone compressed
//! with bzip2 still opens. Written from the published format; every block's CRC is checked.

use crate::{Error, Result};

const BLOCK_MAGIC: u64 = 0x3141_5926_5359;
const END_MAGIC: u64 = 0x1772_4538_5090;
const MAX_CODE: usize = 20;

/// True for a bzip2 stream: "BZh" and a block size of 1 to 9.
pub(crate) fn is_bzip2(bytes: &[u8]) -> bool {
    bytes.len() > 4 && bytes.starts_with(b"BZh") && (b'1'..=b'9').contains(&bytes[3])
}

fn corrupt() -> Error {
    Error::from("bzip2 data is corrupt")
}

/// MSB-first bits.
struct Bits<'a> {
    data: &'a [u8],
    at: usize,
    buf: u64,
    count: u32,
}

impl Bits<'_> {
    /// The next `n` (at most 32) bits.
    fn take(&mut self, n: u32) -> Result<u32> {
        while self.count < n {
            let b = *self.data.get(self.at).ok_or("bzip2 data ends early")?;
            self.at += 1;
            self.buf = (self.buf << 8) | u64::from(b);
            self.count += 8;
        }
        self.count -= n;
        Ok(((self.buf >> self.count) & ((1u64 << n) - 1)) as u32)
    }

    fn bit(&mut self) -> Result<bool> {
        Ok(self.take(1)? == 1)
    }
}

/// A canonical Huffman code, decoded a bit at a time.
struct Table {
    first: [u32; MAX_CODE + 1],
    count: [u32; MAX_CODE + 1],
    offset: [u32; MAX_CODE + 1],
    sorted: Vec<u16>,
}

impl Table {
    fn new(lengths: &[u8]) -> Table {
        let mut count = [0u32; MAX_CODE + 1];
        for &l in lengths {
            count[usize::from(l)] += 1;
        }
        let mut sorted: Vec<u16> = (0..lengths.len() as u16).collect();
        sorted.sort_by_key(|&s| lengths[usize::from(s)]);
        let (mut first, mut offset) = ([0u32; MAX_CODE + 1], [0u32; MAX_CODE + 1]);
        let (mut code, mut index) = (0u32, 0u32);
        for l in 1..=MAX_CODE {
            first[l] = code;
            offset[l] = index;
            code = (code + count[l]) << 1;
            index += count[l];
        }
        Table {
            first,
            count,
            offset,
            sorted,
        }
    }

    fn decode(&self, bits: &mut Bits) -> Result<usize> {
        let mut code = 0u32;
        for l in 1..=MAX_CODE {
            code = (code << 1) | u32::from(bits.bit()?);
            let i = code.wrapping_sub(self.first[l]);
            if i < self.count[l] {
                return Ok(usize::from(self.sorted[(self.offset[l] + i) as usize]));
            }
        }
        Err(corrupt())
    }
}

/// bzip2's CRC-32: polynomial 0x04c11db7, most significant bit first.
fn crc32(data: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut t = [0u32; 256];
        let mut i = 0;
        while i < 256 {
            let mut c = (i as u32) << 24;
            let mut k = 0;
            while k < 8 {
                c = if c & 0x8000_0000 != 0 {
                    (c << 1) ^ 0x04c1_1db7
                } else {
                    c << 1
                };
                k += 1;
            }
            t[i] = c;
            i += 1;
        }
        t
    };
    !data.iter().fold(!0u32, |c, &b| {
        (c << 8) ^ TABLE[((c >> 24) as u8 ^ b) as usize]
    })
}

/// Decompress `bytes`, one or more concatenated streams, refusing output over `limit` bytes.
pub(crate) fn decompress(bytes: &[u8], limit: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut bits = Bits {
        data: bytes,
        at: 0,
        buf: 0,
        count: 0,
    };
    loop {
        if !is_bzip2(&bytes[bits.at..]) {
            return Err(Error::from("not a bzip2 stream"));
        }
        let max_block = usize::from(bytes[bits.at + 3] - b'0') * 100_000;
        bits.at += 4;
        let mut combined = 0u32;
        loop {
            let magic = (u64::from(bits.take(24)?) << 24) | u64::from(bits.take(24)?);
            let crc = bits.take(32)?;
            if magic == END_MAGIC {
                if crc != combined {
                    return Err(corrupt());
                }
                break;
            }
            if magic != BLOCK_MAGIC {
                return Err(corrupt());
            }
            let start = out.len();
            block(&mut bits, max_block, limit, &mut out)?;
            let got = crc32(&out[start..]);
            if got != crc {
                return Err(corrupt());
            }
            combined = combined.rotate_left(1) ^ got;
        }
        // A stream ends on a byte boundary; anything after it but another stream is ignored.
        bits.count = 0;
        if !is_bzip2(&bytes[bits.at..]) {
            return Ok(out);
        }
    }
}

/// One block, appended to `out`.
fn block(bits: &mut Bits, max_block: usize, limit: usize, out: &mut Vec<u8>) -> Result<()> {
    if bits.bit()? {
        return Err(Error::from("randomised bzip2 blocks are not supported"));
    }
    let origin = bits.take(24)? as usize;
    // The bytes the block uses, in order.
    let ranges = bits.take(16)?;
    let mut used = Vec::new();
    for i in 0..16 {
        if ranges & (0x8000 >> i) != 0 {
            let map = bits.take(16)?;
            used.extend(
                (0..16)
                    .filter(|j| map & (0x8000 >> j) != 0)
                    .map(|j| (i * 16 + j) as u8),
            );
        }
    }
    if used.is_empty() {
        return Err(corrupt());
    }
    let alphabet = used.len() + 2;
    let groups = bits.take(3)? as usize;
    let selectors = bits.take(15)? as usize;
    if !(2..=6).contains(&groups) || selectors == 0 {
        return Err(corrupt());
    }
    // Which table each 50 symbols use: move-to-front indices in unary.
    let mut order: Vec<u8> = (0..groups as u8).collect();
    let mut chosen = Vec::with_capacity(selectors);
    for _ in 0..selectors {
        let mut j = 0;
        while bits.bit()? {
            j += 1;
            if j == groups {
                return Err(corrupt());
            }
        }
        let g = order.remove(j);
        order.insert(0, g);
        chosen.push(g);
    }
    // Each table's code lengths: a start, then per symbol steps of plus or minus one.
    let mut tables = Vec::with_capacity(groups);
    for _ in 0..groups {
        let mut len = bits.take(5)?;
        let mut lengths = vec![0u8; alphabet];
        for l in &mut lengths {
            loop {
                if !(1..=MAX_CODE as u32).contains(&len) {
                    return Err(corrupt());
                }
                if !bits.bit()? {
                    break;
                }
                len = if bits.bit()? { len - 1 } else { len + 1 };
            }
            *l = len as u8;
        }
        tables.push(Table::new(&lengths));
    }
    // Symbols: runs of the front byte (RUNA and RUNB as bijective base-2 digits), else a
    // move-to-front index plus one, until the end of the block.
    let end = alphabet - 1;
    let mut front = used.clone();
    let mut last = Vec::new();
    let (mut run, mut digit) = (0usize, 0u32);
    let mut left = 0;
    let mut selector = chosen.iter();
    let mut table = &tables[0];
    loop {
        if left == 0 {
            table = &tables[usize::from(*selector.next().ok_or_else(corrupt)?)];
            left = 50;
        }
        left -= 1;
        let symbol = table.decode(bits)?;
        if symbol <= 1 {
            if digit > 20 {
                return Err(corrupt());
            }
            run += (symbol + 1) << digit;
            digit += 1;
            continue;
        }
        if run > 0 {
            if last.len() + run > max_block {
                return Err(corrupt());
            }
            last.resize(last.len() + run, front[0]);
            (run, digit) = (0, 0);
        }
        if symbol == end {
            break;
        }
        let i = symbol - 1;
        if i >= front.len() || last.len() >= max_block {
            return Err(corrupt());
        }
        let b = front.remove(i);
        front.insert(0, b);
        last.push(b);
    }
    if origin >= last.len() {
        return Err(corrupt());
    }
    // The inverse transform: where each byte of the last column came from.
    let mut start = [0usize; 256];
    for &b in &last {
        start[usize::from(b)] += 1;
    }
    let mut sum = 0;
    for s in &mut start {
        (*s, sum) = (sum, sum + *s);
    }
    let mut next = vec![0u32; last.len()];
    for (i, &b) in last.iter().enumerate() {
        next[start[usize::from(b)]] = i as u32;
        start[usize::from(b)] += 1;
    }
    // Then the first run-length stage: four equal bytes are followed by a repeat count.
    let mut p = next[origin] as usize;
    let (mut previous, mut same) = (None, 0);
    for _ in 0..last.len() {
        let b = last[p];
        p = next[p] as usize;
        if same == 4 {
            let repeat = previous.unwrap_or(0);
            if out.len() + usize::from(b) > limit {
                return Err(Error::from("bzip2 data decompresses past the size limit"));
            }
            out.resize(out.len() + usize::from(b), repeat);
            same = 0;
            continue;
        }
        if out.len() >= limit {
            return Err(Error::from("bzip2 data decompresses past the size limit"));
        }
        out.push(b);
        if previous == Some(b) {
            same += 1;
        } else {
            (previous, same) = (Some(b), 1);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    /// 250,000 bytes of `pattern()` compressed by Python's bz2 at level 1: two blocks once
    /// the runs of 300 are shortened, so runs past four and the run codes are both met.
    const TWO_BLOCKS: &str = include_str!("bzip2_test_vector.hex");

    fn pattern() -> Vec<u8> {
        (0..250_000u32)
            .map(|i| match i % 1000 {
                0..=299 => b'x',
                k => (k * 7 % 26) as u8 + b'a',
            })
            .collect()
    }

    fn vector() -> Vec<u8> {
        let hex = TWO_BLOCKS.trim();
        (0..hex.len() / 2)
            .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    }

    #[gtest]
    fn decompresses_two_blocks_to_the_original() {
        expect_that!(decompress(&vector(), 1 << 20).unwrap(), eq(&pattern()));
    }

    #[gtest]
    fn concatenated_streams_join() {
        let mut two = vector();
        two.extend(vector());
        let want: Vec<u8> = pattern().into_iter().cycle().take(500_000).collect();
        expect_that!(decompress(&two, 1 << 20).unwrap(), eq(&want));
    }

    #[gtest]
    fn damage_a_cut_and_the_limit_are_refused() {
        let v = vector();
        let mut flipped = v.clone();
        flipped[v.len() / 2] ^= 0x10;
        expect_true!(decompress(&flipped, 1 << 20).is_err());
        expect_true!(decompress(&v[..v.len() - 9], 1 << 20).is_err());
        expect_true!(decompress(&v, 100_000).is_err());
        expect_true!(decompress(b"BZh9", 1 << 20).is_err());
    }

    #[gtest]
    fn decode_unwraps_one_level_and_reads_what_is_inside() {
        let bytes = |hex: &str| -> Vec<u8> {
            (0..hex.len() / 2)
                .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap())
                .collect()
        };
        // bzip2 of bzip2 of "raw": refused rather than unwrapped again.
        let nested = bytes(
            "425a683931415926535967d1294a0000097fe0c22040a0650020203000c930206004806200204002\
             002000318c00000001534c83434d34c4f24f08add98d79e62a6c718fa540f02d6dfe11420547fe5\
             58222e05dc914e142419f44a528",
        );
        let err = crate::decode(&nested).unwrap_err().to_string();
        expect_that!(err, contains_substring("another bzip2"));
        // bzip2 of text: the inner bytes are what is refused.
        let text = bytes(
            "425a6839314159265359338f51f70000079180400023259480200021a0d034201a69a384a2596c66\
             d11d488f177245385090338f51f7",
        );
        let err = crate::decode(&text).unwrap_err().to_string();
        expect_that!(err, not(contains_substring("bzip2")));
    }

    #[gtest]
    fn the_crc_is_bzip2_s() {
        // The CRC-32/BZIP2 check value.
        expect_that!(crc32(b"123456789"), eq(0xfc89_1918));
    }
}
