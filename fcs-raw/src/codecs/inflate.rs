//! Inflate (RFC 1951) inside a zlib wrapper (RFC 1950), for deflate-compressed DNG tiles.
//! Written from the RFCs; output stops at the size the caller expects, so a crafted stream
//! cannot make it grow without bound.

use crate::Result;

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
/// The order code-length code lengths arrive in.
const CLEN_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];
const MAX_BITS: u32 = 15;

struct Bits<'a> {
    data: &'a [u8],
    /// Bits read so far.
    at: usize,
}

impl Bits<'_> {
    /// The next `n` (at most 24) bits, first bit lowest, zeros past the end.
    fn peek(&self, n: u32) -> u32 {
        let byte = self.at / 8;
        let mut word = 0u32;
        for i in 0..4 {
            word |= u32::from(self.data.get(byte + i).copied().unwrap_or(0)) << (8 * i);
        }
        (word >> (self.at % 8)) & ((1 << n) - 1)
    }

    fn take(&mut self, n: u32) -> Result<u32> {
        let v = self.peek(n);
        self.at += n as usize;
        if self.at > self.data.len() * 8 {
            return Err("deflate stream ends early".into());
        }
        Ok(v)
    }
}

/// A canonical Huffman code as a table over the next 15 bits: each entry the symbol and its
/// code's length (0 where no code starts).
struct Code(Vec<(u16, u8)>);

impl Code {
    fn new(lengths: &[u8]) -> Result<Self> {
        let mut count = [0u16; MAX_BITS as usize + 1];
        for &l in lengths {
            count[usize::from(l)] += 1;
        }
        count[0] = 0;
        let mut next = [0u32; MAX_BITS as usize + 2];
        let mut code = 0u32;
        for len in 1..=MAX_BITS as usize {
            code = (code + u32::from(count[len - 1])) << 1;
            next[len] = code;
            if code + u32::from(count[len]) > 1 << len {
                return Err("deflate Huffman code is oversubscribed".into());
            }
        }
        let mut table = vec![(0u16, 0u8); 1 << MAX_BITS];
        for (symbol, &len) in lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let len = u32::from(len);
            let c = next[len as usize];
            next[len as usize] += 1;
            // Codes are sent first bit first, so the table is indexed by the code reversed.
            let reversed = c.reverse_bits() >> (32 - len);
            for fill in (reversed..1 << MAX_BITS).step_by(1 << len) {
                table[fill as usize] = (symbol as u16, len as u8);
            }
        }
        Ok(Self(table))
    }

    fn decode(&self, bits: &mut Bits) -> Result<usize> {
        let (symbol, len) = self.0[bits.peek(MAX_BITS) as usize];
        if len == 0 {
            return Err("deflate stream has an invalid code".into());
        }
        bits.take(u32::from(len))?;
        Ok(usize::from(symbol))
    }
}

/// Inflate a zlib stream to at most `limit` bytes. The Adler-32 trailer is not checked:
/// a damaged tile shows as damaged pixels, as with the other codecs.
pub(crate) fn zlib(data: &[u8], limit: usize) -> Result<Vec<u8>> {
    let [cmf, flg, ..] = *data else {
        return Err("zlib stream is too short".into());
    };
    if cmf & 0x0f != 8 || (u16::from(cmf) << 8 | u16::from(flg)) % 31 != 0 || flg & 0x20 != 0 {
        return Err("zlib stream header is invalid".into());
    }
    inflate(&data[2..], limit)
}

/// Inflate a raw deflate stream to at most `limit` bytes.
pub(crate) fn inflate(data: &[u8], limit: usize) -> Result<Vec<u8>> {
    let mut bits = Bits { data, at: 0 };
    let mut out: Vec<u8> = Vec::with_capacity(limit.min(1 << 26));
    loop {
        let last = bits.take(1)? == 1;
        match bits.take(2)? {
            0 => {
                bits.at = bits.at.next_multiple_of(8);
                let len = bits.take(16)? as usize;
                if bits.take(16)? as usize != !len & 0xffff {
                    return Err("deflate stored block length is invalid".into());
                }
                let start = bits.at / 8;
                let block = data
                    .get(start..start + len)
                    .ok_or("deflate stream ends early")?;
                out.extend_from_slice(&block[..block.len().min(limit - out.len())]);
                bits.at += len * 8;
            }
            1 => {
                let mut lengths = [8u8; 288];
                lengths[144..256].fill(9);
                lengths[256..280].fill(7);
                block(
                    &mut bits,
                    &Code::new(&lengths)?,
                    &Code::new(&[5; 30])?,
                    &mut out,
                    limit,
                )?;
            }
            2 => {
                let (lit, dist) = dynamic_codes(&mut bits)?;
                block(&mut bits, &lit, &dist, &mut out, limit)?;
            }
            _ => return Err("deflate block type is invalid".into()),
        }
        if last || out.len() >= limit {
            return Ok(out);
        }
    }
}

fn dynamic_codes(bits: &mut Bits) -> Result<(Code, Code)> {
    let hlit = bits.take(5)? as usize + 257;
    let hdist = bits.take(5)? as usize + 1;
    let hclen = bits.take(4)? as usize + 4;
    let mut clen = [0u8; 19];
    for &i in &CLEN_ORDER[..hclen] {
        clen[i] = bits.take(3)? as u8;
    }
    let clen = Code::new(&clen)?;
    let mut lengths = vec![0u8; hlit + hdist];
    let mut i = 0;
    while i < lengths.len() {
        let (value, repeat) = match clen.decode(bits)? {
            sym @ 0..=15 => (sym as u8, 1),
            16 => {
                let prev = *lengths[..i]
                    .last()
                    .ok_or("deflate repeats a missing length")?;
                (prev, 3 + bits.take(2)? as usize)
            }
            17 => (0, 3 + bits.take(3)? as usize),
            _ => (0, 11 + bits.take(7)? as usize),
        };
        let run = lengths
            .get_mut(i..i + repeat)
            .ok_or("deflate code lengths overrun")?;
        run.fill(value);
        i += repeat;
    }
    if lengths[256] == 0 {
        return Err("deflate block has no end code".into());
    }
    Ok((Code::new(&lengths[..hlit])?, Code::new(&lengths[hlit..])?))
}

fn block(bits: &mut Bits, lit: &Code, dist: &Code, out: &mut Vec<u8>, limit: usize) -> Result<()> {
    while out.len() < limit {
        let sym = lit.decode(bits)?;
        match sym {
            0..=255 => out.push(sym as u8),
            256 => return Ok(()),
            _ => {
                let k = sym - 257;
                let len = *LEN_BASE.get(k).ok_or("deflate length code is invalid")? as usize
                    + bits.take(u32::from(LEN_EXTRA[k]))? as usize;
                let d = dist.decode(bits)?;
                let back = *DIST_BASE.get(d).ok_or("deflate distance code is invalid")? as usize
                    + bits.take(u32::from(DIST_EXTRA[d]))? as usize;
                let from = out
                    .len()
                    .checked_sub(back)
                    .ok_or("deflate distance reaches before the start")?;
                // Copies may overlap what they write, so byte by byte.
                for j in 0..len.min(limit - out.len()) {
                    out.push(out[from + j]);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn zlib_streams_round_trip(
            seed in proptest::collection::vec(any::<u8>(), 0..64),
            repeats in 1usize..400,
            level in 0u8..=10,
        ) {
            // Repetitive with noise, so every block type and long matches all appear.
            let data: Vec<u8> = (0..repeats)
                .flat_map(|r| seed.iter().map(move |&b| b.wrapping_add((r % 7) as u8)))
                .collect();
            let packed = miniz_oxide::deflate::compress_to_vec_zlib(&data, level);
            prop_assert_eq!(zlib(&packed, data.len()).unwrap(), data);
        }
    }

    #[gtest]
    fn output_stops_at_the_limit() {
        let data = vec![7u8; 100_000];
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&data, 6);
        expect_that!(zlib(&packed, 10).unwrap(), eq(&vec![7u8; 10]));
    }

    #[gtest]
    fn damage_is_refused() {
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(b"hello hello hello", 6);
        expect_that!(
            zlib(&packed[..1], 99).unwrap_err().to_string(),
            contains_substring("short")
        );
        expect_that!(
            zlib(&[0x78, 0x9d], 99).unwrap_err().to_string(),
            contains_substring("header")
        );
        expect_that!(
            zlib(&packed[..packed.len() / 2], 99)
                .unwrap_err()
                .to_string(),
            contains_substring("ends early")
        );
        // Block type 3 does not exist.
        expect_that!(
            inflate(&[0b111], 99).unwrap_err().to_string(),
            contains_substring("type")
        );
        // A stored block whose length check disagrees.
        expect_that!(
            inflate(&[1, 5, 0, 0, 0], 99).unwrap_err().to_string(),
            contains_substring("stored")
        );
    }
}
