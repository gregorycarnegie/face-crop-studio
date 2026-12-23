//! Kodak's compression 65000, checked by tools/verus: every byte read lies in the data,
//! every block index in its block, and no shift or predictor overflows.
// Verus takes neither range patterns nor `?`; it reads plain comparisons and matches.
#![allow(
    clippy::manual_range_contains,
    clippy::question_mark,
    clippy::manual_div_ceil
)]

// Lemmas the proofs call; normal builds erase the proofs.
#[allow(unused_imports)]
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// The data ends before a block does.
#[derive(Debug, PartialEq, Eq)]
pub struct Short;

/// Compression 65000: each row in blocks of up to 256 samples, read on from one block to the
/// next. A block opens with a 4-bit length per sample (rounded up to four samples), two to a
/// byte, low half first. If any length exceeds 12 the block is stored: every eight samples
/// as six 16-bit words in the file's byte order, whose low 12 bits are six samples and whose
/// top nibbles make the other two. Otherwise the differences follow, low bits first in
/// 16-bit big-endian words (two bytes on their own first when the rounded count is not a
/// multiple of eight), signed as lossless JPEG signs them, each added to the last sample of
/// its column parity in the block.
pub fn decode_65000(data: &[u8], w: usize, h: usize, little: bool) -> (r: Result<Vec<u16>, Short>)
    requires
        w * h <= usize::MAX,
        w <= usize::MAX - 256,
{
    let mut at: usize = 0;
    let mut out = Vec::with_capacity(w * h);
    let mut row: usize = 0;
    while row < h
        invariant
            at <= data.len(),
            w <= usize::MAX - 256,
        decreases h - row,
    {
        let mut col: usize = 0;
        while col < w
            invariant
                at <= data.len(),
                w <= usize::MAX - 256,
                col <= w + 255,
            decreases w + 256 - col,
        {
            let n = if w - col < 256 { w - col } else { 256 };
            let size = (n + 3) / 4 * 4;
            proof {
                lemma_fundamental_div_mod((n + 3) as int, 4);
                lemma_mod_bound((n + 3) as int, 4);
                assert(n <= size <= 256 && size % 4 == 0);
            }
            if size / 2 > data.len() - at {
                return Err(Short);
            }
            let mut lens: Vec<u32> = Vec::with_capacity(size);
            let mut k: usize = 0;
            while k < size / 2
                invariant
                    at + size / 2 <= data.len(),
                    lens.len() == 2 * k,
                    k <= size / 2,
                    forall|i: int| 0 <= i < lens.len() ==> #[trigger] lens[i] <= 15,
                decreases size / 2 - k,
            {
                let c = data[at + k];
                proof {
                    assert(c & 15 <= 15 && c >> 4u8 <= 15) by (bit_vector);
                }
                lens.push((c & 15) as u32);
                lens.push((c >> 4u8) as u32);
                k += 1;
            }
            let mut stored = false;
            let mut i: usize = 0;
            while i < lens.len()
                invariant
                    !stored ==> forall|j: int| 0 <= j < i ==> #[trigger] lens[j] <= 12,
                decreases lens.len() - i,
            {
                if lens[i] > 12 {
                    stored = true;
                }
                i += 1;
            }
            let mut block: Vec<u16> = Vec::with_capacity(size + 8);
            if stored {
                let mut e: usize = 0;
                while e < size
                    invariant
                        at <= data.len(),
                        block.len() == e,
                        e <= size + 7,
                        size <= 256,
                    decreases size + 8 - e,
                {
                    if 12 > data.len() - at {
                        return Err(Short);
                    }
                    let mut words = [0u16; 6];
                    let mut j: usize = 0;
                    while j < 6
                        invariant
                            at + 12 <= data.len(),
                        decreases 6 - j,
                    {
                        let (b0, b1) = (data[at + 2 * j] as u16, data[at + 2 * j + 1] as u16);
                        words[j] = if little { b0 | b1 << 8u16 } else { b0 << 8u16 | b1 };
                        j += 1;
                    }
                    at += 12;
                    let top0 = words[0] >> 12u16 << 8u16 | words[2] >> 12u16 << 4u16 | words[4] >> 12u16;
                    let top1 = words[1] >> 12u16 << 8u16 | words[3] >> 12u16 << 4u16 | words[5] >> 12u16;
                    block.push(top0);
                    block.push(top1);
                    let mut j: usize = 0;
                    while j < 6
                        invariant
                            block.len() == e + 2 + j,
                            j <= 6,
                        decreases 6 - j,
                    {
                        block.push(words[j] & 0xfff);
                        j += 1;
                    }
                    e += 8;
                }
            } else {
                at += size / 2;
                let (mut buf, mut have) = (0u64, 0u32);
                if size % 8 == 4 {
                    if 2 > data.len() - at {
                        return Err(Short);
                    }
                    buf = (data[at] as u64) << 8u64 | data[at + 1] as u64;
                    at += 2;
                    have = 16;
                }
                let mut pred = [0i32; 2];
                let mut i: usize = 0;
                while i < lens.len()
                    invariant
                        at <= data.len(),
                        lens.len() == size,
                        size <= 256,
                        block.len() == i,
                        have <= 43,
                        forall|j: int| 0 <= j < lens.len() ==> #[trigger] lens[j] <= 12,
                        forall|c: int| 0 <= c < 2 ==> -4096 * i <= #[trigger] pred[c] <= 4096 * i,
                    decreases lens.len() - i,
                {
                    let len = lens[i];
                    if have < len {
                        if 4 > data.len() - at {
                            return Err(Short);
                        }
                        let word = (data[at + 2] as u32) << 24u32 | (data[at + 3] as u32) << 16u32
                            | (data[at] as u32) << 8u32 | data[at + 1] as u32;
                        at += 4;
                        buf |= (word as u64) << (have as u64);
                        have += 32;
                    }
                    proof {
                        assert(1 <= (1u64 << (len as u64)) <= 4096) by (bit_vector) requires len <= 12u32;
                    }
                    let mask = (1u64 << (len as u64)) - 1;
                    let low = buf & mask;
                    proof {
                        assert(low < 4096) by (bit_vector)
                            requires len <= 12u32, low == buf & (((1u64 << (len as u64)) - 1) as u64);
                    }
                    let mut diff = low as i32;
                    buf >>= len as u64;
                    have -= len;
                    if len > 0 && diff >> (len - 1) == 0 {
                        proof {
                            assert(1 <= (1i32 << len) <= 4096) by (bit_vector) requires 1 <= len <= 12u32;
                        }
                        diff -= (1i32 << len) - 1;
                    }
                    let c = i % 2;
                    pred[c] += diff;
                    block.push(pred[c] as u16);
                    i += 1;
                }
            }
            let mut i: usize = 0;
            while i < n
                invariant
                    n <= block.len(),
                decreases n - i,
            {
                out.push(block[i]);
                i += 1;
            }
            col += 256;
        }
        row += 1;
    }
    Ok(out)
}

} // verus!
