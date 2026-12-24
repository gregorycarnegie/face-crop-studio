//! Phase One's IIQ rows (formats 1 and 2, and Sv2) and Hasselblad's predictor-8 rows, both
//! read with the shared word reader, checked by tools/verus: every table and output index
//! lies in its slice and nothing overflows. The predictors that sum differences across a row
//! wrap, as release builds always did.
// Verus takes neither range patterns nor `?`; it reads plain comparisons and matches.
#![allow(
    clippy::manual_range_contains,
    clippy::question_mark,
    clippy::manual_is_multiple_of
)]

use crate::bits::words::Words;
use vstd::prelude::*;

verus! {

/// The bit lengths a row's unary prefixes choose between, two to a prefix length.
pub const LENGTHS: [u32; 10] = [8, 7, 6, 9, 11, 10, 5, 12, 14, 13];
/// The length that means a whole 16-bit sample follows.
pub const LITERAL: u32 = 14;
/// IIQ Sv2's ranges for a prefix of 2 to 6 zeros, by the bit after it; 12 means literal.
pub const SV2_RANGES: [[u32; 2]; 5] = [[6, 5], [4, 7], [9, 8], [3, 10], [12, 11]];
/// The Sv2 range that means a whole 14-bit sample follows.
pub const SV2_LITERAL: u32 = 12;

/// Why a Hasselblad scan could not be decoded.
#[derive(Debug, PartialEq, Eq)]
pub enum Fault {
    /// A prefix no code begins.
    Code,
    /// The data ends early.
    Short,
}

/// One bit.
fn bit(bits: &mut Words) -> (b: u32)
    requires
        old(bits).wf(),
    ensures
        final(bits).wf(),
        final(bits).data == old(bits).data,
        b < 2,
{
    let b = bits.take(1);
    proof {
        assert(b < (1u32 << 1u32) ==> b < 2) by (bit_vector);
    }
    b
}

/// One row of `w` samples of IIQ formats 1 and 2: every eight columns a unary prefix per
/// column parity picks a bit length; each sample adds a difference to the last of its
/// parity, or at the literal length replaces it. The last columns are all literal.
pub fn row(data: &[u8], w: usize) -> Vec<u16> {
    let mut bits = Words::new(data);
    let (mut len, mut pred) = ([0u32; 2], [0i32; 2]);
    let mut out = Vec::with_capacity(w);
    let mut x: usize = 0;
    while x < w
        invariant
            bits.wf(),
            forall|c: int| 0 <= c < 2 ==> #[trigger] len[c] <= LITERAL,
        decreases w - x,
    {
        if x >= w & !7usize {
            len = [LITERAL; 2];
        } else if x % 8 == 0 {
            let mut c: usize = 0;
            while c < 2
                invariant
                    bits.wf(),
                    forall|c: int| 0 <= c < 2 ==> #[trigger] len[c] <= LITERAL,
                decreases 2 - c,
            {
                let mut zeros: usize = 0;
                loop
                    invariant
                        bits.wf(),
                        zeros <= 5,
                    decreases 5 - zeros,
                {
                    if zeros >= 5 || bit(&mut bits) != 0 {
                        break;
                    }
                    zeros += 1;
                }
                // A one at once keeps the length; one to five zeros pick from the table.
                if zeros > 0 {
                    let b = bit(&mut bits);
                    len[c] = LENGTHS[(zeros - 1) * 2 + b as usize];
                }
                c += 1;
            }
        }
        let k = x % 2;
        let n = len[k];
        let v = if n == LITERAL {
            bits.take(16) as i32
        } else {
            // A length never chosen (damage) reads nothing and adds nothing.
            let t = bits.take(n);
            let half = 1i32 << n.saturating_sub(1);
            proof {
                assert(n < 14 ==> t < (1u32 << n) ==> t < 8192) by (bit_vector);
                assert(n < 14 ==> 1 <= (1i32 << ((if n > 0 { n - 1 } else { 0 }) as u32)) <= 4096)
                    by (bit_vector);
            }
            pred[k].wrapping_add(t as i32 + 1 - half)
        };
        pred[k] = v;
        out.push(if v < 0 { 0 } else if v > 0xffff { 0xffffu16 } else { v as u16 });
        x += 1;
    }
    out
}

/// An IIQ Sv2 range code: "1" then a bit keeps the last range or adds one, "01" takes one
/// away, and two to six zeros then a bit (the sixth zero needing no closing one) name it.
pub fn sv2_range(bits: &mut Words, last: u32) -> (r: u32)
    requires
        old(bits).wf(),
        1 <= last <= SV2_LITERAL,
    ensures
        final(bits).wf(),
        final(bits).data == old(bits).data,
        1 <= r <= SV2_LITERAL,
{
    if bit(bits) == 1 {
        return (last + bit(bits)).min(SV2_LITERAL);
    }
    let mut zeros: usize = 1;
    loop
        invariant
            bits.wf(),
            bits.data == old(bits).data,
            1 <= zeros <= 6,
        decreases 6 - zeros,
    {
        if zeros >= 6 || bit(bits) != 0 {
            break;
        }
        zeros += 1;
    }
    if zeros == 1 {
        // A range of nothing is damage; keep reading one-bit ranges.
        return last.saturating_sub(1).max(1);
    }
    SV2_RANGES[zeros - 2][bit(bits) as usize]
}

/// One IIQ Sv2 row of `w` (at least 8) samples, 14 bits each: a 33-bit header, eight
/// literals, then eight columns at a time a range per column parity and a field width for
/// both. Each sample adds to the last of its parity a difference in that range, its field
/// scaled to it (the low bits dropped, and a one added); the literal range replaces it.
/// The columns past the last multiple of eight are literal.
pub fn sv2_row(data: &[u8], w: usize) -> Vec<u16> {
    let mut bits = Words::new(data);
    bits.take(32);
    bits.take(1);
    let mut out: Vec<i32> = Vec::new();
    while out.len() < 8
        invariant
            bits.wf(),
            out.len() <= 8,
        decreases 8 - out.len(),
    {
        out.push(bits.take(14) as i32);
    }
    let mut last = [out[6], out[7]];
    let mut range = [SV2_LITERAL; 2];
    let end = w & !7usize;
    proof {
        assert((w & !7usize) % 8 == 0) by (bit_vector);
    }
    let mut col: usize = 8;
    while col < end
        invariant
            bits.wf(),
            col % 8 == 0,
            end % 8 == 0,
            forall|p: int| 0 <= p < 2 ==> 1 <= #[trigger] range[p] <= SV2_LITERAL,
        decreases end - col,
    {
        let r0 = sv2_range(&mut bits, range[0]);
        let r1 = sv2_range(&mut bits, range[1]);
        range = [r0, r1];
        let width = if bit(&mut bits) == 1 {
            3
        } else {
            let t = bits.take(2);
            proof {
                assert(t < (1u32 << 2u32) ==> t < 4) by (bit_vector);
            }
            4 + t
        };
        let mut i: usize = 0;
        while i < 8
            invariant
                bits.wf(),
                3 <= width <= 7,
                forall|p: int| 0 <= p < 2 ==> 1 <= #[trigger] range[p] <= SV2_LITERAL,
            decreases 8 - i,
        {
            let (p, n) = (i % 2, range[i % 2]);
            let v = if n >= SV2_LITERAL {
                bits.take(14) as i32
            } else {
                let t = bits.take(width);
                proof {
                    assert(t < (1u32 << width) ==> t < 128) by (bit_vector) requires width <= 7u32;
                }
                let wide = t as i64;
                proof {
                    assert(0 <= (wide << n) < 0x4_0000 && 0 <= ((wide << n) >> width) < 0x4_0000)
                        by (bit_vector)
                        requires 0 <= wide < 128i64, n <= 11u32, width <= 7u32;
                    assert(1 <= (1i32 << ((n - 1) as u32)) <= 1024) by (bit_vector)
                        requires 1 <= n <= 11u32;
                }
                let field = (wide << n >> width) as i32;
                last[p].wrapping_add(field + 1 - (1i32 << (n - 1)))
            };
            last[p] = v;
            out.push(v);
            i += 1;
        }
        col += 8;
    }
    while out.len() < w
        invariant
            bits.wf(),
        decreases w - out.len(),
    {
        out.push(bits.take(14) as i32);
    }
    let mut result: Vec<u16> = Vec::with_capacity(out.len());
    let mut i: usize = 0;
    while i < out.len()
        decreases out.len() - i,
    {
        let v = out[i];
        result.push(if v < 0 { 0 } else if v > 0x3fff { 0x3fffu16 } else { v as u16 });
        i += 1;
    }
    result
}

/// `w` x `h` samples of a Hasselblad predictor-8 scan, each row starting both column
/// parities at 32768; `lookup` holds (length, symbol) for every 16-bit prefix, a length of 0
/// marking no code.
pub fn pairs(data: &[u8], lookup: &[(u32, u8)], w: usize, h: usize) -> (r: Result<Vec<u16>, Fault>)
    requires
        lookup.len() == 65536,
        forall|i: int| 0 <= i < 65536 ==> (#[trigger] lookup[i]).0 <= 16 && lookup[i].1 <= 16,
        w * h <= usize::MAX,
        w <= usize::MAX - 2,
{
    let mut bits = Words::new(data);
    let total = w * h;
    let mut out: Vec<u16> = Vec::with_capacity(total);
    while out.len() < total
        invariant
            out.len() <= total,
        decreases total - out.len(),
    {
        out.push(0);
    }
    let rows = if w == 0 { 0 } else { h };
    let mut row: usize = 0;
    while row < rows
        invariant
            bits.wf(),
            out.len() == total,
            total == w * h,
            w <= usize::MAX - 2,
            rows == 0 || rows == h,
            lookup.len() == 65536,
            forall|i: int| 0 <= i < 65536 ==> (#[trigger] lookup[i]).0 <= 16 && lookup[i].1 <= 16,
        decreases rows - row,
    {
        proof {
            assert(row * w + w <= w * h) by (nonlinear_arith) requires row < h;
        }
        let base = row * w;
        let mut pred = [32768i32; 2];
        let mut x: usize = 0;
        while x < w
            invariant
                bits.wf(),
                x <= w + 1,
                w <= usize::MAX - 2,
                out.len() == total,
                base + w <= total,
                forall|k: int| 0 <= k < 2 ==> 0 <= #[trigger] pred[k] <= 0xFFFF,
                lookup.len() == 65536,
                forall|i: int| 0 <= i < 65536 ==> (#[trigger] lookup[i]).0 <= 16 && lookup[i].1 <= 16,
            decreases w + 2 - x,
        {
            let mut len = [0u32; 2];
            let mut k: usize = 0;
            while k < 2
                invariant
                    bits.wf(),
                    forall|j: int| 0 <= j < 2 ==> #[trigger] len[j] <= 16,
                    lookup.len() == 65536,
                    forall|i: int| 0 <= i < 65536 ==> (#[trigger] lookup[i]).0 <= 16 && lookup[i].1 <= 16,
                decreases 2 - k,
            {
                let prefix = bits.peek(16);
                proof {
                    let buf = bits.buf;
                    assert(((buf >> 48u64) as u32) < 65536) by (bit_vector);
                }
                let (n, symbol) = lookup[prefix as usize];
                if n == 0 {
                    return Err(Fault::Code);
                }
                bits.take(n);
                len[k] = symbol as u32;
                k += 1;
            }
            let mut k: usize = 0;
            while k < 2
                invariant
                    bits.wf(),
                    x < w,
                    w <= usize::MAX - 2,
                    k <= 2,
                    out.len() == total,
                    base + w <= total,
                    forall|j: int| 0 <= j < 2 ==> #[trigger] len[j] <= 16,
                    forall|j: int| 0 <= j < 2 ==> 0 <= #[trigger] pred[j] <= 0xFFFF,
                decreases 2 - k,
            {
                let n = len[k];
                let raw = bits.take(n);
                proof {
                    assert(raw < (1u32 << n) ==> raw < 65536) by (bit_vector) requires n <= 16u32;
                }
                let v = raw as i32;
                proof {
                    assert(1 <= n ==> 1 <= (1i32 << ((n - 1) as u32)) <= 32768 && 1 <= (1i32 << n) <= 65536)
                        by (bit_vector)
                        requires n <= 16u32;
                }
                let diff = if n == 0 {
                    0
                } else if n == 16 && v == 0xFFFF {
                    -32768
                } else if v < 1i32 << (n - 1) {
                    v - (1i32 << n) + 1
                } else {
                    v
                };
                let q = pred[k] + diff;
                let p = q & 0xFFFF;
                proof {
                    assert(0 <= (q & 0xFFFFi32) <= 0xFFFF) by (bit_vector);
                }
                pred[k] = p;
                if x + k < w {
                    out[base + x + k] = p as u16;
                }
                k += 1;
            }
            x += 2;
        }
        // read > len + 8, which cannot overflow
        let read = bits.read();
        if read > 8 && read - 8 > data.len() {
            return Err(Fault::Short);
        }
        row += 1;
    }
    Ok(out)
}

} // verus!
