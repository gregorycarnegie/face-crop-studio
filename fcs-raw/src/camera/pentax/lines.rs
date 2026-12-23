//! Pentax's code table and rows, checked by tools/verus with the bit reader and
//! Huffman tables it calls. Codes, counts and sizes come from the file: every read and
//! write stays in its buffer and no sum overflows. Running sums wrap, as a release build's always did.

// Verus reads explicit comparisons, clamps and `&Vec` contracts more easily than their sugar.
#![allow(
    clippy::manual_range_contains,
    clippy::manual_clamp,
    clippy::manual_is_multiple_of,
    clippy::ptr_arg
)]

use crate::bits::msb::{Bits, difference, steps};
use crate::bits::rows::{Fault, area, filled};
#[allow(unused_imports)]
use vstd::bits::*;
use vstd::prelude::*;

verus! {

/// Pentax's code from tag 0x220, in the maker note's byte order, as a table from the next
/// 12 bits to (length, category); `None` when the tag is short or a length is out of range.
pub fn pentax_table(tag: &[u8], little: bool) -> (t: Option<Vec<(u8, u8)>>)
    ensures
        t matches Some(v) ==> v.len() == 4096 && forall|i: int| 0 <= i < 4096
            ==> (#[trigger] v[i]).0 <= 12 && v[i].1 <= 15,
{
    if tag.len() < 2 {
        return None;
    }
    let w0 = if little {
        tag[0] as u16 | (tag[1] as u16) << 8u16
    } else {
        (tag[0] as u16) << 8u16 | tag[1] as u16
    };
    let depth = (w0.wrapping_add(12) & 15) as usize;
    proof {
        assert(w0.wrapping_add(12) & 15 <= 15) by (bit_vector);
    }
    let mut out = filled(4096, (0u8, 0u8));
    let mut i: usize = 0;
    while i < depth
        invariant
            depth <= 15,
            i <= depth,
            out.len() == 4096,
            forall|k: int| 0 <= k < 4096 ==> (#[trigger] out[k]).0 <= 12 && out[k].1 <= 15,
        decreases depth - i,
    {
        let at = 14 + 2 * i;
        if at + 1 >= tag.len() || 14 + 2 * depth + i >= tag.len() {
            return None;
        }
        let word = if little {
            tag[at] as u32 | (tag[at + 1] as u32) << 8u32
        } else {
            (tag[at] as u32) << 8u32 | tag[at + 1] as u32
        };
        let code = word & 0xfff;
        proof {
            assert(code <= 0xfff) by (bit_vector)
                requires code == word & 0xfff;
        }
        let len = tag[14 + 2 * depth + i] as u32;
        if len < 1 || len > 12 {
            return None;
        }
        let free = 12 - len;
        let first = (code >> free << free) as usize;
        let span = (1u32 << free) as usize;
        proof {
            assert((code >> free << free) + (1u32 << free) <= 4096) by (bit_vector)
                requires code <= 0xfff, free <= 11;
        }
        let mut f = first;
        while f < first + span
            invariant
                first + span <= 4096,
                first <= f <= first + span,
                out.len() == 4096,
                len <= 12,
                i < 15,
                forall|k: int| 0 <= k < 4096 ==> (#[trigger] out[k]).0 <= 12 && out[k].1 <= 15,
            decreases first + span - f,
        {
            out.set(f, (len as u8, i as u8));
            f += 1;
        }
        i += 1;
    }
    Some(out)
}

/// [`pentax`]'s row from its differences, given 16 bits each in `row`, and its first two
/// sums, `left`.
pub fn pentax_row(row: &mut [u16], left: [i32; 2])
    ensures
        final(row).len() == old(row).len(),
{
    let mut left = left;
    let mut x: usize = 0;
    while x < row.len()
        invariant
            row.len() == old(row).len(),
        decreases row.len() - x,
    {
        let c = x % 2;
        if x >= 2 {
            left[c] = left[c].wrapping_add((row[x] as i16) as i32);
        }
        let v = left[c];
        row[x] = if v < 0 { 0 } else if v > 0xffff { 0xffff } else { v as u16 };
        x += 1;
    }
}

/// Pentax's `w` x `h` samples under `codes`: each a difference from the sample two columns
/// left, a row's first two from the same column two rows up.
pub fn pentax(data: &[u8], w: usize, h: usize, codes: &Vec<(u8, u8)>) -> (r: Result<Vec<u16>, Fault>)
    requires
        codes.len() == 4096,
        forall|i: int| 0 <= i < 4096 ==> (#[trigger] codes[i]).0 <= 12 && codes[i].1 <= 15,
    ensures
        r matches Ok(v) ==> v.len() == w * h,
{
    let Some(total) = area(w, h) else {
        return Err(Fault::Size);
    };
    let table = steps(codes);
    let mut stream = Bits::new(data);
    let mut out: Vec<u16> = Vec::with_capacity(total);
    let mut up: [i32; 4] = [0, 0, 0, 0];
    let mut y: usize = 0;
    while y < h
        invariant
            stream.wf(),
            total == w * h,
            h <= usize::MAX / 4,
            codes.len() == 4096,
            forall|i: int| 0 <= i < 4096 ==> (#[trigger] codes[i]).0 <= 12 && codes[i].1 <= 15,
            crate::bits::msb::steps_ok(table@),
            y <= h,
            out.len() == y * w,
        decreases h - y,
    {
        let mut left: [i32; 2] = [0, 0];
        let mut x: usize = 0;
        while x < w
            invariant
                stream.wf(),
                codes.len() == 4096,
                forall|i: int| 0 <= i < 4096 ==> (#[trigger] codes[i]).0 <= 12 && codes[i].1 <= 15,
                crate::bits::msb::steps_ok(table@),
                x <= w,
                out.len() == y * w + x,
            decreases w - x,
        {
            let diff = if let Some(d) = stream.difference(&table) {
                d
            } else {
                let window = stream.peek16();
                assert((window >> 4u16) < 4096) by (bit_vector);
                let (len, n) = codes[(window >> 4u16) as usize];
                if len == 0 {
                    return Err(Fault::Code);
                }
                stream.consume(len as u32);
                let Some(diff) = difference(&mut stream, n as u32, 0) else {
                    return Err(Fault::Code);
                };
                diff
            };
            let v = if x < 2 {
                let at = (y % 2) * 2 + x;
                up[at] = up[at].wrapping_add(diff);
                left[x] = up[at];
                left[x]
            } else {
                left[x % 2] = left[x % 2].wrapping_add(diff);
                left[x % 2]
            };
            out.push(if v < 0 { 0 } else if v > 0xffff { 0xffff } else { v as u16 });
            x += 1;
        }
        if stream.overran() && y < h * 3 / 4 {
            return Err(Fault::Short);
        }
        proof {
            assert((y + 1) * w == y * w + w) by (nonlinear_arith);
        }
        y += 1;
    }
    proof {
        assert(h * w == w * h) by (nonlinear_arith);
    }
    Ok(out)
}

} // verus!
