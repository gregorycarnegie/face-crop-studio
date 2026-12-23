//! Panasonic's format 8, checked by tools/verus with the bit reader and
//! Huffman tables it calls. Codes, counts and sizes come from the file: every read and
//! write stays in its buffer and no sum overflows. Running sums wrap, as a release build's always did.

// Verus reads explicit comparisons, clamps and `&Vec` contracts more easily than their sugar.
#![allow(
    clippy::manual_range_contains,
    clippy::manual_clamp,
    clippy::manual_is_multiple_of,
    clippy::ptr_arg
)]

use crate::bits::msb::Bits;
use crate::bits::rows::{Fault, area, filled};
#[allow(unused_imports)]
use vstd::bits::*;
use vstd::prelude::*;

verus! {

/// A byte's bits in reverse order.
fn reverse8(b: u8) -> u8 {
    let mut out: u8 = 0;
    let mut i: u8 = 0;
    while i < 8
        invariant
            i <= 8,
        decreases 8 - i,
    {
        out = (out << 1u8) | ((b >> i) & 1);
        i += 1;
    }
    out
}

/// Panasonic's format 8 code (tag 0x40): a little-endian count of up to 17 symbols, then a
/// `(length, code)` pair per symbol, as a lookup by the next 16 bits giving `(length,
/// symbol)`, length 0 where no code starts. The 14-bit cameras' table is not prefix free:
/// (8, 0xff) begins both 12-bit codes, which read bit by bit can never be reached; writing
/// the longest codes first lets the shorter ones win, as they do there.
pub fn panasonic_codes(table: &[u8]) -> (lut: Option<Vec<(u32, u32)>>)
    ensures
        lut matches Some(v) ==> v.len() == 65536 && forall|i: int| 0 <= i < 65536
            ==> (#[trigger] v[i]).0 <= 16 && v[i].1 <= 16,
{
    if table.len() < 2 {
        return None;
    }
    let n = (table[0] as u32 | (table[1] as u32) << 8u32) as usize;
    if n == 0 || n > 17 || table.len() < 2 + 4 * n {
        return None;
    }
    // Every length and code first, so a bad one refuses the table before any is written.
    let mut s: usize = 0;
    while s < n
        invariant
            n <= 17,
            table.len() >= 2 + 4 * n,
            s <= n,
        decreases n - s,
    {
        let len = table[2 + 4 * s] as u32 | (table[3 + 4 * s] as u32) << 8u32;
        let code = table[4 + 4 * s] as u32 | (table[5 + 4 * s] as u32) << 8u32;
        if len < 1 || len > 16 || code >> len != 0 {
            return None;
        }
        s += 1;
    }
    let mut lut = filled(65536, (0u32, 0u32));
    let mut len: u32 = 16;
    while len >= 1
        invariant
            n <= 17,
            table.len() >= 2 + 4 * n,
            len <= 16,
            lut.len() == 65536,
            forall|i: int| 0 <= i < 65536 ==> (#[trigger] lut[i]).0 <= 16 && lut[i].1 <= 16,
        decreases len,
    {
        let mut s: usize = 0;
        while s < n
            invariant
                n <= 17,
                table.len() >= 2 + 4 * n,
                1 <= len <= 16,
                s <= n,
                lut.len() == 65536,
                forall|i: int| 0 <= i < 65536 ==> (#[trigger] lut[i]).0 <= 16 && lut[i].1 <= 16,
            decreases n - s,
        {
            let l = table[2 + 4 * s] as u32 | (table[3 + 4 * s] as u32) << 8u32;
            let code = table[4 + 4 * s] as u32 | (table[5 + 4 * s] as u32) << 8u32;
            if l == len && code >> len == 0 {
                let free = 16 - len;
                let first = (code << free) as usize;
                let span = (1u32 << free) as usize;
                proof {
                    assert((code << free) + (1u32 << free) <= 65536) by (bit_vector)
                        requires code >> len == 0, 1 <= len <= 16, free == 16 - len;
                }
                let mut f = first;
                while f < first + span
                    invariant
                        first + span <= 65536,
                        first <= f <= first + span,
                        lut.len() == 65536,
                        1 <= len <= 16,
                        s < 17,
                        forall|i: int| 0 <= i < 65536 ==> (#[trigger] lut[i]).0 <= 16 && lut[i].1 <= 16,
                    decreases first + span - f,
                {
                    lut.set(f, (len, s as u32));
                    f += 1;
                }
            }
            s += 1;
        }
        len -= 1;
    }
    Some(lut)
}

/// The codes of `lut` that 12 bits hold, by those bits: length and category, or a length of 0.
pub fn panasonic_prefixes(lut: &Vec<(u32, u32)>) -> (codes: Vec<(u8, u8)>)
    requires
        lut.len() == 65536,
    ensures
        codes.len() == 4096,
{
    let mut codes: Vec<(u8, u8)> = Vec::with_capacity(4096);
    while codes.len() < 4096
        invariant
            lut.len() == 65536,
            codes.len() <= 4096,
        decreases 4096 - codes.len(),
    {
        let (len, n) = lut[codes.len() * 16];
        codes.push(if len <= 12 && n <= 16 { (len as u8, n as u8) } else { (0, 0) });
    }
    codes
}

/// [`panasonic_strips`]' pair of rows, a strip wide, from its differences, 16 bits each, column
/// by column, top first; `wide` holds in turn those that are -32768 for being too wide. `up` is
/// the row pair before's first two samples, its top row's, then its bottom's; returned as this
/// pair's.
pub fn panasonic_pair(
    diffs: &[u16],
    wide: &[i32],
    up: [i32; 4],
    top: &mut [u16],
    bottom: &mut [u16],
) -> (heads: [i32; 4])
    ensures
        final(top).len() == old(top).len(),
        final(bottom).len() == old(bottom).len(),
{
    let mut pred = up;
    let mut heads = up;
    let mut w: usize = 0;
    let mut x: usize = 0;
    while x < top.len() && x < bottom.len() && diffs.len() / 2 > x
        invariant
            top.len() == old(top).len(),
            bottom.len() == old(bottom).len(),
            w <= wide.len(),
        decreases top.len() - x,
    {
        let c = x % 2;
        let mut a = (diffs[2 * x] as i16) as i32;
        if a == -32768 && w < wide.len() {
            a = wide[w];
            w += 1;
        }
        let mut b = (diffs[2 * x + 1] as i16) as i32;
        if b == -32768 && w < wide.len() {
            b = wide[w];
            w += 1;
        }
        let a = pred[c].wrapping_add(a);
        let b = pred[c + 2].wrapping_add(b);
        pred[c] = a;
        pred[c + 2] = b;
        top[x] = if a < 0 { 0 } else if a > 0xffff { 0xffff } else { a as u16 };
        bottom[x] = if b < 0 { 0 } else if b > 0xffff { 0xffff } else { b as u16 };
        if x < 2 {
            heads[c] = top[x] as i32;
            heads[c + 2] = bottom[x] as i32;
        }
        x += 1;
    }
    heads
}

/// Panasonic's format 8 strips, side by side: per strip its file offset, its length in bits
/// and its width; all `height` rows tall, coded two rows at a time, column by column, top
/// sample first. A sample is the one two columns left in its row plus a difference whose bit
/// count `lut` decodes; the first two of each row start from the samples two rows up. Bits
/// are least significant first within bytes. Damage comes back flagged (the bool), with
/// zeros for what is lost: a strip the end of the file cuts short keeps the rows read
/// before its data ran out, one that has all its bytes and still runs out keeps none.
/// `Short` when every strip is lost.
pub fn panasonic_strips(
    file: &[u8],
    lut: &Vec<(u32, u32)>,
    offsets: &Vec<usize>,
    lengths: &Vec<usize>,
    widths: &Vec<usize>,
    width: usize,
    height: usize,
) -> (r: Result<(Vec<u16>, bool), Fault>)
    requires
        lut.len() == 65536,
        forall|i: int| 0 <= i < 65536 ==> (#[trigger] lut[i]).0 <= 16 && lut[i].1 <= 16,
    ensures
        r matches Ok((v, _)) ==> v.len() == width * height,
{
    let n = offsets.len();
    if lengths.len() != n || widths.len() != n || height % 2 != 0 {
        return Err(Fault::Size);
    }
    let Some(total) = area(width, height) else {
        return Err(Fault::Size);
    };
    // The strips must tile the width, each an even two or more wide.
    let mut sum: usize = 0;
    let mut k: usize = 0;
    while k < n
        invariant
            widths.len() == n,
            k <= n,
            sum <= width,
        decreases n - k,
    {
        let sw = widths[k];
        if sw < 2 || sw % 2 != 0 || sw > width - sum {
            return Err(Fault::Size);
        }
        sum += sw;
        k += 1;
    }
    if sum != width {
        return Err(Fault::Size);
    }
    let mut out = filled(total, 0u16);
    let mut partial = false;
    let mut lost: usize = 0;
    let mut left: usize = 0;
    let mut k: usize = 0;
    while k < n
        invariant
            lut.len() == 65536,
            forall|i: int| 0 <= i < 65536 ==> (#[trigger] lut[i]).0 <= 16 && lut[i].1 <= 16,
            offsets.len() == n,
            lengths.len() == n,
            widths.len() == n,
            total == width * height,
            height <= usize::MAX / 4,
            height % 2 == 0,
            out.len() == total,
            k <= n,
            lost <= k,
            left <= width,
        decreases n - k,
    {
        let sw = widths[k];
        if sw > width - left || sw < 2 {
            return Err(Fault::Size);
        }
        if offsets[k] > file.len() {
            return Err(Fault::Size);
        }
        let avail = file.len() - offsets[k];
        let need = lengths[k] / 8 + if lengths[k] % 8 != 0 { 1usize } else { 0usize };
        let cut_by_file = avail < need;
        let take = if cut_by_file { avail } else { need };
        let mut reversed: Vec<u8> = Vec::with_capacity(take);
        let mut i: usize = 0;
        while i < take
            invariant
                k < offsets.len(),
                offsets[k as int] + take <= file.len(),
                i <= take,
                reversed.len() == i,
            decreases take - i,
        {
            reversed.push(reverse8(file[offsets[k] + i]));
            i += 1;
        }
        let mut bits = Bits::new(reversed.as_slice());
        let mut cut: Option<usize> = None;
        let mut y0: usize = 0;
        while y0 < height
            invariant
                lut.len() == 65536,
                forall|i: int| 0 <= i < 65536 ==> (#[trigger] lut[i]).0 <= 16 && lut[i].1 <= 16,
                bits.wf(),
                total == width * height,
                height % 2 == 0,
                y0 % 2 == 0,
                y0 <= height,
                out.len() == total,
                left + sw <= width,
                sw >= 2,
                cut matches Some(c) ==> c < height,
            decreases height - y0,
        {
            proof {
                crate::bits::rows::lemma_row(y0 as int, width as int, height as int, total as int);
                crate::bits::rows::lemma_row(y0 + 1, width as int, height as int, total as int);
                assert((y0 + 1) * width == y0 * width + width) by (nonlinear_arith);
            }
            let top = y0 * width + left;
            let bottom = top + width;
            let mut pred: [i32; 4] = [0, 0, 0, 0];
            if y0 > 0 {
                proof {
                    assert(y0 * width >= 2 * width) by (nonlinear_arith)
                        requires y0 >= 2;
                }
                pred = [
                    out[top - 2 * width] as i32,
                    out[top - 2 * width + 1] as i32,
                    out[top - width] as i32,
                    out[top - width + 1] as i32,
                ];
            }
            let mut x: usize = 0;
            let mut damaged = false;
            while x < sw
                invariant
                    lut.len() == 65536,
                    forall|i: int| 0 <= i < 65536 ==> (#[trigger] lut[i]).0 <= 16 && lut[i].1 <= 16,
                    bits.wf(),
                    out.len() == total,
                    bottom + sw <= total,
                    top + width == bottom,
                    x <= sw,
                decreases sw - x,
            {
                let mut dy: usize = 0;
                while dy < 2
                    invariant
                        lut.len() == 65536,
                        forall|i: int| 0 <= i < 65536 ==> (#[trigger] lut[i]).0 <= 16 && lut[i].1 <= 16,
                        bits.wf(),
                        out.len() == total,
                        bottom + sw <= total,
                        top + width == bottom,
                        x < sw,
                        dy <= 2,
                    decreases 2 - dy,
                {
                    let window = bits.peek16();
                    let (len, s) = lut[window as usize];
                    if len == 0 {
                        if bits.overran() {
                            damaged = true;
                            break;
                        }
                        return Err(Fault::Code);
                    }
                    bits.consume(len);
                    let raw = bits.take(s);
                    let mut v = raw as i32;
                    proof {
                        assert(raw <= 65536) by (bit_vector)
                            requires s <= 16, s < 32 ==> raw < (1u32 << s);
                    }
                    if s > 0 {
                        let s1 = s - 1;
                        proof {
                            assert(1 <= (1u32 << s) <= 65536) by (bit_vector)
                                requires 1 <= s <= 16;
                        }
                        let span = ((1u32 << s) - 1) as i32;
                        if raw >> s1 == 0 {
                            v -= span;
                        }
                    }
                    let at = dy * 2 + x % 2;
                    pred[at] = pred[at].wrapping_add(v);
                    let p = pred[at];
                    let row = if dy == 0 { top } else { bottom };
                    out.set(row + x, if p < 0 { 0 } else if p > 0xffff { 0xffff } else { p as u16 });
                    dy += 1;
                }
                if damaged {
                    break;
                }
                x += 1;
            }
            if damaged || bits.overran() {
                cut = Some(y0);
                break;
            }
            y0 += 2;
        }
        if let Some(y) = cut {
            let first = if cut_by_file { y } else { 0 };
            partial = true;
            if first == 0 {
                lost += 1;
            }
            let mut r = first;
            while r < height
                invariant
                    total == width * height,
                    out.len() == total,
                    left + sw <= width,
                    r <= height,
                decreases height - r,
            {
                proof {
                    crate::bits::rows::lemma_row(r as int, width as int, height as int, total as int);
                }
                let mut c: usize = 0;
                while c < sw
                    invariant
                        out.len() == total,
                        r * width + width <= total,
                        left + sw <= width,
                        c <= sw,
                    decreases sw - c,
                {
                    out.set(r * width + left + c, 0);
                    c += 1;
                }
                r += 1;
            }
        }
        left += sw;
        k += 1;
    }
    if lost == n {
        return Err(Fault::Short);
    }
    Ok((out, partial))
}

} // verus!
