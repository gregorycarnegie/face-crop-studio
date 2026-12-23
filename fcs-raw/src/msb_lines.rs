//! The sample loops of the decoders that read with the shared MSB bit reader (msb_bits.rs):
//! Pentax, Olympus, Sony's older column format and Panasonic's format 8, checked by
//! tools/verus with the reader and the Huffman tables (huffman.rs) they call. Codes, counts
//! and strip sizes come from the file: every read and write stays in its buffer and no sum
//! overflows. Running sums wrap, as a release build's always did.

// Verus reads explicit comparisons, clamps and `&Vec` contracts more easily than their sugar.
#![allow(
    clippy::manual_range_contains,
    clippy::manual_clamp,
    clippy::manual_is_multiple_of,
    clippy::ptr_arg
)]

use super::huffman::Huffman;
use super::msb_bits::{Bits, difference};
#[allow(unused_imports)]
use vstd::bits::*;
use vstd::prelude::*;

verus! {

/// Why a stream could not be decoded.
#[derive(Debug, PartialEq, Eq)]
pub enum Fault {
    /// A code the table lacks.
    Code,
    /// The data ends before most of the image.
    Short,
    /// Sizes too large to count, or that do not fit together.
    Size,
}

/// `n` copies of `v`.
fn filled<T: Copy>(n: usize, v: T) -> (out: Vec<T>)
    ensures
        out.len() == n,
        forall|i: int| 0 <= i < n ==> #[trigger] out[i] == v,
{
    let mut out = Vec::with_capacity(n);
    while out.len() < n
        invariant
            out.len() <= n,
            forall|i: int| 0 <= i < out.len() ==> #[trigger] out[i] == v,
        decreases n - out.len(),
    {
        out.push(v);
    }
    out
}

/// `w * h`, when it can be counted and every row of it fits a quarter of the address space.
pub fn area(w: usize, h: usize) -> (a: Option<usize>)
    ensures
        a matches Some(a) ==> a == w * h && h <= usize::MAX / 4,
{
    if h > usize::MAX / 4 {
        return None;
    }
    if w > 0 && h > usize::MAX / w {
        return None;
    }
    proof {
        if w > 0 {
            assert(w * h <= usize::MAX) by (nonlinear_arith)
                requires w > 0, h <= usize::MAX / w;
        } else {
            assert(w * h == 0) by (nonlinear_arith)
                requires w == 0;
        }
    }
    Some(w * h)
}

/// Row `y`'s first sample in a `w`-wide image of `total` samples.
proof fn lemma_row(y: int, w: int, h: int, total: int)
    requires
        0 <= y < h,
        0 <= w,
        total == w * h,
    ensures
        y * w + w <= total,
        0 <= y * w,
{
    assert(y * w + w <= h * w) by (nonlinear_arith)
        requires y < h, w >= 0;
    assert(h * w == w * h) by (nonlinear_arith);
    assert(0 <= y * w) by (nonlinear_arith)
        requires y >= 0, w >= 0;
}

// ---- Pentax ---------------------------------------------------------------------------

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

/// Under `codes`, each 12-bit prefix whose code and difference bits both fit in it, packed as
/// `(difference + 2048) * 16 + bits taken`; 0 where they do not fit.
fn pentax_diffs(codes: &Vec<(u8, u8)>) -> (t: Vec<u16>)
    requires
        codes.len() == 4096,
    ensures
        t.len() == 4096,
        forall|i: int| 0 <= i < 4096 ==> #[trigger] t[i] == 0 || 1 <= t[i] % 16 <= 12,
{
    let mut t: Vec<u16> = Vec::with_capacity(4096);
    let mut i: usize = 0;
    while i < 4096
        invariant
            codes.len() == 4096,
            i <= 4096,
            t.len() == i,
            forall|j: int| 0 <= j < i ==> #[trigger] t[j] == 0 || 1 <= t[j] % 16 <= 12,
        decreases 4096 - i,
    {
        let (l, m) = codes[i];
        let len = l as u32;
        let n = m as u32;
        let mut e: u16 = 0;
        if 1 <= len && len + n <= 12 {
            let prefix = i as u32;
            let d: i32 = if n == 0 {
                0
            } else {
                assert(1 <= (1u32 << n) <= 2048 && 1 <= (1u32 << ((n - 1) as u32))
                    && (1u32 << ((n - 1) as u32)) < (1u32 << n)) by (bit_vector)
                    requires 1 <= n <= 11;
                let mask = (1u32 << n) - 1;
                let shift = 12 - len - n;
                let v = (prefix >> shift) & mask;
                assert(v <= mask) by (bit_vector)
                    requires v == (prefix >> shift) & mask;
                if v < (1u32 << (n - 1)) {
                    v as i32 - (1u32 << n) as i32 + 1
                } else {
                    v as i32
                }
            };
            let taken = len + n;
            proof {
                assert((d + 2048) * 16 + taken < 65536) by (nonlinear_arith)
                    requires 1 <= taken <= 12, -2048 < d < 2048;
            }
            e = ((d + 2048) as u32 * 16 + taken) as u16;
            assert(e % 16 == taken) by (nonlinear_arith)
                requires e == (d + 2048) * 16 + taken, 1 <= taken <= 12, -2048 < d < 2048;
        }
        t.push(e);
        i += 1;
    }
    t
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
    let diffs = pentax_diffs(codes);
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
            diffs.len() == 4096,
            forall|i: int| 0 <= i < 4096 ==> #[trigger] diffs[i] == 0 || 1 <= diffs[i] % 16 <= 12,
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
                diffs.len() == 4096,
                forall|i: int| 0 <= i < 4096 ==> #[trigger] diffs[i] == 0 || 1 <= diffs[i] % 16 <= 12,
                x <= w,
                out.len() == y * w + x,
            decreases w - x,
        {
            let window = stream.peek16();
            proof {
                assert((window >> 4u16) < 4096) by (bit_vector);
            }
            let prefix = (window >> 4u16) as usize;
            let e = diffs[prefix];
            let diff = if e != 0 {
                stream.consume((e % 16) as u32);
                (e / 16) as i32 - 2048
            } else {
                let (len, n) = codes[prefix];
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

// ---- Olympus --------------------------------------------------------------------------

/// The state each column parity keeps along an Olympus row.
#[derive(Clone, Copy)]
pub struct Carry {
    /// The last magnitude read.
    pub magnitude: i32,
    /// A running average of the differences.
    pub average: i32,
    /// How many small magnitudes in a row (it saturates).
    pub small: i32,
}

impl Carry {
    /// No magnitude read yet.
    pub fn new() -> Self {
        Carry { magnitude: 0, average: 0, small: 0 }
    }

    /// How many low bits follow the unary part.
    pub fn bits(&self) -> (n: u32)
        ensures
            2 <= n <= 16,
    {
        // The fewest bits, from 2 + wide, that leave `m >> (n + wide)` zero, at most 16.
        let wide: u32 = if self.small < 3 { 2 } else { 0 };
        let m = (self.magnitude & 0xffff) as u32;
        let lz = m.leading_zeros();
        proof {
            vstd::std_specs::bits::axiom_u32_leading_zeros(m);
        }
        let used = 32 - lz;
        let need = used.saturating_sub(wide);
        if need > 16 { 16 } else if need < 2 + wide { 2 + wide } else { need }
    }

    /// Records a magnitude and its sign; gives the difference it codes.
    pub fn update(&mut self, magnitude: i32, negative: bool) -> i32 {
        self.magnitude = magnitude;
        let diff = (if negative { !magnitude } else { magnitude }).wrapping_add(self.average);
        self.average = diff.wrapping_mul(3).wrapping_add(self.average) >> 5i32;
        let more = if self.small < i32::MAX { self.small + 1 } else { self.small };
        self.small = if magnitude > 16 { 0 } else { more };
        diff
    }
}

/// `|v|`, wrapping at the bottom as a release build's `abs` does.
fn wrapping_abs(v: i32) -> i32 {
    if v < 0 { 0i32.wrapping_sub(v) } else { v }
}

/// Olympus's prediction for a sample from its same-colour neighbours (two away).
pub fn olympus_predict(left: Option<i32>, up: Option<i32>, corner: Option<i32>) -> i32 {
    match (left, up, corner) {
        (Some(w), Some(n), Some(nw)) => {
            // Every candidate computed and one picked: the comparisons follow the image, so
            // branches on them mispredict.
            let dw = wrapping_abs(w.wrapping_sub(nw));
            let dn = wrapping_abs(n.wrapping_sub(nw));
            let between = ((w < nw) & (nw < n)) | ((n < nw) & (nw < w));
            let steep = (dw > 32) | (dn > 32);
            let across = if steep { w.wrapping_add(n).wrapping_sub(nw) } else { w.wrapping_add(n) >> 1i32 };
            let along = if dw > dn { w } else { n };
            if between { across } else { along }
        },
        (Some(w), None, _) => w,
        (None, Some(n), _) => n,
        _ => 0,
    }
}

/// The differences of rows `first..first + rows` of a `w`-wide Olympus image `h` rows high,
/// read from `bits` into `lines`; `false` when a row in the first three quarters of the image
/// ran past the data.
pub fn olympus_lines(
    bits: &mut Bits,
    lines: &mut Vec<i32>,
    w: usize,
    first: usize,
    rows: usize,
    h: usize,
) -> (ok: bool)
    requires
        old(bits).wf(),
        old(lines).len() == w * rows,
        h <= usize::MAX / 4,
        first + rows <= h,
    ensures
        final(bits).wf(),
        final(bits).data == old(bits).data,
        final(lines).len() == old(lines).len(),
{
    let mut k: usize = 0;
    while k < rows
        invariant
            bits.wf(),
            bits.data == old(bits).data,
            lines.len() == w * rows,
            lines.len() == old(lines).len(),
            h <= usize::MAX / 4,
            first + rows <= h,
            k <= rows,
        decreases rows - k,
    {
        proof {
            lemma_row(k as int, w as int, rows as int, (w * rows) as int);
        }
        let base = k * w;
        let mut carry: [Carry; 2] = [Carry::new(), Carry::new()];
        let mut x: usize = 0;
        while x < w
            invariant
                bits.wf(),
                bits.data == old(bits).data,
                lines.len() == w * rows,
                lines.len() == old(lines).len(),
                base + w <= w * rows,
                x <= w,
            decreases w - x,
        {
            let n = carry[x % 2].bits();
            let head = (bits.peek16() >> 1u16) as u32;
            let negative = head >> 14u32 != 0;
            let low = (head >> 12u32 & 3) as i32;
            let tail = head & 0xfff;
            proof {
                assert(tail <= 0xfff) by (bit_vector)
                    requires tail == head & 0xfff;
            }
            let lz = tail.leading_zeros();
            proof {
                vstd::std_specs::bits::axiom_u32_leading_zeros(tail);
                assert(20 <= lz <= 32) by (bit_vector)
                    requires tail <= 0xfff, lz <= 32, tail == 0 <==> lz == 32,
                        lz < 32 ==> (tail >> sub(31u32, lz)) & 1u32 != 0u32;
            }
            let zeros = lz - 20;
            let high = if zeros == 12 {
                bits.consume(15);
                bits.take(16 - n) >> 1u32
            } else {
                bits.consume(zeros + 4);
                zeros
            };
            let magnitude = (high << n | bits.take(n)) as i32;
            let mut c = carry[x % 2];
            let diff = c.update(magnitude, negative);
            carry[x % 2] = c;
            lines.set(base + x, diff << 2i32 | low);
            x += 1;
        }
        if bits.overran() && first + k < h * 3 / 4 {
            return false;
        }
        k += 1;
    }
    true
}

/// Predicts rows `first..first + rows` of a `w`-wide Olympus image `out` from their
/// differences in `lines`, each sample from its same-colour neighbours already in `out`.
pub fn olympus_place(out: &mut Vec<i32>, lines: &Vec<i32>, w: usize, first: usize, rows: usize)
    requires
        w * (first + rows) <= old(out).len(),
        first + rows <= usize::MAX,
        lines.len() == w * rows,
    ensures
        final(out).len() == old(out).len(),
{
    let ghost total = out.len();
    let mut k: usize = 0;
    while k < rows
        invariant
            out.len() == total,
            w * (first + rows) <= total,
            first + rows <= usize::MAX,
            lines.len() == w * rows,
            k <= rows,
        decreases rows - k,
    {
        let y = first + k;
        proof {
            assert(y * w + w <= w * (first + rows) && 0 <= y * w) by (nonlinear_arith)
                requires y == first + k, k < rows;
            lemma_row(k as int, w as int, rows as int, (w * rows) as int);
        }
        let row = y * w;
        let base = k * w;
        proof {
            if y >= 2 {
                assert(row >= 2 * w) by (nonlinear_arith)
                    requires row == y * w, y >= 2;
            }
        }
        // The sample two left, kept from the last time round rather than read back.
        let mut lefts: [i32; 2] = [0, 0];
        let mut x: usize = 0;
        while x < w
            invariant
                out.len() == total,
                lines.len() == w * rows,
                base + w <= w * rows,
                row + w <= total,
                y >= 2 ==> row >= 2 * w,
                x <= w,
            decreases w - x,
        {
            let left = if x >= 2 { Some(lefts[x % 2]) } else { None };
            let above = if y >= 2 { Some(out[row - 2 * w + x]) } else { None };
            let corner = if y >= 2 && x >= 2 { Some(out[row - 2 * w + x - 2]) } else { None };
            let v = olympus_predict(left, above, corner).wrapping_add(lines[base + x]);
            out.set(row + x, v);
            lefts[x % 2] = v;
            x += 1;
        }
        k += 1;
    }
}

// ---- Sony -----------------------------------------------------------------------------

/// Sony's older compression 32767: Huffman-coded differences down each column from the
/// right, the even rows then the odd ones, under one running sum kept to 12 bits. The
/// stream holds `rows` rows.
pub fn sony_columns(data: &[u8], w: usize, rows: usize, table: &Huffman) -> (r: Result<Vec<u16>, Fault>)
    requires
        table.wf(),
    ensures
        r matches Ok(v) ==> v.len() == w * rows,
{
    let Some(total) = area(w, rows) else {
        return Err(Fault::Size);
    };
    let mut out: Vec<u16> = filled(total, 0u16);
    let mut stream = Bits::new(data);
    let mut sum: i32 = 0;
    let mut col = w;
    while col > 0
        invariant
            table.wf(),
            stream.wf(),
            total == w * rows,
            out.len() == total,
            col <= w,
            0 <= sum <= 4095,
        decreases col,
    {
        col -= 1;
        // The even rows, then the odd ones.
        let mut pass: usize = 0;
        while pass < 2
            invariant
                table.wf(),
                stream.wf(),
                total == w * rows,
                out.len() == total,
                col < w,
                pass <= 2,
                0 <= sum <= 4095,
            decreases 2 - pass,
        {
            let mut row = pass;
            while row < rows
                invariant
                    table.wf(),
                    stream.wf(),
                    total == w * rows,
                    out.len() == total,
                    col < w,
                    0 <= sum <= 4095,
                decreases rows - row,
            {
                let window = stream.peek16();
                let Some((len, cat)) = table.decode_window(!window) else {
                    return Err(Fault::Code);
                };
                stream.consume(len);
                let n = cat as u32;
                if n > 16 {
                    return Err(Fault::Code);
                }
                let raw = stream.take(n);
                let mut diff: i32 = raw as i32;
                proof {
                    assert(raw <= 65536) by (bit_vector)
                        requires n <= 16, n < 32 ==> raw < (1u32 << n);
                }
                if n > 0 {
                    let n1 = n - 1;
                    proof {
                        assert((1u32 << n1) <= 32768 && 1 <= (1u32 << n) <= 65536) by (bit_vector)
                            requires 1 <= n <= 16, n1 + 1 == n;
                    }
                    let half = (1u32 << n1) as i32;
                    let span = ((1u32 << n) - 1) as i32;
                    if diff < half {
                        diff -= span;
                    }
                }
                let s = sum + diff;
                sum = if s < 0 { 0 } else if s > 4095 { 4095 } else { s };
                proof {
                    lemma_row(row as int, w as int, rows as int, total as int);
                }
                out.set(row * w + col, sum as u16);
                if rows - row < 2 {
                    break;
                }
                row += 2;
            }
            pass += 1;
        }
        if stream.overran() && col > w / 4 {
            return Err(Fault::Short);
        }
    }
    Ok(out)
}

// ---- Panasonic format 8 ---------------------------------------------------------------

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
                lemma_row(y0 as int, width as int, height as int, total as int);
                lemma_row(y0 + 1, width as int, height as int, total as int);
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
                    lemma_row(r as int, width as int, height as int, total as int);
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

}
