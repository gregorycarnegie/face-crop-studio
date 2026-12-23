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
use super::msb_bits::{Bits, difference, steps};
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
            super::msb_bits::steps_ok(table@),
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
                super::msb_bits::steps_ok(table@),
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

/// How many low bits follow the unary part after `magnitude`, the last after `small` small
/// ones.
pub fn olympus_bits(magnitude: u32, small: i32) -> (n: u32)
    ensures
        2 <= n <= 16,
{
    // The fewest bits, from 2 + wide, that leave `m >> (n + wide)` zero, at most 16.
    let wide: u32 = if small < 3 { 2 } else { 0 };
    let m = magnitude & 0xffff;
    let lz = m.leading_zeros();
    proof {
        vstd::std_specs::bits::axiom_u32_leading_zeros(m);
    }
    let used = 32 - lz;
    let need = used.saturating_sub(wide);
    if need > 16 { 16 } else if need < 2 + wide { 2 + wide } else { need }
}

/// The next sample's code of `n` low bits, its parts in one word: from the lowest its length
/// in bits (5), the two low bits of the difference, whether it is negative, and its magnitude.
#[inline(always)]
pub fn olympus_unit(bits: &mut Bits, n: u32) -> (unit: u32)
    requires
        old(bits).wf(),
        2 <= n <= 16,
    ensures
        final(bits).wf(),
        final(bits).data == old(bits).data,
        1 <= unit & 31,
{
    if bits.count < 32 {
        bits.fill();
    }
    let head = ((bits.buf >> 32u64) as u32) >> 17u32;
    let tail = head & 0xfff;
    let lz = tail.leading_zeros();
    proof {
        assert(tail <= 0xfff) by (bit_vector)
            requires tail == head & 0xfff;
        vstd::std_specs::bits::axiom_u32_leading_zeros(tail);
        assert(20 <= lz <= 32) by (bit_vector)
            requires tail <= 0xfff, lz <= 32, tail == 0 <==> lz == 32,
                lz < 32 ==> (tail >> sub(31u32, lz)) & 1u32 != 0u32;
    }
    let zeros = lz - 20;
    let (used, high) = if zeros == 12 {
        // The top 15 - n of the 16 - n bits after the head, of which there may be none.
        (31 - n, (((bits.buf << 15u64) >> 33u64) as u32 as u64 >> ((16 + n) as u64)) as u32)
    } else {
        (zeros + 4, zeros)
    };
    let rest = bits.buf << (used as u64);
    let low = (rest >> ((64 - n) as u64)) as u32;
    let len = used + n;
    bits.consume(len);
    let unit = (high << n | low) << 8u32 | (head >> 12u32) << 5u32 | len;
    proof {
        assert(unit & 31 >= 1) by (bit_vector)
            requires 1 <= len <= 31, unit == (high << n | low) << 8u32 | (head >> 12u32) << 5u32 | len;
    }
    unit
}

/// What the lengths of the codes to come depend on: the last magnitude of the next sample's
/// colour and how many small ones came in a row, up to three; and the other colour's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lengths {
    /// The next colour's last magnitude.
    pub magnitude: u32,
    /// Its small ones in a row.
    pub small: i32,
    /// The other colour's last magnitude.
    pub other: u32,
    /// Its small ones in a row.
    pub other_small: i32,
}

/// The next `count` codes, or as many as begin before bit `stop` from here, onto `units`; the
/// reader and the state after them and the bits they took. In and out by value, to stay in
/// registers.
pub fn olympus_codes<'a>(
    bits: Bits<'a>,
    state: Lengths,
    stop: u32,
    count: usize,
    units: &mut Vec<u32>,
) -> (r: (Bits<'a>, Lengths, u32))
    requires
        bits.wf(),
        stop <= u32::MAX - 31,
    ensures
        r.0.wf(),
        r.0.data == bits.data,
        r.2 <= stop + 31,
        stop > 0 && count > 0 ==> r.2 > 0,
{
    let ghost data = bits.data;
    let mut bits = bits;
    let (mut magnitude, mut small) = (state.magnitude, state.small);
    let (mut other, mut other_small) = (state.other, state.other_small);
    let mut at: u32 = 0;
    let mut left = count;
    while left > 0 && at < stop
        invariant
            bits.wf(),
            bits.data == data,
            left <= count,
            left < count ==> at > 0,
            stop <= u32::MAX - 31,
            at <= stop + 31,
        decreases left,
    {
        let unit = olympus_unit(&mut bits, olympus_bits(magnitude, small));
        units.push(unit);
        proof {
            assert(unit & 31 <= 31) by (bit_vector);
        }
        at += unit & 31;
        let last = unit >> 8u32;
        let few = if last > 16 { 0 } else if small < 3 { small + 1 } else { 3 };
        magnitude = other;
        small = other_small;
        other = last;
        other_small = few;
        left -= 1;
    }
    (bits, Lengths { magnitude, small, other, other_small }, at)
}

/// The differences of one row from its `units`, into `line`.
pub fn olympus_line(units: &[u32], line: &mut [i32], from: usize, averages: &mut [i32; 2])
    ensures
        final(line).len() == old(line).len(),
{
    let mut i: usize = 0;
    while i < units.len() && i < line.len() && from < line.len() - i
        invariant
            line.len() == old(line).len(),
        decreases units.len() - i,
    {
        let unit = units[i];
        let magnitude = (unit >> 8u32) as i32;
        let average = averages[(from + i) % 2];
        let diff = (if unit & 0x80 != 0 { !magnitude } else { magnitude }).wrapping_add(average);
        averages[(from + i) % 2] = diff.wrapping_mul(3).wrapping_add(average) >> 5i32;
        line[from + i] = diff << 2i32 | (unit >> 5u32 & 3) as i32;
        i += 1;
    }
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
        olympus_bits(self.magnitude as u32, self.small)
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
