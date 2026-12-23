//! Olympus's compressed rows, checked by tools/verus with the bit reader and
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
#[allow(unused_imports)]
use vstd::bits::*;
use vstd::prelude::*;

verus! {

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
            crate::bits::rows::lemma_row(k as int, w as int, rows as int, (w * rows) as int);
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

} // verus!
