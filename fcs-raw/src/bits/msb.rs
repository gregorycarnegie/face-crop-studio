//! The plain most-significant-bit-first reader that Nikon, Panasonic (format 8), Olympus
//! and Sony share, and Nikon's difference codes, checked by tools/verus. It reads zeros past
//! the end of its data, never leaves the data, and nothing in it overflows.

// Verus takes no range patterns, and its lookups here are of whole tables.
#![allow(clippy::manual_range_contains, clippy::ptr_arg)]

#[allow(unused_imports)]
use vstd::bits::*;
use vstd::prelude::*;

verus! {

/// The eight bytes of `data` at `at`, the first the highest. Of a slice of eight and by
/// halves, as the compiler sees one load in that.
#[inline(always)]
pub fn eight(data: &[u8], at: usize) -> u64
    requires
        at + 8 <= data.len(),
{
    let d = &data[at..at + 8];
    let high = (d[0] as u32) << 24u32 | (d[1] as u32) << 16u32 | (d[2] as u32) << 8u32 | d[3] as u32;
    let low = (d[4] as u32) << 24u32 | (d[5] as u32) << 16u32 | (d[6] as u32) << 8u32 | d[7] as u32;
    (high as u64) << 32u64 | low as u64
}

/// Bytes the reader may run past the end of its data, reading zeros.
pub const SLACK: usize = 9;

/// MSB-first bits with no byte stuffing, reading zeros past the end.
#[derive(Clone, Copy)]
pub struct Bits<'a> {
    /// The coded bytes.
    pub data: &'a [u8],
    /// Bytes taken into `buf` (past the end it stops nine on).
    pub pos: usize,
    /// Bits not yet consumed, from the top.
    pub buf: u64,
    /// How many bits of `buf` are not yet consumed.
    pub count: u32,
}

impl<'a> Bits<'a> {
    /// The reader's bookkeeping holds.
    pub open spec fn wf(&self) -> bool {
        &&& self.data.len() <= usize::MAX / 2
        &&& self.pos <= self.data.len() + SLACK
        &&& self.count <= 64
    }

    /// A reader at the start of `data`; data too long to count past reads as empty.
    pub fn new(data: &'a [u8]) -> (b: Self)
        ensures
            b.wf(),
            data.len() <= usize::MAX / 2 ==> b.data == data,
            b.data.len() <= data.len(),
    {
        let data: &'a [u8] = if data.len() <= usize::MAX / 2 { data } else { &[] };
        Bits { data, pos: 0, buf: 0, count: 0 }
    }

    /// Buffer over 56 bits.
    #[inline(always)]
    pub fn fill(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).count > 56,
            final(self).data == old(self).data,
    {
        let c = self.count;
        let p = self.pos;
        if c <= 56 && p + 8 <= self.data.len() {
            // Eight bytes in reach: one load. Of byte `k`, only its top bits land in `buf`,
            // under `count`, where the next fill ORs the same byte again.
            let d = self.data;
            let word = eight(d, p);
            let k = (56 - c) / 8 + 1;
            self.buf |= word >> (c as u64);
            self.pos = p + k as usize;
            self.count = c + 8 * k;
        } else {
            // A copy goes by address, that the reader itself may stay in registers.
            let mut end = *self;
            end.fill_at_end();
            *self = end;
        }
    }

    /// [`Bits::fill`] a byte at a time.
    #[inline(never)]
    fn fill_at_end(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).count > 56,
            final(self).data == old(self).data,
    {
        while self.count <= 56
            invariant
                self.wf(),
                self.data == old(self).data,
            decreases 64 - self.count,
        {
            let b: u8 = if self.pos < self.data.len() { self.data[self.pos] } else { 0 };
            if self.pos < self.data.len() + SLACK {
                self.pos += 1;
            }
            self.buf |= (b as u64) << ((56 - self.count) as u64);
            self.count += 8;
        }
    }

    /// The next 16 bits, not consumed.
    pub fn peek16(&mut self) -> (w: u16)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).count >= 16,
            final(self).data == old(self).data,
    {
        if self.count < 16 {
            self.fill();
        }
        (self.buf >> 48u64) as u16
    }

    /// The next difference and its code, under a table as [`steps`] makes; `None`, and nothing
    /// consumed, where that has no entry.
    #[inline(always)]
    pub fn difference(&mut self, steps: &Vec<u16>) -> (d: Option<i32>)
        requires
            old(self).wf(),
            steps_ok(steps@),
        ensures
            final(self).wf(),
            final(self).data == old(self).data,
            d matches Some(d) ==> -32768 < d < 32768,
    {
        if self.count < 32 {
            self.fill();
        }
        let buf = self.buf;
        assert((buf >> 52u64) < 4096) by (bit_vector);
        let e = steps[(buf >> 52u64) as usize];
        if e == 0 {
            return None;
        }
        self.consume((e % 64) as u32);
        Some(extend(buf << ((e / 1024) as u64), ((e / 64) % 16) as u32))
    }

    /// Drop `n` bits already buffered (by a peek).
    pub fn consume(&mut self, n: u32)
        requires
            old(self).wf(),
            n <= old(self).count,
            n <= 32,
        ensures
            final(self).wf(),
            final(self).count == old(self).count - n,
            final(self).data == old(self).data,
    {
        self.buf <<= n as u64;
        self.count -= n;
    }

    /// The next `n` bits as a number.
    pub fn take(&mut self, n: u32) -> (v: u32)
        requires
            old(self).wf(),
            n <= 32,
        ensures
            final(self).wf(),
            final(self).data == old(self).data,
            n < 32 ==> v < 1u32 << n,
    {
        if n == 0 {
            assert(0u32 < (1u32 << 0u32)) by (bit_vector);
            return 0;
        }
        if self.count < n {
            self.fill();
        }
        let buf = self.buf;
        let v = (buf >> ((64 - n) as u64)) as u32;
        proof {
            assert(n < 32 ==> ((buf >> ((64 - n) as u64)) as u32) < (1u32 << n)) by (bit_vector)
                requires 1 <= n <= 32;
        }
        self.consume(n);
        v
    }

    /// Whether the reads so far went past the data.
    pub fn overran(&self) -> bool
        requires
            self.wf(),
    {
        self.pos.saturating_sub(self.count as usize / 8) > self.data.len()
    }
}

/// What 12 bits say of the difference they begin, in a table of codes for each 12 bits: its
/// code's length times 1024, the number of its bits that follow times 64, and both together;
/// or 0 when the code is longer, bad, or not one a lossless JPEG has.
pub open spec fn step_ok(e: u16) -> bool {
    e != 0 ==> 1 <= e / 1024 <= 12 && e % 64 == e / 1024 + (e / 64) % 16
}

/// A table of what every 12 bits say.
pub open spec fn steps_ok(steps: Seq<u16>) -> bool {
    &&& steps.len() == 4096
    &&& forall|i: int| 0 <= i < 4096 ==> step_ok(#[trigger] steps[i])
}

/// An entry as [`step_ok`] has them: a code of `len` bits, `s` after it.
pub fn packed(len: u32, s: u32) -> (e: u16)
    requires
        1 <= len <= 12,
        s <= 15,
    ensures
        step_ok(e),
{
    let e = len * 1024 + s * 64 + (len + s);
    assert(e / 1024 == len && (e / 64) % 16 == s && e % 64 == len + s && e < 65536) by (nonlinear_arith)
        requires e == len * 1024 + s * 64 + (len + s), 1 <= len <= 12, s <= 15;
    e as u16
}

/// The table of `codes`, for each 12 bits the length of the code they begin with, 0 for none,
/// and how many bits follow it.
pub fn steps(codes: &Vec<(u8, u8)>) -> (t: Vec<u16>)
    requires
        codes.len() == 4096,
    ensures
        steps_ok(t@),
{
    let mut t: Vec<u16> = Vec::with_capacity(4096);
    while t.len() < 4096
        invariant
            codes.len() == 4096,
            t.len() <= 4096,
            forall|j: int| 0 <= j < t.len() ==> step_ok(#[trigger] t[j]),
        decreases 4096 - t.len(),
    {
        let (len, s) = codes[t.len()];
        let fits = 1 <= len && len <= 12 && s <= 15;
        t.push(if fits { packed(len as u32, s as u32) } else { 0 });
    }
    t
}

/// The difference `rest` begins with, as T.81 Annex H codes one of `s` bits: those that begin
/// with a 0 are the negative ones.
#[inline(always)]
pub fn extend(rest: u64, s: u32) -> (d: i32)
    requires
        s <= 15,
    ensures
        -32768 < d < 32768,
{
    let v = ((rest >> 1u64) >> ((63 - s) as u64)) as u32;
    proof {
        assert((((rest >> 1u64) >> ((63 - s) as u64)) as u32) < 32768) by (bit_vector)
            requires s <= 15;
        assert(1 <= (1u32 << s) <= 32768) by (bit_vector)
            requires s <= 15;
    }
    let full = (1u32 << s) - 1;
    let mask = ((rest >> 63u64) as u32).wrapping_sub(1);
    let low = full & mask;
    assert(low <= full) by (bit_vector)
        requires low == full & mask;
    v as i32 - low as i32
}

/// Nikon's difference of category `n` that dropped `shift` low bits, which read back as a
/// half (binary 10...); a dropped difference that was negative was offset by 2^n, not
/// 2^n - 1 as JPEG's are. `None` when more bits are dropped than the category has.
pub fn difference(stream: &mut Bits, n: u32, shift: u32) -> (d: Option<i32>)
    requires
        old(stream).wf(),
        n <= 15,
        shift <= 15,
    ensures
        final(stream).wf(),
        final(stream).data == old(stream).data,
        d matches Some(d) ==> -65536 < d < 65536,
{
    if n == 0 {
        return Some(0);
    }
    if shift > n {
        return None;
    }
    let m = n - shift;
    let raw = stream.take(m);
    proof {
        assert(raw < 32768) by (bit_vector)
            requires raw < (1u32 << m), m <= 15;
        assert((1u32 << n) <= 32768) by (bit_vector)
            requires n <= 15;
    }
    let v = raw as i32;
    let top: i32 = (1u32 << n) as i32;
    if shift == 0 {
        let high = v >> ((n - 1) as i32);
        return Some(if high != 0 { v } else { v - top + 1 });
    }
    let s1 = shift - 1;
    let half_u = 1u32 << s1;
    let wu = (raw << shift) | half_u;
    proof {
        assert(wu < 65536) by (bit_vector)
            requires raw < (1u32 << m), m + shift == n, s1 + 1 == shift, 1 <= shift <= n,
                n <= 15, half_u == 1u32 << s1, wu == (raw << shift) | half_u;
    }
    let w = wu as i32;
    let high = w >> ((n - 1) as i32);
    Some(if high != 0 { w } else { w - top })
}

}
