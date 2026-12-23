//! The plain most-significant-bit-first reader that Nikon, Panasonic (format 8), Olympus
//! and Sony share, and Nikon's difference codes, checked by tools/verus. It reads zeros past
//! the end of its data, never leaves the data, and nothing in it overflows.

#[allow(unused_imports)]
use vstd::bits::*;
use vstd::prelude::*;

verus! {

/// Bytes the reader may run past the end of its data, reading zeros.
pub const SLACK: usize = 9;

/// MSB-first bits with no byte stuffing, reading zeros past the end.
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
    {
        let data: &'a [u8] = if data.len() <= usize::MAX / 2 { data } else { &[] };
        Bits { data, pos: 0, buf: 0, count: 0 }
    }

    fn fill(&mut self)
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
            let word = (d[p] as u64) << 56u64 | (d[p + 1] as u64) << 48u64
                | (d[p + 2] as u64) << 40u64 | (d[p + 3] as u64) << 32u64
                | (d[p + 4] as u64) << 24u64 | (d[p + 5] as u64) << 16u64
                | (d[p + 6] as u64) << 8u64 | d[p + 7] as u64;
            let k = (56 - c) / 8 + 1;
            self.buf |= word >> (c as u64);
            self.pos = p + k as usize;
            self.count = c + 8 * k;
            return;
        }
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
