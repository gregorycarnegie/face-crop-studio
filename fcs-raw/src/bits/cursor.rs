//! A bit reader that only moves a position over its bytes, for Sigma X3F and VC-5, checked by
//! tools/verus: no read leaves the data and nothing overflows.

use crate::bits::msb::eight;
#[allow(unused_imports)]
use vstd::bits::*;
use vstd::prelude::*;

verus! {

/// A position in a bitstream, most significant bit first.
pub struct Bits<'a> {
    /// The coded bytes.
    pub data: &'a [u8],
    /// Bits read.
    pub at: usize,
}

impl<'a> Bits<'a> {
    /// The position stays in the data, and counting its bits cannot overflow.
    pub open spec fn wf(&self) -> bool {
        &&& self.data.len() <= usize::MAX / 16
        &&& self.at <= self.data.len() * 8
    }

    /// A reader at the start of `data`; data too long to count the bits of reads as empty.
    pub fn new(data: &'a [u8]) -> (b: Self)
        ensures
            b.wf(),
    {
        let data: &'a [u8] = if data.len() <= usize::MAX / 16 { data } else { &[] };
        Bits { data, at: 0 }
    }

    /// A reader `byte` bytes into `data`, as if it started there; `None` past the end.
    pub fn starting(data: &'a [u8], byte: usize) -> (b: Option<Self>)
        ensures
            b matches Some(b) ==> b.wf(),
    {
        if data.len() > usize::MAX / 16 || byte > data.len() {
            return None;
        }
        Some(Bits { data, at: byte * 8 })
    }

    /// The next 32 bits, zeros past the end.
    pub fn peek(&self) -> u32
        requires
            self.wf(),
    {
        let byte = self.at / 8;
        let d = self.data;
        if byte + 8 <= d.len() {
            // Eight bytes in reach: one load, as the compiler reads these.
            let word = eight(d, byte);
            return (word << ((self.at % 8) as u64) >> 32u64) as u32;
        }
        let mut word: u64 = 0;
        let mut k: usize = 0;
        while k < 8
            invariant
                k <= 8,
                byte <= self.data.len(),
            decreases 8 - k,
        {
            let b: u8 = if k < self.data.len() - byte { self.data[byte + k] } else { 0 };
            word = (word << 8u64) | (b as u64);
            k += 1;
        }
        (word << ((self.at % 8) as u64) >> 32u64) as u32
    }

    /// Move `n` bits on; `false`, leaving the reader as it was, when that passes the end.
    pub fn skip(&mut self, n: usize) -> (ok: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).data == old(self).data,
            ok ==> final(self).at == old(self).at + n,
            !ok ==> final(self).at == old(self).at,
    {
        if n > self.data.len() * 8 - self.at {
            return false;
        }
        self.at += n;
        true
    }

    /// The next `n` bits as a number; `None` when they pass the end.
    pub fn get(&mut self, n: u32) -> (r: Option<u32>)
        requires
            old(self).wf(),
            n <= 32,
        ensures
            final(self).wf(),
            final(self).data == old(self).data,
            r is Some ==> final(self).at == old(self).at + n,
            r matches Some(v) ==> n < 32 ==> v < 1u32 << n,
    {
        let v = if n == 0 {
            assert(0u32 < (1u32 << 0u32)) by (bit_vector);
            0
        } else {
            let p = self.peek();
            proof {
                assert(n < 32 ==> (p >> ((32 - n) as u32)) < (1u32 << n)) by (bit_vector)
                    requires 1 <= n <= 32;
            }
            p >> (32 - n)
        };
        if self.skip(n as usize) { Some(v) } else { None }
    }
}

} // verus!
