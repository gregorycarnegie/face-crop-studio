//! Phase One's bit reader, which Hasselblad and Samsung share: little-endian 32-bit words,
//! each read from its top bit down. Checked by tools/verus: it reads zeros past the end, never
//! leaves its data, and nothing in it overflows.

#[allow(unused_imports)]
use vstd::bits::*;
use vstd::prelude::*;

verus! {

/// Bytes the reader may count past the end of its data. Callers compare `read()` with at
/// most 16 bytes past the end, so stopping later changes no verdict.
pub const SLACK: usize = 32;

/// Little-endian 32-bit words, most significant bit first, zeros past the end.
pub struct Words<'a> {
    /// The coded bytes.
    pub data: &'a [u8],
    /// Bytes read (past the end it stops `SLACK` on).
    pub at: usize,
    /// Bits not yet consumed, from the top.
    pub buf: u64,
    /// How many bits of `buf` are not yet consumed.
    pub count: u32,
}

impl<'a> Words<'a> {
    /// The reader's bookkeeping holds.
    pub open spec fn wf(&self) -> bool {
        &&& self.data.len() <= usize::MAX / 2
        &&& self.at <= self.data.len() + SLACK
        &&& self.count <= 63
    }

    /// A reader at the start of `data`; data too long to count past reads as empty.
    pub fn new(data: &'a [u8]) -> (w: Self)
        ensures
            w.wf(),
    {
        let data: &'a [u8] = if data.len() <= usize::MAX / 2 { data } else { &[] };
        Words { data, at: 0, buf: 0, count: 0 }
    }

    /// The next `n` bits (1 to 32), not consumed; zeros past the end.
    pub fn peek(&mut self, n: u32) -> (v: u32)
        requires
            old(self).wf(),
            1 <= n <= 32,
        ensures
            final(self).wf(),
            final(self).count >= n,
            final(self).data == old(self).data,
            v == (final(self).buf >> ((64 - n) as u64)) as u32,
    {
        if self.count < n {
            let len = self.data.len();
            let word: u32 = if self.at <= len && len - self.at >= 4 {
                self.data[self.at] as u32 | (self.data[self.at + 1] as u32) << 8u32
                    | (self.data[self.at + 2] as u32) << 16u32 | (self.data[self.at + 3] as u32)
                    << 24u32
            } else {
                0
            };
            self.at = if self.at + 4 <= len + SLACK { self.at + 4 } else { len + SLACK };
            self.buf |= (word as u64) << ((32 - self.count) as u64);
            self.count += 32;
        }
        (self.buf >> ((64 - n) as u64)) as u32
    }

    /// Bytes read so far, past the end once the data has run out.
    pub fn read(&self) -> (n: usize)
        requires
            self.wf(),
        ensures
            n <= self.data.len() + SLACK,
    {
        self.at
    }

    /// The next `n` bits (0 to 32) as a number.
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
        let v = self.peek(n);
        proof {
            let buf = self.buf;
            assert(n < 32 ==> ((buf >> ((64 - n) as u64)) as u32) < (1u32 << n)) by (bit_vector)
                requires 1 <= n <= 32;
        }
        self.buf <<= n as u64;
        self.count -= n;
        v
    }
}

} // verus!
