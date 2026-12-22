//! VC-5's codebook and band decoders, checked by tools/verus: the bitstream (the reader X3F
//! uses, aligned as the SDK aligns it) never leaves its data, Table 17's lookup never leaves
//! its table, and a band's runs never pass its end.
// Verus takes neither range patterns nor `?`; it reads plain comparisons and matches.
#![allow(clippy::manual_range_contains, clippy::question_mark)]

use super::x3f_lines::Bits;
#[allow(unused_imports)]
use vstd::bits::*;
use vstd::prelude::*;

verus! {

/// Why a band could not be decoded.
#[derive(Debug, PartialEq, Eq)]
pub enum Fault {
    /// The tile ends before the band does.
    Short,
    /// A codeword Table 17 lacks.
    Code,
    /// A run past the end of its band.
    Run,
    /// A band without its end marker.
    End,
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

/// Bits left in the 32-bit word the SDK has buffered.
pub fn buffered(bits: &Bits) -> (n: usize)
    ensures
        n < 32,
{
    (32 - bits.at % 32) % 32
}

/// The SDK's `AlignBitsWord`: drop the rest of a partly read word; `false` past the end.
pub fn align_word(bits: &mut Bits) -> (ok: bool)
    requires
        old(bits).wf(),
    ensures
        final(bits).wf(),
        final(bits).data == old(bits).data,
        final(bits).at >= old(bits).at,
{
    let n = buffered(bits);
    bits.skip(n)
}

/// The SDK's `AlignBitsSegment`: to a byte, then whole bytes until the bytes buffered count
/// to a multiple of four; `false` past the end.
pub fn align_segment(bits: &mut Bits) -> (ok: bool)
    requires
        old(bits).wf(),
    ensures
        final(bits).wf(),
        final(bits).data == old(bits).data,
        final(bits).at >= old(bits).at,
{
    let n = buffered(bits) % 8;
    if !bits.skip(n) {
        return false;
    }
    let bytes = buffered(bits) / 8;
    bits.skip((4 - bytes) % 4 * 8)
}

/// Table 17 as a lookup on the next 12 bits, with the longer codewords searched in order.
pub struct Codebook {
    /// (codeword bits, samples, magnitude) by the next 12 bits; 0 bits where no short
    /// codeword fits.
    pub short: Vec<(u8, u16, u8)>,
    /// (codeword bits, codeword, samples, magnitude) of the longer codewords.
    pub long: Vec<(u8, u32, u16, u8)>,
}

impl Codebook {
    /// The lookup covers every 12-bit prefix and the lengths are what each part holds.
    pub open spec fn wf(&self) -> bool {
        &&& self.short.len() == 4096
        &&& forall|i: int| 0 <= i < 4096 ==> (#[trigger] self.short[i]).0 <= 12
        &&& forall|i: int| 0 <= i < self.long.len() ==> 13 <= (#[trigger] self.long[i]).0 <= 32
    }

    /// From (codeword bits, codeword, samples, magnitude), shortest first; the first codeword
    /// that matches is taken, as the SDK takes it. `None` for a codeword wider than its bits
    /// or over 32 bits.
    pub fn new(table: &[(u8, u32, u16, u8)]) -> (c: Option<Self>)
        ensures
            c matches Some(c) ==> c.wf(),
    {
        let mut short = filled(4096, (0u8, 0u16, 0u8));
        let mut long: Vec<(u8, u32, u16, u8)> = Vec::new();
        let mut i: usize = 0;
        while i < table.len()
            invariant
                short.len() == 4096,
                forall|j: int| 0 <= j < 4096 ==> (#[trigger] short[j]).0 <= 12,
                forall|j: int| 0 <= j < long.len() ==> 13 <= (#[trigger] long[j]).0 <= 32,
            decreases table.len() - i,
        {
            let (size, code, count, value) = table[i];
            if size <= 12 {
                let len = size as u32;
                if code >> len != 0 {
                    return None;
                }
                let spare = 12 - len;
                proof {
                    assert((code << spare) + (1u32 << spare) <= 4096) by (bit_vector)
                        requires code >> len == 0, len <= 12, spare == 12 - len;
                }
                let first = (code << spare) as usize;
                let span = (1u32 << spare) as usize;
                let mut f = first;
                while f < first + span
                    invariant
                        first + span <= 4096,
                        first <= f <= first + span,
                        short.len() == 4096,
                        size <= 12,
                        forall|j: int| 0 <= j < 4096 ==> (#[trigger] short[j]).0 <= 12,
                    decreases first + span - f,
                {
                    if short[f].0 == 0 {
                        short.set(f, (size, count, value));
                    }
                    f += 1;
                }
            } else if size <= 32 {
                long.push((size, code, count, value));
            } else {
                return None;
            }
            i += 1;
        }
        Some(Codebook { short, long })
    }

    /// The SDK's `GetRlv`: the samples a codeword covers and its unsigned value.
    pub fn rlv(&self, bits: &mut Bits) -> (r: Result<(u16, i32), Fault>)
        requires
            self.wf(),
            old(bits).wf(),
        ensures
            final(bits).wf(),
            final(bits).data == old(bits).data,
            r matches Ok(v) ==> final(bits).at > old(bits).at && 0 <= v.1 <= 255,
    {
        let next = bits.peek();
        proof {
            assert(next >> 20u32 < 4096) by (bit_vector);
        }
        let (size, count, value) = self.short[(next >> 20u32) as usize];
        if size != 0 {
            return if bits.skip(size as usize) { Ok((count, value as i32)) } else { Err(Fault::Short) };
        }
        let mut i: usize = 0;
        while i < self.long.len()
            invariant
                self.wf(),
                bits.wf(),
                bits.data == old(bits).data,
                bits.at == old(bits).at,
            decreases self.long.len() - i,
        {
            let (size, code, count, value) = self.long[i];
            if next >> (32 - size as u32) == code {
                return if bits.skip(size as usize) { Ok((count, value as i32)) } else { Err(Fault::Short) };
            }
            i += 1;
        }
        Err(Fault::Code)
    }

    /// The SDK's `GetRun`: a nonzero value is followed by its sign, 1 for negative.
    pub fn run(&self, bits: &mut Bits) -> (r: Result<(u16, i32), Fault>)
        requires
            self.wf(),
            old(bits).wf(),
        ensures
            final(bits).wf(),
            final(bits).data == old(bits).data,
            r is Ok ==> final(bits).at > old(bits).at,
    {
        let (count, value) = match self.rlv(bits) {
            Ok(r) => r,
            Err(e) => return Err(e),
        };
        if value != 0 {
            match bits.get(1) {
                Some(1) => return Ok((count, -value)),
                Some(_) => {},
                None => return Err(Fault::Short),
            }
        }
        Ok((count, value))
    }
}

/// A lowpass band: each coefficient `precision` bits, then the segment aligned.
pub fn lowpass(bits: &mut Bits, band: &mut Vec<i16>, precision: u32) -> (r: Result<(), Fault>)
    requires
        old(bits).wf(),
        precision <= 32,
    ensures
        final(bits).wf(),
        final(band).len() == old(band).len(),
{
    let mut i: usize = 0;
    while i < band.len()
        invariant
            bits.wf(),
            band.len() == old(band).len(),
            precision <= 32,
        decreases band.len() - i,
    {
        let v = match bits.get(precision) {
            Some(v) => v,
            None => return Err(Fault::Short),
        };
        band.set(i, v as u16 as i16);
        i += 1;
    }
    if align_segment(bits) { Ok(()) } else { Err(Fault::Short) }
}

/// A highpass band: the segment aligned, runs of coefficients until the band is full, its end
/// marker, then the word and the segment aligned.
pub fn highpass(bits: &mut Bits, book: &Codebook, band: &mut Vec<i16>) -> (r: Result<(), Fault>)
    requires
        old(bits).wf(),
        book.wf(),
    ensures
        final(bits).wf(),
        final(band).len() == old(band).len(),
{
    if !align_segment(bits) {
        return Err(Fault::Short);
    }
    let mut filled: usize = 0;
    while filled < band.len()
        invariant
            bits.wf(),
            book.wf(),
            band.len() == old(band).len(),
            filled <= band.len(),
        decreases band.len() - filled + (bits.data.len() * 8 - bits.at),
    {
        let (count, value) = match book.run(bits) {
            Ok(r) => r,
            Err(e) => return Err(e),
        };
        let count = count as usize;
        if count > band.len() - filled {
            return Err(Fault::Run);
        }
        let end = filled + count;
        while filled < end
            invariant
                band.len() == old(band).len(),
                filled <= end <= band.len(),
            decreases end - filled,
        {
            band.set(filled, value as i16);
            filled += 1;
        }
    }
    let (count, value) = match book.rlv(bits) {
        Ok(r) => r,
        Err(e) => return Err(e),
    };
    // The end marker: no samples, special value 1.
    if count != 0 && value != 1 {
        return Err(Fault::End);
    }
    if align_word(bits) && align_segment(bits) { Ok(()) } else { Err(Fault::Short) }
}

} // verus!
