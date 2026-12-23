//! VC-5's codebook and band decoders, checked by tools/verus: the bitstream (the reader X3F
//! uses, aligned as the SDK aligns it) never leaves its data, Table 17's lookup never leaves
//! its table, and a band's runs never pass its end.
// Verus takes neither range patterns nor `?`; it reads plain comparisons and matches.
#![allow(clippy::manual_range_contains, clippy::ptr_arg, clippy::question_mark)]

use crate::bits::cursor::Bits;
use crate::bits::msb::eight;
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
    /// codeword fits, and then the samples are where in `long` codewords begin so.
    pub short: Vec<(u8, u16, u8)>,
    /// (codeword bits, codeword, samples, magnitude) of the longer codewords.
    pub long: Vec<(u8, u32, u16, u8)>,
    /// (bits, samples, value) by the next 12 bits, a value's sign read with its codeword; 0
    /// bits where the two do not fit.
    pub signed: Vec<(u8, u16, i16)>,
}

/// What an entry of [`Codebook::signed`] is held to.
pub open spec fn run_ok(run: (u8, u16, i16)) -> bool {
    run.0 <= 12 && -255 <= run.2 <= 255
}

/// `short` with the sign that follows each nonzero value read as well.
fn with_signs(short: &Vec<(u8, u16, u8)>) -> (signed: Vec<(u8, u16, i16)>)
    requires
        short.len() == 4096,
        forall|i: int| 0 <= i < 4096 ==> (#[trigger] short[i]).0 <= 12,
    ensures
        signed.len() == 4096,
        forall|i: int| 0 <= i < 4096 ==> run_ok(#[trigger] signed[i]),
{
    let mut signed: Vec<(u8, u16, i16)> = Vec::with_capacity(4096);
    let mut i: usize = 0;
    while i < 4096
        invariant
            short.len() == 4096,
            forall|j: int| 0 <= j < 4096 ==> (#[trigger] short[j]).0 <= 12,
            i <= 4096,
            signed.len() == i,
            forall|j: int| 0 <= j < i ==> run_ok(#[trigger] signed[j]),
        decreases 4096 - i,
    {
        let (size, count, value) = short[i];
        let run = if size == 0 || value == 0 {
            (size, count, 0i16)
        } else if size == 12 {
            (0, 0, 0)
        } else if (i >> (11 - size as u32)) % 2 == 1 {
            (size + 1, count, -(value as i16))
        } else {
            (size + 1, count, value as i16)
        };
        signed.push(run);
        i += 1;
    }
    signed
}

impl Codebook {
    /// The lookup covers every 12-bit prefix and the lengths are what each part holds.
    pub open spec fn wf(&self) -> bool {
        &&& self.short.len() == 4096
        &&& forall|i: int| 0 <= i < 4096 ==> (#[trigger] self.short[i]).0 <= 12
        &&& forall|i: int| 0 <= i < self.long.len() ==> 13 <= (#[trigger] self.long[i]).0 <= 32
        &&& self.signed.len() == 4096
        &&& forall|i: int| 0 <= i < 4096 ==> run_ok(#[trigger] self.signed[i])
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
        // Later ones first, so that the first to begin with a prefix has the last word.
        let mut k = if long.len() < 0xFFFF { long.len() } else { 0xFFFF };
        while k > 0
            invariant
                k <= long.len(),
                k <= 0xFFFF,
                short.len() == 4096,
                forall|j: int| 0 <= j < 4096 ==> (#[trigger] short[j]).0 <= 12,
                forall|j: int| 0 <= j < long.len() ==> 13 <= (#[trigger] long[j]).0 <= 32,
            decreases k,
        {
            k -= 1;
            let (size, code, _, _) = long[k];
            let prefix = (code >> (size as u32 - 12)) as usize;
            if prefix < 4096 && short[prefix].0 == 0 {
                short.set(prefix, (0, k as u16, 0));
            }
        }
        let signed = with_signs(&short);
        Some(Codebook { short, long, signed })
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
        let mut i = count as usize;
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
            r matches Ok(v) ==> final(bits).at > old(bits).at && -255 <= v.1 <= 255,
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

/// `count` copies of `level` in `band` from `at`; where they end.
#[inline(always)]
fn fill(band: &mut Vec<i16>, at: usize, count: usize, level: i16) -> (end: usize)
    requires
        at + count <= old(band).len(),
    ensures
        final(band).len() == old(band).len(),
        end == at + count,
{
    let end = at + count;
    let mut at = at;
    while at < end
        invariant
            band.len() == old(band).len(),
            at <= end <= band.len(),
        decreases end - at,
    {
        band.set(at, level);
        at += 1;
    }
    end
}

/// A highpass band: the segment aligned, runs of coefficients until the band is full, its end
/// marker, then the word and the segment aligned. `levels` gives what each value from -255 to
/// 255 stands for.
pub fn highpass(bits: &mut Bits, book: &Codebook, levels: &[i16; 511], band: &mut Vec<i16>) -> (r:
    Result<(), Fault>)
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
            bits.data == old(bits).data,
            book.wf(),
            band.len() == old(band).len(),
            filled <= band.len(),
        decreases band.len() - filled + (bits.data.len() * 8 - bits.at),
    {
        if bits.at / 8 + 8 <= bits.data.len() {
            // As many runs as one load is sure to hold.
            let mut word = eight(bits.data, bits.at / 8) << ((bits.at % 8) as u64);
            let mut used: usize = 0;
            let ghost (before, start) = (*bits, filled);
            while used <= 45 && filled < band.len()
                invariant
                    *bits == before,
                    bits.wf(),
                    bits.data == old(bits).data,
                    start <= filled,
                    book.wf(),
                    band.len() == old(band).len(),
                    filled <= band.len(),
                    used <= 57,
                decreases 57 - used,
            {
                proof {
                    assert(word >> 52u64 < 4096) by (bit_vector);
                }
                let (size, count, value) = book.signed[(word >> 52u64) as usize];
                if size == 0 {
                    break;
                }
                word <<= size as u64;
                used += size as usize;
                let count = count as usize;
                if count > band.len() - filled {
                    return Err(Fault::Run);
                }
                filled = fill(band, filled, count, levels[(value + 255) as usize]);
            }
            if used > 0 {
                if !bits.skip(used) {
                    return Err(Fault::Short);
                }
                continue ;
            }
        }
        let (count, value) = match book.run(bits) {
            Ok(r) => r,
            Err(e) => return Err(e),
        };
        let samples = count as usize;
        if samples > band.len() - filled {
            return Err(Fault::Run);
        }
        filled = fill(band, filled, samples, levels[(value + 255) as usize]);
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
