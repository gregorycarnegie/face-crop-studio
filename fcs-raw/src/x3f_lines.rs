//! Sigma X3F's bit reader, prefix codes and line loops (the TRUE planes, the CAMF blocks
//! and the older 10-bit layers), checked by tools/verus. Reads stay in their data, writes in
//! their output, and nothing overflows; sums wrap as the release build did.
// Verus takes neither range patterns nor `?`; it reads plain comparisons and matches.
#![allow(clippy::manual_range_contains, clippy::question_mark)]

#[allow(unused_imports)]
use vstd::bits::*;
use vstd::prelude::*;

verus! {

/// Why a line could not be decoded.
#[derive(Debug, PartialEq, Eq)]
pub enum Fault {
    /// The data ends before the line does.
    Short,
    /// A code the table lacks.
    Code,
    /// A difference longer than 31 bits.
    Long,
    /// A plane larger than its image, or sizes too large to count.
    Size,
    /// An offset or mapping outside the section.
    Bad,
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

/// The bitstream every X3F code is read from: most significant bit first.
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
            let word = (d[byte] as u64) << 56u64 | (d[byte + 1] as u64) << 48u64
                | (d[byte + 2] as u64) << 40u64 | (d[byte + 3] as u64) << 32u64
                | (d[byte + 4] as u64) << 24u64 | (d[byte + 5] as u64) << 16u64
                | (d[byte + 6] as u64) << 8u64 | d[byte + 7] as u64;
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

/// A prefix code: the codes of up to 12 bits looked up at once, longer ones searched, the
/// last given first.
pub struct Codes {
    /// (length, value) for every 12-bit prefix; length 0 where no short code matches.
    pub short: Vec<(u8, u16)>,
    /// (length, code, value) of the codes longer than 12 bits, in the order given.
    pub long: Vec<(u8, u32, u16)>,
}

impl Codes {
    /// The lookup covers every 12-bit prefix and the lengths are what each part holds.
    pub open spec fn wf(&self) -> bool {
        &&& self.short.len() == 4096
        &&& forall|i: int| 0 <= i < 4096 ==> (#[trigger] self.short[i]).0 <= 12
        &&& forall|i: int| 0 <= i < self.long.len() ==> 13 <= (#[trigger] self.long[i]).0 <= 32
    }

    /// From (length, code, value); a code given twice keeps its last value, as the tools'
    /// tree does. `None` for a length of 0 or over 32.
    pub fn new(entries: &[(u8, u32, u16)]) -> (c: Option<Self>)
        ensures
            c matches Some(c) ==> c.wf(),
    {
        let mut short = filled(4096, (0u8, 0u16));
        let mut long: Vec<(u8, u32, u16)> = Vec::new();
        let mut i: usize = 0;
        while i < entries.len()
            invariant
                short.len() == 4096,
                forall|j: int| 0 <= j < 4096 ==> (#[trigger] short[j]).0 <= 12,
                forall|j: int| 0 <= j < long.len() ==> 13 <= (#[trigger] long[j]).0 <= 32,
            decreases entries.len() - i,
        {
            let (len, code, value) = entries[i];
            if 1 <= len && len <= 12 {
                let l = len as u32;
                let spare = 12 - l;
                proof {
                    assert((1u32 << l) >= 1) by (bit_vector) requires l <= 12;
                    assert(((code & (((1u32 << l) - 1) as u32)) << spare) + (1u32 << spare) <= 4096)
                        by (bit_vector)
                        requires 1 <= l <= 12, spare == 12 - l;
                }
                let first = ((code & ((1u32 << l) - 1)) << spare) as usize;
                let span = (1u32 << spare) as usize;
                let mut f = first;
                while f < first + span
                    invariant
                        first + span <= 4096,
                        first <= f <= first + span,
                        short.len() == 4096,
                        len <= 12,
                        forall|j: int| 0 <= j < 4096 ==> (#[trigger] short[j]).0 <= 12,
                    decreases first + span - f,
                {
                    short.set(f, (len, value));
                    f += 1;
                }
            } else if 13 <= len && len <= 32 {
                long.push((len, code, value));
            } else {
                return None;
            }
            i += 1;
        }
        Some(Codes { short, long })
    }

    /// The next code's value.
    pub fn get(&self, bits: &mut Bits) -> (r: Result<u16, Fault>)
        requires
            self.wf(),
            old(bits).wf(),
        ensures
            final(bits).wf(),
            final(bits).data == old(bits).data,
    {
        let next = bits.peek();
        proof {
            assert(next >> 20u32 < 4096) by (bit_vector);
        }
        let (len, value) = self.short[(next >> 20u32) as usize];
        if len != 0 {
            return if bits.skip(len as usize) { Ok(value) } else { Err(Fault::Short) };
        }
        let mut i = self.long.len();
        while i > 0
            invariant
                i <= self.long.len(),
                self.wf(),
                bits.wf(),
                bits.data == old(bits).data,
            decreases i,
        {
            i -= 1;
            let (len, code, value) = self.long[i];
            if next >> (32 - len as u32) == code {
                return if bits.skip(len as usize) { Ok(value) } else { Err(Fault::Short) };
            }
        }
        Err(Fault::Code)
    }
}

/// The TRUE engine's difference: a code for its length in bits, then the bits, a leading 0
/// marking a negative difference (as JPEG codes them).
pub fn diff(codes: &Codes, bits: &mut Bits) -> (r: Result<i32, Fault>)
    requires
        codes.wf(),
        old(bits).wf(),
    ensures
        final(bits).wf(),
        final(bits).data == old(bits).data,
{
    // A short code and its bits in one window: most differences.
    let next = bits.peek();
    proof {
        assert(next >> 20u32 < 4096) by (bit_vector);
    }
    let (len, value) = codes.short[(next >> 20u32) as usize];
    let (l, n) = (len as u32, value as u32);
    if 1 <= l && 1 <= n && n <= 32 - l && n <= 31 {
        if !bits.skip((l + n) as usize) {
            return Err(Fault::Short);
        }
        let back = 32 - n;
        let v = (next << l) >> back;
        proof {
            assert(v < (1u32 << n) && v < 0x8000_0000u32) by (bit_vector)
                requires v == (next << l) >> back, back + n == 32u32, 1 <= n <= 31, 1 <= l <= 12;
            assert(1 <= (1u32 << n) && (1u32 << n) - 1 <= 0x7fff_ffffu32) by (bit_vector)
                requires 1 <= n <= 31;
        }
        return if v >> (n - 1) == 0 {
            Ok(v as i32 - ((1u32 << n) - 1) as i32)
        } else {
            Ok(v as i32)
        };
    }
    let n = match codes.get(bits) {
        Ok(n) => n as u32,
        Err(e) => return Err(e),
    };
    if n == 0 {
        return Ok(0);
    }
    if n > 31 {
        return Err(Fault::Long);
    }
    let v = match bits.get(n) {
        Some(v) => v,
        None => return Err(Fault::Short),
    };
    proof {
        assert(v < 0x8000_0000u32) by (bit_vector) requires v < (1u32 << n), 1 <= n <= 31;
        assert(1 <= (1u32 << n) && (1u32 << n) - 1 <= 0x7fff_ffffu32) by (bit_vector)
            requires 1 <= n <= 31;
    }
    if v >> (n - 1) == 0 {
        Ok(v as i32 - ((1u32 << n) - 1) as i32)
    } else {
        Ok(v as i32)
    }
}

/// The value before the next one: two columns back, or at a row's start the same colour two
/// rows up, as `start` (indexed by row parity, then column parity) and `acc` keep them.
fn previous(start: &[i32; 4], acc: &[i32; 2], row: usize, col: usize) -> i32 {
    if col < 2 { start[(row % 2) * 2 + col % 2] } else { acc[col % 2] }
}

/// Record `value` as the latest of its column parity.
fn remember(start: &mut [i32; 4], acc: &mut [i32; 2], row: usize, col: usize, value: i32) {
    acc[col % 2] = value;
    if col < 2 {
        start[(row % 2) * 2 + col % 2] = value;
    }
}

/// One TRUE plane, `rows` x `cols` differences from `seed`, written every `step`th sample of
/// `out` from `first` on, the columns past `width` dropped.
#[allow(clippy::too_many_arguments)]
pub fn plane(
    codes: &Codes,
    data: &[u8],
    seed: i32,
    rows: usize,
    cols: usize,
    out: &mut Vec<u16>,
    first: usize,
    width: usize,
    step: usize,
) -> (r: Result<(), Fault>)
    requires
        codes.wf(),
    ensures
        final(out).len() == old(out).len(),
{
    let mut bits = Bits::new(data);
    let mut start = [seed; 4];
    let mut at: usize = 0;
    let mut row: usize = 0;
    while row < rows
        invariant
            codes.wf(),
            bits.wf(),
            out.len() == old(out).len(),
        decreases rows - row,
    {
        let mut acc = [0i32; 2];
        let mut col: usize = 0;
        while col < cols
            invariant
                codes.wf(),
                bits.wf(),
                out.len() == old(out).len(),
            decreases cols - col,
        {
            let d = match diff(codes, &mut bits) {
                Ok(d) => d,
                Err(e) => return Err(e),
            };
            let value = previous(&start, &acc, row, col).wrapping_add(d);
            remember(&mut start, &mut acc, row, col, value);
            if col < width {
                if first >= out.len() || at >= out.len() - first {
                    return Err(Fault::Size);
                }
                out.set(first + at, value as u16);
                at = if step > usize::MAX - at { usize::MAX } else { at + step };
            }
            col += 1;
        }
        row += 1;
    }
    Ok(())
}

/// A CAMF block of type 4: a TRUE plane from `bias`, its values packed twelve bits each into
/// `size` bytes, stopping when they are full.
pub fn camf_packed(codes: &Codes, data: &[u8], bias: i32, rows: usize, cols: usize, size: usize)
    -> (r: Result<Vec<u8>, Fault>)
    requires
        codes.wf(),
        size >= 1,
{
    let mut bits = Bits::new(data);
    let mut out = filled(size, 0u8);
    let mut start = [bias; 4];
    let mut dst: usize = 0;
    let mut odd = false;
    let mut row: usize = 0;
    while row < rows
        invariant
            codes.wf(),
            bits.wf(),
            out.len() == size,
            dst < size,
        decreases rows - row,
    {
        let mut acc = [0i32; 2];
        let mut col: usize = 0;
        while col < cols
            invariant
                codes.wf(),
                bits.wf(),
                out.len() == size,
                dst < size,
            decreases cols - col,
        {
            let d = match diff(codes, &mut bits) {
                Ok(d) => d,
                Err(e) => return Err(e),
            };
            let value = previous(&start, &acc, row, col).wrapping_add(d);
            remember(&mut start, &mut acc, row, col, value);
            let v = value as u32;
            if odd {
                let b = out[dst] | ((v >> 8u32) & 0x0f) as u8;
                out.set(dst, b);
                dst += 1;
                if dst >= size {
                    return Ok(out);
                }
                out.set(dst, v as u8);
                dst += 1;
            } else {
                out.set(dst, (v >> 4u32) as u8);
                dst += 1;
                if dst < size {
                    out.set(dst, ((v << 4u32) & 0xf0) as u8);
                }
            }
            if dst >= size {
                return Ok(out);
            }
            odd = !odd;
            col += 1;
        }
        row += 1;
    }
    Ok(out)
}

/// A CAMF block of type 5: `size` bytes, each the running sum of the differences from
/// `bias`.
pub fn camf_bytes(codes: &Codes, data: &[u8], bias: i32, size: usize) -> (r: Result<
    Vec<u8>,
    Fault,
>)
    requires
        codes.wf(),
{
    let mut bits = Bits::new(data);
    let mut out = Vec::with_capacity(size);
    let mut acc = bias;
    while out.len() < size
        invariant
            codes.wf(),
            bits.wf(),
            out.len() <= size,
        decreases size - out.len(),
    {
        let d = match diff(codes, &mut bits) {
            Ok(d) => d,
            Err(e) => return Err(e),
        };
        acc = acc.wrapping_add(d);
        out.push(acc as u8);
    }
    Ok(out)
}

/// `cols * rows * 3`, when it can be counted.
fn samples(cols: usize, rows: usize) -> (n: Option<usize>)
    ensures
        n matches Some(n) ==> n == cols * rows * 3,
{
    if cols > 0 && rows > usize::MAX / 3 / cols {
        return None;
    }
    proof {
        if cols > 0 {
            assert(cols * rows * 3 <= usize::MAX) by (nonlinear_arith)
                requires cols > 0, rows <= usize::MAX / 3 / cols;
        } else {
            assert(cols * rows * 3 == 0) by (nonlinear_arith) requires cols == 0;
        }
    }
    Some(cols * rows * 3)
}

/// The older layers' uncoded rows (`simple_decode`): from byte 2048 of `b`, a row every
/// `stride` bytes, each pixel a 32-bit word of three 10-bit codes, the first colour lowest,
/// each code mapped through the 16-bit table at the start of `b` to a difference. Three sums
/// a pixel accumulate from 0 along the row, wrapping as 16-bit integers.
pub fn simple_rows(b: &[u8], cols: usize, rows: usize, stride: usize) -> (r: Result<
    Vec<i16>,
    Fault,
>) {
    let n = match samples(cols, rows) {
        Some(n) => n,
        None => return Err(Fault::Size),
    };
    let mut sums: Vec<i16> = Vec::with_capacity(n);
    let mut base: usize = 2048;
    let mut row: usize = 0;
    while row < rows
        invariant
            sums.len() == row * cols * 3,
            row <= rows,
            n == cols * rows * 3,
        decreases rows - row,
    {
        let mut c = [0i16; 3];
        let mut p: usize = 0;
        let mut col: usize = 0;
        while col < cols
            invariant
                sums.len() == row * cols * 3 + col * 3,
                row < rows,
                col <= cols,
                n == cols * rows * 3,
            decreases cols - col,
        {
            if base > b.len() || b.len() - base < 4 || p > b.len() - base - 4 {
                return Err(Fault::Bad);
            }
            let at = base + p;
            let word = b[at] as u32 | (b[at + 1] as u32) << 8u32 | (b[at + 2] as u32) << 16u32
                | (b[at + 3] as u32) << 24u32;
            let mut colour: usize = 0;
            while colour < 3
                invariant
                    sums.len() == row * cols * 3 + col * 3 + colour,
                    colour <= 3,
                    row < rows,
                    col < cols,
                    n == cols * rows * 3,
                decreases 3 - colour,
            {
                let code = (word >> (10 * colour as u32)) & 0x3ff;
                proof {
                    assert(code <= 0x3ff) by (bit_vector)
                        requires code == (word >> (10 * colour as u32)) & 0x3ff;
                }
                let m = 2 * code as usize;
                if b.len() < 2 || m > b.len() - 2 {
                    return Err(Fault::Bad);
                }
                let d = (b[m] as u16 | (b[m + 1] as u16) << 8u16) as i16;
                c[colour] = c[colour].wrapping_add(d);
                proof {
                    assert(row * cols * 3 + col * 3 + colour < n) by (nonlinear_arith)
                        requires row < rows, col < cols, colour < 3, n == cols * rows * 3;
                }
                sums.push(c[colour]);
                colour += 1;
            }
            p += 4;
            col += 1;
            proof {
                assert(row * cols * 3 + (col - 1) * 3 + 3 == row * cols * 3 + col * 3)
                    by (nonlinear_arith);
            }
        }
        proof {
            assert(row * cols * 3 + cols * 3 == (row + 1) * cols * 3) by (nonlinear_arith);
        }
        base = if stride > usize::MAX - base { usize::MAX } else { base + stride };
        row += 1;
    }
    Ok(sums)
}

/// The older layers' coded rows (`x3f_load_huffman`): row `i` starts at the byte the `i`th
/// 32-bit word of `footer` gives in `data`, three codes a pixel accumulating from 0 along the
/// row, wrapping as 16-bit integers.
pub fn huffman_rows(data: &[u8], footer: &[u8], cols: usize, rows: usize, codes: &Codes)
    -> (r: Result<Vec<i16>, Fault>)
    requires
        codes.wf(),
{
    let n = match samples(cols, rows) {
        Some(n) => n,
        None => return Err(Fault::Size),
    };
    let mut sums: Vec<i16> = Vec::with_capacity(n);
    let mut q: usize = 0;
    let mut row: usize = 0;
    while row < rows
        invariant
            codes.wf(),
            q <= footer.len(),
        decreases rows - row,
    {
        if footer.len() - q < 4 {
            return Err(Fault::Bad);
        }
        let offset = footer[q] as u32 | (footer[q + 1] as u32) << 8u32 | (footer[q + 2] as u32)
            << 16u32 | (footer[q + 3] as u32) << 24u32;
        q += 4;
        let mut bits = match Bits::starting(data, offset as usize) {
            Some(b) => b,
            None => return Err(Fault::Bad),
        };
        let mut c = [0i16; 3];
        let mut col: usize = 0;
        while col < cols
            invariant
                codes.wf(),
                bits.wf(),
            decreases cols - col,
        {
            let mut colour: usize = 0;
            while colour < 3
                invariant
                    codes.wf(),
                    bits.wf(),
                    colour <= 3,
                decreases 3 - colour,
            {
                let v = match codes.get(&mut bits) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                c[colour] = c[colour].wrapping_add(v as i16);
                sums.push(c[colour]);
                colour += 1;
            }
            col += 1;
        }
        row += 1;
    }
    Ok(sums)
}

} // verus!
