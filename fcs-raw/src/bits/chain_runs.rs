//! Runs of a Huffman-coded stream of differences, for [`crate::bits::chains`] to decode the pieces
//! of one stream on every core, checked by tools/verus: whatever bit a run starts from, and
//! whatever its bytes hold, it reads inside its data and ends.
//!
//! A run may start at a guess rather than at a code. It then reads nonsense, but where its
//! codes happen to end is soon where the true ones do, and from there on the two agree. So a
//! run notes where its first codes began, and [`join`] walks the true chain to one of them.

// Verus takes neither range patterns, `Option::map` nor `?`; it reads plain comparisons and
// matches.
#![allow(
    clippy::manual_range_contains,
    clippy::manual_map,
    clippy::question_mark
)]

use crate::bits::huffman::Huffman;
use crate::bits::msb::{Bits, difference, eight, extend};
use vstd::prelude::*;

verus! {

/// How a stream codes its differences: in units, each a fixed number of them, that can be
/// read knowing only where they start.
pub trait Codes {
    /// The tables are whole.
    spec fn wf(&self) -> bool;

    /// Differences to a unit.
    fn size(&self) -> (n: usize)
        requires
            self.wf(),
        ensures
            n >= 1,
    ;

    /// Append the next unit's differences to `out`; false when it holds a code the table
    /// lacks or a difference that 16 bits do not hold. A code that can say such a one may put
    /// its place in `out` and its value in `wide` instead, and -32768 in `out`.
    fn unit(&self, bits: &mut Bits, out: &mut Vec<u16>, wide: &mut Vec<(usize, i32)>) -> (ok: bool)
        requires
            self.wf(),
            old(bits).wf(),
        ensures
            final(bits).wf(),
            final(bits).data == old(bits).data,
            final(out).len() >= old(out).len(),
            ok ==> final(out).len() > old(out).len(),
    ;

    /// As [`Codes::unit`], up to `n` differences of whole units, or one unit if that is more.
    fn units(&self, bits: &mut Bits, n: usize, out: &mut Vec<u16>, wide: &mut Vec<(usize, i32)>) -> (ok: bool)
        requires
            self.wf(),
            old(bits).wf(),
        ensures
            final(bits).wf(),
            final(bits).data == old(bits).data,
            final(out).len() >= old(out).len(),
            ok ==> final(out).len() > old(out).len(),
    ;
}

/// Lossless JPEG's differences, or codes much like them: each a Huffman code for how many bits
/// follow it, and those bits. `steps` are the tables they come from in turn, as
/// [`crate::bits::msb::steps`] makes them, and `far` reads those that have no entry there.
pub struct Steps<'a> {
    pub steps: Vec<&'a Vec<u16>>,
    pub far: Far<'a>,
}

/// How a code without an entry in its table of steps is read.
pub enum Far<'a> {
    /// A lossless JPEG's, from the table of each component; `true` when DNG 1.0's 16 bits follow
    /// the 32768 difference.
    Jpeg(Vec<&'a Huffman>, bool),
    /// Nikon's, whose symbols also say how many low bits were dropped.
    Nikon(&'a Huffman),
    /// Pentax's: per 12 bits a code's length and category.
    Pentax(&'a Vec<(u8, u8)>),
    /// Panasonic's format 8: per 16 bits a code's length and category.
    Panasonic(&'a Vec<(u32, u32)>),
}

/// The most bits a table's entry takes: 12 of code, 15 after it.
const STEP: u32 = 27;

impl<'a> Steps<'a> {
    /// A lossless JPEG's pixels, one difference from each of `tables` in turn.
    pub fn jpeg(tables: &[&'a Huffman], extra: bool) -> (s: Self)
        requires
            tables.len() >= 1,
            forall|i: int| 0 <= i < tables.len() ==> (#[trigger] tables[i]).wf(),
        ensures
            s.wf(),
            s.steps.len() == tables.len(),
    {
        let mut steps: Vec<&'a Vec<u16>> = Vec::new();
        let mut kept: Vec<&'a Huffman> = Vec::new();
        while steps.len() < tables.len()
            invariant
                steps.len() <= tables.len(),
                kept.len() == steps.len(),
                forall|i: int| 0 <= i < tables.len() ==> (#[trigger] tables[i]).wf(),
                forall|i: int| 0 <= i < kept.len() ==> (#[trigger] kept[i]).wf(),
                forall|i: int| 0 <= i < steps.len() ==> crate::bits::msb::steps_ok((#[trigger] steps[i])@),
            decreases tables.len() - steps.len(),
        {
            let table = tables[steps.len()];
            steps.push(table.steps());
            kept.push(table);
        }
        Steps { steps, far: Far::Jpeg(kept, extra) }
    }

    /// The next difference, from table `c`, read a step at a time: the last of a stream, and
    /// those without an entry. `None` for a bad one. Taken and given by value, that the
    /// caller's reader may stay in registers, and given with bits for one more entry.
    #[inline(never)]
    fn next<'b>(&self, c: usize, bits: Bits<'b>) -> (r: (Bits<'b>, Option<i32>))
        requires
            self.wf(),
            c < self.steps.len(),
            bits.wf(),
        ensures
            r.0.wf(),
            r.0.data == bits.data,
            r.0.count >= STEP,
    {
        let mut bits = bits;
        let mut d = bits.difference(self.steps[c]);
        if d.is_none() {
            d = self.far(c, &mut bits);
        }
        if bits.count < STEP {
            bits.fill();
        }
        (bits, d)
    }

    /// The next difference, from table `c`, whose code has no entry; `None` for a bad one.
    fn far(&self, c: usize, bits: &mut Bits) -> (d: Option<i32>)
        requires
            self.wf(),
            c < self.steps.len(),
            old(bits).wf(),
        ensures
            final(bits).wf(),
            final(bits).data == old(bits).data,
    {
        let window = bits.peek16();
        match &self.far {
            Far::Jpeg(tables, extra) => {
                let (len, symbol) = match tables[c].decode_window(window) {
                    Some(found) => found,
                    None => return None,
                };
                bits.consume(len);
                if symbol == 16 {
                    if *extra {
                        bits.take(16);
                    }
                    return Some(32768);
                }
                if symbol > 16 {
                    return None;
                }
                difference(bits, symbol as u32, 0)
            },
            Far::Nikon(table) => {
                let (len, symbol) = match table.decode_window(window) {
                    Some(found) => found,
                    None => return None,
                };
                bits.consume(len);
                proof {
                    assert((symbol & 15) <= 15 && (symbol >> 4) <= 15) by (bit_vector);
                }
                match difference(bits, (symbol & 15) as u32, (symbol >> 4) as u32) {
                    Some(d) if -32768 <= d && d < 32768 => Some(d),
                    _ => None,
                }
            },
            Far::Pentax(codes) => {
                assert((window >> 4u16) < 4096) by (bit_vector);
                let (len, n) = codes[(window >> 4u16) as usize];
                if len == 0 {
                    return None;
                }
                bits.consume(len as u32);
                difference(bits, n as u32, 0)
            },
            Far::Panasonic(codes) => {
                let (len, n) = codes[window as usize];
                if len == 0 || n > 16 {
                    return None;
                }
                bits.consume(len);
                if n == 16 {
                    let v = bits.take(16) as u16 as i32;
                    return Some(if v < 0x8000 { v - 0xFFFF } else { v });
                }
                difference(bits, n, 0)
            },
        }
    }

    /// Fill `out` with the next differences modulo 2^16, the first from the first of the `n`
    /// tables. Those that 16 bits do not hold are -32768, and in `wide` with their places,
    /// counted from `base`. How many there are, all but when the next is bad.
    ///
    /// Of each code only its length decides where the next begins, so that is all one code
    /// waits on the last for; what its bits come to is worked out alongside.
    #[inline(always)]
    fn fill<'b>(
        &self,
        n: usize,
        bits: Bits<'b>,
        out: &mut [u16],
        base: usize,
        wide: &mut Vec<(usize, i32)>,
    ) -> (r: (Bits<'b>, usize))
        requires
            self.wf(),
            n == self.steps.len(),
            bits.wf(),
            base + old(out).len() <= usize::MAX,
        ensures
            r.0.wf(),
            r.0.data == bits.data,
            final(out).len() == old(out).len(),
            r.1 <= old(out).len(),
    {
        let data = bits.data;
        let mut buf = bits.buf;
        let mut have = bits.count;
        let mut at = bits.pos;
        let mut c: usize = 0;
        let mut k: usize = 0;
        let pairs = out.len() / 2 * 2;
        // The first two tables, for the most streams have, stay in registers.
        let first: &[u16] = self.steps[0].as_slice();
        let second: &[u16] = self.steps[if n == 1 { 0 } else { 1 }].as_slice();
        while k < pairs && at + 8 <= data.len()
            invariant
                self.wf(),
                n == self.steps.len(),
                c < n,
                data == bits.data,
                data.len() <= usize::MAX / 2,
                at <= data.len() + 9,
                have <= 64,
                k <= out.len(),
                out.len() == old(out).len(),
                pairs == out.len() / 2 * 2,
                first@ == self.steps[0]@,
                n > 1 ==> second@ == self.steps[1]@,
                k % 2 == 0,
                base + out.len() <= usize::MAX,
            decreases pairs - k,
        {
            if have < 2 * STEP {
                buf |= eight(data, at) >> (have as u64);
                let more = (63 - have) / 8;
                at += more as usize;
                have += 8 * more;
            }
            let ghost start = k;
            let mut left: u32 = 2;
            while left > 0
                invariant
                    self.wf(),
                    n == self.steps.len(),
                    c < n,
                    data == bits.data,
                    data.len() <= usize::MAX / 2,
                    at <= data.len() + 9,
                    left * STEP <= have <= 64,
                    first@ == self.steps[0]@,
                    n > 1 ==> second@ == self.steps[1]@,
                    left <= 2,
                    k == start + 2 - left,
                    start + 1 < out.len(),
                    out.len() == old(out).len(),
                    base + out.len() <= usize::MAX,
                decreases left,
            {
                left -= 1;
                assert((buf >> 52u64) < 4096) by (bit_vector);
                let table: &[u16] = if c == 0 {
                    first
                } else if c == 1 {
                    second
                } else {
                    self.steps[c].as_slice()
                };
                assert(crate::bits::msb::steps_ok(table@));
                let e = table[(buf >> 52u64) as usize];
                if e != 0 {
                    out[k] = extend(buf << ((e / 1024) as u64), ((e / 64) % 16) as u32) as u16;
                    buf <<= (e % 64) as u64;
                    have -= (e % 64) as u32;
                } else {
                    let (after, d) = self.next(c, Bits { data, pos: at, buf, count: have });
                    buf = after.buf;
                    have = after.count;
                    at = after.pos;
                    match d {
                        Some(d) => out[k] = narrow(d, base + k, wide),
                        None => return (after, k),
                    }
                }
                c = if c + 1 == n { 0 } else { c + 1 };
                k += 1;
            }
        }
        let mut end = Bits { data, pos: at, buf, count: have };
        while k < out.len()
            invariant
                self.wf(),
                n == self.steps.len(),
                c < n,
                end.wf(),
                end.data == bits.data,
                k <= out.len(),
                out.len() == old(out).len(),
                base + out.len() <= usize::MAX,
            decreases out.len() - k,
        {
            let (after, d) = self.next(c, end);
            end = after;
            match d {
                Some(d) => out[k] = narrow(d, base + k, wide),
                None => return (end, k),
            }
            c = if c + 1 == n { 0 } else { c + 1 };
            k += 1;
        }
        (end, k)
    }

    /// [`Steps::fill`] whatever the number of tables; false when it came to a bad code.
    pub fn read(&self, bits: &mut Bits, out: &mut [u16], base: usize, wide: &mut Vec<(usize, i32)>) -> (r:
        usize)
        requires
            self.wf(),
            old(bits).wf(),
            base + old(out).len() <= usize::MAX,
        ensures
            final(bits).wf(),
            final(bits).data == old(bits).data,
            final(out).len() == old(out).len(),
            r <= old(out).len(),
    {
        // Compiled apart for one table and for two, which most streams have.
        let (after, k) = match self.steps.len() {
            1 => self.fill(1, *bits, out, base, wide),
            2 => self.fill(2, *bits, out, base, wide),
            n => self.fill(n, *bits, out, base, wide),
        };
        *bits = after;
        k
    }
}

/// `d` in 16 bits, or -32768 and `d` itself in `wide`, at `place`, when they do not hold it.
fn narrow(d: i32, place: usize, wide: &mut Vec<(usize, i32)>) -> u16 {
    if d <= -32768 || d >= 32768 {
        wide.push((place, d));
        return 0x8000;
    }
    d as u16
}

impl<'a> Codes for Steps<'a> {
    open spec fn wf(&self) -> bool {
        &&& self.steps.len() >= 1
        &&& forall|i: int| 0 <= i < self.steps.len() ==> crate::bits::msb::steps_ok((#[trigger] self.steps[i])@)
        &&& match &self.far {
            Far::Jpeg(tables, _) => {
                &&& tables.len() == self.steps.len()
                &&& forall|i: int| 0 <= i < tables.len() ==> (#[trigger] tables[i]).wf()
            },
            Far::Nikon(table) => table.wf(),
            Far::Pentax(codes) => {
                &&& codes.len() == 4096
                &&& forall|i: int| 0 <= i < 4096 ==> (#[trigger] codes[i]).0 <= 12
                    && codes[i].1 <= 15
            },
            Far::Panasonic(codes) => {
                &&& codes.len() == 65536
                &&& forall|i: int| 0 <= i < 65536 ==> (#[trigger] codes[i]).0 <= 16
            },
        }
    }

    fn size(&self) -> (n: usize) {
        self.steps.len()
    }

    fn unit(&self, bits: &mut Bits, out: &mut Vec<u16>, wide: &mut Vec<(usize, i32)>) -> (ok: bool) {
        self.units(bits, 0, out, wide)
    }

    fn units(&self, bits: &mut Bits, n: usize, out: &mut Vec<u16>, wide: &mut Vec<(usize, i32)>) -> (ok: bool) {
        let one = self.steps.len();
        let n = if n < one { one } else { n - n % one };
        let from = out.len();
        if from > usize::MAX - n {
            return false;
        }
        out.resize(from + n, 0);
        let all: &mut [u16] = out.as_mut_slice();
        let read = self.read(bits, &mut all[from..], from, wide);
        out.truncate(from + read);
        read == n
    }
}

/// Hasselblad's pairs: two lengths, then two differences of so many bits, kept modulo 2^16.
pub struct Pairs<'a> {
    pub table: &'a Huffman,
}

impl<'a> Codes for Pairs<'a> {
    open spec fn wf(&self) -> bool {
        self.table.wf()
    }

    fn size(&self) -> (n: usize) {
        2
    }

    #[inline]
    fn unit(&self, bits: &mut Bits, out: &mut Vec<u16>, _wide: &mut Vec<(usize, i32)>) -> (ok: bool) {
        let mut n: [u32; 2] = [0, 0];
        let mut k: usize = 0;
        while k < 2
            invariant
                self.wf(),
                bits.wf(),
                bits.data == old(bits).data,
                out.len() == old(out).len(),
                n[0] <= 16,
                n[1] <= 16,
            decreases 2 - k,
        {
            let window = bits.peek16();
            match self.table.decode_window(window) {
                Some((len, symbol)) => {
                    bits.consume(len);
                    n[k] = if symbol < 16 { symbol as u32 } else { 16 };
                },
                None => return false,
            }
            k += 1;
        }
        let a = modulo(bits, n[0]);
        out.push(a);
        let b = modulo(bits, n[1]);
        out.push(b);
        true
    }

    fn units(&self, bits: &mut Bits, _n: usize, out: &mut Vec<u16>, wide: &mut Vec<(usize, i32)>) -> (ok: bool) {
        self.unit(bits, out, wide)
    }
}

/// A difference of `n` bits, modulo 2^16. Of sixteen, all ones is -32768.
#[inline]
fn modulo(bits: &mut Bits, n: u32) -> (d: u16)
    requires
        old(bits).wf(),
        n <= 16,
    ensures
        final(bits).wf(),
        final(bits).data == old(bits).data,
{
    if n == 16 {
        let v = bits.take(16) as u16;
        return if v == 0xFFFF {
            0x8000
        } else if v < 0x8000 {
            v + 1
        } else {
            v
        };
    }
    match difference(bits, n, 0) {
        Some(d) => d as u16,
        None => 0,
    }
}

/// A baseline JPEG's scan, for where its MCUs begin: per block of one the tables of its DC and
/// AC codes. Only the DC differences are kept.
pub struct Scan<'a> {
    pub blocks: Vec<(&'a Huffman, &'a Huffman)>,
}

/// A block's DC difference; `None` for a code no 8-bit JPEG has.
#[inline]
pub fn dc(bits: &mut Bits, table: &Huffman) -> (d: Option<i32>)
    requires
        old(bits).wf(),
        table.wf(),
    ensures
        final(bits).wf(),
        final(bits).data == old(bits).data,
        d matches Some(d) ==> -65536 < d < 65536,
{
    let window = bits.peek16();
    match table.decode_window(window) {
        Some((len, n)) if n <= 11 => {
            bits.consume(len);
            difference(bits, n as u32, 0)
        },
        _ => None,
    }
}

/// Pass over a block's AC codes; false when one is bad or they run past the block.
#[inline]
pub fn ac(bits: &mut Bits, table: &Huffman) -> (ok: bool)
    requires
        old(bits).wf(),
        table.wf(),
    ensures
        final(bits).wf(),
        final(bits).data == old(bits).data,
{
    let mut k: u32 = 1;
    while k < 64
        invariant
            bits.wf(),
            bits.data == old(bits).data,
            table.wf(),
            k <= 80,
        decreases 80 - k,
    {
        let window = bits.peek16();
        let (len, symbol) = match table.decode_window(window) {
            Some(found) => found,
            None => return false,
        };
        bits.consume(len);
        let (zeros, n) = ((symbol >> 4) as u32, (symbol & 15) as u32);
        proof {
            assert((symbol & 15) <= 15 && (symbol >> 4) <= 15) by (bit_vector);
        }
        if n == 0 && zeros != 15 {
            // The rest of the block is zeros.
            return zeros == 0;
        }
        bits.take(n);
        k += zeros + 1;
    }
    k == 64
}

impl<'a> Codes for Scan<'a> {
    open spec fn wf(&self) -> bool {
        &&& self.blocks.len() >= 1
        &&& forall|i: int| 0 <= i < self.blocks.len() ==> (#[trigger] self.blocks[i]).0.wf()
            && self.blocks[i].1.wf()
    }

    fn size(&self) -> (n: usize) {
        self.blocks.len()
    }

    #[inline]
    fn unit(&self, bits: &mut Bits, out: &mut Vec<u16>, _wide: &mut Vec<(usize, i32)>) -> (ok: bool) {
        let mut b: usize = 0;
        while b < self.blocks.len()
            invariant
                self.wf(),
                bits.wf(),
                bits.data == old(bits).data,
                out.len() == old(out).len() + b,
            decreases self.blocks.len() - b,
        {
            let (dc_table, ac_table) = self.blocks[b];
            match dc(bits, dc_table) {
                Some(d) if -32768 <= d && d < 32768 => out.push(d as u16),
                _ => return false,
            }
            if !ac(bits, ac_table) {
                return false;
            }
            b += 1;
        }
        true
    }

    fn units(&self, bits: &mut Bits, _n: usize, out: &mut Vec<u16>, wide: &mut Vec<(usize, i32)>) -> (ok: bool) {
        self.unit(bits, out, wide)
    }
}

/// Differences still to read.
spec fn left(limit: usize, read: usize) -> int {
    if read < limit { limit - read } else { 0 }
}

/// Differences to read at once, far from the end of a run.
const BLOCK: usize = 512;

/// What one run read.
pub struct Run {
    pub diffs: Vec<u16>,
    /// The places among them, and values, of those that 16 bits do not hold.
    pub wide: Vec<(usize, i32)>,
    /// The bits its first units began at.
    pub marks: Vec<usize>,
    /// The bit after its last whole unit.
    pub end: usize,
    /// Whether every unit it came to was sound.
    pub sound: bool,
}

/// The bit `bits` has come to in its data.
#[inline]
pub fn at(bits: &Bits) -> (bit: usize)
    requires
        bits.wf(),
        bits.data.len() <= usize::MAX / 16,
{
    (bits.pos * 8).saturating_sub(bits.count as usize)
}

/// A reader of `data` from bit `from` on; past its end every bit is a zero alike.
pub fn reader(data: &[u8], from: usize) -> (bits: Bits<'_>)
    requires
        data.len() <= usize::MAX / 16,
    ensures
        bits.wf(),
        bits.data.len() <= usize::MAX / 16,
{
    let mut bits = Bits::new(data);
    bits.pos = if from / 8 <= data.len() { from / 8 } else { data.len() };
    bits.take((from % 8) as u32);
    bits
}

/// Read units from bit `from` of `data` until one begins at bit `to` or after, or `limit`
/// differences are read, noting where the first `marks` of them began. The differences are put
/// in `room`, which is empty.
pub fn run<C: Codes>(
    codes: &C,
    data: &[u8],
    from: usize,
    to: usize,
    limit: usize,
    marks: usize,
    room: Vec<u16>,
) -> (r: Run)
    requires
        codes.wf(),
        data.len() <= usize::MAX / 16,
{
    let mut bits = reader(data, from);
    let mut diffs = room;
    let mut wide: Vec<(usize, i32)> = Vec::new();
    let mut noted: Vec<usize> = Vec::with_capacity(if marks < 2048 { marks } else { 2048 });
    let mut end = from;
    let mut sound = true;
    while noted.len() < marks && diffs.len() < limit && sound && end < to
        invariant
            codes.wf(),
            bits.wf(),
            bits.data.len() <= usize::MAX / 16,
        decreases left(limit, diffs.len()), sound as int,
    {
        noted.push(end);
        sound = codes.unit(&mut bits, &mut diffs, &mut wide);
        if sound {
            end = at(&bits);
        }
    }
    // While the bytes taken in end before `to`, so do the bits read out of them. No difference
    // takes more than four bytes.
    let whole = to / 8;
    while diffs.len() < limit && limit - diffs.len() >= BLOCK && sound && bits.pos < whole && whole
        - bits.pos > 4 * BLOCK
        invariant
            codes.wf(),
            bits.wf(),
            bits.data.len() <= usize::MAX / 16,
        decreases left(limit, diffs.len()), sound as int,
    {
        sound = codes.units(&mut bits, BLOCK, &mut diffs, &mut wide);
    }
    while diffs.len() < limit && sound && bits.pos < whole
        invariant
            codes.wf(),
            bits.wf(),
            bits.data.len() <= usize::MAX / 16,
        decreases left(limit, diffs.len()), sound as int,
    {
        sound = codes.unit(&mut bits, &mut diffs, &mut wide);
    }
    if sound {
        end = at(&bits);
    }
    while diffs.len() < limit && sound && end < to
        invariant
            codes.wf(),
            bits.wf(),
            bits.data.len() <= usize::MAX / 16,
        decreases left(limit, diffs.len()), sound as int,
    {
        sound = codes.unit(&mut bits, &mut diffs, &mut wide);
        if sound {
            end = at(&bits);
        }
    }
    Run { diffs, wide, marks: noted, end, sound }
}

/// Read the true chain from bit `from` until a unit of it begins at one of `marks`: what
/// comes before that, and which mark. `None` when the chain passes them all, comes to a
/// bad unit or reads `limit` differences first.
pub fn join<C: Codes>(codes: &C, data: &[u8], from: usize, marks: &[usize], limit: usize) -> (r:
    Option<(Run, usize)>)
    requires
        codes.wf(),
        data.len() <= usize::MAX / 16,
    ensures
        r matches Some((_, m)) ==> m < marks.len(),
{
    let mut bits = reader(data, from);
    let mut diffs: Vec<u16> = Vec::new();
    let mut wide: Vec<(usize, i32)> = Vec::new();
    let mut noted: Vec<usize> = Vec::new();
    let mut here = from;
    let mut m: usize = 0;
    while diffs.len() < limit
        invariant
            codes.wf(),
            bits.wf(),
            bits.data.len() <= usize::MAX / 16,
            m <= marks.len(),
        decreases left(limit, diffs.len()),
    {
        while m < marks.len() && marks[m] < here
            invariant
                m <= marks.len(),
            decreases marks.len() - m,
        {
            m += 1;
        }
        if m == marks.len() {
            return None;
        }
        if marks[m] == here {
            return Some((Run { diffs, wide, marks: noted, end: here, sound: true }, m));
        }
        if !codes.unit(&mut bits, &mut diffs, &mut wide) {
            return None;
        }
        noted.push(here);
        here = at(&bits);
    }
    None
}

}
