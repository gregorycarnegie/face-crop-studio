// Ported from craft-libs (<https://github.com/storytold/craft-libs>, crates/raw/src/rafc.rs at
// a72d6f398c5857551f483750cafea9fe45b44de8), under its MIT licence (it is MIT OR Apache-2.0);
// the licence text is in camera/fuji/rafc.rs. Modified for fcs-raw (2026): restated for tools/verus over
// flat buffers.
//! Fujifilm compressed RAF's entropy coder and stripe loop, checked by tools/verus: the bit
//! reader never leaves its stripe, every context indexes its state table, every sample read
//! or written lies in the colour-vector buffer or the output, and nothing overflows.
// Verus takes neither range patterns nor `?`; it reads plain comparisons and matches.
#![allow(
    clippy::manual_div_ceil,
    clippy::vec_init_then_push,
    clippy::manual_range_contains,
    clippy::question_mark,
    clippy::too_many_arguments,
    clippy::manual_clamp,
    clippy::manual_is_multiple_of
)]

// Lemmas the proofs call; normal builds erase the proofs.
use crate::bits::msb::eight;
#[allow(unused_imports)]
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Stripe width in sensor columns.
pub const BLOCK: usize = 768;

/// The X-Trans colour (0 red, 1 green, 2 blue) at each row and column of its 6x6 tile.
pub const XTRANS: [[usize; 6]; 6] = [
    [1, 1, 0, 1, 1, 2],
    [1, 1, 2, 1, 1, 0],
    [2, 0, 1, 0, 2, 1],
    [1, 1, 2, 1, 1, 0],
    [1, 1, 0, 1, 1, 2],
    [0, 2, 1, 2, 0, 1],
];

/// Which of positions 0 to 3 of each line of an X-Trans pair hold samples, a bit each.
pub const MASKS: [[u8; 2]; 6] = [[10, 15], [15, 10], [14, 10], [15, 11], [11, 15], [10, 14]];

/// Why a stripe could not be decoded.
#[derive(Debug, PartialEq, Eq)]
pub enum Fault {
    /// The entropy stream ends early.
    Short,
    /// A unary prefix longer than its escape.
    Escape,
    /// A residual outside the sample range.
    Range,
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

/// `|v|`, for every `v`.
#[inline(always)]
fn magnitude(v: i32) -> (a: u32)
    ensures
        a as int == if v < 0 { -(v as int) } else { v as int },
{
    if v < 0 { (0 - v as i64) as u32 } else { v as u32 }
}

/// The most bytes a stripe is read to, so that its bits count in a `usize`.
pub const MOST: usize = 0x0fff_ffff;

/// Zeros that come before any escape, and with 27 low bits still fit the reader's word.
pub const SHORT: u32 = 28;

/// MSB-first bits, the stream's own end the only limit.
#[derive(Clone, Copy)]
pub struct Bits<'a> {
    /// The stripe's bytes.
    pub src: &'a [u8],
    /// The next bit.
    pub at: usize,
}

impl<'a> Bits<'a> {
    /// The position stays in the stripe, whose bits can be counted.
    pub open spec fn wf(&self) -> bool {
        &&& self.src.len() <= MOST
        &&& self.at <= self.src.len() * 8
    }

    /// A reader at the start of `src`.
    pub fn new(src: &'a [u8]) -> (b: Self)
        ensures
            b.wf(),
    {
        Bits { src: if src.len() > MOST { &src[0..MOST] } else { src }, at: 0 }
    }

    /// The next bits from the top, at least 57 of them or all that are left, zeros after.
    fn ahead(&self) -> (w: u64)
        requires
            self.wf(),
    {
        let first = self.at / 8;
        let mut w: u64 = 0;
        let mut i: usize = 0;
        while i < 8
            invariant
                self.wf(),
                first <= self.src.len(),
            decreases 8 - i,
        {
            w = w << 8u64 | if first + i < self.src.len() { self.src[first + i] as u64 } else { 0 };
            i += 1;
        }
        w << ((self.at % 8) as u64)
    }

    /// The next `n` bits as a number.
    pub fn get(&mut self, n: u32) -> (r: Result<u32, Fault>)
        requires
            old(self).wf(),
            n <= 32,
        ensures
            final(self).wf(),
            final(self).src == old(self).src,
            r matches Ok(v) ==> n < 32 ==> v < 1u32 << n,
    {
        if self.src.len() * 8 - self.at < n as usize {
            return Err(Fault::Short);
        }
        let ahead = self.ahead();
        self.at += n as usize;
        let sh = (63 - n) as u64;
        proof {
            assert(n < 32 ==> ((ahead >> 1u64) >> sh) < (1u32 << n)) by (bit_vector)
                requires sh == (63 - n) as u64, n <= 32;
        }
        Ok(((ahead >> 1u64) >> sh) as u32)
    }

    /// Reads the unary prefix: the zeros before the next one bit, which is consumed. Errors
    /// exactly where reading bit by bit would: more than `limit` zeros, or a stream that ends
    /// first.
    pub fn zeros(&mut self, limit: u32) -> (r: Result<u32, Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).src == old(self).src,
            r matches Ok(z) ==> z <= limit,
    {
        let mut zeros: u32 = 0;
        loop
            invariant
                self.wf(),
                self.src == old(self).src,
                zeros <= limit,
            decreases self.src.len() * 8 - self.at,
        {
            let left = self.src.len() * 8 - self.at;
            if left == 0 {
                return Err(Fault::Short);
            }
            let known: u32 = if left < 57 { left as u32 } else { 57 };
            let lead = self.ahead().leading_zeros();
            let run = if lead < known { lead } else { known };
            if run > limit - zeros {
                return Err(Fault::Escape);
            }
            zeros += run;
            if run < known {
                self.at += run as usize + 1;
                return Ok(zeros);
            }
            self.at += run as usize;
        }
    }

    /// One residual's code: a unary prefix, then `k` low bits, or past `limit` zeros an escaped
    /// `bits`-bit code. `u32::MAX`, which no sample range allows, where there is none.
    #[inline(always)]
    pub fn code(&mut self, k: u32, bits: u32, limit: u32) -> (code: u32)
        requires
            old(self).wf(),
            k <= 27,
            bits <= 31,
            SHORT <= limit <= 63,
        ensures
            final(self).wf(),
            final(self).src == old(self).src,
    {
        let first = self.at / 8;
        if first + 8 <= self.src.len() {
            // 57 bits hold any short prefix and its low bits.
            let ahead = eight(self.src, first) << ((self.at % 8) as u64);
            let zeros = ahead.leading_zeros();
            if zeros < SHORT {
                let n = zeros + k;
                self.at += n as usize + 1;
                // The one that ends the prefix, and below it the low bits.
                let low = (ahead >> ((63 - n) as u64)) as u32;
                return (zeros << k) | (low ^ (1u32 << k));
            }
        }
        let (code, after) = self.far(k, bits, limit);
        *self = after;
        code
    }

    /// [`Self::code`] where it is long or near the end, and the reader after it: by
    /// value, so that the usual reader stays in registers.
    #[inline(never)]
    fn far(self, k: u32, bits: u32, limit: u32) -> (r: (u32, Self))
        requires
            self.wf(),
            k <= 31,
            bits <= 31,
            limit <= 63,
        ensures
            r.1.wf(),
            r.1.src == self.src,
    {
        let mut reader = self;
        let code = match reader.zeros(limit) {
            Ok(zeros) => if zeros == limit {
                match reader.get(bits) {
                    Ok(v) => {
                        proof {
                            assert((1u32 << bits) <= 0x8000_0000u32) by (bit_vector)
                                requires bits <= 31;
                        }
                        v + 1
                    },
                    Err(_) => u32::MAX,
                }
            } else {
                match reader.get(k) {
                    Ok(low) => (zeros << k) | low,
                    Err(_) => u32::MAX,
                }
            },
            Err(_) => u32::MAX,
        };
        (code, reader)
    }
}

/// An adaptive Golomb parameter's running sum and count.
#[derive(Clone, Copy)]
pub struct State {
    /// The sum of the recent residuals' magnitudes.
    pub sum: u32,
    /// How many residuals the sum holds (it halves at 64).
    pub count: u32,
    /// The Golomb parameter those two give, kept so that no residual waits for it.
    pub k: u32,
}

impl State {
    /// The count stays in 1..=64 and the sum below what that many residuals can add.
    pub open spec fn wf(&self) -> bool {
        &&& 1 <= self.count <= 64
        &&& self.sum <= self.count * 65536 + 65536
        &&& self.k <= 27
    }

    /// The state of `count` residuals that sum to `sum`.
    #[inline(always)]
    fn of(sum: u32, count: u32) -> (s: Self)
        requires
            1 <= count <= 64,
            sum <= count * 65536 + 65536,
        ensures
            s.wf(),
    {
        State { sum, count, k: Self::parameter(sum, count) }
    }

    /// The smallest `k` with `count << k >= sum`. `count << k0` has the bit length of `sum`
    /// (for `k0` the bit-length difference), so it is at most one step short.
    #[inline(always)]
    fn parameter(sum: u32, count: u32) -> (k: u32)
        requires
            1 <= count <= 64,
            sum <= count * 65536 + 65536,
        ensures
            k <= 27,
    {
        // Never shorter than the count, so that the difference is no less than none.
        let long = sum | count;
        let (a, b) = (count.leading_zeros(), long.leading_zeros());
        proof {
            vstd::std_specs::bits::axiom_u32_leading_zeros(count);
            vstd::std_specs::bits::axiom_u32_leading_zeros(long);
            assert(long < 0x100_0000u32) by (bit_vector)
                requires long == sum | count, sum < 0x100_0000u32, count <= 64;
            if b < 8 {
                let s = sub(31u32, b);
                assert((long >> s) & 1u32 != 0u32);
                assert(long >= 0x100_0000u32) by (bit_vector)
                    requires (long >> s) & 1u32 != 0u32, 24u32 <= s < 32u32;
            }
            let s = sub(31u32, a);
            assert((count >> s) & 1u32 != 0u32);
            assert((long >> s) & 1u32 != 0u32) by (bit_vector)
                requires (count >> s) & 1u32 != 0u32, long == sum | count;
        }
        let k = a - b;
        k + if (count << k) < sum { 1u32 } else { 0u32 }
    }

    /// The state with one more residual taken in, `size` from zero.
    #[inline(always)]
    pub fn updated(self, size: u32) -> (s: Self)
        requires
            self.wf(),
            size <= 32769,
        ensures
            s.wf(),
    {
        let sum = self.sum + size;
        if self.count == 64 {
            Self::of(sum / 2, 33)
        } else {
            Self::of(sum, self.count + 1)
        }
    }
}

/// The starting state for samples of at most `max` at quantizer `near`.
pub fn seed(max: u32, near: u32) -> (s: State)
    requires
        max <= 65535,
        near <= 255,
    ensures
        s.wf(),
{
    let range = (max + 2 * near) / (2 * near + 1) + 1;
    let sum = (range + 32) / 64;
    State::of(if sum > 2 { sum } else { 2 }, 1)
}

/// Which of the five buckets around `near` and the thresholds `t` a gradient falls in, signed.
#[inline(always)]
fn quant(v: i32, near: u32, t: &[u32; 3]) -> (q: i32)
    ensures
        -4 <= q <= 4,
{
    let a = magnitude(v);
    // Counted: which bucket it is cannot be foretold.
    let bucket: i32 = if a > near { 1i32 } else { 0 } + if a >= t[0] { 1i32 } else { 0 } + if a >= t[1] {
        1i32
    } else {
        0
    } + if a >= t[2] { 1i32 } else { 0 };
    if v < 0 { -bucket } else { bucket }
}

/// An even column's prediction from its neighbours north-west, north, north-east and two up.
#[inline(always)]
pub fn even_prediction(nw: i32, n: i32, ne: i32, nn: i32) -> (p: i32)
    requires
        0 <= nw <= 65535,
        0 <= n <= 65535,
        0 <= ne <= 65535,
        0 <= nn <= 65535,
    ensures
        0 <= p <= 65535,
        p <= nw || p <= n || p <= ne || p <= nn,
{
    let a = if nw > n { nw - n } else { n - nw };
    let b = if ne > n { ne - n } else { n - ne };
    let c = if nn > n { nn - n } else { n - nn };
    // The two nearest `n`, two up giving way first; chosen without a branch, as none foretells it.
    let (bc, ac) = (if b > c { b } else { c }, if a > c { a } else { c });
    let far = if b > ac { ne } else { nn };
    let far = if a > bc { nw } else { far };
    let s = nw + ne + nn - far + 2 * n;
    proof {
        assert((s >> 2u32) == s / 4) by (bit_vector) requires 0 <= s;
    }
    s >> 2u32
}

/// Residual coding parameters of one precision (`2 * precision + 1` is the quantizer step).
#[derive(Clone, Copy)]
pub struct Coding {
    /// How many quantized values a residual can take.
    pub range: u32,
    /// The bits of an escaped residual.
    pub bits: u32,
    /// The longest unary prefix before the escape.
    pub limit: u32,
    /// The quantizer step.
    pub step: i32,
    /// How far past the samples' range a value may lie before it wraps.
    pub precision: i32,
}

impl Coding {
    /// The parameters lie where the reader and the reconstruction need them.
    pub open spec fn wf(&self) -> bool {
        &&& 1 <= self.range <= 65536
        &&& self.bits <= 17
        &&& SHORT <= self.limit <= 63
        &&& 1 <= self.step <= 511
        &&& 0 <= self.precision <= 255
    }

    /// For samples of at most `max` held in `sample_bits` bits, at `precision`.
    pub fn new(max: u32, sample_bits: u32, precision: u32) -> (c: Self)
        requires
            max <= 65535,
            12 <= sample_bits <= 16,
            precision <= 255,
        ensures
            c.wf(),
    {
        let (x, d) = (max + 2 * precision, 2 * precision + 1);
        proof {
            lemma_fundamental_div_mod(x as int, d as int);
            lemma_mod_bound(x as int, d as int);
            assert(0 <= x / d <= max) by (nonlinear_arith)
                requires x == d * (x / d) + x % d, 0 <= x % d < d, d == 2 * precision + 1,
                    x == max + 2 * precision, 0 <= x / d;
        }
        let range = x / d + 1;
        let r1 = range - 1;
        let lead = r1.leading_zeros();
        proof {
            vstd::std_specs::bits::axiom_u32_leading_zeros(r1);
            if lead < 16 {
                let s = sub(31u32, lead);
                assert((r1 >> s) & 1u32 != 0u32);
                assert(r1 >= 0x1_0000u32) by (bit_vector)
                    requires (r1 >> s) & 1u32 != 0u32, 16u32 <= s < 32u32;
            }
        }
        let bits = 32 - lead;
        Coding {
            range,
            bits,
            limit: 4 * sample_bits - bits - 1,
            step: (2 * precision + 1) as i32,
            precision: precision as i32,
        }
    }
}

/// The contexts of a colour line: 41 of the gradients' buckets, then five each at precisions 0,
/// 1 and 2 for smooth places, which keep those whatever the quantizer.
pub const CONTEXTS: usize = 56;

/// The context of gradients `d1` and `d2` at quantizer `near`, negative where residuals are
/// negated.
#[inline(always)]
fn context(d1: i32, d2: i32, near: u32, t: &[u32; 3]) -> (c: i32)
    requires
        -65535 <= d1 <= 65535,
        -65535 <= d2 <= 65535,
    ensures
        -56 < c < 56,
{
    let contrast = magnitude(d1) + magnitude(d2);
    let precision = if contrast <= 5 {
        0
    } else if contrast == 6 {
        1
    } else if contrast == 7 {
        2
    } else {
        near
    };
    if precision < near {
        let s1: i32 = if magnitude(d1) <= precision { 0 } else if d1 < 0 { -1 } else { 1 };
        let s2: i32 = if magnitude(d2) <= precision { 0 } else if d2 < 0 { -1 } else { 1 };
        let c = 3 * s1 + s2;
        let first = 41 + 5 * precision as i32;
        if c < 0 { c - first } else { c + first }
    } else {
        9 * quant(d1, near, t) + quant(d2, near, t)
    }
}

/// Everything that depends only on a six-row group's quantizer.
pub struct Group {
    /// The quantizer.
    pub near: u32,
    /// The gradient buckets' upper bounds.
    pub thresholds: [u32; 3],
    /// The bucket of every gradient from `-max`.
    pub buckets: Vec<i8>,
    /// [`context`] of the gradients that add up to 7 at most, by their low four bits from `-max`.
    pub smooth: Vec<i8>,
    /// Each context's coding: the quantizer's, then those of precisions 0, 1 and 2.
    pub codings: [Coding; CONTEXTS],
}

impl Group {
    /// The tables are whole, for samples of at most `max`, and what they hold is in range.
    pub open spec fn wf(&self, max: u32) -> bool {
        &&& self.near <= 255
        &&& self.buckets.len() == 2 * max + 1
        &&& forall|i: int| 0 <= i < self.buckets.len() ==> -4 <= #[trigger] self.buckets[i] <= 4
        &&& self.smooth.len() == 256
        &&& forall|i: int| 0 <= i < 256 ==> -56 < #[trigger] self.smooth[i] < 56
        &&& forall|i: int| 0 <= i < CONTEXTS ==> (#[trigger] self.codings[i]).wf()
    }

    /// The parameters of quantizer `near`.
    pub fn new(near: u32, max: u32, sample_bits: u32) -> (g: Self)
        requires
            near <= 255,
            max <= 65535,
            12 <= sample_bits <= 16,
        ensures
            g.wf(max),
    {
        let t = [18 + 3 * near, 67 + 5 * near, 276 + 7 * near];
        let mut buckets: Vec<i8> = Vec::with_capacity(2 * max as usize + 1);
        while buckets.len() < 2 * max as usize + 1
            invariant
                max <= 65535,
                buckets.len() <= 2 * max + 1,
                forall|j: int| 0 <= j < buckets.len() ==> -4 <= #[trigger] buckets[j] <= 4,
            decreases 2 * max + 1 - buckets.len(),
        {
            buckets.push(quant(buckets.len() as i32 - max as i32, near, &t) as i8);
        }
        let mut smooth = filled(256, 0i8);
        let mut k: usize = 0;
        while k < 15 * 15
            invariant
                max <= 65535,
                smooth.len() == 256,
                forall|j: int| 0 <= j < 256 ==> -56 < #[trigger] smooth[j] < 56,
            decreases 15 * 15 - k,
        {
            let (d1, d2) = ((k / 15) as i32 - 7, (k % 15) as i32 - 7);
            if magnitude(d1) + magnitude(d2) <= 7 {
                let c = context(d1, d2, near, &t);
                let (a, b) = ((d1 + 16 + max as i32) as usize % 16, (d2 + 16 + max as i32) as usize % 16);
                smooth.set(a * 16 + b, c as i8);
            }
            k += 1;
        }
        let mut codings = [Coding::new(max, sample_bits, near); CONTEXTS];
        let fine = [
            Coding::new(max, sample_bits, 0),
            Coding::new(max, sample_bits, 1),
            Coding::new(max, sample_bits, 2),
        ];
        let mut i: usize = 41;
        while i < CONTEXTS
            invariant
                41 <= i,
                forall|j: int| 0 <= j < CONTEXTS ==> (#[trigger] codings[j]).wf(),
                forall|j: int| 0 <= j < 3 ==> (#[trigger] fine[j]).wf(),
            decreases CONTEXTS - i,
        {
            codings[i] = fine[(i - 41) / 5];
            i += 1;
        }
        Group { near, thresholds: t, buckets, smooth, codings }
    }
}

/// States: 3 pair kinds x 2 parities x 56 contexts.
pub const STATES: usize = 336;

/// Cells of a line while it is decoded, more than any has: a power of two, so that an index
/// taken by it needs no check.
pub const CELLS: usize = 1024;

/// The decoder's reader and adaptive states.
pub struct Coder<'a> {
    /// The stripe's entropy stream.
    pub reader: Bits<'a>,
    /// Each kind of line's contexts' states.
    pub states: [State; STATES],
    /// The largest sample.
    pub max: u32,
}

impl<'a> Coder<'a> {
    /// The tables are whole, every state well formed, and samples fit 16 bits.
    pub open spec fn wf(&self) -> bool {
        &&& self.reader.wf()
        &&& forall|i: int| 0 <= i < STATES ==> (#[trigger] self.states[i]).wf()
        &&& self.max <= 65535
    }

    /// The states of the buckets' contexts reset to quantizer `near`'s seed.
    pub fn reset(&mut self, near: u32)
        requires
            old(self).wf(),
            near <= 255,
        ensures
            final(self).wf(),
            final(self).max == old(self).max,
    {
        let s = seed(self.max, near);
        let mut i: usize = 0;
        while i < STATES
            invariant
                self.wf(),
                self.max == old(self).max,
                s.wf(),
            decreases STATES - i,
        {
            if i % CONTEXTS < 41 {
                self.states[i] = s;
            }
            i += 1;
        }
    }

    /// Decodes one sample's residual in `context`, of the states from `first`, and applies it to
    /// the prediction.
    #[inline(always)]
    fn residual(
        &mut self,
        reader: &mut Bits<'a>,
        g: &Group,
        lossless: bool,
        first: usize,
        context: i32,
        predict: i32,
    ) -> (r: Result<i32, Fault>)
        requires
            old(self).wf(),
            old(reader).wf(),
            g.wf(old(self).max),
            first + CONTEXTS <= STATES,
            -56 < context < 56,
            0 <= predict <= 65535,
        ensures
            r matches Ok(_) ==> final(self).wf(),
            final(reader).wf(),
            r matches Ok(v) ==> 0 <= v <= final(self).max,
            final(self).max == old(self).max,
    {
        let place = magnitude(context) as usize;
        let coding = if lossless { g.codings[0] } else { g.codings[place] };
        let state = self.states[first + place];
        let code = reader.code(state.k, coding.bits, coding.limit);
        if code > coding.range {
            return Err(Fault::Range);
        }
        // Zigzag: 0, -1, 1, -2, ...
        let size = (code + 1) / 2;
        self.states[first + place] = state.updated(size);
        let delta = if (code & 1 != 0) != (context < 0) { -(size as i32) } else { size as i32 };
        if lossless {
            // The range is the samples' own, a power of two: wrapping is dropping bits.
            let (value, max) = ((predict + delta + 0x1_0000) as u32, self.max);
            proof {
                assert((value & max) <= max) by (bit_vector);
            }
            return Ok((value & max) as i32);
        }
        let (step, precision) = (coding.step, coding.precision);
        proof {
            let (dl, st, rg) = (delta as int, step as int, coding.range as int);
            assert(-32769 * 511 <= dl * st <= 32769 * 511 && rg * st <= 65536 * 511)
                by (nonlinear_arith)
                requires -32769 <= dl <= 32769, 1 <= st <= 511, 1 <= rg <= 65536;
        }
        let value = predict + delta * step;
        let span = coding.range as i32 * step;
        let value = if value < -precision {
            value + span
        } else if value > self.max as i32 + precision {
            value - span
        } else {
            value
        };
        Ok(if value < 0 { 0 } else if value > self.max as i32 { self.max as i32 } else { value })
    }

    /// The sample at even position `pos` of a line, whose states start at `first`: as `known` has it
    /// but for the residual, if one is `coded`.
    #[inline(always)]
    fn even(
        &mut self,
        reader: &mut Bits<'a>,
        g: &Group,
        lossless: bool,
        known: &Known,
        coded: bool,
        first: usize,
        pos: usize,
        line: &mut [u16; CELLS],
    ) -> (fine: bool)
        requires
            old(self).wf(),
            old(reader).wf(),
            g.wf(old(self).max),
            known.wf(old(self).max),
            first + CONTEXTS <= STATES,
            pos < CELLS,
            forall|i: int| 0 <= i < CELLS ==> 0 <= #[trigger] old(line)[i] <= old(self).max,
        ensures
            fine ==> final(self).wf(),
            final(reader).wf(),
            final(self).max == old(self).max,
            forall|i: int| 0 <= i < CELLS ==> 0 <= #[trigger] final(line)[i] <= final(self).max,
    {
        let predict = known.even[pos % CELLS];
        line[(pos + 1) % CELLS] = if coded {
            let context = known.context[pos % CELLS] as i32;
            match self.residual(reader, g, lossless, first, context, predict as i32) {
                Ok(v) => v as u16,
                Err(_) => return false,
            }
        } else {
            predict
        };
        true
    }

    /// [`Self::even`] at an odd position, which the decoded samples beside it tell of too.
    #[inline(always)]
    fn odd(
        &mut self,
        reader: &mut Bits<'a>,
        g: &Group,
        lossless: bool,
        known: &Known,
        coded: bool,
        first: usize,
        pos: usize,
        line: &mut [u16; CELLS],
    ) -> (fine: bool)
        requires
            old(self).wf(),
            old(reader).wf(),
            g.wf(old(self).max),
            known.wf(old(self).max),
            first + CONTEXTS <= STATES,
            pos < CELLS,
            forall|i: int| 0 <= i < CELLS ==> 0 <= #[trigger] old(line)[i] <= old(self).max,
        ensures
            fine ==> final(self).wf(),
            final(reader).wf(),
            final(self).max == old(self).max,
            forall|i: int| 0 <= i < CELLS ==> 0 <= #[trigger] final(line)[i] <= final(self).max,
    {
        let (west, east) = (line[pos % CELLS] as i32, line[(pos + 2) % CELLS] as i32);
        let sum = west + east + 2 * known.lift[pos % CELLS] as i32;
        let shift = known.shift[pos % CELLS] as u32;
        proof {
            assert((sum >> shift) == if shift == 1 { sum / 2 } else { sum / 4 }) by (bit_vector)
                requires 0 <= sum, shift == 1 || shift == 2;
        }
        let predict = sum >> shift;
        line[(pos + 1) % CELLS] = if coded {
            let d2 = known.north_west[pos % CELLS] as i32 - west;
            let i2 = (d2 + self.max as i32) as usize;
            let bucket = known.first[pos % CELLS] as i32 + g.buckets[i2] as i32;
            let context = if lossless {
                bucket
            } else {
                // Both looked up and one taken, as nothing foretells which.
                let near = known.near[pos % CELLS] as u32;
                let smooth = g.smooth[(near % 16) as usize * 16 + i2 % 16] as i32;
                if near / 16 + magnitude(d2) <= 7 { smooth } else { bucket }
            };
            match self.residual(reader, g, lossless, first, context, predict) {
                Ok(v) => v as u16,
                Err(_) => return false,
            }
        } else {
            predict as u16
        };
        true
    }

    /// Decodes the six colour-vector pairs of one group into `buf`: red's rows from row 0, then
    /// green's from 5 and blue's from 13, each `size + 2` wide. Whether nothing was amiss.
    #[inline(always)]
    fn group(
        &mut self,
        g: &Group,
        (lossless, xtrans): (bool, bool),
        known: &mut [Known; 2],
        buf: &mut Vec<u16>,
        size: usize,
    ) -> (fine: bool)
        requires
            old(self).wf(),
            g.wf(old(self).max),
            old(known)[0].wf(old(self).max),
            old(known)[1].wf(old(self).max),
            1 <= size <= 1000,
            old(buf).len() == 18 * (size + 2),
            forall|i: int| 0 <= i < old(buf).len() ==> 0 <= #[trigger] old(buf)[i] <= old(self).max,
        ensures
            fine ==> final(self).wf(),
            final(self).max == old(self).max,
            fine ==> final(known)[0].wf(final(self).max),
            fine ==> final(known)[1].wf(final(self).max),
            final(buf).len() == old(buf).len(),
            forall|i: int| 0 <= i < final(buf).len() ==> 0 <= #[trigger] final(buf)[i] <= final(self).max,
    {
        // In registers, as every sample waits for where the last one ended.
        let mut reader = self.reader;
        let stride = size + 2;
        let mut lines = [[0u16; CELLS]; 2];
        let mut pair: usize = 0;
        while pair < 6
            invariant
                self.wf(),
                reader.wf(),
                self.max == old(self).max,
                g.wf(self.max),
                1 <= size <= 1000,
                stride == size + 2,
                known[0].wf(self.max),
                known[1].wf(self.max),
                forall|i: int| 0 <= i < CELLS ==> 0 <= #[trigger] lines[0][i] <= self.max,
                forall|i: int| 0 <= i < CELLS ==> 0 <= #[trigger] lines[1][i] <= self.max,
                buf.len() == 18 * stride,
                buf.len() == old(buf).len(),
                forall|i: int| 0 <= i < buf.len() ==> 0 <= #[trigger] buf[i] <= self.max,
            decreases 6 - pair,
        {
            // Red and green, or green and blue: the line of this pair in each colour.
            let (a, b) = if pair % 2 == 0 {
                (2 + pair / 2, 5 + 2 + pair)
            } else {
                (5 + 2 + pair, 13 + 2 + pair / 2)
            };
            proof {
                assert(2 * stride <= a * stride && a * stride + stride <= 18 * stride)
                    by (nonlinear_arith) requires 2 <= a <= 17;
                assert(2 * stride <= b * stride && b * stride + stride <= 18 * stride)
                    by (nonlinear_arith) requires 2 <= b <= 17;
            }
            let (a, b) = (a * stride, b * stride);
            let [known_a, known_b] = &mut *known;
            let [line_a, line_b] = &mut lines;
            known_a.look(&buf[a - 2 * stride..a], g, lossless, size, self.max);
            known_b.look(&buf[b - 2 * stride..b], g, lossless, size, self.max);
            // Each new line takes its edge cells from the line above.
            line_a[0] = buf[a - stride + 1];
            line_a[size + 1] = buf[a - 2];
            line_b[0] = buf[b - stride + 1];
            line_b[size + 1] = buf[b - 2];
            let (states, held) = ((pair % 3) * 2 * CONTEXTS, MASKS[pair]);
            let mut even: usize = 0;
            while even < size + 8
                invariant
                    even <= size + 9,
                    self.wf(),
                    reader.wf(),
                    self.max == old(self).max,
                    g.wf(self.max),
                    known_a.wf(self.max),
                    known_b.wf(self.max),
                    states + 2 * CONTEXTS <= STATES,
                    1 <= size <= 1000,
                    buf.len() == old(buf).len(),
                    forall|i: int| 0 <= i < buf.len() ==> 0 <= #[trigger] buf[i] <= self.max,
                    forall|i: int| 0 <= i < CELLS ==> 0 <= #[trigger] line_a[i] <= self.max,
                    forall|i: int| 0 <= i < CELLS ==> 0 <= #[trigger] line_b[i] <= self.max,
                decreases size + 9 - even,
            {
                if even < size {
                    let bit = (even % 4) as u32;
                    let coded = !xtrans || (held[0] >> bit) & 1 != 0;
                    if !self.even(&mut reader, g, lossless, known_a, coded, states, even, line_a) {
                        return false;
                    }
                    let coded = !xtrans || (held[1] >> bit) & 1 != 0;
                    if !self.even(&mut reader, g, lossless, known_b, coded, states, even, line_b) {
                        return false;
                    }
                }
                if even >= 7 && even - 7 < size {
                    let (pos, states) = (even - 7, states + CONTEXTS);
                    let bit = (pos % 4) as u32;
                    let coded = !xtrans || (held[0] >> bit) & 1 != 0;
                    if !self.odd(&mut reader, g, lossless, known_a, coded, states, pos, line_a) {
                        return false;
                    }
                    let coded = !xtrans || (held[1] >> bit) & 1 != 0;
                    if !self.odd(&mut reader, g, lossless, known_b, coded, states, pos, line_b) {
                        return false;
                    }
                }
                even += 2;
            }
            keep(buf, a, stride, line_a, Ghost(self.max));
            keep(buf, b, stride, line_b, Ghost(self.max));
            pair += 1;
        }
        self.reader = reader;
        true
    }
}

/// Copies a decoded line into `buf` at `cur`.
fn keep(buf: &mut Vec<u16>, cur: usize, stride: usize, line: &[u16; CELLS], Ghost(max): Ghost<u32>)
    requires
        stride <= CELLS,
        cur + stride <= old(buf).len(),
        forall|i: int| 0 <= i < CELLS ==> 0 <= #[trigger] line[i] <= max,
        forall|i: int| 0 <= i < old(buf).len() ==> 0 <= #[trigger] old(buf)[i] <= max,
    ensures
        final(buf).len() == old(buf).len(),
        forall|i: int| 0 <= i < final(buf).len() ==> 0 <= #[trigger] final(buf)[i] <= max,
{
    let mut i: usize = 0;
    while i < stride
        invariant
            stride <= CELLS,
            cur + stride <= buf.len(),
            buf.len() == old(buf).len(),
            forall|i: int| 0 <= i < CELLS ==> 0 <= #[trigger] line[i] <= max,
            forall|i: int| 0 <= i < buf.len() ==> 0 <= #[trigger] buf[i] <= max,
        decreases stride - i,
    {
        buf.set(cur + i, line[i]);
        i += 1;
    }
}

/// What the lines above a line tell of its every position before any of it is decoded.
pub struct Known {
    /// An even column's prediction.
    pub even: [u16; CELLS],
    /// An even column's context.
    pub context: [i8; CELLS],
    /// What an odd column's prediction adds twice to the sum of the samples beside it,
    pub lift: [u16; CELLS],
    /// and how far that is then shifted.
    pub shift: [u8; CELLS],
    /// The sample above and before an odd column.
    pub north_west: [u16; CELLS],
    /// The first gradient's share of an odd column's context.
    pub first: [i8; CELLS],
    /// The low four bits of that gradient from `-max`, and above them its size, up to 8.
    pub near: [u8; CELLS],
}

impl Known {
    /// Every position's values are in range.
    pub open spec fn wf(&self, max: u32) -> bool {
        &&& forall|i: int| 0 <= i < CELLS ==> #[trigger] self.even[i] <= max
        &&& forall|i: int| 0 <= i < CELLS ==> -56 < #[trigger] self.context[i] < 56
        &&& forall|i: int| 0 <= i < CELLS ==> #[trigger] self.lift[i] <= max
        &&& forall|i: int| 0 <= i < CELLS ==> 1 <= #[trigger] self.shift[i] <= 2
        &&& forall|i: int| 0 <= i < CELLS ==> #[trigger] self.shift[i] == 1 ==> self.lift[i] == 0
        &&& forall|i: int| 0 <= i < CELLS ==> #[trigger] self.north_west[i] <= max
        &&& forall|i: int| 0 <= i < CELLS ==> -36 <= #[trigger] self.first[i] <= 36
    }

    /// Nothing known.
    fn new() -> (k: Self)
        ensures
            k.wf(0),
    {
        Known {
            even: [0; CELLS],
            context: [0; CELLS],
            lift: [0; CELLS],
            shift: [1; CELLS],
            north_west: [0; CELLS],
            first: [0; CELLS],
            near: [0; CELLS],
        }
    }

    /// Fills in a line under `up` and `two_up`. A loop to each table and every slice as long, for
    /// the compiler to take many positions at once.
    #[inline(always)]
    fn look(&mut self, above: &[u16], g: &Group, lossless: bool, size: usize, max: u32)
        requires
            old(self).wf(max),
            1 <= size <= 1000,
            above.len() == 2 * (size + 2),
            max <= 65535,
            forall|i: int| 0 <= i < above.len() ==> #[trigger] above[i] <= max,
        ensures
            final(self).wf(max),
    {
        let two_up = &above[1..size + 1];
        let (west, north, east) = (
            &above[size + 2..2 * size + 2],
            &above[size + 3..2 * size + 3],
            &above[size + 4..2 * size + 4],
        );
        let t = g.thresholds;
        let near = if lossless { 0 } else { g.near };
        let mut i: usize = 0;
        let out = &mut self.even[0..size];
        while i < size
            invariant
                out.len() == size,
                west.len() == size,
                north.len() == size,
                east.len() == size,
                two_up.len() == size,
                forall|j: int| 0 <= j < size ==> #[trigger] west[j] <= max,
                forall|j: int| 0 <= j < size ==> #[trigger] north[j] <= max,
                forall|j: int| 0 <= j < size ==> #[trigger] east[j] <= max,
                forall|j: int| 0 <= j < size ==> #[trigger] two_up[j] <= max,
                forall|j: int| 0 <= j < i ==> #[trigger] out[j] <= max,
            decreases size - i,
        {
            out[i] = even_prediction(west[i] as i32, north[i] as i32, east[i] as i32, two_up[i] as i32) as u16;
            i += 1;
        }
        let mut i: usize = 0;
        let out = &mut self.context[0..size];
        while i < size
            invariant
                out.len() == size,
                west.len() == size,
                north.len() == size,
                two_up.len() == size,
                forall|j: int| 0 <= j < i ==> -56 < #[trigger] out[j] < 56,
            decreases size - i,
        {
            let (d1, d2) = (north[i] as i32 - two_up[i] as i32, west[i] as i32 - north[i] as i32);
            out[i] = if lossless {
                9 * quant(d1, 0, &t) + quant(d2, 0, &t)
            } else {
                context(d1, d2, near, &t)
            } as i8;
            i += 1;
        }
        let mut i: usize = 0;
        let (lift, shift) = (&mut self.lift[0..size], &mut self.shift[0..size]);
        while i < size
            invariant
                lift.len() == size,
                shift.len() == size,
                west.len() == size,
                north.len() == size,
                east.len() == size,
                forall|j: int| 0 <= j < size ==> #[trigger] north[j] <= max,
                forall|j: int| 0 <= j < i ==> #[trigger] lift[j] <= max,
                forall|j: int| 0 <= j < i ==> 1 <= #[trigger] shift[j] <= 2,
                forall|j: int| 0 <= j < i ==> #[trigger] shift[j] == 1 ==> lift[j] == 0,
            decreases size - i,
        {
            let inside = between(west[i], north[i], east[i]);
            lift[i] = if inside { 0 } else { north[i] };
            shift[i] = if inside { 1 } else { 2 };
            i += 1;
        }
        let mut i: usize = 0;
        let out = &mut self.north_west[0..size];
        while i < size
            invariant
                out.len() == size,
                west.len() == size,
                forall|j: int| 0 <= j < size ==> #[trigger] west[j] <= max,
                forall|j: int| 0 <= j < i ==> #[trigger] out[j] <= max,
            decreases size - i,
        {
            out[i] = west[i];
            i += 1;
        }
        let mut i: usize = 0;
        let out = &mut self.first[0..size];
        while i < size
            invariant
                out.len() == size,
                west.len() == size,
                north.len() == size,
                forall|j: int| 0 <= j < i ==> -36 <= #[trigger] out[j] <= 36,
            decreases size - i,
        {
            out[i] = (9 * quant(north[i] as i32 - west[i] as i32, near, &t)) as i8;
            i += 1;
        }
        if !lossless {
            let mut i: usize = 0;
            let out = &mut self.near[0..size];
            while i < size
                invariant
                    out.len() == size,
                    west.len() == size,
                    north.len() == size,
                    max <= 65535,
                decreases size - i,
            {
                let d = north[i] as i32 - west[i] as i32;
                let size = magnitude(d);
                out[i] = (if size < 8 { size * 16 } else { 128 } + (d + 0x1_0000 + max as i32) as u32 % 16) as u8;
                i += 1;
            }
        }
    }
}

/// Whether `n` lies between `a` and `b`, or is one of them.
#[inline(always)]
fn between(a: u16, n: u16, b: u16) -> bool {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    // The nearest to `n` in between is `n`: no second branch.
    let near = if n < lo { lo } else if n > hi { hi } else { n };
    near == n
}

/// Where row `y` (of a group's six), column `x` of the stripe sits in the colour-vector buffer.
pub fn place(xtrans: bool, y: usize, x: usize, stride: usize) -> (at: usize)
    requires
        y < 6,
        x < 768,
        stride == if xtrans { 514usize } else { 386usize },
    ensures
        at < 18 * stride,
{
    let colour: usize = if xtrans {
        XTRANS[y][x % 6]
    } else if y % 2 == 0 && x % 2 == 0 {
        0
    } else if y % 2 == 1 && x % 2 == 1 {
        2
    } else {
        1
    };
    let row = 2 + if colour == 1 { y } else { y / 2 };
    let col = 1 + if xtrans { 2 * (x / 3) + if x % 3 < 1 { x % 3 } else { 1 } } else { x / 2 };
    let base: usize = if colour == 0 { 0 } else if colour == 1 { 5 } else { 13 };
    proof {
        assert((base + row) * stride + col < 18 * stride) by (nonlinear_arith)
            requires base + row <= 17, col < stride;
    }
    (base + row) * stride + col
}

/// The most quantizers whose parameters are kept: files use a few, damaged ones any.
const KEPT: usize = 32;

/// A stripe's groups of six rows, decoded in turn.
pub struct Groups<'a> {
    /// The reader and its states.
    pub coder: Coder<'a>,
    /// The parameters of the quantizers met, that of the last group last.
    pub groups: Vec<Group>,
    /// Bits a sample.
    pub bits: u32,
    /// Whether the sensor is X-Trans.
    pub xtrans: bool,
    /// Samples to a colour line.
    pub size: usize,
    /// The group's colour lines, where [`place`] tells.
    pub buf: Vec<u16>,
    /// What is known ahead of the two lines of a pair.
    pub known: [Known; 2],
}

impl<'a> Groups<'a> {
    /// The coder is well formed and the buffer whole, no sample above the largest.
    pub open spec fn wf(&self) -> bool {
        &&& self.coder.wf()
        &&& self.groups.len() > 0
        &&& forall|i: int| 0 <= i < self.groups.len() ==> (#[trigger] self.groups[i]).wf(self.coder.max)
        &&& 12 <= self.bits <= 16
        &&& self.size == if self.xtrans { 512usize } else { 384usize }
        &&& self.buf.len() == 18 * (self.size + 2)
        &&& self.known[0].wf(self.coder.max)
        &&& self.known[1].wf(self.coder.max)
        &&& forall|i: int| 0 <= i < self.buf.len() ==> 0 <= #[trigger] self.buf[i] <= self.coder.max
    }

    /// The groups of the stripe `bytes`, at `bits` (12, 14 or 16) a sample.
    pub fn new(bytes: &'a [u8], bits: u32, xtrans: bool) -> (g: Self)
        requires
            12 <= bits <= 16,
        ensures
            g.wf(),
    {
        proof {
            assert(1 <= (1u32 << bits) <= 65536) by (bit_vector) requires 12 <= bits <= 16;
        }
        let max = (1u32 << bits) - 1;
        let s0 = seed(max, 0);
        let (s1, s2) = (seed(max, 1), seed(max, 2));
        let mut states = [s0; STATES];
        let mut i: usize = 0;
        while i < STATES
            invariant
                forall|j: int| 0 <= j < STATES ==> (#[trigger] states[j]).wf(),
                s1.wf(),
                s2.wf(),
            decreases STATES - i,
        {
            let context = i % CONTEXTS;
            if context >= 51 {
                states[i] = s2;
            } else if context >= 46 {
                states[i] = s1;
            }
            i += 1;
        }
        let mut groups = Vec::new();
        groups.push(Group::new(0, max, bits));
        let size: usize = if xtrans { BLOCK * 2 / 3 } else { BLOCK / 2 };
        Groups {
            coder: Coder { reader: Bits::new(bytes), states, max },
            groups,
            bits,
            xtrans,
            size,
            buf: filled(18 * (size + 2), 0u16),
            known: [Known::new(), Known::new()],
        }
    }

    /// Decodes the next group, at quantizer `near`, into `buf`. Whether nothing was amiss: after
    /// that none follow.
    pub fn next(&mut self, near: u32) -> (fine: bool)
        requires
            old(self).wf(),
            near <= 255,
        ensures
            fine ==> final(self).wf(),
    {
        let stride = self.size + 2;
        // The last two rows of each colour are this group's rows above.
        let mut c: usize = 0;
        while c < 3
            invariant
                self.wf(),
                near <= 255,
                stride == self.size + 2,
            decreases 3 - c,
        {
            // (base + rows - 2) * stride and base * stride for rows [5, 8, 5] from bases [0, 5, 13]
            let (from, to) = if c == 0 {
                (3 * stride, 0)
            } else if c == 1 {
                (11 * stride, 5 * stride)
            } else {
                (16 * stride, 13 * stride)
            };
            let mut k: usize = 0;
            while k < 2 * stride
                invariant
                    self.wf(),
                    near <= 255,
                    stride == self.size + 2,
                    from + 2 * stride <= self.buf.len(),
                    to + 2 * stride <= self.buf.len(),
                    to < from,
                decreases 2 * stride - k,
            {
                let v = self.buf[from + k];
                self.buf.set(to + k, v);
                k += 1;
            }
            c += 1;
        }
        let last = self.groups.len() - 1;
        if self.groups[last].near != near {
            self.coder.reset(near);
            let mut found: usize = 0;
            while found < self.groups.len() && self.groups[found].near != near
                invariant
                    found <= self.groups.len(),
                decreases self.groups.len() - found,
            {
                found += 1;
            }
            let group = if found < self.groups.len() {
                self.groups.swap_remove(found)
            } else {
                if self.groups.len() >= KEPT {
                    self.groups.clear();
                }
                Group::new(near, self.coder.max, self.bits)
            };
            self.groups.push(group);
        }
        let group = &self.groups[self.groups.len() - 1];
        let (known, buf, size) = (&mut self.known, &mut self.buf, self.size);
        // A decoder each, so that none asks at every sample.
        match (near == 0, self.xtrans) {
            (true, true) => self.coder.group(group, (true, true), known, buf, size),
            (true, false) => self.coder.group(group, (true, false), known, buf, size),
            (false, true) => self.coder.group(group, (false, true), known, buf, size),
            (false, false) => self.coder.group(group, (false, false), known, buf, size),
        }
    }
}

} // verus!
