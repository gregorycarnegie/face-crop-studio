// Ported from craft-libs (<https://github.com/storytold/craft-libs>, crates/raw/src/rafc.rs at
// a72d6f398c5857551f483750cafea9fe45b44de8), under its MIT licence (it is MIT OR Apache-2.0);
// the licence text is in rafc.rs. Modified for fcs-raw (2026): restated for tools/verus over
// flat buffers.
//! Fujifilm compressed RAF's entropy coder and stripe loop, checked by tools/verus: the bit
//! reader never leaves its stripe, every context indexes its state table, every sample read
//! or written lies in the colour-vector buffer or the output, and nothing overflows.
// Verus takes neither range patterns nor `?`; it reads plain comparisons and matches.
#![allow(
    clippy::manual_range_contains,
    clippy::question_mark,
    clippy::too_many_arguments,
    clippy::manual_clamp,
    clippy::manual_is_multiple_of
)]

// Lemmas the proofs call; normal builds erase the proofs.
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
    /// A stripe too large to count.
    Large,
    /// A group without its quantizer.
    Quantizer,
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
fn magnitude(v: i32) -> (a: u32)
    ensures
        a as int == if v < 0 { -(v as int) } else { v as int },
{
    if v < 0 { (0 - v as i64) as u32 } else { v as u32 }
}

/// MSB-first bits, the stream's own end the only limit.
pub struct Bits<'a> {
    /// The stripe's bytes.
    pub src: &'a [u8],
    /// Bytes taken into `acc`.
    pub pos: usize,
    /// The bits taken, the unread ones lowest.
    pub acc: u64,
    /// How many bits of `acc` are unread.
    pub available: u32,
}

impl<'a> Bits<'a> {
    /// The position stays in the stripe, and never counts fewer bits taken than unread.
    pub open spec fn filled(&self) -> bool {
        &&& self.pos <= self.src.len()
        &&& self.available <= 64
        &&& self.available <= self.pos * 8
    }

    /// Between reads at most 63 bits wait, so no read of `n` bits shifts by 64.
    pub open spec fn wf(&self) -> bool {
        &&& self.filled()
        &&& self.available <= 63
    }

    /// A reader at the start of `src`.
    pub fn new(src: &'a [u8]) -> (b: Self)
        ensures
            b.wf(),
    {
        Bits { src, pos: 0, acc: 0, available: 0 }
    }

    /// Tops the accumulator up to at least 57 bits, or to every remaining byte near the end of
    /// the stream.
    fn refill(&mut self)
        requires
            old(self).filled(),
        ensures
            final(self).filled(),
            final(self).src == old(self).src,
            final(self).available >= old(self).available,
            final(self).available as int - old(self).available as int == 8 * (final(self).pos
                - old(self).pos),
            final(self).available <= 56 ==> final(self).pos == final(self).src.len(),
    {
        while self.available <= 56
            invariant
                self.filled(),
                self.src == old(self).src,
                self.available >= old(self).available,
                self.available as int - old(self).available as int == 8 * (self.pos - old(self).pos),
            decreases self.src.len() - self.pos,
        {
            if self.pos >= self.src.len() {
                return;
            }
            let b = self.src[self.pos];
            self.pos += 1;
            self.acc = (self.acc << 8u64) | (b as u64);
            self.available += 8;
        }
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
        if self.available < n {
            self.refill();
            if self.available < n {
                return Err(Fault::Short);
            }
        }
        self.available -= n;
        let acc = self.acc;
        let sh = self.available as u64;
        let w = n as u64;
        proof {
            assert(1u64 <= (1u64 << w)) by (bit_vector) requires w <= 32;
            assert(w < 32 ==> ((acc >> sh) & (((1u64 << w) - 1) as u64)) < (1u64 << w))
                by (bit_vector)
                requires w <= 32;
            assert(n < 32 ==> (1u64 << w) == (1u32 << n) as u64) by (bit_vector)
                requires w == n as u64, n <= 32;
        }
        Ok(((acc >> sh) & ((1u64 << w) - 1)) as u32)
    }

    /// Reads the unary prefix: the zeros before the next one bit, which is consumed. Errors
    /// exactly where reading bit by bit would: more than `limit` zeros, or a stream that ends
    /// first.
    pub fn zeros(&mut self, limit: u32) -> (r: Result<u32, Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).filled(),
            r matches Ok(_) ==> final(self).wf(),
            final(self).src == old(self).src,
            r matches Ok(z) ==> z <= limit,
    {
        let mut zeros: u32 = 0;
        loop
            invariant
                self.wf(),
                self.src == old(self).src,
                zeros <= limit,
            decreases (self.src.len() - self.pos) * 2 + if self.available > 0 { 1int } else { 0int },
        {
            if self.available == 0 {
                self.refill();
                if self.available == 0 {
                    return Err(Fault::Short);
                }
            }
            // the unread bits, left-aligned; the zeros shifted in below them are cut off by `min`
            let lead = (self.acc << ((64 - self.available) as u64)).leading_zeros();
            let run = if lead < self.available { lead } else { self.available };
            if run > limit - zeros {
                return Err(Fault::Escape);
            }
            zeros += run;
            if run < self.available {
                self.available -= run + 1;
                return Ok(zeros);
            }
            self.available = 0;
        }
    }

    /// One residual: a unary prefix, then `k` low bits, or past `limit` zeros an escaped
    /// `bits`-bit code; zigzag-coded, at most `range`.
    pub fn residual(&mut self, k: u32, bits: u32, range: u32, limit: u32) -> (r: Result<i32, Fault>)
        requires
            old(self).wf(),
            k <= 31,
            bits <= 31,
            limit <= 63,
            range <= 65536,
        ensures
            r matches Ok(_) ==> final(self).wf(),
            final(self).src == old(self).src,
            r matches Ok(d) ==> -32769 <= d <= 32768,
    {
        let zeros = match self.zeros(limit) {
            Ok(z) => z,
            Err(e) => return Err(e),
        };
        let code = if zeros == limit {
            match self.get(bits) {
                Ok(v) => v + 1,
                Err(e) => return Err(e),
            }
        } else {
            let low = match self.get(k) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            (zeros << k) | low
        };
        if code > range {
            return Err(Fault::Range);
        }
        Ok(if code & 1 == 0 { (code / 2) as i32 } else { -((code / 2) as i32) - 1 })
    }
}

/// An adaptive Golomb parameter's running sum and count.
#[derive(Clone, Copy)]
pub struct State {
    /// The sum of the recent residuals' magnitudes.
    pub sum: u32,
    /// How many residuals the sum holds (it halves at 64).
    pub count: u32,
}

impl State {
    /// The count stays in 1..=64 and the sum below what that many residuals can add.
    pub open spec fn wf(&self) -> bool {
        &&& 1 <= self.count <= 64
        &&& self.sum <= self.count * 65536 + 65536
    }

    /// The smallest `k` with `count << k >= sum`. `count << k0` has the bit length of `sum`
    /// (for `k0` the bit-length difference), so it is at most one step short.
    pub fn k(self) -> (k: u32)
        requires
            self.wf(),
        ensures
            k <= 31,
    {
        let a = self.count.leading_zeros();
        let b = self.sum.leading_zeros();
        proof {
            let (count, sum) = (self.count, self.sum);
            vstd::std_specs::bits::axiom_u32_leading_zeros(count);
            vstd::std_specs::bits::axiom_u32_leading_zeros(sum);
            if b == 0 {
                assert((sum >> sub(31u32, b)) & 1u32 != 0u32);
                assert(sum >= 0x8000_0000u32) by (bit_vector) requires (sum >> 31u32) & 1u32 != 0u32;
            }
        }
        let k = a.saturating_sub(b);
        k + if (self.count << k) < self.sum { 1u32 } else { 0u32 }
    }

    /// Take in one more residual.
    pub fn update(&mut self, delta: i32)
        requires
            old(self).wf(),
            -32769 <= delta <= 32768,
        ensures
            final(self).wf(),
    {
        self.sum += magnitude(delta);
        if self.count == 64 {
            proof {
                let (sum, count) = (self.sum, self.count);
                assert(sum >> 1u32 == sum / 2 && count >> 1u32 == count / 2) by (bit_vector);
            }
            self.sum >>= 1u32;
            self.count >>= 1u32;
        }
        self.count += 1;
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
    State { sum: if sum > 2 { sum } else { 2 }, count: 1 }
}

/// Which of the five buckets around `near` and the thresholds `t` a gradient falls in, signed.
fn quant(v: i32, near: u32, t: &[u32; 3]) -> (q: i32)
    ensures
        -4 <= q <= 4,
{
    let a = magnitude(v);
    let bucket = if a <= near {
        0
    } else if a < t[0] {
        1
    } else if a < t[1] {
        2
    } else if a < t[2] {
        3
    } else {
        4
    };
    if v < 0 { -bucket } else { bucket }
}

/// An even column's prediction from its neighbours north-west, north, north-east and two up.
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
    let pair = if a > b && a > c {
        ne + nn
    } else if b > a && b > c {
        nw + nn
    } else {
        nw + ne
    };
    let s = pair + 2 * n;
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
}

impl Coding {
    /// The parameters lie where the reader and the reconstruction need them.
    pub open spec fn wf(&self) -> bool {
        &&& 1 <= self.range <= 65536
        &&& self.bits <= 17
        &&& self.limit <= 63
        &&& 1 <= self.step <= 511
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
        Coding { range, bits, limit: 4 * sample_bits - bits - 1, step: (2 * precision + 1) as i32 }
    }
}

/// Everything that depends only on a six-row group's quantizer.
pub struct Group {
    /// The quantizer.
    pub near: u32,
    /// The gradient buckets' upper bounds.
    pub thresholds: [u32; 3],
    /// Coding at the quantizer's precision.
    pub main: Coding,
    /// Precisions 0, 1 and 2 for the low-gradient sites.
    pub fine: [Coding; 3],
}

impl Group {
    /// The codings are well formed and the quantizer is a byte.
    pub open spec fn wf(&self) -> bool {
        &&& self.near <= 255
        &&& self.main.wf()
        &&& forall|i: int| 0 <= i < 3 ==> (#[trigger] self.fine[i]).wf()
    }

    /// The parameters of quantizer `near`.
    pub fn new(near: u32, max: u32, sample_bits: u32) -> (g: Self)
        requires
            near <= 255,
            max <= 65535,
            12 <= sample_bits <= 16,
        ensures
            g.wf(),
    {
        let fine = [
            Coding::new(max, sample_bits, 0),
            Coding::new(max, sample_bits, 1),
            Coding::new(max, sample_bits, 2),
        ];
        Group {
            near,
            thresholds: [18 + 3 * near, 67 + 5 * near, 276 + 7 * near],
            main: Coding::new(max, sample_bits, near),
            fine,
        }
    }
}

/// Main states: 3 pair kinds x 2 parities x 41 contexts.
pub const STATES: usize = 246;
/// Fine states: 3 precisions x 3 pair kinds x 2 parities x 5 contexts.
pub const FINE: usize = 90;

/// The decoder's reader and adaptive states.
pub struct Coder<'a> {
    /// The stripe's entropy stream.
    pub reader: Bits<'a>,
    /// The states of the gradient contexts at the group's quantizer.
    pub states: Vec<State>,
    /// Smooth regions keep finer precision and their own states across quantizer changes.
    pub fine: Vec<State>,
    /// The largest sample.
    pub max: u32,
    /// Whether the sensor is X-Trans.
    pub xtrans: bool,
}

impl<'a> Coder<'a> {
    /// The tables are whole, every state well formed, and samples fit 16 bits.
    pub open spec fn wf(&self) -> bool {
        &&& self.reader.wf()
        &&& self.states.len() == STATES
        &&& self.fine.len() == FINE
        &&& forall|i: int| 0 <= i < STATES ==> (#[trigger] self.states[i]).wf()
        &&& forall|i: int| 0 <= i < FINE ==> (#[trigger] self.fine[i]).wf()
        &&& self.max <= 65535
    }

    /// Every main state reset to quantizer `near`'s seed.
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
            self.states.set(i, s);
            i += 1;
        }
    }

    /// Decodes one sample's residual with the context its gradients select and applies it to
    /// the prediction.
    fn residual(&mut self, g: &Group, pair: usize, odd: usize, d1: i32, d2: i32, predict: i32)
        -> (r: Result<i32, Fault>)
        requires
            old(self).wf(),
            g.wf(),
            pair < 6,
            odd < 2,
            -65535 <= d1 <= 65535,
            -65535 <= d2 <= 65535,
            0 <= predict <= 65535,
        ensures
            r matches Ok(_) ==> final(self).wf(),
            r matches Ok(v) ==> 0 <= v <= final(self).max,
            final(self).max == old(self).max,
    {
        let near = g.near;
        let contrast = magnitude(d1) + magnitude(d2);
        let precision = if contrast <= 5 {
            0
        } else if contrast == 6 {
            if near < 1 { near } else { 1 }
        } else if contrast == 7 {
            if near < 2 { near } else { 2 }
        } else {
            near
        };
        let (context, coding, fine, at) = if precision < near {
            let s1: i32 = if magnitude(d1) <= precision { 0 } else if d1 < 0 { -1 } else { 1 };
            let s2: i32 = if magnitude(d2) <= precision { 0 } else if d2 < 0 { -1 } else { 1 };
            let context = 3 * s1 + s2;
            let p = precision as usize;
            (context, g.fine[p], true, ((p * 3 + pair % 3) * 2 + odd) * 5 + magnitude(context) as usize)
        } else {
            let context = 9 * quant(d1, near, &g.thresholds) + quant(d2, near, &g.thresholds);
            (context, g.main, false, ((pair % 3) * 2 + odd) * 41 + magnitude(context) as usize)
        };
        let mut state = if fine { self.fine[at] } else { self.states[at] };
        let mut delta = match self.reader.residual(state.k(), coding.bits, coding.range, coding.limit) {
            Ok(d) => d,
            Err(e) => return Err(e),
        };
        state.update(delta);
        if fine {
            self.fine.set(at, state);
        } else {
            self.states.set(at, state);
        }
        if context < 0 {
            delta = -delta;
        }
        proof {
            assert(coding.wf());
            let (dl, st, rg) = (delta as int, coding.step as int, coding.range as int);
            assert(-32769 * 511 <= dl * st <= 32769 * 511 && rg * st <= 65536 * 511)
                by (nonlinear_arith)
                requires -32769 <= dl <= 32769, 1 <= st <= 511, 1 <= rg <= 65536;
        }
        let mut value = predict + delta * coding.step;
        if value < -(precision as i32) {
            value += coding.range as i32 * coding.step;
        } else if value > (self.max + precision) as i32 {
            value -= coding.range as i32 * coding.step;
        }
        Ok(if value < 0 { 0 } else if value > self.max as i32 { self.max as i32 } else { value })
    }

    /// One position of the two colour lines of a pair: the even column (`odd == 0`) or the one
    /// seven behind it. Line `which` of the pair is the buffer row starting at `rows[which]`.
    fn position(
        &mut self,
        g: &Group,
        pair: usize,
        odd: usize,
        pos: usize,
        buf: &mut Vec<i32>,
        stride: usize,
        rows: [usize; 2],
    ) -> (r: Result<(), Fault>)
        requires
            old(self).wf(),
            g.wf(),
            pair < 6,
            odd < 2,
            pos + 3 <= stride,
            2 * stride <= rows[0],
            2 * stride <= rows[1],
            rows[0] + stride <= old(buf).len(),
            rows[1] + stride <= old(buf).len(),
            forall|i: int| 0 <= i < old(buf).len() ==> 0 <= #[trigger] old(buf)[i] <= old(self).max,
        ensures
            r matches Ok(_) ==> final(self).wf(),
            final(self).max == old(self).max,
            final(buf).len() == old(buf).len(),
            forall|i: int| 0 <= i < final(buf).len() ==> 0 <= #[trigger] final(buf)[i] <= final(self).max,
    {
        let x = pos + 1;
        let mut which: usize = 0;
        while which < 2
            invariant
                self.wf(),
                self.max == old(self).max,
                g.wf(),
                pair < 6,
                odd < 2,
                x + 2 <= stride,
                2 * stride <= rows[0],
                2 * stride <= rows[1],
                rows[0] + stride <= buf.len(),
                rows[1] + stride <= buf.len(),
                buf.len() == old(buf).len(),
                forall|i: int| 0 <= i < buf.len() ==> 0 <= #[trigger] buf[i] <= self.max,
            decreases 2 - which,
        {
            let cur = rows[which];
            let above = cur - stride;
            let (nw, north, ne) = (buf[above + x - 1], buf[above + x], buf[above + x + 1]);
            let coded = !self.xtrans || (MASKS[pair][which] >> (pos % 4) as u32) & 1 != 0;
            let v = if odd == 0 {
                let nn = buf[above - stride + x];
                let predict = even_prediction(nw, north, ne, nn);
                if coded {
                    match self.residual(g, pair, 0, north - nn, nw - north, predict) {
                        Ok(v) => v,
                        Err(e) => return Err(e),
                    }
                } else {
                    predict
                }
            } else {
                let (west, east) = (buf[cur + x - 1], buf[cur + x + 1]);
                let (lo, hi) = if nw < ne { (nw, ne) } else { (ne, nw) };
                let predict = if lo <= north && north <= hi {
                    (west + east) >> 1u32
                } else {
                    (west + east + 2 * north) >> 2u32
                };
                proof {
                    let (a, b) = ((west + east) as i32, (west + east + 2 * north) as i32);
                    assert((a >> 1u32) == a / 2 && (b >> 2u32) == b / 4) by (bit_vector)
                        requires 0 <= a, 0 <= b;
                }
                if coded {
                    match self.residual(g, pair, 1, north - nw, nw - west, predict) {
                        Ok(v) => v,
                        Err(e) => return Err(e),
                    }
                } else {
                    predict
                }
            };
            buf.set(cur + x, v);
            which += 1;
        }
        Ok(())
    }

    /// Decodes the six colour-vector pairs of one group into `buf`: red's rows from row 0, then
    /// green's from 5 and blue's from 13, each `size + 2` wide.
    pub fn group(&mut self, g: &Group, buf: &mut Vec<i32>, size: usize) -> (r: Result<(), Fault>)
        requires
            old(self).wf(),
            g.wf(),
            1 <= size <= 1024,
            old(buf).len() == 18 * (size + 2),
            forall|i: int| 0 <= i < old(buf).len() ==> 0 <= #[trigger] old(buf)[i] <= old(self).max,
        ensures
            r matches Ok(_) ==> final(self).wf(),
            final(self).max == old(self).max,
            final(buf).len() == old(buf).len(),
            forall|i: int| 0 <= i < final(buf).len() ==> 0 <= #[trigger] final(buf)[i] <= final(self).max,
    {
        let stride = size + 2;
        let mut pair: usize = 0;
        while pair < 6
            invariant
                self.wf(),
                self.max == old(self).max,
                g.wf(),
                1 <= size <= 1024,
                stride == size + 2,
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
            let rows = [a * stride, b * stride];
            // Each new line takes its edge cells from the line above.
            let mut which: usize = 0;
            while which < 2
                invariant
                    buf.len() == 18 * stride,
                    stride == size + 2,
                    1 <= size <= 1024,
                    2 * stride <= rows[0],
                    2 * stride <= rows[1],
                    rows[0] + stride <= buf.len(),
                    rows[1] + stride <= buf.len(),
                    forall|i: int| 0 <= i < buf.len() ==> 0 <= #[trigger] buf[i] <= self.max,
                decreases 2 - which,
            {
                let cur = rows[which];
                let first = buf[cur - stride + 1];
                let last = buf[cur - 2];
                buf.set(cur, first);
                buf.set(cur + stride - 1, last);
                which += 1;
            }
            let mut even: usize = 0;
            while even < size + 8
                invariant
                    even <= size + 9,
                    buf.len() == old(buf).len(),
                    self.wf(),
                    self.max == old(self).max,
                    g.wf(),
                    pair < 6,
                    1 <= size <= 1024,
                    stride == size + 2,
                    buf.len() == 18 * stride,
                    2 * stride <= rows[0],
                    2 * stride <= rows[1],
                    rows[0] + stride <= buf.len(),
                    rows[1] + stride <= buf.len(),
                    forall|i: int| 0 <= i < buf.len() ==> 0 <= #[trigger] buf[i] <= self.max,
                decreases size + 9 - even,
            {
                if even < size {
                    match self.position(g, pair, 0, even, buf, stride, rows) {
                        Ok(()) => {},
                        Err(e) => return Err(e),
                    }
                }
                if even >= 7 && even - 7 < size {
                    match self.position(g, pair, 1, even - 7, buf, stride, rows) {
                        Ok(()) => {},
                        Err(e) => return Err(e),
                    }
                }
                even += 2;
            }
            pair += 1;
        }
        Ok(())
    }
}

/// Where row `y` (of a group's six), column `x` of the stripe sits in the colour-vector buffer.
fn place(xtrans: bool, y: usize, x: usize, stride: usize) -> (at: usize)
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

/// One stripe of `width` (at most 768) columns and `height` rows at `bits` (12, 14 or 16) a
/// sample, each six-row group at the quantizer `quantizers` gives it (0 without): its samples
/// and how many of its rows they are. On damage, the rows decoded before it (each group is
/// checked only as a whole).
pub fn stripe(
    bytes: &[u8],
    quantizers: Option<&[u8]>,
    width: usize,
    height: usize,
    bits: u32,
    xtrans: bool,
) -> (r: Result<(Vec<u16>, usize), Fault>)
    requires
        width <= 768,
        12 <= bits <= 16,
{
    let size: usize = if xtrans { BLOCK * 2 / 3 } else { BLOCK / 2 };
    let stride = size + 2;
    proof {
        assert(1 <= (1u32 << bits) <= 65536) by (bit_vector) requires 12 <= bits <= 16;
    }
    let max = (1u32 << bits) - 1;
    let s0 = seed(max, 0);
    let mut fine = filled(FINE, s0);
    let s1 = seed(max, 1);
    let s2 = seed(max, 2);
    let mut i: usize = 30;
    while i < FINE
        invariant
            fine.len() == FINE,
            forall|j: int| 0 <= j < FINE ==> (#[trigger] fine[j]).wf(),
            s1.wf(),
            s2.wf(),
        decreases FINE - i,
    {
        fine.set(i, if i < 60 { s1 } else { s2 });
        i += 1;
    }
    let mut coder = Coder { reader: Bits::new(bytes), states: filled(STATES, s0), fine, max, xtrans };
    let mut last_near: Option<u32> = None;
    let mut group = Group::new(0, max, bits);
    let n = match height.checked_mul(width) {
        Some(n) => n,
        None => return Err(Fault::Large),
    };
    // a capacity hint only: the stripe's declared height is the file's word, so the reservation
    // is capped at a sample per bit of the stripe's real bytes (all stripes reserve in parallel;
    // a one-byte stripe must not take 2 GiB)
    let bits_held = if bytes.len() > usize::MAX / 8 { usize::MAX } else { bytes.len() * 8 };
    let cap = n.min(bits_held);
    let mut output: Vec<u16> = Vec::with_capacity(cap);
    let mut place_at: Vec<usize> = Vec::with_capacity(6 * width);
    let mut y: usize = 0;
    while y < 6
        invariant
            place_at.len() == y * width,
            y <= 6,
            width <= 768,
            stride == if xtrans { 514usize } else { 386usize },
            forall|j: int| 0 <= j < place_at.len() ==> #[trigger] place_at[j] < 18 * stride,
        decreases 6 - y,
    {
        let mut x: usize = 0;
        while x < width
            invariant
                place_at.len() == y * width + x,
                y < 6,
                x <= width,
                width <= 768,
                stride == if xtrans { 514usize } else { 386usize },
                forall|j: int| 0 <= j < place_at.len() ==> #[trigger] place_at[j] < 18 * stride,
            decreases width - x,
        {
            place_at.push(place(xtrans, y, x, stride));
            x += 1;
        }
        proof {
            assert((y + 1) * width == y * width + width) by (nonlinear_arith);
        }
        y += 1;
    }
    let mut buf = filled(18 * stride, 0i32);
    let mut index: usize = 0;
    while index < height / 6
        invariant
            coder.wf(),
            coder.max == max,
            max <= 65535,
            group.wf(),
            12 <= bits <= 16,
            stride == size + 2,
            size == if xtrans { 512usize } else { 384usize },
            buf.len() == 18 * stride,
            forall|j: int| 0 <= j < buf.len() ==> 0 <= #[trigger] buf[j] <= max,
            forall|j: int| 0 <= j < place_at.len() ==> #[trigger] place_at[j] < 18 * stride,
        decreases height / 6 - index,
    {
        let near: u32 = match quantizers {
            Some(q) => {
                if index >= q.len() {
                    return Err(Fault::Quantizer);
                }
                q[index] as u32
            },
            None => 0,
        };
        let changed = match last_near {
            Some(last) => last != near,
            None => true,
        };
        if changed {
            coder.reset(near);
            group = Group::new(near, max, bits);
            last_near = Some(near);
        }
        if coder.group(&group, &mut buf, size).is_err() {
            return Ok((output, index * 6));
        }
        let mut j: usize = 0;
        while j < place_at.len()
            invariant
                buf.len() == 18 * stride,
                forall|i: int| 0 <= i < place_at.len() ==> #[trigger] place_at[i] < 18 * stride,
            decreases place_at.len() - j,
        {
            output.push(buf[place_at[j]] as u16);
            j += 1;
        }
        // the last two rows of each colour are the next group's rows above
        let mut c: usize = 0;
        while c < 3
            invariant
                buf.len() == 18 * stride,
                stride == size + 2,
                forall|i: int| 0 <= i < buf.len() ==> 0 <= #[trigger] buf[i] <= max,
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
                    buf.len() == 18 * stride,
                    from + 2 * stride <= buf.len(),
                    to + 2 * stride <= buf.len(),
                    to < from,
                    forall|i: int| 0 <= i < buf.len() ==> 0 <= #[trigger] buf[i] <= max,
                decreases 2 * stride - k,
            {
                let v = buf[from + k];
                buf.set(to + k, v);
                k += 1;
            }
            c += 1;
        }
        index += 1;
    }
    Ok((output, height))
}

} // verus!
