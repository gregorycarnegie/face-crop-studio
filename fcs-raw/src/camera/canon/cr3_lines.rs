//! CR3's entropy coding (Canon's CRX): a Rice-coded bit reader and the line decoders of
//! its subbands and QP maps, checked by tools/verus. Every count, run and code comes from
//! the file: no read or write leaves its line, no arithmetic overflows, and the Rice
//! parameter stays at 15 or below whatever the bits say.

// Verus takes no `?` where a loop is; it reads plain matches.
#![allow(clippy::question_mark)]

#[allow(unused_imports)]
use vstd::bits::*;
use vstd::prelude::*;

use crate::bits::msb::eight;

verus! {

/// A Rice code's unary length at or past which a raw value follows (section 5.2).
pub const ESCAPE: u32 = 41;
/// The raw value's width after an escape.
pub const ESCAPE_BITS: u32 = 21;
/// The QP map's escape and raw width (section 7.3).
pub const QP_ESCAPE: u32 = 23;
/// The QP map's raw width after an escape.
pub const QP_ESCAPE_BITS: u32 = 8;
/// Bytes the reader may run past the end of its data, reading zeros.
pub const SLACK: usize = 9;

/// A subband's bits, most significant first, reading as 0 past the end.
#[derive(Clone, Copy)]
pub struct Bits<'a> {
    /// The subband's bytes.
    pub data: &'a [u8],
    /// Bytes taken into `buf` (past the end it stops nine on).
    pub at: usize,
    /// Bits not yet consumed, from the top.
    pub buf: u64,
    /// How many bits of `buf` are not yet consumed.
    pub have: u32,
}

impl<'a> Bits<'a> {
    /// The reader's bookkeeping holds.
    pub open spec fn wf(&self) -> bool {
        &&& self.data.len() <= usize::MAX / 16
        &&& self.at <= self.data.len() + SLACK
        &&& self.have <= 64
        &&& self.have <= 8 * self.at
    }

    /// A reader at the start of `data`; data too long to count its bits reads as empty.
    pub fn new(data: &'a [u8]) -> (b: Self)
        ensures
            b.wf(),
    {
        let data: &'a [u8] = if data.len() <= usize::MAX / 16 { data } else { &[] };
        Self { data, at: 0, buf: 0, have: 0 }
    }

    #[inline(always)]
    fn refill(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).have > 56,
            final(self).data == old(self).data,
            final(self).at >= old(self).at,
            old(self).have <= 56 && old(self).at < old(self).data.len() + SLACK
                ==> final(self).at > old(self).at,
    {
        let (c, p) = (self.have, self.at);
        if c < 64 && p + 8 <= self.data.len() {
            // Eight bytes in reach: one load. Of byte `k`, only its top bits land in `buf`,
            // under `have`, where the next fill ORs the same byte again.
            let d = self.data;
            let word = eight(d, p);
            let k = (64 - c) / 8;
            self.buf |= word >> (c as u64);
            self.at = p + k as usize;
            self.have = c + 8 * k;
        } else {
            // A copy goes by address, that the reader itself may stay in registers.
            let mut end = *self;
            end.refill_at_end();
            *self = end;
        }
    }

    /// [`Bits::refill`] a byte at a time.
    #[inline(never)]
    fn refill_at_end(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).have > 56,
            final(self).data == old(self).data,
            final(self).at >= old(self).at,
            old(self).have <= 56 && old(self).at < old(self).data.len() + SLACK
                ==> final(self).at > old(self).at,
    {
        while self.have <= 56
            invariant
                self.wf(),
                self.data == old(self).data,
                self.at >= old(self).at,
                self.at == old(self).at ==> self.have == old(self).have
                    || self.at == self.data.len() + SLACK,
            decreases 64 - self.have,
        {
            let byte: u8 = if self.at < self.data.len() { self.data[self.at] } else { 0 };
            if self.at < self.data.len() + SLACK {
                self.at += 1;
            }
            self.buf |= (byte as u64) << ((56 - self.have) as u64);
            self.have += 8;
        }
    }

    /// The next `n` bits as a number.
    pub fn bits(&mut self, n: u32) -> (v: u32)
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
        self.refill();
        let buf = self.buf;
        let v = (buf >> ((64 - n) as u64)) as u32;
        proof {
            assert(n < 32 ==> ((buf >> ((64 - n) as u64)) as u32) < (1u32 << n)) by (bit_vector)
                requires 1 <= n <= 32;
        }
        self.buf <<= n as u64;
        self.have -= n;
        v
    }

    /// Zeros up to the next 1, which is consumed; gives up a few bytes past the end.
    pub fn zeros(&mut self) -> (q: u32)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).data == old(self).data,
    {
        let mut q: u32 = 0;
        loop
            invariant
                self.wf(),
                self.data == old(self).data,
            decreases self.data.len() + SLACK - self.at + if self.have > 0 { 1int } else { 0int },
        {
            self.refill();
            let lz = self.buf.leading_zeros();
            if lz < self.have {
                self.buf = (self.buf << (lz as u64)) << 1u64;
                self.have -= lz + 1;
                return q.saturating_add(lz);
            }
            q = q.saturating_add(self.have);
            self.buf = 0;
            self.have = 0;
            if self.at > self.data.len() + 8 {
                return q;
            }
        }
    }

    /// Whether more bits were consumed than the data holds.
    pub fn overran(&self) -> bool
        requires
            self.wf(),
    {
        self.at * 8 - self.have as usize > self.data.len() * 8
    }

    /// The Rice code with escape (section 5.2).
    pub fn code(&mut self, k: u32, escape: u32, raw: u32) -> (v: u32)
        requires
            old(self).wf(),
            k <= 15,
            1 <= escape <= 64,
            raw <= 21,
        ensures
            final(self).wf(),
            final(self).data == old(self).data,
            v < 1u32 << 21,
    {
        let q = self.zeros();
        if q >= escape {
            let v = self.bits(raw);
            proof {
                assert((1u32 << raw) <= (1u32 << 21)) by (bit_vector)
                    requires raw <= 21;
            }
            v
        } else {
            let low = self.bits(k);
            let v = (q << k) | low;
            proof {
                assert((q << k) | low < (1u32 << 21)) by (bit_vector)
                    requires q < 64, k <= 15, low < (1u32 << k);
            }
            v
        }
    }
}

/// The next code with a subband's escape, and the reader after it. In and out by value,
/// that the caller may keep the reader in registers.
#[inline(never)]
fn far_code(bits: Bits<'_>, k: u32) -> (r: (Bits<'_>, u32))
    requires
        bits.wf(),
        k <= 15,
    ensures
        r.0.wf(),
        r.0.data == bits.data,
        r.1 < 1u32 << 21,
{
    let mut bits = bits;
    let v = bits.code(k, ESCAPE, ESCAPE_BITS);
    (bits, v)
}

/// A Rice code of parameter `k` at the top of `buf`, `have` bits of which are good, and those
/// after it; `None` for an escape or a code not all there.
#[inline(always)]
fn near_code(buf: u64, have: u32, k: u32) -> (r: Option<(u64, u32, u32)>)
    requires
        have <= 64,
        k <= 15,
    ensures
        r matches Some(r) ==> r.1 <= have && r.2 < 1u32 << 21,
{
    let lz = buf.leading_zeros();
    if lz >= ESCAPE || lz + 1 + k > have {
        return None;
    }
    let rest = (buf << (lz as u64)) << 1u64;
    // Two shifts: `k` may be 0.
    let low = ((rest >> 1u64) >> ((63 - k) as u64)) as u32;
    proof {
        assert((((rest >> 1u64) >> ((63 - k) as u64)) as u32) < (1u32 << k)) by (bit_vector)
            requires k <= 15;
        assert((lz << k) | low < (1u32 << 21)) by (bit_vector)
            requires lz < 64, k <= 15, low < (1u32 << k);
    }
    Some((rest << (k as u64), have - lz - 1 - k, (lz << k) | low))
}

/// A code as a signed value: even codes up, odd ones down.
pub fn signed(code: u32) -> i32 {
    let low: i32 = if code & 1u32 == 1 { -1 } else { 0 };
    ((code >> 1u32) as i32) ^ low
}

/// The Rice parameter's adaptation to `c`, unclamped (section 5.4).
pub fn adapt(k: u32, c: u32) -> (r: u32)
    requires
        k <= 17,
    ensures
        r <= k + 2,
{
    // In halves of `1 << k`: under one it falls, from six it rises, from twelve by two.
    let t = ((c as u64) << 1u64) >> (k as u64);
    k.saturating_sub((t == 0) as u32) + (t >= 6) as u32 + (t >= 12) as u32
}

/// JPEG-LS's median-edge predictor.
pub open spec fn med_spec(a: i32, b: i32, cc: i32) -> i32 {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    if cc >= hi {
        lo
    } else if cc <= lo {
        hi
    } else {
        (a + b - cc) as i32
    }
}

/// [`med_spec`] as a clamp, which has no branch to guess: which way its cases go is noise.
#[inline(always)]
pub fn med(a: i32, b: i32, cc: i32) -> (m: i32)
    ensures
        m == med_spec(a, b, cc),
{
    let (lo, hi) = if a < b { (a as i64, b as i64) } else { (b as i64, a as i64) };
    let t = a as i64 + b as i64 - cc as i64;
    let t = if t > lo { t } else { lo };
    let t = if t < hi { t } else { hi };
    t as i32
}

/// `(v + |2 (d - b)|) / 2`, the code blended with the line above's gradient.
pub fn blend(v: u32, d: i32, b: i32) -> u32 {
    let g = d.wrapping_sub(b).wrapping_mul(2) as i64;
    let a: u64 = if g < 0 { (-g) as u64 } else { g as u64 };
    ((v as u64 + a) >> 1u64) as u32
}

/// The run mode's step per state, as a power of two (section 5.5): 0 0 0 0 1 1 1 1 2 2 2
/// 2 3 3 3 3 4 4 5 5 6 6 7 7 8 9 10 11 12 13 14 15.
pub fn run_bits(s: usize) -> (b: u32)
    requires
        s <= 31,
    ensures
        b <= 15,
{
    if s < 16 {
        (s / 4) as u32
    } else if s < 24 {
        ((s - 8) / 2) as u32
    } else {
        (s - 16) as u32
    }
}

/// A run of up to `remaining` repeats (section 5.5) from the run mode's state `s`; `None`
/// when it passes the end.
fn run_of(bits: &mut Bits, s: &mut usize, remaining: usize) -> (r: Option<usize>)
    requires
        old(bits).wf(),
        *old(s) <= 31,
        remaining <= usize::MAX / 4,
    ensures
        final(bits).wf(),
        final(bits).data == old(bits).data,
        *final(s) <= 31,
        r matches Some(n) ==> n <= remaining,
{
    if bits.bits(1) == 0 {
        return Some(0);
    }
    let mut n: usize = 1;
    if n > remaining {
        return Some(remaining);
    }
    loop
        invariant
            bits.wf(),
            bits.data == old(bits).data,
            *s <= 31,
            n <= remaining,
            remaining <= usize::MAX / 4,
        decreases remaining - n,
    {
        if bits.bits(1) != 1 {
            break;
        }
        let step = run_bits(*s);
        proof {
            assert(1 <= (1usize << step) <= 32768) by (bit_vector)
                requires step <= 15;
        }
        n += 1usize << step;
        if n > remaining {
            return Some(remaining);
        }
        *s = if *s < 31 { *s + 1 } else { 31 };
        if n == remaining {
            return Some(n);
        }
    }
    if n < remaining {
        let step = run_bits(*s);
        let more = bits.bits(step);
        proof {
            assert(more < 32768) by (bit_vector)
                requires more < (1u32 << step), step <= 15;
        }
        n += more as usize;
        *s = (*s).saturating_sub(1);
        if n > remaining {
            return None;
        }
    }
    Some(n)
}

/// The next code of parameter `k`, and the reader after it.
#[inline(always)]
fn next_code(bits: Bits<'_>, k: u32) -> (r: (Bits<'_>, u32))
    requires
        bits.wf(),
        k <= 15,
    ensures
        r.0.wf(),
        r.0.data == bits.data,
        r.1 < 1u32 << 21,
{
    let data = bits.data;
    let (mut at, mut buf, mut have) = (bits.at, bits.buf, bits.have);
    if have < 64 && at + 8 <= data.len() {
        // Every time, however many are left: a branch on that goes wrong as codes' lengths vary.
        let k = (63 - have) / 8;
        buf |= eight(data, at) >> (have as u64);
        at += k as usize;
        have += 8 * k;
    } else if have < 32 {
        let mut bits = Bits { data, at, buf, have };
        bits.refill();
        at = bits.at;
        buf = bits.buf;
        have = bits.have;
    }
    match near_code(buf, have, k) {
        Some((buf, have, v)) => (Bits { data, at, buf, have }, v),
        None => far_code(Bits { data, at, buf, have }, k),
    }
}

/// `cur[from..from + n] = v`, apart from the loop that needs the registers.
#[inline(never)]
fn repeat(cur: &mut [i32], from: usize, n: usize, v: i32)
    requires
        from + n <= old(cur).len(),
    ensures
        final(cur).len() == old(cur).len(),
{
    let mut i: usize = 0;
    while i < n
        invariant
            from + n <= cur.len(),
            cur.len() == old(cur).len(),
        decreases n - i,
    {
        cur[from + i] = v;
        i += 1;
    }
}

/// A base band's line after its first: `cur[1..=w]` from `prev`, both padded by one on each
/// side, `cur[0]` given. The reader, the Rice parameter and the run state after it, or `None`
/// when a run passes the end of the line.
fn base_line<'a>(
    bits: Bits<'a>,
    k: u32,
    s: usize,
    prev: &[i32],
    cur: &mut [i32],
) -> (r: Option<(Bits<'a>, u32, usize)>)
    requires
        bits.wf(),
        k <= 15,
        s <= 31,
        3 <= old(cur).len() <= usize::MAX / 4 + 2,
        prev.len() == old(cur).len(),
    ensures
        final(cur).len() == old(cur).len(),
        r matches Some(r) ==> r.0.wf() && r.1 <= 15 && r.2 <= 31,
{
    let w = cur.len() - 2;
    // The reader, taken apart to stay in registers.
    let data = bits.data;
    let (mut at, mut buf, mut have) = (bits.at, bits.buf, bits.have);
    let (mut k, mut s) = (k, s);
    // The samples left, above left and above of the next.
    let mut a = cur[0];
    let mut cc = prev[0];
    let mut b = prev[1];
    let mut x: usize = 0;
    while x < w
        invariant
            (Bits { data, at, buf, have }).wf(),
            k <= 15,
            s <= 31,
            x <= w,
            w <= usize::MAX / 4,
            w + 2 == cur.len(),
            cur.len() == old(cur).len(),
            prev.len() == cur.len(),
        decreases w - x,
    {
        let mut d = prev[x + 2];
        let mut pred = med(a, b, cc);
        if (a ^ b) | (a ^ d) == 0 && x + 1 < w {
            let mut bits = Bits { data, at, buf, have };
            let mut state = s;
            let n = match run_of(&mut bits, &mut state, w - x) {
                Some(n) => n,
                None => return None,
            };
            at = bits.at;
            buf = bits.buf;
            have = bits.have;
            s = state;
            repeat(cur, x + 1, n, a);
            x += n;
            if x == w {
                break;
            }
            b = prev[x + 1];
            d = prev[x + 2];
            pred = b;
        }
        let (after, v) = next_code(Bits { data, at, buf, have }, k);
        at = after.at;
        buf = after.buf;
        have = after.have;
        a = pred.wrapping_add(signed(v));
        cur[x + 1] = a;
        let c = if x + 1 < w { blend(v, d, b) } else { v };
        let next = adapt(k, c);
        k = if next < 15 { next } else { 15 };
        cc = b;
        b = d;
        x += 1;
    }
    Some((Bits { data, at, buf, have }, k, s))
}

/// A high-pass band's line, as [`base_line`]; `kp` holds the Rice parameter after each column
/// of the line before, and then of this one.
fn high_line<'a>(
    bits: Bits<'a>,
    k: u32,
    s: usize,
    prev: &[i32],
    cur: &mut [i32],
    kp: &mut [u32],
) -> (r: Option<(Bits<'a>, u32, usize)>)
    requires
        bits.wf(),
        k <= 15,
        s <= 31,
        2 <= old(cur).len() <= usize::MAX / 4 + 2,
        prev.len() == old(cur).len(),
        old(kp).len() == old(cur).len() - 1,
        forall|i: int| 0 <= i < old(kp).len() ==> #[trigger] old(kp)[i] <= 15,
    ensures
        final(cur).len() == old(cur).len(),
        final(kp).len() == old(kp).len(),
        forall|i: int| 0 <= i < final(kp).len() ==> #[trigger] final(kp)[i] <= 15,
        r matches Some(r) ==> r.0.wf() && r.1 <= 15 && r.2 <= 31,
{
    let w = cur.len() - 2;
    let data = bits.data;
    let (mut at, mut buf, mut have) = (bits.at, bits.buf, bits.have);
    let (mut k, mut s) = (k, s);
    let mut a = cur[0];
    let mut x: usize = 0;
    while x < w
        invariant
            (Bits { data, at, buf, have }).wf(),
            k <= 15,
            s <= 31,
            x <= w,
            w <= usize::MAX / 4,
            w + 2 == cur.len(),
            cur.len() == old(cur).len(),
            prev.len() == cur.len(),
            kp.len() == w + 1,
            kp.len() == old(kp).len(),
            forall|i: int| 0 <= i < kp.len() ==> #[trigger] kp[i] <= 15,
        decreases w - x,
    {
        let mut shift: u32 = 0;
        if a | prev[x + 1] | prev[x + 2] == 0 && x + 1 < w {
            let mut bits = Bits { data, at, buf, have };
            let mut state = s;
            let n = match run_of(&mut bits, &mut state, w - x) {
                Some(n) => n,
                None => return None,
            };
            at = bits.at;
            buf = bits.buf;
            have = bits.have;
            s = state;
            repeat(cur, x + 1, n, 0);
            repeat_k(kp, x, n);
            x += n;
            if x == w {
                break;
            }
            shift = 1;
        }
        let (after, v) = next_code(Bits { data, at, buf, have }, k);
        at = after.at;
        buf = after.buf;
        have = after.have;
        proof {
            assert(v < 0x200000) by (bit_vector)
                requires v < 1u32 << 21;
        }
        a = signed(v + shift);
        cur[x + 1] = a;
        let next = adapt(k, v);
        // Past the line above's k by two or more, the parameter rises by one, still under it.
        k = if x + 1 < w && kp[x + 1] > next + 1 {
            next + 1
        } else if next < 15 {
            next
        } else {
            15
        };
        kp[x] = k;
        x += 1;
    }
    Some((Bits { data, at, buf, have }, k, s))
}

/// `kp[from..from + n] = 0`.
#[inline(never)]
fn repeat_k(kp: &mut [u32], from: usize, n: usize)
    requires
        from + n <= old(kp).len(),
        forall|i: int| 0 <= i < old(kp).len() ==> #[trigger] old(kp)[i] <= 15,
    ensures
        final(kp).len() == old(kp).len(),
        forall|i: int| 0 <= i < final(kp).len() ==> #[trigger] final(kp)[i] <= 15,
{
    let mut i: usize = 0;
    while i < n
        invariant
            from + n <= kp.len(),
            kp.len() == old(kp).len(),
            forall|i: int| 0 <= i < kp.len() ==> #[trigger] kp[i] <= 15,
        decreases n - i,
    {
        kp[from + i] = 0;
        i += 1;
    }
}

/// `n` zeros.
fn zeros_of<T: Copy>(n: usize, zero: T) -> (v: Vec<T>)
    ensures
        v.len() == n,
        forall|i: int| 0 <= i < n ==> #[trigger] v[i] == zero,
{
    let mut v = Vec::with_capacity(n);
    while v.len() < n
        invariant
            v.len() <= n,
            forall|i: int| 0 <= i < v.len() ==> #[trigger] v[i] == zero,
        decreases n - v.len(),
    {
        v.push(zero);
    }
    v
}

/// One subband's line decoder: the coder's state and the previous line, padded by one on
/// each side.
pub struct Lines<'a> {
    /// The subband's bits.
    pub bits: Bits<'a>,
    /// The Rice parameter.
    pub k: u32,
    /// The run mode's state.
    pub s: usize,
    /// Coefficients a line.
    pub width: usize,
    /// No line decoded yet.
    pub first: bool,
    /// The line before, padded.
    pub prev: Vec<i32>,
    /// The line being decoded, padded: its coefficients are `cur[1..=width]`.
    pub cur: Vec<i32>,
    /// High-pass bands: the k in force after each column of the previous line.
    pub kp: Vec<u32>,
}

impl<'a> Lines<'a> {
    /// The decoder's state holds.
    pub open spec fn wf(&self) -> bool {
        &&& self.bits.wf()
        &&& self.k <= 15
        &&& self.s <= 31
        &&& self.width <= usize::MAX / 4
        &&& self.prev.len() == self.width + 2
        &&& self.cur.len() == self.width + 2
        &&& self.kp.len() == self.width + 1
        &&& forall|i: int| 0 <= i < self.kp.len() ==> #[trigger] self.kp[i] <= 15
    }

    /// A decoder for lines of `width` coefficients; `None` for a width too large to pad.
    pub fn new(data: &'a [u8], width: usize) -> (l: Option<Self>)
        ensures
            l matches Some(l) ==> l.wf() && l.width == width,
    {
        if width > usize::MAX / 4 {
            return None;
        }
        Some(Self {
            bits: Bits::new(data),
            k: 0,
            s: 0,
            width,
            first: true,
            prev: zeros_of(width + 2, 0i32),
            cur: zeros_of(width + 2, 0i32),
            kp: zeros_of(width + 1, 0u32),
        })
    }

    fn code(&mut self) -> (v: u32)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            v < 1u32 << 21,
            final(self).width == old(self).width,
            final(self).prev == old(self).prev,
            final(self).cur == old(self).cur,
            final(self).kp == old(self).kp,
            final(self).k == old(self).k,
            final(self).s == old(self).s,
    {
        self.bits.code(self.k, ESCAPE, ESCAPE_BITS)
    }

    /// A run of up to `remaining` repeats (section 5.5); `None` when it passes the end.
    pub fn run(&mut self, remaining: usize) -> (r: Option<usize>)
        requires
            old(self).wf(),
            remaining <= usize::MAX / 4,
        ensures
            final(self).wf(),
            r matches Some(n) ==> n <= remaining,
            final(self).width == old(self).width,
            final(self).prev == old(self).prev,
            final(self).cur == old(self).cur,
            final(self).kp == old(self).kp,
            final(self).k == old(self).k,
    {
        run_of(&mut self.bits, &mut self.s, remaining)
    }

    /// The next line of a base band (LL, or a lossless plane's only band): section 5.6.
    /// `None` when a run passes the end of the line.
    pub fn base(&mut self) -> (r: Option<()>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).width == old(self).width,
    {
        core::mem::swap(&mut self.prev, &mut self.cur);
        let w = self.width;
        let mut x: usize = 0;
        if self.first {
            self.cur.set(0, 0);
            while x < w
                invariant
                    self.wf(),
                    w == self.width,
                    w == old(self).width,
                    x <= w,
                decreases w - x,
            {
                if self.cur[x] == 0 {
                    let n = self.run(w - x)?;
                    repeat(&mut self.cur, x + 1, n, 0);
                    x += n;
                    if x == w {
                        break;
                    }
                }
                let v = self.code();
                self.cur.set(x + 1, self.cur[x].wrapping_add(signed(v)));
                let k = adapt(self.k, v);
                self.k = if k < 15 { k } else { 15 };
                x += 1;
            }
        } else {
            self.cur.set(0, self.prev[1]);
            if w > 0 {
                let (bits, k, s) = match base_line(self.bits, self.k, self.s, &self.prev, &mut self.cur) {
                    Some(after) => after,
                    None => return None,
                };
                self.bits = bits;
                self.k = k;
                self.s = s;
            }
        }
        self.cur.set(w + 1, self.cur[w].wrapping_add(1));
        self.first = false;
        Some(())
    }

    /// The next line of a high-pass band: section 5.7. `None` when a run passes the end of
    /// the line.
    pub fn high(&mut self) -> (r: Option<()>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).width == old(self).width,
    {
        core::mem::swap(&mut self.prev, &mut self.cur);
        if self.first {
            let mut i: usize = 0;
            while i < self.prev.len()
                invariant
                    self.wf(),
                    self.width == old(self).width,
                    i <= self.prev.len(),
                decreases self.prev.len() - i,
            {
                self.prev.set(i, 0);
                i += 1;
            }
        }
        self.cur.set(0, 0);
        let (bits, k, s) = match high_line(
            self.bits,
            self.k,
            self.s,
            &self.prev,
            &mut self.cur,
            &mut self.kp,
        ) {
            Some(after) => after,
            None => return None,
        };
        self.bits = bits;
        self.k = k;
        self.s = s;
        self.first = false;
        Some(())
    }
}

/// A v2 tile's QP map, `qw` x `qh` values before their offset (section 7.3), and whether
/// its bits ran out; `None` for a map too large to count.
pub fn qp_values(data: &[u8], qw: usize, qh: usize) -> (r: Option<(Vec<i32>, bool)>)
    ensures
        r matches Some((map, _)) ==> map.len() == qw * qh,
{
    if qw > usize::MAX / 4 {
        return None;
    }
    let total = qw.checked_mul(qh)?;
    let mut bits = Bits::new(data);
    let mut k: u32 = 0;
    let mut map: Vec<i32> = Vec::with_capacity(total);
    let mut prev = zeros_of(qw + 1, 0i32);
    let mut cur = zeros_of(qw + 1, 0i32);
    let mut y: usize = 0;
    while y < qh
        invariant
            bits.wf(),
            k <= 7,
            qw <= usize::MAX / 4,
            total == qw * qh,
            y <= qh,
            map.len() == y * qw,
            prev.len() == qw + 1,
            cur.len() == qw + 1,
        decreases qh - y,
    {
        // A map no values wide has no previous value to start from.
        let c0 = if y == 0 || qw == 0 { 0 } else { prev[1] };
        cur.set(0, c0);
        let mut x: usize = 0;
        while x < qw
            invariant
                bits.wf(),
                k <= 7,
                x <= qw,
                prev.len() == qw + 1,
                cur.len() == qw + 1,
            decreases qw - x,
        {
            let pred = if y == 0 { cur[x] } else { med(cur[x], prev[x + 1], prev[x]) };
            let v = bits.code(k, QP_ESCAPE, QP_ESCAPE_BITS);
            cur.set(x + 1, pred.wrapping_add(signed(v)));
            let c = if y > 0 && x + 1 < qw { blend(v, prev[x + 2], prev[x + 1]) } else { v };
            let a = adapt(k, c);
            k = if a < 7 { a } else { 7 };
            x += 1;
        }
        let mut x: usize = 0;
        while x < qw
            invariant
                x <= qw,
                cur.len() == qw + 1,
                map.len() == y * qw + x,
            decreases qw - x,
        {
            map.push(cur[x + 1]);
            x += 1;
        }
        proof {
            assert((y + 1) * qw == y * qw + qw) by (nonlinear_arith);
            assert((y + 1) * qw <= qh * qw) by (nonlinear_arith)
                requires y < qh;
        }
        core::mem::swap(&mut prev, &mut cur);
        y += 1;
    }
    proof {
        assert(qh * qw == qw * qh) by (nonlinear_arith);
    }
    let overran = bits.overran();
    Some((map, overran))
}

}
