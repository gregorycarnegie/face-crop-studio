//! VC-5's inverse wavelet, checked by tools/verus: every band read and every output write
//! lies in its slice and no filter overflows, whatever geometry it is handed (a level that
//! does not fit the one above it is refused).
// Verus takes neither range patterns nor `?`; it reads plain comparisons and matches.
#![allow(
    clippy::manual_range_contains,
    clippy::manual_clamp,
    clippy::question_mark,
    clippy::too_many_arguments
)]

use vstd::prelude::*;

verus! {

/// The three lowpass positions the inverse filter reads at `r` of `n`: the first and last
/// have their own.
pub fn pick(r: usize, n: usize) -> (p: (usize, usize, usize))
    requires
        3 <= n,
        r < n,
    ensures
        p.0 < n,
        p.1 < n,
        p.2 < n,
{
    if r == 0 {
        (0, 1, 2)
    } else if r == n - 1 {
        (r, r - 1, r - 2)
    } else {
        (r - 1, r, r + 1)
    }
}

pub open spec fn small(v: i32) -> bool {
    -32768 <= v <= 32767
}

/// The even and odd outputs of the inverse three-tap filter at `r` of `n`, from the
/// lowpass values at `pick(r, n)` and the highpass value, before the final halving.
pub fn taps(a: i32, b: i32, c: i32, high: i32, r: usize, n: usize) -> (o: (i32, i32))
    requires
        r < n,
        small(a),
        small(b),
        small(c),
        small(high),
    ensures
        -110000 <= o.0 <= 110000,
        -110000 <= o.1 <= 110000,
{
    if r == 0 || r + 1 == n {
        let (x, y) = (11 * a - 4 * b + c + 4, 5 * a + 4 * b - c + 4);
        proof {
            assert(-65538 <= (x >> 3u32) <= 65538) by (bit_vector)
                requires
                    -524300 <= x <= 524300,
            ;
            assert(-65538 <= (y >> 3u32) <= 65538) by (bit_vector)
                requires
                    -524300 <= y <= 524300,
            ;
        }
        let (x, y) = (x >> 3u32, y >> 3u32);
        if r == 0 {
            (x + high, y - high)
        } else {
            (y + high, x - high)
        }
    } else {
        let (x, y) = (a - c + 4, c - a + 4);
        proof {
            assert(-8194 <= (x >> 3u32) <= 8194) by (bit_vector)
                requires
                    -65540 <= x <= 65540,
            ;
            assert(-8194 <= (y >> 3u32) <= 8194) by (bit_vector)
                requires
                    -65540 <= y <= 65540,
            ;
        }
        ((x >> 3u32) + b + high, (y >> 3u32) + b - high)
    }
}

fn clamp_pixel(v: i32) -> (p: i16) {
    if v < -32768 {
        -32768
    } else if v > 32767 {
        32767
    } else {
        v as i16
    }
}

/// Half of `v`, rounding down.
fn half(v: i32) -> (h: i32)
    requires
        -110000 <= v <= 110000,
    ensures
        -55000 <= h <= 55000,
{
    proof {
        assert(-55000 <= (v >> 1u32) <= 55000) by (bit_vector)
            requires
                -110000 <= v <= 110000,
        ;
    }
    v >> 1u32
}

/// The SDK's `InvertSpatialQuant16s` (or its `Descale` twin) on dequantised bands of `w` x
/// `h`: the vertical inverse, then the horizontal into `ow` x `oh`. `None` unless the bands
/// hold `w * h` values, `w` and `h` are at least 3, and the output is the level above
/// (`ow` is `2 * w` or one less, `oh` at most `2 * h`).
pub fn invert(
    ll: &[i16],
    lh: &[i16],
    hl: &[i16],
    hh: &[i16],
    w: usize,
    h: usize,
    ow: usize,
    oh: usize,
    descale: bool,
) -> (out: Option<Vec<i16>>)
    ensures
        out matches Some(v) ==> v.len() == ow * oh,
{
    let n = match w.checked_mul(h) {
        Some(n) => n,
        None => return None,
    };
    if w < 3 || h < 3 || ll.len() != n || lh.len() != n || hl.len() != n || hh.len() != n {
        return None;
    }
    proof {
        assert(w <= n / 3) by (nonlinear_arith)
            requires
                n == w * h,
                3 <= h,
        ;
        assert(h <= n / 3) by (nonlinear_arith)
            requires
                n == w * h,
                3 <= w,
        ;
    }
    if ow > 2 * w || 2 * w > ow + 1 || oh > 2 * h {
        return None;
    }
    let total = match ow.checked_mul(oh) {
        Some(t) => t,
        None => return None,
    };
    let mut out = zeros(total);
    // The vertical inverse of a row: low and high halves of its even then its odd line.
    let (mut even_low, mut odd_low) = (zeros(w), zeros(w));
    let (mut even_high, mut odd_high) = (zeros(w), zeros(w));
    let mut r: usize = 0;
    while r < h
        invariant
            3 <= w,
            3 <= h,
            h <= n / 3,
            n == w * h,
            ll.len() == n,
            lh.len() == n,
            hl.len() == n,
            hh.len() == n,
            ow <= 2 * w,
            2 * w <= ow + 1,
            oh <= 2 * h,
            total == ow * oh,
            out.len() == total,
            even_low.len() == w,
            odd_low.len() == w,
            even_high.len() == w,
            odd_high.len() == w,
        decreases h - r,
    {
        let (i0, i1, i2) = pick(r, h);
        let mut c: usize = 0;
        while c < w
            invariant
                3 <= w,
                3 <= h,
                n == w * h,
                ll.len() == n,
                lh.len() == n,
                hl.len() == n,
                hh.len() == n,
                r < h,
                i0 < h,
                i1 < h,
                i2 < h,
                even_low.len() == w,
                odd_low.len() == w,
                even_high.len() == w,
                odd_high.len() == w,
            decreases w - c,
        {
            proof {
                assert(i0 * w + c < n) by (nonlinear_arith)
                    requires
                        i0 < h,
                        c < w,
                        n == w * h,
                ;
                assert(i1 * w + c < n) by (nonlinear_arith)
                    requires
                        i1 < h,
                        c < w,
                        n == w * h,
                ;
                assert(i2 * w + c < n) by (nonlinear_arith)
                    requires
                        i2 < h,
                        c < w,
                        n == w * h,
                ;
                assert(r * w + c < n) by (nonlinear_arith)
                    requires
                        r < h,
                        c < w,
                        n == w * h,
                ;
            }
            let (even, odd) = taps(
                ll[i0 * w + c] as i32,
                ll[i1 * w + c] as i32,
                ll[i2 * w + c] as i32,
                hl[r * w + c] as i32,
                r,
                h,
            );
            even_low.set(c, clamp_pixel(half(even)));
            odd_low.set(c, clamp_pixel(half(odd)));
            let (even, odd) = taps(
                lh[i0 * w + c] as i32,
                lh[i1 * w + c] as i32,
                lh[i2 * w + c] as i32,
                hh[r * w + c] as i32,
                r,
                h,
            );
            even_high.set(c, clamp_pixel(half(even)));
            odd_high.set(c, clamp_pixel(half(odd)));
            c += 1;
        }
        let mut part: usize = 0;
        while part < 2
            invariant
                3 <= w,
                r < h,
                h <= usize::MAX / 3,
                ow <= 2 * w,
                2 * w <= ow + 1,
                oh <= 2 * h,
                total == ow * oh,
                out.len() == total,
                even_low.len() == w,
                odd_low.len() == w,
                even_high.len() == w,
                odd_high.len() == w,
            decreases 2 - part,
        {
            let y = 2 * r + part;
            if y < oh {
                proof {
                    assert((y + 1) * ow <= total) by (nonlinear_arith)
                        requires
                            y < oh,
                            total == ow * oh,
                    ;
                    assert((y + 1) * ow == y * ow + ow) by (nonlinear_arith);
                }
                let at = y * ow;
                let (low, high) = if part == 0 {
                    (&even_low, &even_high)
                } else {
                    (&odd_low, &odd_high)
                };
                let mut c: usize = 0;
                while c < w
                    invariant
                        3 <= w,
                        part < 2,
                        ow <= 2 * w,
                        2 * w <= ow + 1,
                        at + ow <= total,
                        out.len() == total,
                        low.len() == w,
                        high.len() == w,
                    decreases w - c,
                {
                    let (i0, i1, i2) = pick(c, w);
                    let (even, odd) = taps(
                        low[i0] as i32,
                        low[i1] as i32,
                        low[i2] as i32,
                        high[c] as i32,
                        c,
                        w,
                    );
                    out.set(at + 2 * c, finish(even, descale));
                    if 2 * c + 1 < ow {
                        out.set(at + 2 * c + 1, finish(odd, descale));
                    }
                    c += 1;
                }
            }
            part += 1;
        }
        r += 1;
    }
    Some(out)
}

fn zeros(n: usize) -> (v: Vec<i16>)
    ensures
        v.len() == n,
{
    let mut v: Vec<i16> = Vec::with_capacity(n);
    while v.len() < n
        invariant
            v.len() <= n,
        decreases n - v.len(),
    {
        v.push(0);
    }
    v
}

/// A horizontal output: doubled when descaling, else halved into 14 bits.
fn finish(v: i32, descale: bool) -> i16
    requires
        -110000 <= v <= 110000,
{
    if descale {
        clamp_pixel(v * 2)
    } else {
        let h = half(v);
        if h < 0 {
            0
        } else if h > 16383 {
            16383
        } else {
            h as i16
        }
    }
}

} // verus!
