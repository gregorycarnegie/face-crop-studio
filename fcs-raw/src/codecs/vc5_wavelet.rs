//! VC-5's inverse wavelet, its rows in parallel. tools/verus checks the filters over a row:
//! every read and write lies in its slice and no filter overflows, whatever the coefficients.
// Verus takes neither range patterns nor `?`; it reads plain comparisons and matches.
#![allow(
    clippy::manual_range_contains,
    clippy::manual_clamp,
    clippy::too_many_arguments
)]

#[cfg(not(verus_only))]
use rayon::prelude::*;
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

/// The vertical inverse at row `r` of `n`: `even` and `odd`, the lines above and below it, from
/// the lowpass rows at `pick(r, n)` and the highpass row. Nothing unless all are as long.
pub fn vertical(
    a: &[i16],
    b: &[i16],
    c: &[i16],
    high: &[i16],
    r: usize,
    n: usize,
    even: &mut [i16],
    odd: &mut [i16],
)
    requires
        r < n,
    ensures
        final(even).len() == old(even).len(),
        final(odd).len() == old(odd).len(),
{
    let w = even.len();
    if a.len() != w || b.len() != w || c.len() != w || high.len() != w || odd.len() != w {
        return;
    }
    let mut x: usize = 0;
    while x < w
        invariant
            r < n,
            a.len() == w,
            b.len() == w,
            c.len() == w,
            high.len() == w,
            even.len() == w,
            odd.len() == w,
            w == old(even).len(),
            w == old(odd).len(),
        decreases w - x,
    {
        let (e, o) = taps(a[x] as i32, b[x] as i32, c[x] as i32, high[x] as i32, r, n);
        even[x] = clamp_pixel(half(e));
        odd[x] = clamp_pixel(half(o));
        x += 1;
    }
}

/// The horizontal inverse of a line: its low and high halves into `out`, whose length is
/// twice theirs or one less. Nothing unless the lengths fit and the halves have the three
/// columns the filter reads.
pub fn horizontal(low: &[i16], high: &[i16], out: &mut [i16], descale: bool)
    ensures
        final(out).len() == old(out).len(),
{
    let w = low.len();
    let ow = out.len();
    if w < 3 || high.len() != w || w > usize::MAX / 2 || ow > 2 * w || 2 * w > ow + 1 {
        return;
    }
    let mut c: usize = 0;
    while c < w
        invariant
            3 <= w <= usize::MAX / 2,
            low.len() == w,
            high.len() == w,
            out.len() == ow,
            ow == old(out).len(),
            2 * w <= ow + 1,
        decreases w - c,
    {
        // The columns between the first and last share one filter: a loop without a test.
        let ghost start = c;
        while 1 <= c && c < w - 1
            invariant
                3 <= w <= usize::MAX / 2,
                start <= c <= w - 1,
                low.len() == w,
                high.len() == w,
                out.len() == ow,
                ow == old(out).len(),
                2 * w <= ow + 1,
            decreases w - c,
        {
            let (a, b, d) = (low[c - 1] as i32, low[c] as i32, low[c + 1] as i32);
            let (even, odd) = taps(a, b, d, high[c] as i32, c, w);
            out[2 * c] = finish(even, descale);
            out[2 * c + 1] = finish(odd, descale);
            c += 1;
        }
        let (i0, i1, i2) = pick(c, w);
        let (a, b, d) = (low[i0] as i32, low[i1] as i32, low[i2] as i32);
        let (even, odd) = taps(a, b, d, high[c] as i32, c, w);
        out[2 * c] = finish(even, descale);
        if 2 * c + 1 < ow {
            out[2 * c + 1] = finish(odd, descale);
        }
        c += 1;
    }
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

/// The SDK's `InvertSpatialQuant16s` (or its `Descale` twin) on dequantised bands of `w` x
/// `h`: the vertical inverse, then the horizontal into `ow` x `oh`.
#[cfg(not(verus_only))]
pub struct Inverse<'a> {
    bands: [&'a [i16]; 4],
    size: (usize, usize),
    out: (usize, usize),
    descale: bool,
}

#[cfg(not(verus_only))]
impl<'a> Inverse<'a> {
    /// `None` unless the bands hold `w * h` values, `w` and `h` are at least 3, and the output
    /// is the level above (`ow` is `2 * w` or one less, `oh` at most `2 * h`).
    pub fn new(
        bands: [&'a [i16]; 4],
        (w, h): (usize, usize),
        (ow, oh): (usize, usize),
        descale: bool,
    ) -> Option<Self> {
        let n = w.checked_mul(h)?;
        if w < 3 || h < 3 || bands.iter().any(|band| band.len() != n) {
            return None;
        }
        if ow > 2 * w || 2 * w > ow + 1 || oh > 2 * h {
            return None;
        }
        Some(Self {
            bands,
            size: (w, h),
            out: (ow, oh),
            descale,
        })
    }

    /// Rows `2 * r` and the next of the output into `out`, which may lack the last. `lines` is
    /// for its own use.
    pub fn pair(&self, r: usize, lines: &mut Vec<i16>, out: &mut [i16]) {
        let ([ll, lh, hl, hh], (w, h)) = (self.bands, self.size);
        lines.resize(4 * w, 0);
        let (even, odd) = lines.split_at_mut(2 * w);
        let ((even_low, even_high), (odd_low, odd_high)) =
            (even.split_at_mut(w), odd.split_at_mut(w));
        let row = |r: usize| r * w..(r + 1) * w;
        let (i0, i1, i2) = pick(r, h);
        for (low, high, even, odd) in [(ll, hl, even_low, odd_low), (lh, hh, even_high, odd_high)] {
            let [a, b, c] = [i0, i1, i2].map(|i| &low[row(i)]);
            vertical(a, b, c, &high[row(r)], r, h, even, odd);
        }
        for (out, line) in out.chunks_mut(self.out.0).zip(lines.chunks(2 * w)) {
            let (low, high) = line.split_at(w);
            horizontal(low, high, out, self.descale);
        }
    }

    /// The whole output.
    pub fn all(&self) -> Option<Vec<i16>> {
        let (ow, oh) = self.out;
        let mut out = vec![0; ow.checked_mul(oh)?];
        out.par_chunks_mut(2 * ow)
            .enumerate()
            .for_each_init(Vec::new, |lines, (r, out)| self.pair(r, lines, out));
        Some(out)
    }
}
