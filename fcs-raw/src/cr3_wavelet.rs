//! CR3's 5/3 synthesis (section 8 of the format description): one level of rows then columns,
//! in parallel. tools/verus checks its lines: every read and every write lies in its slice
//! whatever geometry it is handed, and a line whose bands are too short for it is left as it
//! was. Arithmetic wraps, as release
//! builds do; valid files never come near the `i32` limits.
// Verus takes neither range patterns nor `?`; it reads plain comparisons and matches.
#![allow(
    clippy::manual_range_contains,
    clippy::question_mark,
    clippy::too_many_arguments
)]

#[cfg(not(verus_only))]
use rayon::prelude::*;
use vstd::prelude::*;

verus! {

/// Even-sample step `l - ((a + b + 2) >> 2)`.
fn update(l: i32, a: i32, b: i32) -> i32 {
    l.wrapping_sub(a.wrapping_add(b).wrapping_add(2) >> 2u32)
}

/// Odd-sample step `h + ((a + b) >> 1)`.
fn predict(h: i32, a: i32, b: i32) -> i32 {
    h.wrapping_add(a.wrapping_add(b) >> 1u32)
}

/// The line's own high-pass value `j` (its `n` values from `start`), the last past the end,
/// 0 with none.
fn high_at(high: &[i32], start: usize, n: usize, j: usize) -> i32
    requires
        start + n <= high.len(),
{
    if j < n {
        high[start + j]
    } else if n > 0 {
        high[start + n - 1]
    } else {
        0
    }
}

/// The high-pass value before `i`: before the first, the first stored (the left
/// neighbour's when `start` skips it).
fn high_before(high: &[i32], first: usize, stored: usize, start: usize, n: usize, i: usize) -> i32
    requires
        start + n <= high.len(),
        first + stored <= high.len(),
{
    if i == 0 {
        if stored > 0 {
            high[first]
        } else {
            0
        }
    } else {
        high_at(high, start, n, i - 1)
    }
}

/// Even output `i`, of high-pass values whose first `skip` are the left neighbour's.
fn even(low: &[i32], high: &[i32], skip: usize, i: usize) -> i32
    requires
        i < low.len(),
        skip <= high.len(),
{
    let n = high.len() - skip;
    update(
        low[i],
        high_before(high, 0, high.len(), skip, n, i),
        high_at(high, skip, n, i),
    )
}

/// One line: the whole of `out` from its low-pass and high-pass values, the first of these
/// the left neighbour's when `left`. Mirrored at an edge with no neighbour, continued from
/// the neighbour's coefficients where they are stored. Nothing is written when the low-pass
/// values are fewer than the even outputs or a left neighbour's value is missing.
pub fn line(low: &[i32], high: &[i32], left: bool, out: &mut [i32])
    ensures
        final(out).len() == old(out).len(),
{
    let (m, lw, hw) = (out.len(), low.len(), high.len());
    let skip: usize = if left {
        1
    } else {
        0
    };
    if m == 0 || lw < m - m / 2 || hw < skip {
        return;
    }
    let n = hw - skip;
    let mut here = even(low, high, skip, 0);
    let mut i: usize = 0;
    while i < m / 2
        invariant
            out.len() == m,
            m == old(out).len(),
            lw == low.len(),
            lw >= m - m / 2,
            n == high.len() - skip,
            skip <= high.len(),
            i <= m / 2,
        decreases m / 2 - i,
    {
        let ghost start = i;
        // Between the first and the last, a loop without the edges' tests.
        while i < m / 2 && i + 1 < lw && i + 1 < n
            invariant
                out.len() == m,
                m == old(out).len(),
                lw == low.len(),
                n == high.len() - skip,
                skip <= high.len(),
                start <= i <= m / 2,
            decreases m / 2 - i,
        {
            let h = high[skip + i];
            let next = update(low[i + 1], h, high[skip + i + 1]);
            out[2 * i] = here;
            out[2 * i + 1] = predict(h, here, next);
            here = next;
            i += 1;
        }
        if i < m / 2 {
            let next = if 2 * i + 2 < m {
                even(low, high, skip, i + 1)
            } else {
                here
            };
            out[2 * i] = here;
            out[2 * i + 1] = predict(high_at(high, skip, n, i), here, next);
            here = next;
            i += 1;
        }
    }
    if m % 2 == 1 {
        out[m - 1] = here;
    }
}

/// The high rows above and below low row `i`, of `top` low rows and `bottom` high ones,
/// mirrored at the ends.
#[allow(unused_variables)] // `top` is for the proof.
pub fn beside(i: usize, top: usize, bottom: usize) -> (r: (usize, usize))
    requires
        i < top,
        top <= bottom + 1,
        bottom > 0,
    ensures
        r.0 < bottom,
        r.1 < bottom,
{
    let below = if i < bottom {
        i
    } else {
        bottom - 1
    };
    (if i > 0 {
        i - 1
    } else {
        below
    }, below)
}

/// An even output row from its low row and the high rows beside it; nothing unless all are
/// as long.
pub fn even_row(low: &[i32], above: &[i32], below: &[i32], out: &mut [i32])
    ensures
        final(out).len() == old(out).len(),
{
    let w = out.len();
    if low.len() != w || above.len() != w || below.len() != w {
        return;
    }
    let mut x: usize = 0;
    while x < w
        invariant
            out.len() == w,
            w == old(out).len(),
            low.len() == w,
            above.len() == w,
            below.len() == w,
        decreases w - x,
    {
        out[x] = update(low[x], above[x], below[x]);
        x += 1;
    }
}

/// An odd output row from its high row and the even rows beside it; nothing unless all are as
/// long.
pub fn odd_row(high: &[i32], above: &[i32], below: &[i32], out: &mut [i32])
    ensures
        final(out).len() == old(out).len(),
{
    let w = out.len();
    if high.len() != w || above.len() != w || below.len() != w {
        return;
    }
    let mut x: usize = 0;
    while x < w
        invariant
            out.len() == w,
            w == old(out).len(),
            high.len() == w,
            above.len() == w,
            below.len() == w,
        decreases w - x,
    {
        out[x] = predict(high[x], above[x], below[x]);
        x += 1;
    }
}

} // verus!

/// Low rows of a [`Level`] done together.
#[cfg(not(verus_only))]
const RUN: usize = 16;

/// Runs of low rows to a job at least: every job has buffers of its own to make.
#[cfg(not(verus_only))]
const JOB: usize = 8;

/// One level of 2-D synthesis, rows then columns.
#[cfg(not(verus_only))]
#[derive(Debug)]
pub struct Level<'a> {
    /// LL, HL, LH and HH.
    bands: [&'a [i32]; 4],
    /// How wide the low-pass and the high-pass rows are.
    widths: (usize, usize),
    left: bool,
    /// The samples it gives: columns and rows.
    size: (usize, usize),
}

#[cfg(not(verus_only))]
impl<'a> Level<'a> {
    /// `None` when a band holds fewer rows than the level reads or the output is empty or too
    /// large to address.
    pub fn new(
        bands: [&'a [i32]; 4],
        (lw, hw): (usize, usize),
        left: bool,
        (ow, m): (usize, usize),
    ) -> Option<Self> {
        let (top, bottom) = (m.div_ceil(2), m / 2);
        let sizes = [(top, lw), (top, hw), (bottom, lw), (bottom, hw)];
        for (band, (rows, width)) in bands.iter().zip(sizes) {
            if band.len() < rows.checked_mul(width)? {
                return None;
            }
        }
        (ow.checked_mul(m)? > 0).then_some(Self {
            bands,
            widths: (lw, hw),
            left,
            size: (ow, m),
        })
    }

    /// The samples, row after row.
    pub fn samples(&self) -> Vec<i32> {
        let mut out = vec![0; self.size.0 * self.size.1];
        out.par_chunks_mut(2 * RUN * self.size.0)
            .with_min_len(JOB)
            .enumerate()
            .for_each_init(
                || self.buffer(),
                |buffer, (c, out)| self.run(buffer, c * RUN, out),
            );
        out
    }

    /// The samples into `rows`, each through `store`.
    pub fn store(&self, mut rows: Vec<&mut [u16]>, store: fn(i32) -> u16) {
        let ow = self.size.0;
        rows.truncate(self.size.1);
        rows.par_chunks_mut(2 * RUN)
            .with_min_len(JOB)
            .enumerate()
            .for_each_init(
                || (self.buffer(), vec![0; 2 * RUN * ow]),
                |(buffer, lines), (c, rows)| {
                    let lines = &mut lines[..rows.len() * ow];
                    self.run(buffer, c * RUN, lines);
                    for (row, line) in rows.iter_mut().zip(lines.chunks_exact(ow)) {
                        row.iter_mut().zip(line).for_each(|(o, &v)| *o = store(v));
                    }
                },
            );
    }

    /// Room for [`Level::run`] to work in.
    fn buffer(&self) -> Vec<i32> {
        vec![0; (2 * RUN + 4) * self.size.0]
    }

    /// The output rows of low rows `first` on, up to `RUN` of them, as many as fill `out`.
    fn run(&self, buffer: &mut [i32], first: usize, out: &mut [i32]) {
        let ([ll, hl, lh, hh], (lw, hw), (ow, m)) = (self.bands, self.widths, self.size);
        let (top, bottom) = (m.div_ceil(2), m / 2);
        // The rows' own synthesis: the low ones from `first`, one past the run, and the high
        // ones from `above`.
        let (lows, rest) = buffer.split_at_mut((RUN + 1) * ow);
        let (highs, after) = rest.split_at_mut((RUN + 2) * ow);
        let count = out.len().div_ceil(2 * ow);
        for (i, out) in (first..top.min(first + count + 1)).zip(lows.chunks_exact_mut(ow)) {
            line(&ll[i * lw..][..lw], &hl[i * hw..][..hw], self.left, out);
        }
        let above = first.saturating_sub(1);
        for (i, out) in (above..bottom.min(first + count + 1)).zip(highs.chunks_exact_mut(ow)) {
            line(&lh[i * lw..][..lw], &hh[i * hw..][..hw], self.left, out);
        }
        let low = |i: usize| &lows[(i - first) * ow..][..ow];
        let high = |i: usize| &highs[(i - above) * ow..][..ow];
        let even = |i: usize, out: &mut [i32]| {
            if bottom == 0 {
                return out.copy_from_slice(low(i));
            }
            let (a, b) = beside(i, top, bottom);
            even_row(low(i), high(a), high(b), out);
        };
        for (k, pair) in out.chunks_mut(2 * ow).enumerate() {
            even(first + k, &mut pair[..ow]);
        }
        if first + count < top {
            even(first + count, after);
        }
        for i in first..bottom.min(first + count) {
            let (before, rest) = out.split_at_mut((2 * (i - first) + 1) * ow);
            let (odd, below) = rest.split_at_mut(ow);
            let here = &before[2 * (i - first) * ow..];
            let next = match below.get(..ow) {
                Some(next) => next,
                None if i + 1 < top => after,
                None => here,
            };
            odd_row(high(i), here, next, odd);
        }
    }
}
