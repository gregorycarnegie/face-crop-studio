//! CR3's 5/3 synthesis (section 8 of the format description): one line, and one level of
//! rows then columns, checked by tools/verus. Every band read and every output write lies in
//! its slice whatever geometry it is handed: a line whose bands are too short for it is left
//! as it was, and a level whose bands are short is refused. Arithmetic wraps, as release
//! builds do; valid files never come near the `i32` limits.
// Verus takes neither range patterns nor `?`; it reads plain comparisons and matches.
#![allow(
    clippy::manual_range_contains,
    clippy::question_mark,
    clippy::too_many_arguments
)]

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

/// Even output `i`.
fn even(
    low: &[i32],
    lo: usize,
    high: &[i32],
    first: usize,
    stored: usize,
    start: usize,
    n: usize,
    i: usize,
) -> i32
    requires
        lo + i < low.len(),
        start + n <= high.len(),
        first + stored <= high.len(),
{
    update(
        low[lo + i],
        high_before(high, first, stored, start, n, i),
        high_at(high, start, n, i),
    )
}

/// One line: `m` samples into `out` from `at`, from `lw` low-pass values at `lo` and `hw`
/// high-pass values at `ho`, the first of them the left neighbour's when `left`. Mirrored at
/// an edge with no neighbour, continued from the neighbour's coefficients where they are
/// stored. Nothing is written when the low-pass values are fewer than the even outputs or a
/// left neighbour's value is missing.
fn line_at(
    low: &[i32],
    lo: usize,
    lw: usize,
    high: &[i32],
    ho: usize,
    hw: usize,
    left: bool,
    out: &mut Vec<i32>,
    at: usize,
    m: usize,
)
    requires
        lo + lw <= low.len(),
        ho + hw <= high.len(),
        at + m <= old(out).len(),
    ensures
        final(out).len() == old(out).len(),
{
    let skip: usize = if left {
        1
    } else {
        0
    };
    if lw < m - m / 2 || hw < skip {
        return;
    }
    let (start, n) = (ho + skip, hw - skip);
    let mut i: usize = 0;
    while i < m - m / 2
        invariant
            lo + lw <= low.len(),
            lw >= m - m / 2,
            start + n <= high.len(),
            ho + hw <= high.len(),
            at + m <= out.len(),
            out.len() == old(out).len(),
        decreases m - m / 2 - i,
    {
        let v = even(low, lo, high, ho, hw, start, n, i);
        out.set(at + 2 * i, v);
        i += 1;
    }
    let mut i: usize = 0;
    while i < m / 2
        invariant
            lo + lw <= low.len(),
            lw >= m - m / 2,
            start + n <= high.len(),
            ho + hw <= high.len(),
            at + m <= out.len(),
            out.len() == old(out).len(),
        decreases m / 2 - i,
    {
        let here = out[at + 2 * i];
        let next = if 2 * i + 2 < m {
            out[at + 2 * i + 2]
        } else if i + 1 < lw && i + 1 < n {
            even(low, lo, high, ho, hw, start, n, i + 1)
        } else {
            here
        };
        out.set(at + 2 * i + 1, predict(high_at(high, start, n, i), here, next));
        i += 1;
    }
}

/// One line of synthesis into the whole of `out` (see `line_at`), for the tests.
#[cfg(test)]
pub fn line(low: &[i32], high: &[i32], left: bool, out: &mut Vec<i32>)
    ensures
        final(out).len() == old(out).len(),
{
    let m = out.len();
    line_at(low, 0, low.len(), high, 0, high.len(), left, out, 0, m);
}

/// `n` zeros.
fn zeros(n: usize) -> (v: Vec<i32>)
    ensures
        v.len() == n,
{
    let mut v: Vec<i32> = Vec::with_capacity(n);
    while v.len() < n
        invariant
            v.len() <= n,
        decreases n - v.len(),
    {
        v.push(0);
    }
    v
}

/// Whether `rows` rows of `width` fit in `len` values.
fn fits(len: usize, rows: usize, width: usize) -> (r: bool)
    ensures
        r ==> rows * width <= len,
{
    match rows.checked_mul(width) {
        Some(n) => n <= len,
        None => false,
    }
}

/// One level of 2-D synthesis, rows then columns: LL, HL, LH and HH, whose low-pass rows
/// are `lw` wide and high-pass rows `hw`, give `ow` x `m` samples. `None` when a band holds
/// fewer rows than the level reads or the output is too large to address.
pub fn level(
    ll: &[i32],
    hl: &[i32],
    lh: &[i32],
    hh: &[i32],
    lw: usize,
    hw: usize,
    left: bool,
    ow: usize,
    m: usize,
) -> (out: Option<Vec<i32>>)
    ensures
        out matches Some(v) ==> v.len() == ow * m,
{
    let (top, bottom) = (m - m / 2, m / 2);
    if !fits(ll.len(), top, lw) || !fits(hl.len(), top, hw) || !fits(lh.len(), bottom, lw)
        || !fits(hh.len(), bottom, hw) {
        return None;
    }
    let total = match ow.checked_mul(m) {
        Some(t) => t,
        None => return None,
    };
    let mut rows = zeros(total);
    let mut r: usize = 0;
    while r < m
        invariant
            top == m - m / 2,
            bottom == m / 2,
            top * lw <= ll.len(),
            top * hw <= hl.len(),
            bottom * lw <= lh.len(),
            bottom * hw <= hh.len(),
            total == ow * m,
            rows.len() == total,
        decreases m - r,
    {
        proof {
            assert(r * ow + ow <= m * ow) by (nonlinear_arith)
                requires
                    r < m,
            ;
            assert(ow * m == m * ow) by (nonlinear_arith);
        }
        if r < top {
            proof {
                assert(r * lw + lw <= top * lw) by (nonlinear_arith)
                    requires
                        r < top,
                ;
                assert(r * hw + hw <= top * hw) by (nonlinear_arith)
                    requires
                        r < top,
                ;
            }
            line_at(ll, r * lw, lw, hl, r * hw, hw, left, &mut rows, r * ow, ow);
        } else {
            let b = r - top;
            proof {
                assert(b * lw + lw <= bottom * lw) by (nonlinear_arith)
                    requires
                        b < bottom,
                ;
                assert(b * hw + hw <= bottom * hw) by (nonlinear_arith)
                    requires
                        b < bottom,
                ;
            }
            line_at(lh, b * lw, lw, hh, b * hw, hw, left, &mut rows, r * ow, ow);
        }
        r += 1;
    }
    // Low rows at even outputs, then the high rows between them, mirrored at the ends.
    let mut out = zeros(total);
    let mut i: usize = 0;
    while i < top
        invariant
            top == m - m / 2,
            bottom == m / 2,
            total == ow * m,
            rows.len() == total,
            out.len() == total,
        decreases top - i,
    {
        let b = if i < bottom {
            top + i
        } else {
            top + bottom - 1
        };
        let a = if i > 0 {
            top + i - 1
        } else {
            b
        };
        let mut x: usize = 0;
        while x < ow
            invariant
                top == m - m / 2,
                bottom == m / 2,
                i < top,
                bottom > 0 ==> a < m && b < m,
                total == ow * m,
                rows.len() == total,
                out.len() == total,
            decreases ow - x,
        {
            proof {
                assert(i * ow + x < m * ow) by (nonlinear_arith)
                    requires
                        i < m,
                        x < ow,
                ;
                assert(2 * i * ow + x < m * ow) by (nonlinear_arith)
                    requires
                        2 * i < m,
                        x < ow,
                ;
                assert(bottom > 0 ==> a * ow + x < m * ow && b * ow + x < m * ow)
                    by (nonlinear_arith)
                    requires
                        bottom > 0 ==> a < m && b < m,
                        x < ow,
                ;
                assert(ow * m == m * ow) by (nonlinear_arith);
            }
            let hs = if bottom == 0 {
                0i32
            } else {
                rows[a * ow + x].wrapping_add(rows[b * ow + x])
            };
            out.set(2 * i * ow + x, rows[i * ow + x].wrapping_sub(hs.wrapping_add(2) >> 2u32));
            x += 1;
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < bottom
        invariant
            top == m - m / 2,
            bottom == m / 2,
            total == ow * m,
            rows.len() == total,
            out.len() == total,
        decreases bottom - i,
    {
        let mut x: usize = 0;
        while x < ow
            invariant
                top == m - m / 2,
                bottom == m / 2,
                i < bottom,
                total == ow * m,
                rows.len() == total,
                out.len() == total,
            decreases ow - x,
        {
            proof {
                assert((top + i) * ow + x < m * ow) by (nonlinear_arith)
                    requires
                        top + i < m,
                        x < ow,
                ;
                assert(2 * i * ow + x < m * ow && (2 * i + 1) * ow + x < m * ow)
                    by (nonlinear_arith)
                    requires
                        2 * i + 1 < m,
                        x < ow,
                ;
                assert(2 * i + 2 < m ==> (2 * i + 2) * ow + x < m * ow) by (nonlinear_arith)
                    requires
                        x < ow,
                ;
                assert(ow * m == m * ow) by (nonlinear_arith);
            }
            let here = out[2 * i * ow + x];
            let next = if 2 * i + 2 < m {
                out[(2 * i + 2) * ow + x]
            } else {
                here
            };
            out.set((2 * i + 1) * ow + x, predict(rows[(top + i) * ow + x], here, next));
            x += 1;
        }
        i += 1;
    }
    Some(out)
}

} // verus!
