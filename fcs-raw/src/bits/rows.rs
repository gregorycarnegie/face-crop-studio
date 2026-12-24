//! What the makers' line loops share: why they fail, and checked image sizes and rows.

// Verus reads explicit comparisons, clamps and `&Vec` contracts more easily than their sugar.
#![allow(
    clippy::manual_range_contains,
    clippy::manual_clamp,
    clippy::manual_is_multiple_of,
    clippy::ptr_arg
)]

#[allow(unused_imports)]
use vstd::bits::*;
use vstd::prelude::*;

verus! {

/// Why a stream could not be decoded.
#[derive(Debug, PartialEq, Eq)]
pub enum Fault {
    /// A code the table lacks.
    Code,
    /// The data ends before most of the image.
    Short,
    /// Sizes too large to count, or that do not fit together.
    Size,
}

/// `n` copies of `v`.
pub fn filled<T: Copy>(n: usize, v: T) -> (out: Vec<T>)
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

/// `w * h`, when it can be counted and every row of it fits a quarter of the address space.
pub fn area(w: usize, h: usize) -> (a: Option<usize>)
    ensures
        a matches Some(a) ==> a == w * h && h <= usize::MAX / 4,
{
    if h > usize::MAX / 4 {
        return None;
    }
    if w > 0 && h > usize::MAX / w {
        return None;
    }
    proof {
        if w > 0 {
            assert(w * h <= usize::MAX) by (nonlinear_arith)
                requires w > 0, h <= usize::MAX / w;
        } else {
            assert(w * h == 0) by (nonlinear_arith)
                requires w == 0;
        }
    }
    Some(w * h)
}

/// Row `y`'s first sample in a `w`-wide image of `total` samples.
pub proof fn lemma_row(y: int, w: int, h: int, total: int)
    requires
        0 <= y < h,
        0 <= w,
        total == w * h,
    ensures
        y * w + w <= total,
        0 <= y * w,
{
    assert(y * w + w <= h * w) by (nonlinear_arith)
        requires y < h, w >= 0;
    assert(h * w == w * h) by (nonlinear_arith);
    assert(0 <= y * w) by (nonlinear_arith)
        requires y >= 0, w >= 0;
}

} // verus!
