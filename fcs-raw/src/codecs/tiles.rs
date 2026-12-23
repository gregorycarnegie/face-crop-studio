//! Sample placement for the linear-DNG decoder, checked by tools/verus: tiles copied into
//! the image, and lossless-JPEG samples rebuilt from their predictions.

use vstd::prelude::*;

verus! {

/// Copy `rows` rows of `cols` samples from `src`, whose rows start every `src_stride`
/// samples, into `dst` at `offset`, whose rows start every `dst_stride`. The rest of each
/// `dst` row and everything outside the rectangle are left alone, so neighbouring tiles
/// cannot overwrite each other. Returns false, copying nothing, when a row is longer than
/// either stride or either buffer is too short.
pub fn copy_rows(
    src: &[u16],
    src_stride: usize,
    dst: &mut [u16],
    offset: usize,
    dst_stride: usize,
    rows: usize,
    cols: usize,
) -> (copied: bool)
    ensures
        final(dst).len() == old(dst).len(),
        copied == (cols <= src_stride && cols <= dst_stride && (rows == 0 || (
            (rows - 1) * src_stride + cols <= src.len()
            && offset + (rows - 1) * dst_stride + cols <= old(dst).len()))),
        copied ==> forall|r: int, c: int| 0 <= r < rows && 0 <= c < cols ==>
            #[trigger] final(dst)[offset + r * dst_stride + c] == src[r * src_stride + c],
        // Beside each row, up to where the next one starts, nothing changes ...
        forall|r: int, c: int| 0 <= r < rows && cols <= c < dst_stride
            && offset + r * dst_stride + c < old(dst).len() ==>
            #[trigger] final(dst)[offset + r * dst_stride + c]
                == old(dst)[offset + r * dst_stride + c],
        // ... nor before or after the rectangle.
        forall|j: int| 0 <= j < old(dst).len() && (j < offset || j >= offset + rows * dst_stride)
            ==> #[trigger] final(dst)[j] == old(dst)[j],
        !copied ==> final(dst)@ == old(dst)@,
{
    if src_stride < cols || dst_stride < cols {
        return false;
    }
    if rows == 0 {
        return true;
    }
    let Some(src_last) = (rows - 1).checked_mul(src_stride) else {
        return false;
    };
    if src_last > src.len() || cols > src.len() - src_last {
        return false;
    }
    let Some(dst_rows) = (rows - 1).checked_mul(dst_stride) else {
        return false;
    };
    let Some(dst_last) = offset.checked_add(dst_rows) else {
        return false;
    };
    if dst_last > dst.len() || cols > dst.len() - dst_last {
        return false;
    }
    let mut r = 0;
    while r < rows
        invariant
            dst.len() == old(dst).len(),
            cols <= src_stride,
            cols <= dst_stride,
            0 < rows,
            (rows - 1) * src_stride + cols <= src.len(),
            offset + (rows - 1) * dst_stride + cols <= dst.len(),
            r <= rows,
            forall|q: int, c: int| 0 <= q < r && 0 <= c < cols ==>
                #[trigger] dst[offset + q * dst_stride + c] == src[q * src_stride + c],
            forall|q: int, c: int| 0 <= q < r && cols <= c < dst_stride
                && offset + q * dst_stride + c < dst.len() ==>
                #[trigger] dst[offset + q * dst_stride + c]
                    == old(dst)[offset + q * dst_stride + c],
            forall|j: int| 0 <= j < dst.len() && (j < offset || j >= offset + r * dst_stride)
                ==> #[trigger] dst[j] == old(dst)[j],
        decreases rows - r,
    {
        proof {
            assert(r * src_stride <= (rows - 1) * src_stride) by (nonlinear_arith)
                requires r < rows;
            assert(r * dst_stride <= (rows - 1) * dst_stride) by (nonlinear_arith)
                requires r < rows;
            assert((r + 1) * dst_stride == r * dst_stride + dst_stride) by (nonlinear_arith);
        }
        let from = r * src_stride;
        let at = offset + r * dst_stride;
        let ghost before = dst@;
        dst[at..at + cols].copy_from_slice(&src[from..from + cols]);
        proof {
            // Earlier rows and the gaps beside them end before this row starts, because a
            // row and its gap together fit in a stride.
            assert forall|q: int, c: int| 0 <= q < r && 0 <= c < cols implies
                #[trigger] dst[offset + q * dst_stride + c] == src[q * src_stride + c] by {
                assert(q * dst_stride + c < r * dst_stride) by (nonlinear_arith)
                    requires q < r, c < dst_stride;
                assert(dst[offset + q * dst_stride + c] == before[offset + q * dst_stride + c]);
            }
            assert forall|q: int, c: int| 0 <= q < r + 1 && cols <= c < dst_stride
                && offset + q * dst_stride + c < dst.len() implies
                #[trigger] dst[offset + q * dst_stride + c]
                    == old(dst)[offset + q * dst_stride + c] by {
                if q == r {
                    assert(before[at + c] == old(dst)[at + c]);
                } else {
                    assert(q * dst_stride + c < r * dst_stride) by (nonlinear_arith)
                        requires q < r, c < dst_stride;
                    assert(dst[offset + q * dst_stride + c] == before[offset + q * dst_stride + c]);
                }
            }
            assert forall|c: int| 0 <= c < cols implies
                #[trigger] dst[offset + r * dst_stride + c] == src[r * src_stride + c] by {
                assert(dst[at + c] == src[from + c]);
            }
            assert forall|j: int| 0 <= j < dst.len() && (j < offset || j >= offset + (r + 1) * dst_stride)
                implies #[trigger] dst[j] == old(dst)[j] by {
                assert(dst[j] == before[j]);
            }
        }
        r += 1;
    }
    true
}

/// T.81 Annex H: the prediction for sample `k` of row `row` of a lossless JPEG whose rows
/// hold `stride` samples of `n` interleaved components, from the samples before it in `s`.
/// The first sample predicts from `initial`, the rest of the first row from the left, the
/// first column from above, and everything else by the scan's predictor.
pub open spec fn predicted(
    s: Seq<u16>,
    row: int,
    k: int,
    n: int,
    stride: int,
    predictor: u8,
    initial: int,
) -> int {
    let i = row * stride + k;
    if row == 0 && k < n {
        initial
    } else if row == 0 {
        s[i - n] as int
    } else if k < n {
        s[i - stride] as int
    } else {
        let a = s[i - n] as int;
        let b = s[i - stride] as int;
        let c = s[i - stride - n] as int;
        if predictor == 1 {
            a
        } else if predictor == 2 {
            b
        } else if predictor == 3 {
            c
        } else if predictor == 4 {
            a + b - c
        } else if predictor == 5 {
            a + (b - c) / 2
        } else if predictor == 6 {
            b + (a - c) / 2
        } else {
            (a + b) / 2
        }
    }
}

/// `(a - b) >> 1` as T.81 means it: halved, rounding down.
fn floor_half(a: i32, b: i32) -> (h: i32)
    requires
        0 <= a <= 65535,
        0 <= b <= 65535,
    ensures
        h == (a - b) / 2,
{
    if a >= b {
        (a - b) / 2
    } else {
        -((b - a + 1) / 2)
    }
}

/// Rebuild row `row` of a lossless JPEG in `out` from its decoded differences, from
/// `diffs[at]` on: each sample becomes its [`predicted`] value plus its difference, modulo
/// 2^16. Earlier samples, which the predictions read, and every other row are left alone.
#[allow(clippy::too_many_arguments)]
pub fn reconstruct_row(
    out: &mut [u16],
    row: usize,
    stride: usize,
    n: usize,
    predictor: u8,
    initial: u16,
    diffs: &[i32],
    at: usize,
)
    requires
        1 <= n <= stride,
        at + stride <= diffs.len(),
        (row + 1) * stride <= old(out).len(),
        forall|k: int| 0 <= k < stride ==> -32768 < #[trigger] diffs[at + k] <= 32768,
    ensures
        final(out).len() == old(out).len(),
        forall|k: int| 0 <= k < stride ==> #[trigger] final(out)[row * stride + k] as int
            == (predicted(final(out)@, row as int, k, n as int, stride as int, predictor,
                initial as int) + diffs[at + k]) % 65536,
        forall|j: int| 0 <= j < old(out).len() && (j < row * stride || j >= (row + 1) * stride)
            ==> #[trigger] final(out)[j] == old(out)[j],
{
    proof {
        assert((row + 1) * stride == row * stride + stride) by (nonlinear_arith);
    }
    let base = row * stride;
    let mut k = 0;
    while k < stride
        invariant
            out.len() == old(out).len(),
            1 <= n <= stride,
            at + stride <= diffs.len(),
            base == row * stride,
            base + stride <= out.len(),
            forall|q: int| 0 <= q < stride ==> -32768 < #[trigger] diffs[at + q] <= 32768,
            k <= stride,
            forall|j: int| 0 <= j < k ==> #[trigger] out[base + j] as int
                == (predicted(out@, row as int, j, n as int, stride as int, predictor,
                    initial as int) + diffs[at + j]) % 65536,
            forall|j: int| 0 <= j < out.len() && (j < base || j >= base + k)
                ==> #[trigger] out[j] == old(out)[j],
        decreases stride - k,
    {
        proof {
            if row > 0 {
                assert(base >= stride) by (nonlinear_arith)
                    requires base == row * stride, row > 0;
            }
        }
        let i = base + k;
        let p: i32 = if row == 0 && k < n {
            initial as i32
        } else if row == 0 {
            out[i - n] as i32
        } else if k < n {
            out[i - stride] as i32
        } else {
            let a = out[i - n] as i32;
            let b = out[i - stride] as i32;
            let c = out[i - stride - n] as i32;
            if predictor == 1 {
                a
            } else if predictor == 2 {
                b
            } else if predictor == 3 {
                c
            } else if predictor == 4 {
                a + b - c
            } else if predictor == 5 {
                a + floor_half(b, c)
            } else if predictor == 6 {
                b + floor_half(a, c)
            } else {
                (a + b) / 2
            }
        };
        proof {
            assert(p == predicted(out@, row as int, k as int, n as int, stride as int, predictor,
                initial as int));
        }
        // Adding 2 * 2^16 makes the sum non-negative without changing it modulo 2^16.
        let v = ((p + diffs[at + k] + 131072) as u32 % 65536) as u16;
        let ghost before = out@;
        out[i] = v;
        proof {
            assert(v as int == (p + diffs[at + k as int]) % 65536);
            // Every prediction reads only samples before its own, which this write left alone.
            assert forall|j: int| 0 <= j <= k implies #[trigger]
                predicted(out@, row as int, j, n as int, stride as int, predictor, initial as int)
                == predicted(before, row as int, j, n as int, stride as int, predictor,
                    initial as int) by {}
            assert forall|j: int| 0 <= j < k + 1 implies #[trigger] out[base + j] as int
                == (predicted(out@, row as int, j, n as int, stride as int, predictor,
                    initial as int) + diffs[at + j]) % 65536 by {
                if j < k {
                    assert(out[base + j] == before[base + j]);
                }
            }
        }
        k += 1;
    }
}

/// Turn a row of differences from the sample `n` before into samples, modulo 2^16; the first
/// `n` are samples already.
pub fn add_left(row: &mut [u16], n: usize)
    requires
        n >= 1,
    ensures
        final(row).len() == old(row).len(),
        forall|k: int| 0 <= k < n && k < old(row).len() ==> final(row)[k] == #[trigger] old(row)[k],
        forall|k: int| n <= k < old(row).len() ==> final(row)[k] as int
            == (final(row)[k - n] + #[trigger] old(row)[k]) % 65536,
{
    // Compiled apart for each, the pixel before staying in registers.
    match n {
        1 => add_left_by::<1>(row),
        2 => add_left_by::<2>(row),
        3 => add_left_by::<3>(row),
        4 => add_left_by::<4>(row),
        _ => add_left_from(row, n, n),
    }
}

/// [`add_left`] for pixels of `N`.
fn add_left_by<const N: usize>(row: &mut [u16])
    requires
        N >= 1,
    ensures
        final(row).len() == old(row).len(),
        forall|k: int| 0 <= k < N && k < old(row).len() ==> final(row)[k] == #[trigger] old(row)[k],
        forall|k: int| N <= k < old(row).len() ==> final(row)[k] as int
            == (final(row)[k - N] + #[trigger] old(row)[k]) % 65536,
{
    if row.len() < N {
        return;
    }
    let mut last: [u16; N] = [0; N];
    let mut j: usize = 0;
    while j < N
        invariant
            j <= N <= row.len(),
            forall|i: int| 0 <= i < j ==> last[i] == #[trigger] row[i],
        decreases N - j,
    {
        last[j] = row[j];
        j += 1;
    }
    let mut k = N;
    while k <= row.len() - N
        invariant
            1 <= N <= k <= row.len(),
            row.len() == old(row).len(),
            forall|i: int| 0 <= i < N ==> #[trigger] last[i] == row[k - N + i],
            forall|j: int| 0 <= j < N ==> row[j] == #[trigger] old(row)[j],
            forall|j: int| N <= j < k ==> row[j] as int
                == (row[j - N] + #[trigger] old(row)[j]) % 65536,
            forall|j: int| k <= j < row.len() ==> row[j] == #[trigger] old(row)[j],
        decreases row.len() - k,
    {
        let mut j: usize = 0;
        while j < N
            invariant
                1 <= N <= k,
                k + N <= row.len(),
                j <= N,
                row.len() == old(row).len(),
                forall|i: int| 0 <= i < j ==> #[trigger] last[i] == row[k + i],
                forall|i: int| j <= i < N ==> #[trigger] last[i] == row[k - N + i],
                forall|j: int| 0 <= j < N ==> row[j] == #[trigger] old(row)[j],
                forall|i: int| N <= i < k + j ==> row[i] as int
                    == (row[i - N] + #[trigger] old(row)[i]) % 65536,
                forall|i: int| k + j <= i < row.len() ==> row[i] == #[trigger] old(row)[i],
            decreases N - j,
        {
            last[j] = last[j].wrapping_add(row[k + j]);
            row[k + j] = last[j];
            j += 1;
        }
        k += N;
    }
    add_left_from(row, N, k);
}

/// [`add_left`] of a row done up to sample `from`.
fn add_left_from(row: &mut [u16], n: usize, from: usize)
    requires
        1 <= n <= from,
    ensures
        final(row).len() == old(row).len(),
        forall|k: int| 0 <= k < from && k < old(row).len() ==> final(row)[k] == #[trigger] old(row)[k],
        forall|k: int| from <= k < old(row).len() ==> final(row)[k] as int
            == (final(row)[k - n] + #[trigger] old(row)[k]) % 65536,
{
    let mut k = from;
    while k < row.len()
        invariant
            1 <= n <= from <= k,
            row.len() == old(row).len(),
            forall|j: int| 0 <= j < from && j < row.len() ==> row[j] == #[trigger] old(row)[j],
            forall|j: int| from <= j < k && j < row.len() ==> row[j] as int
                == (row[j - n] + #[trigger] old(row)[j]) % 65536,
            forall|j: int| k <= j < row.len() ==> row[j] == #[trigger] old(row)[j],
        decreases row.len() - k,
    {
        let v = row[k - n].wrapping_add(row[k]);
        row[k] = v;
        k += 1;
    }
}

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_rows_places_a_tile_and_leaves_its_neighbours() {
        // A 2x2 tile of 3-sample pixels (row length 6) into a 4-pixel-wide image at (1, 1).
        let src: Vec<u16> = (1..=12).collect();
        let mut dst = vec![0; 4 * 3 * 3];
        assert!(copy_rows(&src, 6, &mut dst, (4 + 1) * 3, 12, 2, 6));
        let mut expected = vec![0; 36];
        expected[15..21].copy_from_slice(&src[..6]);
        expected[27..33].copy_from_slice(&src[6..]);
        assert_eq!(dst, expected);

        // A wider source row: only `cols` of each `src_stride` are taken.
        let mut dst = vec![0; 4];
        assert!(copy_rows(&src, 6, &mut dst, 0, 2, 2, 2));
        assert_eq!(dst, [1, 2, 7, 8]);

        let mut dst = vec![9; 8];
        assert!(
            !copy_rows(&src, 6, &mut dst, 0, 4, 2, 5),
            "row longer than the dst stride"
        );
        assert!(
            !copy_rows(&src, 4, &mut dst, 0, 6, 2, 5),
            "row longer than the src stride"
        );
        assert!(
            !copy_rows(&src, 6, &mut dst, 3, 4, 2, 2),
            "tile past the end of dst"
        );
        assert!(!copy_rows(&src, 6, &mut dst, 0, 4, 3, 2), "src too short");
        assert!(
            !copy_rows(&src, usize::MAX, &mut dst, 0, 4, 3, 2),
            "overflow"
        );
        assert_eq!(dst, [9; 8], "a refused copy writes nothing");
        assert!(copy_rows(&[], 0, &mut dst, 100, 0, 0, 0), "an empty tile");
    }

    #[test]
    fn reconstruct_row_adds_differences_to_each_predictor() {
        // Two rows of two 1-component samples; the second row exercises the 2-D predictors.
        for predictor in 1..=7 {
            let mut out = vec![0; 4];
            reconstruct_row(&mut out, 0, 2, 1, predictor, 128, &[-108, 2], 0); // 20, 22
            reconstruct_row(&mut out, 1, 2, 1, predictor, 128, &[1, 0], 0); // 21, then predicted
            assert_eq!(out[..3], [20, 22, 21], "predictor {predictor}");
            // a = 21 (left), b = 22 (above), c = 20 (above left)
            let predicted = match predictor {
                1 => 21,
                2 => 22,
                3 => 20,
                4 => 23,
                5 => 22,
                6 => 22,
                _ => 21,
            };
            assert_eq!(out[3], predicted, "predictor {predictor}");
        }
        // Halving rounds down, as an arithmetic right shift does.
        assert_eq!(
            [floor_half(23, 20), floor_half(20, 22), floor_half(20, 23)],
            [1, -1, -2]
        );
        // Wrapping modulo 2^16 and the 32768 difference.
        let mut out = vec![0; 2];
        reconstruct_row(&mut out, 0, 2, 1, 1, 32768, &[32768, -1], 0);
        assert_eq!(out, [0, 65535]);
    }
}
