//! The Laplacian sums behind the sharpness estimate, checked by tools/verus.

use vstd::prelude::*;

verus! {

/// The 4-neighbour Laplacian (kernel `0 1 0 / 1 -4 1 / 0 1 0`) at interior pixel (x, y) of
/// a `width`-wide greyscale image.
pub open spec fn laplacian_at(raw: Seq<u8>, width: int, x: int, y: int) -> int {
    let i = y * width + x;
    raw[i - width] as int + raw[i + width] as int + raw[i - 1] as int + raw[i + 1] as int
        - 4 * raw[i] as int
}

/// The sum of [`laplacian_at`], or with `squared` of its square, over pixels 1..x of row y.
pub open spec fn row_total(raw: Seq<u8>, width: int, y: int, x: int, squared: bool) -> int
    decreases x,
{
    if x <= 1 {
        0
    } else {
        let l = laplacian_at(raw, width, x - 1, y);
        row_total(raw, width, y, x - 1, squared) + if squared { l * l } else { l }
    }
}

/// The same over the interior pixels of rows 1..y.
pub open spec fn total(raw: Seq<u8>, width: int, y: int, squared: bool) -> int
    decreases y,
{
    if y <= 1 {
        0
    } else {
        total(raw, width, y - 1, squared) + row_total(raw, width, y - 1, width - 1, squared)
    }
}

/// The sum and the sum of squares of the Laplacian over the interior of a `width` x
/// `height` greyscale image. `None` when the image has no interior, `raw` does not hold
/// exactly its pixels, or it has over 2^32 pixels, past which the sums might not be exact.
pub fn laplacian_sums(raw: &[u8], width: usize, height: usize) -> (sums: Option<(i64, i64)>)
    ensures
        sums is Some <==> (3 <= width && 3 <= height && width * height == raw.len()
            && raw.len() <= u32::MAX),
        sums matches Some((sum, sum_sq)) ==> sum == total(raw@, width as int, height - 1, false)
            && sum_sq == total(raw@, width as int, height - 1, true),
{
    if width < 3 || height < 3 || raw.len() > u32::MAX as usize {
        return None;
    }
    if width.checked_mul(height)? != raw.len() {
        return None;
    }

    let mut sum: i64 = 0;
    let mut sum_sq: i64 = 0;
    // Pixels summed so far, which bounds both sums.
    let ghost mut done: int = 0;
    let mut y = 1;
    let mut row_offset = width;
    while y < height - 1
        invariant
            3 <= width,
            3 <= height,
            width * height == raw.len(),
            raw.len() <= u32::MAX,
            1 <= y <= height - 1,
            row_offset == y * width,
            sum == total(raw@, width as int, y as int, false),
            sum_sq == total(raw@, width as int, y as int, true),
            -1020 * done <= sum <= 1020 * done,
            0 <= sum_sq <= 1040400 * done,
            0 <= done <= row_offset,
        decreases height - 1 - y,
    {
        proof {
            assert(row_offset + 2 * width <= raw.len()) by (nonlinear_arith)
                requires row_offset == y * width, y + 2 <= height, width * height == raw.len();
            assert(row_offset >= width) by (nonlinear_arith)
                requires row_offset == y * width, y >= 1;
        }
        let mut x = 1;
        while x < width - 1
            invariant
                3 <= width,
                width * height == raw.len(),
                raw.len() <= u32::MAX,
                1 <= y < height - 1,
                row_offset == y * width,
                row_offset >= width,
                row_offset + 2 * width <= raw.len(),
                1 <= x <= width - 1,
                sum == total(raw@, width as int, y as int, false)
                    + row_total(raw@, width as int, y as int, x as int, false),
                sum_sq == total(raw@, width as int, y as int, true)
                    + row_total(raw@, width as int, y as int, x as int, true),
                -1020 * done <= sum <= 1020 * done,
                0 <= sum_sq <= 1040400 * done,
                0 <= done < row_offset + x,
            decreases width - 1 - x,
        {
            let idx = row_offset + x;
            let p_c = raw[idx] as i16;
            let p_u = raw[idx - width] as i16;
            let p_d = raw[idx + width] as i16;
            let p_l = raw[idx - 1] as i16;
            let p_r = raw[idx + 1] as i16;
            let lap = (p_u + p_d + p_l + p_r - 4 * p_c) as i64;
            proof {
                assert(lap == laplacian_at(raw@, width as int, x as int, y as int));
                assert(0 <= lap * lap <= 1040400) by (nonlinear_arith)
                    requires -1020 <= lap <= 1020;
            }
            sum += lap;
            sum_sq += lap * lap;
            proof {
                done = done + 1;
            }
            x += 1;
        }
        proof {
            assert((y + 1) * width == y * width + width) by (nonlinear_arith);
        }
        y += 1;
        row_offset += width;
    }
    Some((sum, sum_sq))
}

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_cover_the_interior_and_refuse_what_has_none() {
        // 4x3 with one bright interior pixel at (1, 1): its Laplacian is -400, its right
        // neighbour's is 100.
        let mut raw = vec![0u8; 12];
        raw[5] = 100;
        assert_eq!(laplacian_sums(&raw, 4, 3), Some((-300, 170_000)));
        assert_eq!(laplacian_sums(&raw, 2, 6), None, "no interior columns");
        assert_eq!(laplacian_sums(&raw, 6, 2), None, "no interior rows");
        assert_eq!(
            laplacian_sums(&raw, 3, 3),
            None,
            "raw longer than the image"
        );
        assert_eq!(
            laplacian_sums(&raw, 4, usize::MAX),
            None,
            "overflowing size"
        );
    }
}
