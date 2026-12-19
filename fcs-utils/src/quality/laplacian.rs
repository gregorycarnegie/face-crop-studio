//! The exact integer part of the sharpness estimate's Laplacian variance, checked by
//! tools/verus.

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

/// Adding one more value `x` to `n` values whose sum is `s` and sum of squares `q` keeps
/// `n * q >= s * s` (Cauchy-Schwarz), so a variance's numerator never goes negative.
proof fn lemma_numerator_step(n: int, q: int, s: int, x: int)
    requires
        0 <= n,
        0 <= q,
        n * q >= s * s,
    ensures
        (n + 1) * (q + x * x) >= (s + x) * (s + x),
{
    let e = q - 2 * s * x + n * x * x;
    if n == 0 {
        assert(s == 0) by (nonlinear_arith)
            requires n == 0, n * q >= s * s;
    } else {
        // n * e >= s * s - 2 * n * s * x + n * n * x * x == (s - n * x)^2 >= 0
        assert(n * e - (s - n * x) * (s - n * x) == n * q - s * s) by (nonlinear_arith)
            requires e == q - 2 * s * x + n * x * x;
        assert((s - n * x) * (s - n * x) >= 0) by (nonlinear_arith);
        assert(e >= 0) by (nonlinear_arith)
            requires n * e >= 0, n >= 1;
    }
    assert((n + 1) * (q + x * x) - (s + x) * (s + x) == (n * q - s * s) + e) by (nonlinear_arith)
        requires e == q - 2 * s * x + n * x * x;
}

/// The Laplacian's variance over the interior of a `width` x `height` greyscale image, as
/// an exact numerator `count * sum_sq - sum * sum` (never negative) and the pixel `count`,
/// so the caller's one float division cannot cancel. `None` when the image has no interior,
/// `raw` does not hold exactly its pixels, or it has over 2^32 pixels.
pub fn laplacian_variance_parts(raw: &[u8], width: usize, height: usize) -> (parts: Option<(u128, u64)>)
    ensures
        parts is Some <==> (3 <= width && 3 <= height && width * height == raw.len()
            && raw.len() <= u32::MAX),
        parts matches Some((numerator, count)) ==> count == (width - 2) * (height - 2)
            && numerator == count * total(raw@, width as int, height - 1, true)
                - total(raw@, width as int, height - 1, false)
                * total(raw@, width as int, height - 1, false),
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
            done == (y - 1) * (width - 2),
            done * sum_sq >= sum * sum,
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
                done == (y - 1) * (width - 2) + (x - 1),
                done * sum_sq >= sum * sum,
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
                lemma_numerator_step(done, sum_sq - lap * lap, sum - lap, lap as int);
                done = done + 1;
            }
            x += 1;
        }
        proof {
            assert((y + 1) * width == y * width + width) by (nonlinear_arith);
            assert(y * (width - 2) == (y - 1) * (width - 2) + (width - 2)) by (nonlinear_arith);
        }
        y += 1;
        row_offset += width;
    }
    proof {
        assert((height - 2) * (width - 2) == (width - 2) * (height - 2)) by (nonlinear_arith);
        assert(done <= width * height) by (nonlinear_arith)
            requires done == (y - 1) * (width - 2), y <= height, width >= 3;
        assert(done * sum_sq <= 1040400 * 0x1_0000_0000 * 0x1_0000_0000) by (nonlinear_arith)
            requires 0 <= done <= 0x1_0000_0000, 0 <= sum_sq <= 1040400 * done;
        assert(sum * sum <= 1020 * 1020 * 0x1_0000_0000 * 0x1_0000_0000) by (nonlinear_arith)
            requires 0 <= done <= 0x1_0000_0000, -1020 * done <= sum <= 1020 * done;
    }
    let count = ((width - 2) * (height - 2)) as u64;
    let (c, q, t) = (count as i128, sum_sq as i128, sum as i128);
    proof {
        assert(c * q <= 1040400 * 0x1_0000_0000 * 0x1_0000_0000 && c * q - t * t >= 0)
            by (nonlinear_arith)
            requires
                c == done,
                q == sum_sq,
                t == sum,
                done * sum_sq <= 1040400 * 0x1_0000_0000 * 0x1_0000_0000,
                done * sum_sq >= sum * sum;
        assert(t * t <= 1020 * 1020 * 0x1_0000_0000 * 0x1_0000_0000 && t * t >= 0)
            by (nonlinear_arith)
            requires t == sum, sum * sum <= 1020 * 1020 * 0x1_0000_0000 * 0x1_0000_0000;
    }
    let numerator = c * q - t * t;
    Some((numerator as u128, count))
}

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_cover_the_interior_and_refuse_what_has_none() {
        // 4x3 with one bright interior pixel at (1, 1): its Laplacian is -400, its right
        // neighbour's is 100: sum -300, sum of squares 170000, over 2 pixels the numerator
        // is 2 * 170000 - 300^2.
        let mut raw = vec![0u8; 12];
        raw[5] = 100;
        assert_eq!(laplacian_variance_parts(&raw, 4, 3), Some((250_000, 2)));
        assert_eq!(
            laplacian_variance_parts(&raw, 2, 6),
            None,
            "no interior columns"
        );
        assert_eq!(
            laplacian_variance_parts(&raw, 6, 2),
            None,
            "no interior rows"
        );
        assert_eq!(
            laplacian_variance_parts(&raw, 3, 3),
            None,
            "raw longer than the image"
        );
        assert_eq!(
            laplacian_variance_parts(&raw, 4, usize::MAX),
            None,
            "overflowing size"
        );
    }
}
