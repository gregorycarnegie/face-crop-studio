//! The integer arithmetic the decoder trusts to stay inside the image: the sensor's active
//! area, the default crop inside it, and a packed row's length. Lean proves these, from an
//! Aeneas translation of this file (fcs-raw/verification); keep it free of crate imports.

/// A rectangle: left, top, width, height.
pub type Rect = (u32, u32, u32, u32);

/// DNG's ActiveArea (top, left, bottom, right) inside a `width` x `height` image, as a
/// rectangle; `None` when it is empty or leaves the image.
pub fn active_area(
    width: u32,
    height: u32,
    top: u32,
    left: u32,
    bottom: u32,
    right: u32,
) -> Option<Rect> {
    if top < bottom && bottom <= height && left < right && right <= width {
        Some((left, top, right - left, bottom - top))
    } else {
        None
    }
}

/// DNG's DefaultCrop (origin `x`, `y`; size `w`, `h`) inside an area of `width` x
/// `height`; `None` when it is empty or leaves the area.
pub fn default_crop(width: u32, height: u32, x: u32, y: u32, w: u32, h: u32) -> Option<Rect> {
    if w > 0 && h > 0 && x <= width && w <= width - x && y <= height && h <= height - y {
        Some((x, y, w, h))
    } else {
        None
    }
}

/// The bytes of a row of `cols` samples of `bits` bits, rounded up to a whole byte as TIFF
/// starts every row on one; `None` when the bit count overflows.
// A plain match and arithmetic, not `?`, `map` or `div_ceil`: Aeneas translates these and
// GeometryProofs.lean proves this exact expression.
#[allow(clippy::manual_map, clippy::manual_div_ceil)]
pub fn row_bytes(cols: usize, bits: usize) -> Option<usize> {
    match cols.checked_mul(bits) {
        // Rounded up without `total + 7`, which could overflow.
        Some(total) => Some(total / 8 + (total % 8 + 7) / 8),
        None => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use proptest::prelude::*;
    use rstest::rstest;

    #[rstest]
    #[case::whole(10, 8, (0, 0, 8, 10), Some((0, 0, 10, 8)))]
    #[case::inset(10, 8, (1, 2, 7, 9), Some((2, 1, 7, 6)))]
    #[case::empty(10, 8, (3, 2, 3, 9), None)]
    #[case::no_width(10, 8, (0, 3, 8, 3), None)]
    #[case::past_the_bottom(10, 8, (0, 0, 9, 10), None)]
    #[case::past_the_right(10, 8, (0, 0, 8, 11), None)]
    fn active_area_cases(
        #[case] width: u32,
        #[case] height: u32,
        #[case] area: (u32, u32, u32, u32),
        #[case] expected: Option<Rect>,
    ) {
        let (top, left, bottom, right) = area;
        assert_that!(
            active_area(width, height, top, left, bottom, right),
            eq(expected)
        );
    }

    #[rstest]
    #[case::exact_fit((3, 2, 7, 6), Some((3, 2, 7, 6)))]
    #[case::one_too_wide((3, 2, 8, 6), None)]
    #[case::one_too_tall((3, 2, 7, 7), None)]
    #[case::no_width((3, 2, 0, 6), None)]
    #[case::no_height((3, 2, 7, 0), None)]
    fn default_crop_cases(#[case] crop: (u32, u32, u32, u32), #[case] expected: Option<Rect>) {
        let (x, y, w, h) = crop;
        assert_that!(default_crop(10, 8, x, y, w, h), eq(expected));
    }

    #[gtest]
    fn row_bytes_rounds_up_and_refuses_overflow() {
        expect_that!(row_bytes(3, 12), some(eq(5)));
        expect_that!(row_bytes(2, 12), some(eq(3)));
        expect_that!(row_bytes(0, 12), some(eq(0)));
        expect_that!(row_bytes(usize::MAX, 2), none());
    }

    proptest! {
        /// Whatever it is given, a crop that is accepted lies inside its area.
        #[test]
        fn accepted_crops_lie_inside(
            width in any::<u32>(), height in any::<u32>(),
            x in any::<u32>(), y in any::<u32>(), w in any::<u32>(), h in any::<u32>(),
        ) {
            if let Some((cx, cy, cw, ch)) = default_crop(width, height, x, y, w, h) {
                prop_assert!(cw > 0 && ch > 0);
                prop_assert!(u64::from(cx) + u64::from(cw) <= u64::from(width));
                prop_assert!(u64::from(cy) + u64::from(ch) <= u64::from(height));
            }
        }
    }
}
