//! Bayer demosaicing by Malvar, He and Cutler, "High-quality linear interpolation for
//! demosaicing of Bayer-patterned color images" (ICASSP 2004): bilinear interpolation
//! corrected by the gradient of the colour that was sampled. Fixed 5x5 linear filters, so
//! it vectorises well; edges reflect the image, keeping the filter pattern in step.

/// Demosaic `plane` (`width` x `height`, values in [0, 1]) under the 2x2 filter `cfa`
/// (0 red, 1 green, 2 blue, row by row) into interleaved RGB clamped to [0, 1].
pub fn malvar(plane: &[f32], width: usize, height: usize, cfa: [u8; 4]) -> Vec<f32> {
    let pw = width + 4;
    let padded = pad(plane, width, height);
    let mut out = vec![0.0f32; width * height * 3];
    for y in 0..height {
        let row = &mut out[y * width * 3..(y + 1) * width * 3];
        for (x, px) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let at = (y + 2) * pw + x + 2;
            let v = |dy: isize, dx: isize| padded[(at as isize + dy * pw as isize + dx) as usize];
            let centre = v(0, 0);
            let cross_far = v(-2, 0) + v(2, 0) + v(0, -2) + v(0, 2);
            let diagonal = v(-1, -1) + v(-1, 1) + v(1, -1) + v(1, 1);
            let colour = cfa[(y & 1) * 2 + (x & 1)];
            let rgb = if colour == 1 {
                // Green: the other two from the row's and the column's neighbours.
                let along_row =
                    (5.0 * centre + 4.0 * (v(0, -1) + v(0, 1)) - (v(0, -2) + v(0, 2)) - diagonal
                        + 0.5 * (v(-2, 0) + v(2, 0)))
                        / 8.0;
                let along_col =
                    (5.0 * centre + 4.0 * (v(-1, 0) + v(1, 0)) - (v(-2, 0) + v(2, 0)) - diagonal
                        + 0.5 * (v(0, -2) + v(0, 2)))
                        / 8.0;
                if cfa[(y & 1) * 2 + ((x + 1) & 1)] == 0 {
                    [along_row, centre, along_col]
                } else {
                    [along_col, centre, along_row]
                }
            } else {
                let cross = v(-1, 0) + v(1, 0) + v(0, -1) + v(0, 1);
                let green = (4.0 * centre + 2.0 * cross - cross_far) / 8.0;
                let opposite = (6.0 * centre + 2.0 * diagonal - 1.5 * cross_far) / 8.0;
                if colour == 0 {
                    [centre, green, opposite]
                } else {
                    [opposite, green, centre]
                }
            };
            for (o, c) in px.iter_mut().zip(rgb) {
                *o = c.clamp(0.0, 1.0);
            }
        }
    }
    out
}

/// `plane` with two reflected pixels on every side. Reflecting about the edge pixel keeps
/// every padded pixel's filter colour that of its position.
fn pad(plane: &[f32], width: usize, height: usize) -> Vec<f32> {
    let reflect = |i: isize, n: usize| -> usize {
        let n = n as isize;
        let r = if i < 0 {
            -i
        } else if i >= n {
            2 * n - 2 - i
        } else {
            i
        };
        r.clamp(0, n - 1) as usize
    };
    let pw = width + 4;
    let mut padded = vec![0.0f32; pw * (height + 4)];
    for (py, row) in padded.chunks_exact_mut(pw).enumerate() {
        let sy = reflect(py as isize - 2, height);
        let src = &plane[sy * width..(sy + 1) * width];
        row[2..2 + width].copy_from_slice(src);
        for k in 0..2 {
            row[k] = src[reflect(k as isize - 2, width)];
            row[width + 2 + k] = src[reflect((width + k) as isize, width)];
        }
    }
    padded
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use proptest::prelude::*;
    use rstest::rstest;

    const PATTERNS: [[u8; 4]; 4] = [[0, 1, 1, 2], [2, 1, 1, 0], [1, 0, 2, 1], [1, 2, 0, 1]];

    /// A flat colour mosaicked under `cfa`.
    fn mosaic(rgb: [f32; 3], width: usize, height: usize, cfa: [u8; 4]) -> Vec<f32> {
        (0..width * height)
            .map(|i| rgb[cfa[((i / width) & 1) * 2 + ((i % width) & 1)] as usize])
            .collect()
    }

    #[rstest]
    fn a_flat_colour_comes_back_everywhere(
        #[values(0, 1, 2, 3)] pattern: usize,
        #[values((8, 6), (1, 1), (2, 3), (5, 2))] size: (usize, usize),
    ) {
        let (width, height) = size;
        let rgb = [0.6, 0.3, 0.1];
        let cfa = PATTERNS[pattern];
        let out = malvar(&mosaic(rgb, width, height, cfa), width, height, cfa);
        assert_that!(out.len(), eq(width * height * 3));
        // The filters' weights sum to one, so a flat field is reproduced exactly; the
        // tiniest images reflect onto themselves and are only held in range.
        if width >= 3 && height >= 3 {
            for px in out.as_chunks::<3>().0 {
                assert_that!(
                    px,
                    elements_are![near(0.6, 1e-5), near(0.3, 1e-5), near(0.1, 1e-5)]
                );
            }
        }
    }

    #[gtest]
    fn sampled_values_pass_through() {
        let (width, height) = (6, 6);
        let cfa = PATTERNS[0];
        let plane: Vec<f32> = (0..width * height).map(|i| (i % 7) as f32 / 7.0).collect();
        let out = malvar(&plane, width, height, cfa);
        for (i, &v) in plane.iter().enumerate() {
            let colour = cfa[((i / width) & 1) * 2 + ((i % width) & 1)] as usize;
            expect_that!(out[i * 3 + colour], near(v, 1e-6));
        }
    }

    #[rstest]
    fn linear_ramps_are_reproduced_away_from_the_edges(#[values(0, 1, 2, 3)] pattern: usize) {
        // Each channel its own plane a + bx + cy, slopes distinct and non-zero in both
        // directions: Malvar's symmetric filters reproduce any plane exactly, so a tap
        // moved to the wrong side shows wherever the slope along it is non-zero.
        let planes = [
            (0.2, 0.011, 0.023),
            (0.3, 0.031, -0.013),
            (0.6, -0.017, 0.007),
        ];
        let (width, height) = (11, 9);
        let cfa = PATTERNS[pattern];
        let value = |c: usize, x: usize, y: usize| {
            let (a, b, d) = planes[c];
            a + b * x as f32 + d * y as f32
        };
        let plane: Vec<f32> = (0..width * height)
            .map(|i| {
                let (x, y) = (i % width, i / width);
                value(usize::from(cfa[(y & 1) * 2 + (x & 1)]), x, y)
            })
            .collect();
        let out = malvar(&plane, width, height, cfa);
        for y in 2..height - 2 {
            for x in 2..width - 2 {
                for c in 0..3 {
                    assert_that!(out[(y * width + x) * 3 + c], near(value(c, x, y), 1e-5));
                }
            }
        }
    }

    #[test]
    fn padding_reflects_about_the_edge_pixels() {
        // A 5x3 plane numbered row by row; two reflected pixels on every side.
        let plane: Vec<f32> = (0..15).map(|v| v as f32).collect();
        let padded = pad(&plane, 5, 3);
        let row = |r: usize| padded[r * 9..(r + 1) * 9].to_vec();
        assert_that!(row(2), eq(&[2.0, 1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0]));
        // Row -2 reflects to row 2, row -1 to row 1, and row 3 (past the bottom) to row 1.
        assert_that!(row(0)[2..7], eq(&plane[10..15]));
        assert_that!(row(1)[2..7], eq(&plane[5..10]));
        assert_that!(row(5)[2..7], eq(&plane[5..10]));
    }

    proptest! {
        #[test]
        fn output_stays_in_range(
            width in 1usize..12, height in 1usize..12, pattern in 0usize..4,
            seed in any::<u32>(),
        ) {
            let mut s = seed | 1;
            let plane: Vec<f32> = (0..width * height)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 17;
                    s ^= s << 5;
                    (s % 1001) as f32 / 1000.0
                })
                .collect();
            let out = malvar(&plane, width, height, PATTERNS[pattern]);
            prop_assert!(out.iter().all(|v| (0.0..=1.0).contains(v)));
        }
    }
}
