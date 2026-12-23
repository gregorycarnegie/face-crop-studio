//! Bayer demosaicing by Malvar, He and Cutler, "High-quality linear interpolation for
//! demosaicing of Bayer-patterned color images" (ICASSP 2004): bilinear interpolation
//! corrected by the gradient of the colour that was sampled. Fixed 5x5 linear filters, so
//! it vectorises well; edges reflect the image, keeping the filter pattern in step.
//!
//! Other patterns (X-Trans) are demosaiced by colour difference: green from its nearest
//! samples, then red and blue as green plus the nearby difference from green.

use rayon::prelude::*;
use wide::f32x8;

/// A colour filter's repeating pattern (0 red, 1 green, 2 blue), row by row from the
/// active area's top-left corner: 2x2 for Bayer sensors, 6x6 for X-Trans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cfa {
    width: usize,
    height: usize,
    colours: [u8; 36],
}

impl Cfa {
    /// A 2x2 pattern; colours past blue are taken as blue.
    pub fn bayer(colours: [u8; 4]) -> Self {
        let mut c = [0; 36];
        for (o, v) in c.iter_mut().zip(colours) {
            *o = v.min(2);
        }
        Cfa {
            width: 2,
            height: 2,
            colours: c,
        }
    }

    /// A pattern of up to 6x6, or `None` if the colours do not fill it or one is not red,
    /// green or blue.
    pub fn new(width: usize, height: usize, colours: &[u8]) -> Option<Self> {
        if !(1..=6).contains(&width)
            || !(1..=6).contains(&height)
            || colours.len() != width * height
            || colours.iter().any(|&c| c > 2)
        {
            return None;
        }
        let mut c = [0; 36];
        c[..colours.len()].copy_from_slice(colours);
        Some(Cfa {
            width,
            height,
            colours: c,
        })
    }

    /// The colour at row `y`, column `x` of the active area.
    pub fn at(&self, y: usize, x: usize) -> u8 {
        self.colours[y % self.height * self.width + x % self.width]
    }

    /// The pattern's width and height.
    pub fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// The four colours of a 2x2 pattern.
    pub fn as_bayer(&self) -> Option<[u8; 4]> {
        (self.size() == (2, 2)).then(|| [0, 1, 2, 3].map(|i| self.colours[i]))
    }
}

/// Demosaic `plane` under any pattern by colour difference, into interleaved RGB clamped
/// to [0, 1]: green from the green samples around each pixel (orthogonal ones counting
/// twice as much as diagonal ones, the next ring out if there are none), then red and blue
/// as green plus the difference from green at that colour's samples within two pixels,
/// nearer ones counting more.
#[cfg(test)]
pub fn by_difference(plane: &[f32], width: usize, height: usize, cfa: &Cfa) -> Vec<f32> {
    let d = Difference::new(plane, width, height, cfa);
    all_rows(width, height, |y, row| d.row(y, row))
}

/// Demosaic `plane` (`width` x `height`, values in [0, 1]) under the 2x2 filter `cfa`
/// (0 red, 1 green, 2 blue, row by row) into interleaved RGB clamped to [0, 1].
#[cfg(test)]
pub fn malvar(plane: &[f32], width: usize, height: usize, cfa: [u8; 4]) -> Vec<f32> {
    let m = Malvar::new(width, height, cfa, |y, row: &mut [f32]| {
        row.copy_from_slice(&plane[y * width..(y + 1) * width])
    });
    all_rows(width, height, |y, row| m.row(y, row))
}

/// Every row of a `width` x `height` RGB image as `row` fills them, in parallel.
#[cfg(test)]
fn all_rows(width: usize, height: usize, row: impl Fn(usize, &mut [f32]) + Sync) -> Vec<f32> {
    let mut out = vec![0.0f32; width * height * 3];
    out.par_chunks_exact_mut((width * 3).max(1))
        .enumerate()
        .for_each(|(y, r)| row(y, r));
    out
}

/// The demosaic by colour difference ([`by_difference`]) a row at a time, its green found.
pub struct Difference<'a> {
    plane: &'a [f32],
    green: Vec<f32>,
    width: usize,
    height: usize,
    cfa: &'a Cfa,
    /// Per pattern position, then radius (1 to 3) and colour: the neighbours [`Self::mean`]
    /// weighs away from the image's edges, in its order, with their weights.
    taps: Vec<[[Vec<Tap>; 3]; 3]>,
}

/// A neighbour's row and column offsets, and its weight.
type Tap = (isize, isize, f32);

impl<'a> Difference<'a> {
    /// How far [`Self::mean`] reaches.
    const REACH: usize = 3;

    pub fn new(plane: &'a [f32], width: usize, height: usize, cfa: &'a Cfa) -> Self {
        let (pw, ph) = cfa.size();
        let taps = (0..pw * ph)
            .map(|phase| {
                let (py, px) = (phase / pw, phase % pw);
                std::array::from_fn(|r| {
                    let radius = r as isize + 1;
                    std::array::from_fn(|want| {
                        let mut taps = Vec::new();
                        for dy in -radius..=radius {
                            for dx in -radius..=radius {
                                // Positions offset by whole patterns, so never negative.
                                let (yy, xx) =
                                    ((py + 6 * ph) as isize + dy, (px + 6 * pw) as isize + dx);
                                if (dy, dx) != (0, 0)
                                    && cfa.at(yy as usize, xx as usize) == want as u8
                                {
                                    taps.push((dy, dx, 1.0 / (dy * dy + dx * dx) as f32));
                                }
                            }
                        }
                        taps
                    })
                })
            })
            .collect();
        let mut d = Difference {
            plane,
            green: Vec::new(),
            width,
            height,
            cfa,
            taps,
        };
        let sample = |y: usize, x: usize| plane[y * width + x];
        let mut green = vec![0.0f32; width * height];
        green
            .par_chunks_exact_mut(width.max(1))
            .enumerate()
            .for_each(|(y, row)| {
                for (x, g) in row.iter_mut().enumerate() {
                    *g = if cfa.at(y, x) == 1 {
                        sample(y, x)
                    } else {
                        d.mean(y, x, 1, 1, sample)
                            .or_else(|| d.mean(y, x, 2, 1, sample))
                            .unwrap_or(sample(y, x))
                    };
                }
            });
        d.green = green;
        d
    }

    /// The `want` samples' `value` within `radius` of (`y`, `x`), weighted by inverse squared
    /// distance, or `None` without any.
    fn mean(
        &self,
        y: usize,
        x: usize,
        radius: isize,
        want: u8,
        value: impl Fn(usize, usize) -> f32,
    ) -> Option<f32> {
        let (mut sum, mut weight) = (0.0f32, 0.0f32);
        let inside = y >= Self::REACH
            && x >= Self::REACH
            && y + Self::REACH < self.height
            && x + Self::REACH < self.width;
        if inside {
            let (pw, ph) = self.cfa.size();
            let phase = (y % ph) * pw + x % pw;
            for &(dy, dx, w) in &self.taps[phase][radius as usize - 1][usize::from(want)] {
                sum += w * value(y.wrapping_add_signed(dy), x.wrapping_add_signed(dx));
                weight += w;
            }
            return (weight > 0.0).then(|| sum / weight);
        }
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                let (yy, xx) = (y as isize + dy, x as isize + dx);
                if (dy, dx) == (0, 0) || yy < 0 || xx < 0 {
                    continue;
                }
                let (yy, xx) = (yy as usize, xx as usize);
                if yy >= self.height || xx >= self.width || self.cfa.at(yy, xx) != want {
                    continue;
                }
                let w = 1.0 / (dy * dy + dx * dx) as f32;
                sum += w * value(yy, xx);
                weight += w;
            }
        }
        (weight > 0.0).then(|| sum / weight)
    }

    /// Row `y`'s interleaved RGB.
    pub fn row(&self, y: usize, out: &mut [f32]) {
        let width = self.width;
        let sample = |y: usize, x: usize| self.plane[y * width + x];
        let difference = |y: usize, x: usize| sample(y, x) - self.green[y * width + x];
        for x in 0..width {
            let g = self.green[y * width + x];
            let own = self.cfa.at(y, x);
            let mut rgb = [0.0f32, g, 0.0];
            for c in [0u8, 2] {
                rgb[usize::from(c)] = if own == c {
                    sample(y, x)
                } else {
                    g + self
                        .mean(y, x, 2, c, difference)
                        .or_else(|| self.mean(y, x, 3, c, difference))
                        .unwrap_or(0.0)
                };
            }
            for (o, v) in out[x * 3..][..3].iter_mut().zip(rgb) {
                *o = v.clamp(0.0, 1.0);
            }
        }
    }
}

// Which of Malvar's sums a channel takes, in `row`'s eight-wide loop.
const ROW: usize = 0;
const COL: usize = 1;
const CENTRE: usize = 2;
const GREEN: usize = 3;
const OPPOSITE: usize = 4;

/// Malvar's demosaic ([`malvar`]) a row at a time, from the plane padded once.
pub struct Malvar {
    padded: Vec<f32>,
    width: usize,
    cfa: [u8; 4],
}

impl Malvar {
    /// From the plane's rows as `row` fills them.
    pub fn new(
        width: usize,
        height: usize,
        cfa: [u8; 4],
        row: impl Fn(usize, &mut [f32]) + Sync,
    ) -> Self {
        Malvar {
            padded: pad(width, height, row),
            width,
            cfa,
        }
    }

    /// Row `y`'s interleaved RGB.
    pub fn row(&self, y: usize, out: &mut [f32]) {
        let (pw, padded, cfa) = (self.width + 4, &self.padded, self.cfa);
        let (eights, _) = out.as_chunks_mut::<24>();
        let done = eights.len() * 8;
        // Eight pixels at a time, every lane working both sites' sums as the loop below
        // does, then taking its own: a row's sites alternate by column, from an even one.
        let sources = [0, 1].map(|p| {
            let colour = cfa[(y & 1) * 2 + p];
            if colour == 1 {
                if cfa[(y & 1) * 2 + (1 - p)] == 0 {
                    [ROW, CENTRE, COL]
                } else {
                    [COL, CENTRE, ROW]
                }
            } else if colour == 0 {
                [CENTRE, GREEN, OPPOSITE]
            } else {
                [OPPOSITE, GREEN, CENTRE]
            }
        });
        let even =
            f32x8::from([0, 1, 2, 3, 4, 5, 6, 7].map(|l| if l % 2 == 0 { -1.0 } else { 1.0 }))
                .simd_lt(f32x8::ZERO);
        for (chunk, px) in eights.iter_mut().enumerate() {
            let at = (y + 2) * pw + chunk * 8 + 2;
            let v = |dy: isize, dx: isize| {
                let i = (at as isize + dy * pw as isize + dx) as usize;
                f32x8::from(&padded[i..i + 8])
            };
            let s = f32x8::splat;
            let centre = v(0, 0);
            let cross_far = v(-2, 0) + v(2, 0) + v(0, -2) + v(0, 2);
            let diagonal = v(-1, -1) + v(-1, 1) + v(1, -1) + v(1, 1);
            let along_row =
                (s(5.0) * centre + s(4.0) * (v(0, -1) + v(0, 1)) - (v(0, -2) + v(0, 2)) - diagonal
                    + s(0.5) * (v(-2, 0) + v(2, 0)))
                    / s(8.0);
            let along_col =
                (s(5.0) * centre + s(4.0) * (v(-1, 0) + v(1, 0)) - (v(-2, 0) + v(2, 0)) - diagonal
                    + s(0.5) * (v(0, -2) + v(0, 2)))
                    / s(8.0);
            let cross = v(-1, 0) + v(1, 0) + v(0, -1) + v(0, 1);
            let green = (s(4.0) * centre + s(2.0) * cross - cross_far) / s(8.0);
            let opposite = (s(6.0) * centre + s(2.0) * diagonal - s(1.5) * cross_far) / s(8.0);
            let sums = [along_row, along_col, centre, green, opposite];
            let rgb: [[f32; 8]; 3] = std::array::from_fn(|k| {
                let pick = even.select(sums[sources[0][k]], sums[sources[1][k]]);
                crate::color::clamp8(pick, 0.0, 1.0).to_array()
            });
            for (l, o) in px.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                *o = [rgb[0][l], rgb[1][l], rgb[2][l]];
            }
        }
        for (x, px) in out.as_chunks_mut::<3>().0.iter_mut().enumerate().skip(done) {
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
}

/// The plane whose rows `fill` gives, with two reflected pixels on every side. Reflecting
/// about the edge pixel keeps every padded pixel's filter colour that of its position.
fn pad(width: usize, height: usize, fill: impl Fn(usize, &mut [f32]) + Sync) -> Vec<f32> {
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
    padded.par_chunks_exact_mut(pw).enumerate().for_each_init(
        || vec![0.0f32; width],
        |line, (py, row)| {
            fill(reflect(py as isize - 2, height), line);
            row[2..2 + width].copy_from_slice(line);
            for px in [0, 1, width + 2, width + 3] {
                row[px] = line[reflect(px as isize - 2, width)];
            }
        },
    );
    padded
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use proptest::prelude::*;
    use rstest::rstest;

    const PATTERNS: [[u8; 4]; 4] = [[0, 1, 1, 2], [2, 1, 1, 0], [1, 0, 2, 1], [1, 2, 0, 1]];

    /// Fujifilm's X-Trans pattern.
    const XTRANS: [u8; 36] = [
        1, 1, 0, 1, 1, 2, 1, 1, 2, 1, 1, 0, 2, 0, 1, 0, 2, 1, 1, 1, 2, 1, 1, 0, 1, 1, 0, 1, 1, 2,
        0, 2, 1, 2, 0, 1,
    ];

    #[gtest]
    fn patterns_wrap_and_refuse_what_is_not_a_filter() {
        let x = Cfa::new(6, 6, &XTRANS).unwrap();
        expect_that!(x.at(7, 8), eq(x.at(1, 2)));
        expect_that!(x.as_bayer(), none());
        expect_that!(Cfa::bayer([0, 1, 1, 2]).as_bayer(), some(eq([0, 1, 1, 2])));
        expect_that!(Cfa::new(6, 6, &XTRANS[..35]), none());
        expect_that!(Cfa::new(2, 2, &[0, 1, 3, 2]), none());
        expect_that!(Cfa::new(7, 1, &[1; 7]), none());
    }

    proptest! {
        #[test]
        fn a_flat_colour_survives_any_pattern(
            rgb in [0.05f32..0.95, 0.05f32..0.95, 0.05f32..0.95],
            bayer in any::<bool>(),
        ) {
            let cfa = if bayer { Cfa::bayer([1, 0, 2, 1]) } else { Cfa::new(6, 6, &XTRANS).unwrap() };
            let (w, h) = (13, 11);
            let plane: Vec<f32> = (0..w * h).map(|i| rgb[usize::from(cfa.at(i / w, i % w))]).collect();
            let out = by_difference(&plane, w, h, &cfa);
            for px in out.chunks(3) {
                for c in 0..3 {
                    prop_assert!((px[c] - rgb[c]).abs() < 1e-5);
                }
            }
        }
    }

    #[gtest]
    fn a_gradient_stays_a_gradient_under_x_trans() {
        // Grey ramping left to right: every channel follows it to within a step.
        let cfa = Cfa::new(6, 6, &XTRANS).unwrap();
        let (w, h) = (24, 12);
        let plane: Vec<f32> = (0..w * h).map(|i| (i % w) as f32 / w as f32).collect();
        let out = by_difference(&plane, w, h, &cfa);
        for y in 2..h - 2 {
            for x in 2..w - 2 {
                for c in 0..3 {
                    let v = out[(y * w + x) * 3 + c];
                    expect_that!((v - x as f32 / w as f32).abs(), lt(1.0 / w as f32));
                }
            }
        }
    }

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
        let padded = pad(5, 3, |y, row| row.copy_from_slice(&plane[y * 5..y * 5 + 5]));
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
