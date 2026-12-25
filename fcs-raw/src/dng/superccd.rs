//! DNGs converted from Fujifilm's older sensors: two photodiodes a site (SuperCCD SR and
//! EXR), and sites in staggered columns (SuperCCD).

use crate::Result;
use crate::camera::fuji::{merged, upright};
use crate::raw::{Black, Raw};

/// Whether a 2x4 filter is a SuperCCD's: red and blue taking turns on the even columns,
/// green on the odd ones, which lie half a row lower.
pub(super) fn is_staggered(rows: usize, cols: usize, pattern: &[u8]) -> bool {
    (rows, cols) == (2, 4) && matches!(pattern, [0, 1, 2, 1, 2, 1, 0, 1] | [2, 1, 0, 1, 0, 1, 2, 1])
}

/// Two photodiodes a site, as two samples of `data`, joined into one. Equally sensitive
/// ones are averaged. Otherwise the more sensitive one is kept, with its highlights from
/// the other (see [`merged`]), and white rises to make room for them. Returns the stops the
/// exposure then changes by: the baseline exposure is meant for the less sensitive one, as
/// Adobe's own renderings of the F600EXR, S200EXR, S3 Pro and S5 Pro show.
pub(super) fn join(
    data: &mut Vec<u16>,
    width: usize,
    black: &mut Black,
    white: &mut [f32; 3],
) -> f32 {
    let of = |s: usize| -> (Vec<u16>, Vec<f32>, f32) {
        let samples = data.iter().skip(s).step_by(2);
        let levels: Vec<f32> = black.levels.iter().skip(s).step_by(2).copied().collect();
        let mean = mean(&levels);
        let clip = white[s] as u16;
        (samples.map(|&v| v.min(clip)).collect(), levels, mean)
    };
    let (first, second) = (of(0), of(1));
    // How much more sensitive the second is, where neither is near its clip.
    let unclipped = 0.6 * (white[0] - first.2);
    let (mut a, mut b) = (0.0f64, 0.0f64);
    for (&x, &y) in first.0.iter().zip(&second.0) {
        let (x, y) = (f32::from(x) - first.2, f32::from(y) - second.2);
        if x.max(y) < unclipped {
            a += f64::from(x);
            b += f64::from(y);
        }
    }
    let ratio = b / a;
    let (main, other, clip) = if ratio > 1.25 {
        (second, first, white[1])
    } else if ratio > 0.0 && ratio < 0.8 {
        (first, second, white[0])
    } else {
        let sites = first.0.iter().zip(&second.0);
        *data = sites.map(|(&x, &y)| x.midpoint(y)).collect();
        let levels = first.1.iter().zip(&second.1);
        black.levels = levels.map(|(x, y)| (x + y) / 2.0).collect();
        return 0.0;
    };
    // `merged` takes one black for both.
    let shift = main.2 - other.2;
    let other = other
        .0
        .iter()
        .map(|&v| (f32::from(v) + shift).round() as u16);
    *data = merged(&main.0, &other.collect::<Vec<_>>(), width, main.2, 4);
    black.levels = main.1;
    let range = (clip - main.2).max(1.0);
    let wide = (4.0 * range).min(65535.0 - main.2).max(range);
    *white = [main.2 + wide; 3];
    (wide / range).log2() - (ratio.log2().abs() as f32)
}

/// `raw`'s default crop, its sites in staggered columns, turned upright and demosaiced.
pub(super) fn turn(raw: &mut Raw) -> Result<()> {
    let too_small = "DNG's staggered image is too small";
    let cfa = raw.cfa.ok_or(too_small)?;
    let (left, top) = (raw.active_area.0 as usize, raw.active_area.1 as usize);
    let (x, y, w, h) = raw.crop;
    let (x, y, w, h) = (x as usize, y as usize, w as usize, h as usize);
    // From a column of red and blue, and whole repeats of the filter: what `upright` takes.
    let (x, w) = (x + x % 2, w.saturating_sub(x % 2) / 4 * 4);
    if w == 0 || h < 2 {
        return Err(too_small.into());
    }
    let mut sites = Vec::with_capacity(w * h);
    for row in y..y + h {
        let line = &raw.data[(top + row) * raw.width + left..];
        sites.extend((x..x + w).map(|col| {
            let v = f32::from(line[col]) - raw.black.at(row, col, 0, 1);
            v.round() as u16
        }));
    }
    let mut image = upright(&sites, w, h, w / 2, h, 0.0).ok_or(too_small)?;
    if cfa.at(y, x) == 2 {
        image
            .data
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .for_each(|p| p.swap(0, 2));
    }
    raw.white = raw.white.map(|v| v - mean(&raw.black.levels));
    raw.black = Black::default();
    (raw.width, raw.height, raw.cpp) = (image.width, image.height, 3);
    (raw.active_area, raw.crop) = (image.area, image.crop);
    (raw.data, raw.cfa) = (image.data, None);
    Ok(())
}

fn mean(levels: &[f32]) -> f32 {
    levels.iter().sum::<f32>() / levels.len().max(1) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    /// Sites 16 wide of up to 400 levels of light, the photodiodes reading it over black 100
    /// and 104 (a level either side of it by column) at the given sensitivities, up to white 4100.
    fn joined(sensitivities: [f32; 2]) -> (Vec<f32>, Vec<u16>, Black, [f32; 3], f32) {
        let light: Vec<f32> = (0..16 * 4096).map(|i| (i * 37 % 400) as f32).collect();
        let [a, b] = sensitivities;
        let mut data = light
            .iter()
            .flat_map(|l| [l * a + 100.0, l * b + 104.0].map(|v| v.round() as u16))
            .collect();
        let mut black = Black {
            repeat: (1, 2),
            levels: vec![99.0, 103.0, 101.0, 105.0],
            ..Black::default()
        };
        let mut white = [4100.0; 3];
        let ev = join(&mut data, 16, &mut black, &mut white);
        (light, data, black, white, ev)
    }

    #[gtest]
    fn equally_sensitive_photodiodes_are_averaged() {
        let (light, data, black, white, ev) = joined([9.0, 10.0]);
        expect_that!(data[0], eq(102));
        expect_that!(data[1], eq((37.0f32 * 9.5 + 102.0) as u16));
        // Each is held to white before.
        let top = light.iter().position(|&l| l == 399.0).unwrap();
        expect_that!(data[top], eq((399.0f32 * 9.0 + 100.0 + 4094.0) as u16 / 2));
        expect_that!(black.levels, eq(&[101.0, 103.0]));
        expect_that!((white, ev), eq(([4100.0; 3], 0.0)));
    }

    #[gtest]
    fn the_less_sensitive_photodiode_gives_the_highlights() {
        for (sensitivities, main) in [([32.0, 2.0], 100.0), ([2.0, 32.0], 104.0)] {
            let (light, data, black, white, ev) = joined(sensitivities);
            expect_that!(black.levels, eq(&[main - 1.0, main + 1.0]));
            // Four times the range, less the stops between the two photodiodes.
            expect_that!(white, each(near(main + 4.0 * (4100.0 - main), 0.1)));
            expect_that!(ev, near(2.0 - 4.0, 0.02));
            for (l, v) in light.iter().zip(&data) {
                // The more sensitive one clips at light 125; past it the other, to the step.
                assert_that!(f32::from(*v), near(l * 32.0 + main, 90.0));
            }
        }
    }

    #[gtest]
    fn sites_near_the_clip_do_not_set_the_ratio() {
        // Over black 2000: 1000 and 250, then one the first photodiode clipped, and 600.
        let mut data: Vec<u16> = vec![3000, 2250, 4100, 2600];
        let mut black = Black {
            levels: vec![2000.0; 2],
            ..Black::default()
        };
        let ev = join(&mut data, 2, &mut black, &mut [4100.0; 3]);
        // Two stops more range, and two between the photodiodes.
        expect_that!(ev, near(0.0, 1e-3));
    }

    #[gtest]
    fn a_wide_range_is_held_to_16_bits() {
        let mut data: Vec<u16> = vec![21000, 2000, 41000, 3000];
        let mut white = [41000.0; 3];
        let mut black = Black {
            levels: vec![1000.0; 2],
            ..Black::default()
        };
        let ev = join(&mut data, 2, &mut black, &mut white);
        expect_that!(white, each(eq(65535.0)));
        // Too few sites to measure the ratio by: the main photodiode's own.
        expect_that!(data, eq(&[21000, 41000]));
        let want = (64535.0f32 / 40000.0).log2() - 20f32.log2();
        expect_that!(ev, near(want, 1e-3));
    }
}
