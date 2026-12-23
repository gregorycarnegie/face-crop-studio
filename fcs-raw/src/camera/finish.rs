//! From a format's samples to a finished [`Raw`]: its filter, black, white, and the colour
//! fitted to the embedded preview.

use super::Image;
use crate::Rgb8;
use crate::develop::{DEFAULT_TONE_CURVE, demosaic::Cfa, fit};
use crate::geometry::Rect;
use crate::raw::{Black, Raw};
use rayon::prelude::*;

/// A 2x2 filter given at the sensor's corner, as seen from `(x, y)`.
pub(crate) fn shifted(cfa: [u8; 4], x: u32, y: u32) -> [u8; 4] {
    let (dx, dy) = ((x & 1) as usize, (y & 1) as usize);
    [0, 1, 2, 3].map(|p| cfa[(((p >> 1) + dy) & 1) * 2 + (((p & 1) + dx) & 1)])
}

/// Black per filter position from the masked columns left of `area` (or the rows above
/// it). Which of them are masked is read from the samples, not the maker note's borders,
/// which some cameras set past the first exposed columns: the run of columns from the edge
/// that stay at the darkest level, less one at each end where the sensor bleeds.
pub(crate) fn masked_black(data: &[u16], width: usize, (ax, ay, aw, ah): Rect) -> Option<[f32; 4]> {
    let (ax, ay, aw, ah) = (ax as usize, ay as usize, aw as usize, ah as usize);
    let mean = |pixels: &mut dyn Iterator<Item = usize>| {
        let (sum, n) = pixels.fold((0u64, 0u64), |(s, n), i| (s + u64::from(data[i]), n + 1));
        sum as f64 / n.max(1) as f64
    };
    let col_means: Vec<f64> = (0..ax)
        .map(|x| mean(&mut (ay..ay + ah).step_by(4).map(|y| y * width + x)))
        .collect();
    let row_means: Vec<f64> = (0..ay)
        .map(|y| mean(&mut (ax..ax + aw).step_by(4).map(|x| y * width + x)))
        .collect();
    let dark_run = |means: &[f64]| {
        let lo = means.iter().copied().fold(f64::INFINITY, f64::min);
        let n = means
            .iter()
            .take_while(|&&m| m <= lo + (lo * 0.02).max(16.0))
            .count();
        (n >= 6).then(|| 1..n - 1)
    };
    let (cols, rows) = if let Some(cols) = dark_run(&col_means) {
        (cols, ay..ay + ah)
    } else {
        (ax..ax + aw, dark_run(&row_means)?)
    };
    let mut sum = [0u64; 4];
    let mut n = [0u64; 4];
    for y in rows {
        for x in cols.clone() {
            // Positions counted from the area's corner, as Black holds them.
            let p = ((y + 2 - ay % 2) & 1) * 2 + ((x + 2 - ax % 2) & 1);
            sum[p] += u64::from(data[y * width + x]);
            n[p] += 1;
        }
    }
    (n.iter().all(|&c| c > 0)).then(|| [0, 1, 2, 3].map(|p| sum[p] as f32 / n[p] as f32))
}

/// The image's filter, from its metadata or else from its samples: the greens are the
/// diagonal whose neighbours correlate best (red and blue can match in level, as GITUP's
/// do, but not move together as closely). Which of the other two is red no longer matters
/// once the colour is fitted to the preview; without one it is a guess.
pub(crate) fn filter_of(image: &Image) -> [u8; 4] {
    let (ax, ay, aw, ah) = image.area;
    let (ax, ay, aw, ah) = (ax as usize, ay as usize, aw as usize, ah as usize);
    // Sums of a, b, a², b² and ab for each diagonal pair.
    let add = |s: &mut [u64; 5], a: u16, b: u16| {
        let (a, b) = (u64::from(a), u64::from(b));
        for (acc, v) in s.iter_mut().zip([a, b, a * a, b * b, a * b]) {
            *acc += v;
        }
    };
    let step = 2 * (ah / 128).max(1);
    let rows = ah.saturating_sub(1).div_ceil(step);
    let n = (rows * aw.saturating_sub(1).div_ceil(2)) as f64;
    let [main, anti] = (0..rows)
        .into_par_iter()
        .map(|k| {
            let row = |dy: usize| &image.data[(ay + k * step + dy) * image.width + ax..][..aw];
            let mut sums = [[0u64; 5]; 2];
            let quads = row(0)
                .as_chunks::<2>()
                .0
                .iter()
                .zip(row(1).as_chunks::<2>().0);
            for (&[a, b], &[c, d]) in quads {
                add(&mut sums[0], a, d);
                add(&mut sums[1], b, c);
            }
            sums
        })
        .reduce(
            || [[0; 5]; 2],
            |a, b| std::array::from_fn(|k| std::array::from_fn(|i| a[k][i] + b[k][i])),
        )
        .map(|sums| sums.map(|v| v as f64));
    let corr = |[a, b, aa, bb, ab]: [f64; 5]| {
        let cov = ab - a * b / n;
        cov / ((aa - a * a / n) * (bb - b * b / n))
            .sqrt()
            .max(f64::MIN_POSITIVE)
    };
    // Greens share a level where red and blue rarely do: a clear split of the diagonals'
    // levels decides first (Kodak's companded DCS 460, whose correlations tie).
    let close = |s: [f64; 5]| (s[0] - s[1]).abs() <= 0.03 * s[0].max(s[1]);
    let apart = |s: [f64; 5]| s[0].max(s[1]) > 1.25 * s[0].min(s[1]);
    let main_green = if close(main) && apart(anti) {
        true
    } else if close(anti) && apart(main) {
        false
    } else {
        corr(main) >= corr(anti)
    };
    let guess = if main_green {
        [1, 0, 2, 1]
    } else {
        [0, 1, 1, 2]
    };
    // A hint whose greens agree with the samples also says which of the others is red.
    match image.hint {
        Some(h) if (h[0] == 1) == (guess[0] == 1) => h,
        _ => guess,
    }
}

/// The finished [`Raw`]: levels, filter and colour.
pub(crate) fn finish(image: Image, previews: &[&[u8]], orientation: u32) -> Raw {
    finish_with(image, previews, &[], orientation)
}

/// As [`finish`], fitting to `thumbnails` (decoded RGB) where no JPEG preview fits.
pub(crate) fn finish_with(
    image: Image,
    previews: &[&[u8]],
    thumbnails: &[Rgb8],
    orientation: u32,
) -> Raw {
    let previews = fit::Previews::new(previews, thumbnails, &DEFAULT_TONE_CURVE);
    finish_fitted(image, &previews, orientation)
}

/// As [`finish_with`], to previews gathered (and perhaps decoded) already.
pub(crate) fn finish_fitted(image: Image, previews: &fit::Previews, orientation: u32) -> Raw {
    // Three samples a pixel are full colour (Canon's sRAW), with no filter to find.
    let cpp = if image.data.len() == image.width * image.height * 3 {
        3
    } else {
        1
    };
    let (guess, stated) = match image.cfa {
        _ if cpp == 3 => (None, true),
        Some(_) => (None, true),
        None => {
            let guess = filter_of(&image);
            (Some(guess), image.hint == Some(guess))
        }
    };
    let cfa = image.cfa.or(guess.map(Cfa::bayer));
    let (ax, ay, aw, ah) = image.area;
    let white = image.white.unwrap_or_else(|| {
        let rows = (ay as usize..(ay + ah) as usize).into_par_iter();
        let top = rows.map(|y| {
            let row = &image.data[(y * image.width + ax as usize) * cpp..][..aw as usize * cpp];
            row.iter().fold(0, |top, &v| v.max(top))
        });
        f32::from(top.max().unwrap_or(0))
    });
    let black = image.black.unwrap_or([0.0; 4]);
    let mut raw = Raw {
        width: image.width,
        height: image.height,
        cpp,
        data: image.data,
        cfa,
        active_area: image.area,
        crop: image.crop,
        black: Black {
            repeat: if cpp == 3 { (1, 1) } else { (2, 2) },
            levels: if cpp == 3 {
                black[..3].to_vec()
            } else {
                black.to_vec()
            },
            ..Black::default()
        },
        white: [white.max(black.iter().copied().fold(0.0, f32::max) + 1.0); 3],
        neutral: [1.0; 3],
        xyz_to_cam: None,
        hue_sat_map: None,
        look_table: None,
        tone_curve: Some(DEFAULT_TONE_CURVE.to_vec()),
        exposure: 0.0,
        warp: None,
        orientation: if (1..=8).contains(&orientation) {
            orientation as u16
        } else {
            1
        },
        partial: false,
    };
    let mut taken = Vec::new();
    let mut fit = |raw: &Raw| previews.fit(raw, &mut taken);
    let mut fitted = fit(&raw);
    if let Some(guess) = guess {
        // The filter was read from the samples: keep whichever reading fits the preview
        // best, red and blue either way round and the greens on either diagonal. A hint the
        // greens agree with gives way only to red and blue swapped fitting at least twice as
        // well: Kodak's Z990 says RGGB of a BGGR sensor (fits 4x apart), while a monochrome
        // preview (the P712's) fits either within a percent.
        let margin = if stated { 2.0 } else { 1.0 };
        let bayers = [[0, 1, 1, 2], [2, 1, 1, 0], [1, 0, 2, 1], [1, 2, 0, 1]];
        let swapped = guess.map(|c| 2 - c);
        for other in bayers
            .into_iter()
            .filter(|&b| b != guess && (!stated || b == swapped))
        {
            let keep = raw.cfa;
            raw.cfa = Some(Cfa::bayer(other));
            match fit(&raw) {
                Some(found) if fitted.is_none_or(|(_, residual)| found.1 * margin < residual) => {
                    fitted = Some(found)
                }
                _ => raw.cfa = keep,
            }
        }
    }
    if let Some(f) = fitted.map(|(f, _)| f).or_else(|| fit::grey_world(&raw)) {
        raw.xyz_to_cam = Some(f.xyz_to_cam);
        raw.neutral = f.neutral;
        raw.exposure = f.exposure;
    }
    raw
}
