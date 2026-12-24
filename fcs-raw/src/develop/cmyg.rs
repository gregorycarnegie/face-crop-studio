//! Four-colour filters (cyan, magenta, yellow and green; or Sony's red, green, blue and
//! emerald): interpolated to red, green and blue samples, so the rest of the pipeline sees a
//! three-sample image whose colour is fitted to the preview as any other.

use crate::camera::Image;

/// What the output's zero sits on, so differences below black are not clipped.
const PEDESTAL: f32 = 256.0;

/// `image` with its filter `pattern` (TIFF/EP codes: 1 green, 3 cyan, 4 magenta, 5 yellow;
/// `width` across, row by row from the corner) developed to three samples a pixel. `None`
/// when the pattern is not one of each of those four, or a 3x3 neighbourhood can miss one.
pub(crate) fn developed(image: Image, pattern: &[u8], width: usize) -> Option<Image> {
    let height = pattern.len().checked_div(width)?;
    if width == 0 || height == 0 || pattern.len() != width * height {
        return None;
    }
    let slot = |c: u8| [3, 4, 5, 1].iter().position(|&k| k == c);
    let colours: Vec<usize> = pattern.iter().map(|&c| slot(c)).collect::<Option<_>>()?;
    // Every 3x3 neighbourhood of the repeating pattern must hold all four colours.
    for y in 0..height {
        for x in 0..width {
            let mut seen = [false; 4];
            for dy in 0..3 {
                for dx in 0..3 {
                    seen[colours[(y + dy) % height * width + (x + dx) % width]] = true;
                }
            }
            if seen.contains(&false) {
                return None;
            }
        }
    }
    // Least squares for C = G + B, M = R + B, Y = R + G and G.
    Some(develop(image, &colours, width, height, |[c, m, ye, g]| {
        [
            (3.0 * m + 4.0 * ye - 3.0 * c - g) / 7.0,
            (2.0 * c - 2.0 * m + 2.0 * ye + 3.0 * g) / 7.0,
            (4.0 * c + 3.0 * m - 3.0 * ye - g) / 7.0,
        ]
    }))
}

/// `image` under a 2x2 filter whose `colours` (row by row from the corner) are 0 red, 1
/// green, 2 blue and 3 emerald, developed to three samples a pixel; emerald is counted as
/// green, the preview fit correcting the difference.
pub(crate) fn emerald(image: Image, colours: [usize; 4]) -> Image {
    develop(image, &colours, 2, 2, |[r, g, b, e]| [r, (g + e) / 2.0, b])
}

/// `image` under the repeating `width` x `height` filter `colours` (slots 0 to 3), each
/// pixel's four means over its 3x3 neighbourhood mapped to RGB by `mix`.
fn develop(
    image: Image,
    colours: &[usize],
    width: usize,
    height: usize,
    mix: impl Fn([f32; 4]) -> [f32; 3],
) -> Image {
    let (w, h) = (image.width, image.height);
    let black = image.black.map_or(0.0, |b| b[0]);
    let mut out = vec![0u16; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let (mut sum, mut n) = ([0.0f32; 4], [0u32; 4]);
            for yy in y.saturating_sub(1)..(y + 2).min(h) {
                for xx in x.saturating_sub(1)..(x + 2).min(w) {
                    let k = colours[yy % height * width + xx % width];
                    sum[k] += f32::from(image.data[yy * w + xx]) - black;
                    n[k] += 1;
                }
            }
            // A corner can miss a colour; it takes the mean of those it has.
            let have: Vec<f32> = (0..4)
                .filter(|&k| n[k] > 0)
                .map(|k| sum[k] / n[k] as f32)
                .collect();
            let fill = have.iter().sum::<f32>() / have.len() as f32;
            let rgb = mix([0, 1, 2, 3].map(|k| if n[k] > 0 { sum[k] / n[k] as f32 } else { fill }));
            for (o, v) in out[(y * w + x) * 3..][..3].iter_mut().zip(rgb) {
                *o = (v + PEDESTAL).clamp(0.0, 65535.0) as u16;
            }
        }
    }
    Image {
        data: out,
        cfa: None,
        hint: None,
        black: Some([PEDESTAL; 4]),
        // The sensor's range, on the same scale: an RGB unit is a filter sample's.
        white: image.white.map(|w| PEDESTAL + w - black),
        ..image
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use rstest::rstest;

    fn mosaic(
        w: usize,
        h: usize,
        pattern: &[u8],
        width: usize,
        rgb: [f32; 3],
        black: f32,
    ) -> Image {
        let height = pattern.len() / width;
        let [r, g, b] = rgb;
        let data = (0..w * h)
            .map(|i| {
                let v = match pattern[i / w % height * width + i % w % width] {
                    3 => g + b,
                    4 => r + b,
                    5 => r + g,
                    _ => g,
                };
                (v + black) as u16
            })
            .collect();
        Image {
            width: w,
            height: h,
            data,
            cfa: None,
            hint: None,
            area: (0, 0, w as u32, h as u32),
            crop: (0, 0, w as u32, h as u32),
            black: Some([black; 4]),
            white: Some(4095.0),
        }
    }

    #[rstest]
    #[case::nikon(&[1, 4, 5, 3], 2)]
    #[case::canon(&[5, 3, 4, 1, 3, 5, 1, 4, 5, 3, 1, 4, 3, 5, 4, 1], 2)]
    fn a_flat_colour_comes_back_as_itself(#[case] pattern: &[u8], #[case] width: usize) {
        let (w, h) = (6, 10);
        let image = mosaic(w, h, pattern, width, [70.0, 300.0, 130.0], 34.0);
        let out = developed(image, pattern, width).unwrap();
        assert_that!(out.data.len(), eq(w * h * 3));
        assert_that!(out.black, some(eq([PEDESTAL; 4])));
        assert_that!(out.white, some(eq(PEDESTAL + 4095.0 - 34.0)));
        // Interior pixels see every colour; the corners fall back on a mean.
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let p = &out.data[(y * w + x) * 3..][..3];
                assert_that!(p, eq(&[326, 556, 386]));
            }
        }
    }

    #[gtest]
    fn other_patterns_are_refused() {
        let image = || mosaic(4, 4, &[1, 4, 5, 3], 2, [1.0; 3], 0.0);
        expect_true!(developed(image(), &[0, 1, 1, 2], 2).is_none());
        expect_true!(developed(image(), &[1, 4, 5], 2).is_none());
        // One row of all four: three across miss one.
        expect_true!(developed(image(), &[1, 4, 5, 3], 4).is_none());
        expect_true!(developed(image(), &[1, 4, 5, 3], 0).is_none());
    }
}
