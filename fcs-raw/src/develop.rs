//! Developing a [`Raw`] into 8-bit sRGB: black and white levels, white balance, demosaic,
//! the default crop, camera to sRGB colour and the sRGB transfer curve.

use crate::{Raw, Result, color, demosaic};

/// An 8-bit sRGB image, interleaved RGB, row by row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rgb8 {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// `width * height * 3` bytes.
    pub pixels: Vec<u8>,
}

impl Raw {
    /// Develop into 8-bit sRGB, not yet oriented: apply [`Raw::orientation`] to display it.
    ///
    /// shortcut: one thread; band the rows across threads when single-image latency
    /// matters more than batch throughput.
    pub fn develop(&self) -> Result<Rgb8> {
        let (ax, ay, aw, ah) = self.active_area;
        let (ax, ay, aw, ah) = (ax as usize, ay as usize, aw as usize, ah as usize);
        let cpp = self.cpp;
        if self.data.len() < self.width * self.height * cpp
            || ax + aw > self.width
            || ay + ah > self.height
        {
            return Err("RAW image is smaller than its active area".into());
        }
        let mul = balance(self.neutral);
        // The active area's samples, linear, balanced and clipped at white so highlights
        // that clipped in one channel stay neutral instead of turning magenta.
        let level = |y: usize, x: usize, s: usize, gain: f32| -> f32 {
            let v = f32::from(self.data[((ay + y) * self.width + ax + x) * cpp + s]);
            let black = self.black.at(y, x, s, cpp);
            let range = (self.white[s] - black).max(1.0);
            ((v - black) / range * gain).clamp(0.0, 1.0)
        };
        let rgb: Vec<f32> = match self.cfa {
            Some(cfa) => {
                let plane: Vec<f32> = (0..ah)
                    .flat_map(|y| (0..aw).map(move |x| (y, x)))
                    .map(|(y, x)| level(y, x, 0, mul[cfa[(y & 1) * 2 + (x & 1)] as usize]))
                    .collect();
                demosaic::malvar(&plane, aw, ah, cfa)
            }
            None if cpp == 3 => (0..ah)
                .flat_map(|y| (0..aw * 3).map(move |i| (y, i)))
                .map(|(y, i)| level(y, i / 3, i % 3, mul[i % 3]))
                .collect(),
            None => (0..ah)
                .flat_map(|y| (0..aw).map(move |x| (y, x)))
                .flat_map(|(y, x)| [level(y, x, 0, 1.0); 3])
                .collect(),
        };

        let to_srgb = color::srgb_from_camera(self.xyz_to_cam.as_ref());
        let curve = color::srgb_curve();
        let top = (color::CURVE_SIZE - 1) as f32;
        let (cx, cy, cw, ch) = self.crop;
        let (cx, cy, cw, ch) = (cx as usize, cy as usize, cw as usize, ch as usize);
        if cx + cw > aw || cy + ch > ah {
            return Err("RAW default crop leaves the active area".into());
        }
        let mut pixels = Vec::with_capacity(cw * ch * 3);
        for y in cy..cy + ch {
            let row = &rgb[(y * aw + cx) * 3..(y * aw + cx + cw) * 3];
            for px in row.as_chunks::<3>().0 {
                for v in color::apply(&to_srgb, *px) {
                    pixels.push(curve[(v.clamp(0.0, 1.0) * top + 0.5) as usize]);
                }
            }
        }
        Ok(Rgb8 {
            width: cw,
            height: ch,
            pixels,
        })
    }
}

/// White-balance gains from the camera neutral, the smallest one, so no channel is
/// darkened and white clips in all channels together.
fn balance(neutral: [f32; 3]) -> [f32; 3] {
    let inv = neutral.map(|n| if n > 0.0 { 1.0 / n } else { 1.0 });
    let least = inv.iter().copied().fold(f32::INFINITY, f32::min);
    inv.map(|g| g / least)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Black;
    use googletest::prelude::*;

    fn raw(cpp: usize, cfa: Option<[u8; 4]>, data: Vec<u16>, width: usize, height: usize) -> Raw {
        Raw {
            width,
            height,
            cpp,
            data,
            cfa,
            active_area: (0, 0, width as u32, height as u32),
            crop: (0, 0, width as u32, height as u32),
            black: Black {
                repeat: (1, 1),
                levels: vec![0.0; cpp],
                ..Black::default()
            },
            white: [1000.0; 3],
            neutral: [1.0; 3],
            xyz_to_cam: None,
            orientation: 1,
        }
    }

    #[test]
    fn white_and_black_reach_the_ends_of_the_range() {
        let image = raw(3, None, vec![1000, 1000, 1000, 0, 0, 0], 2, 1)
            .develop()
            .unwrap();
        assert_that!(
            image.pixels,
            elements_are![eq(&255), eq(&255), eq(&255), eq(&0), eq(&0), eq(&0)]
        );
    }

    #[gtest]
    fn black_level_and_white_balance_apply_per_channel() {
        let mut r = raw(3, None, vec![600, 350, 225], 1, 1);
        r.black.levels = vec![100.0, 100.0, 100.0];
        r.white = [1100.0; 3];
        // Neutral (0.5, 0.25, 0.125): gains 1, 2, 4, so (0.5, 0.25, 0.125) of range is grey.
        r.neutral = [1.0, 0.5, 0.25];
        let px = r.develop().unwrap().pixels;
        expect_that!(px[0], eq(px[1]));
        expect_that!(px[1], eq(px[2]));
    }

    #[gtest]
    fn a_flat_grey_mosaic_develops_to_flat_grey_inside_its_crop() {
        let mut r = raw(1, Some([0, 1, 1, 2]), vec![500; 8 * 6], 8, 6);
        r.crop = (2, 1, 4, 3);
        let image = r.develop().unwrap();
        expect_that!((image.width, image.height), eq((4, 3)));
        let first = image.pixels[0];
        expect_that!(image.pixels, each(eq(&first)));
        // Half of white, through the sRGB curve: about 188.
        expect_that!(first, all!(ge(187), le(189)));
    }

    #[test]
    fn an_active_area_outside_the_data_is_an_error() {
        let mut r = raw(1, None, vec![0; 4], 2, 2);
        r.active_area = (1, 1, 2, 2);
        assert!(r.develop().is_err());
    }
}
