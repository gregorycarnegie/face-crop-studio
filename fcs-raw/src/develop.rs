//! Developing a [`Raw`] into 8-bit sRGB: black and white levels, white balance, demosaic,
//! the default crop, camera to sRGB colour and the sRGB transfer curve.

use crate::{Raw, Result, color, demosaic, opcodes};
use rayon::prelude::*;
use wide::f32x8;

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
    /// Rows go to rayon's pool, which an app developing many images at once shares.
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
        let lift = self.exposure.exp2();
        let mul = balance(self.neutral);
        // The active area's samples, linear, balanced and clipped at white so highlights
        // that clipped in one channel stay neutral instead of turning magenta, then exposed
        // at BaselineExposure.
        let level = |y: usize, x: usize, s: usize, gain: f32| -> f32 {
            let v = f32::from(self.data[((ay + y) * self.width + ax + x) * cpp + s]);
            let black = self.black.at(y, x, s, cpp);
            let range = (self.white[s] - black).max(1.0);
            exposed(((v - black) / range * gain).clamp(0.0, 1.0), lift)
        };
        // `per_row` samples of each of the area's rows, row `y` as `fill` gives it.
        let rows = |per_row: usize, fill: &(dyn Fn(usize, &mut [f32]) + Sync)| {
            let mut out = vec![0.0f32; per_row * ah];
            out.par_chunks_exact_mut(per_row.max(1))
                .enumerate()
                .for_each(|(y, row)| fill(y, row));
            out
        };
        // Row `y` of the mosaic, sample by sample as `level` gives it, eight at a time: the
        // row's black levels go into `out` first, then each becomes its sample's level.
        let mosaic = |y: usize, out: &mut [f32]| {
            let Some(cfa) = self.cfa else {
                out.fill(0.0);
                return;
            };
            self.black.row(y, 0, cpp, out);
            let (cw, _) = cfa.size();
            let gains: Vec<f32> = (0..cw).map(|x| mul[usize::from(cfa.at(y, x))]).collect();
            let mut g = 0;
            let mut gain = || {
                let v = gains[g];
                g = if g + 1 == cw { 0 } else { g + 1 };
                v
            };
            let src = &self.data[((ay + y) * self.width + ax) * cpp..];
            let white = self.white[0];
            let (outs, rest) = out.as_chunks_mut::<8>();
            let mut x = 0;
            for o in outs {
                let v = std::array::from_fn::<f32, 8, _>(|l| f32::from(src[(x + l) * cpp]));
                let (v, b) = (f32x8::from(v), f32x8::from(*o));
                let k = f32x8::from(std::array::from_fn::<f32, 8, _>(|_| gain()));
                let range = (f32x8::splat(white) - b).max(f32x8::splat(1.0));
                let z = color::clamp8((v - b) / range * k, 0.0, 1.0);
                *o = exposed8(z, lift).to_array();
                x += 8;
            }
            for o in rest {
                let (v, b) = (f32::from(src[x * cpp]), *o);
                let range = (white - b).max(1.0);
                *o = exposed(((v - b) / range * gain()).clamp(0.0, 1.0), lift);
                x += 1;
            }
        };
        let bayer = self.cfa.and_then(|cfa| cfa.as_bayer());
        let malvar = bayer.map(|b| demosaic::Malvar::new(aw, ah, b, mosaic));
        // Other patterns read the plane whole.
        let plane: Vec<f32> = match (self.cfa, bayer) {
            (Some(_), None) => rows(aw, &mosaic),
            _ => Vec::new(),
        };
        let difference = match (&self.cfa, bayer) {
            (Some(cfa), None) => Some(demosaic::Difference::new(&plane, aw, ah, cfa)),
            _ => None,
        };
        // A row of the area's RGB: demosaiced, or the samples themselves.
        let fill = |y: usize, row: &mut [f32]| {
            if let Some(m) = &malvar {
                m.row(y, row);
            } else if let Some(d) = &difference {
                d.row(y, row);
            } else {
                for (i, o) in row.iter_mut().enumerate() {
                    *o = if cpp == 3 {
                        level(y, i / 3, i % 3, mul[i % 3])
                    } else {
                        level(y, i / 3, 0, 1.0)
                    };
                }
            }
        };
        // A warp reads anywhere in the image, so it needs it whole; without one each row
        // goes straight on to colour. Warped rows are made as the colour pass takes them.
        let whole = self.warp.as_ref().map(|_| rows(aw * 3, &fill));
        let warper = self
            .warp
            .as_ref()
            .zip(whole.as_deref())
            .map(|(warp, rgb)| (rgb, opcodes::Warper::new(rgb, aw, ah, warp)));

        let to_srgb = color::srgb_from_camera(self.xyz_to_cam.as_ref());
        // With a profile's hue/saturation map, look table or tone curve: camera to linear
        // ProPhoto, each of them in that order, then sRGB.
        let profiled =
            self.hue_sat_map.is_some() || self.look_table.is_some() || self.tone_curve.is_some();
        let tone = self.tone_curve.as_deref().map(color::tone_table);
        let profile = |mut c: [f32; 3]| {
            for map in [&self.hue_sat_map, &self.look_table].into_iter().flatten() {
                c = map.apply(c);
            }
            match &tone {
                Some(table) => color::rgb_tone(table, c),
                None => c,
            }
        };
        let lattice = profiled.then(|| color::Lattice::new(profile));
        let to_prophoto = color::prophoto_from_srgb();
        let into = color::mul(&to_prophoto, &to_srgb);
        let back = color::inverse(&to_prophoto).unwrap_or(color::IDENTITY);
        let curve = color::srgb_curve();
        let top = (color::CURVE_SIZE - 1) as f32;
        let (cx, cy, cw, ch) = self.crop;
        let (cx, cy, cw, ch) = (cx as usize, cy as usize, cw as usize, ch as usize);
        if cx + cw > aw || cy + ch > ah {
            return Err("RAW default crop leaves the active area".into());
        }
        let mut pixels = vec![0u8; cw * ch * 3];
        pixels
            .par_chunks_exact_mut((cw * 3).max(1))
            .enumerate()
            .for_each_init(
                || vec![0.0f32; aw * 3],
                |line, (r, out)| {
                    let y = cy + r;
                    let row = match &warper {
                        Some((_, Some(warper))) => {
                            warper.row(y, line);
                            &line[cx * 3..(cx + cw) * 3]
                        }
                        Some((rgb, None)) => &rgb[(y * aw + cx) * 3..(y * aw + cx + cw) * 3],
                        None => {
                            fill(y, line);
                            &line[cx * 3..(cx + cw) * 3]
                        }
                    };
                    let (rows8, rest) = row.as_chunks::<24>();
                    let (outs8, outs_rest) = out.as_chunks_mut::<24>();
                    // Eight pixels at a time, lane for lane the arithmetic below.
                    for (px, o) in rows8.iter().zip(outs8) {
                        let v: [f32x8; 3] = std::array::from_fn(|k| {
                            f32x8::from(std::array::from_fn::<f32, 8, _>(|l| px[l * 3 + k]))
                        });
                        let rgb = match &lattice {
                            Some(lattice) => {
                                color::apply8(&back, lattice.apply8(color::apply8(&into, v)))
                            }
                            None => color::apply8(&to_srgb, v),
                        };
                        let at = rgb.map(|v| {
                            (color::clamp8(v, 0.0, 1.0) * f32x8::splat(top) + f32x8::splat(0.5))
                                .trunc_int()
                                .to_array()
                        });
                        for (l, o) in o.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                            *o = std::array::from_fn(|k| curve[at[k][l] as usize]);
                        }
                    }
                    for (px, o) in rest
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .zip(outs_rest.as_chunks_mut::<3>().0)
                    {
                        let rgb = match &lattice {
                            Some(lattice) => {
                                color::apply(&back, lattice.apply(color::apply(&into, *px)))
                            }
                            None => color::apply(&to_srgb, *px),
                        };
                        for (o, v) in o.iter_mut().zip(rgb) {
                            *o = curve[(v.clamp(0.0, 1.0) * top + 0.5) as usize];
                        }
                    }
                },
            );
        Ok(Rgb8 {
            width: cw,
            height: ch,
            pixels,
        })
    }
}

/// Output level, as a fraction of white, below which a lift stays linear.
const KNEE: f32 = 0.75;

/// A balanced level in [0, 1] lifted by `lift` (2 to the exposure). A lift of one or less
/// is linear. A greater one is linear up to [`KNEE`], about 0.4 EV below white, then rolls
/// off so the sensor's white still lands on white instead of everything above
/// `1 / lift` clipping: m z / (1 + (m - 1) z) over the rest, z running from 0 at the knee
/// to 1 at white, its slope m at the knee matching the linear part's.
fn exposed(x: f32, lift: f32) -> f32 {
    let y = x * lift;
    if lift <= 1.0 || y <= KNEE {
        return y;
    }
    // In f64 and as 1 - (1 - z) / (1 + (m - 1) z), the same curve: at large lifts the
    // plain form rounds past white.
    let (x, lift, knee) = (f64::from(x), f64::from(lift), f64::from(KNEE));
    let start = knee / lift;
    let z = (x - start) / (1.0 - start);
    let m = (lift - knee) / (1.0 - knee);
    (1.0 - (1.0 - knee) * (1.0 - z) / (1.0 + (m - 1.0) * z)) as f32
}

/// [`exposed`] eight at a time: lanes past the knee take the scalar curve.
fn exposed8(x: f32x8, lift: f32) -> f32x8 {
    let y = x * f32x8::splat(lift);
    if lift <= 1.0 || y.simd_le(f32x8::splat(KNEE)).all() {
        return y;
    }
    let x = x.to_array();
    f32x8::from(std::array::from_fn::<f32, 8, _>(|l| exposed(x[l], lift)))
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
    use proptest::prelude::*;
    use rstest::rstest;

    fn raw(cpp: usize, cfa: Option<[u8; 4]>, data: Vec<u16>, width: usize, height: usize) -> Raw {
        Raw {
            width,
            height,
            cpp,
            data,
            cfa: cfa.map(crate::Cfa::bayer),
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
            hue_sat_map: None,
            look_table: None,
            tone_curve: None,
            exposure: 0.0,
            warp: None,
            orientation: 1,
            partial: false,
        }
    }

    #[test]
    fn a_hue_sat_map_is_applied_between_camera_and_srgb() {
        let mut r = raw(3, None, vec![600, 300, 150], 1, 1);
        let plain = r.develop().unwrap().pixels;
        let map = |entry| crate::HueSatMap {
            divisions: [6, 2, 1],
            srgb_value: false,
            entries: vec![entry; 12],
        };
        // A map that changes nothing changes nothing.
        r.hue_sat_map = Some(map([0.0, 1.0, 1.0]));
        let same = r.develop().unwrap().pixels;
        for (a, b) in plain.iter().zip(&same) {
            assert_that!(a.abs_diff(*b), le(1));
        }
        // One that takes all saturation leaves grey.
        r.hue_sat_map = Some(map([0.0, 0.0, 1.0]));
        let grey = r.develop().unwrap().pixels;
        assert_that!(
            grey,
            elements_are![gt(&plain[1]), eq(&grey[0]), eq(&grey[0])]
        );
    }

    #[rstest]
    #[case::colour(3, None)]
    #[case::filter(1, Some([0, 1, 1, 2]))]
    #[case::monochrome(1, None)]
    fn one_ev_is_twice_the_light(#[case] cpp: usize, #[case] cfa: Option<[u8; 4]>) {
        let at = |level: u16, exposure: f32| {
            let mut r = raw(cpp, cfa, vec![level; 4 * cpp], 2, 2);
            r.exposure = exposure;
            r.develop().unwrap().pixels
        };
        assert_that!(at(180, 1.0), eq(&at(360, 0.0)));
        assert_that!(at(360, -1.0), eq(&at(180, 0.0)));
        // Lifted past the knee it rolls off: 0.7 of white reaches 0.961, not white.
        assert_that!(at(700, 1.0), each(eq(&251)));
        assert_that!(at(1000, 1.0), each(eq(&255)));
    }

    #[rstest]
    #[case::none(1.0)]
    #[case::a_lowering(0.5)]
    fn exposure_without_a_lift_is_linear(#[case] lift: f32) {
        for x in [0.0, 0.3, 0.75, 0.9, 1.0] {
            assert_that!(exposed(x, lift), eq(x * lift));
        }
    }

    #[gtest]
    fn a_lift_is_linear_below_the_knee_and_meets_white() {
        // One EV: linear to 0.375, then 0.7 reaches 0.75 + 0.25 * 2.6 / 3.08.
        expect_that!(exposed(0.3, 2.0), eq(0.6));
        expect_that!(exposed(0.375, 2.0), eq(0.75));
        expect_that!(exposed(0.7, 2.0), near(0.75 + 0.25 * 2.6 / 3.08, 1e-6));
        expect_that!(exposed(1.0, 2.0), near(1.0, 1e-6));
    }

    proptest! {
        #[test]
        fn a_lift_rolls_off_smoothly_to_white(ev in 0.01f32..16.0, x in 0.0f32..0.999) {
            let lift = ev.exp2();
            prop_assert!((exposed(1.0, lift) - 1.0).abs() < 1e-5);
            let (a, b) = (exposed(x, lift), exposed(x + 0.001, lift));
            prop_assert!(b >= a && b <= 1.0);
            // No kink at the knee: the slope just above it is the linear one.
            let start = KNEE / lift;
            let slope = (exposed(start + 1e-4 / lift, lift) - KNEE) / (1e-4 / lift);
            prop_assert!((slope / lift - 1.0).abs() < 0.01, "{slope} against {lift}");
        }
    }

    #[test]
    fn a_look_table_is_applied_like_a_map() {
        let mut r = raw(3, None, vec![600, 300, 150], 1, 1);
        r.look_table = Some(crate::HueSatMap {
            divisions: [6, 2, 1],
            srgb_value: false,
            entries: vec![[0.0, 0.0, 1.0]; 12],
        });
        let grey = r.develop().unwrap().pixels;
        assert_that!(
            grey,
            elements_are![eq(&grey[0]), eq(&grey[0]), eq(&grey[0])]
        );
    }

    #[test]
    fn a_tone_curve_is_applied_after_the_matrices() {
        // Grey at 0.18 through a curve that takes 0.18 to 0.5: sRGB 188 instead of 118.
        let mut r = raw(3, None, vec![180, 180, 180], 1, 1);
        assert_that!(r.develop().unwrap().pixels, each(eq(&118)));
        r.tone_curve = Some(vec![[0.0, 0.0], [0.18, 0.5], [1.0, 1.0]]);
        let toned = r.develop().unwrap().pixels;
        assert_that!(toned, each(all!(ge(&187), le(&189))));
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

    #[test]
    fn three_samples_a_pixel_need_three_times_the_data() {
        let r = raw(3, None, vec![0; 4 * 3 * 3 - 1], 4, 3);
        assert!(r.develop().is_err());
    }

    #[test]
    fn linear_samples_come_from_the_active_area_and_crop() {
        // Linear levels whose sRGB values are known: 0 -> 0, 0.18 -> 118, 0.5 -> 188, 1 -> 255.
        let levels = [0.0, 0.18, 0.5, 1.0];
        let srgb = [0, 118, 188, 255];
        let pick = |y: usize, x: usize, s: usize| (y * 3 + x + s) % 4;
        // A 3x2 active area at (1, 1) of a 5x4 image; everything outside it reads 0.8.
        let mut data = vec![900u16; 5 * 4 * 3];
        for y in 0..2 {
            for x in 0..3 {
                for s in 0..3 {
                    data[((1 + y) * 5 + 1 + x) * 3 + s] =
                        (100.0 + levels[pick(y, x, s)] * 1000.0) as u16;
                }
            }
        }
        let mut r = raw(3, None, data, 5, 4);
        r.active_area = (1, 1, 3, 2);
        r.crop = (1, 0, 2, 2);
        r.black.levels = vec![100.0; 3];
        r.white = [1100.0; 3];
        let image = r.develop().unwrap();
        let expected: Vec<u8> = (0..2)
            .flat_map(|y| (1..3).flat_map(move |x| (0..3).map(move |s| srgb[pick(y, x, s)])))
            .collect();
        assert_that!((image.width, image.height), eq((2, 2)));
        assert_that!(image.pixels, eq(&expected));
    }

    #[gtest]
    fn white_balance_follows_the_filter_colour_of_each_sample() {
        // Neutral (0.5, 1, 0.25) means gains (2, 1, 4): a mosaic of red 0.1, green 0.2 and
        // blue 0.05 of white is a grey of 0.2 once balanced.
        let cfa = [0, 1, 1, 2];
        let (width, height) = (8, 6);
        let data = (0..width * height)
            .map(|i| [100, 200, 50][usize::from(cfa[((i / width) & 1) * 2 + ((i % width) & 1)])])
            .collect();
        let mut r = raw(1, Some(cfa), data, width, height);
        r.neutral = [0.5, 1.0, 0.25];
        let image = r.develop().unwrap();
        let first = image.pixels[0];
        expect_that!(image.pixels, each(eq(&first)));
        expect_that!(first, all!(ge(123), le(125)));
    }

    #[test]
    fn monochrome_samples_develop_to_grey() {
        let image = raw(1, None, vec![0, 500, 1000], 3, 1).develop().unwrap();
        assert_that!(image.pixels, eq(&[0, 0, 0, 188, 188, 188, 255, 255, 255]));
    }

    #[rstest]
    #[case::data_short_of_the_image(|r: &mut Raw| { r.data.pop(); }, false)]
    #[case::area_past_the_right(|r: &mut Raw| r.active_area = (2, 0, 3, 3), false)]
    #[case::area_past_the_bottom(|r: &mut Raw| r.active_area = (0, 1, 4, 3), false)]
    #[case::area_inside(|r: &mut Raw| { r.active_area = (1, 1, 2, 1); r.crop = (0, 0, 2, 1); }, true)]
    #[case::crop_past_the_right(|r: &mut Raw| r.crop = (1, 0, 4, 1), false)]
    #[case::crop_past_the_bottom(|r: &mut Raw| r.crop = (0, 1, 1, 3), false)]
    #[case::crop_inside(|r: &mut Raw| r.crop = (1, 1, 2, 1), true)]
    fn areas_and_crops_must_fit(#[case] change: fn(&mut Raw), #[case] fits: bool) {
        let mut r = raw(1, None, vec![0; 12], 4, 3);
        change(&mut r);
        assert_that!(r.develop().is_ok(), eq(fits));
    }

    #[gtest]
    fn gains_lift_every_channel_to_the_least_sensitive_one() {
        expect_that!(balance([2.0, 1.0, 0.5]), eq([1.0, 2.0, 4.0]));
        // A channel with no neutral gets no gain of its own.
        expect_that!(balance([0.0, 0.5, 1.0]), eq([1.0, 2.0, 1.0]));
    }
}
