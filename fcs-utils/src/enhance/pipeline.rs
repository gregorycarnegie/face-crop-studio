//! CPU enhancement pipeline orchestration.

use fcs_core::RedEye;

use super::{
    EPSILON,
    detail::{background_blur_from_rgba_at, unsharp_with_preblur_rgba},
    red_eye::red_eye_in_place,
    settings::EnhancementSettings,
    skin::skin_smooth_rgba,
    tone::{apply_lut_in_place, equalize_histogram_in_place, saturation_in_place, tone_lut},
};
use image::DynamicImage;

/// Apply the configured enhancements to the input image and return the result.
///
/// Uses `(0.5, 0.5)` as the portrait background-blur focus; callers with a detected face
/// should prefer [`apply_enhancements_with_focus`] so off-center framing stays sharp on the face.
pub fn apply_enhancements(
    img: &DynamicImage,
    settings: &EnhancementSettings,
    eyes: Option<&[RedEye]>,
) -> DynamicImage {
    apply_enhancements_with_focus(img, settings, eyes, (0.5, 0.5))
}

/// Apply the configured enhancements, anchoring portrait background blur at normalized `focus`
/// (`0.0..=1.0` in crop coordinates).
///
/// Converts to RGBA8 once up front; every stage then mutates that buffer in
/// place (or swaps it for filters that can't run in place), avoiding the
/// full-image copy per stage that chaining the `DynamicImage` helpers incurs.
pub fn apply_enhancements_with_focus(
    img: &DynamicImage,
    settings: &EnhancementSettings,
    eyes: Option<&[RedEye]>,
    focus: (f32, f32),
) -> DynamicImage {
    let mut buf = img.to_rgba8();

    if settings.auto_color {
        equalize_histogram_in_place(&mut buf);
    }

    if settings.red_eye_removal {
        red_eye_in_place(&mut buf, settings.red_eye_threshold, eyes);
    }

    if let Some(lut) = tone_lut(settings) {
        apply_lut_in_place(&mut buf, &lut);
    }

    if (settings.saturation - 1.0).abs() >= EPSILON {
        saturation_in_place(&mut buf, settings.saturation);
    }

    if settings.skin_smooth_amount > 0.0 {
        buf = skin_smooth_rgba(
            &buf,
            settings.skin_smooth_amount,
            settings.skin_smooth_sigma_space,
            settings.skin_smooth_sigma_color,
        );
    }

    let combined_sharp = (settings.unsharp_amount + settings.sharpness).clamp(0.0, 2.0);
    if combined_sharp > 0.0 && settings.unsharp_radius > 0.0 {
        let blurred = image::imageops::fast_blur(&buf, settings.unsharp_radius);
        buf = unsharp_with_preblur_rgba(&buf, &blurred, combined_sharp);
    }

    if settings.background_blur && settings.background_blur_radius > 0.0 {
        let blurred = image::imageops::fast_blur(&buf, settings.background_blur_radius);
        buf =
            background_blur_from_rgba_at(&buf, &blurred, settings.background_blur_mask_size, focus);
    }

    DynamicImage::ImageRgba8(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    /// Noise, not a flat colour or a gradient: `fast_blur` at radius 0 has to visibly change
    /// something for a test to see it run.
    fn noisy(w: u32, h: u32) -> DynamicImage {
        DynamicImage::ImageRgba8(image::RgbaImage::from_fn(w, h, |x, y| {
            let v = (x * 37 + y * 91 + x * y * 13) % 256;
            image::Rgba([v as u8, (v * 7 % 256) as u8, (255 - v) as u8, 255])
        }))
    }

    /// A zero radius switches the blur-based effects off even when their amount is set. That
    /// is more than a fast path: `fast_blur` at radius 0 still changes pixels, so running an
    /// effect there alters an image the settings leave alone.
    #[rstest]
    #[case::sharpening("sharpening", |s: &mut EnhancementSettings| { s.sharpness = 0.8; s.unsharp_radius = 0.0; })]
    #[case::background_blur("background blur", |s: &mut EnhancementSettings| { s.background_blur = true; s.background_blur_radius = 0.0; })]
    fn a_zero_radius_switches_the_blur_based_effects_off(
        #[case] name: &str,
        #[case] mutate: fn(&mut EnhancementSettings),
    ) {
        let base = EnhancementSettings {
            unsharp_amount: 0.0,
            sharpness: 0.0,
            ..EnhancementSettings::default()
        };
        let untouched = apply_enhancements(&noisy(24, 18), &base, None).to_rgba8();
        let mut settings = base.clone();
        mutate(&mut settings);
        let out = apply_enhancements(&noisy(24, 18), &settings, None).to_rgba8();
        assert_eq!(out, untouched, "{name} at radius 0 changed the image");
    }

    #[test]
    fn background_blur_focus_keeps_an_off_centre_face_sharp() {
        let img = noisy(40, 40);
        let orig = img.to_rgba8();
        let settings = EnhancementSettings {
            unsharp_amount: 0.0,
            sharpness: 0.0,
            background_blur: true,
            background_blur_radius: 6.0,
            background_blur_mask_size: 0.35,
            ..EnhancementSettings::default()
        };
        let focused = apply_enhancements_with_focus(&img, &settings, None, (0.2, 0.8)).to_rgba8();
        // Subject at (8, 32) lies well inside the focused ellipse and stays untouched;
        // image centre (20, 20) lies outside it and gets blurred.
        assert_eq!(focused.get_pixel(8, 32), orig.get_pixel(8, 32));
        assert_ne!(focused.get_pixel(20, 20), orig.get_pixel(20, 20));
    }
}
