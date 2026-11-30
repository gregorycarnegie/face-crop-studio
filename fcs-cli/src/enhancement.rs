//! Enhancement settings construction from CLI arguments.

use fcs_utils::{EnhancementSettings, config::EnhanceSettings};
use log::warn;

use crate::args::DetectArgs;

/// Build EnhancementSettings from the loaded settings and CLI args. Returns None when
/// enhancements aren't enabled.
///
/// A config whose `enhance` section differs from the defaults turns enhancement on and is the
/// base the flags adjust; `--enhance=false` still turns it off. With no such config, only
/// `--enhance=true` turns it on, from the CLI's own defaults, as before.
pub fn build_enhancement_settings(
    config: &EnhanceSettings,
    args: &DetectArgs,
) -> Option<EnhancementSettings> {
    let from_config = *config != EnhanceSettings::default();
    if !args.enhance.unwrap_or(from_config) {
        return None;
    }

    // Base: named preset, the config's values, or defaults.
    let mut base = match args.enhancement_preset.as_deref() {
        None if from_config => config.into(),
        None => EnhancementSettings::default(),
        Some(name) => EnhancementSettings::preset_by_name(name).unwrap_or_else(|| {
            warn!("unknown enhancement preset '{}', using defaults", name);
            EnhancementSettings::default()
        }),
    };

    // Apply explicit overrides if provided
    if let Some(v) = args.unsharp_amount {
        base.unsharp_amount = v;
    }
    if let Some(v) = args.unsharp_radius {
        base.unsharp_radius = v;
    }
    if let Some(v) = args.enhance_contrast {
        base.contrast = v;
    }
    if let Some(v) = args.enhance_exposure {
        base.exposure_stops = v;
    }
    if let Some(v) = args.enhance_brightness {
        base.brightness = v;
    }
    if let Some(v) = args.enhance_saturation {
        base.saturation = v;
    }
    if let Some(v) = args.enhance_auto_color {
        base.auto_color = v;
    }
    if let Some(v) = args.enhance_sharpness {
        base.sharpness = v;
    }
    if let Some(v) = args.enhance_skin_smooth {
        base.skin_smooth_amount = v;
    }
    if let Some(v) = args.enhance_red_eye_removal {
        base.red_eye_removal = v;
    }
    if let Some(v) = args.enhance_background_blur {
        base.background_blur = v;
    }

    Some(base)
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    fn parse_args(args: &[&str]) -> DetectArgs {
        let mut full = vec!["fcs-cli"];
        full.extend_from_slice(args);
        DetectArgs::try_parse_from(full).expect("parse test CLI args")
    }

    fn build(args: &DetectArgs) -> Option<EnhancementSettings> {
        build_enhancement_settings(&EnhanceSettings::default(), args)
    }

    #[test]
    fn build_enhancement_settings_returns_none_when_disabled() {
        let args = parse_args(&["--input", "input.jpg"]);
        assert!(build(&args).is_none());
    }

    /// The CLI used to ignore the config's enhance section entirely.
    #[test]
    fn a_non_default_config_enables_enhancement_with_its_values() {
        let config = EnhanceSettings {
            contrast: 1.4,
            red_eye_removal: true,
            ..EnhanceSettings::default()
        };
        let args = parse_args(&["--input", "input.jpg", "--enhance-saturation", "0.5"]);

        let settings = build_enhancement_settings(&config, &args).expect("enabled by config");
        assert_eq!(settings.contrast, 1.4);
        assert!(settings.red_eye_removal);
        assert_eq!(
            settings.saturation, 0.5,
            "flags still adjust the config's values"
        );

        let off = parse_args(&["--input", "input.jpg", "--enhance", "false"]);
        assert!(build_enhancement_settings(&config, &off).is_none());
    }

    /// A preset named on the command line replaces the config's values: flags beat the config.
    #[test]
    fn a_preset_flag_replaces_the_configs_values() {
        let config = EnhanceSettings {
            contrast: 1.4,
            ..EnhanceSettings::default()
        };
        let args = parse_args(&["--input", "input.jpg", "--enhancement-preset", "vivid"]);

        let settings = build_enhancement_settings(&config, &args).expect("enabled by config");
        assert_eq!(settings.contrast, EnhancementSettings::vivid().contrast);
        assert_eq!(
            settings.unsharp_amount,
            EnhancementSettings::vivid().unsharp_amount
        );
    }

    #[test]
    fn build_enhancement_settings_uses_defaults_for_unknown_preset() {
        let args = parse_args(&[
            "--input",
            "input.jpg",
            "--enhance",
            "true",
            "--enhancement-preset",
            "unknown",
        ]);

        let settings = build(&args).expect("build enhancement settings");
        assert_eq!(settings.contrast, EnhancementSettings::default().contrast);
        assert_eq!(
            settings.unsharp_amount,
            EnhancementSettings::default().unsharp_amount
        );
    }

    #[test]
    fn build_enhancement_settings_applies_remaining_overrides() {
        let args = parse_args(&[
            "--input",
            "input.jpg",
            "--enhance",
            "true",
            "--unsharp-amount",
            "1.1",
            "--unsharp-radius",
            "2.5",
            "--enhance-skin-smooth",
            "0.75",
            "--enhance-red-eye-removal=true",
            "--enhance-background-blur=true",
        ]);

        let settings = build(&args).expect("build enhancement settings with overrides");
        assert!((settings.unsharp_amount - 1.1).abs() < f32::EPSILON);
        assert!((settings.unsharp_radius - 2.5).abs() < f32::EPSILON);
        assert!((settings.skin_smooth_amount - 0.75).abs() < f32::EPSILON);
        assert!(settings.red_eye_removal);
        assert!(settings.background_blur);
    }
}
