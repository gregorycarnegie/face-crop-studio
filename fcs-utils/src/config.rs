//! Shared configuration types consumed across the workspace.
//!
//! These structures provide a common representation for inference, detection, cropping, and
//! enhancement settings that can be serialized to disk and reused by CLI and GUI front-ends.

use crate::{
    output::{ImageFormatHint, PngCompression},
    quality::Quality,
    shape::CropShape,
};
use fcs_base::RgbaColor;
use fcs_base::settings::{DetectionSettings, GpuSettings, PositioningMode};

use anyhow::{Context, Result};
use log::LevelFilter;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
};

/// Default path to the detector's ONNX model.
pub const DEFAULT_MODEL_PATH: &str = "models/scrfd80k_500m_640.onnx";
/// Default path for persisted GUI settings.
pub const DEFAULT_SETTINGS_PATH: &str = "config/gui_settings.json";

/// Settings for face cropping operations.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct CropSettings {
    /// Crop preset name (e.g., "linkedin", "passport", "custom")
    pub preset: String,
    /// Output width in pixels (used when preset is "custom")
    pub output_width: u32,
    /// Output height in pixels (used when preset is "custom")
    pub output_height: u32,
    /// Face height as percentage of output height (0-100)
    pub face_height_pct: f32,
    /// Where to place the face within the crop region.
    pub positioning_mode: PositioningMode,
    /// Vertical offset for custom positioning (-1.0 to 1.0)
    pub vertical_offset: f32,
    /// Horizontal offset for custom positioning (-1.0 to 1.0)
    pub horizontal_offset: f32,
    /// Background color applied when the crop extends outside the source image bounds.
    pub fill_color: RgbaColor,
    /// Output image format.
    pub output_format: ImageFormatHint,
    /// JPEG quality (1-100, only used when format is jpeg)
    pub jpeg_quality: u8,
    /// PNG compression strategy.
    pub png_compression: PngCompression,
    /// Automatically detect output format from the file extension.
    pub auto_detect_format: bool,
    /// Metadata behavior for exported crops.
    pub metadata: MetadataSettings,
    /// Quality-based automation options.
    pub quality_rules: QualityAutomationSettings,
    /// Geometric shape applied to the exported crop.
    pub shape: CropShape,
    /// Softness of the vignette effect (0.0 to 1.0).
    pub vignette_softness: f32,
    /// Maximum intensity of the vignette effect (0.0 to 1.0).
    pub vignette_intensity: f32,
    /// Color of the vignette effect.
    pub vignette_color: RgbaColor,
    /// Rotate the crop so the eye line is horizontal.
    pub eye_line_align: bool,
    /// Apply EXIF orientation tag when loading the source image.
    pub auto_orient_exif: bool,
}

impl CropSettings {
    /// Clamp values to sensible ranges, replacing NaN with the default.
    pub fn sanitize(&mut self) {
        self.shape = self.shape.sanitized();
        let d = Self::default();
        for (value, min, max, default) in [
            (&mut self.vignette_softness, 0.0, 1.0, d.vignette_softness),
            (&mut self.vignette_intensity, 0.0, 1.0, d.vignette_intensity),
            (&mut self.face_height_pct, 1.0, 100.0, d.face_height_pct),
            (&mut self.vertical_offset, -1.0, 1.0, d.vertical_offset),
            (&mut self.horizontal_offset, -1.0, 1.0, d.horizontal_offset),
        ] {
            // `f32::clamp` passes NaN straight through, and the CLI parses
            // `--face-height-pct NaN` without complaint.
            *value = if value.is_nan() {
                default
            } else {
                value.clamp(min, max)
            };
        }
        if self.output_width == 0 {
            self.output_width = 512;
        }
        if self.output_height == 0 {
            self.output_height = 512;
        }
    }
}

/// Settings for image enhancement operations.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct EnhanceSettings {
    /// Apply histogram-equalization based auto color correction
    pub auto_color: bool,
    /// Exposure adjustment in stops (-2.0 to 2.0)
    pub exposure_stops: f32,
    /// Additional brightness offset (-100 to 100)
    pub brightness: i32,
    /// Contrast multiplier (0.5 to 2.0)
    pub contrast: f32,
    /// Saturation multiplier (0.0 to 2.5)
    pub saturation: f32,
    /// Sharpness (0.0 to 2.0)
    pub sharpness: f32,
    /// Skin smoothing strength (0.0 to 1.0)
    pub skin_smooth: f32,
    /// Enable automated red-eye removal
    pub red_eye_removal: bool,
    /// Enable background blur (portrait mode effect)
    pub background_blur: bool,
}

impl Default for CropSettings {
    fn default() -> Self {
        Self {
            preset: "linkedin".to_string(),
            output_width: 400,
            output_height: 400,
            face_height_pct: 70.0,
            positioning_mode: PositioningMode::default(),
            vertical_offset: 0.0,
            horizontal_offset: 0.0,
            fill_color: RgbaColor::default(),
            output_format: ImageFormatHint::default(),
            jpeg_quality: 90,
            png_compression: PngCompression::default(),
            auto_detect_format: true,
            metadata: MetadataSettings::default(),
            quality_rules: QualityAutomationSettings::default(),
            shape: CropShape::Rectangle,
            vignette_softness: 0.0,
            vignette_intensity: 1.0,
            vignette_color: RgbaColor::opaque(0, 0, 0),
            eye_line_align: false,
            auto_orient_exif: true,
        }
    }
}

/// How metadata should be handled for exported crops.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "snake_case")]
pub enum MetadataMode {
    /// Copy supported source EXIF metadata and optionally add configured custom metadata.
    #[default]
    Preserve,
    /// Omit source and custom metadata from the encoded image.
    Strip,
    /// Write configured custom metadata without copying source EXIF.
    Custom,
}

impl std::str::FromStr for MetadataMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "preserve" => Ok(MetadataMode::Preserve),
            "strip" => Ok(MetadataMode::Strip),
            "custom" => Ok(MetadataMode::Custom),
            other => Err(format!("unknown metadata mode '{}'", other)),
        }
    }
}

/// Metadata configuration for exported crops.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct MetadataSettings {
    /// Desired metadata strategy.
    pub mode: MetadataMode,
    /// Include crop settings (size, offsets, preset) as custom metadata.
    pub include_crop_settings: bool,
    /// Include detection quality metrics as custom metadata.
    pub include_quality_metrics: bool,
    /// Arbitrary user-defined metadata key/value pairs.
    pub custom_tags: BTreeMap<String, String>,
}

impl Default for MetadataSettings {
    fn default() -> Self {
        Self {
            mode: MetadataMode::Preserve,
            include_crop_settings: true,
            include_quality_metrics: true,
            custom_tags: BTreeMap::new(),
        }
    }
}

/// Automation options driven by quality analysis.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default)]
pub struct QualityAutomationSettings {
    /// Automatically select the highest quality face when multiple are detected.
    pub auto_select_best_face: bool,
    /// Minimum quality required to keep a crop.
    pub min_quality: Option<Quality>,
    /// Skip exporting entirely when no face meets `Quality::High`.
    pub auto_skip_no_high_quality: bool,
    /// Append a quality suffix (e.g., `_highq`) to exported filenames.
    pub quality_suffix: bool,
}

/// The saved settings as the parameters `apply_enhancements` takes. What the settings file does
/// not hold keeps the pipeline's default, except the unsharp mask: the file has no control for
/// it, so `sharpness` is its only sharpening.
impl From<&EnhanceSettings> for crate::enhance::EnhancementSettings {
    fn from(settings: &EnhanceSettings) -> Self {
        Self {
            auto_color: settings.auto_color,
            exposure_stops: settings.exposure_stops,
            brightness: settings.brightness,
            contrast: settings.contrast,
            saturation: settings.saturation,
            unsharp_amount: 0.0,
            sharpness: settings.sharpness,
            skin_smooth_amount: settings.skin_smooth,
            red_eye_removal: settings.red_eye_removal,
            background_blur: settings.background_blur,
            ..Self::default()
        }
    }
}

impl Default for EnhanceSettings {
    fn default() -> Self {
        Self {
            auto_color: false,
            exposure_stops: 0.0,
            brightness: 0,
            contrast: 1.0,
            saturation: 1.0,
            sharpness: 0.0,
            skin_smooth: 0.0,
            red_eye_removal: false,
            background_blur: false,
        }
    }
}

/// Settings controlling optional runtime telemetry.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TelemetrySettings {
    /// Whether telemetry timing logs are enabled.
    pub enabled: bool,
    /// Logging level for telemetry output (error, warn, info, debug, trace).
    pub level: String,
}

impl Default for TelemetrySettings {
    fn default() -> Self {
        Self {
            enabled: false,
            level: "debug".to_string(),
        }
    }
}

impl TelemetrySettings {
    /// Resolve the configured level string into a `LevelFilter`.
    pub fn level_filter(&self) -> LevelFilter {
        match self.level.trim().to_ascii_lowercase().as_str() {
            "off" => LevelFilter::Off,
            "error" => LevelFilter::Error,
            "warn" | "warning" => LevelFilter::Warn,
            "info" => LevelFilter::Info,
            "trace" => LevelFilter::Trace,
            _ => LevelFilter::Debug,
        }
    }

    /// Update the level string from a `LevelFilter` value.
    pub fn set_level(&mut self, level: LevelFilter) {
        let label = match level {
            LevelFilter::Off => "off",
            LevelFilter::Error => "error",
            LevelFilter::Warn => "warn",
            LevelFilter::Info => "info",
            LevelFilter::Debug => "debug",
            LevelFilter::Trace => "trace",
        };
        self.level = label.to_string();
    }
}

/// Persistent application settings consumed by CLI and GUI front ends.
///
/// This struct aggregates all user-configurable parameters, allowing them to be
/// loaded from and saved to a JSON file.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppSettings {
    /// Optional override for the detector's ONNX model path.
    /// If `None`, a default path is used.
    pub model_path: Option<String>,
    /// The parameters for detection post-processing.
    pub detection: DetectionSettings,
    /// The parameters for face cropping.
    pub crop: CropSettings,
    /// The parameters for image enhancement.
    pub enhance: EnhanceSettings,
    /// Telemetry and diagnostics preferences.
    pub telemetry: TelemetrySettings,
    /// Maximum number of worker threads used by the GUI batch export pipeline.
    /// `None` falls back to a conservative `min(4, max(1, num_cpus / 2))` default
    /// chosen to limit peak memory pressure from concurrent full-resolution images.
    /// Set to `Some(1)` to disable parallelism.
    pub batch_parallelism: Option<usize>,
    /// GPU runtime preferences shared across CLI and GUI.
    pub gpu: GpuSettings,
}

impl AppSettings {
    /// Resolve [`Self::batch_parallelism`] to an effective worker count (>= 1).
    /// Honors an explicit override; otherwise picks `min(4, max(1, num_cpus / 2))`.
    pub fn resolved_batch_parallelism(&self) -> usize {
        if let Some(n) = self.batch_parallelism {
            return n.max(1);
        }
        let total = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        auto_batch_parallelism(total)
    }
}

/// The automatic batch worker count for a machine with `cpus` logical processors.
fn auto_batch_parallelism(cpus: usize) -> usize {
    (cpus / 2).clamp(1, 4)
}

impl Default for AppSettings {
    fn default() -> Self {
        let mut settings = Self {
            model_path: Some(DEFAULT_MODEL_PATH.into()),
            detection: DetectionSettings::default(),
            crop: CropSettings::default(),
            enhance: EnhanceSettings::default(),
            telemetry: TelemetrySettings::default(),
            batch_parallelism: None,
            gpu: GpuSettings::default(),
        };
        settings.crop.sanitize();
        settings
    }
}

impl AppSettings {
    /// Load settings from a JSON file.
    ///
    /// If the file does not exist or cannot be parsed, an error is returned.
    /// If the `model_path` is missing from the JSON, it falls back to the default.
    pub fn load_from_path<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let contents = fs::read_to_string(path)
            .with_context(|| format!("failed to read settings file {}", path.display()))?;
        let mut settings: AppSettings = serde_json::from_str(&contents)
            .with_context(|| format!("failed to parse settings JSON at {}", path.display()))?;

        if settings.model_path.is_none() {
            settings.model_path = Some(AppSettings::default().model_path.unwrap());
        }

        settings.detection.sanitize();
        settings.crop.sanitize();

        Ok(settings)
    }

    /// Serialize settings to disk in pretty-printed JSON.
    ///
    /// Replaces an existing file through [`crate::write_atomically`], so a write that fails
    /// leaves the previous settings in place. This used to be `fs::write`, which truncates
    /// first: a failure part-way through left the user with an empty or half-written config,
    /// which then fails to parse and silently reverts every preference to its default.
    pub fn save_to_path<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let path = path.as_ref();
        let payload =
            serde_json::to_string_pretty(self).context("failed to serialize settings JSON")?;
        crate::write_atomically(path, payload.as_bytes())
            .with_context(|| format!("failed to write settings file {}", path.display()))
    }
}

/// Returns the default path for persisted application settings (`config/gui_settings.json`).
pub fn default_settings_path() -> PathBuf {
    env::current_dir()
        .map(|dir| dir.join(DEFAULT_SETTINGS_PATH))
        .unwrap_or_else(|_| PathBuf::from(DEFAULT_SETTINGS_PATH))
}

// Stored dimensions win over the preset label: the `preset` field on the config
// struct is just a UI hint and may disagree with `output_width`/`output_height`
// for saved configs. The CLI's `apply_cli_overrides` pre-resolves preset → dims
// when --preset is passed, so consumers always see authoritative dimensions here.
impl From<&CropSettings> for fcs_core::CropFraming {
    fn from(cfg: &CropSettings) -> Self {
        Self {
            output_width: cfg.output_width,
            output_height: cfg.output_height,
            face_height_pct: cfg.face_height_pct,
            positioning_mode: cfg.positioning_mode,
            horizontal_offset: cfg.horizontal_offset,
            vertical_offset: cfg.vertical_offset,
            fill_color: cfg.fill_color,
            eye_line_align: cfg.eye_line_align,
        }
    }
}

/// Switch `crop` to the named preset: its output size, a face size and framing that suit
/// it, and a plain rectangle. Any front end's preset picker goes through here, so they all
/// agree on what a preset means. Unknown names and `Custom` keep the size and framing.
pub fn apply_preset(crop: &mut CropSettings, name: &str) {
    crop.preset = name.to_string();
    crop.shape = crate::CropShape::Rectangle;
    // Only Custom has no size, and it is 0x0, so one dimension tells.
    let Some(preset) = fcs_core::preset_by_name(name).filter(|p| p.width > 0) else {
        return;
    };
    crop.output_width = preset.width;
    crop.output_height = preset.height;
    let (face_height_pct, positioning_mode) = match preset.name {
        "Passport" => (75.0, PositioningMode::Center),
        "Headshot" => (55.0, PositioningMode::RuleOfThirds),
        "ID Card" => (62.0, PositioningMode::Center),
        "Avatar" => (70.0, PositioningMode::Center),
        _ => (55.0, PositioningMode::Center),
    };
    crop.face_height_pct = face_height_pct;
    crop.positioning_mode = positioning_mode;
    crop.horizontal_offset = 0.0;
    crop.vertical_offset = 0.0;
}

#[cfg(test)]
mod tests {
    use super::*;
    use fcs_base::settings::{DEFAULT_CONFIDENCE, DEFAULT_NMS_THRESHOLD, DEFAULT_TOP_K};
    use proptest::prelude::*;
    use rstest::rstest;
    use tempfile::NamedTempFile;

    #[test]
    fn default_settings_json_matches_contract() {
        insta::assert_json_snapshot!("default_settings", AppSettings::default());
    }

    #[test]
    fn default_settings_round_trip() {
        let file = NamedTempFile::new().expect("tempfile");
        let settings = AppSettings::default();
        settings.save_to_path(file.path()).expect("save");

        let loaded = AppSettings::load_from_path(file.path()).expect("load");
        assert_eq!(loaded.detection.top_k, settings.detection.top_k);
        assert_eq!(loaded.model_path, settings.model_path);
        assert_eq!(loaded.telemetry.enabled, settings.telemetry.enabled);
        assert_eq!(loaded.telemetry.level, settings.telemetry.level);
        assert_eq!(loaded.gpu.enabled, settings.gpu.enabled);
        assert_eq!(loaded.gpu.respect_env, settings.gpu.respect_env);
    }

    #[test]
    fn missing_model_path_uses_default() {
        let file = NamedTempFile::new().expect("tempfile");
        let json = r#"{
            "input": { "width": 640, "height": 640 },
            "detection": { "confidence": 0.8, "nms_threshold": 0.25, "top_k": 123 }
        }"#;
        fs::write(file.path(), json).expect("write custom settings");

        // The `"input"` block above is deliberately left in: the detector fixes its input at
        // 640x640, so that section was removed, and an existing settings file still carrying it
        // must load rather than fail. serde ignores the unknown key.
        let loaded = AppSettings::load_from_path(file.path()).expect("load");
        assert_eq!(loaded.detection.top_k, 123);
        assert!(loaded.model_path.is_some());
        assert!(!loaded.telemetry.enabled);
        assert_eq!(loaded.telemetry.level_filter(), LevelFilter::Debug);
        assert!(loaded.gpu.enabled);
        assert!(loaded.gpu.respect_env);
    }

    #[test]
    fn detection_settings_sanitize_clamps_and_fixes_nan() {
        let mut s = DetectionSettings {
            confidence: f32::NAN,
            nms_threshold: 1.5,
            top_k: 1,
        };
        s.sanitize();
        assert!(s.confidence.is_finite());
        assert_eq!(s.confidence, DEFAULT_CONFIDENCE);
        assert_eq!(s.nms_threshold, 1.0);

        let mut s2 = DetectionSettings {
            confidence: -0.1,
            nms_threshold: f32::INFINITY,
            top_k: 1,
        };
        s2.sanitize();
        assert_eq!(s2.confidence, 0.0);
        assert_eq!(s2.nms_threshold, DEFAULT_NMS_THRESHOLD);
    }

    #[test]
    fn existing_settings_do_not_enable_cuda_and_opt_in_round_trips() {
        let legacy: GpuSettings =
            serde_json::from_str(r#"{"enabled":true,"respect_env":false}"#).unwrap();
        assert!(!legacy.experimental_cuda);
        let opted_in = GpuSettings {
            experimental_cuda: true,
            ..legacy
        };
        let saved = serde_json::to_string(&opted_in).unwrap();
        assert!(
            serde_json::from_str::<GpuSettings>(&saved)
                .unwrap()
                .experimental_cuda
        );
    }

    #[test]
    fn crop_settings_sanitize_clamps_values() {
        let mut c = CropSettings {
            face_height_pct: 200.0,
            vertical_offset: 5.0,
            horizontal_offset: -5.0,
            output_width: 0,
            output_height: 0,
            vignette_softness: 2.0,
            vignette_intensity: -1.0,
            ..CropSettings::default()
        };
        c.sanitize();
        assert_eq!(c.face_height_pct, 100.0);
        assert_eq!(c.vertical_offset, 1.0);
        assert_eq!(c.horizontal_offset, -1.0);
        assert_eq!(c.output_width, 512);
        assert_eq!(c.output_height, 512);
        assert_eq!(c.vignette_softness, 1.0);
        assert_eq!(c.vignette_intensity, 0.0);
    }

    #[rstest]
    #[case("preserve", MetadataMode::Preserve)]
    #[case("strip", MetadataMode::Strip)]
    #[case("custom", MetadataMode::Custom)]
    fn metadata_mode_from_str_all_variants(#[case] text: &str, #[case] expected: MetadataMode) {
        assert_eq!(text.parse::<MetadataMode>().unwrap(), expected);
    }

    #[test]
    fn metadata_mode_from_str_rejects_unknown() {
        assert!("unknown".parse::<MetadataMode>().is_err());
    }

    #[test]
    fn telemetry_level_parses_variants() {
        let telemetry = TelemetrySettings {
            level: "TRACE".into(),
            ..TelemetrySettings::default()
        };
        assert_eq!(telemetry.level_filter(), LevelFilter::Trace);

        let telemetry = TelemetrySettings {
            level: "Warn".into(),
            ..TelemetrySettings::default()
        };
        assert_eq!(telemetry.level_filter(), LevelFilter::Warn);

        let mut telemetry = TelemetrySettings::default();
        telemetry.set_level(LevelFilter::Info);
        assert_eq!(telemetry.level, "info");
    }

    // ------------------------------------------------------------------
    // Settings resolution: each of these decides real behaviour (offsets,
    // worker counts, log levels, whether the GPU is used at all) and each had
    // survivors because nothing asserted the specific values.
    // ------------------------------------------------------------------

    // Every arm is deleted individually by mutation, so each needs its own case — and the
    // fallback is Debug, not Off, which means a deleted arm silently turns into "debug" rather
    // than failing loudly.
    #[rstest]
    #[case("off", LevelFilter::Off)]
    #[case("error", LevelFilter::Error)]
    #[case("warn", LevelFilter::Warn)]
    #[case("warning", LevelFilter::Warn)]
    #[case("info", LevelFilter::Info)]
    #[case("trace", LevelFilter::Trace)]
    #[case("debug", LevelFilter::Debug)]
    // Case and surrounding whitespace are normalised.
    #[case("  OFF  ", LevelFilter::Off)]
    #[case("Off", LevelFilter::Off)]
    #[case("oFF", LevelFilter::Off)]
    // Anything unrecognised falls back to Debug.
    #[case("", LevelFilter::Debug)]
    #[case("verbose", LevelFilter::Debug)]
    #[case("nonsense", LevelFilter::Debug)]
    fn level_filter_maps_every_accepted_spelling(
        #[case] text: &str,
        #[case] expected: LevelFilter,
    ) {
        let settings = TelemetrySettings {
            level: text.to_string(),
            ..Default::default()
        };
        assert_eq!(settings.level_filter(), expected);
    }

    #[rstest]
    fn set_level_round_trips_through_level_filter(
        #[values(
            LevelFilter::Off,
            LevelFilter::Error,
            LevelFilter::Warn,
            LevelFilter::Info,
            LevelFilter::Debug,
            LevelFilter::Trace
        )]
        level: LevelFilter,
    ) {
        let mut settings = TelemetrySettings::default();
        settings.set_level(level);
        assert_eq!(
            settings.level_filter(),
            level,
            "stored as {:?}",
            settings.level
        );
    }

    #[test]
    fn auto_batch_parallelism_is_half_the_cpus_between_one_and_four() {
        // 7 is odd and non-dividing: `*` and `+` both clamp to 4, `-` gives 5 → 4, `%` gives 1.
        assert_eq!([1, 7, 16].map(auto_batch_parallelism), [1, 3, 4]);
    }

    #[test]
    fn resolved_batch_parallelism_honours_an_override_and_never_returns_zero() {
        let with_override = |n: Option<usize>| {
            AppSettings {
                batch_parallelism: n,
                ..Default::default()
            }
            .resolved_batch_parallelism()
        };

        // An explicit override wins, but 0 would stall the batch entirely.
        assert_eq!(with_override(Some(7)), 7);
        assert_eq!(with_override(Some(1)), 1);
        assert_eq!(with_override(Some(0)), 1, "0 workers must be raised to 1");

        // Auto: min(4, max(1, cpus / 2)). The exact number depends on the host,
        // so assert the contract rather than a value.
        let auto = with_override(None);
        assert!(
            (1..=4).contains(&auto),
            "auto parallelism must land in 1..=4, got {auto}"
        );

        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        assert_eq!(
            auto,
            (cpus / 2).clamp(1, 4),
            "auto parallelism should be half the CPUs, clamped to 1..=4"
        );
    }

    #[test]
    fn sanitize_clamps_offsets_symmetrically_around_zero() {
        let mut settings = CropSettings {
            vertical_offset: -5.0,
            horizontal_offset: -5.0,
            ..Default::default()
        };
        settings.sanitize();
        // The lower bound is -1.0, not 1.0: dropping the sign would clamp a
        // negative offset up to +1.0 and flip the crop the wrong way.
        assert_eq!(settings.vertical_offset, -1.0);
        assert_eq!(settings.horizontal_offset, -1.0);

        let mut high = CropSettings {
            vertical_offset: 5.0,
            horizontal_offset: 5.0,
            ..Default::default()
        };
        high.sanitize();
        assert_eq!(high.vertical_offset, 1.0);
        assert_eq!(high.horizontal_offset, 1.0);

        // In-range values are left alone.
        let mut mid = CropSettings {
            vertical_offset: -0.25,
            horizontal_offset: 0.25,
            ..Default::default()
        };
        mid.sanitize();
        assert_eq!(mid.vertical_offset, -0.25);
        assert_eq!(mid.horizontal_offset, 0.25);
    }

    #[test]
    fn sanitize_replaces_a_zero_output_size_and_clamps_the_rest() {
        let mut settings = CropSettings {
            output_width: 0,
            face_height_pct: 500.0,
            vignette_softness: 5.0,
            vignette_intensity: -5.0,
            ..Default::default()
        };
        settings.sanitize();

        assert_eq!(
            settings.output_width, 512,
            "a zero width would divide by zero"
        );
        assert_eq!(settings.face_height_pct, 100.0);
        assert_eq!(settings.vignette_softness, 1.0);
        assert_eq!(settings.vignette_intensity, 0.0);
    }

    /// Both fields are copied through; a dropped field would silently fall
    /// back to the default and either disable the GPU or start honouring
    /// WGPU_* env vars against the user's choice.
    #[rstest]
    fn gpu_settings_convert_both_flags_into_context_options(
        #[values(true, false)] enabled: bool,
        #[values(true, false)] respect_env: bool,
    ) {
        let settings = GpuSettings {
            experimental_cuda: false,
            enabled,
            respect_env,
        };
        let options: fcs_base::gpu::GpuContextOptions = (&settings).into();
        assert_eq!(options.enabled, enabled);
        assert_eq!(options.respect_env, respect_env);
    }

    /// Every saved field reaches the pipeline under its own name, and the rest keep the
    /// pipeline's defaults, bar the unsharp mask the settings file cannot turn on.
    #[test]
    fn enhancement_settings_from_the_saved_settings() {
        use crate::enhance::EnhancementSettings;
        let enhance = EnhanceSettings {
            auto_color: true,
            exposure_stops: 1.25,
            brightness: 17,
            contrast: 1.4,
            saturation: 0.7,
            sharpness: 0.9,
            skin_smooth: 0.3,
            red_eye_removal: true,
            background_blur: true,
        };
        let mapped = EnhancementSettings::from(&enhance);

        assert!(mapped.auto_color);
        assert_eq!(mapped.exposure_stops, 1.25);
        assert_eq!(mapped.brightness, 17);
        assert_eq!(mapped.contrast, 1.4);
        assert_eq!(mapped.saturation, 0.7);
        assert_eq!(mapped.sharpness, 0.9);
        assert_eq!(mapped.skin_smooth_amount, 0.3);
        assert!(mapped.red_eye_removal);
        assert!(mapped.background_blur);
        assert_eq!(mapped.unsharp_amount, 0.0);

        let defaults = EnhancementSettings::default();
        assert_eq!(mapped.unsharp_radius, defaults.unsharp_radius);
        assert_eq!(
            mapped.skin_smooth_sigma_space,
            defaults.skin_smooth_sigma_space
        );
        assert_eq!(
            mapped.skin_smooth_sigma_color,
            defaults.skin_smooth_sigma_color
        );
        assert_eq!(mapped.red_eye_threshold, defaults.red_eye_threshold);
        assert_eq!(
            mapped.background_blur_radius,
            defaults.background_blur_radius
        );
        assert_eq!(
            mapped.background_blur_mask_size,
            defaults.background_blur_mask_size
        );
    }

    #[test]
    fn default_settings_path_ends_with_the_configured_relative_path() {
        let path = default_settings_path();
        assert!(
            path.ends_with(DEFAULT_SETTINGS_PATH),
            "expected a path ending in {DEFAULT_SETTINGS_PATH}, got {}",
            path.display()
        );
        assert!(
            path.is_absolute() || path == Path::new(DEFAULT_SETTINGS_PATH),
            "should be absolute unless the cwd was unavailable, got {}",
            path.display()
        );
    }

    /// Any `f32` at all, weighted towards the values `clamp` mishandles.
    fn any_f32() -> impl Strategy<Value = f32> {
        prop_oneof![
            Just(f32::NAN),
            Just(f32::INFINITY),
            Just(f32::NEG_INFINITY),
            any::<f32>(),
        ]
    }

    proptest! {
        /// Whatever a settings file or the CLI hands over, `sanitize` leaves every
        /// field in its documented range, and running it again changes nothing.
        #[test]
        fn crop_sanitize_lands_in_range_and_is_idempotent(
            face_height_pct in any_f32(),
            vertical_offset in any_f32(),
            horizontal_offset in any_f32(),
            vignette_softness in any_f32(),
            vignette_intensity in any_f32(),
            output_width: u32,
            output_height: u32,
        ) {
            let mut settings = CropSettings {
                face_height_pct,
                vertical_offset,
                horizontal_offset,
                vignette_softness,
                vignette_intensity,
                output_width,
                output_height,
                ..Default::default()
            };
            settings.sanitize();

            prop_assert!((1.0..=100.0).contains(&settings.face_height_pct), "{settings:?}");
            prop_assert!((-1.0..=1.0).contains(&settings.vertical_offset), "{settings:?}");
            prop_assert!((-1.0..=1.0).contains(&settings.horizontal_offset), "{settings:?}");
            prop_assert!((0.0..=1.0).contains(&settings.vignette_softness), "{settings:?}");
            prop_assert!((0.0..=1.0).contains(&settings.vignette_intensity), "{settings:?}");
            prop_assert!(settings.output_width > 0 && settings.output_height > 0);

            let once = settings.clone();
            settings.sanitize();
            prop_assert_eq!(settings, once);
        }

        #[test]
        fn detection_sanitize_lands_in_range(confidence in any_f32(), nms_threshold in any_f32()) {
            let mut settings = DetectionSettings {
                confidence,
                nms_threshold,
                top_k: DEFAULT_TOP_K,
            };
            settings.sanitize();
            prop_assert!((0.0..=1.0).contains(&settings.confidence), "{settings:?}");
            prop_assert!((0.0..=1.0).contains(&settings.nms_threshold), "{settings:?}");
        }
    }

    #[test]
    fn apply_preset_sets_size_and_framing_and_leaves_custom_alone() {
        let mut crop = CropSettings {
            shape: crate::CropShape::Ellipse,
            vertical_offset: 0.4,
            ..CropSettings::default()
        };
        apply_preset(&mut crop, "headshot");
        assert_eq!((crop.output_width, crop.output_height), (600, 800));
        assert_eq!(crop.face_height_pct, 55.0);
        assert_eq!(crop.positioning_mode, PositioningMode::RuleOfThirds);
        assert_eq!(crop.shape, crate::CropShape::Rectangle);
        assert_eq!(crop.vertical_offset, 0.0);

        let before = crop.clone();
        apply_preset(&mut crop, "Custom");
        assert_eq!(crop.preset, "Custom");
        assert_eq!(crop.output_width, before.output_width);
        assert_eq!(crop.face_height_pct, before.face_height_pct);
    }

    #[test]
    fn apply_preset_frames_each_named_preset_its_own_way() {
        for (name, pct) in [("Passport", 75.0), ("ID Card", 62.0), ("Avatar", 70.0)] {
            let mut crop = CropSettings::default();
            apply_preset(&mut crop, name);
            assert_eq!(crop.face_height_pct, pct, "{name}");
            assert_eq!(crop.positioning_mode, PositioningMode::Center, "{name}");
        }
    }

    #[test]
    fn crop_settings_carry_over_from_the_shared_config() {
        let shared = CropSettings {
            output_width: 321,
            output_height: 654,
            face_height_pct: 42.5,
            positioning_mode: PositioningMode::RuleOfThirds,
            horizontal_offset: -0.25,
            vertical_offset: 0.75,
            fill_color: RgbaColor::opaque(1, 2, 3),
            eye_line_align: true,
            ..Default::default()
        };

        let converted = fcs_core::CropFraming::from(&shared);
        assert_eq!(converted.output_width, 321);
        assert_eq!(converted.output_height, 654);
        assert_eq!(converted.face_height_pct, 42.5);
        assert_eq!(converted.positioning_mode, PositioningMode::RuleOfThirds);
        assert_eq!(converted.horizontal_offset, -0.25);
        assert_eq!(converted.vertical_offset, 0.75);
        assert_eq!(converted.fill_color, RgbaColor::opaque(1, 2, 3));
        assert!(converted.eye_line_align);
    }
}
