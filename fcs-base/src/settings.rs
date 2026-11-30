//! The settings the detector and GPU runtime read. The rest of the app's settings, which embed
//! these, live in `fcs_utils::config`.

use crate::gpu::GpuContextOptions;
use serde::{Deserialize, Serialize};

/// Default minimum confidence score for a detection to be considered valid.
/// Where the shipped detector is run, chosen by eye on a corpus it had never seen: at 0.4 the
/// 60 largest detections it found and YuNet missed held 32 false positives, and at 0.5 seven,
/// losing 2 of 25 real faces (`tools/dataset/SCRFD_80K.md`).
pub const DEFAULT_CONFIDENCE: f32 = 0.5;
/// Default threshold for non-maximum suppression.
pub const DEFAULT_NMS_THRESHOLD: f32 = 0.3;
/// Default maximum number of detections to return.
pub const DEFAULT_TOP_K: usize = 5_000;
/// Shared detection parameters.
///
/// `confidence` is deliberately not called `score_threshold` any more. The detector changed,
/// and detector scores are not comparable between models: the old setting held YuNet-era
/// values around 0.8-0.9, which on this detector would discard almost every face. Renaming it
/// means an existing settings file falls back to the new default rather than silently applying
/// a number that no longer means what it did.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DetectionSettings {
    /// Minimum confidence for a detection to be kept, on the current detector's scale.
    pub confidence: f32,
    /// Threshold for non-maximum suppression to merge overlapping bounding boxes.
    pub nms_threshold: f32,
    /// The maximum number of detections to return.
    pub top_k: usize,
}

impl Default for DetectionSettings {
    fn default() -> Self {
        Self {
            confidence: DEFAULT_CONFIDENCE,
            nms_threshold: DEFAULT_NMS_THRESHOLD,
            top_k: DEFAULT_TOP_K,
        }
    }
}

impl DetectionSettings {
    /// Clamp values to valid ranges, replacing NaN/infinity with defaults.
    pub fn sanitize(&mut self) {
        if !self.confidence.is_finite() {
            self.confidence = DEFAULT_CONFIDENCE;
        }
        self.confidence = self.confidence.clamp(0.0, 1.0);

        if !self.nms_threshold.is_finite() {
            self.nms_threshold = DEFAULT_NMS_THRESHOLD;
        }
        self.nms_threshold = self.nms_threshold.clamp(0.0, 1.0);
    }
}
/// How to position the face within the crop region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PositioningMode {
    /// Center the face in the crop region.
    #[default]
    Center,
    /// Place the face roughly at the upper third (rule of thirds).
    #[serde(alias = "rule_of_thirds", alias = "ruleofthirds", alias = "thirds")]
    RuleOfThirds,
    /// Use custom offsets (fractions) to nudge the face relative to crop center.
    Custom,
}

/// GPU-specific runtime preferences.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuSettings {
    /// Explicit opt-in to experimental CUDA Rust detection, enhancement and masking on NVIDIA GPUs.
    pub experimental_cuda: bool,
    /// Whether GPU acceleration should be attempted (auto-detect by default).
    pub enabled: bool,
    /// Respect `WGPU_*` environment overrides when initializing the backend.
    pub respect_env: bool,
}

impl Default for GpuSettings {
    fn default() -> Self {
        Self {
            experimental_cuda: false,
            enabled: true,
            respect_env: true,
        }
    }
}

impl From<GpuSettings> for GpuContextOptions {
    fn from(settings: GpuSettings) -> Self {
        GpuContextOptions {
            enabled: settings.enabled,
            respect_env: settings.respect_env,
            ..Default::default()
        }
    }
}

impl From<&GpuSettings> for GpuContextOptions {
    fn from(settings: &GpuSettings) -> Self {
        GpuContextOptions {
            enabled: settings.enabled,
            respect_env: settings.respect_env,
            ..Default::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_settings_into_context_options() {
        let gs = GpuSettings {
            experimental_cuda: false,
            enabled: false,
            respect_env: false,
        };
        let opts: GpuContextOptions = gs.clone().into();
        assert!(!opts.enabled);
        assert!(!opts.respect_env);

        let gs_ref = GpuSettings {
            experimental_cuda: false,
            enabled: true,
            respect_env: true,
        };
        let opts_ref: GpuContextOptions = (&gs_ref).into();
        assert!(opts_ref.enabled);
        assert!(opts_ref.respect_env);
        // Both off too: the defaults are on, so only this tells copying from defaulting.
        let opts_ref: GpuContextOptions = (&gs).into();
        assert!(!opts_ref.enabled && !opts_ref.respect_env);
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
}
