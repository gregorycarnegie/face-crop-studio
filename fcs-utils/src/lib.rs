//! Image loading, enhancement, crop shapes, and export helpers.
//!
//! These utilities can be used independently of the face detector. Use
//! [`load_image`] for EXIF-oriented decoding, [`apply_enhancements`] for CPU
//! image adjustments, and [`save_dynamic_image`] for format and metadata options.
//! [`config`] contains serializable settings; [`gpu`] provides optional runtime
//! acceleration on a shared device.
//!
//! # Enhance and export
//!
//! ```no_run
//! use std::path::Path;
//! use fcs_utils::{EnhancementSettings, MetadataContext, OutputOptions,
//!                 apply_enhancements, load_image, save_dynamic_image};
//!
//! # fn main() -> anyhow::Result<()> {
//! let source = Path::new("portrait.jpg");
//! let image = load_image(source)?;
//! let enhanced = apply_enhancements(&image, &EnhancementSettings::default(), None);
//! let settings = fcs_utils::config::CropSettings::default();
//! let options = OutputOptions::from_crop_settings(&settings);
//! let metadata = MetadataContext { source_path: Some(source), ..Default::default() };
//! save_dynamic_image(&enhanced, Path::new("portrait.png"), &options, &metadata)?;
//! # Ok(())
//! # }
//! ```
//!
//! # Cargo features
//!
//! No features are enabled by default. `webcam` adds camera capture, `raw` adds
//! camera RAW decoding, and `heic` adds HEIC/HEIF decoding through native libheif.
//! `fixtures` exposes repository fixture helpers for tests, benches, and examples.
//! GPU helpers are always compiled; callers decide whether to initialize them
//! and can use [`GpuAvailability`] to choose a CPU fallback.

#![warn(missing_docs)]

// Moved to `fcs-base`, re-exported under their old paths.
#[cfg(feature = "fixtures")]
pub use fcs_base::fixtures;
pub use fcs_base::{
    color, create_gpu_pipeline, cuda, gpu_readback, gpu_uniforms, normalize_path, point,
    resolve_data_path, storage_buffer_entry, telemetry, uniform_buffer_entry,
};

/// Replacing a file without destroying it on the way.
pub mod atomic_write;
/// The claiming step of a shared-counter work queue, proved in tools/verification.
pub mod claim;
/// Application configuration and settings management.
pub mod config;
/// Image enhancement utilities (unsharp mask, contrast, exposure, etc.)
pub mod enhance;
/// The shared GPU context (from `fcs-base`) and the enhancement passes built on it.
pub mod gpu;
/// Image loading, resizing, and tensor conversion.
pub mod image_utils;
/// Image output helpers (encoding, metadata preservation).
pub mod output;
/// Setting environment variables the bundled C libraries can see.
pub mod process_env;
/// Image quality analysis (Laplacian variance blur detection).
pub mod quality;
/// Shape metadata and masking helpers for custom crop geometry.
pub mod shape;
/// Webcam capture utilities for real-time face detection.
#[cfg(feature = "webcam")]
pub mod webcam;
#[cfg(test)]
mod wesl_validation_tests;

use anyhow::Result;
pub use atomic_write::write_atomically;
pub use color::{
    RgbaColor, cmyk_to_rgb, hsl_to_rgb, hsv_to_rgb, parse_hex_color, rgb_to_cmyk, rgb_to_hsl,
    rgb_to_hsv,
};
pub use config::{PositioningMode, apply_preset};
pub use enhance::{
    EnhancementRuntime, EnhancementSettings, FinishedCrop, WgpuEnhancer, apply_enhancements,
};
#[cfg(feature = "fixtures")]
pub use fixtures::{
    fixture_path, fixtures_dir, load_fixture_bytes, load_fixture_image, load_fixture_json,
    model_path,
};
pub use gpu::{
    GpuAvailability, GpuContext, GpuContextOptions, GpuInitError, RedEye, platform_safe_backends,
};
pub use image_utils::{
    InputFit, LETTERBOX_PAD, SUPPORTED_IMAGE_EXTENSIONS, dynamic_to_bgr_chw, fit_input,
    is_supported_image_path, load_image, load_image_raw, resize_image, resize_rgba_fast,
    rgb_to_bgr_chw, rgb_to_bgr_chw_letterboxed,
};
use log::LevelFilter;
pub use output::{
    ImageFormatHint, MetadataContext, OutputClaims, OutputOptions, OverwritePolicy, PngCompression,
    append_suffix_to_filename, mapped_output_path, sanitize_relative_path, save_dynamic_image,
};
pub use quality::{Quality, QualityFilter, estimate_sharpness, laplacian_variance};
pub use shape::{
    CropShape, PolygonCornerStyle, apply_shape_mask, apply_shape_mask_dynamic,
    outline_points_for_rect, shape_catalogue,
};
pub use telemetry::{
    TimingGuard, configure as configure_telemetry, telemetry_allows, telemetry_enabled,
    telemetry_level, timing_guard, timing_guard_if,
};
#[cfg(feature = "webcam")]
pub use webcam::{WebcamCapture, list_webcam_devices};

/// Initialize logging once for CLI and GUI environments.
///
/// This function respects the `RUST_LOG` environment variable if it is set.
/// Otherwise, it falls back to the provided default filter level.
///
/// # Arguments
///
/// * `default_filter` - The `LevelFilter` to use if `RUST_LOG` is not set.
pub fn init_logging(default_filter: LevelFilter) -> Result<()> {
    let mut builder = env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or(default_filter.as_str()),
    );
    builder.filter_module("fcs::telemetry", LevelFilter::Trace);

    // An earlier call already installed a logger: nothing to do.
    let _ = builder.try_init();
    Ok(())
}

/// Serializes the tests that change the process-wide working directory (`cargo test` runs
/// tests on parallel threads). Poison is ignored, so one failed test does not fail the others.
#[cfg(test)]
pub(crate) fn cwd_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}
