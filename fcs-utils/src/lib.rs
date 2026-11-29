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

/// Replacing a file without destroying it on the way.
pub mod atomic_write;
/// The claiming step of a shared-counter work queue, proved in tools/verification.
pub mod claim;
/// Shared color utilities.
pub mod color;
/// Application configuration and settings management.
pub mod config;
/// Experimental NVIDIA CUDA runtime and availability.
pub mod cuda;
/// Image enhancement utilities (unsharp mask, contrast, exposure, etc.)
pub mod enhance;
/// Test fixture loading and path resolution (tests/benches/examples only).
#[cfg(feature = "fixtures")]
pub mod fixtures;
/// Shared GPU context initialization and pooling helpers.
pub mod gpu;
/// Image loading, resizing, and tensor conversion.
pub mod image_utils;
/// Macros for reducing GPU shader boilerplate.
#[macro_use]
pub mod macros;

/// Image output helpers (encoding, metadata preservation).
pub mod output;
/// 2D point geometry primitives.
pub mod point;
/// Setting environment variables the bundled C libraries can see.
pub mod process_env;
/// Image quality analysis (Laplacian variance blur detection).
pub mod quality;
/// Shape metadata and masking helpers for custom crop geometry.
pub mod shape;
/// Instrumentation helpers for optional performance tracing.
pub mod telemetry;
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
pub use config::PositioningMode;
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
use std::path::{Path, PathBuf};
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

/// Validate that a path exists and resolve it to an absolute path.
///
/// # Arguments
///
/// * `path` - The path to validate and normalize.
pub fn normalize_path<P: AsRef<Path>>(path: P) -> Result<PathBuf> {
    let path = path.as_ref();
    anyhow::ensure!(path.exists(), "path does not exist: {}", path.display());
    Ok(path.canonicalize()?)
}

/// Subdirectory under `/usr/share/` (or AppImage `usr/share/`) where Linux
/// packages install data files alongside the binary in `/usr/bin/`.
const LINUX_SHARE_DIR: &str = "face-crop-studio";

/// Resolve a (possibly relative) data file path to a usable filesystem path.
///
/// Launchers across the supported platforms set CWD inconsistently — macOS
/// `.app` bundles run with CWD=`/`, AppImages mount under `/tmp/.mount_*`, and
/// `.deb` installs put the binary in `/usr/bin/` while data goes to
/// `/usr/share/<app>/`. This helper walks a small list of fallback locations
/// so a configured relative path resolves the same way on every platform.
///
/// Lookup order:
/// 1. The path as given (relative to CWD).
/// 2. `<exe_dir>/<path>` — Windows portable zip and macOS `Contents/MacOS/`.
/// 3. `<exe_dir>/../share/face-crop-studio/<path>` — Linux FHS layout used by
///    both AppImage and `.deb` installs.
///
/// Caller owns error reporting if none of the candidates exist; the original
/// path is returned so error messages stay informative.
pub fn resolve_data_path<P: AsRef<Path>>(path: P) -> PathBuf {
    let path = path.as_ref();
    if path.exists() {
        if path.is_relative() {
            return path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        }
        return path.to_path_buf();
    }
    if path.is_relative()
        && let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        let next_to_exe = exe_dir.join(path);
        if next_to_exe.exists() {
            return next_to_exe;
        }
        let share = exe_dir.join("../share").join(LINUX_SHARE_DIR).join(path);
        if share.exists() {
            return share;
        }
    }
    path.to_path_buf()
}

#[cfg(test)]
mod path_tests {
    use super::*;
    use std::fs;
    use tempfile::tempdir;

    /// `set_current_dir` is process-wide and `cargo test` runs tests on parallel threads, so
    /// every test in the crate that changes it holds this. Poison is ignored, so one failed
    /// test does not fail the others.
    pub(crate) fn cwd_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn resolve_data_path_returns_existing_absolute_path_unchanged() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("real.onnx");
        fs::write(&file, b"").unwrap();
        assert_eq!(resolve_data_path(&file), file);
    }

    #[test]
    fn resolve_data_path_returns_existing_relative_path_unchanged() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("present.onnx");
        fs::write(&file, b"").unwrap();
        let _cwd = cwd_lock();
        let prev = std::env::current_dir().unwrap();
        std::env::set_current_dir(&dir).unwrap();
        let resolved = resolve_data_path(Path::new("present.onnx"));
        std::env::set_current_dir(prev).unwrap();
        assert!(resolved.exists());
        assert_eq!(resolved.file_name().unwrap(), "present.onnx");
    }

    #[test]
    fn resolve_data_path_returns_missing_path_unchanged_for_error_messaging() {
        let path = Path::new("definitely/not/here.onnx");
        let resolved = resolve_data_path(path);
        assert_eq!(resolved, path);
    }

    #[test]
    fn normalize_path_canonicalizes_existing_and_rejects_missing() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("model.onnx");
        fs::write(&file, b"").unwrap();
        assert_eq!(normalize_path(&file).unwrap(), file.canonicalize().unwrap());
        assert!(normalize_path(dir.path().join("missing.onnx")).is_err());
    }
}
