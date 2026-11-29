//! The foundation the detector and the app share: the `wgpu` device and its buffer pool, the
//! CUDA runtime, telemetry, colours, points, image resizing, data-file paths, and the settings
//! the detector reads. Nothing here decodes or encodes image files.
//!
//! `fcs-core` depends on this crate alone; `fcs-utils` builds the app on both and re-exports
//! what moved here under its old paths.
//!
//! # Cargo features
//!
//! `fixtures` exposes repository fixture helpers, and `test-support` the shared GPU test
//! helpers; both are for dev-dependencies only.

#![warn(missing_docs)]

/// Colours and colour-space conversions.
pub mod color;
/// The settings the detector and GPU runtime read.
pub mod config;
/// The experimental CUDA runtime and its embedded PTX.
pub mod cuda;
/// Repository fixtures for tests, benches and examples.
#[cfg(feature = "fixtures")]
pub mod fixtures;
/// The shared `wgpu` device, buffer pool and profiler.
pub mod gpu;
/// Macros for building `wgpu` pipelines and buffers.
#[macro_use]
pub mod macros;
/// 2-D points.
pub mod point;
/// CPU image resizing.
pub mod resize;
/// Timing and diagnostic logging.
pub mod telemetry;

pub use color::{
    RgbaColor, cmyk_to_rgb, hsl_to_rgb, hsv_to_rgb, parse_hex_color, rgb_to_cmyk, rgb_to_hsl,
    rgb_to_hsv,
};
pub use config::PositioningMode;
#[cfg(feature = "fixtures")]
pub use fixtures::{
    fixture_path, fixtures_dir, load_fixture_bytes, load_fixture_image, load_fixture_json,
    model_path,
};
pub use gpu::{
    GpuAvailability, GpuContext, GpuContextOptions, GpuInitError, RedEye, platform_safe_backends,
};
pub use resize::{resize_image, resize_rgba_fast};
pub use telemetry::{
    TimingGuard, configure as configure_telemetry, telemetry_allows, telemetry_enabled,
    telemetry_level, timing_guard, timing_guard_if,
};

use anyhow::Result;
use std::path::{Path, PathBuf};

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
