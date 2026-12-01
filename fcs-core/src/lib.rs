//! Face detection and cropping with SCRFD.
//!
//! Start with [`FaceDetector`] to load the model once and detect faces in images. It picks its
//! own engine: WGSL compute kernels when available, then the built-in CPU graph.
//! Detection and eye refinement need no external inference runtime.
//! The ONNX model file is supplied by the caller.
//!
//! # Detect and crop
//!
//! Detection coordinates are already in the original, EXIF-oriented image's
//! pixel space. Pass them directly to [`crop_face_from_image`] without rescaling.
//!
//! ```no_run
//! use fcs_core::{CropFraming, FaceDetector, crop_face_from_image};
//!
//! # fn main() -> anyhow::Result<()> {
//! // `None` when the model file is missing: there is no second detector to fall back to.
//! let detector = FaceDetector::load_from("models/scrfd80k_500m_640.onnx")
//!     .ok_or_else(|| anyhow::anyhow!("no detector model"))?;
//! // The app decodes with `fcs_utils::load_image`, which also applies EXIF orientation.
//! let image = image::open("portrait.jpg")?;
//! for (index, face) in detector.detect_image(&image)?.detections.iter().enumerate() {
//!     let crop = crop_face_from_image(&image, face, &CropFraming::default());
//!     crop.save(format!("face-{index}.png"))?;
//! }
//! # Ok(())
//! # }
//! ```
//!
//! # Lower-level APIs
//!
//! [`ScrfdDetector`] is the detector itself, without the settings plumbing; it letterboxes,
//! runs, and decodes in one call. [`scrfd::preprocess`] is that letterbox on its own, and
//! [`scrfd::plan`] and [`scrfd::gpu_plan`] run the network on the built-in CPU graph and the WGSL
//! kernels respectively, given weights read by name from the export.
//!
//! [`CropFraming`] controls crop geometry. The serializable `fcs_utils::config::CropSettings`
//! additionally includes export and UI options; `fcs-utils` converts it with
//! `CropFraming::from(&settings)` when sharing configuration.

#![warn(missing_docs)]

/// Pure-Rust CPU inference building blocks.
pub mod cpu;
/// Experimental CUDA Rust inference.
mod cuda;
/// Optional refinement of a detector's two eye points, for eye-line alignment.
pub mod eye_refiner;
/// Utilities to extract and resize face crops from images.
pub mod face_cropper;
/// The detector the application uses, with its settings.
pub mod face_detector;
/// Face cropping geometry and padding.
pub mod framing;
/// Non-maximum suppression implementation (spatial grid + naive fallback).
mod nms;
/// Reading named float initializers out of an ONNX file.
pub mod onnx;
/// Detection types, score filtering and NMS settings.
pub mod postprocess;
/// Standard crop size presets for face crops.
pub mod presets;
/// SCRFD, the detector trained on this project's own data.
pub mod scrfd;
/// Shape and size arithmetic shared by the CPU and GPU tensors.
mod tensor;
/// GPU inference building blocks, in WGSL compute shaders.
pub mod wgsl;

pub use crate::{
    face_cropper::{RedEye, crop_face_center, crop_face_from_image, eye_positions, rotate_photo},
    framing::{CropFraming, CropRegion, calculate_crop_region},
    presets::{CropPreset, preset_by_name, standard_presets},
};

pub use eye_refiner::EyeRefiner;
pub use face_detector::{DetectionOutput, FaceDetector};
pub use postprocess::{BoundingBox, Detection, Landmark};
pub use scrfd::ScrfdDetector;

/// Returns the crate version for diagnostics.
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_returns_non_empty_string() {
        let v = version();
        assert!(!v.is_empty(), "version should not be empty");
        // Should look like semver: start with a digit
        assert!(v.chars().next().is_some_and(|c| c.is_ascii_digit()));
    }
}
