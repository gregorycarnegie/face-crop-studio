//! The GPU enhancement passes, each a `wgpu` pipeline on the shared device in
//! `fcs_base::gpu`. Callers keep a CPU fallback for when no adapter is present.

/// Per-pixel exposure/brightness/contrast/saturation adjust shader.
pub const PIXEL_ADJUST_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/pixel_adjust.wgsl"));
/// Gaussian blur shader (horizontal/vertical).
pub const GAUSSIAN_BLUR_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/gaussian_blur.wgsl"));
/// Bilateral filter shader for skin smoothing.
pub const BILATERAL_FILTER_WGSL: &str =
    include_str!(concat!(env!("OUT_DIR"), "/bilateral_filter.wgsl"));
/// Background blur shader for elliptical blending.
pub const BACKGROUND_BLUR_WGSL: &str =
    include_str!(concat!(env!("OUT_DIR"), "/background_blur.wgsl"));
/// Shape mask shader.
pub const SHAPE_MASK_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/shape_mask.wgsl"));
/// Histogram equalization shader module.
pub const HIST_EQUALIZE_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/hist_equalize.wgsl"));

/// GPU exposure, brightness, contrast, and saturation adjustments.
pub mod pixel_adjust;
pub use pixel_adjust::GpuPixelAdjust;
/// Separable Gaussian blur on the GPU.
pub mod gaussian_blur;
pub use gaussian_blur::GpuGaussianBlur;
/// Edge-preserving bilateral smoothing on the GPU.
pub mod bilateral_filter;
pub use bilateral_filter::GpuBilateralFilter;
/// Blending sharp and blurred images with a central elliptical mask.
pub mod background_blur;
pub use background_blur::GpuBackgroundBlur;
/// GPU crop-shape masking and edge vignettes.
pub mod shape_mask;
pub use shape_mask::GpuShapeMask;
/// Per-channel histogram equalization on the GPU.
pub mod hist_equalize;
pub use hist_equalize::GpuHistogramEqualizer;
