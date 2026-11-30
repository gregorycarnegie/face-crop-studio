//! GPU inference building blocks, in WGSL compute shaders.
//!
//! [`GpuInferenceOps`](crate::wgsl::GpuInferenceOps) exposes individual tensor operations,
//! including variants that record work into a caller-owned encoder for a single queue
//! submission. The topology that drives them lives with its model; see
//! [`crate::scrfd::gpu_plan`], which runs the whole detector on these ops.

/// Elementwise activation functions for GPU tensors.
mod activation;
/// Elementwise tensor addition shader support.
mod add;
/// Grouped convolution geometry and shader support.
mod conv2d;
/// Max-pooling geometry and shader support.
mod max_pool;
/// Reusable inference operations and tensor uploads on a shared GPU context.
mod ops;
/// Nearest-neighbour spatial upsampling shader support.
mod upsample2x;
/// Recording compute dispatches in encoders or existing passes.
pub(crate) mod utils;

#[cfg(test)]
mod tests;

/// One GPU context for the whole test binary, or `None` when there is no usable adapter.
///
/// Every GPU test here used to build its own, and `cargo test` starts dozens at once, which is
/// the many-devices pile-up that wedges the NVIDIA driver (experiment 94; `fcs-base` shares one
/// through its `test_support` for the same reason). Under cargo-mutants it showed up as roughly
/// one `fcs-core` test run in five hanging until the timeout with only GPU tests still running.
#[cfg(test)]
pub(crate) fn test_context() -> Option<std::sync::Arc<fcs_base::gpu::GpuContext>> {
    use fcs_base::gpu::{GpuAvailability, GpuContext, GpuContextOptions};
    static CONTEXT: std::sync::OnceLock<Option<std::sync::Arc<GpuContext>>> =
        std::sync::OnceLock::new();
    CONTEXT
        .get_or_init(
            || match GpuContext::init_with_fallback(&GpuContextOptions::default()) {
                GpuAvailability::Available(ctx) => Some(ctx),
                _ => None,
            },
        )
        .clone()
}

pub use activation::ActivationKind;
pub use conv2d::{Conv2dChannels, Conv2dConfig, Conv2dOptions, SpatialDims};
pub use max_pool::MaxPoolConfig;
pub use ops::GpuInferenceOps;
pub(crate) mod geometry;
/// Device-resident float tensors and validated shapes.
mod tensor;
pub use tensor::{GpuTensor, TensorShape};

const MAX_POOL_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/pool.wgsl"));
const ADD_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/add.wgsl"));
const UPSAMPLE2X_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/resize2x.wgsl"));
