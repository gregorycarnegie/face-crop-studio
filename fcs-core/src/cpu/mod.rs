//! Pure-Rust CPU inference building blocks.
//!
//! A CPU counterpart to [`crate::wgsl`]: the same small op set, on the CPU, so the app needs
//! neither an external runtime nor a GPU. It is small because the networks are: dense and
//! depthwise convolution (optionally fusing ReLU), elementwise add, a nearest 2x upsample and
//! global average pooling, all in a channel-blocked (NCHWc) layout. BatchNorm is already
//! folded into the exported weights.
//!
//! The topology that drives these ops lives with its model; see [`crate::scrfd::plan`].

pub(crate) mod geometry;
pub(crate) mod nchwc;
mod output;
pub(crate) mod partition;
mod tensor;
pub use tensor::Tensor;
pub(crate) mod transform;
pub(crate) use crate::tensor::{layout, size};
