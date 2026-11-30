//! Experimental CUDA Rust detection.

#[cfg(any(target_os = "windows", target_os = "linux"))]
mod backend;
#[cfg(any(target_os = "windows", target_os = "linux"))]
pub(crate) use backend::{CudaDetector, Heads};
