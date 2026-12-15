//! The CUDA regression tests (`zig build test-cuda`), kept apart from root.zig's CPU tests so
//! CPU-only runners need no NVIDIA driver. `-Dtest-filter="gradient comparison"` runs the
//! CPU gradient comparator alone.
test {
    _ = @import("train/check_scrfd_grads.zig");
    _ = @import("train/check_scrfd_training.zig");
}
