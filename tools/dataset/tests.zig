//! CPU test roots. Zig runs shared dependencies' tests once per invocation.
//! Keep the CUDA integration tests separate so CPU-only runners need no driver.
test {
    _ = @import("onnx.zig");
    _ = @import("scrfd_topology.zig");
    _ = @import("stamp_model_metadata.zig");
    _ = @import("checkpoint.zig");
    _ = @import("refiner.zig");
    _ = @import("ort.zig");
    _ = @import("export_eye_refiner.zig");
    _ = @import("compare_detectors.zig");
    _ = @import("image.zig");
    _ = @import("detector_bench.zig");
    _ = @import("detector_gate.zig");
    _ = @import("large_face_diag.zig");
    _ = @import("eval_refiner_vs_yunet.zig");
    _ = @import("refiner_contact_sheet.zig");
    _ = @import("make_accuracy_fixtures.zig");
    _ = @import("scrfd.zig");
    _ = @import("export_scrfd.zig");
    _ = @import("scrfd_detect.zig");
    _ = @import("eval_eye_error.zig");
    _ = @import("train_eye_refiner.zig");
    _ = @import("scrfd_targets.zig");
    _ = @import("scrfd_augment.zig");
    _ = @import("scrfd_net.zig");
    _ = @import("train_scrfd.zig");
    _ = @import("oi_negatives.zig");
    _ = @import("gpu/scrfd_loss.zig");
    _ = @import("gpu/bn_stats.zig");
}
