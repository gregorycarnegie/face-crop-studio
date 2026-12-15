//! Every dataset tool as one module, so a tool in one folder can import code from another:
//! Zig refuses `../` imports that climb above a root file's directory, so build.zig builds each
//! tool from a one-line root that reaches its `main` through here. A new tool needs a line
//! here and one in build.zig's `tools`.
pub const coco_faces = @import("data/coco_faces.zig");
pub const label_eyes = @import("data/label_eyes.zig");
pub const make_accuracy_fixtures = @import("data/make_accuracy_fixtures.zig");
pub const oi_faces = @import("data/oi_faces.zig");
pub const oi_negatives = @import("data/oi_negatives.zig");
pub const oi_to_labelv2 = @import("data/oi_to_labelv2.zig");
pub const oi_train_fetch = @import("data/oi_train_fetch.zig");
pub const review_flagged = @import("data/review_flagged.zig");
pub const subsample_labels = @import("data/subsample_labels.zig");
pub const to_coco_keypoints = @import("data/to_coco_keypoints.zig");
pub const to_labelv2 = @import("data/to_labelv2.zig");

pub const train_eye_refiner = @import("train/train_eye_refiner.zig");
pub const train_scrfd = @import("train/train_scrfd.zig");

pub const export_eye_refiner = @import("export/export_eye_refiner.zig");
pub const export_scrfd = @import("export/export_scrfd.zig");
pub const scrfd_topology = @import("export/scrfd_topology.zig");
pub const stamp_model_metadata = @import("export/stamp_model_metadata.zig");

pub const baseline_yunet_angle = @import("eval/baseline_yunet_angle.zig");
pub const compare_detectors = @import("eval/compare_detectors.zig");
pub const detector_bench = @import("eval/detector_bench.zig");
pub const detector_gate = @import("eval/detector_gate.zig");
pub const eval_eye_error = @import("eval/eval_eye_error.zig");
pub const eval_refiner_vs_yunet = @import("eval/eval_refiner_vs_yunet.zig");
pub const eval_yunet = @import("eval/eval_yunet.zig");
pub const large_face_diag = @import("eval/large_face_diag.zig");
pub const refiner_contact_sheet = @import("eval/refiner_contact_sheet.zig");
pub const sample_unmatched = @import("eval/sample_unmatched.zig");
pub const scrfd_detect = @import("eval/scrfd_detect.zig");

pub const checkpoint = @import("lib/checkpoint.zig");

// The CPU tests (`zig build test`). Zig runs shared dependencies' tests once per invocation.
// The CUDA integration tests live in checks.zig, so CPU-only runners need no driver.
test {
    _ = @import("lib/onnx.zig");
    _ = @import("export/scrfd_topology.zig");
    _ = @import("export/stamp_model_metadata.zig");
    _ = @import("lib/checkpoint.zig");
    _ = @import("lib/refiner.zig");
    _ = @import("lib/ort.zig");
    _ = @import("export/export_eye_refiner.zig");
    _ = @import("eval/compare_detectors.zig");
    _ = @import("lib/image.zig");
    _ = @import("eval/detector_bench.zig");
    _ = @import("eval/detector_gate.zig");
    _ = @import("eval/large_face_diag.zig");
    _ = @import("eval/eval_refiner_vs_yunet.zig");
    _ = @import("eval/refiner_contact_sheet.zig");
    _ = @import("data/make_accuracy_fixtures.zig");
    _ = @import("lib/scrfd.zig");
    _ = @import("export/export_scrfd.zig");
    _ = @import("eval/scrfd_detect.zig");
    _ = @import("eval/eval_eye_error.zig");
    _ = @import("train/train_eye_refiner.zig");
    _ = @import("lib/scrfd_targets.zig");
    _ = @import("lib/scrfd_augment.zig");
    _ = @import("lib/scrfd_net.zig");
    _ = @import("train/train_scrfd.zig");
    _ = @import("data/oi_negatives.zig");
    _ = @import("gpu/scrfd_loss.zig");
    _ = @import("gpu/bn_stats.zig");
}
