//! Builds, runs and tests the dataset tools. From the repository root:
//!
//!   zig build --build-file tools/dataset/build.zig <tool> -Doptimize=ReleaseFast -- <args>
//!   zig build --build-file tools/dataset/build.zig test
//!
//! A tool runs in the directory `zig build` was started from, so its paths are relative to
//! that. With no step, every tool is compiled into tools/dataset/zig-out/bin.
const std = @import("std");

/// Each tool's folder and name. The name is its build step and its declaration in root.zig.
const tools = [_][2][]const u8{
    .{ "data", "coco_faces" },
    .{ "data", "label_eyes" },
    .{ "data", "make_accuracy_fixtures" },
    .{ "data", "oi_faces" },
    .{ "data", "oi_negatives" },
    .{ "data", "oi_to_labelv2" },
    .{ "data", "oi_train_fetch" },
    .{ "data", "review_flagged" },
    .{ "data", "subsample_labels" },
    .{ "data", "to_coco_keypoints" },
    .{ "data", "to_labelv2" },
    .{ "train", "train_eye_refiner" },
    .{ "train", "train_scrfd" },
    .{ "export", "export_eye_refiner" },
    .{ "export", "export_scrfd" },
    .{ "export", "scrfd_topology" },
    .{ "export", "stamp_model_metadata" },
    .{ "eval", "baseline_yunet_angle" },
    .{ "eval", "compare_detectors" },
    .{ "eval", "detector_bench" },
    .{ "eval", "detector_gate" },
    .{ "eval", "eval_eye_error" },
    .{ "eval", "eval_refiner_vs_yunet" },
    .{ "eval", "eval_yunet" },
    .{ "eval", "large_face_diag" },
    .{ "eval", "refiner_contact_sheet" },
    .{ "eval", "sample_unmatched" },
    .{ "eval", "scrfd_detect" },
    .{ "lib", "checkpoint" },
};

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const filters = b.option([]const []const u8, "test-filter", "Run only tests whose names contain this") orelse &.{};
    // lib/dynlib.zig opens ONNX Runtime and the NVIDIA driver through libc on Unix.
    const link_libc = target.result.os.tag != .windows;

    const ds = b.createModule(.{
        .root_source_file = b.path("root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = link_libc,
    });
    const roots = b.addWriteFiles();
    for (tools) |tool| {
        const name = tool[1];
        const root = roots.add(b.fmt("{s}.zig", .{name}), b.fmt("pub const main = @import(\"ds\").{s}.main;\n", .{name}));
        const exe = b.addExecutable(.{ .name = name, .root_module = b.createModule(.{
            .root_source_file = root,
            .target = target,
            .optimize = optimize,
            .link_libc = link_libc,
            .imports = &.{.{ .name = "ds", .module = ds }},
        }) });
        b.installArtifact(exe);
        const run = b.addRunArtifact(exe);
        run.addPassthruArgs();
        b.step(name, b.fmt("Run {s}/{s}.zig", .{ tool[0], name })).dependOn(&run.step);
    }

    const tests = b.addTest(.{ .root_module = ds, .filters = filters });
    b.step("test", "Run the CPU tests").dependOn(&b.addRunArtifact(tests).step);

    const checks = b.createModule(.{
        .root_source_file = b.path("checks.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = link_libc,
    });
    const cuda_tests = b.addTest(.{ .name = "test-cuda", .root_module = checks, .filters = filters });
    b.step("test-cuda", "Run the CUDA regression tests (needs an NVIDIA GPU)").dependOn(&b.addRunArtifact(cuda_tests).step);
    // A filter leaves the other tests uncompiled, so CPU-only runs type-check them with this.
    const cuda_build = b.addTest(.{ .name = "test-cuda", .root_module = checks });
    b.step("test-cuda-build", "Compile the CUDA regression tests without running them").dependOn(&cuda_build.step);
}
