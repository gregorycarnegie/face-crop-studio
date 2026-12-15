//! CUDA training regression tests. Run with pwsh -File tools/check.ps1 -Cuda.
const std = @import("std");
const builtin = @import("builtin");
const ck = @import("checkpoint.zig");
const cuda = @import("cuda.zig");
const gpu = @import("scrfd_net.zig");
const image = @import("image.zig");
const net = @import("scrfd.zig");
const targets = @import("scrfd_targets.zig");
const trainer = @import("train_scrfd.zig");
const Allocator = std.mem.Allocator;
const testing = std.testing;

fn filled(g: Allocator, len: usize, value: f32) ![]f32 {
    const buf = try g.alloc(f32, len);
    @memset(buf, value);
    return buf;
}

test "SCRFD loss reduction, head layout and two SGD steps" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const g = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fs.path.join(g, &.{ try tmp.dir.realPathFileAlloc(testing.io, ".", g), "init.pth" });
    try ck.save(g, testing.io, path, &.{.{ .key = "state_dict", .value = .{ .dict = try trainer.initialState(g, 5) } }});
    const model = try net.Scrfd.fromCheckpoint(g, try ck.load(g, testing.io, path));
    var dev = try cuda.Device.open(g, gpu.ptx);
    var m = try gpu.Net.init(g, &dev, model, 1, 640);
    var buffers = try gpu.LossBuffers.init(&dev, 1);
    try m.zeroGrads();
    for (model.heads) |head| {
        try dev.zero(m.out[head[0]]);
        try dev.upload(f32, m.out[head[1]], try filled(g, m.out[head[1]].len, 1));
        try dev.upload(f32, m.out[head[2]], try filled(g, m.out[head[2]].len, 0.5));
    }

    // One positive at (5,5) on the stride-16 map, one negative on stride 32.
    // All other anchors are ignored. At logit zero BCE is ln(2) for any target.
    const cell = 5 * 40 + 5;
    var weights: [targets.anchor_count]u8 = @splat(0);
    weights[2 * 80 * 80 + 2 * cell + 1] = 1;
    weights[2 * (80 * 80 + 40 * 40)] = 1;
    const positive: gpu.Positive = .{
        .image = 0,
        .level = 1,
        .anchor = 1,
        .cell = cell,
        .box = .{ 48, 48, 112, 112 },
        .kps = @splat(80),
        .kps_weight = 1,
    };
    const loss = try gpu.loss(&m, &buffers, 1, &weights, &.{positive}, 2);
    // A centered 32x32 prediction inside a 64x64 target gives IoU 1/4.
    try testing.expectApproxEqAbs(@log(@as(f64, 2)) * (0.25 + 0.0625) / 2, loss.cls, 1e-6);
    try testing.expectApproxEqAbs(@as(f64, 1.5), loss.box, 1e-6);
    try testing.expectApproxEqAbs(@as(f64, 0.5 - 1.0 / 18.0), loss.kps, 1e-6);
    const plane = 40 * 40;
    const head = model.heads[1];
    const grad = try g.alloc(f32, 20 * plane);
    try dev.download(f32, grad[0 .. 2 * plane], m.grad[head[0]]);
    try testing.expectEqual(@as(f32, 0), grad[cell]);
    try testing.expectApproxEqAbs(@as(f32, (0.015625 + 0.125 * @log(2.0)) / 2.0), grad[plane + cell], 1e-6);
    // The negative is anchor 0 of cell 0 on the stride-32 map; its neighbour anchor is ignored.
    const coarse = 20 * 20;
    try dev.download(f32, grad[0 .. 2 * coarse], m.grad[model.heads[2][0]]);
    try testing.expectApproxEqAbs(@as(f32, (0.125 + 0.25 * @log(2.0)) / 2.0), grad[0], 1e-6);
    try testing.expectEqual(@as(f32, 0), grad[coarse]);
    try dev.download(f32, grad[0 .. 8 * plane], m.grad[head[1]]);
    for (4..8) |ch| try testing.expectApproxEqAbs(@as(f32, -0.25), grad[ch * plane + cell], 1e-6);
    try dev.download(f32, grad, m.grad[head[2]]);
    for (10..20) |ch| try testing.expectApproxEqAbs(@as(f32, 0.1), grad[ch * plane + cell], 1e-6);

    // Nonzero initial velocity catches an incorrect first-step momentum update.
    const n = m.all_param_value.len;
    const values = try filled(g, n, 2);
    const velocity = try filled(g, n, 7);
    try dev.upload(f32, m.all_param_value, values);
    try dev.upload(f32, m.all_param_momentum, velocity);
    var p: f64 = 2;
    var v: f64 = 0;
    for ([_]f32{ 0.5, -0.25 }, 0..) |d, step| {
        try dev.upload(f32, m.all_param_grad, try filled(g, n, d));
        try m.sgd(0.125, 0.9, 0.01, step == 0);
        v = 0.9 * v + d + 0.01 * p;
        p -= 0.125 * v;
        try dev.download(f32, values, m.all_param_value);
        try dev.download(f32, velocity, m.all_param_momentum);
        for (values, velocity) |actual, momentum| {
            try testing.expectApproxEqAbs(p, @as(f64, actual), 1e-6);
            try testing.expectApproxEqAbs(v, @as(f64, momentum), 1e-6);
        }
    }
}

fn runTrainer(g: Allocator, root: []const u8, output: []const u8, resume_from: ?[]const u8) !ck.Value {
    const dir = try std.fs.path.join(g, &.{ root, output });
    const labels = try std.fs.path.join(g, &.{ root, "labels.txt" });
    const libc: []const []const u8 = if (builtin.os.tag == .windows) &.{} else &.{"-lc"};
    const extra: []const []const u8 = if (resume_from) |file| &.{ "--resume", file } else &.{};
    const argv = try std.mem.concat(g, []const u8, &.{
        &.{ "zig", "run", "-O", "ReleaseSafe" },
        libc,
        &.{ "tools/dataset/train_scrfd.zig", "--", root, labels, "--recipe", "80k", "--batch", "1", "--workers", "1", "--epochs", "11", "--out", dir },
        extra,
    });
    const result = try std.process.run(g, testing.io, .{ .argv = argv });
    if (!result.term.success()) {
        std.debug.print("{s}\n{s}\n", .{ result.stdout, result.stderr });
        return error.TrainingFailed;
    }
    const state = try ck.load(g, testing.io, try std.fs.path.join(g, &.{ dir, "latest.pth" }));
    const meta = state.dict.get("meta").?.dict;
    try testing.expectEqual(11, meta.get("epoch").?.integer);
    try testing.expectEqual(11, meta.get("iter").?.integer);
    try testing.expectEqual(0, meta.get("partial_epoch").?.integer);
    return state;
}

test "SCRFD training resumes at an epoch boundary with matching weights and momentum" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const g = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = testing.io;
    const root = try tmp.dir.realPathFileAlloc(io, ".", g);
    try tmp.dir.createDirPath(io, "images");
    const src = try image.Image.initUndefined(g, 320, 320);
    var prng: std.Random.DefaultPrng = .init(42);
    prng.random().bytes(src.pixels);
    try tmp.dir.writeFile(io, .{ .sub_path = "images/example.png", .data = try image.encodePng(g, src) });
    try tmp.dir.writeFile(io, .{ .sub_path = "labels.txt", .data = "# example.png 320 320\n80 80 240 240 120 120 1 200 120 1 160 160 1 120 200 1 200 200 1\n" });
    // The 80k recipe saves every ten epochs. Replay only the last batch from
    // the exact state of the uninterrupted run, avoiding drift from earlier steps.
    const full = try runTrainer(g, root, "full", null);
    const path = try std.fs.path.join(g, &.{ root, "full", "epoch_10.pth" });
    const first = try ck.load(g, io, path);
    const meta = first.dict.get("meta").?.dict;
    try testing.expectEqual(10, meta.get("epoch").?.integer);
    try testing.expectEqual(10, meta.get("iter").?.integer);
    try testing.expectEqual(0, meta.get("partial_epoch").?.integer);
    const resumed = try runTrainer(g, root, "resumed", path);
    const velocities = resumed.dict.get("fcs_momentum").?.dict;
    try testing.expectEqual(161, velocities.str_index.count());
    for ([_][]const u8{ "state_dict", "fcs_momentum" }) |key| {
        const want = full.dict.get(key).?.dict;
        const got = resumed.dict.get(key).?.dict;
        try testing.expectEqual(want.str_index.count(), got.str_index.count());
        var keys = want.str_index.keyIterator();
        var changed = false;
        while (keys.next()) |name| {
            const t = want.get(name.*).?.tensor;
            if (t.storage.dtype != .float32) {
                // Integer state such as BatchNorm's num_batches_tracked must match exactly.
                const other = (got.get(name.*) orelse return error.MissingTensor).tensor;
                try testing.expectEqual(t.storage.dtype, other.storage.dtype);
                try testing.expectEqualSlices(u8, &t.sha256(), &other.sha256());
                continue;
            }
            const a = try t.floats(g);
            const b = try (got.get(name.*) orelse return error.MissingTensor).tensor.floats(g);
            const before = try first.dict.get(key).?.dict.get(name.*).?.tensor.floats(g);
            try testing.expectEqual(a.len, b.len);
            try testing.expectEqual(a.len, before.len);
            if (std.mem.eql(u8, key, "state_dict")) {
                if (velocities.get(name.*)) |momentum| {
                    // The 11th update uses warmup iteration 10 with base LR 0.01.
                    const lr = 0.01 * (0.001 + 0.999 * 10.0 / 1500.0);
                    const v = try momentum.tensor.floats(g);
                    try testing.expectEqual(b.len, v.len);
                    for (before, v, b) |p, velocity, actual| {
                        try testing.expectApproxEqAbs(p - lr * velocity, actual, 1e-7);
                        changed = changed or actual != p;
                    }
                }
            }
            // CUDA reductions can vary in their final bits. Bound both total drift and
            // isolated errors using this tensor's scale, including near-zero entries.
            var norm: f64 = 0;
            var diff: f64 = 0;
            var peak: f64 = 0;
            var worst: f64 = 0;
            for (a, b, before) |x, y, previous| {
                try testing.expect(std.math.isFinite(x) and std.math.isFinite(y) and std.math.isFinite(previous));
                const delta = @as(f64, x) - y;
                norm += @as(f64, x) * x;
                diff += delta * delta;
                peak = @max(peak, @abs(x));
                worst = @max(worst, @abs(delta));
                if (std.mem.eql(u8, key, "fcs_momentum")) changed = changed or y != previous;
            }
            if (@sqrt(diff) > 1e-5 + 1e-4 * @sqrt(norm) or worst > 1e-5 + 1e-4 * peak) {
                std.debug.print("{s} {s} L2 {e}/{e}, peak {e}/{e}\n", .{ key, name.*, @sqrt(diff), @sqrt(norm), worst, peak });
                return error.ResumeMismatch;
            }
        }
        try testing.expect(changed);
    }
}
