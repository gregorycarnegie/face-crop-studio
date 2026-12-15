//! Opt-in CUDA regression test. Run from the repository root with
//! zig build --build-file tools/dataset/build.zig test-cuda -Dtest-filter=train.check_scrfd_grads -Doptimize=ReleaseSafe
//! The CPU reverse pass uses the saved forward values so rounding near a ReLU
//! boundary cannot turn a forward discrepancy into a spurious gradient failure.
const std = @import("std");
const cuda = @import("../lib/cuda.zig");
const ck = @import("../lib/checkpoint.zig");
const net = @import("../lib/scrfd.zig");
const gpu = @import("../lib/scrfd_net.zig");
const trainer = @import("train_scrfd.zig");
const Allocator = std.mem.Allocator;
const batch = 2;
const size = 128;

fn zeros(g: Allocator, len: usize) ![]f64 {
    const values = try g.alloc(f64, len);
    @memset(values, 0);
    return values;
}

fn download(g: Allocator, m: *const gpu.Net, buf: cuda.Buffer(f32)) ![]f32 {
    const values = try g.alloc(f32, buf.len);
    try m.dev.download(f32, values, buf);
    return values;
}

// Parallel f32 reductions change the order of additions. Bound both the error
// over a whole tensor and the largest individual error relative to its peak.
const relative_tolerance = 1e-4;

fn worstMismatch(want: []const f64, got: []const f32, tolerance: f64) ?usize {
    var norm: f64 = 0;
    var err: f64 = 0;
    var peak: f64 = 0;
    var worst: usize = 0;
    var delta: f64 = 0;
    for (want, got, 0..) |x, y, i| {
        if (!std.math.isFinite(x) or !std.math.isFinite(y)) return i;
        const d = x - y;
        norm += x * x;
        err += d * d;
        peak = @max(peak, @abs(x));
        if (@abs(d) > delta) {
            delta = @abs(d);
            worst = i;
        }
    }
    if (@sqrt(err) > 1e-5 + tolerance * @sqrt(norm) or delta > 1e-5 + tolerance * peak) return worst;
    return null;
}

fn checkTensor(name: []const u8, want: []const f64, got: []const f32, tolerance: f64) !void {
    try std.testing.expectEqual(want.len, got.len);
    if (worstMismatch(want, got, tolerance)) |i| {
        std.debug.print("{s}[{d}] CPU {e}, CUDA {e}, relative tolerance {e}\n", .{ name, i, want[i], got[i], tolerance });
        return error.GradientMismatch;
    }
}

test "gradient comparison rejects non-finite, isolated and accumulated errors" {
    const tol = relative_tolerance;
    try std.testing.expect(worstMismatch(&.{ 1, 0 }, &.{ 1.00001, 0 }, tol) == null);
    try std.testing.expect(worstMismatch(&.{ 1, 0 }, &.{ 1, std.math.nan(f32) }, tol) == 1);
    try std.testing.expect(worstMismatch(&.{ 1, 1, 1, 1 }, &.{ 1, 1, 1.00015, 1 }, tol) == 2);
    try std.testing.expect(worstMismatch(&.{ 0, 0 }, &.{ 9e-6, 9e-6 }, tol) != null);
}

// Scatter each output derivative to its receptive field. The same loop covers
// pointwise, depthwise and dense convolution, including stride and padding.
fn convBackward(g: Allocator, c: net.Conv, side: usize, input: []const f32, dy: []const f64, dx: []f64) ![]f64 {
    const dw = try zeros(g, c.weight.len);
    const k = c.kernel;
    const out = (side + 2 * c.pad() - k) / c.stride + 1;
    const cin = c.in_per_group * c.groups;
    for (0..batch) |b| for (0..c.out) |co| {
        const group = co / (c.out / c.groups);
        for (0..out) |y| for (0..out) |x| {
            const d = dy[((b * c.out + co) * out + y) * out + x];
            for (0..c.in_per_group) |ci| for (0..k) |ky| for (0..k) |kx| {
                const iy = (y * c.stride + ky) -% c.pad();
                const ix = (x * c.stride + kx) -% c.pad();
                if (iy >= side or ix >= side) continue;
                const channel = b * cin + group * c.in_per_group + ci;
                const i = (channel * side + iy) * side + ix;
                const w = ((co * c.in_per_group + ci) * k + ky) * k + kx;
                dw[w] += d * input[i];
                dx[i] += d * c.weight[w];
            };
        };
    };
    return dw;
}

// Training skips materializing some BN/ReLU outputs. Reconstruct those from
// the producer's saved pre-activation and coefficients, never from m.grad.
fn activation(g: Allocator, m: *const gpu.Net, id: usize) ![]f32 {
    if (id != 0) if (m.layers[id - 1]) |l| if (l.fused_out) {
        const bn = l.bn.?;
        const z = try download(g, m, l.z);
        const mean = try download(g, m, bn.mean);
        const scale = try download(g, m, bn.bn_scale);
        const plane = z.len / (batch * l.conv.out);
        for (z, 0..) |*v, i| {
            const c = i / plane % l.conv.out;
            const y = (v.* - mean[c]) * scale[c] + l.conv.bn.?.beta[c];
            v.* = if (l.conv.relu) @max(0, y) else y;
        }
        return z;
    };
    return download(g, m, m.out[id]);
}

fn checkBackward(g: Allocator, m: *const gpu.Net, grads: [][]f64) !void {
    var checked: usize = 0;
    var id = m.model.steps.len;
    while (id != 0) : (id -= 1) {
        const dy = grads[id];
        switch (m.model.steps[id - 1]) {
            .add => |pair| for (pair) |src| {
                for (grads[src], dy) |*dx, d| dx.* += d;
            },
            .upsample => |src| {
                const side = size / m.model.scale[src];
                for (dy, 0..) |d, i| {
                    const row = i / (2 * side);
                    grads[src][row / 2 * side + (i % (2 * side)) / 2] += d;
                }
            },
            .conv => |step| {
                const l = m.layers[id - 1].?;
                const c = step.conv;
                const plane = dy.len / (batch * c.out);
                const db = try zeros(g, c.out);
                if (l.bn) |bn| {
                    const z = try download(g, m, l.z);
                    const mean = try download(g, m, bn.mean);
                    const variance = try download(g, m, bn.variance);
                    const scale = try download(g, m, bn.bn_scale);
                    const dg = try zeros(g, c.out);
                    const count: f64 = @floatFromInt(batch * plane);
                    for (0..c.out) |ch| {
                        const inv = 1 / @sqrt(@as(f64, variance[ch]) + net.eps);
                        for (0..batch) |b| for (0..plane) |p| {
                            const i = (b * c.out + ch) * plane + p;
                            const centered = z[i] - mean[ch];
                            if (c.relu and centered * scale[ch] + c.bn.?.beta[ch] <= 0) dy[i] = 0;
                            db[ch] += dy[i];
                            dg[ch] += dy[i] * centered * inv;
                        };
                        for (0..batch) |b| for (0..plane) |p| {
                            const i = (b * c.out + ch) * plane + p;
                            const normalized = (z[i] - mean[ch]) * inv;
                            dy[i] = c.bn.?.gamma[ch] * inv * (dy[i] - (db[ch] + normalized * dg[ch]) / count);
                        };
                    }
                    // With zero beta, scaling before a depthwise conv followed by BN
                    // nearly cancels. The small residual is sensitive to f32 reduction order.
                    const gamma_tol: f64 = if (std.mem.allEqual(f32, c.bn.?.beta, 0)) 3e-3 else relative_tolerance;
                    try checkTensor(bn.gamma.name, dg, try download(g, m, bn.gamma.grad), gamma_tol);
                    try checkTensor(bn.beta.name, db, try download(g, m, bn.beta.grad), relative_tolerance);
                    checked += 2;
                }
                if (l.bias) |bias| {
                    @memset(db, 0);
                    for (dy, 0..) |d, i| db[i / plane % c.out] += d;
                    try checkTensor(bias.name, db, try download(g, m, bias.grad), relative_tolerance);
                    checked += 1;
                }
                const input = try activation(g, m, step.input);
                const dw = try convBackward(g, c, size / m.model.scale[step.input], input, dy, grads[step.input]);
                try checkTensor(l.weight.name, dw, try download(g, m, l.weight.grad), relative_tolerance);
                checked += 1;
            },
        }
    }
    try std.testing.expectEqual(m.params.items.len, checked);
    std.debug.print("Checked {d} parameter gradients on {s}\n", .{ checked, m.dev.deviceName() });
}

test "CUDA SCRFD backward agrees with the CPU reverse pass" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const g = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fs.path.join(g, &.{ try tmp.dir.realPathFileAlloc(io, ".", g), "initial.pth" });
    try ck.save(g, io, path, &.{.{ .key = "state_dict", .value = .{ .dict = try trainer.initialState(g, 5) } }});
    var model = try net.Scrfd.fromCheckpoint(g, try ck.load(g, io, path));
    var dev = try cuda.Device.open(g, gpu.ptx);
    try runCase(g, &dev, model);

    // The initializer uses unit gamma and zero beta. Exercise nontrivial scales
    // and ReLU thresholds, including channels with a negative scale.
    const steps = try g.dupe(@TypeOf(model.steps[0]), model.steps);
    for (steps) |*step| {
        if (step.* != .conv) continue;
        if (step.conv.conv.bn) |*bn| {
            const gamma = try g.alloc(f32, bn.gamma.len);
            const beta = try g.alloc(f32, bn.beta.len);
            for (gamma, beta, 0..) |*a, *b, i| {
                a.* = if (i % 3 == 0) -0.75 else 1.25;
                b.* = if (i % 2 == 0) 0.2 else -0.1;
            }
            bn.gamma = gamma;
            bn.beta = beta;
        }
    }
    model.steps = steps;
    try runCase(g, &dev, model);
}

fn runCase(g: Allocator, dev: *const cuda.Device, model: net.Scrfd) !void {
    var m = try gpu.Net.init(g, dev, model, batch, size);
    var prng: std.Random.DefaultPrng = .init(6);
    const r = prng.random();
    const input = try g.alloc(f32, m.out[0].len);
    for (input) |*x| x.* = r.float(f32) * 2 - 1;
    try dev.upload(f32, m.out[0], input);
    try m.forward(batch, true);

    // A missing first writer must fail even when the CUDA allocator returns zeros.
    const poison = try g.alloc(f32, m.all_val_grad.len);
    @memset(poison, std.math.nan(f32));
    try dev.upload(f32, m.all_val_grad, poison);
    try m.zeroGrads();
    const grads = try g.alloc([]f64, m.grad.len);
    for (grads, m.grad) |*grad, buf| grad.* = try zeros(g, buf.len);
    for (model.heads) |level| for (level) |id| {
        const weights = try g.alloc(f32, m.grad[id].len);
        for (weights, grads[id]) |*w, *d| {
            w.* = r.float(f32) * 2 - 1;
            d.* = w.*;
        }
        try dev.upload(f32, m.grad[id], weights);
    };
    try m.backward(batch);
    try checkBackward(g, &m, grads);
}
