//! SCRFD's per-anchor loss terms and their hand-derived gradients, shared by the training
//! kernels (`qfl_negative`, `positives_cls`, `positives_box_kps` in `scrfd_kernels.zig`) and the
//! CPU tests below. On the GPU `exp` and `log` go through PTX's ex2/lg2.approx; on the host
//! through std.math, so the tests check the derivations rather than the approximations.
//! Run the tests from the repository root: zig test tools/dataset/gpu/scrfd_loss.zig

const std = @import("std");
const builtin = @import("builtin");
const on_gpu = builtin.cpu.arch == .nvptx64;

pub fn exp(v: f32) f32 {
    if (comptime !on_gpu) return @exp(v);
    return asm ("ex2.approx.ftz.f32 %[r], %[x];"
        : [r] "=f" (-> f32),
        : [x] "f" (v * 1.4426950408889634),
    );
}

pub fn log(v: f32) f32 {
    if (comptime !on_gpu) return @log(v);
    return asm ("lg2.approx.ftz.f32 %[r], %[x];"
        : [r] "=f" (-> f32),
        : [x] "f" (v),
    ) * 0.6931471805599453;
}

pub fn sigmoid(x: f32) f32 {
    return 1 / (1 + exp(-x));
}

/// binary_cross_entropy_with_logits(x, t), the stable form.
pub fn bce(x: f32, t: f32) f32 {
    return @max(x, 0) - x * t + log(1 + exp(-@abs(x)));
}

/// One anchor's Quality Focal Loss term (beta 2), times `weight`, with its gradient with
/// respect to the logit and the sigmoid score.
pub const Qfl = struct { loss: f32, grad: f32, score: f32 };

/// Every anchor first counts as a negative (target score 0): softplus(x) * sigmoid(x)^2.
pub fn qflNegative(logit: f32, weight: f32) Qfl {
    const s = sigmoid(logit);
    const sp = log(1 + exp(-@abs(logit))) + @max(logit, 0); // softplus = BCE(x, 0)
    return .{
        .loss = weight * sp * s * s,
        .grad = weight * (s * s * s + 2 * s * s * (1 - s) * sp),
        .score = s,
    };
}

/// A positive with (detached) target score `t`: BCE(x, t) * (t - sigmoid(x))^2. The negative pass
/// already counted this anchor, so `loss` is the difference that replaces that term, and `grad`
/// replaces the negative's gradient outright.
pub fn qflPositive(logit: f32, t: f32, weight: f32) Qfl {
    const s = sigmoid(logit);
    const loss = bce(logit, t);
    const gap = t - s;
    const grad = weight * ((s - t) * gap * gap - 2 * loss * gap * s * (1 - s));
    const negative = (log(1 + exp(-@abs(logit))) + @max(logit, 0)) * s * s;
    return .{ .loss = weight * (loss * gap * gap - negative), .grad = grad, .score = s };
}

/// bbox_overlaps(is_aligned, eps 1e-6).
pub fn iou(a: [4]f32, b: [4]f32) f32 {
    const ww = @max(@min(a[2], b[2]) - @max(a[0], b[0]), 0);
    const hh = @max(@min(a[3], b[3]) - @max(a[1], b[1]), 0);
    const inter = ww * hh;
    const un = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return inter / @max(un, 1e-6);
}

/// DIoU loss (eps 1e-6) and its gradient with respect to the predicted box corners.
pub fn diou(p: [4]f32, g: [4]f32, grad: *[4]f32) f32 {
    const e: f32 = 1e-6;
    const ow = @min(p[2], g[2]) - @max(p[0], g[0]);
    const oh = @min(p[3], g[3]) - @max(p[1], g[1]);
    const iw = @max(ow, 0);
    const ih = @max(oh, 0);
    const overlap = iw * ih;
    const pw = p[2] - p[0];
    const ph = p[3] - p[1];
    const un = pw * ph + (g[2] - g[0]) * (g[3] - g[1]) - overlap + e;
    const cw = @max(@max(p[2], g[2]) - @min(p[0], g[0]), 0);
    const ch = @max(@max(p[3], g[3]) - @min(p[1], g[1]), 0);
    const c2 = cw * cw + ch * ch + e;
    const dx = (g[0] + g[2]) - (p[0] + p[2]);
    const dy = (g[1] + g[3]) - (p[1] + p[3]);
    const rho2 = dx * dx / 4 + dy * dy / 4;
    // Overlap and enclosure edges move with whichever side binds the max/min.
    const d_ow = [4]f32{ if (ow > 0 and p[0] > g[0]) -1 else 0, 0, if (ow > 0 and p[2] < g[2]) 1 else 0, 0 };
    const d_oh = [4]f32{ 0, if (oh > 0 and p[1] > g[1]) -1 else 0, 0, if (oh > 0 and p[3] < g[3]) 1 else 0 };
    const d_ap = [4]f32{ -ph, -pw, ph, pw };
    const d_cw = [4]f32{ if (p[0] < g[0]) -1 else 0, 0, if (p[2] > g[2]) 1 else 0, 0 };
    const d_ch = [4]f32{ 0, if (p[1] < g[1]) -1 else 0, 0, if (p[3] > g[3]) 1 else 0 };
    const d_rho = [4]f32{ -dx / 2, -dy / 2, -dx / 2, -dy / 2 };
    for (0..4) |k| {
        const d_overlap = d_ow[k] * ih + iw * d_oh[k];
        const d_union = d_ap[k] - d_overlap;
        const d_iou = (d_overlap * un - overlap * d_union) / (un * un);
        const d_c2 = 2 * cw * d_cw[k] + 2 * ch * d_ch[k];
        grad[k] = -d_iou + (d_rho[k] * c2 - rho2 * d_c2) / (c2 * c2);
    }
    return 1 - (overlap / un - rho2 / c2);
}

pub fn smoothL1(diff: f32, beta: f32, grad: *f32) f32 {
    const a = @abs(diff);
    if (a < beta) {
        grad.* = diff / beta;
        return 0.5 * a * a / beta;
    }
    grad.* = if (diff > 0) 1 else -1;
    return a - 0.5 * beta;
}

// Central differences in f32 carry about eps * |f| / h of rounding error; every point sits away
// from the kinks of max, min, abs and smooth-L1's switch, where a one-sided slope is expected.
const h: f32 = 1e-3;

fn expectSlope(analytic: f32, plus: f32, minus: f32) !void {
    const numeric = (plus - minus) / (2 * h);
    if (@abs(analytic - numeric) > 2e-3 + 1e-2 * @abs(numeric)) {
        std.debug.print("analytic {e}, central difference {e}\n", .{ analytic, numeric });
        return error.GradientMismatch;
    }
}

test "QFL gradients match central differences, positives replacing the negative term" {
    for ([_]f32{ -4, -1.5, -0.3, 0.2, 1, 3.5 }) |x| {
        try expectSlope(qflNegative(x, 1).grad, qflNegative(x + h, 1).loss, qflNegative(x - h, 1).loss);
        for ([_]f32{ 0.1, 0.55, 0.9 }) |t| {
            // Both passes see a positive: the negative term, then the difference.
            const total = struct {
                fn f(v: f32, target: f32) f32 {
                    return qflNegative(v, 1).loss + qflPositive(v, target, 1).loss;
                }
            }.f;
            try expectSlope(qflPositive(x, t, 1).grad, total(x + h, t), total(x - h, t));
            const s = sigmoid(x);
            try std.testing.expectApproxEqAbs(bce(x, t) * (t - s) * (t - s), total(x, t), 1e-6);
        }
    }
    // The weight scales loss and gradient alike.
    const weighted = qflPositive(0.7, 0.4, 0.25);
    const plain = qflPositive(0.7, 0.4, 1);
    try std.testing.expectApproxEqAbs(plain.grad * 0.25, weighted.grad, 1e-7);
    try std.testing.expectApproxEqAbs(plain.loss * 0.25, weighted.loss, 1e-7);
}

test "BCE with logits agrees with the textbook form" {
    for ([_]f32{ -3, -0.5, 0.4, 2.5 }) |x| for ([_]f32{ 0, 0.3, 1 }) |t| {
        const s = sigmoid(x);
        try std.testing.expectApproxEqAbs(-(t * @log(s) + (1 - t) * @log(1 - s)), bce(x, t), 1e-5);
    };
}

test "DIoU gradient matches central differences for every corner" {
    const cases = [_][2][4]f32{
        .{ .{ 1, 1, 5, 4 }, .{ 2, 1.5, 6.5, 5 } }, // partial overlap
        .{ .{ 0, 0, 2, 2 }, .{ 3, 2.5, 6, 7 } }, // disjoint: centre distance and enclosure only
        .{ .{ 2, 2, 4, 3.5 }, .{ 1, 1, 6, 5 } }, // prediction inside the target
        .{ .{ 0.5, 0.2, 7, 6 }, .{ 2, 1, 4, 3 } }, // target inside the prediction
    };
    for (cases) |case| {
        var grad: [4]f32 = undefined;
        _ = diou(case[0], case[1], &grad);
        for (0..4) |k| {
            var plus = case[0];
            var minus = case[0];
            plus[k] += h;
            minus[k] -= h;
            var unused: [4]f32 = undefined;
            try expectSlope(grad[k], diou(plus, case[1], &unused), diou(minus, case[1], &unused));
        }
        // The loss is 1 - IoU plus the centre penalty, with the IoU the QFL targets use.
        const c = case[0];
        const g = case[1];
        const cw = @max(c[2], g[2]) - @min(c[0], g[0]);
        const ch = @max(c[3], g[3]) - @min(c[1], g[1]);
        const dx = (g[0] + g[2] - c[0] - c[2]) / 2;
        const dy = (g[1] + g[3] - c[1] - c[3]) / 2;
        const penalty = (dx * dx + dy * dy) / (cw * cw + ch * ch);
        try std.testing.expectApproxEqAbs(1 - iou(c, g) + penalty, diou(c, g, &grad), 1e-5);
    }
    var grad: [4]f32 = undefined;
    try std.testing.expectApproxEqAbs(0, diou(.{ 1, 2, 3, 5 }, .{ 1, 2, 3, 5 }, &grad), 1e-6);
    try std.testing.expectApproxEqAbs(1, iou(.{ 1, 2, 3, 5 }, .{ 1, 2, 3, 5 }), 1e-6);
}

test "smooth L1 gradient matches central differences on both sides of beta" {
    const beta: f32 = 1.0 / 9.0;
    for ([_]f32{ -0.5, -0.05, 0.03, 0.08, 0.4 }) |d| {
        var grad: f32 = undefined;
        var unused: f32 = undefined;
        _ = smoothL1(d, beta, &grad);
        try expectSlope(grad, smoothL1(d + h, beta, &unused), smoothL1(d - h, beta, &unused));
    }
    // Continuous where the quadratic hands over to the line.
    var unused: f32 = undefined;
    try std.testing.expectApproxEqAbs(smoothL1(beta - 1e-6, beta, &unused), smoothL1(beta, beta, &unused), 1e-5);
}
