//! How the training kernels split a channel's BatchNorm statistics into partials and merge them,
//! shared by the writers (`bn_partial_stats`, `conv3x3_dw_fwd_stats` and the fused 1x1 forward
//! epilogue, `FwdStats`) and the reader (`bn_stats_finish`) in `scrfd_kernels.zig`, and tested on
//! the CPU below. Run the tests from the repository root: zig test tools/dataset/gpu/bn_stats.zig
//!
//! Partial `p` of a channel covers chunk `p % splits` of image `p / splits`: `chunk` pixels of the
//! image's `hw`, the last chunk short. Each holds the chunk's sum and the squared deviations
//! from the chunk's own mean.

const std = @import("std");

/// Chunks per image plane.
pub inline fn splits(hw: u32, chunk: u32) u32 {
    return (hw + chunk - 1) / chunk;
}

/// The pixels `first..last` of its image that partial `p` covers.
pub inline fn span(p: u32, n_splits: u32, hw: u32, chunk: u32) struct { first: u32, last: u32 } {
    const first = (p % n_splits) * chunk;
    return .{ .first = first, .last = @min(hw, first + chunk) };
}

/// One partial's share of the channel's squared deviations from the overall mean `mu`
/// (Chan et al.): its own, plus `n` times its mean's squared distance from `mu`.
pub inline fn mergeTerm(sum: f32, m2: f32, n: f32, mu: f32) f32 {
    const d = sum / n - mu;
    return m2 + n * d * d;
}

test "partials cover every pixel of every image once, then merge to the two-pass variance" {
    var prng: std.Random.DefaultPrng = .init(7);
    const r = prng.random();
    const images = 3;
    // A short last chunk, an exact fit, and one chunk larger than the plane.
    for ([_][2]u32{ .{ 37, 16 }, .{ 64, 16 }, .{ 5, 128 } }) |shape| {
        const hw = shape[0];
        const chunk = shape[1];
        var x: [images * 64]f32 = undefined;
        for (x[0 .. images * hw]) |*v| v.* = 3 + 2 * r.floatNorm(f32);
        const n_splits = splits(hw, chunk);
        var seen: [images * 64]u8 = @splat(0);
        var sums: [images * 8]f32 = undefined;
        var m2s: [images * 8]f32 = undefined;
        // Each partial as the kernels write it.
        for (0..images * n_splits) |p_| {
            const p: u32 = @intCast(p_);
            const s = span(p, n_splits, hw, chunk);
            const px = x[(p / n_splits) * hw ..][s.first..s.last];
            for (s.first..s.last) |i| seen[(p / n_splits) * hw + i] += 1;
            var sum: f32 = 0;
            for (px) |v| sum += v;
            const mean = sum / @as(f32, @floatFromInt(px.len));
            var m2: f32 = 0;
            for (px) |v| m2 += (v - mean) * (v - mean);
            sums[p] = sum;
            m2s[p] = m2;
        }
        for (seen[0 .. images * hw]) |count| try std.testing.expectEqual(1, count);
        // `bn_stats_finish`'s merge, against a direct two-pass variance in f64.
        const m: f32 = @floatFromInt(images * hw);
        var total: f32 = 0;
        for (sums[0 .. images * n_splits]) |s| total += s;
        const mu = total / m;
        var q: f32 = 0;
        for (0..images * n_splits) |p_| {
            const p: u32 = @intCast(p_);
            const s = span(p, n_splits, hw, chunk);
            q += mergeTerm(sums[p], m2s[p], @floatFromInt(s.last - s.first), mu);
        }
        var mean64: f64 = 0;
        for (x[0 .. images * hw]) |v| mean64 += v;
        mean64 /= m;
        var var64: f64 = 0;
        for (x[0 .. images * hw]) |v| var64 += (v - mean64) * (v - mean64);
        var64 /= m;
        try std.testing.expectApproxEqRel(var64, q / m, 1e-5);
        try std.testing.expectApproxEqRel(mean64, mu, 1e-5);
    }
}
