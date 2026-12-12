//! GPU kernels for training SCRFD, compiled to the committed PTX beside this file:
//!
//!   zig build-obj -target nvptx64-cuda -mcpu=sm_80 -O ReleaseFast tools/dataset/gpu/scrfd_kernels.zig \
//!       -fno-emit-bin -femit-asm=tools/dataset/gpu/scrfd_kernels.ptx
//!
//! Float32 NCHW. Convolutions have specialized paths for 1x1 pointwise (16x16 shared-memory
//! tiled GEMM) and 3x3 depthwise, plus a general fallback for odd kernels/strides/groups.
//! Backward kernels *accumulate* into their input gradients (a feature can feed several layers);
//! the trainer zeroes gradients each step. Reductions use one 256-thread block per channel/weight
//! with shared-memory tree reduction. No libdevice: exp goes through PTX's ex2.approx.

const block_size = 256;
const photometric = @import("photometric.zig");
const tile_dim = 16;
const eps: f32 = 1e-5; // nn.BatchNorm2d's default

inline fn index() u32 {
    return @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
}

inline fn add(p: *f32, v: f32) void {
    _ = @atomicRmw(f32, p, .Add, v, .monotonic);
}

/// A value-gradient write: the first backward step to reach a value stores (value gradients are
/// not zeroed), later ones add.
inline fn put(p: *f32, v: f32, accumulate: u32) void {
    if (accumulate != 0) p.* += v else p.* = v;
}

inline fn barrier() void {
    asm volatile ("bar.sync 0;" ::: .{ .memory = true });
}

inline fn warpReduce(val: f32) f32 {
    return laneSum(.{ 16, 8, 4, 2, 1 }, val);
}

/// Sum over each aligned group of 16 lanes, returned to all of them.
inline fn halfWarpReduce(val: f32) f32 {
    return laneSum(.{ 8, 4, 2, 1 }, val);
}

inline fn laneSum(comptime offsets: anytype, val: f32) f32 {
    var v = val;
    inline for (offsets) |offset| {
        // volatile: a full-warp shuffle must not be sunk into a branch only some lanes take
        v += asm volatile ("shfl.sync.bfly.b32 %[r], %[x], %[o], 31, 0xffffffff;"
            : [r] "=f" (-> f32),
            : [x] "f" (v),
              [o] "n" (offset),
        );
    }
    return v;
}

/// Reduce `val` across a 256-thread block and return the sum uniformly to all threads.
inline fn blockReduce(smem: *addrspace(.shared) [block_size / 32]f32, tid: u32, val: f32) f32 {
    const wsum = warpReduce(val);
    if ((tid & 31) == 0) smem[tid >> 5] = wsum;
    barrier();
    var total: f32 = 0;
    inline for (0..block_size / 32) |w| total += smem[w];
    barrier();
    return total;
}

fn exp(v: f32) f32 {
    return asm ("ex2.approx.ftz.f32 %[r], %[x];"
        : [r] "=f" (-> f32),
        : [x] "f" (v * 1.4426950408889634),
    );
}

fn log(v: f32) f32 {
    return asm ("lg2.approx.ftz.f32 %[r], %[x];"
        : [r] "=f" (-> f32),
        : [x] "f" (v),
    ) * 0.6931471805599453;
}

const Conv = extern struct { n: u32, cin: u32, h: u32, w: u32, cout: u32, oh: u32, ow: u32, k: u32, stride: u32, pad: u32, groups: u32 };

/// Input element `v` of channel `ch`: as stored, or, when `mean` is set, its producer's BatchNorm +
/// ReLU applied on load with `bn_relu`'s exact expression, so that output is never stored in
/// training (as `Norm` does for depthwise consumers; journal:TRAIN-PERF:0036). Callers apply it to
/// in-range elements only: zero padding stays zero.
inline fn normOnLoad(mean: ?[*]const f32, scale: ?[*]const f32, beta: ?[*]const f32, ch: u32, v: f32) f32 {
    const m = mean orelse return v;
    return bnRelu(v, m[ch], scale.?[ch], beta.?[ch]);
}

/// `bn_relu`'s exact expression.
inline fn bnRelu(v: f32, m: f32, s: f32, b: f32) f32 {
    return @max(0, (v - m) * s + b);
}

/// 1x1 stride-1 pad-0 groups-1 pointwise convolution as a 16x16 shared-memory tiled GEMM;
/// `mean`, `scale`, `beta` as in `normOnLoad`.
/// Launch with grid (ceil(hw/16), ceil(cout/16), n), block (16, 16, 1).
export fn conv1x1_fwd(n: u32, cin: u32, cout: u32, hw: u32, x: [*]const f32, wt: [*]const f32, bias: ?[*]const f32, y: [*]f32, mean: ?[*]const f32, scale: ?[*]const f32, beta: ?[*]const f32) callconv(.kernel) void {
    const S = struct {
        var sw: [tile_dim][tile_dim]f32 addrspace(.shared) = undefined;
        var sx: [tile_dim][tile_dim]f32 addrspace(.shared) = undefined;
    };
    const tx = @workItemId(0);
    const ty = @workItemId(1);
    const p = @workGroupId(0) * tile_dim + tx;
    const co = @workGroupId(1) * tile_dim + ty;
    const b = @workGroupId(2);
    if (b >= n) return;
    var sum: f32 = 0;
    var t: u32 = 0;
    while (t < cin) : (t += tile_dim) {
        S.sw[ty][tx] = if (co < cout and t + tx < cin) wt[co * cin + t + tx] else 0;
        S.sx[ty][tx] = if (t + ty < cin and p < hw) normOnLoad(mean, scale, beta, t + ty, x[(b * cin + t + ty) * hw + p]) else 0;
        barrier();
        inline for (0..tile_dim) |k| {
            sum += S.sw[ty][k] * S.sx[k][tx];
        }
        barrier();
    }
    if (co < cout and p < hw) {
        y[(b * cout + co) * hw + p] = sum + (if (bias) |bs| bs[co] else 0);
    }
}

/// `conv1x1_fwd` that also writes its output's BatchNorm statistics (`FwdStats`), each block
/// covering gemm_n pixels as 16-pixel tiles: grid (ceil(hw / gemm_n), ceil(cout / 16), n),
/// `parts` = n * ceil(hw / gemm_n).
export fn conv1x1_fwd_stats(n: u32, cin: u32, cout: u32, hw: u32, x: [*]const f32, wt: [*]const f32, bias: ?[*]const f32, y: [*]f32, mean: ?[*]const f32, scale: ?[*]const f32, beta: ?[*]const f32, partial_sum: [*]f32, partial_m2: [*]f32, parts: u32) callconv(.kernel) void {
    const stats_tiles = gemm_n / tile_dim;
    const S = struct {
        var sw: [tile_dim][tile_dim]f32 addrspace(.shared) = undefined;
        var sx: [tile_dim][tile_dim]f32 addrspace(.shared) = undefined;
    };
    const tx = @workItemId(0);
    const ty = @workItemId(1);
    const co = @workGroupId(1) * tile_dim + ty;
    const b = @workGroupId(2);
    if (b >= n) return;
    const p0 = @workGroupId(0) * gemm_n;
    const add_bias = if (co < cout) (if (bias) |bs| bs[co] else 0) else 0;
    const plane = y + (b * cout + @min(co, cout - 1)) * hw;
    var total: f32 = 0;
    var q: u32 = 0;
    while (q < stats_tiles) : (q += 1) {
        const p = p0 + q * tile_dim + tx;
        var sum: f32 = 0;
        var t: u32 = 0;
        while (t < cin) : (t += tile_dim) {
            S.sw[ty][tx] = if (co < cout and t + tx < cin) wt[co * cin + t + tx] else 0;
            S.sx[ty][tx] = if (t + ty < cin and p < hw) normOnLoad(mean, scale, beta, t + ty, x[(b * cin + t + ty) * hw + p]) else 0;
            barrier();
            inline for (0..tile_dim) |k| {
                sum += S.sw[ty][k] * S.sx[k][tx];
            }
            barrier();
        }
        if (co < cout and p < hw) {
            plane[p] = sum + add_bias;
            total += sum + add_bias;
        }
    }
    // Channel co's 16 threads (tx) are one aligned half-warp, and every lane gets here.
    total = halfWarpReduce(total);
    const mu = total / @as(f32, @floatFromInt(@min(hw - p0, gemm_n)));
    var m2: f32 = 0;
    q = 0;
    while (q < stats_tiles) : (q += 1) {
        const p = p0 + q * tile_dim + tx;
        if (co < cout and p < hw) {
            const d = plane[p] - mu; // this thread's own store
            m2 += d * d;
        }
    }
    const st: FwdStats = .{ .partial_sum = partial_sum, .partial_m2 = partial_m2, .at = b * ((hw + gemm_n - 1) / gemm_n) + @workGroupId(0), .parts = parts };
    st.write(co, co < cout and tx == 0, total, halfWarpReduce(m2));
}

/// 1x1 stride-1 pad-0 groups-1 backward data: dx += W^T * dy, 16x16 shared-memory tiled GEMM.
/// Launch with grid (ceil(hw/16), ceil(cin/16), n), block (16, 16, 1).
export fn conv1x1_bwd_data(n: u32, cin: u32, cout: u32, hw: u32, dy: [*]const f32, wt: [*]const f32, dx: [*]f32, accumulate: u32) callconv(.kernel) void {
    const S = struct {
        var sw: [tile_dim][tile_dim]f32 addrspace(.shared) = undefined;
        var sy: [tile_dim][tile_dim]f32 addrspace(.shared) = undefined;
    };
    const tx = @workItemId(0);
    const ty = @workItemId(1);
    const p = @workGroupId(0) * tile_dim + tx;
    const ci_base = @workGroupId(1) * tile_dim;
    const ci = ci_base + ty;
    const b = @workGroupId(2);
    if (b >= n) return;
    var sum: f32 = 0;
    var t: u32 = 0;
    while (t < cout) : (t += tile_dim) {
        const w_co = t + ty;
        const w_ci = ci_base + tx;
        S.sw[ty][tx] = if (w_co < cout and w_ci < cin) wt[w_co * cin + w_ci] else 0;
        S.sy[ty][tx] = if (w_co < cout and p < hw) dy[(b * cout + w_co) * hw + p] else 0;
        barrier();
        inline for (0..tile_dim) |k| {
            sum += S.sw[k][ty] * S.sy[k][tx];
        }
        barrier();
    }
    if (ci < cin and p < hw) {
        put(&dx[(b * cin + ci) * hw + p], sum, accumulate);
    }
}

/// `conv1x1_bwd_data` (overwriting dx) that also writes its producer's `bn_bwd_partial` sums
/// (`BnSums`), each block covering gemm_n pixels as `stats_tiles` 16-pixel tiles: grid
/// (ceil(hw / gemm_n), ceil(cin / 16), n), `parts` = n * ceil(hw / gemm_n).
export fn conv1x1_bwd_data_stats(n: u32, cin: u32, cout: u32, hw: u32, dy: [*]const f32, wt: [*]const f32, dx: [*]f32, z: [*]const f32, mean: [*]const f32, variance: [*]const f32, bn_scale: [*]const f32, beta: [*]const f32, partial_b: [*]f32, partial_g: [*]f32, parts: u32) callconv(.kernel) void {
    const stats_tiles = gemm_n / tile_dim;
    const S = struct {
        var sw: [tile_dim][tile_dim]f32 addrspace(.shared) = undefined;
        var sy: [tile_dim][tile_dim]f32 addrspace(.shared) = undefined;
    };
    const tx = @workItemId(0);
    const ty = @workItemId(1);
    const ci_base = @workGroupId(1) * tile_dim;
    const ci = ci_base + ty;
    const b = @workGroupId(2);
    if (b >= n) return;
    const bn: BnSums = .{ .z = z + b * cin * hw, .mean = mean, .variance = variance, .bn_scale = bn_scale, .beta = beta, .partial_b = partial_b, .partial_g = partial_g, .at = b * ((hw + gemm_n - 1) / gemm_n) + @workGroupId(0), .parts = parts };
    const ch = bn.channel(@min(ci, cin - 1)); // in range: the result is unused past cin
    var sb: f32 = 0;
    var sg: f32 = 0;
    var q: u32 = 0;
    while (q < stats_tiles) : (q += 1) {
        const p = (@workGroupId(0) * stats_tiles + q) * tile_dim + tx;
        const zv = if (ci < cin and p < hw) bn.z[ci * hw + p] else 0; // before the dx store
        var sum: f32 = 0;
        var t: u32 = 0;
        while (t < cout) : (t += tile_dim) {
            const w_co = t + ty;
            const w_ci = ci_base + tx;
            S.sw[ty][tx] = if (w_co < cout and w_ci < cin) wt[w_co * cin + w_ci] else 0;
            S.sy[ty][tx] = if (w_co < cout and p < hw) dy[(b * cout + w_co) * hw + p] else 0;
            barrier();
            inline for (0..tile_dim) |k| {
                sum += S.sw[k][ty] * S.sy[k][tx];
            }
            barrier();
        }
        if (ci < cin and p < hw) {
            dx[(b * cin + ci) * hw + p] = sum;
            BnSums.add(ch, &sb, &sg, zv, sum);
        }
    }
    // Channel ci's 16 threads (tx) are one aligned half-warp, and every lane gets here.
    bn.write(ci, ci < cin and tx == 0, halfWarpReduce(sb), halfWarpReduce(sg));
}

/// 1x1 stride-1 pad-0 groups-1 backward weight: dw += dy * x^T, summed over every image and
/// pixel, as a 16x16 shared-memory tiled GEMM. The output is only cout x cin while the sum runs
/// over n * hw, so each block takes one image's `chunk` pixels and atomically adds its partial
/// sums (summation order therefore varies run to run, as in `conv_bwd_weight`'s banded path).
/// Tiles are 64 pixels wide, the next one fetched into registers while this one is summed:
/// with 16-pixel tiles and no prefetch the kernel waited on loads and barriers (journal:TRAIN-PERF:0031).
/// Launch with grid (ceil(cin/16), ceil(cout/16), n * ceil(hw/chunk)), block (16, 16, 1);
/// `chunk` must be a multiple of 64.
export fn conv1x1_bwd_weight(n: u32, cin: u32, cout: u32, hw: u32, chunk: u32, x: [*]const f32, dy: [*]const f32, dw: [*]f32, mean: ?[*]const f32, scale: ?[*]const f32, beta: ?[*]const f32) callconv(.kernel) void {
    bwdWeight16(null, n, cin, cout, hw, chunk, x, dy, dw, mean, scale, beta);
}

/// `conv1x1_bwd_weight` with `bn_bwd_dx` as in `conv1x1_bwd_weight_tiled_bn`, for cin <= 16.
export fn conv1x1_bwd_weight_bn(n: u32, cin: u32, cout: u32, hw: u32, chunk: u32, x: [*]const f32, dy: [*]const f32, dw: [*]f32, mean: ?[*]const f32, scale: ?[*]const f32, beta: ?[*]const f32, bn_m: f32, z: [*]const f32, bn_mean: [*]const f32, variance: [*]const f32, bn_scale: [*]const f32, bn_beta: [*]const f32, gamma: [*]const f32, dgamma: [*]const f32, dbeta: [*]const f32, g: [*]f32) callconv(.kernel) void {
    bwdWeight16(.{ .m = bn_m, .z = z, .mean = bn_mean, .variance = variance, .bn_scale = bn_scale, .beta = bn_beta, .gamma = gamma, .dgamma = dgamma, .dbeta = dbeta, .g = g }, n, cin, cout, hw, chunk, x, dy, dw, mean, scale, beta);
}

inline fn bwdWeight16(bn: ?BnDx, n: u32, cin: u32, cout: u32, hw: u32, chunk: u32, x: [*]const f32, dy: [*]const f32, dw: [*]f32, mean: ?[*]const f32, scale: ?[*]const f32, beta: ?[*]const f32) void {
    const bw_k = 64;
    const loads = tile_dim * bw_k / (tile_dim * tile_dim);
    const S = struct {
        // Padded: rows 64 words apart would put a warp's two rows (or columns) in one bank.
        var sy: [tile_dim][bw_k + 1]f32 addrspace(.shared) = undefined;
        var sx: [tile_dim][bw_k + 1]f32 addrspace(.shared) = undefined;
        var bc: [8][tile_dim]f32 addrspace(.shared) = undefined;
    };
    const tx = @workItemId(0);
    const ty = @workItemId(1);
    const tid = ty * tile_dim + tx;
    const ci_base = @workGroupId(0) * tile_dim;
    const co_base = @workGroupId(1) * tile_dim;
    const splits = (hw + chunk - 1) / chunk;
    const b = @workGroupId(2) / splits;
    if (b >= n) return;
    const first = (@workGroupId(2) % splits) * chunk;
    const last = @min(hw, first + chunk);
    const Load = struct {
        // Element i of a 16 x 64 tile: a warp reads 32 consecutive pixels of one channel.
        inline fn at(src: [*]const f32, base: u32, total: u32, img: u32, pixels: u32, t: u32, end: u32, i: u32, nm: ?[*]const f32, ns: ?[*]const f32, nb: ?[*]const f32) f32 {
            const c = base + i / bw_k;
            const p = t + i % bw_k;
            return if (c < total and p < end) normOnLoad(nm, ns, nb, c, src[(img * total + c) * pixels + p]) else 0;
        }
    };
    var ry: [loads]f32 = undefined;
    var rx: [loads]f32 = undefined;
    var rz: [loads]f32 = undefined; // with `bn`: dy's raw BatchNorm input
    if (bn) |s| {
        if (tid < tile_dim) s.stage(&S.bc, tid, co_base + tid, cout);
        barrier();
    }
    inline for (0..loads) |r| {
        ry[r] = Load.at(dy, co_base, cout, b, hw, first, last, tid + 256 * @as(u32, r), null, null, null);
        rx[r] = Load.at(x, ci_base, cin, b, hw, first, last, tid + 256 * @as(u32, r), mean, scale, beta);
        if (bn) |s| rz[r] = Load.at(s.z, co_base, cout, b, hw, first, last, tid + 256 * @as(u32, r), null, null, null);
    }
    var sum: f32 = 0;
    var t = first;
    while (t < last) : (t += bw_k) {
        inline for (0..loads) |r| {
            const i = tid + 256 * @as(u32, r);
            S.sy[i / bw_k][i % bw_k] = if (bn) |s| s.tileValue(&S.bc, i / bw_k, co_base + i / bw_k, cout, t + i % bw_k, last, b, hw, rz[r], ry[r]) else ry[r];
            S.sx[i / bw_k][i % bw_k] = rx[r];
        }
        barrier();
        if (t + bw_k < last) {
            inline for (0..loads) |r| {
                ry[r] = Load.at(dy, co_base, cout, b, hw, t + bw_k, last, tid + 256 * @as(u32, r), null, null, null);
                rx[r] = Load.at(x, ci_base, cin, b, hw, t + bw_k, last, tid + 256 * @as(u32, r), mean, scale, beta);
                if (bn) |s| rz[r] = Load.at(s.z, co_base, cout, b, hw, t + bw_k, last, tid + 256 * @as(u32, r), null, null, null);
            }
        }
        inline for (0..bw_k) |k| {
            sum += S.sy[ty][k] * S.sx[tx][k];
        }
        barrier();
    }
    const co = co_base + ty;
    const ci = ci_base + tx;
    if (co < cout and ci < cin) add(&dw[co * cin + ci], sum);
}

// Register-tiled GEMM for the wide 1x1 layers (cin and cout >= 48), which the 16x16 kernels
// above cap at ~7 TFLOPS (one output per thread, two shared loads per FMA:
// journal:TRAIN-PERF:0009). 256 threads; each sums a 4 x 8 block of outputs in the same
// k order as the 16x16 kernels.
pub const gemm_m = 64;
pub const gemm_n = 128;
const gemm_k = 16;
const reg_m = 4;
const reg_n = 8;

/// C (m_total x n_total, row-major) = or += A * B for one block's gemm_m x gemm_n tile, where
/// B is k_total x n_total row-major and A is m_total x k_total row-major, or stored transposed
/// (A[m][k] at a[k * m_total + m]) with `trans_a`.
inline fn gemmTile(comptime trans_a: bool, comptime accumulate: bool, m_total: u32, k_total: u32, n_total: u32, a: [*]const f32, bm: [*]const f32, c: [*]f32, bias: ?[*]const f32, mean: ?[*]const f32, scale: ?[*]const f32, beta: ?[*]const f32, as: *addrspace(.shared) [gemm_k][gemm_m + 1]f32, bs: *addrspace(.shared) [gemm_k][gemm_n]f32, nc: *addrspace(.shared) [3][gemm_k]f32, bn: ?BnSums, st: ?FwdStats) void {
    const tid = @workItemId(0);
    const tm = tid / 16;
    const tn = tid % 16;
    const m0 = @workGroupId(1) * gemm_m;
    const n0 = @workGroupId(0) * gemm_n;
    const a_loads = gemm_m * gemm_k / block_size;
    const b_loads = gemm_k * gemm_n / block_size;
    // Load along whichever axis is contiguous in memory.
    const Load = struct {
        inline fn fromA(t: u32, i: usize, mt: u32, kt: u32, m_0: u32, src: [*]const f32) f32 {
            const mm = if (trans_a) i % gemm_m else i / gemm_k;
            const kk = if (trans_a) i / gemm_m else i % gemm_k;
            const m = m_0 + mm;
            const k = t + kk;
            return if (m < mt and k < kt) (if (trans_a) src[k * mt + m] else src[m * kt + k]) else 0;
        }
        inline fn fromB(t: u32, i: usize, nt: u32, kt: u32, n_0: u32, src: [*]const f32) f32 {
            const nn = i % gemm_n;
            const kk = i / gemm_n;
            return if (n_0 + nn < nt and t + kk < kt) src[(t + kk) * nt + n_0 + nn] else 0;
        }
        /// BatchNorm coefficient `kk` of tile `t` from `p`, 0 past `kt`: the raw zero loaded
        /// there then stays zero, and columns past `nt` are never written.
        inline fn coef(t: u32, kk: u32, kt: u32, p: [*]const f32) f32 {
            return if (t + kk < kt) p[t + kk] else 0;
        }
    };
    // The next tile is fetched into registers before computing on this one, hiding its latency.
    var ra: [a_loads]f32 = undefined;
    var rb: [b_loads]f32 = undefined;
    // B's BatchNorm coefficients (`normOnLoad`) are applied as B is stored, from `nc`: thread
    // q < 3 * gemm_k fetches the next tile's coefficient q % gemm_k of mean, scale or beta with
    // the prefetch and stores it after the FMAs. In registers they cost occupancy (0036).
    const nq = tid < 3 * gemm_k;
    const nsrc: [*]const f32 = if (mean == null) undefined else switch (tid / gemm_k) {
        0 => mean.?,
        1 => scale.?,
        else => beta.?,
    };
    var rc: f32 = 0;
    inline for (0..a_loads) |r| ra[r] = Load.fromA(0, tid + block_size * r, m_total, k_total, m0, a);
    inline for (0..b_loads) |r| rb[r] = Load.fromB(0, tid + block_size * r, n_total, k_total, n0, bm);
    if (mean != null) {
        if (nq) nc[tid / gemm_k][tid % gemm_k] = Load.coef(0, tid % gemm_k, k_total, nsrc);
        barrier();
    }
    var sum: [reg_m][reg_n]f32 = @splat(@splat(0));
    const live_rows = m0 + (tid / 32) * 8 < m_total;
    var t: u32 = 0;
    while (t < k_total) : (t += gemm_k) {
        inline for (0..a_loads) |r| {
            const i = tid + block_size * r;
            as[if (trans_a) i / gemm_m else i % gemm_k][if (trans_a) i % gemm_m else i / gemm_k] = ra[r];
        }
        inline for (0..b_loads) |r| {
            const i = tid + block_size * r;
            bs[i / gemm_n][i % gemm_n] = if (mean != null) bnRelu(rb[r], nc[0][i / gemm_n], nc[1][i / gemm_n], nc[2][i / gemm_n]) else rb[r];
        }
        barrier();
        if (t + gemm_k < k_total) {
            inline for (0..a_loads) |r| ra[r] = Load.fromA(t + gemm_k, tid + block_size * r, m_total, k_total, m0, a);
            inline for (0..b_loads) |r| rb[r] = Load.fromB(t + gemm_k, tid + block_size * r, n_total, k_total, n0, bm);
            if (mean != null and nq) rc = Load.coef(t + gemm_k, tid % gemm_k, k_total, nsrc);
        }
        // Skip rows past the matrix edge: the test is warp-uniform (a warp holds rows 8w..8w+7),
        // and a wide layer's last tile is often mostly edge.
        if (live_rows) {
            inline for (0..gemm_k) |kk| {
                var av: [reg_m]f32 = undefined;
                var bv: [reg_n]f32 = undefined;
                inline for (0..reg_m) |i| av[i] = as[kk][tm * reg_m + i];
                // Columns strided by 16 so a half-warp reads 16 consecutive words.
                inline for (0..reg_n) |j| bv[j] = bs[kk][tn + 16 * j];
                inline for (0..reg_m) |i| inline for (0..reg_n) |j| {
                    sum[i][j] += av[i] * bv[j];
                };
            }
        }
        // Every read of this tile's `nc` was before the first barrier.
        if (mean != null and nq and t + gemm_k < k_total) nc[tid / gemm_k][tid % gemm_k] = rc;
        barrier();
    }
    // z is loaded before any dx store: after one, the compiler could not issue it early.
    var zv: [reg_m][reg_n]f32 = undefined;
    if (bn) |s| inline for (0..reg_m) |i| {
        const m = m0 + tm * reg_m + i;
        inline for (0..reg_n) |j| {
            const n = n0 + tn + 16 * j;
            zv[i][j] = if (m < m_total and n < n_total) s.z[m * n_total + n] else 0;
        }
    };
    inline for (0..reg_m) |i| {
        const m = m0 + tm * reg_m + i;
        var sb: f32 = 0;
        var sg: f32 = 0;
        if (m < m_total) {
            const add_bias = if (bias) |bs_| bs_[m] else 0;
            const ch = if (bn) |s| s.channel(@intCast(m)) else undefined;
            inline for (0..reg_n) |j| {
                const n = n0 + tn + 16 * j;
                if (n < n_total) {
                    if (accumulate) c[m * n_total + n] += sum[i][j] else c[m * n_total + n] = sum[i][j] + add_bias;
                    if (bn != null) BnSums.add(ch, &sb, &sg, zv[i][j], sum[i][j]);
                }
            }
        }
        // Row m's 16 threads are one aligned half-warp, and every lane gets here.
        if (bn) |s| s.write(@intCast(m), m < m_total and tn == 0, halfWarpReduce(sb), halfWarpReduce(sg));
        if (st) |q| {
            const add_bias = if (m < m_total) (if (bias) |bs_| bs_[m] else 0) else 0;
            var v: [reg_n]f32 = undefined;
            var total: f32 = 0;
            inline for (0..reg_n) |j| {
                v[j] = sum[i][j] + add_bias; // as stored above
                if (m < m_total and n0 + tn + 16 * j < n_total) total += v[j];
            }
            total = halfWarpReduce(total);
            const mu = total / @as(f32, @floatFromInt(@min(n_total - n0, gemm_n)));
            var m2: f32 = 0;
            inline for (0..reg_n) |j| {
                if (m < m_total and n0 + tn + 16 * j < n_total) {
                    const d = v[j] - mu;
                    m2 += d * d;
                }
            }
            q.write(@intCast(m), m < m_total and tn == 0, total, halfWarpReduce(m2));
        }
    }
}

/// `bn_partial_stats`' sum and squared deviations from the chunk's own mean, taken in a forward
/// kernel's epilogue from the values it stores: per channel, one partial per block (`at` of
/// `parts`), each covering `gemm_n` pixels of one image, so `bn_stats_finish` takes chunk gemm_n
/// (journal:TRAIN-PERF:0047).
const FwdStats = struct {
    partial_sum: [*]f32,
    partial_m2: [*]f32,
    at: u32,
    parts: u32,

    inline fn write(q: FwdStats, ch: u32, owner: bool, total: f32, m2: f32) void {
        if (owner) {
            q.partial_sum[ch * q.parts + q.at] = total;
            q.partial_m2[ch * q.parts + q.at] = m2;
        }
    }
};

/// `bn_bwd_partial`'s sums, taken in a data-gradient kernel's epilogue from the gradient `v` it
/// writes for its producer's output, whose raw values are `z`: per channel, one partial per
/// block (`at` of `parts`), each covering `gemm_n` pixels of one image (journal:TRAIN-PERF:0042).
const BnSums = struct {
    z: [*]const f32,
    mean: [*]const f32,
    variance: [*]const f32,
    bn_scale: [*]const f32,
    beta: [*]const f32,
    partial_b: [*]f32,
    partial_g: [*]f32,
    at: u32,
    parts: u32,

    /// Channel `ch`'s constants, loaded once: the compiler cannot move loads past the dx stores.
    inline fn channel(s: BnSums, ch: u32) Channel {
        return .{ .invstd = 1 / @sqrt(s.variance[ch] + eps), .mu = s.mean[ch], .scale = s.bn_scale[ch], .beta = s.beta[ch] };
    }

    const Channel = struct { invstd: f32, mu: f32, scale: f32, beta: f32 };

    /// An element of channel `k` with raw value `x`, with `bn_bwd_partial`'s expressions.
    inline fn add(k: Channel, sb: *f32, sg: *f32, x: f32, v: f32) void {
        const xc = x - k.mu;
        const dz = if (xc * k.scale + k.beta > 0) v else 0;
        sb.* += dz;
        sg.* += dz * xc * k.invstd;
    }

    inline fn write(s: BnSums, ch: u32, owner: bool, sb: f32, sg: f32) void {
        if (owner) {
            s.partial_b[ch * s.parts + s.at] = sb;
            s.partial_g[ch * s.parts + s.at] = sg;
        }
    }
};

/// `conv1x1_fwd` for wide layers. Grid (ceil(hw/gemm_n), ceil(cout/gemm_m), n), block 256.
export fn conv1x1_fwd_tiled(n: u32, cin: u32, cout: u32, hw: u32, x: [*]const f32, wt: [*]const f32, bias: ?[*]const f32, y: [*]f32, mean: ?[*]const f32, scale: ?[*]const f32, beta: ?[*]const f32) callconv(.kernel) void {
    const S = struct {
        var as: [gemm_k][gemm_m + 1]f32 addrspace(.shared) = undefined;
        var bs: [gemm_k][gemm_n]f32 addrspace(.shared) = undefined;
        var nc: [3][gemm_k]f32 addrspace(.shared) = undefined;
    };
    const b = @workGroupId(2);
    if (b >= n) return;
    gemmTile(false, false, cout, cin, hw, wt, x + b * cin * hw, y + b * cout * hw, bias, mean, scale, beta, &S.as, &S.bs, &S.nc, null, null);
}

/// `conv1x1_fwd_tiled` that also writes its output's BatchNorm statistics (`FwdStats`), so
/// `bn_partial_stats` need not read it again: `parts` = n * ceil(hw / gemm_n).
export fn conv1x1_fwd_tiled_stats(n: u32, cin: u32, cout: u32, hw: u32, x: [*]const f32, wt: [*]const f32, bias: ?[*]const f32, y: [*]f32, mean: ?[*]const f32, scale: ?[*]const f32, beta: ?[*]const f32, partial_sum: [*]f32, partial_m2: [*]f32, parts: u32) callconv(.kernel) void {
    const S = struct {
        var as: [gemm_k][gemm_m + 1]f32 addrspace(.shared) = undefined;
        var bs: [gemm_k][gemm_n]f32 addrspace(.shared) = undefined;
        var nc: [3][gemm_k]f32 addrspace(.shared) = undefined;
    };
    @setEvalBranchQuota(4000); // gemmTile's epilogue sums
    const b = @workGroupId(2);
    if (b >= n) return;
    const st: FwdStats = .{ .partial_sum = partial_sum, .partial_m2 = partial_m2, .at = b * ((hw + gemm_n - 1) / gemm_n) + @workGroupId(0), .parts = parts };
    gemmTile(false, false, cout, cin, hw, wt, x + b * cin * hw, y + b * cout * hw, bias, mean, scale, beta, &S.as, &S.bs, &S.nc, null, st);
}

/// `conv1x1_bwd_data` for wide layers: dx += W^T * dy. Grid (ceil(hw/gemm_n), ceil(cin/gemm_m),
/// n), block 256.
export fn conv1x1_bwd_data_tiled(n: u32, cin: u32, cout: u32, hw: u32, dy: [*]const f32, wt: [*]const f32, dx: [*]f32, accumulate: u32) callconv(.kernel) void {
    const S = struct {
        var as: [gemm_k][gemm_m + 1]f32 addrspace(.shared) = undefined;
        var bs: [gemm_k][gemm_n]f32 addrspace(.shared) = undefined;
        var nc: [3][gemm_k]f32 addrspace(.shared) = undefined; // unused: no BatchNorm on dy
    };
    @setEvalBranchQuota(4000); // gemmTile is inlined twice
    const b = @workGroupId(2);
    if (b >= n) return;
    if (accumulate != 0) {
        gemmTile(true, true, cin, cout, hw, wt, dy + b * cout * hw, dx + b * cin * hw, null, null, null, null, &S.as, &S.bs, &S.nc, null, null);
    } else {
        gemmTile(true, false, cin, cout, hw, wt, dy + b * cout * hw, dx + b * cin * hw, null, null, null, null, &S.as, &S.bs, &S.nc, null, null);
    }
}

/// `conv1x1_bwd_data_tiled` (overwriting dx) that also writes its producer's `bn_bwd_partial`
/// sums (`BnSums`): `parts` = n * ceil(hw / gemm_n), `z` etc. the producer's.
export fn conv1x1_bwd_data_tiled_stats(n: u32, cin: u32, cout: u32, hw: u32, dy: [*]const f32, wt: [*]const f32, dx: [*]f32, z: [*]const f32, mean: [*]const f32, variance: [*]const f32, bn_scale: [*]const f32, beta: [*]const f32, partial_b: [*]f32, partial_g: [*]f32, parts: u32) callconv(.kernel) void {
    const S = struct {
        var as: [gemm_k][gemm_m + 1]f32 addrspace(.shared) = undefined;
        var bs: [gemm_k][gemm_n]f32 addrspace(.shared) = undefined;
        var nc: [3][gemm_k]f32 addrspace(.shared) = undefined; // unused: no BatchNorm on dy
    };
    @setEvalBranchQuota(4000); // gemmTile's epilogue sums
    const b = @workGroupId(2);
    if (b >= n) return;
    const bn: BnSums = .{ .z = z + b * cin * hw, .mean = mean, .variance = variance, .bn_scale = bn_scale, .beta = beta, .partial_b = partial_b, .partial_g = partial_g, .at = b * ((hw + gemm_n - 1) / gemm_n) + @workGroupId(0), .parts = parts };
    gemmTile(true, false, cin, cout, hw, wt, dy + b * cout * hw, dx + b * cin * hw, null, null, null, null, &S.as, &S.bs, &S.nc, bn, null);
}

/// `conv1x1_bwd_weight` for wide layers, each thread summing a 4 x 4 block of dw over one
/// image's `chunk` pixels, then adding it atomically. Grid (ceil(cin/64), ceil(cout/64),
/// n * ceil(hw/chunk)), block 256; `chunk` a multiple of 16.
export fn conv1x1_bwd_weight_tiled(n: u32, cin: u32, cout: u32, hw: u32, chunk: u32, x: [*]const f32, dy: [*]const f32, dw: [*]f32, mean: ?[*]const f32, scale: ?[*]const f32, beta: ?[*]const f32) callconv(.kernel) void {
    bwdWeightTiled(null, n, cin, cout, hw, chunk, x, dy, dw, mean, scale, beta);
}

/// `conv1x1_bwd_weight_tiled` computing its output gradients from `dy` with `bn_bwd_dx` (`BnDx`)
/// as it stores them, and writing them to `g`; with cin <= 64 each is visited once, replacing
/// `bn_bwd_dx` (journal:TRAIN-PERF:0044).
export fn conv1x1_bwd_weight_tiled_bn(n: u32, cin: u32, cout: u32, hw: u32, chunk: u32, x: [*]const f32, dy: [*]const f32, dw: [*]f32, mean: ?[*]const f32, scale: ?[*]const f32, beta: ?[*]const f32, bn_m: f32, z: [*]const f32, bn_mean: [*]const f32, variance: [*]const f32, bn_scale: [*]const f32, bn_beta: [*]const f32, gamma: [*]const f32, dgamma: [*]const f32, dbeta: [*]const f32, g: [*]f32) callconv(.kernel) void {
    bwdWeightTiled(.{ .m = bn_m, .z = z, .mean = bn_mean, .variance = variance, .bn_scale = bn_scale, .beta = bn_beta, .gamma = gamma, .dgamma = dgamma, .dbeta = dbeta, .g = g }, n, cin, cout, hw, chunk, x, dy, dw, mean, scale, beta);
}

inline fn bwdWeightTiled(bn: ?BnDx, n: u32, cin: u32, cout: u32, hw: u32, chunk: u32, x: [*]const f32, dy: [*]const f32, dw: [*]f32, mean: ?[*]const f32, scale: ?[*]const f32, beta: ?[*]const f32) void {
    const bw_t = 32; // pixels per tile: 16 left the 40-channel layer at half DRAM bandwidth (0032)
    const S = struct {
        var sy: [bw_t][64 + 1]f32 addrspace(.shared) = undefined;
        var sx: [bw_t][64 + 1]f32 addrspace(.shared) = undefined;
        var nc: [3][64]f32 addrspace(.shared) = undefined;
        var bc: [8][64]f32 addrspace(.shared) = undefined;
    };
    const tid = @workItemId(0);
    const tm = tid / 16;
    const tn = tid % 16;
    const ci0 = @workGroupId(0) * 64;
    const co0 = @workGroupId(1) * 64;
    const splits = (hw + chunk - 1) / chunk;
    const b = @workGroupId(2) / splits;
    if (b >= n) return;
    const first = (@workGroupId(2) % splits) * chunk;
    const last = @min(hw, first + chunk);
    const loads = 64 * bw_t / block_size;
    var ry: [loads]f32 = undefined;
    var rx: [loads]f32 = undefined;
    var rz: [loads]f32 = undefined; // with `bn`: dy's raw BatchNorm input
    if (bn) |s| {
        if (tid < 64) s.stage(&S.bc, tid, co0 + tid, cout);
        if (mean == null) barrier();
    }
    // x's BatchNorm coefficients (`normOnLoad`) for the block's 64 channels, staged in shared
    // memory once and applied as x is stored; in registers they cost occupancy (journal:
    // TRAIN-PERF:0036). Pixels past `last` then hold a nonzero value, but their dy is zero;
    // channels past cin get 0 and are never written.
    if (mean) |nm| {
        if (tid < 3 * 64) {
            const ci = ci0 + tid % 64;
            const src = switch (tid / 64) {
                0 => nm,
                1 => scale.?,
                else => beta.?,
            };
            S.nc[tid / 64][tid % 64] = if (ci < cin) src[ci] else 0;
        }
        barrier();
    }
    // Prefetch the next 16 pixels into registers while this tile computes.
    inline for (0..loads) |r| {
        const i = tid + block_size * r;
        const p = first + i % bw_t;
        ry[r] = if (co0 + i / bw_t < cout and p < last) dy[(b * cout + co0 + i / bw_t) * hw + p] else 0;
        rx[r] = if (ci0 + i / bw_t < cin and p < last) x[(b * cin + ci0 + i / bw_t) * hw + p] else 0;
        if (bn) |s| rz[r] = if (co0 + i / bw_t < cout and p < last) s.z[(b * cout + co0 + i / bw_t) * hw + p] else 0;
    }
    var sum: [4][4]f32 = @splat(@splat(0));
    const live_rows = co0 + (tid / 32) * 8 < cout;
    const live_cols = @min(4, (@min(cin - ci0, 64) + 15) / 16);
    var t = first;
    while (t < last) : (t += bw_t) {
        inline for (0..loads) |r| {
            const i = tid + block_size * r;
            // With `bn` this holds all 8 channels' constants at once, 162 registers; a separate
            // pass with one channel per warp got 128 but no faster (journal:TRAIN-PERF:0044).
            S.sy[i % bw_t][i / bw_t] = if (bn) |s| s.tileValue(&S.bc, @intCast(i / bw_t), @intCast(co0 + i / bw_t), cout, @intCast(t + i % bw_t), last, b, hw, rz[r], ry[r]) else ry[r];
            S.sx[i % bw_t][i / bw_t] = if (mean != null) bnRelu(rx[r], S.nc[0][i / bw_t], S.nc[1][i / bw_t], S.nc[2][i / bw_t]) else rx[r];
        }
        barrier();
        if (t + bw_t < last) {
            inline for (0..loads) |r| {
                const i = tid + block_size * r;
                const p = t + bw_t + i % bw_t;
                ry[r] = if (co0 + i / bw_t < cout and p < last) dy[(b * cout + co0 + i / bw_t) * hw + p] else 0;
                rx[r] = if (ci0 + i / bw_t < cin and p < last) x[(b * cin + ci0 + i / bw_t) * hw + p] else 0;
                if (bn) |s| rz[r] = if (co0 + i / bw_t < cout and p < last) s.z[(b * cout + co0 + i / bw_t) * hw + p] else 0;
            }
        }
        // Skip the tile's rows and column groups past cout and cin: both tests are warp-uniform
        // (a warp holds rows 8w..8w+7), and a 40-channel layer fills only 39% of the tile.
        if (live_rows) {
            inline for (0..bw_t) |kk| {
                var av: [4]f32 = undefined;
                inline for (0..4) |i| av[i] = S.sy[kk][tm * 4 + i];
                inline for (0..4) |j| {
                    if (j < live_cols) {
                        const bv = S.sx[kk][tn + 16 * j];
                        inline for (0..4) |i| sum[i][j] += av[i] * bv;
                    }
                }
            }
        }
        barrier();
    }
    inline for (0..4) |i| {
        const co = co0 + tm * 4 + i;
        inline for (0..4) |j| {
            const ci = ci0 + tn + 16 * j;
            if (co < cout and ci < cin) add(&dw[co * cin + ci], sum[i][j]);
        }
    }
}

/// 3x3 pad-1 depthwise convolution (groups == cin == cout), unrolled 3x3 inner loop.
export fn conv3x3_dw_fwd(n: u32, c: u32, h: u32, w: u32, oh: u32, ow: u32, stride: u32, x: [*]const f32, wt: [*]const f32, bias: ?[*]const f32, y: [*]f32) callconv(.kernel) void {
    const i = index();
    if (i >= n * c * oh * ow) return;
    const ox = i % ow;
    const oy = (i / ow) % oh;
    const ch = (i / (ow * oh)) % c;
    const b = i / (ow * oh * c);
    y[i] = dw3x3(false, 0, 1, 0, x + (b * c + ch) * h * w, wt + ch * 9, h, w, oy, ox, stride, if (bias) |bs| bs[ch] else 0);
}

/// BatchNorm + ReLU applied to a depthwise conv's input as it is loaded, with `bn_relu`'s exact
/// expression: a BatchNorm output read only by a depthwise conv is then never stored in training.
const Norm = struct {
    mu: f32,
    scale: f32,
    beta: f32,

    /// Channel `ch`'s constants; unused (`no_norm`) when the input is stored already (`mean` null).
    /// Not an optional, and callees take the fields as scalars: structs land in local memory.
    inline fn of(mean: ?[*]const f32, scale: ?[*]const f32, beta: ?[*]const f32, ch: u32) Norm {
        const m = mean orelse return no_norm;
        return .{ .mu = m[ch], .scale = scale.?[ch], .beta = beta.?[ch] };
    }

    inline fn apply(comptime on: bool, mu: f32, scale: f32, beta: f32, v: f32) f32 {
        return if (on) @max(0, (v - mu) * scale + beta) else v;
    }
};
const no_norm: Norm = .{ .mu = 0, .scale = 1, .beta = 0 };

/// One output of a 3x3 pad-1 depthwise convolution: `plane` is the input channel, `kern` its 9 weights.
inline fn dw3x3(comptime on: bool, mu: f32, scale: f32, beta: f32, plane: [*]const f32, kern: [*]const f32, h: u32, w: u32, oy: u32, ox: u32, stride: u32, init: f32) f32 {
    const ih: i32 = @intCast(h);
    const iw: i32 = @intCast(w);
    const base_y: i32 = @as(i32, @intCast(oy * stride)) - 1;
    const base_x: i32 = @as(i32, @intCast(ox * stride)) - 1;
    var sum = init;
    inline for (0..3) |ky| {
        const iy = base_y + @as(i32, ky);
        if (iy >= 0 and iy < ih) {
            const row = plane + @as(u32, @intCast(iy)) * w;
            inline for (0..3) |kx| {
                const ix = base_x + @as(i32, kx);
                if (ix >= 0 and ix < iw) {
                    sum += Norm.apply(on, mu, scale, beta, row[@as(u32, @intCast(ix))]) * kern[ky * 3 + kx];
                }
            }
        }
    }
    return sum;
}

/// 3x3 pad-1 depthwise backward data, unrolled 3x3 inner loop.
export fn conv3x3_dw_bwd_data(n: u32, c: u32, h: u32, w: u32, oh: u32, ow: u32, stride: u32, dy: [*]const f32, wt: [*]const f32, dx: [*]f32, accumulate: u32) callconv(.kernel) void {
    const i = index();
    if (i >= n * c * h * w) return;
    const ix = i % w;
    const iy = (i / w) % h;
    const ch = (i / (w * h)) % c;
    const b = i / (w * h * c);
    put(&dx[i], dwBwdDataAt(iy, ix, oh, ow, stride, dy + (b * c + ch) * oh * ow, wt + ch * 9), accumulate);
}

/// One input pixel's gradient of a 3x3 pad-1 depthwise convolution: `plane` is the channel's dy,
/// `kern` its 9 weights.
inline fn dwBwdDataAt(iy: u32, ix: u32, oh: u32, ow: u32, stride: u32, plane: [*]const f32, kern: [*]const f32) f32 {
    const ty = iy + 1;
    const tx = ix + 1;
    var sum: f32 = 0;
    if (stride == 1) {
        inline for (0..3) |ky| {
            if (ty >= ky) {
                const oy = ty - ky;
                if (oy < oh) {
                    const row = plane + oy * ow;
                    inline for (0..3) |kx| {
                        if (tx >= kx) {
                            const ox = tx - kx;
                            if (ox < ow) sum += row[ox] * kern[ky * 3 + kx];
                        }
                    }
                }
            }
        }
    } else if (stride == 2) {
        // A comptime stride turns its % and / into bit operations; at run time they cost dozens
        // of instructions each and held this branch to about half of DRAM bandwidth (0034).
        sum = dwStridedSum(2, ty, tx, oh, ow, plane, kern);
    } else {
        sum = dwStridedSum(stride, ty, tx, oh, ow, plane, kern);
    }
    return sum;
}

/// `conv3x3_dw_bwd_data` for a layer that normalises its input on load (`Norm`), launched like
/// `bn_bwd_partial` over its input (grid (parts, c)), which it replaces: from each dx it writes
/// and the producer's raw output `z` it also writes the producer's `bn_bwd_partial` sums, so dx
/// is not read again for them (journal:TRAIN-PERF:0039). The per-element expressions and the
/// summation order are both kernels'. dx is overwritten, never accumulated.
export fn conv3x3_dw_bwd_data_stats(c: u32, h: u32, w: u32, oh: u32, ow: u32, stride: u32, chunk: u32, parts: u32, dy: [*]const f32, wt: [*]const f32, dx: [*]f32, z: [*]const f32, mean: [*]const f32, variance: [*]const f32, bn_scale: [*]const f32, beta: [*]const f32, partial_b: [*]f32, partial_g: [*]f32) callconv(.kernel) void {
    const S = struct {
        var smem: [block_size / 32]f32 addrspace(.shared) = undefined;
    };
    const tid = @workItemId(0);
    const ch = @workGroupId(1);
    const hw = h * w;
    const r = chunkOf(c, hw, chunk);
    const dplane = dy + r.plane / hw * oh * ow;
    const kern = wt + ch * 9;
    const invstd = 1 / @sqrt(variance[ch] + eps);
    const mu = mean[ch];
    const scale = bn_scale[ch];
    const b = beta[ch];
    var sb: f32 = 0;
    var sg: f32 = 0;
    var e = r.first + tid;
    while (e < r.last) : (e += block_size) {
        const at = r.plane + e;
        const v = dwBwdDataAt(e / w, e % w, oh, ow, stride, dplane, kern);
        dx[at] = v;
        const xc = z[at] - mu;
        const dz = if (xc * scale + b > 0) v else 0;
        sb += dz;
        sg += dz * xc * invstd;
    }
    const rb = blockReduce(&S.smem, tid, sb);
    const rg = blockReduce(&S.smem, tid, sg);
    if (tid == 0) {
        partial_b[ch * parts + @workGroupId(0)] = rb;
        partial_g[ch * parts + @workGroupId(0)] = rg;
    }
}

inline fn dwStridedSum(stride: anytype, ty: u32, tx: u32, oh: u32, ow: u32, plane: [*]const f32, kern: [*]const f32) f32 {
    var sum: f32 = 0;
    inline for (0..3) |ky| {
        if (ty >= ky and (ty - ky) % stride == 0) {
            const oy = (ty - ky) / stride;
            if (oy < oh) {
                const row = plane + oy * ow;
                inline for (0..3) |kx| {
                    if (tx >= kx and (tx - kx) % stride == 0) {
                        const ox = (tx - kx) / stride;
                        if (ox < ow) sum += row[ox] * kern[ky * 3 + kx];
                    }
                }
            }
        }
    }
    return sum;
}

export fn conv_fwd(c: Conv, x: [*]const f32, wt: [*]const f32, bias: ?[*]const f32, y: [*]f32) callconv(.kernel) void {
    const i = index();
    if (i >= c.n * c.cout * c.oh * c.ow) return;
    const ox = i % c.ow;
    const oy = (i / c.ow) % c.oh;
    const co = (i / (c.ow * c.oh)) % c.cout;
    const b = i / (c.ow * c.oh * c.cout);
    const in_g = c.cin / c.groups;
    const g = co / (c.cout / c.groups);
    var sum: f32 = if (bias) |bs| bs[co] else 0;
    for (0..in_g) |ci| {
        const plane = x + (b * c.cin + g * in_g + ci) * c.h * c.w;
        const kern = wt + (co * in_g + ci) * c.k * c.k;
        for (0..c.k) |ky| {
            const iy = @as(i32, @intCast(oy * c.stride + ky)) - @as(i32, @intCast(c.pad));
            if (iy < 0 or iy >= c.h) continue;
            const row = plane + @as(u32, @intCast(iy)) * c.w;
            for (0..c.k) |kx| {
                const ix = @as(i32, @intCast(ox * c.stride + kx)) - @as(i32, @intCast(c.pad));
                if (ix < 0 or ix >= c.w) continue;
                sum += row[@as(u32, @intCast(ix))] * kern[ky * c.k + kx];
            }
        }
    }
    y[i] = sum;
}

/// dx += the gradient through every output each input element touched.
export fn conv_bwd_data(c: Conv, dy: [*]const f32, wt: [*]const f32, dx: [*]f32, accumulate: u32) callconv(.kernel) void {
    const i = index();
    if (i >= c.n * c.cin * c.h * c.w) return;
    const ix = i % c.w;
    const iy = (i / c.w) % c.h;
    const ci = (i / (c.w * c.h)) % c.cin;
    const b = i / (c.w * c.h * c.cin);
    const in_g = c.cin / c.groups;
    const out_g = c.cout / c.groups;
    const g = ci / in_g;
    const cl = ci % in_g;
    var sum: f32 = 0;
    for (0..out_g) |ol| {
        const co = g * out_g + ol;
        const plane = dy + (b * c.cout + co) * c.oh * c.ow;
        const kern = wt + (co * in_g + cl) * c.k * c.k;
        for (0..c.k) |ky| {
            const ty = iy + c.pad;
            if (ty < ky or (ty - ky) % c.stride != 0) continue;
            const oy = (ty - ky) / c.stride;
            if (oy >= c.oh) continue;
            const row = plane + oy * c.ow;
            for (0..c.k) |kx| {
                const tx = ix + c.pad;
                if (tx < kx or (tx - kx) % c.stride != 0) continue;
                const ox = (tx - kx) / c.stride;
                if (ox >= c.ow) continue;
                sum += row[ox] * kern[ky * c.k + kx];
            }
        }
    }
    put(&dx[i], sum, accumulate);
}

/// One 256-thread block per (weight, band): coalesced reads over (b, oy, ox), shared-memory
/// reduction, and a single atomic add (or plain add when bands == 1) per block.
/// Launch with grid (weights, bands, 1), block (256, 1, 1).
export fn conv_bwd_weight(c: Conv, rows: u32, bands: u32, x: [*]const f32, dy: [*]const f32, dw: [*]f32) callconv(.kernel) void {
    const S = struct {
        var smem: [block_size / 32]f32 addrspace(.shared) = undefined;
    };
    const in_g = c.cin / c.groups;
    const weights = c.cout * in_g * c.k * c.k;
    const wi = @workGroupId(0);
    const band = @workGroupId(1);
    if (wi >= weights or band >= bands) return;
    const tid = @workItemId(0);
    const kx = wi % c.k;
    const ky = (wi / c.k) % c.k;
    const cl = (wi / (c.k * c.k)) % in_g;
    const co = wi / (c.k * c.k * in_g);
    const ci = (co / (c.cout / c.groups)) * in_g + cl;
    const first = band * rows;
    const last = @min(c.oh, first + rows);
    const band_rows = last - first;
    const band_hw = band_rows * c.ow;
    const total = c.n * band_hw;
    const hw_in = c.h * c.w;
    const hw_out = c.oh * c.ow;
    const ih: i32 = @intCast(c.h);
    const iw: i32 = @intCast(c.w);
    const pad: i32 = @intCast(c.pad);
    var sum: f32 = 0;
    var e = tid;
    while (e < total) : (e += block_size) {
        const b = e / band_hw;
        const rem = e % band_hw;
        const oy = first + rem / c.ow;
        const ox = rem % c.ow;
        const iy = @as(i32, @intCast(oy * c.stride + ky)) - pad;
        const ix = @as(i32, @intCast(ox * c.stride + kx)) - pad;
        if (iy >= 0 and iy < ih and ix >= 0 and ix < iw) {
            const x_idx = (b * c.cin + ci) * hw_in + @as(u32, @intCast(iy)) * c.w + @as(u32, @intCast(ix));
            const dy_idx = (b * c.cout + co) * hw_out + oy * c.ow + ox;
            sum += x[x_idx] * dy[dy_idx];
        }
    }
    const reduced = blockReduce(&S.smem, tid, sum);
    if (tid == 0) {
        if (bands == 1) {
            dw[wi] += reduced;
        } else {
            add(&dw[wi], reduced);
        }
    }
}

/// Depthwise 3x3 pad-1 weight gradient: one block per (image, band of `rows` output rows) and
/// channel, grid (n * bands, c, 1), block (256, 1, 1). Each thread sums all 9 taps, so dy is read
/// once and x's neighbourhood comes from L1; one 9-way reduction and 9 atomic adds per block.
/// With `in_mean` set, x is the producer's raw output, normalised as it is loaded (`Norm`).
export fn conv3x3_dw_bwd_weight(c: u32, h: u32, w: u32, oh: u32, ow: u32, stride: u32, rows: u32, bands: u32, x: [*]const f32, in_mean: ?[*]const f32, in_scale: ?[*]const f32, in_beta: ?[*]const f32, dy: [*]const f32, dw: [*]f32) callconv(.kernel) void {
    dwBwdWeight(null, c, h, w, oh, ow, stride, rows, bands, x, in_mean, in_scale, in_beta, dy, dw);
}

/// `conv3x3_dw_bwd_weight` for a layer with BatchNorm: `dy` is the gradient of its BatchNorm +
/// ReLU output, and each output gradient is computed from it as it is loaded, with `bn_bwd_dx`'s
/// expression, and also written to `g` for the data gradient. Each is visited once, so this
/// replaces `bn_bwd_dx` and its reads of z and dy (journal:TRAIN-PERF:0044).
export fn conv3x3_dw_bwd_weight_bn(c: u32, h: u32, w: u32, oh: u32, ow: u32, stride: u32, rows: u32, bands: u32, x: [*]const f32, in_mean: ?[*]const f32, in_scale: ?[*]const f32, in_beta: ?[*]const f32, dy: [*]const f32, dw: [*]f32, m: f32, z: [*]const f32, mean: [*]const f32, variance: [*]const f32, bn_scale: [*]const f32, beta: [*]const f32, gamma: [*]const f32, dgamma: [*]const f32, dbeta: [*]const f32, g: [*]f32) callconv(.kernel) void {
    dwBwdWeight(.{ .m = m, .z = z, .mean = mean, .variance = variance, .bn_scale = bn_scale, .beta = beta, .gamma = gamma, .dgamma = dgamma, .dbeta = dbeta, .g = g }, c, h, w, oh, ow, stride, rows, bands, x, in_mean, in_scale, in_beta, dy, dw);
}

/// `bn_bwd_dx`'s inputs and output, for a kernel that computes it as it loads dy.
const BnDx = struct {
    m: f32,
    z: [*]const f32,
    mean: [*]const f32,
    variance: [*]const f32,
    bn_scale: [*]const f32,
    beta: [*]const f32,
    gamma: [*]const f32,
    dgamma: [*]const f32,
    dbeta: [*]const f32,
    g: [*]f32,

    /// Channel `ch`'s constants, loaded once (loads cannot move past the stores to `g`).
    inline fn channel(s: BnDx, ch: u32) Channel {
        const istd = 1 / @sqrt(s.variance[ch] + eps);
        return .{ .istd = istd, .mu = s.mean[ch], .scale = s.bn_scale[ch], .beta = s.beta[ch], .k = s.gamma[ch] * istd / s.m, .m = s.m, .db = s.dbeta[ch], .dg = s.dgamma[ch] };
    }

    const Channel = struct { istd: f32, mu: f32, scale: f32, beta: f32, k: f32, m: f32, db: f32, dg: f32 };

    /// Channel `ch`'s constants (zero past `total`) into column `col` of shared `bc`.
    inline fn stage(s: BnDx, bc: anytype, col: u32, ch: u32, total: u32) void {
        const c: Channel = if (ch < total) s.channel(ch) else .{ .istd = 0, .mu = 0, .scale = 0, .beta = 0, .k = 0, .m = 0, .db = 0, .dg = 0 };
        bc[0][col] = c.istd;
        bc[1][col] = c.mu;
        bc[2][col] = c.scale;
        bc[3][col] = c.beta;
        bc[4][col] = c.k;
        bc[5][col] = c.m;
        bc[6][col] = c.db;
        bc[7][col] = c.dg;
    }

    inline fn staged(bc: anytype, col: u32) Channel {
        return .{ .istd = bc[0][col], .mu = bc[1][col], .scale = bc[2][col], .beta = bc[3][col], .k = bc[4][col], .m = bc[5][col], .db = bc[6][col], .dg = bc[7][col] };
    }

    /// The output gradient of channel `co` at pixel `p` (0 outside the layer), from raw `zv` and
    /// incoming `d`, also written to `g` in image `b`'s planes.
    inline fn tileValue(s: BnDx, bc: anytype, col: u32, co: u32, cout: u32, p: u32, last: u32, b: u32, hw: u32, zv: f32, d: f32) f32 {
        if (co >= cout or p >= last) return 0;
        const v = at(staged(bc, col), zv, d);
        s.g[(b * cout + co) * hw + p] = v;
        return v;
    }

    /// `bn_bwd_dx` for raw value `x` and incoming gradient `d`; `k` is the left-to-right
    /// product `gamma * istd / m` of its expression.
    inline fn at(c: Channel, x: f32, d: f32) f32 {
        const xc = x - c.mu;
        const dz = if (xc * c.scale + c.beta > 0) d else 0;
        const xhat = xc * c.istd;
        return c.k * (c.m * dz - c.db - xhat * c.dg);
    }
};

inline fn dwBwdWeight(bn: ?BnDx, c: u32, h: u32, w: u32, oh: u32, ow: u32, stride: u32, rows: u32, bands: u32, x: [*]const f32, in_mean: ?[*]const f32, in_scale: ?[*]const f32, in_beta: ?[*]const f32, dy: [*]const f32, dw: [*]f32) void {
    const S = struct {
        var smem: [block_size / 32][9]f32 addrspace(.shared) = undefined;
    };
    const tid = @workItemId(0);
    const ch = @workGroupId(1);
    const b = @workGroupId(0) / bands;
    const first = (@workGroupId(0) % bands) * rows;
    const last = @min(oh, first + rows);
    const plane = x + (b * c + ch) * h * w;
    const out_plane = (b * c + ch) * oh * ow;
    const grad = dy + out_plane;
    const nb = Norm.of(in_mean, in_scale, in_beta, ch);
    const bc = if (bn) |s| s.channel(ch) else undefined;
    var acc: [9]f32 = @splat(0);
    // Walk (oy, ox) from (first, 0) + tid in steps of block_size pixels, without a division each.
    const step_y = block_size / ow;
    const step_x = block_size % ow;
    var oy = first + tid / ow;
    var ox = tid % ow;
    while (oy < last) {
        const g = if (bn) |s| blk: {
            const v = BnDx.at(bc, s.z[out_plane + oy * ow + ox], grad[oy * ow + ox]);
            s.g[out_plane + oy * ow + ox] = v;
            break :blk v;
        } else grad[oy * ow + ox];
        if (in_mean != null) dwTaps(true, nb.mu, nb.scale, nb.beta, &acc, plane, h, w, oy, ox, stride, g) else dwTaps(false, nb.mu, nb.scale, nb.beta, &acc, plane, h, w, oy, ox, stride, g);
        ox += step_x;
        oy += step_y;
        if (ox >= ow) {
            ox -= ow;
            oy += 1;
        }
    }
    var warp_sums: [9]f32 = undefined;
    inline for (acc, &warp_sums) |a, *s| s.* = warpReduce(a);
    if ((tid & 31) == 0) S.smem[tid >> 5] = warp_sums;
    barrier();
    if (tid < 9) {
        var total: f32 = 0;
        inline for (0..block_size / 32) |wi| total += S.smem[wi][tid];
        add(&dw[ch * 9 + tid], total);
    }
}

/// Adds output gradient `g` times each of its 9 input taps into `acc` (out-of-image taps are 0).
inline fn dwTaps(comptime on: bool, mu: f32, scale: f32, beta: f32, acc: *[9]f32, plane: [*]const f32, h: u32, w: u32, oy: u32, ox: u32, stride: u32, g: f32) void {
    const ih: i32 = @intCast(h);
    const iw: i32 = @intCast(w);
    const by: i32 = @as(i32, @intCast(oy * stride)) - 1;
    const bx: i32 = @as(i32, @intCast(ox * stride)) - 1;
    inline for (0..3) |ky| {
        const iy = by + @as(i32, ky);
        if (iy >= 0 and iy < ih) {
            const row = plane + @as(u32, @intCast(iy)) * w;
            inline for (0..3) |kx| {
                const ix = bx + @as(i32, kx);
                if (ix >= 0 and ix < iw) acc[ky * 3 + kx] += Norm.apply(on, mu, scale, beta, row[@as(u32, @intCast(ix))]) * g;
            }
        }
    }
}

// Groups-1 convolutions of any kernel size, stride and padding as implicit GEMMs, with the same
// 16x16 shared-memory tiles as the 1x1 kernels. `kk` indexes a weight row, (ci, ky, kx); its
// image-side operand is gathered from x (im2col) or dy (col2im) as it is loaded, never stored.

/// dx += W^T * col2im(dy). Launch with grid (ceil(h*w/16), ceil(cin/16), n), block (16, 16, 1).
export fn conv_gemm_bwd_data(c: Conv, dy: [*]const f32, wt: [*]const f32, dx: [*]f32, accumulate: u32) callconv(.kernel) void {
    const S = struct {
        var sw: [tile_dim][tile_dim]f32 addrspace(.shared) = undefined;
        var sy: [tile_dim][tile_dim]f32 addrspace(.shared) = undefined;
    };
    const tx = @workItemId(0);
    const ty = @workItemId(1);
    const hw = c.h * c.w;
    const q = @workGroupId(0) * tile_dim + tx;
    const ci_base = @workGroupId(1) * tile_dim;
    const b = @workGroupId(2);
    if (b >= c.n) return;
    const k2 = c.k * c.k;
    const kk_total = c.cout * k2; // here kk is (co, ky, kx)
    // Column tx of the gathered dy tile is always input pixel q.
    const qy = q / c.w + c.pad;
    const qx = q % c.w + c.pad;
    var sum: f32 = 0;
    var t: u32 = 0;
    while (t < kk_total) : (t += tile_dim) {
        const kk = t + ty;
        const co = kk / k2;
        const r = kk % k2;
        const w_ci = ci_base + tx;
        S.sw[ty][tx] = if (kk < kk_total and w_ci < c.cin) wt[(co * c.cin + w_ci) * k2 + r] else 0;
        var v: f32 = 0;
        if (kk < kk_total and q < hw) {
            const ky = r / c.k;
            const kx = r % c.k;
            if (qy >= ky and qx >= kx and (qy - ky) % c.stride == 0 and (qx - kx) % c.stride == 0) {
                const oy = (qy - ky) / c.stride;
                const ox = (qx - kx) / c.stride;
                if (oy < c.oh and ox < c.ow) v = dy[(b * c.cout + co) * c.oh * c.ow + oy * c.ow + ox];
            }
        }
        S.sy[ty][tx] = v;
        barrier();
        inline for (0..tile_dim) |k| {
            sum += S.sw[k][ty] * S.sy[k][tx];
        }
        barrier();
    }
    const ci = ci_base + ty;
    if (ci < c.cin and q < hw) {
        put(&dx[(b * c.cin + ci) * hw + q], sum, accumulate);
    }
}

/// dw += dy * im2col(x)^T, summed over every image and pixel; as `conv1x1_bwd_weight`, each block
/// takes one image's `chunk` output pixels and adds atomically. Launch with grid
/// (ceil(cin*k*k/16), ceil(cout/16), n * ceil(oh*ow/chunk)), block (16, 16, 1); `chunk` a multiple of 16.
export fn conv_gemm_bwd_weight(c: Conv, chunk: u32, x: [*]const f32, dy: [*]const f32, dw: [*]f32) callconv(.kernel) void {
    const S = struct {
        var sy: [tile_dim][tile_dim]f32 addrspace(.shared) = undefined;
        var sx: [tile_dim][tile_dim + 1]f32 addrspace(.shared) = undefined; // padded, read by column
    };
    const tx = @workItemId(0);
    const ty = @workItemId(1);
    const ohw = c.oh * c.ow;
    const k2 = c.k * c.k;
    const kk_total = c.cin * k2;
    const kk_base = @workGroupId(0) * tile_dim;
    const co_base = @workGroupId(1) * tile_dim;
    const splits = (ohw + chunk - 1) / chunk;
    const b = @workGroupId(2) / splits;
    if (b >= c.n) return;
    const first = (@workGroupId(2) % splits) * chunk;
    const last = @min(ohw, first + chunk);
    const load_co = co_base + ty;
    // Row ty of the im2col tile is always weight element load_kk.
    const load_kk = kk_base + ty;
    const r = load_kk % k2;
    const plane = x + (b * c.cin + load_kk / k2) * c.h * c.w;
    const ky: i32 = @as(i32, @intCast(r / c.k)) - @as(i32, @intCast(c.pad));
    const kx: i32 = @as(i32, @intCast(r % c.k)) - @as(i32, @intCast(c.pad));
    var sum: f32 = 0;
    var t = first;
    while (t < last) : (t += tile_dim) {
        const p = t + tx;
        S.sy[ty][tx] = if (load_co < c.cout and p < last) dy[(b * c.cout + load_co) * ohw + p] else 0;
        var v: f32 = 0;
        if (load_kk < kk_total and p < last) {
            const iy = @as(i32, @intCast((p / c.ow) * c.stride)) + ky;
            const ix = @as(i32, @intCast((p % c.ow) * c.stride)) + kx;
            if (iy >= 0 and iy < c.h and ix >= 0 and ix < c.w) v = plane[@as(u32, @intCast(iy)) * c.w + @as(u32, @intCast(ix))];
        }
        S.sx[ty][tx] = v;
        barrier();
        inline for (0..tile_dim) |k| {
            sum += S.sy[ty][k] * S.sx[tx][k];
        }
        barrier();
    }
    const co = co_base + ty;
    const kk = kk_base + tx;
    if (co < c.cout and kk < kk_total) add(&dw[co * kk_total + kk], sum);
}

// Register-tiled implicit GEMMs for the groups-1 convolutions, which the 16x16 kernels above
// leave shared-memory bound (~90% L1, ~20% FMA: journal:TRAIN-PERF:0011). These layers have at
// most 32 output channels, so tiles run along pixels: 16 rows x 256 columns, 256 threads each
// summing 4 rows x 4 columns in the same kk order as the 16x16 kernels. Each thread gathers one
// tile column (or row, for the weight gradient), stepping its indices instead of dividing.
const cg_m = 16;
pub const cg_n = 256;
const cg_k = 16;

/// (channel, ky, kx) of a running kk = (channel * k + ky) * k + kx.
const KernelPos = struct {
    ch: u32 = 0,
    ky: u32 = 0,
    kx: u32 = 0,
    inline fn next(self: *KernelPos, k: u32) void {
        self.kx += 1;
        if (self.kx == k) {
            self.kx = 0;
            self.ky += 1;
            if (self.ky == k) {
                self.ky = 0;
                self.ch += 1;
            }
        }
    }
};

/// A tile of 4 * rm rows: each thread sums rm rows x 4 columns. rm = 4 is the 16-row tile;
/// rm = 8 serves 17-32 channels in one block, so its im2col gather (about as many instructions
/// as the FMAs: journal:TRAIN-PERF:0035) is done once rather than per 16 rows.
fn CgAm(comptime rm: u32) type {
    return [cg_k][4 * rm + 1]f32;
}
const CgA = CgAm(4);
const CgB = [cg_k][cg_n]f32;

/// Stage one k-tile from registers into shared memory: thread tid's A elements are e = tid +
/// 256 q at (row e / 16, k e % 16), its B elements column tid.
inline fn cgStoreM(comptime rm: u32, as: *addrspace(.shared) CgAm(rm), bs: *addrspace(.shared) CgB, tid: u32, ra: [rm / 4]f32, rb: [cg_k]f32) void {
    inline for (0..rm / 4) |q| {
        const e = tid + 256 * @as(u32, q);
        as[e % cg_k][e / cg_k] = ra[q];
    }
    inline for (0..cg_k) |r| bs[r][tid] = rb[r];
}

inline fn cgStore(as: *addrspace(.shared) CgA, bs: *addrspace(.shared) CgB, tid: u32, ra: f32, rb: [cg_k]f32) void {
    cgStoreM(4, as, bs, tid, .{ra}, rb);
}

inline fn cgMultiplyM(comptime rm: u32, sum: *[rm][4]f32, as: *addrspace(.shared) CgAm(rm), bs: *addrspace(.shared) CgB, tid: u32) void {
    const tm = tid / 64;
    const tn = tid % 64;
    inline for (0..cg_k) |kk| {
        var av: [rm]f32 = undefined;
        var bv: [4]f32 = undefined;
        inline for (0..rm) |i| av[i] = as[kk][tm * rm + i];
        inline for (0..4) |j| bv[j] = bs[kk][tn + 64 * j];
        inline for (0..rm) |i| inline for (0..4) |j| {
            sum[i][j] += av[i] * bv[j];
        };
    }
}

inline fn cgMultiply(sum: *[4][4]f32, as: *addrspace(.shared) CgA, bs: *addrspace(.shared) CgB, tid: u32) void {
    cgMultiplyM(4, sum, as, bs, tid);
}

/// y = W * im2col(x) + bias. Grid (ceil(oh*ow/256), ceil(cout/16), n), block 256.
export fn conv_gemm_fwd_tiled(c: Conv, x: [*]const f32, wt: [*]const f32, bias: ?[*]const f32, y: [*]f32) callconv(.kernel) void {
    const S = struct {
        var as: CgA addrspace(.shared) = undefined;
        var bs: CgB addrspace(.shared) = undefined;
    };
    convFwdTiled(4, c, x, wt, bias, y, &S.as, &S.bs);
}

/// `conv_gemm_fwd_tiled` with 32-row tiles. Grid (ceil(oh*ow/256), ceil(cout/32), n), block 256.
export fn conv_gemm_fwd_tiled32(c: Conv, x: [*]const f32, wt: [*]const f32, bias: ?[*]const f32, y: [*]f32) callconv(.kernel) void {
    const S = struct {
        var as: CgAm(8) addrspace(.shared) = undefined;
        var bs: CgB addrspace(.shared) = undefined;
    };
    convFwdTiled(8, c, x, wt, bias, y, &S.as, &S.bs);
}

inline fn convFwdTiled(comptime rm: u32, c: Conv, x: [*]const f32, wt: [*]const f32, bias: ?[*]const f32, y: [*]f32, as: *addrspace(.shared) CgAm(rm), bs: *addrspace(.shared) CgB) void {
    const rows = 4 * rm;
    const tid = @workItemId(0);
    const b = @workGroupId(2);
    if (b >= c.n) return;
    const ohw = c.oh * c.ow;
    const kk_total = c.cin * c.k * c.k;
    const co0 = @workGroupId(1) * rows;
    const p0 = @workGroupId(0) * cg_n;
    const p = p0 + tid; // this thread's im2col column
    const iy0 = @as(i32, @intCast((p / c.ow) * c.stride)) - @as(i32, @intCast(c.pad));
    const ix0 = @as(i32, @intCast((p % c.ow) * c.stride)) - @as(i32, @intCast(c.pad));
    const F = struct {
        inline fn a(cc: Conv, w: [*]const f32, co: u32, kk: u32, total: u32) f32 {
            return if (co < cc.cout and kk < total) w[co * total + kk] else 0;
        }
        inline fn aTile(cc: Conv, w: [*]const f32, co_0: u32, t: u32, total: u32, t_id: u32) [rm / 4]f32 {
            var out: [rm / 4]f32 = undefined;
            inline for (0..rm / 4) |q| {
                const e = t_id + 256 * @as(u32, q);
                out[q] = a(cc, w, co_0 + e / cg_k, t + e % cg_k, total);
            }
            return out;
        }
        inline fn gather(rb: *[cg_k]f32, pos: *KernelPos, cc: Conv, image: [*]const f32, ok: bool, t: u32, total: u32, y0: i32, x0: i32) void {
            inline for (0..cg_k) |r| {
                var v: f32 = 0;
                if (ok and t + r < total) {
                    const iy = y0 + @as(i32, @intCast(pos.ky));
                    const ix = x0 + @as(i32, @intCast(pos.kx));
                    if (iy >= 0 and iy < cc.h and ix >= 0 and ix < cc.w) v = image[(pos.ch * cc.h + @as(u32, @intCast(iy))) * cc.w + @as(u32, @intCast(ix))];
                }
                rb[r] = v;
                pos.next(cc.k);
            }
        }
    };
    const image = x + b * c.cin * c.h * c.w;
    var pos: KernelPos = .{};
    var ra = F.aTile(c, wt, co0, 0, kk_total, tid);
    var rb: [cg_k]f32 = undefined;
    F.gather(&rb, &pos, c, image, p < ohw, 0, kk_total, iy0, ix0);
    var sum: [rm][4]f32 = @splat(@splat(0));
    var t: u32 = 0;
    while (t < kk_total) : (t += cg_k) {
        cgStoreM(rm, as, bs, tid, ra, rb);
        barrier();
        if (t + cg_k < kk_total) {
            ra = F.aTile(c, wt, co0, t + cg_k, kk_total, tid);
            F.gather(&rb, &pos, c, image, p < ohw, t + cg_k, kk_total, iy0, ix0);
        }
        cgMultiplyM(rm, &sum, as, bs, tid);
        barrier();
    }
    inline for (0..rm) |i| {
        const co = co0 + (tid / 64) * rm + i;
        if (co < c.cout) {
            const add_bias = if (bias) |bs_| bs_[co] else 0;
            inline for (0..4) |j| {
                const q = p0 + tid % 64 + 64 * j;
                if (q < ohw) y[(b * c.cout + co) * ohw + q] = sum[i][j] + add_bias;
            }
        }
    }
}

/// `conv_gemm_bwd_data` register-tiled, for stride 1 or 2. Grid (ceil(h*w/256), ceil(cin/16), n),
/// block 256.
export fn conv_gemm_bwd_data_tiled(c: Conv, dy: [*]const f32, wt: [*]const f32, dx: [*]f32, accumulate: u32) callconv(.kernel) void {
    const S = struct {
        var as: CgA addrspace(.shared) = undefined;
        var bs: CgB addrspace(.shared) = undefined;
    };
    convBwdDataTiled(4, c, dy, wt, dx, accumulate, &S.as, &S.bs);
}

/// `conv_gemm_bwd_data_tiled` with 32-row tiles. Grid (ceil(h*w/256), ceil(cin/32), n), block 256.
export fn conv_gemm_bwd_data_tiled32(c: Conv, dy: [*]const f32, wt: [*]const f32, dx: [*]f32, accumulate: u32) callconv(.kernel) void {
    const S = struct {
        var as: CgAm(8) addrspace(.shared) = undefined;
        var bs: CgB addrspace(.shared) = undefined;
    };
    @setEvalBranchQuota(4000); // the 8-row tile unrolls past the default
    convBwdDataTiled(8, c, dy, wt, dx, accumulate, &S.as, &S.bs);
}

inline fn convBwdDataTiled(comptime rm: u32, c: Conv, dy: [*]const f32, wt: [*]const f32, dx: [*]f32, accumulate: u32, as: *addrspace(.shared) CgAm(rm), bs: *addrspace(.shared) CgB) void {
    const tid = @workItemId(0);
    const b = @workGroupId(2);
    if (b >= c.n) return;
    const hw = c.h * c.w;
    const k2 = c.k * c.k;
    const kk_total = c.cout * k2; // here kk is (co, ky, kx)
    const ci0 = @workGroupId(1) * (4 * rm);
    const q0 = @workGroupId(0) * cg_n;
    const q = q0 + tid; // this thread's gathered dy column: input pixel q
    const qy = q / c.w + c.pad;
    const qx = q % c.w + c.pad;
    const F = struct {
        inline fn a(cc: Conv, w: [*]const f32, ci: u32, kk: u32, total: u32) f32 {
            const kq = cc.k * cc.k;
            return if (ci < cc.cin and kk < total) w[((kk / kq) * cc.cin + ci) * kq + kk % kq] else 0;
        }
        inline fn gather(rb: *[cg_k]f32, pos: *KernelPos, cc: Conv, plane: [*]const f32, ok: bool, t: u32, total: u32, y: u32, x_: u32) void {
            const shift: u5 = if (cc.stride == 2) 1 else 0;
            const mask = cc.stride - 1;
            inline for (0..cg_k) |r| {
                var v: f32 = 0;
                if (ok and t + r < total and y >= pos.ky and x_ >= pos.kx) {
                    const dyy = y - pos.ky;
                    const dxx = x_ - pos.kx;
                    if ((dyy | dxx) & mask == 0) {
                        const oy = dyy >> shift;
                        const ox = dxx >> shift;
                        if (oy < cc.oh and ox < cc.ow) v = plane[(pos.ch * cc.oh + oy) * cc.ow + ox];
                    }
                }
                rb[r] = v;
                pos.next(cc.k);
            }
        }
    };
    const plane = dy + b * c.cout * c.oh * c.ow;
    var pos: KernelPos = .{};
    var ra: [rm / 4]f32 = undefined;
    inline for (0..rm / 4) |qa| {
        const e = tid + 256 * @as(u32, qa);
        ra[qa] = F.a(c, wt, ci0 + e / cg_k, e % cg_k, kk_total);
    }
    var rb: [cg_k]f32 = undefined;
    F.gather(&rb, &pos, c, plane, q < hw, 0, kk_total, qy, qx);
    var sum: [rm][4]f32 = @splat(@splat(0));
    var t: u32 = 0;
    while (t < kk_total) : (t += cg_k) {
        cgStoreM(rm, as, bs, tid, ra, rb);
        barrier();
        if (t + cg_k < kk_total) {
            inline for (0..rm / 4) |qa| {
                const e = tid + 256 * @as(u32, qa);
                ra[qa] = F.a(c, wt, ci0 + e / cg_k, t + cg_k + e % cg_k, kk_total);
            }
            F.gather(&rb, &pos, c, plane, q < hw, t + cg_k, kk_total, qy, qx);
        }
        cgMultiplyM(rm, &sum, as, bs, tid);
        barrier();
    }
    inline for (0..rm) |i| {
        const ci = ci0 + (tid / 64) * rm + i;
        if (ci < c.cin) {
            inline for (0..4) |j| {
                const qq = q0 + tid % 64 + 64 * j;
                if (qq < hw) put(&dx[(b * c.cin + ci) * hw + qq], sum[i][j], accumulate);
            }
        }
    }
}

/// `conv_gemm_bwd_weight` register-tiled: rows are output channels, columns weight elements kk,
/// the sum runs over one image's `chunk` pixels and is added atomically. Grid
/// (ceil(cin*k*k/256), ceil(cout/16), n * ceil(oh*ow/chunk)), block 256; `chunk` a multiple of 16.
export fn conv_gemm_bwd_weight_tiled(c: Conv, chunk: u32, x: [*]const f32, dy: [*]const f32, dw: [*]f32) callconv(.kernel) void {
    const S = struct {
        var as: CgA addrspace(.shared) = undefined;
        var bs: CgB addrspace(.shared) = undefined;
    };
    convBwdWeightTiled(4, c, chunk, x, dy, dw, &S.as, &S.bs);
}

/// `conv_gemm_bwd_weight_tiled` with 32-row tiles. Grid (ceil(cin*k*k/256), ceil(cout/32),
/// n * ceil(oh*ow/chunk)), block 256.
export fn conv_gemm_bwd_weight_tiled32(c: Conv, chunk: u32, x: [*]const f32, dy: [*]const f32, dw: [*]f32) callconv(.kernel) void {
    const S = struct {
        var as: CgAm(8) addrspace(.shared) = undefined;
        var bs: CgB addrspace(.shared) = undefined;
    };
    @setEvalBranchQuota(4000); // the 8-row tile unrolls past the default
    convBwdWeightTiled(8, c, chunk, x, dy, dw, &S.as, &S.bs);
}

inline fn convBwdWeightTiled(comptime rm: u32, c: Conv, chunk: u32, x: [*]const f32, dy: [*]const f32, dw: [*]f32, as: *addrspace(.shared) CgAm(rm), bs: *addrspace(.shared) CgB) void {
    const tid = @workItemId(0);
    const ohw = c.oh * c.ow;
    const k2 = c.k * c.k;
    const kk_total = c.cin * k2;
    const kk0 = @workGroupId(0) * cg_n;
    const co0 = @workGroupId(1) * (4 * rm);
    const splits = (ohw + chunk - 1) / chunk;
    const b = @workGroupId(2) / splits;
    if (b >= c.n) return;
    const first = (@workGroupId(2) % splits) * chunk;
    const last = @min(ohw, first + chunk);
    const kk = kk0 + tid; // this thread's im2col row
    const r = kk % k2;
    const ky: i32 = @as(i32, @intCast(r / c.k)) - @as(i32, @intCast(c.pad));
    const kx: i32 = @as(i32, @intCast(r % c.k)) - @as(i32, @intCast(c.pad));
    const plane = x + (b * c.cin + @min(kk / k2, c.cin - 1)) * c.h * c.w;
    const Px = struct { y: u32, x: u32 }; // output pixel of the next column, the same in every thread
    const F = struct {
        inline fn a(cc: Conv, g: [*]const f32, bb: u32, co: u32, p: u32, end: u32, o: u32) f32 {
            return if (co < cc.cout and p < end) g[(bb * cc.cout + co) * o + p] else 0;
        }
        inline fn gather(rb: *[cg_k]f32, at: *Px, cc: Conv, img: [*]const f32, ok: bool, t: u32, end: u32, y0: i32, x0: i32) void {
            inline for (0..cg_k) |j| {
                var v: f32 = 0;
                if (ok and t + j < end) {
                    const iy = @as(i32, @intCast(at.y * cc.stride)) + y0;
                    const ix = @as(i32, @intCast(at.x * cc.stride)) + x0;
                    if (iy >= 0 and iy < cc.h and ix >= 0 and ix < cc.w) v = img[@as(u32, @intCast(iy)) * cc.w + @as(u32, @intCast(ix))];
                }
                rb[j] = v;
                at.x += 1;
                if (at.x == cc.ow) {
                    at.x = 0;
                    at.y += 1;
                }
            }
        }
    };
    var at: Px = .{ .y = first / c.ow, .x = first % c.ow };
    var ra: [rm / 4]f32 = undefined;
    inline for (0..rm / 4) |qa| {
        const e = tid + 256 * @as(u32, qa);
        ra[qa] = F.a(c, dy, b, co0 + e / cg_k, first + e % cg_k, last, ohw);
    }
    var rb: [cg_k]f32 = undefined;
    F.gather(&rb, &at, c, plane, kk < kk_total, first, last, ky, kx);
    var sum: [rm][4]f32 = @splat(@splat(0));
    var t = first;
    while (t < last) : (t += cg_k) {
        cgStoreM(rm, as, bs, tid, ra, rb);
        barrier();
        if (t + cg_k < last) {
            inline for (0..rm / 4) |qa| {
                const e = tid + 256 * @as(u32, qa);
                ra[qa] = F.a(c, dy, b, co0 + e / cg_k, t + cg_k + e % cg_k, last, ohw);
            }
            F.gather(&rb, &at, c, plane, kk < kk_total, t + cg_k, last, ky, kx);
        }
        cgMultiplyM(rm, &sum, as, bs, tid);
        barrier();
    }
    inline for (0..rm) |i| {
        const co = co0 + (tid / 64) * rm + i;
        inline for (0..4) |j| {
            const col = kk0 + tid % 64 + 64 * j;
            if (co < c.cout and col < kk_total) add(&dw[co * kk_total + col], sum[i][j]);
        }
    }
}

/// The bias gradient, split like BatchNorm's reductions (below): each block sums one image's
/// `chunk` pixels of one channel, grid (parts, c). One block per channel over all n * hw pixels
/// left the heads' 2-20 channels on 2-20 blocks (journal:TRAIN-PERF:0049).
export fn bias_bwd_partial(c: u32, hw: u32, chunk: u32, parts: u32, g: [*]const f32, partial: [*]f32) callconv(.kernel) void {
    const S = struct {
        var smem: [block_size / 32]f32 addrspace(.shared) = undefined;
    };
    const tid = @workItemId(0);
    const r = chunkOf(c, hw, chunk);
    var sum: f32 = 0;
    var e = r.first + tid;
    while (e < r.last) : (e += block_size) sum += g[r.plane + e];
    const reduced = blockReduce(&S.smem, tid, sum);
    if (tid == 0) partial[@workGroupId(1) * parts + @workGroupId(0)] = reduced;
}

/// Adds a channel's `bias_bwd_partial` sums to its bias gradient, in a fixed order; grid (c).
export fn bias_bwd_finish(parts: u32, partial: [*]const f32, out: [*]f32) callconv(.kernel) void {
    const S = struct {
        var smem: [block_size / 32]f32 addrspace(.shared) = undefined;
    };
    const tid = @workItemId(0);
    const reduced = sumPartials(&S.smem, tid, partial, parts);
    if (tid == 0) out[@workGroupId(0)] += reduced;
}

// BatchNorm's per-channel reductions are split across blocks: each block sums one image's `chunk`
// pixels of one channel into `partial[ch * parts + part]`, parts = n * ceil(hw / chunk), and a
// finishing kernel adds a channel's partials in a fixed order (deterministic, no atomics). Launch
// the partial kernels with grid (parts, c, 1) and the finishing ones with grid (c, 1, 1), both
// with block (256, 1, 1).

const Chunk = struct { first: u32, last: u32, plane: u32 };

inline fn chunkOf(c: u32, hw: u32, chunk: u32) Chunk {
    const splits = (hw + chunk - 1) / chunk;
    const part = @workGroupId(0);
    const first = (part % splits) * chunk;
    return .{ .first = first, .last = @min(hw, first + chunk), .plane = ((part / splits) * c + @workGroupId(1)) * hw };
}

inline fn sumPartials(smem: *addrspace(.shared) [block_size / 32]f32, tid: u32, partial: [*]const f32, parts: u32) f32 {
    const row = partial + @workGroupId(0) * parts;
    var s: f32 = 0;
    var i = tid;
    while (i < parts) : (i += block_size) s += row[i];
    return blockReduce(smem, tid, s);
}

const stats_per_thread = 16; // bn_partial_stats holds its chunk in registers: chunk <= 16 * 256

/// One read of x per chunk: the chunk's sum, and the squares of its deviations from the chunk's
/// own mean (taken from the values held in registers).
export fn bn_partial_stats(c: u32, hw: u32, chunk: u32, parts: u32, x: [*]const f32, partial_sum: [*]f32, partial_m2: [*]f32) callconv(.kernel) void {
    const S = struct {
        var smem: [block_size / 32]f32 addrspace(.shared) = undefined;
    };
    const tid = @workItemId(0);
    const r = chunkOf(c, hw, chunk);
    const plane = x + r.plane;
    var v: [stats_per_thread]f32 = undefined;
    var s: f32 = 0;
    inline for (&v, 0..) |*slot, j| {
        const e = r.first + tid + j * block_size;
        slot.* = if (e < r.last) plane[e] else 0;
        s += slot.*;
    }
    chunkStats(&S.smem, tid, r, v, s, parts, partial_sum, partial_m2);
}

/// Training's depthwise 3x3 for a BatchNorm layer: launched like `bn_partial_stats` (grid
/// (parts, c)), it writes its chunk of y and that chunk's statistics, so y is not read again.
/// With `in_mean` set, x is the producer's raw output, normalised as it is loaded (`Norm`).
export fn conv3x3_dw_fwd_stats(c: u32, h: u32, w: u32, oh: u32, ow: u32, stride: u32, chunk: u32, parts: u32, x: [*]const f32, in_mean: ?[*]const f32, in_scale: ?[*]const f32, in_beta: ?[*]const f32, wt: [*]const f32, bias: ?[*]const f32, y: [*]f32, partial_sum: [*]f32, partial_m2: [*]f32) callconv(.kernel) void {
    const S = struct {
        var smem: [block_size / 32]f32 addrspace(.shared) = undefined;
    };
    const tid = @workItemId(0);
    const ch = @workGroupId(1);
    const hw = oh * ow;
    const r = chunkOf(c, hw, chunk);
    const plane = x + r.plane / hw * h * w;
    const kern = wt + ch * 9;
    const init: f32 = if (bias) |bs| bs[ch] else 0;
    const nb = Norm.of(in_mean, in_scale, in_beta, ch);
    var v: [stats_per_thread]f32 = undefined;
    var s: f32 = 0;
    inline for (&v, 0..) |*slot, j| {
        const e: u32 = r.first + tid + @as(u32, j) * block_size;
        slot.* = 0;
        if (e < r.last) {
            slot.* = if (in_mean != null) dw3x3(true, nb.mu, nb.scale, nb.beta, plane, kern, h, w, e / ow, e % ow, stride, init) else dw3x3(false, nb.mu, nb.scale, nb.beta, plane, kern, h, w, e / ow, e % ow, stride, init);
            y[r.plane + e] = slot.*;
        }
        s += slot.*;
    }
    chunkStats(&S.smem, tid, r, v, s, parts, partial_sum, partial_m2);
}

/// The chunk's sum (block-reduced from each thread's `s`) and the squares of its deviations from
/// the chunk's mean, from the values `v` each thread holds, into the chunk's partial slots.
inline fn chunkStats(smem: *addrspace(.shared) [block_size / 32]f32, tid: u32, r: Chunk, v: [stats_per_thread]f32, s: f32, parts: u32, partial_sum: [*]f32, partial_m2: [*]f32) void {
    const sum = blockReduce(smem, tid, s);
    const mu = sum / @as(f32, @floatFromInt(r.last - r.first));
    var q: f32 = 0;
    inline for (v, 0..) |val, j| {
        if (r.first + tid + j * block_size < r.last) {
            const d = val - mu;
            q += d * d;
        }
    }
    const m2 = blockReduce(smem, tid, q);
    if (tid == 0) {
        const at = @workGroupId(1) * parts + @workGroupId(0);
        partial_sum[at] = sum;
        partial_m2[at] = m2;
    }
}

/// Mean, and variance by merging the chunks' squared deviations (Chan et al.), running averages
/// (momentum 0.1, unbiased running variance), and `scale = gamma/std`.
export fn bn_stats_finish(parts: u32, hw: u32, chunk: u32, m: f32, partial_sum: [*]const f32, partial_m2: [*]const f32, gamma: [*]const f32, mean: [*]f32, variance: [*]f32, running_mean: [*]f32, running_var: [*]f32, bn_scale: [*]f32) callconv(.kernel) void {
    const S = struct {
        var smem: [block_size / 32]f32 addrspace(.shared) = undefined;
    };
    const tid = @workItemId(0);
    const ch = @workGroupId(0);
    const mu = sumPartials(&S.smem, tid, partial_sum, parts) / m;
    const splits = (hw + chunk - 1) / chunk;
    const sums = partial_sum + ch * parts;
    const m2s = partial_m2 + ch * parts;
    var q: f32 = 0;
    var p = tid;
    while (p < parts) : (p += block_size) {
        const first = (p % splits) * chunk;
        const n: f32 = @floatFromInt(@min(hw, first + chunk) - first);
        const d = sums[p] / n - mu;
        q += m2s[p] + n * d * d;
    }
    const total_sq = blockReduce(&S.smem, tid, q);
    if (tid == 0) {
        const v = total_sq / m;
        mean[ch] = mu;
        variance[ch] = v;
        running_mean[ch] = 0.9 * running_mean[ch] + 0.1 * mu;
        running_var[ch] = 0.9 * running_var[ch] + 0.1 * v * m / (m - 1);
        bn_scale[ch] = gamma[ch] / @sqrt(v + eps);
    }
}

/// Precompute `gamma / sqrt(running_var + eps)` per channel for eval-mode BatchNorm.
export fn bn_eval_params(c: u32, running_var: [*]const f32, gamma: [*]const f32, bn_scale: [*]f32) callconv(.kernel) void {
    const ch = index();
    if (ch < c) bn_scale[ch] = gamma[ch] / @sqrt(running_var[ch] + eps);
}

/// The training input from the prep workers' resized HWC images (`cropResizeRgb8Into`): each
/// image's photometric draws (`photos`; read mirrored when flipped), then `Normalize` into CHW,
/// bit for bit what `applyRgb8` computes on the CPU (the same `photometric.zig`).
export fn photometric_normalise(n: u32, side: u32, src: [*]const f32, photos: [*]const photometric.Photo, y: [*]f32) callconv(.kernel) void {
    const i = index();
    const plane = side * side;
    if (i >= n * plane) return;
    const b = i / plane;
    const p = i % plane;
    const x = p % side;
    const d = photos[b];
    const from = p - x + if (d.flags & photometric.Photo.flip != 0) side - 1 - x else x;
    const s = src + (b * plane + from) * 3;
    const rgb = photometric.pixel(.{ s[0], s[1], s[2] }, d.flags, d.brightness, d.contrast, d.saturation, d.hue, d.swap);
    const inv: f32 = 1.0 / 128.0;
    inline for (0..3) |ch| y[(b * 3 + ch) * plane + p] = (rgb[ch] - 127.5) * inv;
}

/// BatchNorm with precomputed `bn_scale = gamma / sqrt(var + eps)`, then ReLU.
export fn bn_relu(total: u32, c: u32, hw: u32, x: [*]const f32, mean: [*]const f32, bn_scale: [*]const f32, beta: [*]const f32, y: [*]f32) callconv(.kernel) void {
    const i = index();
    if (i >= total) return;
    const ch = (i / hw) % c;
    y[i] = @max(0, (x[i] - mean[ch]) * bn_scale[ch] + beta[ch]);
}

/// Partial sums for dbeta (dz) and dgamma (dz * xhat), dz being dy through the ReLU. The ReLU mask
/// is recomputed from x with `bn_relu`'s exact expression, which saves reading y.
export fn bn_bwd_partial(c: u32, hw: u32, chunk: u32, parts: u32, x: [*]const f32, dy: [*]const f32, mean: [*]const f32, variance: [*]const f32, bn_scale: [*]const f32, beta: [*]const f32, partial_b: [*]f32, partial_g: [*]f32) callconv(.kernel) void {
    const S = struct {
        var smem: [block_size / 32]f32 addrspace(.shared) = undefined;
    };
    const tid = @workItemId(0);
    const ch = @workGroupId(1);
    const invstd = 1 / @sqrt(variance[ch] + eps);
    const mu = mean[ch];
    const scale = bn_scale[ch];
    const b = beta[ch];
    const r = chunkOf(c, hw, chunk);
    var sb: f32 = 0;
    var sg: f32 = 0;
    var e = r.first + tid;
    while (e < r.last) : (e += block_size) {
        const at = r.plane + e;
        const xc = x[at] - mu;
        const dz = if (xc * scale + b > 0) dy[at] else 0;
        sb += dz;
        sg += dz * xc * invstd;
    }
    const rb = blockReduce(&S.smem, tid, sb);
    const rg = blockReduce(&S.smem, tid, sg);
    if (tid == 0) {
        partial_b[ch * parts + @workGroupId(0)] = rb;
        partial_g[ch * parts + @workGroupId(0)] = rg;
    }
}

/// Adds dbeta and dgamma.
export fn bn_bwd_finish(parts: u32, partial_b: [*]const f32, partial_g: [*]const f32, dgamma: [*]f32, dbeta: [*]f32) callconv(.kernel) void {
    const S = struct {
        var smem: [block_size / 32]f32 addrspace(.shared) = undefined;
    };
    const tid = @workItemId(0);
    const ch = @workGroupId(0);
    const rb = sumPartials(&S.smem, tid, partial_b, parts);
    const rg = sumPartials(&S.smem, tid, partial_g, parts);
    if (tid == 0) {
        dbeta[ch] += rb;
        dgamma[ch] += rg;
    }
}

/// The ReLU mask comes from x, as in `bn_bwd_partial`.
export fn bn_bwd_dx(total: u32, c: u32, hw: u32, m: f32, x: [*]const f32, dy: [*]const f32, mean: [*]const f32, variance: [*]const f32, bn_scale: [*]const f32, beta: [*]const f32, gamma: [*]const f32, dgamma: [*]const f32, dbeta: [*]const f32, dx: [*]f32) callconv(.kernel) void {
    const i = index();
    if (i >= total) return;
    const ch = (i / hw) % c;
    const istd = 1 / @sqrt(variance[ch] + eps);
    const xc = x[i] - mean[ch];
    const dz = if (xc * bn_scale[ch] + beta[ch] > 0) dy[i] else 0;
    const xhat = xc * istd;
    dx[i] = gamma[ch] * istd / m * (m * dz - dbeta[ch] - xhat * dgamma[ch]);
}

/// Nearest-neighbour 2x: (oh, ow) is the output size.
export fn upsample_fwd(total: u32, oh: u32, ow: u32, x: [*]const f32, y: [*]f32) callconv(.kernel) void {
    const i = index();
    if (i >= total) return;
    const ox = i % ow;
    const oy = (i / ow) % oh;
    const plane = i / (ow * oh);
    y[i] = x[(plane * (oh / 2) + oy / 2) * (ow / 2) + ox / 2];
}

/// dx += the four output gradients each input pixel was copied to; (h, w) is the input size.
export fn upsample_bwd(total: u32, h: u32, w: u32, dy: [*]const f32, dx: [*]f32, accumulate: u32) callconv(.kernel) void {
    const i = index();
    if (i >= total) return;
    const ix = i % w;
    const iy = (i / w) % h;
    const plane = i / (w * h);
    const g = dy + plane * 4 * h * w;
    const ow = 2 * w;
    put(&dx[i], g[(2 * iy) * ow + 2 * ix] + g[(2 * iy) * ow + 2 * ix + 1] + g[(2 * iy + 1) * ow + 2 * ix] + g[(2 * iy + 1) * ow + 2 * ix + 1], accumulate);
}

export fn add_fwd(count: u32, a: [*]const f32, b: [*]const f32, y: [*]f32) callconv(.kernel) void {
    const i = index();
    if (i < count) y[i] = a[i] + b[i];
}

export fn add_into(count: u32, a: [*]const f32, y: [*]f32, accumulate: u32) callconv(.kernel) void {
    const i = index();
    if (i < count) put(&y[i], a[i], accumulate);
}

/// torch.optim.SGD with momentum and (coupled) weight decay, dampening 0: the first step seeds
/// the momentum buffer with the gradient itself.
export fn sgd(count: u32, p: [*]f32, g: [*]const f32, buf: [*]f32, lr: f32, momentum: f32, weight_decay: f32, first: u32) callconv(.kernel) void {
    const i = index();
    if (i >= count) return;
    const d = g[i] + weight_decay * p[i];
    buf[i] = if (first != 0) d else momentum * buf[i] + d;
    p[i] -= lr * buf[i];
}

// ── Losses (SCRFDHead.loss, use_kps, no DFL) ──────────────────────────────────

/// One positive anchor's targets, mirrored by `scrfd_net.Positive`.
pub const Positive = extern struct {
    image: u32,
    level: u32,
    cell: u32, // y * W + x within its level
    anchor: u32, // 0 or 1 at that location
    box: [4]f32, // target box, pixels
    kps: [10]f32, // target keypoints, pixels
    kps_weight: f32,
    _pad: u32 = 0,
};

/// Loss accumulators: `slots` partial sums of the negative classification loss, then the
/// positive classification, box and keypoint sums and the sum of positive scores.
pub const slots = 1024;
pub const stat_pos_cls = slots;
pub const stat_box = slots + 1;
pub const stat_kps = slots + 2;
pub const stat_weight = slots + 3;

fn sigmoid(x: f32) f32 {
    return 1 / (1 + exp(-x));
}

/// binary_cross_entropy_with_logits(x, t), the stable form.
fn bce(x: f32, t: f32) f32 {
    return @max(x, 0) - x * t + log(1 + exp(-@abs(x)));
}

/// Quality Focal Loss for every anchor of one level as a negative (target score 0), weighted
/// by its label weight (0 for ignored anchors) over `samples`; overwrites the class gradient.
/// Uses shared-memory block reduction so each 256-thread block issues only 1 global atomicAdd.
export fn qfl_negative(n: u32, h: u32, w: u32, level_offset: u32, anchors: u32, cls: [*]const f32, grad: [*]f32, label_weight: [*]const u8, inv_samples: f32, stats: [*]f32) callconv(.kernel) void {
    const S = struct {
        var smem: [block_size / 32]f32 addrspace(.shared) = undefined;
    };
    const i = index();
    const tid = @workItemId(0);
    var term: f32 = 0;
    if (i < n * 2 * h * w) {
        const x = i % w;
        const y = (i / w) % h;
        const a = (i / (w * h)) % 2;
        const b = i / (w * h * 2);
        const lw: f32 = @floatFromInt(label_weight[b * anchors + level_offset + (y * w + x) * 2 + a]);
        const logit = cls[i];
        const s = sigmoid(logit);
        const sp = log(1 + exp(-@abs(logit))) + @max(logit, 0); // softplus = BCE(x, 0)
        grad[i] = lw * inv_samples * (s * s * s + 2 * s * s * (1 - s) * sp);
        term = lw * inv_samples * sp * s * s;
    }
    const reduced = blockReduce(&S.smem, tid, term);
    if (tid == 0) add(&stats[@workGroupId(0) % slots], reduced);
}

const Decoded = struct { cls_at: u32, map: u32, centre: [2]f32, pred: [4]f32, target: [4]f32 };

fn decode(p: Positive, h: u32, w: u32, stride: f32, reg: [*]const f32) Decoded {
    const plane = h * w;
    const cx: f32 = @floatFromInt(p.cell % w);
    const cy: f32 = @floatFromInt(p.cell / w);
    const reg_at = (p.image * 8 + p.anchor * 4) * plane + p.cell;
    const d = [4]f32{ reg[reg_at], reg[reg_at + plane], reg[reg_at + 2 * plane], reg[reg_at + 3 * plane] };
    return .{
        .cls_at = (p.image * 2 + p.anchor) * plane + p.cell,
        .map = reg_at,
        .centre = .{ cx, cy },
        .pred = .{ cx - d[0], cy - d[1], cx + d[2], cy + d[3] },
        .target = .{ p.box[0] / stride, p.box[1] / stride, p.box[2] / stride, p.box[3] / stride },
    };
}

/// bbox_overlaps(is_aligned, eps 1e-6).
fn iou(a: [4]f32, b: [4]f32) f32 {
    const ww = @max(@min(a[2], b[2]) - @max(a[0], b[0]), 0);
    const hh = @max(@min(a[3], b[3]) - @max(a[1], b[1]), 0);
    const inter = ww * hh;
    const un = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return inter / @max(un, 1e-6);
}

/// Pass 1 over one level's positives: Quality Focal Loss with the IoU of the (detached)
/// decoded box as target, overwriting the class gradient, and each positive's score (detached
/// sigmoid) into the normaliser the box and keypoint losses divide by.
export fn positives_cls(count: u32, positives: [*]const Positive, level: u32, h: u32, w: u32, stride: f32, cls: [*]const f32, reg: [*]const f32, cls_grad: [*]f32, inv_samples: f32, stats: [*]f32) callconv(.kernel) void {
    const i = index();
    if (i >= count or positives[i].level != level) return;
    const dcd = decode(positives[i], h, w, stride, reg);
    const t = iou(dcd.pred, dcd.target);
    const logit = cls[dcd.cls_at];
    const s = sigmoid(logit);
    const loss = bce(logit, t);
    const gap = t - s;
    cls_grad[dcd.cls_at] = inv_samples * ((s - t) * gap * gap - 2 * loss * gap * s * (1 - s));
    // The negative pass already counted this anchor as a negative; QFL replaces that term.
    const negative = (log(1 + exp(-@abs(logit))) + @max(logit, 0)) * s * s;
    add(&stats[stat_pos_cls], inv_samples * (loss * gap * gap - negative));
    add(&stats[stat_weight], s);
}

/// DIoU loss (eps 1e-6) and its gradient with respect to the predicted box corners.
fn diou(p: [4]f32, g: [4]f32, grad: *[4]f32) f32 {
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

fn smoothL1(diff: f32, beta: f32, grad: *f32) f32 {
    const a = @abs(diff);
    if (a < beta) {
        grad.* = diff / beta;
        return 0.5 * a * a / beta;
    }
    grad.* = if (diff > 0) 1 else -1;
    return a - 0.5 * beta;
}

/// Pass 2: DIoU (weight 2) and keypoint smooth-L1 (beta 1/9, weight 0.1) losses, each weighted
/// by the positive's score and divided by the summed scores from pass 1; writes the box and
/// keypoint gradients.
export fn positives_box_kps(count: u32, positives: [*]const Positive, level: u32, h: u32, w: u32, stride: f32, cls: [*]const f32, reg: [*]const f32, kps: [*]const f32, reg_grad: [*]f32, kps_grad: [*]f32, stats: [*]f32) callconv(.kernel) void {
    const i = index();
    if (i >= count or positives[i].level != level) return;
    const p = positives[i];
    const avg = stats[stat_weight];
    if (!(avg > 0)) return;
    const dcd = decode(p, h, w, stride, reg);
    const s = sigmoid(cls[dcd.cls_at]);
    var g: [4]f32 = undefined;
    const box_loss = diou(dcd.pred, dcd.target, &g);
    const k_box = 2 * s / avg;
    const plane = h * w;
    // pred corners: x1 = cx - d0, y1 = cy - d1, x2 = cx + d2, y2 = cy + d3.
    reg_grad[dcd.map] = -g[0] * k_box;
    reg_grad[dcd.map + plane] = -g[1] * k_box;
    reg_grad[dcd.map + 2 * plane] = g[2] * k_box;
    reg_grad[dcd.map + 3 * plane] = g[3] * k_box;
    add(&stats[stat_box], box_loss * k_box);
    const kps_at = (p.image * 20 + p.anchor * 10) * plane + p.cell;
    const k_kps = 0.1 * p.kps_weight * s / avg;
    var kps_loss: f32 = 0;
    for (0..10) |j| {
        const target = p.kps[j] / stride - dcd.centre[j % 2];
        var gj: f32 = undefined;
        kps_loss += smoothL1(kps[kps_at + j * plane] - target, 1.0 / 9.0, &gj);
        kps_grad[kps_at + j * plane] = gj * k_kps;
    }
    add(&stats[stat_kps], kps_loss * k_kps);
}
