//! MMDetection's `PhotoMetricDistortion` for one pixel, shared by the CPU augmentation
//! (`scrfd_augment.zig`) and the training kernel that applies it on the GPU
//! (`photometric_normalise`): both run these IEEE float32 operations in this order (the PTX has no
//! fused multiply-adds), so they give identical values. No runtime-indexed local arrays: on the
//! GPU those live in local memory.

/// One image's draws, flattened for the GPU: `flags` says which apply.
pub const Photo = extern struct {
    flags: u32 = 0,
    brightness: f32 = 0,
    contrast: f32 = 0,
    saturation: f32 = 0,
    hue: f32 = 0,
    /// The channel order after a swap, as indices into BGR, 2 bits each.
    swap: u32 = 0,

    pub const flip: u32 = 1; // read the source mirrored (training input only)
    pub const brightness_drawn: u32 = 2;
    pub const contrast_first: u32 = 4;
    pub const contrast_drawn: u32 = 8;
    pub const saturation_drawn: u32 = 16;
    pub const hue_drawn: u32 = 32;
    pub const swap_drawn: u32 = 64;
};

const eps: f32 = 0x1p-23; // std.math.floatEps(f32)

/// The distortion of one RGB pixel (the HSV round trip treats it as the BGR it was in OpenCV).
pub inline fn pixel(rgb: [3]f32, flags: u32, brightness: f32, contrast: f32, saturation: f32, hue: f32, swap: u32) [3]f32 {
    var bgr = [3]f32{ rgb[2], rgb[1], rgb[0] };
    if (flags & Photo.brightness_drawn != 0) {
        inline for (&bgr) |*c| c.* += brightness;
    }
    const first = flags & Photo.contrast_first != 0;
    if (first and flags & Photo.contrast_drawn != 0) {
        inline for (&bgr) |*c| c.* *= contrast;
    }
    var hsv = toHsv(bgr[0], bgr[1], bgr[2]);
    if (flags & Photo.saturation_drawn != 0) hsv[1] *= saturation;
    if (flags & Photo.hue_drawn != 0) {
        hsv[0] += hue;
        if (hsv[0] > 360) hsv[0] -= 360;
        if (hsv[0] < 0) hsv[0] += 360;
    }
    bgr = toBgr(hsv);
    if (!first and flags & Photo.contrast_drawn != 0) {
        inline for (&bgr) |*c| c.* *= contrast;
    }
    if (flags & Photo.swap_drawn != 0) {
        bgr = .{ pick(bgr, swap & 3), pick(bgr, (swap >> 2) & 3), pick(bgr, (swap >> 4) & 3) };
    }
    return .{ bgr[2], bgr[1], bgr[0] };
}

inline fn pick(v: [3]f32, i: u32) f32 {
    return if (i == 0) v[0] else if (i == 1) v[1] else v[2];
}

/// OpenCV's float BGR2HSV: H in degrees, S in [0, 1] for in-range input, V the maximum.
pub inline fn toHsv(b: f32, g: f32, r: f32) [3]f32 {
    const v = @max(@max(r, g), b);
    const lo = @min(@min(r, g), b);
    var diff = v - lo;
    const s = diff / (@abs(v) + eps);
    diff = 60 / (diff + eps);
    var h = if (v == r) (g - b) * diff else if (v == g) (b - r) * diff + 120 else (r - g) * diff + 240;
    if (h < 0) h += 360;
    return .{ h, s, v };
}

/// OpenCV's float HSV2BGR.
pub inline fn toBgr(hsv: [3]f32) [3]f32 {
    var h = hsv[0];
    const s = hsv[1];
    const v = hsv[2];
    if (s == 0) return .{ v, v, v };
    h *= 6.0 / 360.0;
    while (h < 0) h += 6;
    while (h >= 6) h -= 6;
    var sector: u32 = @intFromFloat(@floor(h));
    h -= @floatFromInt(sector);
    if (sector > 5) {
        sector = 0;
        h = 0;
    }
    const t0 = v;
    const t1 = v * (1 - s);
    const t2 = v * (1 - s * h);
    const t3 = v * (1 - s * (1 - h));
    // OpenCV's sector table {1,3,0}, {1,0,2}, {3,0,1}, {0,2,1}, {0,1,3}, {2,1,0} into (t0..t3).
    return switch (sector) {
        0 => .{ t1, t3, t0 },
        1 => .{ t1, t0, t2 },
        2 => .{ t3, t0, t1 },
        3 => .{ t0, t2, t1 },
        4 => .{ t0, t1, t3 },
        else => .{ t2, t1, t0 },
    };
}
