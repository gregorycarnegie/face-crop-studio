//! Colour: 3x3 matrices, chromaticity and colour temperature, Bradford adaptation, camera to
//! sRGB, and the sRGB transfer curve.

use rayon::prelude::*;
use std::sync::LazyLock;
use wide::{f32x8, i32x8};

/// A 3x3 matrix, row by row.
pub type Matrix = [[f32; 3]; 3];

pub const IDENTITY: Matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Linear sRGB (D65) to XYZ, from IEC 61966-2-1's primaries.
pub(crate) const XYZ_FROM_SRGB: Matrix = [
    [0.412_456_4, 0.357_576_1, 0.180_437_5],
    [0.212_672_9, 0.715_152_2, 0.072_175_0],
    [0.019_333_9, 0.119_192, 0.950_304_1],
];

/// The Bradford cone response.
const BRADFORD: Matrix = [
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
];

/// The CIE D65 and D50 whites, XYZ with Y = 1.
pub const D65: [f32; 3] = [0.950_47, 1.0, 1.088_83];
pub const D50: [f32; 3] = [0.964_22, 1.0, 0.825_21];

/// D65's and D50's chromaticities.
pub const D65_XY: [f32; 2] = [
    D65[0] / (D65[0] + 1.0 + D65[2]),
    1.0 / (D65[0] + 1.0 + D65[2]),
];
pub const D50_XY: [f32; 2] = [
    D50[0] / (D50[0] + 1.0 + D50[2]),
    1.0 / (D50[0] + 1.0 + D50[2]),
];

pub fn mul(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| a[r][k] * b[k][c]).sum()))
}

pub fn diag(v: [f32; 3]) -> Matrix {
    std::array::from_fn(|r| std::array::from_fn(|c| if r == c { v[r] } else { 0.0 }))
}

/// `a * g + b * (1 - g)`, entry by entry.
pub fn lerp(a: &Matrix, b: &Matrix, g: f32) -> Matrix {
    std::array::from_fn(|r| std::array::from_fn(|c| a[r][c] * g + b[r][c] * (1.0 - g)))
}

pub fn apply(m: &Matrix, v: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2])
}

/// [`apply`] to eight colours at once: lane by lane the same sums, in the same order.
pub fn apply8(m: &Matrix, v: [f32x8; 3]) -> [f32x8; 3] {
    let s = f32x8::splat;
    std::array::from_fn(|r| s(m[r][0]) * v[0] + s(m[r][1]) * v[1] + s(m[r][2]) * v[2])
}

/// [`f32::clamp`] lane by lane, to the bit: NaN stays NaN and -0.0 stays -0.0.
pub fn clamp8(x: f32x8, lo: f32, hi: f32) -> f32x8 {
    let (lo, hi) = (f32x8::splat(lo), f32x8::splat(hi));
    let x = x.simd_lt(lo).select(lo, x);
    x.simd_gt(hi).select(hi, x)
}

/// The inverse, or `None` for a (nearly) singular matrix.
pub fn inverse(m: &Matrix) -> Option<Matrix> {
    let cof = |r: usize, c: usize| {
        let (r1, r2) = ((r + 1) % 3, (r + 2) % 3);
        let (c1, c2) = ((c + 1) % 3, (c + 2) % 3);
        m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1]
    };
    let det = m[0][0] * cof(0, 0) + m[0][1] * cof(0, 1) + m[0][2] * cof(0, 2);
    (det.abs() > 1e-12).then(|| std::array::from_fn(|r| std::array::from_fn(|c| cof(c, r) / det)))
}

/// The XYZ white (Y = 1) of an EXIF LightSource / DNG CalibrationIlluminant code, where it is
/// a CIE standard illuminant.
pub fn white_of(illuminant: u32) -> Option<[f32; 3]> {
    Some(match illuminant {
        17 | 3 => [1.098_50, 1.0, 0.355_85], // A, tungsten
        18 => [0.990_72, 1.0, 0.852_23],     // B
        19 => [0.980_74, 1.0, 1.182_32],     // C
        20 | 4 => [0.956_82, 1.0, 0.921_49], // D55, flash
        21 | 1 => D65,                       // D65, daylight
        22 => [0.949_72, 1.0, 1.226_38],     // D75
        23 => D50,
        _ => return None,
    })
}

/// The XYZ (Y = 1) of chromaticity `xy`; `y` must be positive.
pub fn xy_to_xyz([x, y]: [f32; 2]) -> [f32; 3] {
    [x / y, 1.0, (1.0 - x - y) / y]
}

/// The chromaticity of `xyz`, or `None` when it has no positive luminance to be one.
pub fn xyz_to_xy(xyz: [f32; 3]) -> Option<[f32; 2]> {
    let sum: f32 = xyz.iter().sum();
    let xy = [xyz[0] / sum, xyz[1] / sum];
    (xyz[1] > 0.0 && sum > 0.0 && xy.iter().all(|v| v.is_finite())).then_some(xy)
}

/// The correlated colour temperature of `white`, in kelvin, by McCamy's cubic ("Correlated
/// color temperature as an explicit function of chromaticity coordinates", Color Research
/// and Application 17, 1992): within a few kelvin from 2000 K to 12500 K, which spans the
/// illuminants DNG calibrates under. Held to 1000-100000 K.
pub fn temperature(white: [f32; 3]) -> f32 {
    let [x, y] = xyz_to_xy(white).unwrap_or(D65_XY);
    let n = (x - 0.3320) / (0.1858 - y);
    let t = ((449.0 * n + 3525.0) * n + 6823.3) * n + 5520.33;
    if t.is_finite() {
        t.clamp(1000.0, 100_000.0)
    } else {
        100_000.0
    }
}

/// How much of the calibration at `one` kelvin to take, against `two`'s, for a shot at
/// `kelvin`: linear in inverse temperature and held to the two, as the DNG specification
/// interpolates its colour matrices.
pub fn weight(kelvin: f32, one: f32, two: f32) -> f32 {
    if one == two {
        return 1.0;
    }
    ((1.0 / kelvin - 1.0 / two) / (1.0 / one - 1.0 / two)).clamp(0.0, 1.0)
}

/// Bradford chromatic adaptation: XYZ seen under white `from` to XYZ seen under white `to`.
/// The identity when either white leaves the cone responses unusable.
pub fn adapt(from: [f32; 3], to: [f32; 3]) -> Matrix {
    let (f, t) = (apply(&BRADFORD, from), apply(&BRADFORD, to));
    let scale: [f32; 3] = std::array::from_fn(|i| t[i] / f[i]);
    match inverse(&BRADFORD) {
        Some(back) if scale.iter().all(|s| s.is_finite()) => {
            mul(&back, &mul(&diag(scale), &BRADFORD))
        }
        _ => IDENTITY,
    }
}

/// White-balanced camera colour to linear sRGB, the way dcraw and rawler develop: camera
/// from sRGB through XYZ, each row scaled to sum to one so balanced white stays white, then
/// inverted. The identity without a colour matrix, or for a singular one.
pub fn srgb_from_camera(xyz_to_cam: Option<&Matrix>) -> Matrix {
    let Some(xyz_to_cam) = xyz_to_cam else {
        return IDENTITY;
    };
    let mut cam_from_srgb = mul(xyz_to_cam, &XYZ_FROM_SRGB);
    for row in &mut cam_from_srgb {
        let sum: f32 = row.iter().sum();
        if sum.abs() > 1e-6 {
            row.iter_mut().for_each(|v| *v /= sum);
        }
    }
    inverse(&cam_from_srgb).unwrap_or(IDENTITY)
}

/// The XYZ-to-camera matrix [`srgb_from_camera`] turns back into `to_srgb`, for a matrix that
/// takes balanced white to white; `None` for a singular one.
pub fn xyz_to_cam_for(to_srgb: &Matrix) -> Option<Matrix> {
    Some(mul(&inverse(to_srgb)?, &inverse(&XYZ_FROM_SRGB)?))
}

/// Entries in the transfer-curve table: 14 bits keeps every 8-bit output level reachable.
pub const CURVE_SIZE: usize = 1 << 14;

/// The sRGB transfer curve from linear [0, 1], sampled at [`CURVE_SIZE`] points.
pub static SRGB_CURVE: LazyLock<Box<[u8; CURVE_SIZE]>> = LazyLock::new(|| {
    Box::new(std::array::from_fn(|i| {
        (srgb_encode(i as f32 / (CURVE_SIZE - 1) as f32) * 255.0 + 0.5) as u8
    }))
});

/// Steps in [`SRGB_CURVE_16`].
const FINE: usize = 1 << 12;

/// The sRGB transfer curve in 16-bit levels, by the square root of the linear level: the
/// darks, where it is steepest, get as many points as the lights.
pub static SRGB_CURVE_16: LazyLock<Box<[f32; FINE + 1]>> = LazyLock::new(|| {
    Box::new(std::array::from_fn(|i| {
        let x = i as f32 / FINE as f32;
        srgb_encode(x * x) * 65535.0
    }))
});

/// Linear `v`, held to [0, 1], as a 16-bit sRGB level: `curve` ([`SRGB_CURVE_16`])
/// interpolated. NaN is 0.
pub fn srgb16(curve: &[f32; FINE + 1], v: f32) -> u16 {
    let x = v.clamp(0.0, 1.0).sqrt() * FINE as f32;
    let i = (x as usize).min(FINE - 1);
    (curve[i] + (curve[i + 1] - curve[i]) * (x - i as f32) + 0.5) as u16
}

/// The sRGB transfer function, linear [0, 1] to encoded [0, 1].
fn srgb_encode(v: f32) -> f32 {
    if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// Linear ProPhoto (ROMM) RGB to XYZ under D50, from ISO 22028-2's primaries.
const XYZ_D50_FROM_PROPHOTO: Matrix = [
    [0.797_674_9, 0.135_191_7, 0.031_353_4],
    [0.288_040_2, 0.711_874_1, 0.000_085_7],
    [0.0, 0.0, 0.825_21],
];

/// Linear sRGB to linear ProPhoto RGB: sRGB to XYZ, Bradford from D65 to D50, ProPhoto.
pub fn prophoto_from_srgb() -> Matrix {
    let from_xyz = inverse(&XYZ_D50_FROM_PROPHOTO).unwrap_or(IDENTITY);
    mul(&from_xyz, &mul(&adapt(D65, D50), &XYZ_FROM_SRGB))
}

/// A DNG profile's hue/saturation/value map (ProfileHueSatMap), blended for the shot: for
/// each division of hue, saturation and value, a hue shift in degrees and scales for
/// saturation and value, applied in linear ProPhoto RGB as chapter 6 of the DNG
/// specification describes.
#[derive(Clone, Debug, PartialEq)]
pub struct HueSatMap {
    /// Divisions of hue (around the circle), saturation and value: at least 1, 2 and 1.
    pub divisions: [usize; 3],
    /// Whether value is looked up sRGB-encoded (ProfileHueSatMapEncoding 1), not linear.
    pub srgb_value: bool,
    /// `[hue shift, saturation scale, value scale]` per division: value outermost, then hue,
    /// then saturation.
    pub entries: Vec<[f32; 3]>,
}

impl HueSatMap {
    /// Linear ProPhoto RGB through the map, interpolating between divisions: hue wraps around
    /// the circle, saturation and value are held to their last division.
    /// Not public: it trusts the divisions to be filled, which `Raw::check` sees to.
    pub(crate) fn apply(&self, rgb: [f32; 3]) -> [f32; 3] {
        let [hd, sd, vd] = self.divisions;
        let (h, s, v) = hsv(rgb.map(|c| c.max(0.0)));
        let hs = h * hd as f32 / 6.0;
        let h0 = (hs as usize).min(hd - 1);
        let (h1, hf) = ((h0 + 1) % hd, hs - h0 as f32);
        let ss = s * (sd - 1) as f32;
        let s0 = (ss as usize).min(sd - 2);
        let sf = ss - s0 as f32;
        let (v0, vf) = if vd < 2 {
            (0, 0.0)
        } else {
            let v = v.min(1.0);
            let vs = if self.srgb_value { srgb_encode(v) } else { v } * (vd - 1) as f32;
            let v0 = (vs as usize).min(vd - 2);
            (v0, vs - v0 as f32)
        };
        let mut e = [0.0f32; 3];
        for (vi, vw) in [(v0, 1.0 - vf), (v0 + 1, vf)] {
            for (hi, hw) in [(h0, 1.0 - hf), (h1, hf)] {
                for (si, sw) in [(s0, 1.0 - sf), (s0 + 1, sf)] {
                    let w = vw * hw * sw;
                    if w > 0.0 {
                        let x = self.entries[(vi * hd + hi) * sd + si];
                        e.iter_mut().zip(x).for_each(|(e, x)| *e += w * x);
                    }
                }
            }
        }
        rgb_of(h + e[0] / 60.0, (s * e[1]).min(1.0), v * e[2])
    }
}

/// The natural cubic spline through `points` (x rising strictly from 0 to 1), as a
/// function of x in [0, 1]: the DNG specification interpolates ProfileToneCurve by a
/// cubic spline, and a natural one (no curvature at the ends) is the plain such spline.
pub fn spline(points: &[[f32; 2]]) -> impl Fn(f32) -> f32 {
    let k = points.len();
    let (x, y): (Vec<f64>, Vec<f64>) = points
        .iter()
        .map(|p| (f64::from(p[0]), f64::from(p[1])))
        .unzip();
    let h: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
    // Second derivatives, zero at both ends: a tridiagonal system, solved by elimination.
    let mut m = vec![0.0; k];
    let (mut diag, mut rhs) = (vec![0.0; k], vec![0.0; k]);
    for i in 1..k - 1 {
        diag[i] = 2.0 * (h[i - 1] + h[i]);
        rhs[i] = 6.0 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1]);
    }
    for i in 2..k - 1 {
        let w = h[i - 1] / diag[i - 1];
        diag[i] -= w * h[i - 1];
        rhs[i] -= w * rhs[i - 1];
    }
    for i in (1..k - 1).rev() {
        m[i] = (rhs[i] - h[i] * m[i + 1]) / diag[i];
    }
    move |t: f32| {
        let t = f64::from(t.clamp(0.0, 1.0));
        let i = x.partition_point(|&xi| xi < t).clamp(1, k - 1) - 1;
        let (a, b) = ((x[i + 1] - t) / h[i], (t - x[i]) / h[i]);
        let v = a * y[i]
            + b * y[i + 1]
            + ((a * a * a - a) * m[i] + (b * b * b - b) * m[i + 1]) * h[i] * h[i] / 6.0;
        v.clamp(0.0, 1.0) as f32
    }
}

/// Samples kept of a tone curve, looked up with linear interpolation between them.
const TONE_SIZE: usize = 4096;

/// A tone curve sampled for looking up.
pub fn tone_table(points: &[[f32; 2]]) -> Vec<f32> {
    let curve = spline(points);
    (0..TONE_SIZE)
        .map(|i| curve(i as f32 / (TONE_SIZE - 1) as f32))
        .collect()
}

/// `table` (from [`tone_table`]) at `v`, held to [0, 1].
fn tone_at(table: &[f32], v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0) * (TONE_SIZE - 1) as f32;
    let i = (x as usize).min(TONE_SIZE - 2);
    let f = x - i as f32;
    table[i] * (1.0 - f) + table[i + 1] * f
}

/// A tone curve applied to RGB the way Adobe's DNG reference code applies it, keeping hue:
/// the largest and smallest channels go through the curve, and the middle one keeps its
/// place between them.
pub fn rgb_tone(table: &[f32], rgb: [f32; 3]) -> [f32; 3] {
    let rgb = rgb.map(|c| c.clamp(0.0, 1.0));
    let mut order = [0, 1, 2];
    order.sort_by(|&a, &b| rgb[a].total_cmp(&rgb[b]));
    let [lo, md, hi] = order;
    let mut out = [0.0; 3];
    out[lo] = tone_at(table, rgb[lo]);
    out[hi] = tone_at(table, rgb[hi]);
    out[md] = if rgb[hi] > rgb[lo] {
        out[lo] + (out[hi] - out[lo]) * (rgb[md] - rgb[lo]) / (rgb[hi] - rgb[lo])
    } else {
        out[lo]
    };
    out
}

/// Points per side of a [`Lattice`]. 65 keeps two real Adobe profiles within a quarter of
/// an 8-bit level of the exact path on average (33 left them near one); size, not cache,
/// is the cost, and it is the same.
const LATTICE: usize = 65;

/// A colour transform over ProPhoto RGB in [0, 1] baked into a lattice and looked up by
/// trilinear interpolation, so the profile's maps and tone curve cost one lookup a pixel.
/// Each axis is indexed by the square root of its channel, giving darks as many points as
/// lights.
pub struct Lattice {
    /// Each entry padded to four, so a corner is one load.
    table: Vec<[f32; 4]>,
}

impl Lattice {
    /// `f` sampled over the lattice.
    pub fn new(f: impl Fn([f32; 3]) -> [f32; 3] + Sync) -> Self {
        let at = |i: usize| {
            let x = i as f32 / (LATTICE - 1) as f32;
            x * x
        };
        let mut table = vec![[0.0; 4]; LATTICE * LATTICE * LATTICE];
        let lines = table.par_chunks_exact_mut(LATTICE).enumerate();
        lines.for_each(|(i, line)| {
            let (r, g) = (at(i / LATTICE), at(i % LATTICE));
            for (b, point) in line.iter_mut().enumerate() {
                let [r, g, b] = f([r, g, at(b)]);
                *point = [r, g, b, 0.0];
            }
        });
        Self { table }
    }

    /// The transform at `rgb`, each channel held to [0, 1].
    pub fn apply(&self, rgb: [f32; 3]) -> [f32; 3] {
        self.apply8(rgb.map(f32x8::splat)).map(|v| v.to_array()[0])
    }

    /// [`Lattice::apply`] to eight colours at once.
    #[inline(always)]
    pub fn apply8(&self, rgb: [f32x8; 3]) -> [f32x8; 3] {
        let p = rgb.map(|c| clamp8(c, 0.0, 1.0).sqrt() * f32x8::splat((LATTICE - 1) as f32));
        // NaN truncates to 0, as `as usize` takes it.
        let i = p.map(|x| x.trunc_int().min(i32x8::splat(LATTICE as i32 - 2)));
        let f = [0, 1, 2].map(|k| (p[k] - i[k].round_float()).to_array());
        let side = i32x8::splat(LATTICE as i32);
        let base = ((i[0] * side + i[1]) * side + i[2]).to_array();
        let a = self.between::<0>(&base, &f);
        let b = self.between::<1>(&base, &f);
        let c = self.between::<2>(&base, &f);
        let d = self.between::<3>(&base, &f);
        // From four colours to a half to a channel to a vector.
        let channel = |k: usize| {
            let j = k + 4;
            f32x8::from([a[k], b[k], c[k], d[k], a[j], b[j], c[j], d[j]])
        };
        [channel(0), channel(1), channel(2)]
    }

    /// Colours `A` and `A + 4` of eight, each padded to four: those from the entries `base` on,
    /// `f` of the way to the next points.
    #[inline(always)]
    fn between<const A: usize>(&self, base: &[i32; 8], f: &[[f32; 8]; 3]) -> [f32; 8] {
        const L: usize = LATTICE;
        const L2: usize = LATTICE * LATTICE;
        // The eight corners lie within one span of the table: one bounds check a colour.
        let t = &self.table[base[A] as usize..][..L2 + L + 2];
        let u = &self.table[base[A + 4] as usize..][..L2 + L + 2];
        let c = |k: usize| {
            let ([a, b, c, d], [e, f, g, h]) = (t[k], u[k]);
            f32x8::from([a, b, c, d, e, f, g, h])
        };
        let past = |k: usize| {
            let (a, b) = (f[k][A], f[k][A + 4]);
            f32x8::from([a, a, a, a, b, b, b, b])
        };
        let (f0, f1, f2) = (past(0), past(1), past(2));
        let lerp = |a: f32x8, b: f32x8, f: f32x8| a + (b - a) * f;
        // Along blue, then green, then red.
        let g0 = lerp(lerp(c(0), c(1), f2), lerp(c(L), c(L + 1), f2), f1);
        let g1 = lerp(
            lerp(c(L2), c(L2 + 1), f2),
            lerp(c(L2 + L), c(L2 + L + 1), f2),
            f1,
        );
        lerp(g0, g1, f0).to_array()
    }
}

/// Hue in [0, 6), saturation and value of non-negative RGB.
fn hsv([r, g, b]: [f32; 3]) -> (f32, f32, f32) {
    let v = r.max(g).max(b);
    let gap = v - r.min(g).min(b);
    if gap <= 0.0 {
        return (0.0, 0.0, v);
    }
    let h = if r == v {
        let h = (g - b) / gap;
        if h < 0.0 { h + 6.0 } else { h }
    } else if g == v {
        2.0 + (b - r) / gap
    } else {
        4.0 + (r - g) / gap
    };
    (h, gap / v, v)
}

/// RGB of hue `h` (any multiple of 6 apart is the same), saturation and value.
fn rgb_of(h: f32, s: f32, v: f32) -> [f32; 3] {
    if s <= 0.0 {
        return [v; 3];
    }
    let h = h.rem_euclid(6.0);
    // rem_euclid can round a tiny negative hue up to 6 itself.
    let i = (h as usize).min(5);
    let f = h - i as f32;
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f)));
    match i {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use proptest::prelude::*;
    use rstest::rstest;

    fn close(a: &Matrix, b: &Matrix) -> bool {
        a.iter()
            .flatten()
            .zip(b.iter().flatten())
            .all(|(x, y)| (x - y).abs() < 1e-4)
    }

    #[test]
    fn balanced_white_stays_white() {
        // A plausible camera matrix (XYZ to camera), well conditioned.
        let m = [[0.9, -0.2, -0.1], [-0.4, 1.2, 0.2], [-0.05, 0.2, 0.6]];
        let white = apply(&srgb_from_camera(Some(&m)), [1.0, 1.0, 1.0]);
        assert_that!(white, each(near(1.0, 1e-4)));
    }

    #[test]
    fn a_white_adapted_to_itself_is_unchanged() {
        assert!(close(&adapt(D65, D65), &IDENTITY));
        assert!(close(&adapt(D50, D50), &IDENTITY));
    }

    #[test]
    fn unusable_whites_adapt_to_nothing() {
        assert_that!(adapt([0.0; 3], D65), eq(IDENTITY));
        assert_that!(adapt(D65, [f32::NAN; 3]), eq(IDENTITY));
    }

    #[rstest]
    // McCamy's published accuracy: a few kelvin at the CIE illuminants' temperatures.
    #[case::a(17, 2856.0)]
    #[case::b(18, 4874.0)]
    #[case::d50(23, 5003.0)]
    #[case::d55(20, 5503.0)]
    #[case::d65(21, 6504.0)]
    #[case::c(19, 6774.0)]
    #[case::d75(22, 7504.0)]
    fn standard_illuminants_have_their_temperatures(#[case] code: u32, #[case] kelvin: f32) {
        assert_that!(temperature(white_of(code).unwrap()), near(kelvin, 6.0));
    }

    #[rstest]
    // Far outside the cubic's range it runs off to either end, and at y = 0.1858 divides
    // by zero.
    #[case::beyond_blue([0.25, 0.19, 0.56], 100_000.0)]
    #[case::beyond_red([0.717, 0.25, 0.033], 1000.0)]
    #[case::on_mccamys_pole([0.3, 0.1858, 0.5142], 100_000.0)]
    #[case::no_luminance([1.0, 0.0, 1.0], 6504.0)]
    fn temperatures_stay_in_range(#[case] xyz: [f32; 3], #[case] kelvin: f32) {
        assert_that!(temperature(xyz), near(kelvin, 1.0));
    }

    #[rstest]
    #[case::at_one(2856.0, 1.0)]
    #[case::at_two(6504.0, 0.0)]
    #[case::warmer_than_both(2000.0, 1.0)]
    #[case::cooler_than_both(9000.0, 0.0)]
    // Halfway in inverse temperature, not in kelvin.
    #[case::halfway(2.0 / (1.0 / 2856.0 + 1.0 / 6504.0), 0.5)]
    fn weights_are_linear_in_inverse_temperature(#[case] kelvin: f32, #[case] g: f32) {
        assert_that!(weight(kelvin, 2856.0, 6504.0), near(g, 1e-5));
        // Naming the calibrations the other way round swaps the weight.
        assert_that!(weight(kelvin, 6504.0, 2856.0), near(1.0 - g, 1e-5));
    }

    #[test]
    fn one_calibration_takes_all_the_weight() {
        assert_that!(weight(4000.0, 6504.0, 6504.0), eq(1.0));
    }

    #[test]
    fn lerp_blends_entry_by_entry() {
        let a = diag([3.0, 7.0, 11.0]);
        let b = [[1.0; 3]; 3];
        let got = lerp(&a, &b, 0.25);
        assert_that!(got[0], eq([1.5, 0.75, 0.75]));
        assert_that!(got[1][1], eq(2.5));
        assert_that!(got[2][2], eq(3.5));
    }

    #[gtest]
    fn chromaticity_needs_luminance() {
        expect_that!(xyz_to_xy([0.3, 0.0, 0.7]), none());
        expect_that!(xyz_to_xy([-2.0, 1.0, 0.5]), none());
        expect_that!(xyz_to_xy([f32::INFINITY, 1.0, 1.0]), none());
        // D65's chromaticity, by the CIE: (0.3127, 0.3290).
        expect_that!(D65_XY[0], near(0.3127, 1e-4));
        expect_that!(D65_XY[1], near(0.3290, 1e-4));
        expect_that!(D50_XY[0], near(0.3457, 1e-4));
        expect_that!(D50_XY[1], near(0.3585, 1e-4));
    }

    #[test]
    fn bradford_matches_the_published_d65_to_d50_matrix() {
        // Lindbloom's Bradford D65 -> D50 matrix (brucelindbloom.com, "Chromatic Adaptation").
        let reference = [
            [1.047_811_2, 0.022_886_6, -0.050_127],
            [0.029_542_4, 0.990_484_4, -0.017_049_1],
            [-0.009_234_5, 0.015_043_6, 0.752_131_6],
        ];
        assert!(close(&adapt(D65, D50), &reference));
    }

    #[rstest]
    #[case::a(17, [1.098_50, 1.0, 0.355_85])]
    #[case::tungsten(3, [1.098_50, 1.0, 0.355_85])]
    #[case::b(18, [0.990_72, 1.0, 0.852_23])]
    #[case::c(19, [0.980_74, 1.0, 1.182_32])]
    #[case::d55(20, [0.956_82, 1.0, 0.921_49])]
    #[case::flash(4, [0.956_82, 1.0, 0.921_49])]
    #[case::d65(21, D65)]
    #[case::daylight(1, D65)]
    #[case::d75(22, [0.949_72, 1.0, 1.226_38])]
    #[case::d50(23, [0.964_22, 1.0, 0.825_21])]
    fn standard_illuminants_have_their_cie_whites(#[case] code: u32, #[case] white: [f32; 3]) {
        assert_that!(white_of(code), some(eq(white)));
    }

    #[test]
    fn other_light_sources_have_no_white() {
        assert_that!(white_of(0), none());
        assert_that!(white_of(255), none());
    }

    fn flat(divisions: [usize; 3], entry: [f32; 3]) -> HueSatMap {
        HueSatMap {
            divisions,
            srgb_value: false,
            entries: vec![entry; divisions.iter().product()],
        }
    }

    fn assert_rgb(got: [f32; 3], want: [f32; 3]) {
        for (g, w) in got.iter().zip(want) {
            assert_that!(*g, near(w, 1e-5), "{got:?} against {want:?}");
        }
    }

    #[rstest]
    #[case::a_hue_shift_turns_red_green([120.0, 1.0, 1.0], [0.8, 0.0, 0.0], [0.0, 0.8, 0.0])]
    #[case::back_past_red([-120.0, 1.0, 1.0], [0.8, 0.0, 0.0], [0.0, 0.0, 0.8])]
    #[case::no_saturation_is_grey([0.0, 0.0, 1.0], [0.8, 0.4, 0.2], [0.8; 3])]
    #[case::saturation_stops_at_one([0.0, 3.0, 1.0], [0.8, 0.4, 0.4], [0.8, 0.0, 0.0])]
    #[case::value_scales([0.0, 1.0, 0.5], [0.8, 0.4, 0.2], [0.4, 0.2, 0.1])]
    #[case::negatives_count_as_zero([0.0, 1.0, 1.0], [0.8, -0.1, 0.2], [0.8, 0.0, 0.2])]
    fn flat_maps_shift_and_scale(
        #[case] entry: [f32; 3],
        #[case] rgb: [f32; 3],
        #[case] want: [f32; 3],
    ) {
        assert_rgb(flat([6, 2, 1], entry).apply(rgb), want);
    }

    #[rstest]
    // Hue 1.5 lies between divisions 1 and 2 (10 and 20 degrees); 5.5 between the last, 50,
    // and the first, 0, around the circle.
    #[case::between_divisions(1.5, 1.5 + 15.0 / 60.0)]
    #[case::around_the_circle(5.5, 5.5 + 25.0 / 60.0)]
    #[case::on_a_division(3.0, 3.5)]
    fn hue_shifts_interpolate_around_the_circle(#[case] hue: f32, #[case] shifted: f32) {
        let map = HueSatMap {
            divisions: [6, 2, 1],
            srgb_value: false,
            entries: (0..12).map(|i| [(i / 2) as f32 * 10.0, 1.0, 1.0]).collect(),
        };
        let (h, s, v) = hsv(map.apply(rgb_of(hue, 0.5, 0.8)));
        assert_that!(h, near(shifted, 1e-4));
        assert_that!(s, near(0.5, 1e-5));
        assert_that!(v, near(0.8, 1e-5));
    }

    #[rstest]
    // Saturation scales of 1, 1.2 and 2 at saturations 0, 0.5 and 1.
    #[case::first_span(0.25, 0.25 * 1.1)]
    #[case::second_span(0.6, 0.6 * 1.36)]
    #[case::the_last_division(1.0, 1.0)]
    fn saturation_scales_interpolate(#[case] s: f32, #[case] scaled: f32) {
        let map = HueSatMap {
            divisions: [1, 3, 1],
            srgb_value: false,
            entries: vec![[0.0, 1.0, 1.0], [0.0, 1.2, 1.0], [0.0, 2.0, 1.0]],
        };
        let (_, got, _) = hsv(map.apply(rgb_of(2.5, s, 0.6)));
        assert_that!(got, near(scaled, 1e-5));
    }

    #[rstest]
    // Value scales of 1 at value 0 and 0.5 at value 1, linear or sRGB-encoded.
    #[case::linear(false, 0.5, 0.5 * 0.75)]
    #[case::encoded(true, 0.5, 0.5 * (1.0 - 0.5 * 0.735_357))]
    #[case::above_white(false, 2.0, 1.0)]
    #[case::black(false, 0.0, 0.0)]
    fn value_scales_interpolate(#[case] srgb_value: bool, #[case] v: f32, #[case] scaled: f32) {
        let map = HueSatMap {
            divisions: [1, 2, 2],
            srgb_value,
            entries: vec![[0.0, 1.0, 1.0]; 2]
                .into_iter()
                .chain(vec![[0.0, 1.0, 0.5]; 2])
                .collect(),
        };
        let (_, _, got) = hsv(map.apply(rgb_of(4.0, 0.3, v)));
        assert_that!(got, near(scaled, 1e-5));
    }

    #[test]
    fn maps_interpolate_inside_their_cells() {
        // Entries linear in their division indices, so the interpolated entry is the same
        // linear function of the fractional division.
        let [hd, sd, vd] = [4, 3, 3];
        let entry = |h: f32, s: f32, v: f32| {
            [
                10.0 * h + 2.0 * v,
                0.9 + 0.05 * s,
                0.8 + 0.03 * v + 0.01 * h,
            ]
        };
        let mut entries = vec![];
        for v in 0..vd {
            for h in 0..hd {
                for s in 0..sd {
                    entries.push(entry(h as f32, s as f32, v as f32));
                }
            }
        }
        let map = HueSatMap {
            divisions: [hd, sd, vd],
            srgb_value: false,
            entries,
        };
        // Hue 2.1 is division 1.4, saturation 0.7 division 1.4, value 0.8 division 1.6.
        let (h, s, v) = (2.1, 0.7, 0.8);
        let e = entry(1.4, 1.4, 1.6);
        let (gh, gs, gv) = hsv(map.apply(rgb_of(h, s, v)));
        assert_that!(gh, near(h + e[0] / 60.0, 1e-4));
        assert_that!(gs, near(s * e[1], 1e-5));
        assert_that!(gv, near(v * e[2], 1e-5));
    }

    #[gtest]
    fn hue_starts_at_red() {
        expect_that!(hsv([0.8, 0.0, 0.0]), eq((0.0, 1.0, 0.8)));
        expect_that!(hsv([0.8, 0.0, 0.4]).0, near(5.5, 1e-6));
    }

    #[gtest]
    fn the_spline_is_the_natural_cubic_one() {
        // Through (0, 0), (0.5, 0.25) and (1, 1) the middle curvature is 3: at 0.25 the
        // natural spline gives 0.078125, where y = x^2 would give 0.0625.
        let curve = spline(&[[0.0, 0.0], [0.5, 0.25], [1.0, 1.0]]);
        expect_that!(curve(0.25), near(0.078_125, 1e-6));
        expect_that!(curve(0.75), near(0.578_125, 1e-6));
        // Two points make a line; outside [0, 1] the input is held.
        let line = spline(&[[0.0, 0.2], [1.0, 0.6]]);
        expect_that!(line(0.5), near(0.4, 1e-6));
        expect_that!(line(-1.0), near(0.2, 1e-6));
        expect_that!(line(2.0), near(0.6, 1e-6));
    }

    #[gtest]
    fn the_spline_solves_the_whole_system() {
        // Six unevenly spaced points; the values are the natural spline's, solved exactly as
        // a dense system in rationals.
        let curve = spline(&[
            [0.0, 0.0],
            [0.1, 0.15],
            [0.25, 0.35],
            [0.5, 0.55],
            [0.8, 0.85],
            [1.0, 1.0],
        ]);
        for (t, want) in [
            (0.05, 0.075_355_02),
            (0.2, 0.290_593_97),
            (0.4, 0.475_445_7),
            (0.65, 0.697_352_8),
            (0.9, 0.930_861_4),
        ] {
            expect_that!(curve(t), near(want, 1e-6), "at {t}");
        }
    }

    #[test]
    fn spline_overshoot_is_held_to_the_range() {
        let curve = spline(&[[0.0, 0.0], [0.1, 1.0], [0.2, 1.0], [1.0, 0.0]]);
        assert!(
            (0..=100)
                .map(|i| curve(i as f32 / 100.0))
                .all(|v| (0.0..=1.0).contains(&v))
        );
        assert_that!(curve(0.15), eq(1.0));
    }

    #[gtest]
    fn the_tone_table_interpolates_between_samples() {
        let table = tone_table(&[[0.0, 0.0], [1.0, 1.0]]);
        expect_that!(table.len(), eq(TONE_SIZE));
        for v in [0.0, 0.123_45, 0.5, 0.999, 1.0] {
            expect_that!(tone_at(&table, v), near(v, 1e-6));
        }
        expect_that!(tone_at(&table, 1.5), near(1.0, 1e-6));
        expect_that!(tone_at(&table, -0.5), near(0.0, 1e-6));
    }

    #[rstest]
    // Through (0.5, 0.8): 0.5 goes to 0.8 and 1 stays 1; a middle channel keeps its place.
    #[case::grey([0.5; 3], [0.8; 3])]
    #[case::middle_keeps_its_place([1.0, 0.75, 0.5], [1.0, 0.9, 0.8])]
    #[case::in_any_order([0.75, 0.5, 1.0], [0.9, 0.8, 1.0])]
    #[case::held_to_the_range([2.0, 0.5, -1.0], [1.0, 0.5, 0.0])]
    fn tone_keeps_hue(#[case] rgb: [f32; 3], #[case] want: [f32; 3]) {
        let table = tone_table(&[[0.0, 0.0], [0.5, 0.8], [1.0, 1.0]]);
        let got = rgb_tone(&table, rgb);
        for (g, w) in got.iter().zip(want) {
            assert_that!(*g, near(w, 1e-3), "{got:?}");
        }
    }

    #[test]
    fn a_lattice_is_exact_at_its_points_and_holds_its_range() {
        let f = |c: [f32; 3]| [c[1], c[2] * 0.5, 1.0 - c[0]];
        let lattice = Lattice::new(f);
        let at = |i: usize| (i as f32 / (LATTICE - 1) as f32).powi(2);
        for (r, g, b) in [(0, 0, 0), (3, 40, 64), (64, 64, 64), (17, 5, 63)] {
            let c = [at(r), at(g), at(b)];
            assert_rgb(lattice.apply(c), f(c));
        }
        assert_rgb(lattice.apply([2.0, -1.0, 0.25]), f([1.0, 0.0, 0.25]));
    }

    #[test]
    fn prophoto_keeps_white_and_holds_srgb() {
        let m = prophoto_from_srgb();
        assert_rgb(apply(&m, [1.0; 3]), [1.0; 3]);
        // sRGB lies inside ProPhoto's gamut: no primary needs a negative amount.
        assert_that!(m.iter().flatten().all(|&v| v >= 0.0), eq(true));
    }

    #[gtest]
    fn curve_hits_both_ends_and_rises() {
        let curve = &SRGB_CURVE;
        expect_that!(curve[0], eq(0));
        expect_that!(curve[CURVE_SIZE - 1], eq(255));
        expect_that!(curve.windows(2).all(|w| w[0] <= w[1]), eq(true));
        // Linear one half encodes to 0.7354 of full scale: 188.
        expect_that!(curve[CURVE_SIZE / 2], eq(188));
        // Entry i is linear i / (size - 1), by the sRGB formula in double precision.
        let srgb = |v: f64| {
            if v <= 0.003_130_8 {
                12.92 * v
            } else {
                1.055 * v.powf(1.0 / 2.4) - 0.055
            }
        };
        let wrong = (0..CURVE_SIZE)
            .filter(|&i| curve[i] != (srgb(i as f64 / (CURVE_SIZE - 1) as f64) * 255.0 + 0.5) as u8)
            .count();
        expect_that!(wrong, eq(0));
    }

    #[gtest]
    fn sixteen_bit_levels_follow_the_srgb_formula() {
        let srgb = |v: f64| {
            if v <= 0.003_130_8 {
                12.92 * v
            } else {
                1.055 * v.powf(1.0 / 2.4) - 0.055
            }
        };
        let curve = &SRGB_CURVE_16;
        // Evenly over the range, then over its darkest thousandth.
        for scale in [1.0, 1e-3] {
            let furthest = (0..=1 << 18)
                .map(|i| f64::from(i) / f64::from(1 << 18) * scale)
                .map(|v| (f64::from(srgb16(curve, v as f32)) - srgb(v) * 65535.0).abs())
                .fold(0.0, f64::max);
            // Half a level is the rounding.
            expect_that!(furthest, lt(0.55));
        }
        for (v, level) in [
            (0.0, 0),
            (1.0, 65535),
            (-1.0, 0),
            (2.0, 65535),
            (f32::NAN, 0),
        ] {
            expect_that!(srgb16(curve, v), eq(level));
        }
    }

    proptest! {
        #[test]
        fn inverse_inverts(values in proptest::array::uniform9(-2.0f32..2.0)) {
            let m: Matrix = std::array::from_fn(|r| std::array::from_fn(|c| values[r * 3 + c]));
            // Only well-conditioned matrices: an f32 inverse of a near-singular one is noise.
            let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
            prop_assume!(det.abs() > 0.5);
            prop_assert!(close(&mul(&m, &inverse(&m).unwrap()), &IDENTITY));
        }

        #[test]
        fn hsv_round_trips(rgb in proptest::array::uniform3(0.0f32..2.0)) {
            let (h, s, v) = hsv(rgb);
            for (got, want) in rgb_of(h, s, v).iter().zip(rgb) {
                prop_assert!((got - want).abs() < 1e-5);
            }
        }

        #[test]
        fn the_spline_passes_through_its_points(
            mut xs in proptest::collection::vec(0.01f32..0.99, 0..8),
            ys in proptest::collection::vec(0.0f32..1.0, 10),
        ) {
            xs.sort_by(f32::total_cmp);
            xs.dedup_by(|a, b| (*a - *b).abs() < 0.01);
            let points: Vec<[f32; 2]> = std::iter::once(0.0)
                .chain(xs)
                .chain(std::iter::once(1.0))
                .zip(ys)
                .map(|(x, y)| [x, y])
                .collect();
            let curve = spline(&points);
            for p in &points {
                prop_assert!((curve(p[0]) - p[1]).abs() < 1e-4);
            }
        }

        #[test]
        fn a_straight_tone_curve_changes_nothing(rgb in proptest::array::uniform3(0.0f32..1.0)) {
            let table = tone_table(&[[0.0, 0.0], [0.3, 0.3], [1.0, 1.0]]);
            for (got, want) in rgb_tone(&table, rgb).iter().zip(rgb) {
                prop_assert!((got - want).abs() < 1e-5);
            }
        }

        #[test]
        fn a_lattice_follows_smooth_transforms(rgb in proptest::array::uniform3(0.0f32..1.0)) {
            // Built once: a lattice is 65^3 evaluations.
            static IDENTITY: LazyLock<Lattice> = LazyLock::new(|| Lattice::new(|c| c));
            static MAPPED: LazyLock<Lattice> =
                LazyLock::new(|| Lattice::new(|c| flat([6, 2, 1], [40.0, 1.3, 0.9]).apply(c)));
            let map = flat([6, 2, 1], [40.0, 1.3, 0.9]);
            for (got, want) in IDENTITY.apply(rgb).iter().zip(rgb) {
                prop_assert!((got - want).abs() < 1e-4);
            }
            for (got, want) in MAPPED.apply(rgb).iter().zip(map.apply(rgb)) {
                prop_assert!((got - want).abs() < 0.02, "{got} against {want}");
            }
        }

        #[test]
        fn an_identity_map_changes_nothing(
            rgb in proptest::array::uniform3(0.0f32..1.0),
            hues in 1usize..12,
            sats in 2usize..6,
            values in 1usize..4,
        ) {
            let got = flat([hues, sats, values], [0.0, 1.0, 1.0]).apply(rgb);
            for (got, want) in got.iter().zip(rgb) {
                prop_assert!((got - want).abs() < 1e-5);
            }
        }

        #[test]
        fn chromaticity_round_trips(x in 0.1f32..0.6, y in 0.1f32..0.6) {
            let xy = xyz_to_xy(xy_to_xyz([x, y])).unwrap();
            prop_assert!((xy[0] - x).abs() < 1e-5 && (xy[1] - y).abs() < 1e-5);
        }

        #[test]
        fn adaptation_takes_white_to_white_and_back(
            a in (0.25f32..0.45, 0.25f32..0.45),
            b in (0.25f32..0.45, 0.25f32..0.45),
        ) {
            let (from, to) = (xy_to_xyz([a.0, a.1]), xy_to_xyz([b.0, b.1]));
            let there = adapt(from, to);
            for (got, want) in apply(&there, from).iter().zip(to) {
                prop_assert!((got - want).abs() < 1e-4);
            }
            prop_assert!(close(&mul(&adapt(to, from), &there), &IDENTITY));
        }

        #[test]
        fn warmer_light_has_a_lower_temperature(t in 0.0f32..0.99) {
            // Along the line from D65 to A, colour temperature falls monotonically.
            let a = xyz_to_xy(white_of(17).unwrap()).unwrap();
            let at = |s: f32| temperature(xy_to_xyz([
                D65_XY[0] + (a[0] - D65_XY[0]) * s,
                D65_XY[1] + (a[1] - D65_XY[1]) * s,
            ]));
            prop_assert!(at(t) > at(t + 0.01));
        }
    }
}
