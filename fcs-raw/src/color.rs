//! Colour: 3x3 matrices, chromaticity and colour temperature, Bradford adaptation, camera to
//! sRGB, and the sRGB transfer curve.

/// A 3x3 matrix, row by row.
pub type Matrix = [[f32; 3]; 3];

pub const IDENTITY: Matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Linear sRGB (D65) to XYZ, from IEC 61966-2-1's primaries.
const XYZ_FROM_SRGB: Matrix = [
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

/// Entries in the transfer-curve table: 14 bits keeps every 8-bit output level reachable.
pub const CURVE_SIZE: usize = 1 << 14;

/// The sRGB transfer curve from linear [0, 1], sampled at [`CURVE_SIZE`] points.
pub fn srgb_curve() -> Vec<u8> {
    (0..CURVE_SIZE)
        .map(|i| {
            let v = i as f32 / (CURVE_SIZE - 1) as f32;
            let encoded = if v <= 0.003_130_8 {
                12.92 * v
            } else {
                1.055 * v.powf(1.0 / 2.4) - 0.055
            };
            (encoded * 255.0 + 0.5) as u8
        })
        .collect()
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

    #[gtest]
    fn curve_hits_both_ends_and_rises() {
        let curve = srgb_curve();
        expect_that!(curve[0], eq(0));
        expect_that!(curve[CURVE_SIZE - 1], eq(255));
        expect_that!(curve.windows(2).all(|w| w[0] <= w[1]), eq(true));
        // Linear one half encodes to 0.7354 of full scale: 188.
        expect_that!(curve[CURVE_SIZE / 2], eq(188));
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
