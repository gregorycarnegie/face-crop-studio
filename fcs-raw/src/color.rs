//! Colour: 3x3 matrices, Bradford adaptation, camera to sRGB, and the sRGB transfer curve.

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

const D65: [f32; 3] = [0.950_47, 1.0, 1.088_83];

pub fn mul(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| a[r][k] * b[k][c]).sum()))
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
        23 => [0.964_22, 1.0, 0.825_21],     // D50
        _ => return None,
    })
}

/// `xyz_to_cam`, calibrated under `illuminant`, made to take XYZ under D65 by Bradford
/// adaptation; unchanged when the illuminant is D65 or not a standard one.
pub fn adapt_to_d65(xyz_to_cam: &Matrix, illuminant: u32) -> Matrix {
    let Some(white) = white_of(illuminant).filter(|w| *w != D65) else {
        return *xyz_to_cam;
    };
    let Some(back) = inverse(&BRADFORD) else {
        return *xyz_to_cam;
    };
    let (from, to) = (apply(&BRADFORD, D65), apply(&BRADFORD, white));
    let scale: Matrix = std::array::from_fn(|r| {
        std::array::from_fn(|c| if r == c { to[r] / from[r] } else { 0.0 })
    });
    // D65 XYZ to the calibration illuminant's XYZ, then the camera.
    mul(xyz_to_cam, &mul(&back, &mul(&scale, &BRADFORD)))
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

    #[gtest]
    fn d65_and_unknown_illuminants_are_left_alone_and_others_adapted() {
        let m = [[0.9, -0.2, -0.1], [-0.4, 1.2, 0.2], [-0.05, 0.2, 0.6]];
        expect_that!(adapt_to_d65(&m, 21), eq(m));
        expect_that!(adapt_to_d65(&m, 0), eq(m));
        // Adapted to D65, a D65 white reaches the camera as A's white did before.
        let adapted = adapt_to_d65(&m, 17);
        let a = apply(&m, white_of(17).unwrap());
        let got = apply(&adapted, D65);
        // Bradford maps whites up to a common luminance scale.
        let ratio = got[1] / a[1];
        for k in 0..3 {
            expect_that!(got[k], near(a[k] * ratio, 1e-3));
        }
    }

    #[test]
    fn bradford_matches_the_published_d65_to_d50_matrix() {
        // Lindbloom's Bradford D65 -> D50 matrix (brucelindbloom.com, "Chromatic Adaptation").
        let reference = [
            [1.047_811_2, 0.022_886_6, -0.050_127],
            [0.029_542_4, 0.990_484_4, -0.017_049_1],
            [-0.009_234_5, 0.015_043_6, 0.752_131_6],
        ];
        // A camera calibrated under D50 that sees XYZ itself: adapted, it takes D65 XYZ to D50.
        assert!(close(&adapt_to_d65(&IDENTITY, 23), &reference));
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
    }
}
