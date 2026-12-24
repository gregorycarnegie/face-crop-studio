//! A DNG's colour: its matrices blended for the shot, its neutral, and its profile's maps and
//! tone curve.

use crate::Result;
use crate::develop::color::{self, HueSatMap, IDENTITY};
use crate::tiff::{Ifd, Tiff};

pub(crate) const COLOR_MATRIX: [u16; 2] = [50721, 50722];
pub(crate) const CAMERA_CALIBRATION: [u16; 2] = [50723, 50724];
pub(crate) const ANALOG_BALANCE: u16 = 50727;
pub(crate) const AS_SHOT_NEUTRAL: u16 = 50728;
pub(crate) const AS_SHOT_WHITE_XY: u16 = 50729;
pub(crate) const CALIBRATION_ILLUMINANT: [u16; 2] = [50778, 50779];
pub(crate) const FORWARD_MATRIX: [u16; 2] = [50964, 50965];
pub(crate) const PROFILE_HUE_SAT_MAP_DIMS: u16 = 50937;
pub(crate) const PROFILE_HUE_SAT_MAP_DATA: [u16; 2] = [50938, 50939];
pub(crate) const PROFILE_HUE_SAT_MAP_ENCODING: u16 = 51107;
pub(crate) const PROFILE_TONE_CURVE: u16 = 50940;
pub(crate) const PROFILE_LOOK_TABLE_DIMS: u16 = 50981;
pub(crate) const PROFILE_LOOK_TABLE_DATA: u16 = 50982;
pub(crate) const PROFILE_LOOK_TABLE_ENCODING: u16 = 51108;
/// Hue/saturation map divisions refused beyond: Adobe's profiles use a few thousand.
pub(crate) const MAX_MAP_DIVISIONS: usize = 1 << 20;

pub(crate) type Matrix = [[f32; 3]; 3];

pub(crate) fn matrix(values: &[f64]) -> Option<Matrix> {
    (values.len() == 9)
        .then(|| std::array::from_fn(|r| std::array::from_fn(|c| values[r * 3 + c] as f32)))
}

/// A tone curve's (input, output) points.
pub(crate) type Points = Vec<[f32; 2]>;

/// The profile's look table and tone curve, when each is usable.
pub(crate) fn look_and_tone(
    tiff: &Tiff,
    ifd0: &Ifd,
) -> Result<(Option<HueSatMap>, Option<Points>)> {
    let look = match map_shape(
        tiff,
        ifd0,
        PROFILE_LOOK_TABLE_DIMS,
        PROFILE_LOOK_TABLE_ENCODING,
    )? {
        Some((divisions, srgb_value)) => map_entries(
            tiff,
            ifd0,
            PROFILE_LOOK_TABLE_DATA,
            divisions.iter().product(),
        )?
        .map(|entries| HueSatMap {
            divisions,
            srgb_value,
            entries,
        }),
        None => None,
    };
    // At least two points, rising strictly in x from 0 to 1, all finite.
    let tone = tiff.get(ifd0, PROFILE_TONE_CURVE)?.and_then(|v| {
        let (points, rest) = v.as_chunks::<2>();
        let points: Vec<[f32; 2]> = points.iter().map(|p| p.map(|x| x as f32)).collect();
        let usable = rest.is_empty()
            && points.len() >= 2
            && points.iter().flatten().all(|x| x.is_finite())
            && points.windows(2).all(|w| w[0][0] < w[1][0])
            && points[0][0] == 0.0
            && points[points.len() - 1][0] == 1.0;
        usable.then_some(points)
    });
    Ok((look, tone))
}

/// One colour calibration: its illuminant's colour temperature, its ColorMatrix,
/// CameraCalibration and ForwardMatrix, and its hue/saturation map's entries.
pub(crate) struct Calibration {
    kelvin: f32,
    cm: Matrix,
    cc: Matrix,
    fm: Option<Matrix>,
    map: Option<Vec<[f32; 3]>>,
}

/// A hue/saturation map's or look table's divisions (tag `dims`) and value encoding (tag
/// `encoding`), when they make a usable table.
pub(crate) fn map_shape(
    tiff: &Tiff,
    ifd0: &Ifd,
    dims: u16,
    encoding: u16,
) -> Result<Option<([usize; 3], bool)>> {
    let dims = match tiff.get(ifd0, dims)?.as_deref() {
        Some(&[h, s]) => [h, s, 1.0],
        Some(&[h, s, v]) => [h, s, v],
        _ => return Ok(None),
    }
    .map(|d| d as usize);
    let usable = dims[0] >= 1
        && dims[1] >= 2
        && dims[2] >= 1
        && dims[0]
            .checked_mul(dims[1])
            .and_then(|n| n.checked_mul(dims[2]))
            .is_some_and(|n| n <= MAX_MAP_DIVISIONS);
    let srgb = tiff.uint_or(ifd0, encoding, 0)? == 1;
    Ok(usable.then_some((dims, srgb)))
}

/// A map table of `divisions` entries, when it has them all and every one is finite with
/// non-negative scales.
pub(crate) fn map_entries(
    tiff: &Tiff,
    ifd0: &Ifd,
    tag: u16,
    divisions: usize,
) -> Result<Option<Vec<[f32; 3]>>> {
    let fine = |e: &[f32; 3]| e.iter().all(|x| x.is_finite()) && e[1] >= 0.0 && e[2] >= 0.0;
    Ok(tiff
        .get(ifd0, tag)?
        .filter(|v| v.len() == divisions * 3)
        .map(|v| -> Vec<[f32; 3]> {
            let (entries, _) = v.as_chunks::<3>();
            entries.iter().map(|e| e.map(|x| x as f32)).collect()
        })
        .filter(|entries| entries.iter().all(fine)))
}

/// Three positive values, or `None`.
pub(crate) fn positive(values: Option<Vec<f64>>) -> Option<[f32; 3]> {
    values
        .filter(|v| v.len() == 3 && v.iter().all(|&x| x > 0.0))
        .map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
}

/// XYZ (D65) to camera, and the camera neutral, mapped as chapter 6 of the DNG specification
/// maps camera colour. The two calibrations are interpolated by inverse colour temperature
/// at the shot's white, found from AsShotNeutral by iteration or given by AsShotWhiteXY;
/// AnalogBalance and CameraCalibration are applied. The ForwardMatrix is used when every
/// calibration taken has one; otherwise the matrix is adapted (Bradford) from the shot's
/// white to D65. The hue/saturation maps are blended alike, for develop to apply. A calibration under a non-standard illuminant is used only when there is no
/// standard one, and is read as D65's (Adobe's linear DNG exports). A shot without either
/// as-shot tag is read as lit by D65.
/// shortcut: CameraCalibration is applied whatever its signature, and DNG 1.6's third
/// illuminant is unread; check CameraCalibrationSignature and read IlluminantData when
/// files need them.
pub(crate) fn colour(
    tiff: &Tiff,
    ifd0: &Ifd,
) -> Result<(Option<Matrix>, [f32; 3], Option<HueSatMap>)> {
    let read =
        |tag| -> Result<Option<Matrix>> { Ok(tiff.get(ifd0, tag)?.as_deref().and_then(matrix)) };
    let shape = map_shape(
        tiff,
        ifd0,
        PROFILE_HUE_SAT_MAP_DIMS,
        PROFILE_HUE_SAT_MAP_ENCODING,
    )?;
    let mut found = Vec::new();
    for i in 0..2 {
        let Some(cm) = read(COLOR_MATRIX[i])? else {
            continue;
        };
        let white = color::white_of(tiff.uint_or(ifd0, CALIBRATION_ILLUMINANT[i], 0)?);
        let calibration = Calibration {
            kelvin: color::temperature(white.unwrap_or(color::D65)),
            cm,
            cc: read(CAMERA_CALIBRATION[i])?.unwrap_or(IDENTITY),
            fm: read(FORWARD_MATRIX[i])?,
            map: match shape {
                Some((d, _)) => {
                    map_entries(tiff, ifd0, PROFILE_HUE_SAT_MAP_DATA[i], d.iter().product())?
                }
                None => None,
            },
        };
        found.push((white.is_some(), calibration));
    }
    let as_shot = positive(tiff.get(ifd0, AS_SHOT_NEUTRAL)?);
    let standard: Vec<&Calibration> = found.iter().filter(|f| f.0).map(|f| &f.1).collect();
    let (one, two) = match (standard.as_slice(), found.first()) {
        (&[a, b], _) => (a, b),
        (&[a], _) => (a, a),
        (_, Some((_, a))) => (a, a),
        (_, None) => return Ok((None, as_shot.unwrap_or([1.0; 3]), None)),
    };

    let ab = color::diag(
        tiff.get(ifd0, ANALOG_BALANCE)
            .ok()
            .flatten()
            .filter(|v| v.len() == 3)
            .map_or([1.0; 3], |v| [v[0] as f32, v[1] as f32, v[2] as f32]),
    );
    // At a white of chromaticity `xy`: XYZ to camera, AnalogBalance times CameraCalibration,
    // the ForwardMatrix, and the weight of calibration one.
    let at = |xy: [f32; 2]| {
        let g = color::weight(
            color::temperature(color::xy_to_xyz(xy)),
            one.kelvin,
            two.kelvin,
        );
        let abcc = color::mul(&ab, &color::lerp(&one.cc, &two.cc, g));
        let fm = one.fm.zip(two.fm).map(|(a, b)| color::lerp(&a, &b, g));
        (
            color::mul(&abcc, &color::lerp(&one.cm, &two.cm, g)),
            abcc,
            fm,
            g,
        )
    };
    // The neutral a white of chromaticity `xy` gives, when it is a usable one.
    let lit_by = |xy: [f32; 2]| {
        let neutral = color::apply(&at(xy).0, color::xy_to_xyz(xy));
        neutral.iter().all(|&v| v > 0.0).then_some((xy, neutral))
    };
    let shot = match as_shot {
        Some(neutral) => {
            // The white whose XYZ the interpolated matrix takes to the neutral: 30 steps from
            // D50, far more than it takes to settle.
            let mut xy = color::D50_XY;
            for _ in 0..30 {
                let Some(next) = color::inverse(&at(xy).0)
                    .and_then(|m| color::xyz_to_xy(color::apply(&m, neutral)))
                else {
                    break;
                };
                xy = next;
            }
            Some((xy, neutral))
        }
        None => tiff
            .get(ifd0, AS_SHOT_WHITE_XY)?
            .filter(|v| v.len() == 2 && v[1] > 0.0)
            .and_then(|v| lit_by([v[0] as f32, v[1] as f32])),
    };
    let (xy, neutral) = shot
        .or_else(|| lit_by(color::D65_XY))
        .unwrap_or((color::D65_XY, [1.0; 3]));

    let (xyz_to_cam, abcc, fm, g) = at(xy);
    // With a ForwardMatrix, camera to XYZ (D50) is FM * D * inverse(AB * CC), D scaling the
    // reference neutral to one; the inverse, taking D65 XYZ, is XYZ (D65) to camera.
    let forward = fm.and_then(|fm| {
        let back = color::inverse(&abcc)?;
        let reference = color::apply(&back, neutral);
        if reference.iter().any(|&r| r <= 0.0) {
            return None;
        }
        let to_d50 = color::mul(
            &color::mul(&fm, &color::diag(reference.map(|r| 1.0 / r))),
            &back,
        );
        Some(color::mul(
            &color::inverse(&to_d50)?,
            &color::adapt(color::D65, color::D50),
        ))
    });
    let xyz_to_cam = forward.unwrap_or_else(|| {
        color::mul(&xyz_to_cam, &color::adapt(color::D65, color::xy_to_xyz(xy)))
    });
    // Both calibrations' maps blended by the same weight, or whichever one there is.
    let entries = match (&one.map, &two.map) {
        (Some(a), Some(b)) => Some(
            a.iter()
                .zip(b)
                .map(|(a, b)| std::array::from_fn(|k| a[k] * g + b[k] * (1.0 - g)))
                .collect(),
        ),
        (a, b) => a.clone().or_else(|| b.clone()),
    };
    let hue_sat_map = shape
        .zip(entries)
        .map(|((divisions, srgb_value), entries)| HueSatMap {
            divisions,
            srgb_value,
            entries,
        });
    Ok((Some(xyz_to_cam), neutral, hue_sat_map))
}
