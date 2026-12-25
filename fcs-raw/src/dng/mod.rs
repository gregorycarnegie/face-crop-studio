//! DNG files (Adobe DNG specification 1.7): the full-resolution image's samples and the
//! tags needed to develop them. Every read and size is checked: the file is untrusted.

mod colour;
mod layout;
pub(crate) mod opcodes;
mod superccd;
#[cfg(test)]
pub(crate) mod tests;

pub(crate) use layout::{Layout, read_tiles};

use crate::develop::DNG_TONE_CURVE;
use crate::develop::demosaic::Cfa;
use crate::geometry::{self, Rect};
use crate::raw::{Black, Raw};
use crate::tiff::tags::*;
use crate::tiff::{Ifd, Tiff};
use crate::{Error, Result};
use colour::{colour, look_and_tone};
use rayon::prelude::*;

pub(crate) const NEW_SUBFILE_TYPE: u16 = 254;
pub(crate) const PLANAR_CONFIGURATION: u16 = 284;
pub(crate) const SAMPLE_FORMAT: u16 = 339;
pub(crate) const DNG_VERSION: u16 = 50706;
pub(crate) const UNIQUE_CAMERA_MODEL: u16 = 50708;
pub(crate) const CFA_LAYOUT: u16 = 50711;
pub(crate) const LINEARIZATION_TABLE: u16 = 50712;
pub(crate) const BLACK_LEVEL_REPEAT_DIM: u16 = 50713;
pub(crate) const BLACK_LEVEL_DELTA_H: u16 = 50715;
pub(crate) const BLACK_LEVEL_DELTA_V: u16 = 50716;
pub(crate) const ACTIVE_AREA: u16 = 50829;
pub(crate) const BASELINE_EXPOSURE: u16 = 50730;
pub(crate) const BASELINE_EXPOSURE_OFFSET: u16 = 51109;
pub(crate) const OPCODE_LISTS: [u16; 3] = [51008, 51009, 51022];
pub(crate) const PREDICTOR: u16 = 317;

/// Whether `bytes` is a DNG: a TIFF whose first directory has DNGVersion.
pub(crate) fn is_dng(bytes: &[u8]) -> bool {
    Tiff::new(bytes)
        .and_then(|tiff| tiff.ifd(tiff.first_ifd).ok())
        .is_some_and(|ifd0| ifd0.has(DNG_VERSION))
}

/// Decode a DNG's full-resolution image, refusing images over `max_pixels`.
pub(crate) fn decode_within(bytes: &[u8], max_pixels: usize) -> Result<Raw> {
    let tiff =
        Tiff::new(bytes).ok_or_else(|| Error::Unrecognized("not a TIFF-based file".into()))?;
    let ifd0 = tiff.ifd(tiff.first_ifd)?;
    if !ifd0.has(DNG_VERSION) {
        return Err(Error::Unrecognized(
            "not a DNG: the file has no DNGVersion tag".into(),
        ));
    }
    let raw = main_image(&tiff, &ifd0)?.ok_or("DNG has no full-resolution image")?;
    let [list1, list2, list3] = opcode_lists(&tiff, &raw)?;

    let photometric = tiff.uint(&raw, PHOTOMETRIC)?;
    let mut cpp = tiff.uint_or(&raw, SAMPLES_PER_PIXEL, 1)? as usize;
    match (photometric, cpp) {
        (CFA, 1 | 2) | (LINEAR_RAW, 1 | 3) => {}
        _ => {
            return Err(Error::Unsupported(format!(
                "DNG of photometric {photometric} with {cpp} samples per pixel is not supported"
            )));
        }
    }
    let bits = tiff.uint_or(&raw, BITS_PER_SAMPLE, 1)?;
    let float_predictor = match (tiff.uint_or(&raw, SAMPLE_FORMAT, 1)?, bits) {
        (1, _) => None,
        (3, 16 | 24 | 32) => match tiff.uint_or(&raw, PREDICTOR, 1)? {
            p @ 1 => Some(p),
            p if FLOAT_PREDICTORS.contains(&p) => Some(p),
            p => {
                return Err(Error::Unsupported(format!(
                    "floating-point DNG predictor {p} is not supported"
                )));
            }
        },
        (f, b) => {
            return Err(Error::Unsupported(format!(
                "DNG of sample format {f} at {b} bits is not supported"
            )));
        }
    };
    if cpp > 1 && tiff.uint_or(&raw, PLANAR_CONFIGURATION, 1)? != 1 {
        return Err(Error::Unsupported("planar DNG is not supported".into()));
    }
    if float_predictor.is_none() && !(1..=16).contains(&bits) {
        return Err(Error::Unsupported(format!(
            "DNG with {bits}-bit samples is not supported"
        )));
    }
    let width = tiff.uint(&raw, IMAGE_WIDTH)?;
    let height = tiff.uint(&raw, IMAGE_LENGTH)?;
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 || w.saturating_mul(h) > max_pixels {
        return Err(Error::size("DNG", w, h, max_pixels));
    }

    let table = tiff.get(&raw, LINEARIZATION_TABLE)?.unwrap_or_default();
    // A float's white is 1 unless the file says otherwise. Samples are kept as integers, so
    // a white too low to keep the detail is raised to 65535, the samples and black with it.
    let float_white = float_predictor.is_some() && table.is_empty();
    let mut scale = 1.0;
    if float_white {
        let white = per_sample(tiff.get(&raw, WHITE_LEVEL)?, cpp, 1.0)?;
        let top = white.into_iter().fold(1e-6, f32::max);
        if top < 8192.0 {
            scale = 65535.0 / top;
        }
    }

    let compression = tiff.uint_or(&raw, COMPRESSION, UNCOMPRESSED)?;
    let layout = Layout::of(&tiff, &raw, w, h, max_pixels)?;
    // DNG 1.0 writers coded the 32768 difference differently (see `jpeg::decode_lossless`).
    let version = tiff.get(&ifd0, DNG_VERSION)?.unwrap_or_default();
    let dng_1_0 = version
        .get(..2)
        .is_some_and(|v| v[0] < 1.0 || (v[0] == 1.0 && v[1] < 1.0));
    let mut data = read_tiles(
        &tiff,
        &layout,
        w,
        h,
        cpp,
        compression,
        bits,
        photometric,
        dng_1_0,
        float_predictor.map(|predictor| (predictor, scale)),
        // VC-5 lays its channels out by the filter; a bad filter is refused further on.
        (photometric == CFA)
            .then(|| cfa_pattern(&tiff, &raw).ok())
            .flatten(),
    )?;

    opcodes::apply(
        &list1,
        &mut opcodes::Stage {
            data: &mut data,
            width: w,
            cpp,
            area: (0, 0, w, h),
            cfa: None,
            levels: None,
        },
    )?;

    let mut white_default = if float_white {
        1.0
    } else {
        ((1u64 << bits.min(16)) - 1) as f32
    };
    if let Some(&last) = table.last() {
        let lut: Vec<u16> = table
            .iter()
            .map(|&v| v.clamp(0.0, 65535.0) as u16)
            .collect();
        let last = last.clamp(0.0, 65535.0) as u16;
        data.par_iter_mut()
            .with_min_len(1 << 14)
            .for_each(|v| *v = lut.get(*v as usize).copied().unwrap_or(last));
        // Without a WhiteLevel, white is the table's top, not the largest stored code.
        white_default = table.iter().copied().fold(0.0, f64::max) as f32;
    }

    let area = match tiff.get(&raw, ACTIVE_AREA)? {
        Some(v) if v.len() == 4 => {
            let [t, l, b, r] = [v[0], v[1], v[2], v[3]].map(|x| x as u32);
            geometry::active_area(width, height, t, l, b, r)
                .ok_or("DNG active area leaves the image")?
        }
        _ => (0, 0, width, height),
    };
    let crop = default_crop(&tiff, &raw, area)?;
    let cfa = if photometric == CFA {
        Some(cfa_pattern(&tiff, &raw)?)
    } else {
        None
    };
    let mut black = black_levels(&tiff, &raw, cpp, area)?;
    for levels in [&mut black.levels, &mut black.rows, &mut black.cols] {
        levels.iter_mut().for_each(|v| *v *= scale);
    }
    let mut white =
        per_sample(tiff.get(&raw, WHITE_LEVEL)?, cpp, white_default)?.map(|v| v * scale);
    let mut widened = 0.0;
    if cpp == 2 {
        widened = superccd::join(&mut data, w, &mut black, &mut white);
        cpp = 1;
    }
    let staggered = cfa.is_some() && tiff.uint_or(&raw, CFA_LAYOUT, 1)? == 2;
    if staggered && !(list2.is_empty() && list3.is_empty()) {
        return Err(Error::Unsupported(
            "opcodes on a staggered colour filter are not supported".into(),
        ));
    }
    // Lists 2 and 3 work on the active area mapped to 0..1; list 3 per colour plane.
    let mut warp = None;
    for (list, planes) in [(&list2, None), (&list3, cfa)] {
        let (x, y, aw, ah) = area;
        warp = opcodes::apply(
            list,
            &mut opcodes::Stage {
                data: &mut data,
                width: w,
                cpp,
                area: (x as usize, y as usize, aw as usize, ah as usize),
                cfa: planes,
                levels: Some((&black, white)),
            },
        )?
        .or(warp);
    }
    let (xyz_to_cam, neutral, hue_sat_map) = if cpp == 1 && cfa.is_none() {
        (None, [1.0; 3], None)
    } else {
        colour(&tiff, &ifd0)?
    };
    let (look_table, tone_curve) = if cpp == 1 && cfa.is_none() {
        (None, None)
    } else {
        look_and_tone(&tiff, &ifd0)?
    };
    // A camera image whose profile has no tone curve is toned as Adobe's renderer tones
    // it; a linear DNG, usually rendered already, is left as it is.
    let tone_curve = tone_curve.or_else(|| cfa.map(|_| DNG_TONE_CURVE.to_vec()));
    // Held to 16 EV either way: a crafted value would otherwise overflow the gain.
    let ev = |tag| -> Result<f32> {
        Ok(match tiff.get(&ifd0, tag)?.as_deref() {
            Some(&[v, ..]) if v.is_finite() => v.clamp(-16.0, 16.0) as f32,
            _ => 0.0,
        })
    };
    let mut exposure = (ev(BASELINE_EXPOSURE)? + ev(BASELINE_EXPOSURE_OFFSET)?).clamp(-16.0, 16.0);
    // Blackmagic's cameras ask for +2 to +4 EV on data already well exposed.
    let model = tiff.bytes_of(&ifd0, UNIQUE_CAMERA_MODEL).ok().flatten();
    if model.is_some_and(|m| m.starts_with(b"Blackmagic")) {
        exposure = exposure.min(1.0);
    }
    exposure += widened;
    let orientation = tiff.uint_or(&ifd0, ORIENTATION, 1)?;
    let mut raw = Raw {
        width: w,
        height: h,
        cpp,
        data,
        cfa,
        active_area: area,
        crop,
        black,
        white,
        neutral,
        xyz_to_cam,
        hue_sat_map,
        look_table,
        tone_curve,
        exposure,
        warp,
        orientation: if (1..=8).contains(&orientation) {
            orientation as u16
        } else {
            1
        },
        partial: false,
    };
    if staggered {
        superccd::turn(&mut raw)?;
    }
    Ok(raw)
}

/// The full-resolution image: IFD0 or one of its SubIFDs, whichever has NewSubFileType 0.
fn main_image(tiff: &Tiff, ifd0: &Ifd) -> Result<Option<Ifd>> {
    let is_main = |ifd: &Ifd| -> Result<bool> {
        Ok(tiff.uint_or(ifd, NEW_SUBFILE_TYPE, 0)? == 0 && ifd.has(IMAGE_WIDTH))
    };
    if is_main(ifd0)? {
        return Ok(Some(ifd0.clone()));
    }
    for offset in tiff.get(ifd0, SUB_IFDS)?.unwrap_or_default() {
        let sub = tiff.ifd(offset as usize)?;
        if is_main(&sub)? {
            return Ok(Some(sub));
        }
    }
    Ok(None)
}

/// The colour filter: a 2x2 Bayer pattern, or any other of red, green and blue up to 6x6
/// (X-Trans), or a SuperCCD's staggered one. Four-colour filters are refused.
fn cfa_pattern(tiff: &Tiff, raw: &Ifd) -> Result<Cfa> {
    let dim = tiff.get(raw, CFA_REPEAT_PATTERN_DIM)?.unwrap_or_default();
    let (rows, cols) = match dim[..] {
        [r, c] if (1.0..=6.0).contains(&r) && (1.0..=6.0).contains(&c) => (r as usize, c as usize),
        _ => {
            return Err(Error::Unsupported(
                "only colour filters up to 6x6 are supported".into(),
            ));
        }
    };
    let pattern = tiff
        .bytes_of(raw, CFA_PATTERN)?
        .ok_or("DNG lacks its CFAPattern")?;
    match tiff.uint_or(raw, CFA_LAYOUT, 1)? {
        1 => {}
        2 if superccd::is_staggered(rows, cols, pattern) => {}
        _ => {
            return Err(Error::Unsupported(
                "only rectangular and SuperCCD colour filters are supported".into(),
            ));
        }
    }
    if (rows, cols) != (2, 2) {
        return Cfa::new(cols, rows, pattern).ok_or_else(|| {
            Error::Unsupported(format!(
                "CFA pattern {pattern:?} is not red, green and blue"
            ))
        });
    }
    let cfa: [u8; 4] = pattern
        .try_into()
        .map_err(|_| "DNG CFAPattern is not 2x2")?;
    // A Bayer filter: one red, one blue, and greens on a diagonal.
    let mut sorted = cfa;
    sorted.sort_unstable();
    let greens_diagonal = cfa[0] == 1 && cfa[3] == 1 || cfa[1] == 1 && cfa[2] == 1;
    if sorted != [0, 1, 1, 2] || !greens_diagonal {
        return Err(Error::Unsupported(format!(
            "CFA pattern {cfa:?} is not a Bayer filter"
        )));
    }
    Ok(Cfa::bayer(cfa))
}

/// The three opcode lists, each holding the opcodes fcs-raw reads (see [`opcodes::parse`]).
fn opcode_lists<'a>(tiff: &Tiff<'a>, raw: &Ifd) -> Result<[Vec<opcodes::Opcode<'a>>; 3]> {
    let list = |n: usize| -> Result<Vec<opcodes::Opcode<'a>>> {
        let bytes = tiff.bytes_of(raw, OPCODE_LISTS[n])?.unwrap_or_default();
        opcodes::parse(bytes, n + 1)
    };
    Ok([list(0)?, list(1)?, list(2)?])
}

fn default_crop(tiff: &Tiff, raw: &Ifd, area: Rect) -> Result<Rect> {
    let full = (0, 0, area.2, area.3);
    // Each tag has its own default: the origin (0, 0), the size the whole area.
    let origin = tiff.get(raw, DEFAULT_CROP_ORIGIN)?.unwrap_or(vec![0.0; 2]);
    let size = tiff
        .get(raw, DEFAULT_CROP_SIZE)?
        .unwrap_or(vec![f64::from(area.2), f64::from(area.3)]);
    if origin.len() != 2 || size.len() != 2 {
        return Ok(full);
    }
    let [x, y, w, h] = [origin[0], origin[1], size[0], size[1]].map(|v| v.max(0.0).round() as u32);
    Ok(geometry::default_crop(area.2, area.3, x, y, w, h).unwrap_or(full))
}

/// `values` as one per sample: one value is shared, `cpp` values are taken, absence is
/// `default`.
fn per_sample(values: Option<Vec<f64>>, cpp: usize, default: f32) -> Result<[f32; 3]> {
    match values.as_deref() {
        None | Some([]) => Ok([default; 3]),
        Some(&[v]) => Ok([v as f32; 3]),
        // Two or three samples reach here: one is the arm above.
        Some(v) if v.len() == cpp => Ok(std::array::from_fn(|s| v[s.min(cpp - 1)] as f32)),
        Some(v) => Err(format!("DNG level lists {} values for {cpp} samples", v.len()).into()),
    }
}

fn black_levels(tiff: &Tiff, raw: &Ifd, cpp: usize, area: Rect) -> Result<Black> {
    let dim = tiff.get(raw, BLACK_LEVEL_REPEAT_DIM)?.unwrap_or_default();
    let repeat = match dim[..] {
        [r, c] if r >= 1.0 && c >= 1.0 => (r as usize, c as usize),
        _ => (1, 1),
    };
    let n = repeat.0.saturating_mul(repeat.1).saturating_mul(cpp);
    let levels: Vec<f32> = match tiff.get(raw, BLACK_LEVEL)? {
        None => vec![0.0; cpp],
        Some(v) if v.len() == n => v.iter().map(|&x| x as f32).collect(),
        Some(v) if v.len() == 1 => vec![v[0] as f32; cpp],
        Some(v) => {
            return Err(
                format!("DNG lists {} black levels where {n} were expected", v.len()).into(),
            );
        }
    };
    let repeat = if levels.len() == n { repeat } else { (1, 1) };
    let deltas = |tag, len: u32| -> Result<Vec<f32>> {
        Ok(match tiff.get(raw, tag)? {
            Some(v) if v.len() == len as usize => v.iter().map(|&x| x as f32).collect(),
            _ => Vec::new(),
        })
    };
    Ok(Black {
        repeat,
        levels,
        rows: deltas(BLACK_LEVEL_DELTA_V, area.3)?,
        cols: deltas(BLACK_LEVEL_DELTA_H, area.2)?,
    })
}
