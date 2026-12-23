//! DNG files (Adobe DNG specification 1.7): the full-resolution image's samples and the
//! tags needed to develop them. Every read and size is checked: the file is untrusted.

use crate::color::{self, HueSatMap, IDENTITY};
use crate::demosaic::Cfa;
use crate::geometry::{self, Rect};
use crate::opcodes::{self, Warp};
use crate::tiff::{Ifd, Tiff};
use crate::{Result, inflate, jpeg, packed, tiles, vc5};
use rayon::prelude::*;

const NEW_SUBFILE_TYPE: u16 = 254;
const IMAGE_WIDTH: u16 = 256;
const IMAGE_LENGTH: u16 = 257;
const BITS_PER_SAMPLE: u16 = 258;
const COMPRESSION: u16 = 259;
const PHOTOMETRIC: u16 = 262;
const STRIP_OFFSETS: u16 = 273;
const ORIENTATION: u16 = 274;
const SAMPLES_PER_PIXEL: u16 = 277;
const ROWS_PER_STRIP: u16 = 278;
const STRIP_BYTE_COUNTS: u16 = 279;
const PLANAR_CONFIGURATION: u16 = 284;
const TILE_WIDTH: u16 = 322;
const TILE_LENGTH: u16 = 323;
const TILE_OFFSETS: u16 = 324;
const TILE_BYTE_COUNTS: u16 = 325;
const SUB_IFDS: u16 = 330;
const SAMPLE_FORMAT: u16 = 339;
const CFA_REPEAT_PATTERN_DIM: u16 = 33421;
const CFA_PATTERN: u16 = 33422;
const DNG_VERSION: u16 = 50706;
const CFA_LAYOUT: u16 = 50711;
const LINEARIZATION_TABLE: u16 = 50712;
const BLACK_LEVEL_REPEAT_DIM: u16 = 50713;
const BLACK_LEVEL: u16 = 50714;
const BLACK_LEVEL_DELTA_H: u16 = 50715;
const BLACK_LEVEL_DELTA_V: u16 = 50716;
const WHITE_LEVEL: u16 = 50717;
const DEFAULT_CROP_ORIGIN: u16 = 50719;
const DEFAULT_CROP_SIZE: u16 = 50720;
const COLOR_MATRIX: [u16; 2] = [50721, 50722];
const CAMERA_CALIBRATION: [u16; 2] = [50723, 50724];
const ANALOG_BALANCE: u16 = 50727;
const AS_SHOT_NEUTRAL: u16 = 50728;
const AS_SHOT_WHITE_XY: u16 = 50729;
const CALIBRATION_ILLUMINANT: [u16; 2] = [50778, 50779];
const ACTIVE_AREA: u16 = 50829;
const FORWARD_MATRIX: [u16; 2] = [50964, 50965];
const PROFILE_HUE_SAT_MAP_DIMS: u16 = 50937;
const PROFILE_HUE_SAT_MAP_DATA: [u16; 2] = [50938, 50939];
const PROFILE_HUE_SAT_MAP_ENCODING: u16 = 51107;
const PROFILE_TONE_CURVE: u16 = 50940;
const BASELINE_EXPOSURE: u16 = 50730;
const BASELINE_EXPOSURE_OFFSET: u16 = 51109;
const PROFILE_LOOK_TABLE_DIMS: u16 = 50981;
const PROFILE_LOOK_TABLE_DATA: u16 = 50982;
const PROFILE_LOOK_TABLE_ENCODING: u16 = 51108;
/// Hue/saturation map divisions refused beyond: Adobe's profiles use a few thousand.
const MAX_MAP_DIVISIONS: usize = 1 << 20;
const OPCODE_LISTS: [u16; 3] = [51008, 51009, 51022];

const CFA: u32 = 32803;
const LINEAR_RAW: u32 = 34892;
const UNCOMPRESSED: u32 = 1;
const LOSSLESS_JPEG: u32 = 7;
const LOSSY_JPEG: u32 = 34892;
/// DNG 1.7's JPEG XL.
const JPEG_XL: u32 = 52546;
const DEFLATE: u32 = 8;
const PREDICTOR: u16 = 317;
/// Floating-point byte-plane differencing (TIFF Technote 3), of neighbouring pixels or,
/// in DNG 1.4, of every second or fourth.
const FLOAT_PREDICTORS: [u32; 3] = [3, 34894, 34895];

/// Refuse absurd dimensions before allocating: the largest pixel-shift cameras are ~400 MP.
pub const MAX_PIXELS: usize = 600_000_000;

/// A decoded RAW image: the sensor's samples and how to develop them.
#[derive(Clone, Debug)]
pub struct Raw {
    /// Stored width in pixels.
    pub width: usize,
    /// Stored height in pixels.
    pub height: usize,
    /// Samples per pixel: 1 for a colour filter array or a monochrome sensor, 3 for linear
    /// (already demosaiced) RGB.
    pub cpp: usize,
    /// The samples, row by row and interleaved, with any linearization table applied.
    pub data: Vec<u16>,
    /// The colour filter, from the active area's top-left corner; `None` for linear RGB
    /// or monochrome.
    pub cfa: Option<Cfa>,
    /// The sensor's active area, in stored pixels.
    pub active_area: Rect,
    /// The default crop, inside the active area and relative to its corner.
    pub crop: Rect,
    /// Black levels, relative to the active area's corner.
    pub black: Black,
    /// White level per sample.
    pub white: [f32; 3],
    /// The camera's neutral (as-shot white) per camera channel.
    pub neutral: [f32; 3],
    /// XYZ (under D65) to camera colour, when the file has a colour matrix.
    pub xyz_to_cam: Option<[[f32; 3]; 3]>,
    /// The colour profile's hue/saturation/value map, blended for the shot, when it has one.
    pub hue_sat_map: Option<HueSatMap>,
    /// The colour profile's look table, applied after the hue/saturation map.
    pub look_table: Option<HueSatMap>,
    /// The colour profile's tone curve: linear (input, output) points from (0, 0) to (1, 1).
    pub tone_curve: Option<Vec<[f32; 2]>>,
    /// The exposure to develop at, in EV: BaselineExposure plus the profile's
    /// BaselineExposureOffset. Set it before [`Raw::develop`] to override what the file
    /// asks for: `0.0` develops as LibRaw and rawler do, and `exposure.min(1.0)` tames the
    /// +2 to +4 EV some cinema cameras (Blackmagic) declare on data already well exposed.
    pub exposure: f32,
    /// A lens distortion correction to apply after demosaicing (the DNG's
    /// WarpRectilinear opcode), if the file asks for one.
    pub warp: Option<Warp>,
    /// EXIF orientation, 1 to 8.
    pub orientation: u16,
    /// True when the file is damaged and only part of the image could be read: the rest
    /// is filled with zeros, which develop to black. Worth telling the user.
    pub partial: bool,
}

/// Black levels: a repeating pattern plus per-row and per-column deltas.
#[derive(Clone, Debug, Default)]
pub struct Black {
    /// The pattern's rows and columns (BlackLevelRepeatDim).
    pub repeat: (usize, usize),
    /// `rows * cols * cpp` levels, row by row, then column, then sample.
    pub levels: Vec<f32>,
    /// Added per active-area row (BlackLevelDeltaV); empty when absent.
    pub rows: Vec<f32>,
    /// Added per active-area column (BlackLevelDeltaH); empty when absent.
    pub cols: Vec<f32>,
}

impl Black {
    /// The black level of sample `s` at active-area row `row`, column `col`.
    pub fn at(&self, row: usize, col: usize, s: usize, cpp: usize) -> f32 {
        self.base(row, col, s, cpp) + self.cols.get(col).copied().unwrap_or(0.0)
    }

    /// [`Black::at`] without the column's delta: columns [`Black::repeat`] apart share it.
    pub(crate) fn base(&self, row: usize, col: usize, s: usize, cpp: usize) -> f32 {
        let (rr, rc) = self.repeat;
        let base = self.levels[((row % rr) * rc + col % rc) * cpp + s];
        base + self.rows.get(row).copied().unwrap_or(0.0)
    }

    /// [`Black::at`] along row `row`, a column to each of `out` from `from` on, without a
    /// division each.
    pub(crate) fn row(&self, row: usize, from: usize, s: usize, cpp: usize, out: &mut [f32]) {
        let mut done = self.repeat.1.min(out.len());
        for (col, o) in out[..done].iter_mut().enumerate() {
            *o = self.base(row, from + col, s, cpp);
        }
        while done < out.len() {
            let more = done.min(out.len() - done);
            out.copy_within(..more, done);
            done += more;
        }
        for (o, across) in out.iter_mut().zip(self.cols.iter().skip(from)) {
            *o += across;
        }
    }
}

/// Whether `bytes` is a DNG: a TIFF whose first directory has DNGVersion.
pub(crate) fn is_dng(bytes: &[u8]) -> bool {
    Tiff::new(bytes)
        .and_then(|tiff| tiff.ifd(tiff.first_ifd).ok())
        .is_some_and(|ifd0| ifd0.has(DNG_VERSION))
}

/// Decode a DNG's full-resolution image, refusing images over `max_pixels`.
pub(crate) fn decode_within(bytes: &[u8], max_pixels: usize) -> Result<Raw> {
    let tiff = Tiff::new(bytes).ok_or("not a TIFF-based file")?;
    let ifd0 = tiff.ifd(tiff.first_ifd)?;
    if !ifd0.has(DNG_VERSION) {
        return Err("not a DNG: the file has no DNGVersion tag".into());
    }
    let raw = main_image(&tiff, &ifd0)?.ok_or("DNG has no full-resolution image")?;
    let [list1, list2, list3] = opcode_lists(&tiff, &raw)?;

    let photometric = tiff.uint(&raw, PHOTOMETRIC)?;
    let cpp = tiff.uint_or(&raw, SAMPLES_PER_PIXEL, 1)? as usize;
    match (photometric, cpp) {
        (CFA, 1) | (LINEAR_RAW, 1 | 3) => {}
        _ => {
            return Err(format!(
                "DNG of photometric {photometric} with {cpp} samples per pixel is not supported"
            )
            .into());
        }
    }
    let bits = tiff.uint_or(&raw, BITS_PER_SAMPLE, 1)?;
    // shortcut: floats are taken in stored units (the corpus's are, white 15488); a DNG
    // normalised to 0..1 would round to two levels: scale by its WhiteLevel if one turns up.
    let float = match (tiff.uint_or(&raw, SAMPLE_FORMAT, 1)?, bits) {
        (1, _) => None,
        (3, 16 | 24 | 32) => match tiff.uint_or(&raw, PREDICTOR, 1)? {
            p @ 1 => Some(p),
            p if FLOAT_PREDICTORS.contains(&p) => Some(p),
            p => return Err(format!("floating-point DNG predictor {p} is not supported").into()),
        },
        (f, b) => {
            return Err(format!("DNG of sample format {f} at {b} bits is not supported").into());
        }
    };
    if cpp > 1 && tiff.uint_or(&raw, PLANAR_CONFIGURATION, 1)? != 1 {
        return Err("planar DNG is not supported".into());
    }
    if float.is_none() && !(1..=16).contains(&bits) {
        return Err(format!("DNG with {bits}-bit samples is not supported").into());
    }
    let width = tiff.uint(&raw, IMAGE_WIDTH)?;
    let height = tiff.uint(&raw, IMAGE_LENGTH)?;
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 || w.saturating_mul(h) > max_pixels {
        return Err(format!("DNG has unsupported size {width}x{height}").into());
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
        float,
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

    let table = tiff.get(&raw, LINEARIZATION_TABLE)?.unwrap_or_default();
    let mut white_default = ((1u64 << bits.min(16)) - 1) as f32;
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
    let black = black_levels(&tiff, &raw, cpp, area)?;
    let white = per_sample(tiff.get(&raw, WHITE_LEVEL)?, cpp, white_default)?;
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
    let tone_curve = tone_curve.or_else(|| cfa.map(|_| DEFAULT_TONE_CURVE.to_vec()));
    // Held to 16 EV either way: a crafted value would otherwise overflow the gain.
    let ev = |tag| -> Result<f32> {
        Ok(match tiff.get(&ifd0, tag)?.as_deref() {
            Some(&[v, ..]) if v.is_finite() => v.clamp(-16.0, 16.0) as f32,
            _ => 0.0,
        })
    };
    let exposure = (ev(BASELINE_EXPOSURE)? + ev(BASELINE_EXPOSURE_OFFSET)?).clamp(-16.0, 16.0);
    let orientation = tiff.uint_or(&ifd0, ORIENTATION, 1)?;
    Ok(Raw {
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
    })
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
/// (X-Trans). Four-colour filters are refused.
fn cfa_pattern(tiff: &Tiff, raw: &Ifd) -> Result<Cfa> {
    let dim = tiff.get(raw, CFA_REPEAT_PATTERN_DIM)?.unwrap_or_default();
    let (rows, cols) = match dim[..] {
        [r, c] if (1.0..=6.0).contains(&r) && (1.0..=6.0).contains(&c) => (r as usize, c as usize),
        _ => return Err("only colour filters up to 6x6 are supported".into()),
    };
    if tiff.uint_or(raw, CFA_LAYOUT, 1)? != 1 {
        return Err("only rectangular colour filters are supported".into());
    }
    let pattern = tiff
        .bytes_of(raw, CFA_PATTERN)?
        .ok_or("DNG lacks its CFAPattern")?;
    if (rows, cols) != (2, 2) {
        return Cfa::new(cols, rows, pattern)
            .ok_or_else(|| format!("CFA pattern {pattern:?} is not red, green and blue").into());
    }
    let cfa: [u8; 4] = pattern
        .try_into()
        .map_err(|_| "DNG CFAPattern is not 2x2")?;
    // A Bayer filter: one red, one blue, and greens on a diagonal.
    let mut sorted = cfa;
    sorted.sort_unstable();
    let greens_diagonal = cfa[0] == 1 && cfa[3] == 1 || cfa[1] == 1 && cfa[2] == 1;
    if sorted != [0, 1, 1, 2] || !greens_diagonal {
        return Err(format!("CFA pattern {cfa:?} is not a Bayer filter").into());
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
        // Only three samples reach here: one is the arm above.
        Some(v) if v.len() == cpp => Ok(std::array::from_fn(|s| v[s] as f32)),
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

type Matrix = [[f32; 3]; 3];

fn matrix(values: &[f64]) -> Option<Matrix> {
    (values.len() == 9)
        .then(|| std::array::from_fn(|r| std::array::from_fn(|c| values[r * 3 + c] as f32)))
}

/// The tone curve for a camera image whose profile has none, fitted to Adobe's rendering
/// rather than copied from it: an Adobe-profiled Canon DNG's untoned development against
/// the preview Adobe embedded with default settings, in linear ProPhoto, each pixel's
/// largest and smallest channels as pairs (the tone keeps hue), medians in 12 bins even in
/// the square root, made to rise. It took that preview from 19.4 to 6.5 levels away on
/// average (9.4 on a half held out of the fit). Above 0.45 the preview clipped, so the
/// shoulder to (1, 1) is the spline's. shortcut: one scene; refit over more Adobe-converted
/// DNGs, with the same method, as they turn up.
pub(crate) const DEFAULT_TONE_CURVE: [[f32; 2]; 11] = [
    [0.0, 0.0],
    [0.003_18, 0.001_43],
    [0.018_30, 0.018_65],
    [0.039_12, 0.062_52],
    [0.082_07, 0.195_35],
    [0.135_79, 0.353_51],
    [0.202_14, 0.485_80],
    [0.273_54, 0.663_42],
    [0.386_36, 0.835_02],
    [0.451_70, 0.883_58],
    [1.0, 1.0],
];

/// A tone curve's (input, output) points.
type Points = Vec<[f32; 2]>;

/// The profile's look table and tone curve, when each is usable.
fn look_and_tone(tiff: &Tiff, ifd0: &Ifd) -> Result<(Option<HueSatMap>, Option<Points>)> {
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
struct Calibration {
    kelvin: f32,
    cm: Matrix,
    cc: Matrix,
    fm: Option<Matrix>,
    map: Option<Vec<[f32; 3]>>,
}

/// A hue/saturation map's or look table's divisions (tag `dims`) and value encoding (tag
/// `encoding`), when they make a usable table.
fn map_shape(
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
fn map_entries(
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
fn positive(values: Option<Vec<f64>>) -> Option<[f32; 3]> {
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
fn colour(tiff: &Tiff, ifd0: &Ifd) -> Result<(Option<Matrix>, [f32; 3], Option<HueSatMap>)> {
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

/// How the main image is cut up: tiles, or strips as full-width tiles.
pub(crate) struct Layout {
    pub tile_w: usize,
    pub tile_h: usize,
    pub across: usize,
    /// Rows of the image.
    pub height: usize,
    pub offsets: Vec<f64>,
    pub counts: Vec<f64>,
}

impl Layout {
    /// The layout, refusing tiles of over `max_pixels` before anything is allocated for them.
    pub(crate) fn of(
        tiff: &Tiff,
        raw: &Ifd,
        width: usize,
        height: usize,
        max_pixels: usize,
    ) -> Result<Self> {
        let (tile_w, tile_h, offsets, counts) = match tiff.get(raw, TILE_OFFSETS)? {
            Some(offsets) => (
                tiff.uint(raw, TILE_WIDTH)? as usize,
                tiff.uint(raw, TILE_LENGTH)? as usize,
                offsets,
                tiff.need(raw, TILE_BYTE_COUNTS)?,
            ),
            None => {
                let rows = tiff.uint_or(raw, ROWS_PER_STRIP, u32::MAX)? as usize;
                (
                    width,
                    rows.min(height),
                    tiff.need(raw, STRIP_OFFSETS)?,
                    tiff.need(raw, STRIP_BYTE_COUNTS)?,
                )
            }
        };
        if tile_w == 0 || tile_h == 0 {
            return Err("DNG has a zero tile size".into());
        }
        if tile_w
            .checked_mul(tile_h)
            .is_none_or(|pixels| pixels > max_pixels)
        {
            return Err("DNG tile is too large".into());
        }
        let across = width.div_ceil(tile_w);
        let down = height.div_ceil(tile_h);
        if offsets.len() < across * down || counts.len() < across * down {
            return Err("DNG lists fewer tiles than its size needs".into());
        }
        Ok(Self {
            tile_w,
            tile_h,
            across,
            height,
            offsets,
            counts,
        })
    }

    /// Tile `t`'s position, and the rows and samples per row of it inside the image.
    fn place(
        &self,
        t: usize,
        width: usize,
        height: usize,
        cpp: usize,
    ) -> (usize, usize, usize, usize) {
        let (x0, y0) = (t % self.across * self.tile_w, t / self.across * self.tile_h);
        let rows = self.tile_h.min(height - y0);
        let cols = self.tile_w.min(width - x0) * cpp;
        (x0, y0, rows, cols)
    }

    /// Give `decode` each tile's number and its place in `data`, an image of rows of tiles
    /// `cpp` samples to a pixel: the part of every row that it covers. They run on every core;
    /// the first tile (in order) that fails gives the error.
    pub(crate) fn each_tile(
        &self,
        data: &mut [u16],
        cpp: usize,
        decode: impl Fn(usize, &mut [&mut [u16]], &mut jpeg::Scratch) -> Result<()> + Sync,
    ) -> Result<()> {
        let width = data.len() / self.height.max(1);
        let bands: Vec<Vec<Vec<&mut [u16]>>> = data
            .par_chunks_mut((self.tile_h * width).max(1))
            .map(|band| {
                let mut tiles: Vec<_> = (0..self.across)
                    .map(|_| Vec::with_capacity(self.tile_h))
                    .collect();
                for row in band.chunks_mut(width) {
                    for (tile, part) in tiles.iter_mut().zip(row.chunks_mut(self.tile_w * cpp)) {
                        tile.push(part);
                    }
                }
                tiles
            })
            .collect();
        let tiles: Vec<_> = bands.into_iter().flatten().collect();
        tiles
            .into_par_iter()
            .enumerate()
            .map_init(jpeg::Scratch::default, |scratch, (t, mut lines)| {
                decode(t, &mut lines, scratch)
            })
            .collect::<Vec<_>>()
            .into_iter()
            .collect()
    }
}

/// A JPEG XL tile of up to `w` x `h` pixels of `cpp` samples: the integers its samples code,
/// `w * cpp` to a row. Its own size is checked before anything is decoded.
fn jpeg_xl(tile: &[u8], w: usize, h: usize, cpp: usize) -> Result<Vec<u16>> {
    use jxl_oxide::{JxlImage, image::BitDepth};
    let failed = |e: Box<dyn std::error::Error + Send + Sync>| {
        format!("DNG JPEG XL tile does not decode: {e}")
    };
    let image = JxlImage::builder().read(tile).map_err(failed)?;
    let (tw, th) = (image.width() as usize, image.height() as usize);
    if tw != w || th > h || image.pixel_format().channels() != cpp {
        return Err(format!("DNG JPEG XL tile of {tw}x{th} does not fit its {w}x{h} place").into());
    }
    let BitDepth::IntegerSample { bits_per_sample } = image.image_header().metadata.bit_depth
    else {
        return Err("DNG JPEG XL tile of float samples is not supported".into());
    };
    let pixels = image.render_frame(0).map_err(failed)?.image_all_channels();
    if pixels.channels() != cpp {
        return Err("DNG JPEG XL tile has extra channels".into());
    }
    let top = ((1u64 << bits_per_sample.min(16)) - 1) as f32;
    Ok(pixels
        .buf()
        .iter()
        .map(|&v| (v * top).round().clamp(0.0, 65535.0) as u16)
        .collect())
}

/// Decode every tile (or strip) into one interleaved buffer of stored sample values.
#[allow(clippy::too_many_arguments)]
pub(crate) fn read_tiles(
    tiff: &Tiff,
    layout: &Layout,
    width: usize,
    height: usize,
    cpp: usize,
    compression: u32,
    bits: u32,
    photometric: u32,
    dng_1_0: bool,
    float: Option<u32>,
    cfa: Option<Cfa>,
) -> Result<Vec<u16>> {
    let total = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(cpp))
        .ok_or("DNG is too large")?;
    let row_len = layout.tile_w * cpp;
    let stored = |t: usize| -> Result<(usize, &[u8])> {
        let (start, len) = (layout.offsets[t] as usize, layout.counts[t] as usize);
        let tile = start
            .checked_add(len)
            .and_then(|end| tiff.bytes.get(start..end))
            .ok_or("DNG tile lies outside the file")?;
        Ok((start, tile))
    };
    if compression == LOSSLESS_JPEG {
        // A tile's lossless stream is its samples in row order, however the encoder split them
        // into JPEG rows and components. A last strip may hold only the rows left in the image.
        let expected = |rows: usize| row_len * rows..=row_len * layout.tile_h;
        if layout.across == 1 && layout.tile_w == width && height <= layout.tile_h {
            let mut data = jpeg::decode_lossless(stored(0)?.1, expected(height), dng_1_0)?;
            data.truncate(total);
            return Ok(data);
        }
        let mut data = vec![0u16; total];
        layout.each_tile(&mut data, cpp, |t, lines, scratch| {
            let tile = stored(t)?.1;
            jpeg::lossless_runs(tile, expected(lines.len()), dng_1_0, scratch, |at, run| {
                // To the end of the tile's row, then whole rows of it.
                let (y, x) = (at / row_len, at % row_len);
                let (first, rest) = run.split_at(run.len().min(row_len - x));
                let rows = std::iter::once((x, first)).chain(rest.chunks(row_len).map(|r| (0, r)));
                for ((x, row), line) in rows.zip(lines.iter_mut().skip(y)) {
                    let n = row.len().min(line.len().saturating_sub(x));
                    if n > 0 {
                        line[x..][..n].copy_from_slice(&row[..n]);
                    }
                }
            })
        })?;
        return Ok(data);
    }
    // A tile's samples, their row stride, and where they go: x, y, rows and columns.
    type Decoded = (Vec<u16>, usize, (usize, usize, usize, usize));
    let decode = |t: usize| -> Result<Decoded> {
        let (_, tile) = stored(t)?;
        let (x0, y0, rows, cols) = layout.place(t, width, height, cpp);
        let (samples, src_stride) = match compression {
            UNCOMPRESSED | DEFLATE if let Some(predictor) = float => {
                let floats = FloatTile {
                    deflated: compression == DEFLATE,
                    predictor,
                    bytes: bits as usize / 8,
                    cpp,
                    little: tiff.little,
                };
                (floats.decode(tile, row_len, rows)?, row_len)
            }
            LOSSY_JPEG if photometric == LINEAR_RAW && cpp == 3 && bits == 8 => {
                jpeg::decode_baseline(tile, layout.tile_w, layout.tile_h)?
            }
            JPEG_XL => (jpeg_xl(tile, layout.tile_w, layout.tile_h, cpp)?, row_len),
            vc5::COMPRESSION if cpp == 1 => {
                let red_first = match cfa.map(|c| [c.at(0, 0), c.at(0, 1), c.at(1, 0)]) {
                    Some([0, 1, 1]) => true,
                    Some([1, 2, 0]) => false,
                    _ => return Err("VC-5 DNG is neither RGGB nor GBRG".into()),
                };
                (
                    vc5::decode(tile, layout.tile_w, layout.tile_h, red_first)?,
                    row_len,
                )
            }
            c => return Err(format!("DNG compression {c} is not supported").into()),
        };
        Ok((samples, src_stride, (x0, y0, rows, cols)))
    };
    let plainly = compression == UNCOMPRESSED && float.is_none();
    if !plainly && layout.across == 1 && layout.tile_w == width && height <= layout.tile_h {
        // One tile, which is the image.
        let (mut samples, stride, _) = decode(0)?;
        if stride == width * cpp && samples.len() >= total {
            samples.truncate(total);
            return Ok(samples);
        }
        return Err("DNG tile decoded smaller than its declared size".into());
    }
    let mut data = vec![0u16; total];
    // A band of uncompressed tiles goes straight into its rows of `data`, each row by itself.
    let plain = |band: usize, out: &mut [u16]| -> Result<()> {
        let row_bytes = geometry::row_bytes(row_len, bits as usize).ok_or("DNG row is too long")?;
        let short = "uncompressed DNG tile is shorter than its rows";
        let tiles = (band * layout.across..(band + 1) * layout.across)
            .map(|t| {
                let (start, tile) = stored(t)?;
                let (x0, _, rows, cols) = layout.place(t, width, height, cpp);
                let need = row_bytes.checked_mul(rows).ok_or(short)?;
                // A count short of the rows, with the rows still in the file after it, is a
                // miscounted strip (Hasselblad L2D-20c): read the rows.
                let tile = match tiff.bytes.get(start..start.saturating_add(need)) {
                    Some(whole) if tile.len() < need => whole,
                    _ => tile,
                };
                Ok((tile.get(..need).ok_or(short)?, x0 * cpp, cols))
            })
            .collect::<Result<Vec<_>>>()?;
        out.par_chunks_mut(width * cpp)
            .with_min_len(16)
            .enumerate()
            .try_for_each(|(y, line)| {
                tiles.iter().try_for_each(|&(tile, x, cols)| {
                    let row = &tile[y * row_bytes..][..row_bytes];
                    unpack_row(row, bits, tiff.little, &mut line[x..][..cols])
                })
            })
            .ok_or_else(|| short.into())
    };
    // Each band of tile rows owns its rows of `data`; its tiles decode in parallel too. The
    // first error in tile order is the one reported, as when tiles decoded one by one.
    let band_len = (layout.tile_h * width * cpp).max(1);
    data.par_chunks_mut(band_len)
        .enumerate()
        .map(|(band, out)| -> Result<()> {
            if plainly {
                return plain(band, out);
            }
            let tiles: Vec<_> = (band * layout.across..(band + 1) * layout.across)
                .into_par_iter()
                .map(decode)
                .collect();
            for tile in tiles {
                let (samples, src_stride, (x0, y0, rows, cols)) = tile?;
                let offset = ((y0 - band * layout.tile_h) * width + x0) * cpp;
                if !tiles::copy_rows(&samples, src_stride, out, offset, width * cpp, rows, cols) {
                    return Err("DNG tile decoded smaller than its declared size".into());
                }
            }
            Ok(())
        })
        .collect::<Vec<_>>()
        .into_iter()
        .collect::<Result<()>>()?;
    Ok(data)
}

/// How a tile of floating-point samples is stored.
struct FloatTile {
    deflated: bool,
    /// 1, or one of [`FLOAT_PREDICTORS`].
    predictor: u32,
    /// 2, 3 or 4: half, DNG's 24-bit and single floats.
    bytes: usize,
    /// Samples per pixel, the step of the differencing.
    cpp: usize,
    little: bool,
}

impl FloatTile {
    /// `rows` rows of `row_len` samples, rounded to whole stored units.
    fn decode(&self, tile: &[u8], row_len: usize, rows: usize) -> Result<Vec<u16>> {
        let row_bytes = row_len * self.bytes;
        let need = row_bytes * rows;
        let inflated;
        let data = if self.deflated {
            inflated = inflate::zlib(tile, need)?;
            &inflated[..]
        } else {
            tile
        };
        if data.len() < need {
            return Err("floating-point DNG tile is shorter than its rows".into());
        }
        let mut out = Vec::with_capacity(row_len * rows);
        let mut row = vec![0u8; row_bytes];
        for stored in data[..need].chunks_exact(row_bytes) {
            row.copy_from_slice(stored);
            if let Some(k) = FLOAT_PREDICTORS.iter().position(|&p| p == self.predictor) {
                // Bytes were differenced along the row, then split into planes of each
                // sample's bytes, most significant plane first.
                let stride = self.cpp << k;
                for i in stride..row_bytes {
                    row[i] = row[i].wrapping_add(row[i - stride]);
                }
                out.extend((0..row_len).map(|j| {
                    let v =
                        (0..self.bytes).fold(0u32, |v, b| v << 8 | u32::from(row[b * row_len + j]));
                    self.to_u16(v)
                }));
            } else {
                out.extend(row.chunks_exact(self.bytes).map(|s| {
                    let v = if self.little {
                        s.iter().rev().fold(0u32, |v, &b| v << 8 | u32::from(b))
                    } else {
                        s.iter().fold(0u32, |v, &b| v << 8 | u32::from(b))
                    };
                    self.to_u16(v)
                }));
            }
        }
        Ok(out)
    }

    /// A stored float's bits as a sample: rounded, held to 0..=65535, NaN as 0.
    fn to_u16(&self, v: u32) -> u16 {
        let f = match self.bytes {
            4 => f32::from_bits(v),
            // 1 sign bit, then 5 exponent and 10 mantissa bits, or 7 and 16.
            n => {
                let (e_bits, m_bits) = if n == 2 { (5, 10) } else { (7, 16) };
                let bias = (1 << (e_bits - 1)) - 1;
                let e = (v >> m_bits) & ((1 << e_bits) - 1);
                let m = (v & ((1 << m_bits) - 1)) as f32 / (1 << m_bits) as f32;
                let magnitude = match e {
                    0 => m * 2f32.powi(1 - bias),
                    e if e == (1 << e_bits) - 1 => f32::NAN,
                    e => (1.0 + m) * 2f32.powi(e as i32 - bias),
                };
                if v >> (e_bits + m_bits) & 1 == 1 {
                    -magnitude
                } else {
                    magnitude
                }
            }
        };
        f.round().clamp(0.0, 65535.0) as u16
    }
}

/// The first samples of an uncompressed row: bytes as they are, 16-bit words in the file's
/// byte order, and other depths bit-packed most significant first. `None` for a depth that
/// is not 1 to 16 bits.
fn unpack_row(row: &[u8], bits: u32, little: bool, out: &mut [u16]) -> Option<()> {
    let words = row.as_chunks::<2>().0;
    match bits {
        8 => out.iter_mut().zip(row).for_each(|(v, &b)| *v = b.into()),
        16 if little => out
            .iter_mut()
            .zip(words)
            .for_each(|(v, &b)| *v = u16::from_le_bytes(b)),
        16 => out
            .iter_mut()
            .zip(words)
            .for_each(|(v, &b)| *v = u16::from_be_bytes(b)),
        _ => return packed::unpack_row(row, bits, out).then_some(()),
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode;
    use crate::jpeg::tests::encode;
    use googletest::prelude::*;
    use rstest::rstest;

    #[gtest]
    fn black_row_matches_at() {
        let black = Black {
            repeat: (2, 3),
            levels: (0..12).map(|v| v as f32 * 10.0).collect(),
            rows: vec![0.5, 1.5, 2.5],
            cols: vec![0.25, 0.75, 1.25, 1.75],
        };
        for row in 0..4 {
            for s in 0..2 {
                for from in 0..5 {
                    let mut out = [0.0; 7];
                    black.row(row, from, s, 2, &mut out);
                    let columns = from..from + 7;
                    let want: Vec<f32> = columns.map(|col| black.at(row, col, s, 2)).collect();
                    expect_that!(out.to_vec(), eq(&want), "row {row} from {from} sample {s}");
                }
            }
        }
    }

    /// One directory entry to write: tag, TIFF type and values (bytes for BYTE/UNDEFINED,
    /// numerator-denominator pairs for RATIONAL).
    #[derive(Clone)]
    struct Field(u16, u16, Vec<u32>);

    /// A one-directory DNG in either byte order with `tiles` appended and pointed at by
    /// tile (or strip) offsets and byte counts. The caller supplies every other tag.
    fn build(mut fields: Vec<Field>, tiles: &[Vec<u8>], tiled: bool, little: bool) -> Vec<u8> {
        let (offsets, counts) = if tiled {
            (TILE_OFFSETS, TILE_BYTE_COUNTS)
        } else {
            (STRIP_OFFSETS, STRIP_BYTE_COUNTS)
        };
        if !fields.iter().any(|f| f.0 == DNG_VERSION) {
            fields.push(Field(DNG_VERSION, 1, vec![1, 4, 0, 0]));
        }
        fields.push(Field(offsets, 4, vec![0; tiles.len()]));
        fields.push(Field(
            counts,
            4,
            tiles.iter().map(|t| t.len() as u32).collect(),
        ));
        fields.sort_by_key(|f| f.0);
        let word = |v: u32, width: usize| -> Vec<u8> {
            let b = if little {
                v.to_le_bytes()
            } else {
                v.to_be_bytes()
            };
            if little {
                b[..width].to_vec()
            } else {
                b[4 - width..].to_vec()
            }
        };
        let encode = |f: &Field| -> Vec<u8> {
            let width = match f.1 {
                1 | 7 => 1,
                3 => 2,
                _ => 4,
            };
            f.2.iter().flat_map(|&v| word(v, width)).collect()
        };
        let mut at = 8 + 2 + 12 * fields.len() + 4;
        let mut extra: Vec<u8> = Vec::new();
        let places: Vec<Option<usize>> = fields
            .iter()
            .map(|f| {
                let bytes = encode(f);
                (bytes.len() > 4).then(|| {
                    let place = at + extra.len();
                    extra.extend(&bytes);
                    place
                })
            })
            .collect();
        at += extra.len();
        let mut tile_at = Vec::new();
        for t in tiles {
            tile_at.push(at as u32);
            at += t.len();
        }
        let index = fields.iter().position(|f| f.0 == offsets).unwrap();
        fields[index].2 = tile_at;
        // Re-encode the offsets now that they are known; their place is unchanged.
        let mut extra = Vec::new();
        for f in &fields {
            let bytes = encode(f);
            if bytes.len() > 4 {
                extra.extend(bytes);
            }
        }

        let mut out = if little {
            b"II".to_vec()
        } else {
            b"MM".to_vec()
        };
        out.extend(word(42, 2));
        out.extend(word(8, 4));
        out.extend(word(fields.len() as u32, 2));
        for (f, place) in fields.iter().zip(&places) {
            let count = if matches!(f.1, 5 | 10) {
                f.2.len() / 2
            } else {
                f.2.len()
            };
            out.extend(word(u32::from(f.0), 2));
            out.extend(word(u32::from(f.1), 2));
            out.extend(word(count as u32, 4));
            match place {
                Some(p) => out.extend(word(*p as u32, 4)),
                None => {
                    let mut inline = encode(f);
                    inline.resize(4, 0);
                    out.extend(inline);
                }
            }
        }
        out.extend([0; 4]);
        out.extend(extra);
        tiles.iter().for_each(|t| out.extend(t));
        out
    }

    fn image_fields(
        width: u32,
        height: u32,
        bits: u32,
        compression: u32,
        photometric: u32,
        cpp: u32,
    ) -> Vec<Field> {
        vec![
            Field(NEW_SUBFILE_TYPE, 4, vec![0]),
            Field(IMAGE_WIDTH, 4, vec![width]),
            Field(IMAGE_LENGTH, 4, vec![height]),
            Field(BITS_PER_SAMPLE, 3, vec![bits; cpp as usize]),
            Field(COMPRESSION, 3, vec![compression]),
            Field(PHOTOMETRIC, 3, vec![photometric]),
            Field(SAMPLES_PER_PIXEL, 3, vec![cpp]),
        ]
    }

    /// Bit-pack `samples` into rows of `row_len`, most significant bit first; 16-bit samples
    /// in the file's byte order.
    fn pack(samples: &[u16], row_len: usize, bits: u32, little: bool) -> Vec<u8> {
        let mut out = Vec::new();
        for row in samples.chunks(row_len) {
            if bits == 16 {
                row.iter().for_each(|&s| {
                    out.extend(if little {
                        s.to_le_bytes()
                    } else {
                        s.to_be_bytes()
                    })
                });
                continue;
            }
            let mut bytes = vec![0u8; (row_len * bits as usize).div_ceil(8)];
            for (k, &s) in row.iter().enumerate() {
                for b in 0..bits as usize {
                    if s >> (bits as usize - 1 - b) & 1 == 1 {
                        let at = k * bits as usize + b;
                        bytes[at / 8] |= 0x80 >> (at % 8);
                    }
                }
            }
            out.extend(bytes);
        }
        out
    }

    /// A 6x4 colour-filter DNG of `bits`-bit samples, uncompressed in two strips of two rows.
    fn cfa_dng(bits: u32, little: bool, extra: Vec<Field>) -> (Vec<u8>, Vec<u16>) {
        let (w, h) = (6usize, 4usize);
        let max = (1u32 << bits) - 1;
        let samples: Vec<u16> = (0..w * h)
            .map(|i| ((i as u32 * 37) % (max + 1)) as u16)
            .collect();
        let strips: Vec<Vec<u8>> = samples
            .chunks(w * 2)
            .map(|s| pack(s, w, bits, little))
            .collect();
        let mut fields = image_fields(w as u32, h as u32, bits, UNCOMPRESSED, CFA, 1);
        // `extra` replaces these defaults where it has the same tag.
        let defaults = [
            Field(ROWS_PER_STRIP, 4, vec![2]),
            Field(CFA_REPEAT_PATTERN_DIM, 3, vec![2, 2]),
            Field(CFA_PATTERN, 1, vec![0, 1, 1, 2]),
        ];
        fields.extend(
            defaults
                .into_iter()
                .filter(|d| extra.iter().all(|e| e.0 != d.0)),
        );
        fields.extend(extra);
        (build(fields, &strips, false, little), samples)
    }

    #[rstest]
    fn uncompressed_cfa_reads_every_depth_in_both_byte_orders(
        #[values(8, 10, 12, 14, 16)] bits: u32,
        #[values(true, false)] little: bool,
    ) {
        let (bytes, samples) = cfa_dng(bits, little, vec![]);
        let raw = decode(&bytes).unwrap();
        assert_that!((raw.width, raw.height, raw.cpp), eq((6, 4, 1)));
        assert_that!(raw.data, eq(&samples));
        assert_that!(raw.cfa, some(eq(Cfa::bayer([0, 1, 1, 2]))));
        assert_that!(raw.white, each(eq(((1u32 << bits) - 1) as f32)));
    }

    #[gtest]
    fn a_miscounted_strip_is_read_to_its_rows_if_the_file_holds_them() {
        let (w, h) = (6u32, 4u32);
        let samples: Vec<u16> = (0..w * h).map(|i| (i * 37) as u16).collect();
        let strip = pack(&samples, w as usize, 16, true);
        let mut fields = image_fields(w, h, 16, UNCOMPRESSED, CFA, 1);
        fields.push(Field(ROWS_PER_STRIP, 4, vec![h]));
        fields.push(Field(CFA_REPEAT_PATTERN_DIM, 3, vec![2, 2]));
        fields.push(Field(CFA_PATTERN, 1, vec![0, 1, 1, 2]));
        // The count stops 8 bytes short; the bytes follow it at the end of the file.
        let (counted, rest) = strip.split_at(strip.len() - 8);
        let mut bytes = build(fields, &[counted.to_vec()], false, true);
        expect_that!(decode(&bytes), err(anything()));
        bytes.extend(rest);
        expect_that!(decode(&bytes).map(|r| r.data), ok(eq(&samples)));
    }

    #[gtest]
    fn areas_levels_colour_and_orientation_are_read() {
        let (bytes, _) = cfa_dng(
            12,
            true,
            vec![
                Field(ORIENTATION, 3, vec![6]),
                Field(ACTIVE_AREA, 4, vec![0, 2, 4, 6]), // top, left, bottom, right: 4x4
                Field(DEFAULT_CROP_ORIGIN, 5, vec![1, 1, 1, 1]),
                Field(DEFAULT_CROP_SIZE, 5, vec![2, 1, 3, 1]),
                Field(BLACK_LEVEL_REPEAT_DIM, 3, vec![2, 2]),
                Field(BLACK_LEVEL, 3, vec![10, 20, 30, 40]),
                Field(BLACK_LEVEL_DELTA_V, 5, vec![0, 1, 1, 1, 2, 1, 3, 1]),
                Field(WHITE_LEVEL, 3, vec![4000]),
                Field(CALIBRATION_ILLUMINANT[0], 3, vec![17]),
                Field(CALIBRATION_ILLUMINANT[1], 3, vec![21]),
                Field(
                    COLOR_MATRIX[0],
                    10,
                    [1, 0, 0, 0, 1, 0, 0, 0, 1]
                        .iter()
                        .flat_map(|&v| [v, 1])
                        .collect(),
                ),
                Field(
                    COLOR_MATRIX[1],
                    10,
                    [2, 0, 0, 0, 2, 0, 0, 0, 2]
                        .iter()
                        .flat_map(|&v| [v, 1])
                        .collect(),
                ),
                Field(AS_SHOT_NEUTRAL, 5, vec![1, 2, 1, 1, 1, 4]),
            ],
        );
        let raw = decode(&bytes).unwrap();
        expect_that!(raw.orientation, eq(6));
        expect_that!(raw.active_area, eq((2, 0, 4, 4)));
        expect_that!(raw.crop, eq((1, 1, 2, 3)));
        expect_that!(raw.white, each(eq(4000.0)));
        // Pattern (row 1, column 0) is 30; row 3 adds a delta of 3.
        expect_that!(raw.black.at(3, 0, 0, 1), eq(33.0));
        expect_that!(raw.black.at(0, 1, 0, 1), eq(20.0));
        // The neutral's white is near D65's temperature, so the blend is mostly D65's
        // matrix, 2: adapted, it takes D65 to that white (Y = 1) scaled by the blend.
        let seen = color::apply(&raw.xyz_to_cam.unwrap(), color::D65);
        expect_that!(seen[1], all!(gt(1.9), lt(2.0)));
        expect_that!(raw.neutral, eq([0.5, 1.0, 0.25]));
        let image = raw.develop().unwrap();
        expect_that!((image.width, image.height), eq((2, 3)));
    }

    /// A `width` x `height` linear DNG in `tile` x `tile` 8-bit lossless-JPEG tiles (or
    /// full-width strips of `tile` rows), sample (x, y, c) holding `(y * width + x) * 3 + c`.
    fn linear_dng(
        width: usize,
        height: usize,
        tile: usize,
        strips: bool,
        extra: Vec<Field>,
    ) -> Vec<u8> {
        let tile_w = if strips { width } else { tile };
        let mut tiles = Vec::new();
        for ty in 0..height.div_ceil(tile) {
            for tx in 0..width.div_ceil(tile_w) {
                let mut samples = vec![0u16; tile_w * tile * 3];
                for (i, s) in samples.iter_mut().enumerate() {
                    let (x, y, c) = (
                        tx * tile_w + i / 3 % tile_w,
                        ty * tile + i / 3 / tile_w,
                        i % 3,
                    );
                    if x < width && y < height {
                        *s = ((y * width + x) * 3 + c) as u16;
                    }
                }
                tiles.push(encode(&samples, tile_w, 3, 8, 1));
            }
        }
        let mut fields = image_fields(width as u32, height as u32, 8, LOSSLESS_JPEG, LINEAR_RAW, 3);
        if strips {
            fields.push(Field(ROWS_PER_STRIP, 4, vec![tile as u32]));
        } else {
            fields.extend([
                Field(TILE_WIDTH, 4, vec![tile as u32]),
                Field(TILE_LENGTH, 4, vec![tile as u32]),
            ]);
        }
        fields.extend(extra);
        build(fields, &tiles, !strips, true)
    }

    #[rstest]
    fn lossless_linear_tiles_and_strips_are_stitched_and_clipped(
        #[values(false, true)] strips: bool,
        #[values(false, true)] with_table: bool,
    ) {
        // 5x3 in 2x2 tiles: a 3x2 grid whose last column and row are clipped. As strips,
        // two of two rows, the second cut short by the image's last row.
        let table = if with_table {
            vec![Field(
                LINEARIZATION_TABLE,
                3,
                (0..256).map(|v| v * 2).collect(),
            )]
        } else {
            vec![]
        };
        let mut bytes = linear_dng(5, 3, 2, strips, table);
        let raw = decode(&bytes).unwrap();
        let scale = if with_table { 2 } else { 1 };
        let expected: Vec<u16> = (0..45).map(|v| v * scale).collect();
        assert_that!(
            (raw.width, raw.height, raw.cpp, raw.cfa),
            eq((5, 3, 3, None))
        );
        assert_that!(raw.data, eq(&expected));
        // White is the table's top without a WhiteLevel tag, else 8 bits' maximum.
        assert_that!(raw.white[0], eq(if with_table { 510.0 } else { 255.0 }));
        // A tile cut short of its declared length is an error, not a panic.
        bytes.truncate(bytes.len() - 20);
        assert!(decode(&bytes).is_err());
    }

    #[gtest]
    fn a_lossy_linear_tile_decodes() {
        let jpeg = include_bytes!("../testdata/grey16.jpg").to_vec();
        let mut fields = image_fields(16, 16, 8, LOSSY_JPEG, LINEAR_RAW, 3);
        fields.extend([
            Field(TILE_WIDTH, 4, vec![16]),
            Field(TILE_LENGTH, 4, vec![16]),
        ]);
        let raw = decode(&build(fields, &[jpeg], true, true)).unwrap();
        expect_that!(raw.data.len(), eq(16 * 16 * 3));
        expect_that!(raw.data.iter().all(|&v| v.abs_diff(128) <= 4), eq(true));
    }

    #[rstest]
    #[case::not_a_dng(vec![], "DNGVersion")]
    #[case::zero_tile(vec![(TILE_WIDTH, 0)], "zero tile size")]
    #[case::deflate(vec![(COMPRESSION, 8)], "compression 8")]
    #[case::signed(vec![(SAMPLE_FORMAT, 2)], "sample format 2")]
    #[case::float_predictor(vec![(SAMPLE_FORMAT, 3), (BITS_PER_SAMPLE, 16), (PREDICTOR, 2)], "predictor 2")]
    #[case::cmyk(vec![(PHOTOMETRIC, 5)], "photometric 5")]
    #[case::planar(vec![(PLANAR_CONFIGURATION, 2)], "planar")]
    #[case::no_width(vec![(IMAGE_WIDTH, 0)], "unsupported size")]
    #[case::no_height(vec![(IMAGE_LENGTH, 0)], "unsupported size")]
    #[case::preview_only(vec![(NEW_SUBFILE_TYPE, 1)], "full-resolution")]
    fn unsupported_and_malformed_files_are_refused(
        #[case] changes: Vec<(u16, u32)>,
        #[case] message: &str,
    ) {
        let mut fields = image_fields(4, 4, 8, UNCOMPRESSED, LINEAR_RAW, 3);
        fields.extend([
            Field(TILE_WIDTH, 4, vec![4]),
            Field(TILE_LENGTH, 4, vec![4]),
        ]);
        for (tag, value) in &changes {
            match fields.iter_mut().find(|f| f.0 == *tag) {
                Some(f) => f.2 = vec![*value],
                None => fields.push(Field(*tag, 3, vec![*value])),
            }
        }
        let mut bytes = build(fields, &[vec![0; 48]], true, true);
        if message == "DNGVersion" {
            // Turn the DNGVersion entry into an unknown private tag.
            let at = bytes
                .windows(4)
                .position(|w| w == [0x12, 0xC6, 1, 0])
                .unwrap();
            bytes[at..at + 2].copy_from_slice(&0xC6FFu16.to_le_bytes());
        }
        // The DNG reader itself: without DNGVersion the crate hands a TIFF to `camera`.
        let err = decode_within(&bytes, MAX_PIXELS).unwrap_err();
        assert_that!(err.to_string(), contains_substring(message));
    }

    #[gtest]
    fn limits_hold_before_allocating() {
        // 5x3 is 15 pixels: taken at a limit of 15, refused at 14.
        let bytes = linear_dng(5, 3, 3, true, vec![]);
        expect_that!(decode_within(&bytes, 15), ok(anything()));
        expect_that!(
            decode_within(&bytes, 14),
            err(displays_as(contains_substring("unsupported size")))
        );
        // A 3x3 tile (9 pixels) over a limit of 8, the image itself (5x1) under it.
        let bytes = linear_dng(5, 1, 3, false, vec![]);
        expect_that!(
            decode_within(&bytes, 8),
            err(displays_as(contains_substring("tile is too large")))
        );
    }

    /// Rationals for `values`, as numerator-denominator pairs over `denominator`.
    fn ratios(values: &[u32], denominator: u32) -> Vec<u32> {
        values.iter().flat_map(|&v| [v, denominator]).collect()
    }

    /// The identity colour matrix, calibrated under D65.
    fn d65_identity() -> Vec<Field> {
        vec![
            Field(CALIBRATION_ILLUMINANT[0], 3, vec![21]),
            Field(COLOR_MATRIX[0], 10, ratios(&[1, 0, 0, 0, 1, 0, 0, 0, 1], 1)),
        ]
    }

    /// Set the count of a little-endian file's `tag` entry, leaving its values where they are.
    fn set_count(bytes: &mut [u8], tag: u16, count: u32) {
        let entries = usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
        let at = (0..entries)
            .map(|i| 10 + 12 * i)
            .find(|&at| bytes[at..at + 2] == tag.to_le_bytes())
            .unwrap();
        bytes[at + 4..at + 8].copy_from_slice(&count.to_le_bytes());
    }

    #[gtest]
    fn linear_levels_and_colour_are_read_per_sample() {
        let bytes = linear_dng(
            5,
            3,
            2,
            false,
            [
                Field(BLACK_LEVEL_REPEAT_DIM, 3, vec![1, 2]),
                Field(BLACK_LEVEL, 3, vec![1, 2, 3, 4, 5, 6]),
                Field(BLACK_LEVEL_DELTA_H, 5, ratios(&[0, 10, 20, 30, 40], 1)),
                // Two deltas for three rows: ignored.
                Field(BLACK_LEVEL_DELTA_V, 5, ratios(&[7, 7], 1)),
                Field(WHITE_LEVEL, 3, vec![200, 210, 220]),
                Field(ANALOG_BALANCE, 5, ratios(&[2, 1, 1], 1)),
            ]
            .into_iter()
            .chain(d65_identity())
            .collect(),
        );
        let raw = decode(&bytes).unwrap();
        // Column 1, sample 2: pattern entry (0, 1)'s third level, 6, plus column 1's delta.
        expect_that!(raw.black.at(0, 1, 2, 3), eq(16.0));
        expect_that!(raw.black.at(2, 0, 1, 3), eq(2.0));
        expect_that!(raw.black.rows.is_empty(), eq(true));
        expect_that!(raw.white, eq([200.0, 210.0, 220.0]));
        // AnalogBalance times the colour matrix, the shot read as lit by D65.
        assert_close(raw.xyz_to_cam, color::diag([2.0, 1.0, 1.0]));
        let neutral = [2.0 * color::D65[0], 1.0, color::D65[2]];
        for (got, want) in raw.neutral.iter().zip(neutral) {
            expect_that!(*got, near(want, 1e-5));
        }
    }

    fn assert_close(got: Option<Matrix>, want: Matrix) {
        let got = got.expect("a colour matrix");
        for (g, w) in got.iter().flatten().zip(want.iter().flatten()) {
            assert_that!(*g, near(*w, 1e-4), "{got:?} against {want:?}");
        }
    }

    /// `m` as an SRATIONAL matrix tag, to five places.
    fn matrix_field(tag: u16, m: Matrix) -> Field {
        let values: Vec<u32> = m
            .iter()
            .flatten()
            .map(|&v| (v * 100_000.0).round() as i32 as u32)
            .collect();
        Field(tag, 10, ratios(&values, 100_000))
    }

    const UNDER_A: Matrix = [[3.0, 0.2, 0.0], [0.1, 2.0, 0.1], [0.0, 0.3, 1.0]];
    const UNDER_D65: Matrix = [[1.0, 0.0, 0.1], [0.2, 2.0, 0.0], [0.0, 0.1, 3.0]];

    /// A camera calibrated under illuminant A and under D65.
    fn two_calibrations() -> Vec<Field> {
        vec![
            Field(CALIBRATION_ILLUMINANT[0], 3, vec![17]),
            Field(CALIBRATION_ILLUMINANT[1], 3, vec![21]),
            matrix_field(COLOR_MATRIX[0], UNDER_A),
            matrix_field(COLOR_MATRIX[1], UNDER_D65),
        ]
    }

    /// The two calibrations' blend at a shot of white `xyz`.
    fn blend_at(xyz: [f32; 3]) -> Matrix {
        let (a, d65) = (color::white_of(17).unwrap(), color::D65);
        let g = color::weight(
            color::temperature(xyz),
            color::temperature(a),
            color::temperature(d65),
        );
        color::lerp(&UNDER_A, &UNDER_D65, g)
    }

    #[rstest]
    #[case::under_a(color::white_of(17).unwrap(), UNDER_A)]
    #[case::under_d65(color::D65, UNDER_D65)]
    // D50 is a quarter of the way from D65 to A in inverse temperature.
    #[case::under_d50(color::D50, blend_at(color::D50))]
    fn calibrations_are_blended_at_the_shot_temperature(
        #[case] white: [f32; 3],
        #[case] blended: Matrix,
    ) {
        let [x, y] = color::xyz_to_xy(white).unwrap();
        let mut extra = two_calibrations();
        extra.push(Field(
            AS_SHOT_WHITE_XY,
            5,
            ratios(
                &[(x * 1e6).round() as u32, (y * 1e6).round() as u32],
                1_000_000,
            ),
        ));
        let raw = decode(&cfa_dng(12, true, extra).0).unwrap();
        assert_close(
            raw.xyz_to_cam,
            color::mul(&blended, &color::adapt(color::D65, white)),
        );
        let neutral = color::apply(&blended, white);
        for (got, want) in raw.neutral.iter().zip(neutral) {
            assert_that!(*got, near(want, 1e-3 * want));
        }
    }

    #[test]
    fn d50_blends_a_quarter_of_illuminant_a() {
        let m = blend_at(color::D50);
        // UNDER_A[0][0] is 3 and UNDER_D65[0][0] 1: 1 + 2 * 0.235.
        assert_that!(m[0][0], near(1.47, 0.01));
    }

    #[test]
    fn an_as_shot_neutral_settles_on_its_white() {
        // The neutral a D50-lit shot gives: iterating from it must find D50 again.
        let blended = blend_at(color::D50);
        let neutral = color::apply(&blended, color::D50);
        let mut extra = two_calibrations();
        extra.push(Field(
            AS_SHOT_NEUTRAL,
            5,
            ratios(&neutral.map(|v| (v * 1e6).round() as u32), 1_000_000),
        ));
        let raw = decode(&cfa_dng(12, true, extra).0).unwrap();
        assert_close(
            raw.xyz_to_cam,
            color::mul(&blended, &color::adapt(color::D65, color::D50)),
        );
    }

    /// A ForwardMatrix, taking the unit reference neutral to D50 as the specification needs.
    const FORWARD: Matrix = [
        [0.6, 0.3, 0.064_22],
        [0.25, 0.7, 0.05],
        [0.0, 0.1, 0.725_21],
    ];

    #[gtest]
    fn a_forward_matrix_maps_camera_colour_to_d50() {
        let neutral = [0.5, 1.0, 0.8];
        let raw = decode(
            &cfa_dng(
                12,
                true,
                vec![
                    Field(CALIBRATION_ILLUMINANT[0], 3, vec![21]),
                    matrix_field(COLOR_MATRIX[0], UNDER_D65),
                    matrix_field(FORWARD_MATRIX[0], FORWARD),
                    Field(ANALOG_BALANCE, 5, ratios(&[2, 1, 1], 1)),
                    Field(AS_SHOT_NEUTRAL, 5, ratios(&[5, 10, 8], 10)),
                ],
            )
            .0,
        )
        .unwrap();
        // Camera to D50 XYZ is FM * inverse(diag(reference)) * inverse(AB), the reference
        // neutral being inverse(AB) * neutral.
        let back = color::diag([0.5, 1.0, 1.0]);
        let reference = color::apply(&back, neutral);
        let to_d50 = color::mul(
            &color::mul(&FORWARD, &color::diag(reference.map(|r| 1.0 / r))),
            &back,
        );
        let want = color::mul(
            &color::inverse(&to_d50).unwrap(),
            &color::adapt(color::D65, color::D50),
        );
        assert_close(raw.xyz_to_cam, want);
        // So D65 white reaches the camera as its neutral.
        let seen = color::apply(&raw.xyz_to_cam.unwrap(), color::D65);
        for k in 0..3 {
            expect_that!(seen[k] / seen[1], near(neutral[k], 1e-4));
        }
    }

    #[test]
    fn a_forward_matrix_for_one_calibration_of_two_is_unused() {
        let decode_with = |extra: Vec<Field>| {
            let mut fields = two_calibrations();
            fields.push(Field(AS_SHOT_NEUTRAL, 5, ratios(&[5, 10, 8], 10)));
            fields.extend(extra);
            decode(&cfa_dng(12, true, fields).0).unwrap().xyz_to_cam
        };
        let without = decode_with(vec![]).unwrap();
        assert_close(
            decode_with(vec![matrix_field(FORWARD_MATRIX[0], FORWARD)]),
            without,
        );
        // With both, it is used.
        let both = [
            matrix_field(FORWARD_MATRIX[0], FORWARD),
            matrix_field(FORWARD_MATRIX[1], FORWARD),
        ];
        let with_both = decode_with(both.to_vec()).unwrap();
        assert_that!((with_both[0][0] - without[0][0]).abs(), gt(1e-2));
        // A hue/saturation map after them does not stop them being used.
        let mut fields = both.to_vec();
        fields.extend(hue_sat_map([6, 2], &[[10.0, 1.0, 1.0]; 12], &[]));
        assert_close(decode_with(fields), with_both);
    }

    /// FLOAT values.
    fn floats(tag: u16, values: &[f32]) -> Field {
        Field(tag, 11, values.iter().map(|v| v.to_bits()).collect())
    }

    /// Hue/saturation map tags: `dims`, and the two tables, either left out when empty.
    fn hue_sat_map(dims: [u32; 2], one: &[[f32; 3]], two: &[[f32; 3]]) -> Vec<Field> {
        let mut fields = vec![Field(PROFILE_HUE_SAT_MAP_DIMS, 4, dims.to_vec())];
        for (tag, table) in PROFILE_HUE_SAT_MAP_DATA.into_iter().zip([one, two]) {
            if !table.is_empty() {
                fields.push(floats(tag, table.as_flattened()));
            }
        }
        fields
    }

    /// Decode a camera calibrated under A and D65 with `extra`, shot under D50.
    fn under_d50(extra: Vec<Field>) -> Raw {
        let [x, y] = color::D50_XY;
        let mut fields = two_calibrations();
        fields.push(Field(
            AS_SHOT_WHITE_XY,
            5,
            ratios(
                &[(x * 1e6).round() as u32, (y * 1e6).round() as u32],
                1_000_000,
            ),
        ));
        fields.extend(extra);
        decode(&cfa_dng(12, true, fields).0).unwrap()
    }

    #[gtest]
    fn hue_sat_maps_are_blended_like_the_matrices() {
        let raw = under_d50(hue_sat_map(
            [6, 2],
            &[[10.0, 1.0, 1.0]; 12],
            &[[30.0, 2.0, 0.5]; 12],
        ));
        let map = raw.hue_sat_map.unwrap();
        expect_that!(map.divisions, eq([6, 2, 1]));
        expect_that!(map.srgb_value, eq(false));
        // D50 takes about a quarter of the A calibration, the first.
        let g = blend_at(color::D50)[0][0] / 2.0 - 0.5;
        let want = [
            10.0 * g + 30.0 * (1.0 - g),
            g + 2.0 * (1.0 - g),
            g + 0.5 * (1.0 - g),
        ];
        for e in &map.entries {
            for k in 0..3 {
                expect_that!(e[k], near(want[k], 1e-4));
            }
        }
    }

    #[rstest]
    #[case::only_the_first(&[[10.0, 1.0, 1.0]; 12], &[], 10.0)]
    #[case::only_the_second(&[], &[[30.0, 1.0, 1.0]; 12], 30.0)]
    fn a_lone_hue_sat_map_is_taken_as_it_is(
        #[case] one: &[[f32; 3]],
        #[case] two: &[[f32; 3]],
        #[case] shift: f32,
    ) {
        let map = under_d50(hue_sat_map([6, 2], one, two))
            .hue_sat_map
            .unwrap();
        assert_that!(map.entries, each(eq(&[shift, 1.0, 1.0])));
    }

    #[gtest]
    fn a_hue_sat_map_reads_its_value_divisions_and_encoding() {
        let mut fields = hue_sat_map([2, 2], &[[0.0, 1.0, 1.0]; 12], &[]);
        fields[0] = Field(PROFILE_HUE_SAT_MAP_DIMS, 4, vec![2, 2, 3]);
        fields.push(Field(PROFILE_HUE_SAT_MAP_ENCODING, 4, vec![1]));
        let map = under_d50(fields).hue_sat_map.unwrap();
        expect_that!(map.divisions, eq([2, 2, 3]));
        expect_that!(map.srgb_value, eq(true));
    }

    #[rstest]
    #[case::no_hue_divisions(vec![0, 2], 0)]
    #[case::one_saturation_division(vec![12, 1], 12)]
    #[case::no_value_divisions(vec![6, 2, 0], 12)]
    #[case::one_dimension(vec![12], 12)]
    #[case::too_many_divisions(vec![1 << 11, 1 << 10], 12)]
    #[case::too_few_entries(vec![6, 2], 11)]
    #[case::too_many_entries(vec![6, 2], 13)]
    fn malformed_hue_sat_maps_are_ignored(#[case] dims: Vec<u32>, #[case] entries: usize) {
        let mut fields = hue_sat_map([0, 0], &vec![[0.0, 1.0, 1.0]; entries], &[]);
        fields[0] = Field(PROFILE_HUE_SAT_MAP_DIMS, 4, dims);
        assert_that!(under_d50(fields).hue_sat_map, none());
    }

    #[gtest]
    fn the_look_table_and_tone_curve_are_read() {
        let raw = under_d50(vec![
            Field(PROFILE_LOOK_TABLE_DIMS, 4, vec![2, 2, 2]),
            floats(PROFILE_LOOK_TABLE_DATA, [[5.0, 1.0, 1.0]; 8].as_flattened()),
            Field(PROFILE_LOOK_TABLE_ENCODING, 4, vec![1]),
            floats(PROFILE_TONE_CURVE, &[0.0, 0.0, 0.25, 0.5, 1.0, 1.0]),
        ]);
        let look = raw.look_table.unwrap();
        expect_that!(look.divisions, eq([2, 2, 2]));
        expect_that!(look.srgb_value, eq(true));
        expect_that!(look.entries, each(eq(&[5.0, 1.0, 1.0])));
        expect_that!(
            raw.tone_curve,
            some(eq(&vec![[0.0, 0.0], [0.25, 0.5], [1.0, 1.0]]))
        );
        // A hue/saturation map's tags are not the look table's.
        expect_that!(raw.hue_sat_map, none());
    }

    /// An SRATIONAL tag of one value, `n / d`.
    fn signed(tag: u16, n: i32, d: i32) -> Field {
        Field(tag, 10, vec![n as u32, d as u32])
    }

    #[rstest]
    #[case::none(vec![], 0.0)]
    #[case::baseline(vec![signed(BASELINE_EXPOSURE, -3, 4)], -0.75)]
    #[case::offset(vec![signed(BASELINE_EXPOSURE_OFFSET, 1, 2)], 0.5)]
    #[case::both_add(vec![signed(BASELINE_EXPOSURE, 3, 2), signed(BASELINE_EXPOSURE_OFFSET, -1, 4)], 1.25)]
    #[case::held_to_16_ev(vec![signed(BASELINE_EXPOSURE, 100, 1)], 16.0)]
    #[case::the_sum_too(vec![signed(BASELINE_EXPOSURE, -12, 1), signed(BASELINE_EXPOSURE_OFFSET, -12, 1)], -16.0)]
    #[case::no_value(vec![Field(BASELINE_EXPOSURE, 10, vec![])], 0.0)]
    #[case::a_zero_denominator(vec![signed(BASELINE_EXPOSURE, 1, 0)], 0.0)]
    fn baseline_exposure_is_read_with_its_offset(#[case] extra: Vec<Field>, #[case] ev: f32) {
        assert_that!(
            decode(&cfa_dng(12, true, extra).0).unwrap().exposure,
            eq(ev)
        );
    }

    #[test]
    fn monochrome_images_take_baseline_exposure_too() {
        let mut fields = image_fields(2, 2, 8, UNCOMPRESSED, LINEAR_RAW, 1);
        fields.push(signed(BASELINE_EXPOSURE, 1, 1));
        let raw = decode(&build(fields, &[vec![1, 2, 3, 4]], false, true)).unwrap();
        assert_that!(raw.exposure, eq(1.0));
    }

    #[rstest]
    #[case::an_odd_count(&[0.0, 0.0, 1.0, 1.0, 0.5])]
    #[case::one_point(&[0.0, 0.0])]
    #[case::not_from_zero(&[0.1, 0.0, 1.0, 1.0])]
    #[case::not_to_one(&[0.0, 0.0, 0.9, 1.0])]
    #[case::not_rising(&[0.0, 0.0, 0.5, 0.2, 0.5, 0.4, 1.0, 1.0])]
    #[case::not_finite(&[0.0, 0.0, 0.5, f32::NAN, 1.0, 1.0])]
    fn malformed_tone_curves_give_way_to_the_default(#[case] values: &[f32]) {
        let raw = under_d50(vec![floats(PROFILE_TONE_CURVE, values)]);
        assert_that!(raw.tone_curve, some(eq(&DEFAULT_TONE_CURVE.to_vec())));
    }

    #[test]
    fn a_camera_profile_without_a_tone_curve_takes_the_default() {
        assert_that!(
            under_d50(vec![]).tone_curve,
            some(eq(&DEFAULT_TONE_CURVE.to_vec()))
        );
    }

    #[test]
    fn linear_images_take_no_default_tone_curve() {
        let raw = decode(&linear_dng(4, 4, 4, false, d65_identity())).unwrap();
        assert_that!(raw.tone_curve, none());
    }

    #[test]
    fn the_default_tone_curve_rises_from_black_to_white() {
        let points = DEFAULT_TONE_CURVE;
        assert_that!(points[0], eq([0.0, 0.0]));
        assert_that!(points[points.len() - 1], eq([1.0, 1.0]));
        assert!(
            points
                .windows(2)
                .all(|w| w[0][0] < w[1][0] && w[0][1] <= w[1][1])
        );
        // The spline through them rises too, and only reaches white at white.
        let curve = color::spline(&points);
        let samples: Vec<f32> = (0..=1000).map(|i| curve(i as f32 / 1000.0)).collect();
        assert!(samples.windows(2).all(|w| w[1] >= w[0]));
        assert!(samples[..990].iter().all(|&v| v < 1.0));
        // A mid-grey card, 0.18, is lifted to about 0.44, as Adobe renders it.
        assert_that!(curve(0.18), near(0.44, 0.01));
    }

    #[test]
    fn a_look_table_without_its_divisions_is_ignored() {
        let raw = under_d50(vec![
            Field(PROFILE_LOOK_TABLE_DIMS, 4, vec![2, 1, 2]),
            floats(PROFILE_LOOK_TABLE_DATA, [[5.0, 1.0, 1.0]; 4].as_flattened()),
        ]);
        assert_that!(raw.look_table, none());
    }

    #[test]
    fn monochrome_images_have_no_profile_rendering() {
        let mut fields = image_fields(2, 2, 8, UNCOMPRESSED, LINEAR_RAW, 1);
        fields.push(floats(PROFILE_TONE_CURVE, &[0.0, 0.0, 1.0, 1.0]));
        let raw = decode(&build(fields, &[vec![1, 2, 3, 4]], false, true)).unwrap();
        assert_that!(raw.tone_curve, none());
    }

    #[rstest]
    #[case::not_finite([f32::NAN, 1.0, 1.0])]
    #[case::negative_saturation([0.0, -1.0, 1.0])]
    #[case::negative_value([0.0, 1.0, -1.0])]
    fn hue_sat_maps_with_bad_entries_are_ignored(#[case] bad: [f32; 3]) {
        let mut table = [[0.0, 1.0, 1.0]; 12];
        table[7] = bad;
        assert_that!(
            under_d50(hue_sat_map([6, 2], &table, &[])).hue_sat_map,
            none()
        );
    }

    #[rstest]
    #[case::one_level_for_the_whole_pattern(vec![64], Some(64.0))]
    #[case::two_levels_for_four(vec![64, 65], None)]
    #[case::none_at_all(vec![], None)]
    fn black_level_lists_must_match_their_pattern(
        #[case] levels: Vec<u32>,
        #[case] expected: Option<f32>,
        #[values(vec![2, 2], vec![0, 2])] dim: Vec<u32>,
    ) {
        let (bytes, _) = cfa_dng(
            12,
            true,
            vec![
                Field(BLACK_LEVEL_REPEAT_DIM, 3, dim),
                Field(BLACK_LEVEL, 3, levels),
            ],
        );
        match expected {
            Some(level) => assert_that!(decode(&bytes).unwrap().black.at(1, 1, 0, 1), eq(level)),
            None => assert_that!(
                decode(&bytes).unwrap_err().to_string(),
                contains_substring("black levels")
            ),
        }
    }

    #[test]
    fn white_levels_must_be_one_or_one_per_sample() {
        let bytes = linear_dng(5, 3, 2, false, vec![Field(WHITE_LEVEL, 3, vec![200, 210])]);
        let err = decode(&bytes).unwrap_err();
        assert_that!(err.to_string(), contains_substring("level lists"));
    }

    #[gtest]
    fn malformed_areas_and_crops_fall_back_to_the_whole_image() {
        let (bytes, _) = cfa_dng(
            12,
            true,
            vec![
                Field(ACTIVE_AREA, 4, vec![0, 2]),
                Field(DEFAULT_CROP_ORIGIN, 5, ratios(&[1, 1], 1)),
                Field(DEFAULT_CROP_SIZE, 5, ratios(&[2], 1)),
            ],
        );
        let raw = decode(&bytes).unwrap();
        expect_that!(raw.active_area, eq((0, 0, 6, 4)));
        expect_that!(raw.crop, eq((0, 0, 6, 4)));
    }

    #[test]
    fn a_crop_size_without_an_origin_starts_at_the_corner() {
        let (bytes, _) = cfa_dng(
            12,
            true,
            vec![Field(DEFAULT_CROP_SIZE, 5, ratios(&[4, 3], 1))],
        );
        assert_that!(decode(&bytes).unwrap().crop, eq((0, 0, 4, 3)));
    }

    /// An opcode list's bytes: a 4-byte WarpFisheye (opcode 2, not read) per flag,
    /// big-endian.
    fn opcode_list(flags: &[u32]) -> Vec<u32> {
        let mut words = vec![flags.len() as u32];
        for &f in flags {
            words.extend([2, 0x0103_0000, f, 4, 0]);
        }
        words
            .iter()
            .flat_map(|w| w.to_be_bytes())
            .map(u32::from)
            .collect()
    }

    #[rstest]
    #[case::all_optional(opcode_list(&[1, 3]), None)]
    #[case::one_required(opcode_list(&[1, 2]), Some("required opcode 2"))]
    #[case::cut_short(opcode_list(&[1])[..20].to_vec(), Some("truncated"))]
    #[case::empty(vec![], None)]
    #[case::count_cut_short(vec![0, 0], Some("truncated"))]
    fn required_opcodes_are_refused_and_optional_ones_skipped(
        #[values(0, 1, 2)] list: usize,
        #[case] bytes: Vec<u32>,
        #[case] refusal: Option<&str>,
    ) {
        let (dng, _) = cfa_dng(12, true, vec![Field(OPCODE_LISTS[list], 7, bytes)]);
        match refusal {
            None => assert!(decode(&dng).is_ok()),
            Some(message) => {
                let err = decode(&dng).unwrap_err().to_string();
                assert_that!(err, contains_substring(message));
                assert_that!(err, contains_substring(format!("OpcodeList{}", list + 1)));
            }
        }
    }

    #[test]
    fn planar_configuration_is_moot_for_one_sample() {
        let (bytes, _) = cfa_dng(12, true, vec![Field(PLANAR_CONFIGURATION, 3, vec![2])]);
        assert!(decode(&bytes).is_ok());
    }

    #[rstest]
    #[case::rggb([0, 1, 1, 2], true)]
    #[case::bggr([2, 1, 1, 0], true)]
    #[case::grbg([1, 0, 2, 1], true)]
    #[case::gbrg([1, 2, 0, 1], true)]
    #[case::greens_in_a_row([1, 1, 0, 2], false)]
    #[case::greens_in_a_column([1, 0, 1, 2], false)]
    #[case::two_reds([1, 0, 0, 1], false)]
    fn only_bayer_filters_are_taken(#[case] pattern: [u8; 4], #[case] bayer: bool) {
        let (bytes, _) = cfa_dng(
            12,
            true,
            vec![Field(CFA_PATTERN, 1, pattern.map(u32::from).to_vec())],
        );
        match decode(&bytes) {
            Ok(raw) => assert_that!((bayer, raw.cfa), eq((true, Some(Cfa::bayer(pattern))))),
            Err(e) => {
                assert!(!bayer, "{pattern:?}: {e}");
                assert_that!(e.to_string(), contains_substring("not a Bayer"));
            }
        }
    }

    #[rstest]
    #[case::rggb([0, 1, 1, 2], Some(true))]
    #[case::gbrg([1, 2, 0, 1], Some(false))]
    #[case::bggr([2, 1, 1, 0], None)]
    fn gopro_vc5_strips_decode_under_the_two_filters_gopro_writes(
        #[case] pattern: [u8; 4],
        #[case] red_first: Option<bool>,
    ) {
        use crate::vc5::tests::{SIDE, flat, zeros};
        let stream = flat(zeros);
        let side = SIDE as u32;
        let mut fields = image_fields(side, side, 16, vc5::COMPRESSION, CFA, 1);
        fields.extend([
            Field(ROWS_PER_STRIP, 4, vec![side]),
            Field(CFA_REPEAT_PATTERN_DIM, 3, vec![2, 2]),
            Field(CFA_PATTERN, 1, pattern.map(u32::from).to_vec()),
        ]);
        let got =
            decode(&build(fields, std::slice::from_ref(&stream), false, true)).map(|raw| raw.data);
        match red_first {
            Some(red_first) => {
                let want = vc5::decode(&stream, SIDE, SIDE, red_first).unwrap();
                assert_that!(got.unwrap(), eq(&want));
            }
            None => assert_that!(
                got.err().unwrap().to_string(),
                contains_substring("neither RGGB nor GBRG")
            ),
        }
    }

    /// A 4x3 RGB image of 16-bit samples `(i * 997 + 123) % 65536`, lossless JPEG XL
    /// (made by ffmpeg's libjxl).
    const SMALL_JXL: [u8; 112] = [
        0x00, 0x00, 0x00, 0x0c, 0x4a, 0x58, 0x4c, 0x20, 0x0d, 0x0a, 0x87, 0x0a, 0x00, 0x00, 0x00,
        0x14, 0x66, 0x74, 0x79, 0x70, 0x6a, 0x78, 0x6c, 0x20, 0x00, 0x00, 0x00, 0x00, 0x6a, 0x78,
        0x6c, 0x20, 0x00, 0x00, 0x00, 0x09, 0x6a, 0x78, 0x6c, 0x6c, 0x0a, 0x00, 0x00, 0x00, 0x47,
        0x6a, 0x78, 0x6c, 0x63, 0xff, 0x0a, 0x10, 0x30, 0xfc, 0x40, 0x02, 0x08, 0x00, 0x01, 0x00,
        0xc8, 0x00, 0x4b, 0x38, 0x69, 0x98, 0xca, 0x83, 0xf7, 0x4b, 0x28, 0x04, 0x48, 0x78, 0x64,
        0x50, 0xdd, 0xb6, 0x1e, 0x41, 0xd2, 0xa0, 0x8c, 0x01, 0x2e, 0x10, 0x0c, 0xc0, 0xb6, 0x1f,
        0xaf, 0x7b, 0x57, 0xe5, 0x3f, 0x2a, 0x86, 0x2a, 0xaf, 0xf2, 0x2a, 0x9f, 0xab, 0x2a, 0xaf,
        0xf2, 0x01, 0xb0, 0x00, 0x60, 0x0c, 0x00,
    ];

    #[gtest]
    fn a_jpeg_xl_tile_gives_back_its_integers() {
        let want: Vec<u16> = (0..36u32)
            .map(|i| ((i * 997 + 123) % 65536) as u16)
            .collect();
        expect_that!(jpeg_xl(&SMALL_JXL, 4, 3, 3), ok(eq(&want)));
        // Taller places take it; another width, channel count, or damage is refused.
        expect_that!(jpeg_xl(&SMALL_JXL, 4, 8, 3), ok(eq(&want)));
        expect_that!(jpeg_xl(&SMALL_JXL, 5, 3, 3), err(anything()));
        expect_that!(jpeg_xl(&SMALL_JXL, 4, 2, 3), err(anything()));
        expect_that!(jpeg_xl(&SMALL_JXL, 4, 3, 1), err(anything()));
        expect_that!(jpeg_xl(&SMALL_JXL[..60], 4, 3, 3), err(anything()));
    }

    #[test]
    fn a_non_rectangular_filter_layout_is_refused() {
        let (bytes, _) = cfa_dng(12, true, vec![Field(CFA_LAYOUT, 3, vec![2])]);
        let err = decode(&bytes).unwrap_err();
        assert_that!(err.to_string(), contains_substring("rectangular"));
    }

    #[rstest]
    #[case::x_trans(6, b"GGRGGBGGBGGRBRGRBGGGBGGRGGRGGBRBGBRG".to_vec(), true)]
    #[case::cmyg(2, vec![3, 4, 5, 6], false)]
    #[case::too_big(7, vec![1; 49], false)]
    fn filters_up_to_6x6_of_red_green_and_blue_are_taken(
        #[case] n: u32,
        #[case] pattern: Vec<u8>,
        #[case] taken: bool,
    ) {
        let colours: Vec<u32> = pattern
            .iter()
            .map(|&c| match c {
                b'R' => 0,
                b'G' => 1,
                b'B' => 2,
                c => u32::from(c),
            })
            .collect();
        let (bytes, _) = cfa_dng(
            12,
            true,
            vec![
                Field(CFA_REPEAT_PATTERN_DIM, 3, vec![n, n]),
                Field(CFA_PATTERN, 1, colours.clone()),
            ],
        );
        match decode(&bytes) {
            Ok(raw) => {
                assert!(taken);
                let cfa = raw.cfa.unwrap();
                assert_that!(cfa.size(), eq((6, 6)));
                assert_that!(u32::from(cfa.at(1, 2)), eq(colours[8]));
            }
            Err(e) => assert!(!taken, "{e}"),
        }
    }

    #[rstest]
    #[case::as_shot_neutral(Field(AS_SHOT_NEUTRAL, 5, ratios(&[1, 2, 4], 4)), [0.25, 0.5, 1.0])]
    // Unusable as-shot tags leave the shot lit by D65.
    #[case::a_zero_neutral(Field(AS_SHOT_NEUTRAL, 5, ratios(&[0, 1, 1], 1)), color::D65)]
    #[case::d65_white(Field(AS_SHOT_WHITE_XY, 5, ratios(&[3127, 3290], 10_000)), [0.950_456, 1.0, 1.089_058])]
    #[case::white_without_blue(Field(AS_SHOT_WHITE_XY, 5, ratios(&[1, 1], 2)), color::D65)]
    fn the_neutral_comes_from_the_shot(#[case] field: Field, #[case] expected: [f32; 3]) {
        let mut extra = d65_identity();
        extra.push(field);
        let raw = decode(&cfa_dng(12, true, extra).0).unwrap();
        for (got, want) in raw.neutral.iter().zip(expected) {
            assert_that!(*got, near(want, 1e-4));
        }
    }

    #[test]
    fn a_white_of_no_luminance_is_ignored() {
        // With every matrix entry positive, x / 0 would reach the camera as an infinite but
        // positive neutral. D65's is taken instead: its XYZ summed by every row.
        let raw = decode(
            &cfa_dng(
                12,
                true,
                vec![
                    Field(CALIBRATION_ILLUMINANT[0], 3, vec![21]),
                    Field(COLOR_MATRIX[0], 10, ratios(&[1; 9], 1)),
                    Field(AS_SHOT_WHITE_XY, 5, vec![3, 10, 0, 1]),
                ],
            )
            .0,
        )
        .unwrap();
        assert_that!(raw.neutral, each(near(color::D65.iter().sum(), 1e-4)));
    }

    #[test]
    fn without_a_colour_matrix_the_neutral_is_still_read() {
        let raw = decode(
            &cfa_dng(
                12,
                true,
                vec![Field(AS_SHOT_NEUTRAL, 5, ratios(&[1, 2, 4], 4))],
            )
            .0,
        )
        .unwrap();
        assert_that!(raw.xyz_to_cam, none());
        assert_that!(raw.neutral, eq([0.25, 0.5, 1.0]));
    }

    #[rstest]
    #[case::offsets(TILE_OFFSETS)]
    #[case::byte_counts(TILE_BYTE_COUNTS)]
    fn every_tile_must_be_listed(#[case] tag: u16) {
        // 5x3 in 2x2 tiles needs six.
        let mut bytes = linear_dng(5, 3, 2, false, vec![]);
        set_count(&mut bytes, tag, 5);
        let err = decode(&bytes).unwrap_err();
        assert_that!(err.to_string(), contains_substring("fewer tiles"));
    }

    /// A 5x7 linear DNG in lossless strips of four rows, the last encoding `last_rows`.
    fn short_last_strip(last_rows: usize) -> (Vec<u8>, Vec<u16>) {
        let samples: Vec<u16> = (0..105).collect();
        let strips = [
            encode(&samples[..60], 5, 3, 8, 1),
            encode(&samples[60..60 + 15 * last_rows], 5, 3, 8, 1),
        ];
        let mut fields = image_fields(5, 7, 8, LOSSLESS_JPEG, LINEAR_RAW, 3);
        fields.push(Field(ROWS_PER_STRIP, 4, vec![4]));
        (build(fields, &strips, false, true), samples)
    }

    #[rstest]
    #[case::dng_1_0(vec![1, 0, 0, 0], true)]
    #[case::dng_1_1(vec![1, 1, 0, 0], false)]
    #[case::dng_1_4(vec![1, 4, 0, 0], false)]
    fn dng_1_0_codes_the_32768_difference_its_own_way(
        #[case] version: Vec<u32>,
        #[case] extra_bits: bool,
    ) {
        // 16-bit samples whose differences include 32768, coded the way `version` writes them.
        let samples: Vec<u16> = [0, 32768, 0, 5, 32773, 5].repeat(4);
        let strip = crate::jpeg::tests::encode_restarting(&samples, 2, 3, 16, 1, 0, extra_bits);
        let mut fields = image_fields(2, 4, 16, LOSSLESS_JPEG, LINEAR_RAW, 3);
        fields.push(Field(DNG_VERSION, 1, version));
        let bytes = build(fields, &[strip], false, true);
        assert_that!(decode(&bytes).map(|r| r.data), ok(eq(&samples)));
    }

    #[gtest]
    fn a_last_strip_may_hold_only_the_rows_left() {
        let (bytes, samples) = short_last_strip(3);
        expect_that!(decode(&bytes).map(|r| r.data), ok(eq(&samples)));
        // A row short of the three left: refused by the stream's sample count.
        let (bytes, _) = short_last_strip(2);
        expect_that!(
            decode(&bytes),
            err(displays_as(contains_substring("lossless JPEG holds")))
        );
    }

    #[rstest]
    #[case::colour_filter(CFA, 1)]
    #[case::monochrome(LINEAR_RAW, 1)]
    fn lossy_tiles_are_only_taken_for_linear_rgb(#[case] photometric: u32, #[case] cpp: u32) {
        let jpeg = include_bytes!("../testdata/grey16.jpg").to_vec();
        let mut fields = image_fields(16, 16, 8, LOSSY_JPEG, photometric, cpp);
        fields.extend([
            Field(TILE_WIDTH, 4, vec![16]),
            Field(TILE_LENGTH, 4, vec![16]),
        ]);
        let err = decode(&build(fields, &[jpeg], true, true)).unwrap_err();
        assert_that!(err.to_string(), contains_substring("compression 34892"));
    }

    /// One small DNG per decoder path, for the fuzzer to start from.
    pub(super) fn seed_files() -> Vec<(&'static str, Vec<u8>)> {
        let jpeg = include_bytes!("../testdata/grey16.jpg").to_vec();
        let mut lossy = image_fields(16, 16, 8, LOSSY_JPEG, LINEAR_RAW, 3);
        lossy.extend([
            Field(TILE_WIDTH, 4, vec![16]),
            Field(TILE_LENGTH, 4, vec![16]),
        ]);
        let table = vec![Field(
            LINEARIZATION_TABLE,
            3,
            (0..256).map(|v| v * 2).collect(),
        )];
        vec![
            ("cfa_12bit_be_strips.dng", cfa_dng(12, false, vec![]).0),
            (
                "cfa_16bit_le_strips.dng",
                cfa_dng(16, true, vec![Field(ACTIVE_AREA, 4, vec![0, 2, 4, 6])]).0,
            ),
            (
                "linear_lossless_tiles.dng",
                linear_dng(5, 3, 2, false, vec![]),
            ),
            (
                "linear_lossless_strips_table.dng",
                linear_dng(5, 3, 2, true, table),
            ),
            ("linear_lossy_tile.dng", build(lossy, &[jpeg], true, true)),
        ]
    }

    #[test]
    fn every_truncation_errors_or_decodes_without_panicking() {
        for bytes in [
            cfa_dng(12, false, vec![]).0,
            linear_dng(5, 3, 2, false, vec![]),
        ] {
            for cut in 0..bytes.len() {
                if let Ok(raw) = decode(&bytes[..cut]) {
                    let _ = raw.develop();
                }
            }
        }
    }

    #[rstest]
    #[case::half_ones(2, 0x3c00, 1)]
    #[case::half_black(2, 0x67ff, 2047)]
    #[case::half_negative(2, 0xc000, 0)]
    #[case::half_nan(2, 0x7e00, 0)]
    #[case::half_subnormal(2, 0x0001, 0)]
    #[case::dng24_black(3, 73 << 16 | 65472, 2047)]
    #[case::dng24_negative(3, 1 << 23 | 63 << 16, 0)]
    #[case::single_rounds(4, 2047.4f32.to_bits(), 2047)]
    #[case::single_saturates(4, 1e9f32.to_bits(), 65535)]
    fn stored_floats_become_samples(#[case] bytes: usize, #[case] v: u32, #[case] want: u16) {
        let tile = FloatTile {
            deflated: false,
            predictor: 1,
            bytes,
            cpp: 1,
            little: true,
        };
        assert_that!(tile.to_u16(v), eq(want));
    }

    #[rstest]
    #[case::half_one_sample(2, 1, 3)]
    #[case::dng24_pairs(3, 2, 34894)]
    #[case::single_rgb_fours(4, 3, 34895)]
    #[case::half_no_predictor(2, 2, 1)]
    fn deflated_float_rows_decode(
        #[case] bytes: usize,
        #[case] cpp: usize,
        #[case] predictor: u32,
    ) {
        let (row_len, rows) = (7 * cpp, 3);
        let samples: Vec<u16> = (0..row_len * rows)
            .map(|i| (i * 37 % 2000) as u16)
            .collect();
        // Small integers are exact in every format: write each as its float's bits.
        let bits_of = |v: u16| -> u32 {
            let f = f32::from(v).to_bits();
            let (e, m) = ((f >> 23 & 0xff) as i32 - 127, f & 0x7f_ffff);
            match (v, bytes) {
                (0, _) => 0,
                (_, 4) => f,
                (_, 2) => ((e + 15) as u32) << 10 | m >> 13,
                _ => ((e + 63) as u32) << 16 | m >> 7,
            }
        };
        let mut stored = Vec::new();
        for row in samples.chunks(row_len) {
            let words: Vec<u32> = row.iter().map(|&v| bits_of(v)).collect();
            let mut bytes_out: Vec<u8> = if predictor == 1 {
                words
                    .iter()
                    .flat_map(|w| w.to_le_bytes()[..bytes].to_vec())
                    .collect()
            } else {
                (0..bytes)
                    .flat_map(|b| {
                        words
                            .iter()
                            .map(move |w| (w >> (8 * (bytes - 1 - b))) as u8)
                    })
                    .collect()
            };
            if let Some(k) = FLOAT_PREDICTORS.iter().position(|&p| p == predictor) {
                let stride = cpp << k;
                for i in (stride..bytes_out.len()).rev() {
                    bytes_out[i] = bytes_out[i].wrapping_sub(bytes_out[i - stride]);
                }
            }
            stored.extend(bytes_out);
        }
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&stored, 6);
        let tile = FloatTile {
            deflated: true,
            predictor,
            bytes,
            cpp,
            little: true,
        };
        assert_that!(tile.decode(&packed, row_len, rows).unwrap(), eq(&samples));
        assert_that!(
            tile.decode(&packed, row_len, rows + 1)
                .unwrap_err()
                .to_string(),
            contains_substring("shorter")
        );
    }
}

#[cfg(test)]
mod seeds {
    /// Regenerate the seeds of the `raw` fuzz target, which takes every format: one file per
    /// DNG decoder path and one per other container, so the fuzzer starts past each magic. Run
    /// with `FCS_RAW_SEEDS=../fuzz/seeds/raw cargo test -- --ignored write_fuzz_seeds`.
    #[test]
    #[ignore = "writes files"]
    fn write_fuzz_seeds() {
        let dir =
            std::path::PathBuf::from(std::env::var_os("FCS_RAW_SEEDS").expect("FCS_RAW_SEEDS"));
        std::fs::create_dir_all(&dir).unwrap();
        for (name, bytes) in all_seeds() {
            std::fs::write(dir.join(name), bytes).unwrap();
        }
    }

    fn all_seeds() -> Vec<(&'static str, Vec<u8>)> {
        [
            super::tests::seed_files(),
            crate::arri::tests::fuzz_seeds(),
            crate::camera::tests::fuzz_seeds(),
            crate::cr3::tests::fuzz_seeds(),
            crate::crw::tests::fuzz_seeds(),
            crate::fuji::tests::fuzz_seeds(),
            crate::lri::tests::fuzz_seeds(),
            crate::minolta::tests::fuzz_seeds(),
            crate::phaseone::tests::fuzz_seeds(),
            crate::rendered::tests::fuzz_seeds(),
            crate::x3f::tests::fuzz_seeds(),
        ]
        .concat()
    }

    #[test]
    fn every_seed_decodes_and_fits_the_fuzzers_input_cap() {
        for (name, bytes) in all_seeds() {
            // safety.yml runs the raw target with -max_len=65536; a longer seed is cut short.
            assert!(bytes.len() <= 65536, "{name}: {} bytes", bytes.len());
            crate::decode(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        }
    }
}
