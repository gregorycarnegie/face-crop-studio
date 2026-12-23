//! A decoded RAW image, whatever format it came from.

use crate::develop::color::HueSatMap;
use crate::develop::demosaic::Cfa;
use crate::dng::opcodes::Warp;
use crate::geometry::Rect;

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
