//! A decoded RAW image, whatever format it came from.

use crate::develop::color::HueSatMap;
use crate::develop::demosaic::Cfa;
use crate::dng::opcodes::Warp;
use crate::geometry::Rect;
use crate::{Error, Result};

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
    /// asks for: `0.0` develops as LibRaw and rawler do. A Blackmagic camera's is held to +1,
    /// as they declare +2 to +4 EV on data already well exposed.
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

impl Raw {
    /// Refuses parts that disagree, which the decoders never make but a caller can, as every
    /// field is public: developing them would panic or never end.
    pub(crate) fn check(&self) -> Result<()> {
        let holds = |len: usize, sides: &[usize]| {
            let need = sides
                .iter()
                .try_fold(1usize, |n, &side| n.checked_mul(side));
            need.is_some_and(|n| n <= len)
        };
        if !matches!(self.cpp, 1 | 3) {
            return Err(Error::Inconsistent(
                "RAW image has neither one nor three samples per pixel".into(),
            ));
        }
        if !holds(self.data.len(), &[self.width, self.height, self.cpp]) {
            return Err(Error::Inconsistent(
                "RAW image has too few samples for its size".into(),
            ));
        }
        // In 64 bits: a corner and a size can pass 32 together.
        let inside = |(x, y, w, h): Rect, width: u64, height: u64| {
            u64::from(x) + u64::from(w) <= width && u64::from(y) + u64::from(h) <= height
        };
        if !inside(self.active_area, self.width as u64, self.height as u64) {
            return Err(Error::Inconsistent(
                "RAW image is smaller than its active area".into(),
            ));
        }
        let (_, _, width, height) = self.active_area;
        if !inside(self.crop, width.into(), height.into()) {
            return Err(Error::Inconsistent(
                "RAW default crop leaves the active area".into(),
            ));
        }
        let (rows, cols) = self.black.repeat;
        if rows == 0 || cols == 0 || !holds(self.black.levels.len(), &[rows, cols, self.cpp]) {
            return Err(Error::Inconsistent(
                "RAW black levels do not fill their pattern".into(),
            ));
        }
        for map in [&self.hue_sat_map, &self.look_table].into_iter().flatten() {
            let [hue, saturation, value] = map.divisions;
            if hue < 1 || saturation < 2 || value < 1 || !holds(map.entries.len(), &map.divisions) {
                return Err(Error::Inconsistent(
                    "RAW colour map does not fill its divisions".into(),
                ));
            }
        }
        if self
            .tone_curve
            .as_ref()
            .is_some_and(|curve| curve.len() < 2)
        {
            return Err(Error::Inconsistent(
                "RAW tone curve has fewer than two points".into(),
            ));
        }
        if self
            .warp
            .as_ref()
            .is_some_and(|warp| warp.planes.is_empty())
        {
            return Err(Error::Inconsistent(
                "RAW lens correction has no coefficients".into(),
            ));
        }
        Ok(())
    }
}

/// Black levels: a repeating pattern plus per-row and per-column deltas.
#[derive(Clone, Debug)]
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

impl Default for Black {
    /// Black at zero, for one sample a pixel or three.
    fn default() -> Self {
        Black {
            repeat: (1, 1),
            levels: vec![0.0; 3],
            rows: Vec::new(),
            cols: Vec::new(),
        }
    }
}

impl Black {
    /// The black level of sample `s` at active-area row `row`, column `col`.
    /// Not public: it trusts the pattern to be filled, which [`Raw::check`] sees to.
    pub(crate) fn at(&self, row: usize, col: usize, s: usize, cpp: usize) -> f32 {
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
