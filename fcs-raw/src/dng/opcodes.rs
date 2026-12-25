//! DNG opcode lists (DNG specification 1.6, chapter 7): fixes the camera asks a reader to
//! apply. OpcodeList1 works on the stored samples, OpcodeList2 on the samples mapped to
//! linear 0..1 over the active area, OpcodeList3 on the demosaiced image. List 3's
//! per-pixel gains are applied here before demosaicing, to each sample's colour plane, as
//! they commute with it; its warp waits for [`warp`] after demosaicing.

use crate::{Black, Cfa, Error, Result};
use rayon::prelude::*;
use std::ops::Range;
use wide::{f32x8, f64x4, i32x8};

const WARP_RECTILINEAR: u32 = 1;
const FIX_VIGNETTE_RADIAL: u32 = 3;
const FIX_BAD_PIXELS_CONSTANT: u32 = 4;
const FIX_BAD_PIXELS_LIST: u32 = 5;
const MAP_TABLE: u32 = 7;
const MAP_POLYNOMIAL: u32 = 8;
const GAIN_MAP: u32 = 9;

/// The opcodes read in each list, by list number.
fn supported(list: usize, id: u32) -> bool {
    match id {
        FIX_VIGNETTE_RADIAL | MAP_TABLE | MAP_POLYNOMIAL | GAIN_MAP => true,
        FIX_BAD_PIXELS_CONSTANT | FIX_BAD_PIXELS_LIST => list == 1,
        WARP_RECTILINEAR => list == 3,
        _ => false,
    }
}

/// One opcode: its id and parameters.
pub(crate) struct Opcode<'a> {
    id: u32,
    params: &'a [u8],
}

/// The opcodes of list `n` (1 to 3) this reads, skipping optional ones it does not and
/// refusing required ones.
pub(crate) fn parse(list: &[u8], n: usize) -> Result<Vec<Opcode<'_>>> {
    let truncated = || format!("DNG OpcodeList{n} is truncated");
    // DJI drones write an empty list: no count, no opcodes.
    if list.is_empty() {
        return Ok(Vec::new());
    }
    let mut r = Reader { b: list, at: 0 };
    let count = r.u32().ok_or_else(truncated)?;
    let mut out = Vec::new();
    // Each opcode takes at least 16 bytes, so a crafted count runs out of list quickly.
    for _ in 0..count {
        let (id, _version, flags, len) = (r.u32(), r.u32(), r.u32(), r.u32());
        let (Some(id), Some(flags), Some(len)) = (id, flags, len) else {
            return Err(truncated().into());
        };
        let params = r.take(len as usize).ok_or_else(truncated)?;
        if supported(n, id) {
            out.push(Opcode { id, params });
        } else if flags & 1 == 0 {
            return Err(Error::Unsupported(format!(
                "DNG OpcodeList{n} has required opcode {id}, which is not supported"
            )));
        }
    }
    Ok(out)
}

/// Big-endian reads, as opcode lists are whatever the file's byte order.
struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let v = self.b.get(self.at..self.at.checked_add(n)?)?;
        self.at += n;
        Some(v)
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_be_bytes(self.take(4)?.try_into().ok()?))
    }
    fn f32(&mut self) -> Option<f32> {
        Some(f32::from_be_bytes(self.take(4)?.try_into().ok()?))
    }
    fn f64(&mut self) -> Option<f64> {
        Some(f64::from_be_bytes(self.take(8)?.try_into().ok()?))
    }
    fn u16(&mut self) -> Option<u16> {
        Some(u16::from_be_bytes(self.take(2)?.try_into().ok()?))
    }
}

/// The samples an opcode list works on.
pub(crate) struct Stage<'a> {
    pub data: &'a mut [u16],
    /// Stored width, in pixels.
    pub width: usize,
    pub cpp: usize,
    /// The stage within the stored image: x, y, width, height.
    pub area: (usize, usize, usize, usize),
    /// For list 3 on a filter array: each sample's plane is its colour.
    pub cfa: Option<Cfa>,
    /// Black and white, mapping samples to 0..1; without them, stored values over 65535.
    pub levels: Option<(&'a Black, [f32; 3])>,
}

impl Stage<'_> {
    fn index(&self, y: usize, x: usize, s: usize) -> usize {
        ((self.area.1 + y) * self.width + self.area.0 + x) * self.cpp + s
    }

    /// Applies opcodes that change each sample by itself: one pass over the rows, each row
    /// taken through all of them in turn.
    fn run(&mut self, ops: &mut Vec<RowOp>) {
        let ops = std::mem::take(ops);
        let (_, ay, _, h) = self.area;
        if ops.is_empty() {
            return;
        }
        self.data
            .par_chunks_mut((self.width * self.cpp).max(1))
            .skip(ay)
            .take(h)
            .enumerate()
            .for_each(|(y, row)| ops.iter().for_each(|op| op(y, row)));
    }

    /// `f` over the samples of the area an opcode's first eight values give, a run of one
    /// row's samples of one plane at a time (told the plane and the row).
    fn each_in_area<'f>(
        &self,
        r: &mut Reader,
        f: impl Fn(usize, usize, Samples) + Sync + 'f,
    ) -> Option<RowOp<'f>>
    where
        Self: 'f,
    {
        let [
            top,
            left,
            bottom,
            right,
            plane,
            planes,
            row_pitch,
            col_pitch,
        ] = [(); 8].map(|_| r.u32().map(|v| v as usize));
        let (_, _, w, h) = self.area;
        let area = (top?..bottom?.min(h), left?..right?.min(w));
        let planes = plane?..plane?.saturating_add(planes?);
        let pitches = (row_pitch?.max(1), col_pitch?.max(1));
        Some(self.each_of(area, pitches, planes, f))
    }

    /// As [`Stage::each_in_area`], given the rows and columns, how far apart they are, and
    /// the planes.
    fn each_of<'f>(
        &self,
        (rows, cols): (Range<usize>, Range<usize>),
        (row_pitch, col_pitch): (usize, usize),
        planes: Range<usize>,
        f: impl Fn(usize, usize, Samples) + Sync + 'f,
    ) -> RowOp<'f>
    where
        Self: 'f,
    {
        let (ax, _, w, _) = self.area;
        let (cpp, cfa, levels) = (self.cpp, self.cfa, self.levels);
        // Columns this many pitches apart repeat both the filter and the black pattern.
        let repeats = |n: usize| {
            let across = |c: usize| n.saturating_mul(col_pitch).is_multiple_of(c);
            across(cfa.map_or(1, |c| c.size().0)) && across(levels.map_or(1, |(b, _)| b.repeat.1))
        };
        let period = (1..cols.len().max(2))
            .find(|&n| repeats(n))
            .unwrap_or(cols.len().max(1));
        let step = period.saturating_mul(col_pitch);
        Box::new(move |y, row| {
            if !rows.contains(&y) || !(y - rows.start).is_multiple_of(row_pitch) {
                return;
            }
            for first in cols.clone().step_by(col_pitch).take(period) {
                for s in 0..cpp {
                    let p = cfa.map_or(s, |c| usize::from(c.at(y, first)));
                    if planes.contains(&p) {
                        let samples = Samples {
                            row: &mut row[ax * cpp + s..][..(w - 1) * cpp + 1],
                            columns: (first..cols.end).step_by(step),
                            cpp,
                            black: levels.map(|(b, _)| b.base(y, first, s, cpp)),
                            white: levels.map_or(65535.0, |(_, white)| white[s]),
                            deltas: levels.map_or(&[], |(b, _)| &b.cols),
                        };
                        f(p - planes.start, y, samples);
                    }
                }
            }
        })
    }
}

/// A change to the samples of one row of the stage, given its number and the stored row.
type RowOp<'a> = Box<dyn Fn(usize, &mut [u16]) + Sync + 'a>;

/// Samples of one plane in a row that share a black level but for their columns' deltas.
struct Samples<'a, C = std::iter::StepBy<Range<usize>>> {
    /// The row from the plane's first sample on, a pixel every `cpp`.
    row: &'a mut [u16],
    columns: C,
    cpp: usize,
    /// `None` maps stored values over 65535.
    black: Option<f32>,
    white: f32,
    deltas: &'a [f32],
}

impl<C: Iterator<Item = usize>> Samples<'_, C> {
    /// Applies `f`, given a sample's column and its value mapped to 0..1.
    fn change(self, f: impl Fn(usize, f32) -> f32) {
        let black = self.black.unwrap_or(0.0);
        let change = |x: usize, v: &mut u16, black: f32| {
            let range = (self.white - black).max(1.0);
            *v = nearest(black + f(x, (f32::from(*v) - black) / range) * range);
        };
        if self.deltas.is_empty() {
            self.columns
                .for_each(|x| change(x, &mut self.row[x * self.cpp], black));
        } else {
            self.columns.for_each(|x| {
                let delta = self.deltas.get(x).copied().unwrap_or(0.0);
                change(x, &mut self.row[x * self.cpp], black + delta);
            });
        }
    }
}

impl Samples<'_> {
    /// Multiplies each by its column's gain, `down` of the way from `above` to `below`.
    fn gain(self, above: &[f32], below: &[f32], down: f32) {
        let mut ahead = self.columns.clone();
        let (first, second) = (ahead.next(), ahead.next());
        let mut done = 0;
        // A filter array's every other column, eight at a time and lane for lane as below.
        if let Some(x) = first
            && second == Some(x + 2)
            && self.cpp == 1
            && self.deltas.is_empty()
        {
            let s = f32x8::splat;
            let black = self.black.unwrap_or(0.0);
            let range = (self.white - black).max(1.0);
            let (black, range) = (s(black), s(range));
            let runs = self.row[x..].as_chunks_mut::<16>().0.iter_mut();
            let gains = above[x..]
                .as_chunks::<16>()
                .0
                .iter()
                .zip(below[x..].as_chunks::<16>().0);
            for (run, (above, below)) in runs.zip(gains).take(self.columns.len() / 8) {
                let every =
                    |g: &[f32; 16]| f32x8::from(std::array::from_fn::<f32, 8, _>(|i| g[2 * i]));
                let (above, below) = (every(above), every(below));
                let v = f32x8::from(std::array::from_fn::<f32, 8, _>(|i| f32::from(run[2 * i])));
                let v = (v - black) / range * (above + (below - above) * s(down));
                let v = (black + v * range).max(s(0.0)).min(s(65535.0));
                let whole = v.trunc_int();
                let up = (v - whole.round_float())
                    .simd_ge(s(0.5))
                    .select(s(1.0), s(0.0));
                let v = (whole + up.trunc_int()).to_array();
                for i in 0..8 {
                    run[2 * i] = v[i] as u16;
                }
                done += 8;
            }
        }
        let rest = Samples {
            columns: self.columns.clone().skip(done),
            row: self.row,
            cpp: self.cpp,
            black: self.black,
            white: self.white,
            deltas: self.deltas,
        };
        rest.change(|x, v| v * (above[x] + (below[x] - above[x]) * down));
    }
}

/// `v` rounded, halves up, and held to 0..=65535; NaN is 0. (As `round` then `clamp`, but
/// `round` is a library call where the CPU is only known to have SSE2.)
#[expect(clippy::manual_clamp)]
fn nearest(v: f32) -> u16 {
    let v = v.max(0.0).min(65535.0);
    let whole = v as i32;
    (whole + i32::from(v - whole as f32 >= 0.5)) as u16
}

/// A lens distortion correction (WarpRectilinear): per plane, radial `kr0..kr3` then
/// tangential `kt0, kt1`, about an optical centre given as a fraction of the image.
#[derive(Clone, Debug, PartialEq)]
pub struct Warp {
    /// One set of six coefficients per plane, or one for all.
    pub planes: Vec<[f64; 6]>,
    /// The optical centre: across, then down, as a fraction of the width and height.
    pub centre: [f64; 2],
}

/// Applies `ops` to `stage`, giving the warp to apply after demosaicing, if any.
pub(crate) fn apply(ops: &[Opcode], stage: &mut Stage) -> Result<Option<Warp>> {
    let mut warp = None;
    // Opcodes read but not yet applied, so that neighbours share a pass over the image.
    let mut pending = Vec::new();
    for op in ops {
        let bad = || format!("DNG opcode {} has damaged parameters", op.id);
        let mut r = Reader {
            b: op.params,
            at: 0,
        };
        match op.id {
            GAIN_MAP => pending.push(gain_map(stage, &mut r).ok_or_else(bad)?),
            MAP_TABLE => {
                let mut table_at = r.clone_at(32).ok_or_else(bad)?;
                let n = table_at.u32().ok_or_else(bad)? as usize;
                let table: Vec<u16> = (0..n).map_while(|_| table_at.u16()).collect();
                if table.len() != n || n == 0 {
                    return Err(bad().into());
                }
                let op = stage.each_in_area(&mut r, move |_, _, samples| {
                    samples.change(|_, v| {
                        let i = (v * 65535.0).round().clamp(0.0, (n - 1) as f32) as usize;
                        f32::from(table[i]) / 65535.0
                    })
                });
                pending.push(op.ok_or_else(bad)?);
            }
            MAP_POLYNOMIAL => {
                let mut c = r.clone_at(32).ok_or_else(bad)?;
                let degree = c.u32().filter(|&d| d <= 8).ok_or_else(bad)? as usize;
                let k: Vec<f64> = (0..=degree).map_while(|_| c.f64()).collect();
                if k.len() != degree + 1 {
                    return Err(bad().into());
                }
                let op = stage.each_in_area(&mut r, move |_, _, samples| {
                    samples.change(|_, v| {
                        let v = f64::from(v);
                        k.iter()
                            .rev()
                            .fold(0.0, |acc, &c| acc * v + c)
                            .clamp(0.0, 1.0) as f32
                    })
                });
                pending.push(op.ok_or_else(bad)?);
            }
            FIX_VIGNETTE_RADIAL => pending.push(vignette(stage, &mut r).ok_or_else(bad)?),
            FIX_BAD_PIXELS_CONSTANT => {
                let constant = r.u32().ok_or_else(bad)?;
                stage.run(&mut pending);
                let (w, h) = (stage.area.2, stage.area.3);
                let mut mask = Mask::new(w, h);
                if let Ok(constant) = u16::try_from(constant) {
                    let marks = mask.bits.par_chunks_mut(mask.words);
                    marks.enumerate().for_each(|(y, row)| {
                        let samples = &stage.data[stage.index(y, 0, 0)..][..w * stage.cpp];
                        for (bits, run) in row.iter_mut().zip(samples.chunks(64 * stage.cpp)) {
                            // Few runs hold any, and this test is a vector one.
                            if run.iter().fold(false, |any, &v| any | (v == constant)) {
                                for (x, pixel) in run.chunks_exact(stage.cpp).enumerate() {
                                    *bits |= u64::from(pixel.contains(&constant)) << x;
                                }
                            }
                        }
                    });
                }
                fix_pixels(stage, &mask);
            }
            FIX_BAD_PIXELS_LIST => {
                stage.run(&mut pending);
                let _phase = r.u32().ok_or_else(bad)?;
                let (points, rects) = (r.u32().ok_or_else(bad)?, r.u32().ok_or_else(bad)?);
                let (w, h) = (stage.area.2, stage.area.3);
                let mut mask = Mask::new(w, h);
                for _ in 0..points {
                    let (y, x) = (
                        r.u32().ok_or_else(bad)? as usize,
                        r.u32().ok_or_else(bad)? as usize,
                    );
                    if y < h && x < w {
                        mask.set(y, x);
                    }
                }
                for _ in 0..rects {
                    let [t, l, b, rr] = [(); 4].map(|_| r.u32().map(|v| v as usize));
                    let (t, l, b, rr) = (
                        t.ok_or_else(bad)?,
                        l.ok_or_else(bad)?,
                        b.ok_or_else(bad)?,
                        rr.ok_or_else(bad)?,
                    );
                    for y in t..b.min(h) {
                        (l..rr.min(w)).for_each(|x| mask.set(y, x));
                    }
                }
                fix_pixels(stage, &mask);
            }
            WARP_RECTILINEAR => {
                let n = r.u32().filter(|n| (1..=4).contains(n)).ok_or_else(bad)?;
                let planes = (0..n)
                    .map(|_| {
                        let mut k = [0.0; 6];
                        for v in &mut k {
                            *v = r.f64()?;
                        }
                        Some(k)
                    })
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(bad)?;
                let centre = [r.f64().ok_or_else(bad)?, r.f64().ok_or_else(bad)?];
                if planes
                    .iter()
                    .flatten()
                    .chain(&centre)
                    .any(|v| !v.is_finite())
                {
                    return Err(bad().into());
                }
                warp = Some(Warp { planes, centre });
            }
            _ => {}
        }
    }
    stage.run(&mut pending);
    Ok(warp)
}

impl<'a> Reader<'a> {
    /// A reader of the same bytes from `at`.
    fn clone_at(&self, at: usize) -> Option<Reader<'a>> {
        (at <= self.b.len()).then_some(Reader { b: self.b, at })
    }
}

/// GainMap: gains on a grid over the image (in fractions of its height and width),
/// interpolated between grid points and held at the grid's edges.
fn gain_map<'a>(stage: &Stage<'a>, r: &mut Reader) -> Option<RowOp<'a>> {
    let mut m = r.clone_at(32)?;
    let (points_v, points_h) = (m.u32()? as usize, m.u32()? as usize);
    let (spacing_v, spacing_h, origin_v, origin_h) = (m.f64()?, m.f64()?, m.f64()?, m.f64()?);
    let map_planes = m.u32()? as usize;
    let n = points_v.checked_mul(points_h)?.checked_mul(map_planes)?;
    if n == 0 || n > m.b.len() / 4 {
        return None;
    }
    let gains: Vec<f32> = (0..n).map_while(|_| m.f32()).collect();
    if gains.len() != n || gains.iter().any(|g| !g.is_finite()) {
        return None;
    }
    let (_, _, w, h) = stage.area;
    // Grid position and the weight of the next point, along one axis.
    let along = |pos: f64, origin: f64, spacing: f64, points: usize| -> (usize, f32) {
        let f = if spacing > 0.0 {
            (pos - origin) / spacing
        } else {
            0.0
        };
        let f = f.clamp(0.0, (points - 1) as f64);
        let i = (f as usize).min(points.saturating_sub(2));
        (i, (f - i as f64) as f32)
    };
    // Pixel centres, as fractions of the image: each row's and column's place on the grid.
    let down: Vec<(usize, f32)> = (0..h)
        .map(|y| along((y as f64 + 0.5) / h as f64, origin_v, spacing_v, points_v))
        .collect();
    let across: Vec<(usize, f32)> = (0..w)
        .map(|x| along((x as f64 + 0.5) / w as f64, origin_h, spacing_h, points_h))
        .collect();
    // The gains along each row of the grid that some row of the image lies by, column by column,
    // for each plane that a pixel or filter can have.
    let planes = map_planes.min(stage.cpp.max(4));
    let mut near = vec![false; points_v];
    for &(v, _) in &down {
        near[v] = true;
        near[(v + 1).min(points_v - 1)] = true;
    }
    let lines: Vec<Vec<f32>> = (0..points_v * planes)
        .into_par_iter()
        .map(|k| {
            let (v, plane) = (k / planes, k % planes);
            let row = &gains[v * points_h * map_planes..];
            let at = |h: usize| row[h.min(points_h - 1) * map_planes + plane];
            let gain = |&(h, f): &(usize, f32)| at(h) + (at(h + 1) - at(h)) * f;
            let across = across.iter().filter(|_| near[v]);
            across.map(gain).collect()
        })
        .collect();
    stage.each_in_area(r, move |plane, y, samples| {
        let (v, down) = down[y];
        let line = |v: usize| &lines[v.min(points_v - 1) * planes + plane.min(map_planes - 1)];
        samples.gain(line(v), line(v + 1), down);
    })
}

/// FixVignetteRadial: a gain of 1 + k0 r^2 + k1 r^4 + ... + k4 r^10, r the distance from
/// the optical centre over the distance to the farthest corner.
fn vignette<'a>(stage: &Stage<'a>, r: &mut Reader) -> Option<RowOp<'a>> {
    let k = [(); 5].map(|_| r.f64());
    let k = [k[0]?, k[1]?, k[2]?, k[3]?, k[4]?];
    let (cx, cy) = (r.f64()?, r.f64()?);
    let (_, _, w, h) = stage.area;
    let (cx, cy) = (cx * w as f64, cy * h as f64);
    let far = [
        (0.0, 0.0),
        (w as f64, 0.0),
        (0.0, h as f64),
        (w as f64, h as f64),
    ]
    .iter()
    .map(|(x, y)| (x - cx).hypot(y - cy))
    .fold(0.0, f64::max);
    if !far.is_finite() || far <= 0.0 || k.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let across: Vec<f64> = (0..w).map(|x| (x as f64 + 0.5 - cx).powi(2)).collect();
    Some(
        stage.each_of((0..h, 0..w), (1, 1), 0..usize::MAX, move |_, y, samples| {
            let down = (y as f64 + 0.5 - cy).powi(2);
            samples.change(|x, v| {
                let r2 = (across[x] + down) / (far * far);
                let gain = 1.0 + r2 * (k[0] + r2 * (k[1] + r2 * (k[2] + r2 * (k[3] + r2 * k[4]))));
                v * gain as f32
            });
        }),
    )
}

/// A bit for every pixel of the stage, each row starting a word.
struct Mask {
    words: usize,
    bits: Vec<u64>,
}

impl Mask {
    fn new(w: usize, h: usize) -> Self {
        let words = w.div_ceil(64).max(1);
        let bits = vec![0; words * h];
        Self { words, bits }
    }

    fn set(&mut self, y: usize, x: usize) {
        self.bits[y * self.words + x / 64] |= 1 << (x % 64);
    }

    fn has(&self, y: usize, x: usize) -> bool {
        self.bits[y * self.words + x / 64] >> (x % 64) & 1 == 1
    }

    /// The set columns of row `y`, in order.
    fn row(&self, y: usize) -> impl Iterator<Item = usize> + '_ {
        let words = self.bits[y * self.words..][..self.words].iter();
        words
            .enumerate()
            .filter(|&(_, &bits)| bits != 0)
            .flat_map(|(i, &bits)| {
                (0..64)
                    .filter(move |b| bits >> b & 1 == 1)
                    .map(move |b| i * 64 + b)
            })
    }
}

/// Replaces each masked pixel with the mean of its unmasked same-colour neighbours (two
/// away across and down, else diagonally).
fn fix_pixels(stage: &mut Stage, mask: &Mask) {
    let (_, _, w, h) = stage.area;
    // Only unmasked samples are read and only masked ones written, so all are worked out
    // before any is.
    let fixed: Vec<(usize, u16)> = (0..h)
        .into_par_iter()
        .flat_map_iter(|y| mask.row(y).map(move |x| (y, x)))
        .flat_map_iter(|(y, x)| (0..stage.cpp).map(move |s| (y, x, s)))
        .filter_map(|(y, x, s)| {
            [
                [(0, -2), (0, 2), (-2, 0), (2, 0)],
                [(-2, -2), (-2, 2), (2, -2), (2, 2)],
            ]
            .iter()
            .find_map(|ring| {
                let (sum, n) = ring
                    .iter()
                    .filter_map(|&(dy, dx)| {
                        let (yy, xx) = (y.checked_add_signed(dy)?, x.checked_add_signed(dx)?);
                        (yy < h && xx < w && !mask.has(yy, xx))
                            .then(|| u32::from(stage.data[stage.index(yy, xx, s)]))
                    })
                    .fold((0, 0), |(sum, n), v| (sum + v, n + 1));
                (n > 0).then(|| (stage.index(y, x, s), (sum / n) as u16))
            })
        })
        .collect();
    for (i, v) in fixed {
        stage.data[i] = v;
    }
}

/// Part of an image, row by row: of each row its red, then its green, then its blue.
#[derive(Clone, Copy)]
pub(crate) struct Part<'a> {
    pub data: &'a [f32],
    /// Its first column and row, and how many columns it has.
    pub x: usize,
    pub y: usize,
    pub w: usize,
}

/// Where some of a row's pixels are taken from, per channel.
#[derive(Default)]
pub(crate) struct Landings([Landing; 3]);

/// Of eight pixels at a time, the last eight filled up: the column and row of the sample up and
/// to the left of each one's place, and how far across and down past it that is.
#[derive(Default)]
struct Landing {
    whole: Vec<[i32x8; 2]>,
    past: Vec<[f32x8; 2]>,
}

/// The demosaiced RGB image corrected for distortion, a row at a time: each pixel taken,
/// between its four nearest, from where the lens put it.
pub(crate) struct Warper<'a> {
    w: usize,
    h: usize,
    warp: &'a Warp,
    /// The centre and the distance from it to the farthest corner, in pixels.
    centre: (f64, f64),
    far: f64,
    /// Which channel's plane each one's matches, bit for bit (so it lands where that one does):
    /// itself or one before.
    like: [usize; 3],
    /// Each column's distance from the centre across, as a fraction of `far`, then the last
    /// one's again to fill up eight.
    across: Vec<f64>,
}

impl<'a> Warper<'a> {
    /// `None` when the image or its centre leaves no distance to scale by: it stays as it is.
    pub(crate) fn new(w: usize, h: usize, warp: &'a Warp) -> Option<Self> {
        let (cx, cy) = (warp.centre[0] * w as f64, warp.centre[1] * h as f64);
        let far = [
            (0.0, 0.0),
            (w as f64, 0.0),
            (0.0, h as f64),
            (w as f64, h as f64),
        ]
        .iter()
        .map(|(x, y)| (x - cx).hypot(y - cy))
        .fold(0.0, f64::max);
        if w == 0 || h == 0 || !far.is_finite() || far <= 0.0 {
            return None;
        }
        let plane = |c: usize| warp.planes[c.min(warp.planes.len() - 1)].map(f64::to_bits);
        let like = |c: usize| (0..c).find(|&b| plane(b) == plane(c)).unwrap_or(c);
        Some(Warper {
            w,
            h,
            warp,
            centre: (cx, cy),
            far,
            like: [0, 1, 2].map(like),
            across: (0..w + 7)
                .map(|x| (x.min(w - 1) as f64 + 0.5 - cx) / far)
                .collect(),
        })
    }

    /// Where the pixels at columns `xs` of row `y` land, and the columns and rows of the image
    /// they are taken from.
    pub(crate) fn lands(
        &self,
        y: usize,
        xs: Range<usize>,
        lands: &mut Landings,
    ) -> [Range<usize>; 2] {
        let (cx, cy) = self.centre;
        let s = f64x4::splat;
        let far = s(self.far);
        let dy = s((y as f64 + 0.5 - cy) / self.far);
        let count = xs.len().div_ceil(8);
        let mut ends = [(i32x8::splat(i32::MAX), i32x8::ZERO); 2];
        for (c, land) in lands.0.iter_mut().enumerate() {
            if self.like[c] != c {
                continue;
            }
            let planes = &self.warp.planes;
            let [k0, k1, k2, k3, t0, t1] = planes[c.min(planes.len() - 1)];
            land.whole.clear();
            land.past.clear();
            // A coordinate held to the image, in whole samples and what is past them.
            let place = |v: f64x4, count: usize| {
                let last = s((count - 1) as f64);
                let v = v.simd_lt(f64x4::ZERO).select(f64x4::ZERO, v);
                let v = v.simd_gt(last).select(last, v);
                // NaN is at 0, and past it by NaN.
                let whole = v.floor();
                let whole = whole.simd_ge(f64x4::ZERO).select(whole, f64x4::ZERO);
                // From 2^52 on a float's last bit is worth 1.
                let bits = (whole + s(4_503_599_627_370_496.0)).to_bits().to_array();
                (
                    bits.map(|b| b as i32),
                    (v - whole).to_array().map(|v| v as f32),
                )
            };
            for dx in self.across[xs.start..]
                .as_chunks::<8>()
                .0
                .iter()
                .take(count)
            {
                let [near, far] = [0, 4].map(|k| {
                    let dx = f64x4::from([dx[k], dx[k + 1], dx[k + 2], dx[k + 3]]);
                    let r2 = dx * dx + dy * dy;
                    let radial = s(k0) + r2 * (s(k1) + r2 * (s(k2) + r2 * s(k3)));
                    let sx = dx * radial + s(2.0 * t0) * dx * dy + s(t1) * (r2 + s(2.0) * dx * dx);
                    let sy = dy * radial + s(t0) * (r2 + s(2.0) * dy * dy) + s(2.0 * t1) * dx * dy;
                    // Back from where the pixel centre lands to sample indices.
                    [
                        place(s(cx) + sx * far - s(0.5), self.w),
                        place(s(cy) + sy * far - s(0.5), self.h),
                    ]
                });
                let whole = [0, 1].map(|k| {
                    let ([a, b, c, d], [e, f, g, h]) = (near[k].0, far[k].0);
                    i32x8::from([a, b, c, d, e, f, g, h])
                });
                let past = [0, 1].map(|k| {
                    let ([a, b, c, d], [e, f, g, h]) = (near[k].1, far[k].1);
                    f32x8::from([a, b, c, d, e, f, g, h])
                });
                for ((least, most), at) in ends.iter_mut().zip(whole) {
                    (*least, *most) = (least.min(at), most.max(at));
                }
                land.whole.push(whole);
                land.past.push(past);
            }
        }
        let [xs, ys] = ends.map(|(least, most)| {
            let least = least.to_array().into_iter().min().unwrap_or(0);
            let most = most.to_array().into_iter().max().unwrap_or(0);
            least as usize..most as usize + 2
        });
        [xs.start..xs.end.min(self.w), ys.start..ys.end.min(self.h)]
    }

    /// The pixels that land at `lands`, `from` holding those of the image that
    /// [`Warper::lands`] named: their red, then their green, then their blue.
    pub(crate) fn row(&self, lands: &Landings, from: Part<'_>, out: &mut [f32]) {
        let last = i32x8::splat((from.data.len() / (3 * from.w) - 1) as i32);
        let (left, top) = (i32x8::splat(from.x as i32), i32x8::splat(from.y as i32));
        let (one, right) = (i32x8::splat(1), i32x8::splat(from.w as i32 - 1));
        let step = i32x8::splat(3 * from.w as i32);
        let columns = out.len() / 3;
        for (c, out) in out.chunks_exact_mut(columns).enumerate() {
            let land = &lands.0[self.like[c]];
            let data = &from.data[c * from.w..];
            let at = |i: i32x8| {
                let i = i.to_array();
                f32x8::from(std::array::from_fn::<f32, 8, _>(|l| data[i[l] as usize]))
            };
            let landings = land.whole.iter().zip(&land.past);
            for (out, (&[x, y], &[fx, fy])) in out.chunks_mut(8).zip(landings) {
                // The four samples around each pixel, those past an edge standing for the edge's.
                let (x, y) = (x - left, y - top);
                let next = (x + one).min(right);
                let (above, below) = (y * step, (y + one).min(last) * step);
                let (a, b) = (at(above + x), at(above + next));
                let (c, d) = (at(below + x), at(below + next));
                let top = a + (b - a) * fx;
                let bottom = c + (d - c) * fx;
                let v = (top + (bottom - top) * fy).to_array();
                match out.first_chunk_mut::<8>() {
                    Some(out) => *out = v,
                    None => out.copy_from_slice(&v[..out.len()]),
                }
            }
        }
    }
}

/// The whole of [`Warper`]'s image, given and returned interleaved.
#[cfg(test)]
pub(crate) fn warp(rgb: &[f32], w: usize, h: usize, warp: &Warp) -> Vec<f32> {
    let planes: Vec<f32> = (0..rgb.len())
        .map(|i| rgb[(i / (3 * w) * w + i % w) * 3 + i / w % 3])
        .collect();
    let Some(warper) = Warper::new(w, h, warp) else {
        return rgb.to_vec();
    };
    let mut out = vec![0.0; rgb.len()];
    out.par_chunks_exact_mut(w * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let mut lands = Landings::default();
            warper.lands(y, 0..w, &mut lands);
            let whole = Part {
                data: &planes,
                x: 0,
                y: 0,
                w,
            };
            let mut out = vec![0.0; row.len()];
            warper.row(&lands, whole, &mut out);
            for (i, v) in row.iter_mut().enumerate() {
                *v = out[i % 3 * w + i / 3];
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use proptest::prelude::*;

    /// Big-endian parameter bytes.
    #[derive(Default)]
    struct Params(Vec<u8>);

    impl Params {
        fn u(mut self, v: &[u32]) -> Self {
            v.iter().for_each(|v| self.0.extend(v.to_be_bytes()));
            self
        }
        fn d(mut self, v: &[f64]) -> Self {
            v.iter().for_each(|v| self.0.extend(v.to_be_bytes()));
            self
        }
        fn f(mut self, v: &[f32]) -> Self {
            v.iter().for_each(|v| self.0.extend(v.to_be_bytes()));
            self
        }
        fn h(mut self, v: &[u16]) -> Self {
            v.iter().for_each(|v| self.0.extend(v.to_be_bytes()));
            self
        }
    }

    /// A list of `(id, flags, params)`.
    fn list(ops: &[(u32, u32, &[u8])]) -> Vec<u8> {
        let mut out = (ops.len() as u32).to_be_bytes().to_vec();
        for (id, flags, params) in ops {
            for v in [*id, 0x0103_0000, *flags, params.len() as u32] {
                out.extend(v.to_be_bytes());
            }
            out.extend(*params);
        }
        out
    }

    /// Runs one opcode over `data` (`w` wide, one sample a pixel) as list `n` would.
    fn run(
        n: usize,
        id: u32,
        params: &[u8],
        data: &mut [u16],
        w: usize,
    ) -> crate::Result<Option<Warp>> {
        let bytes = list(&[(id, 0, params)]);
        let ops = parse(&bytes, n)?;
        let h = data.len() / w;
        let black = Black {
            repeat: (1, 1),
            levels: vec![100.0],
            ..Black::default()
        };
        apply(
            &ops,
            &mut Stage {
                data,
                width: w,
                cpp: 1,
                area: (0, 0, w, h),
                cfa: None,
                levels: (n > 1).then_some((&black, [1100.0; 3])),
            },
        )
    }

    #[gtest]
    fn parse_keeps_what_it_reads_and_refuses_only_required_others() {
        let p = [0u8; 4];
        let bytes = list(&[(GAIN_MAP, 0, &p), (2, 1, &p), (WARP_RECTILINEAR, 1, &p)]);
        let ops = parse(&bytes, 3).unwrap();
        expect_that!(
            ops.iter().map(|o| o.id).collect::<Vec<_>>(),
            eq(&[GAIN_MAP, WARP_RECTILINEAR])
        );
        // A warp is only read in list 3; elsewhere a required one is refused.
        let warp = list(&[(WARP_RECTILINEAR, 0, &p)]);
        let refusal = |bytes: &[u8], n| parse(bytes, n).err().map(|e| e.to_string());
        expect_that!(
            refusal(&warp, 1),
            some(contains_substring("required opcode 1"))
        );
        expect_that!(
            refusal(&warp[..18], 3),
            some(contains_substring("truncated"))
        );
        expect_that!(parse(&[], 2).unwrap().len(), eq(0));
    }

    proptest! {
        /// Eight samples at a time come to what one does, whatever the numbers.
        #[test]
        fn gains_apply_alike_to_one_sample_and_to_eight(
            row in proptest::collection::vec(any::<u16>(), 40..80),
            gains in proptest::collection::vec((any::<f32>(), -1f32..3.0, any::<bool>()), 80),
            (black, white) in (0f32..5000.0, 0f32..70000.0),
            (first, end, down) in (0usize..9, 9usize..40, 0f32..=1.0),
        ) {
            let above: Vec<f32> = gains.iter().map(|g| if g.2 { g.0 } else { g.1 }).collect();
            let below: Vec<f32> = above.iter().rev().copied().collect();
            let samples = |row| Samples {
                row,
                columns: (first..end).step_by(2),
                cpp: 1,
                black: Some(black),
                white,
                deltas: &[],
            };
            let (mut eight, mut one) = (row.clone(), row);
            samples(&mut eight).gain(&above, &below, down);
            samples(&mut one).change(|x, v| v * (above[x] + (below[x] - above[x]) * down));
            prop_assert_eq!(eight, one);
        }
    }

    #[gtest]
    fn gain_map_interpolates_between_its_points() {
        // Gains 1 at the left, 3 at the right, over the whole image; black 100, white 1100.
        let area = [0, 0, 2, 5, 0, 1, 1, 1];
        let params = Params::default()
            .u(&area)
            .u(&[1, 2])
            .d(&[1.0, 1.0, 0.0, 0.0])
            .u(&[1])
            .f(&[1.0, 3.0]);
        let mut data = vec![600; 10];
        run(2, GAIN_MAP, &params.0, &mut data, 5).unwrap();
        // Half white times the gain at each pixel centre (0.1 to 0.9 across): 1.2 to 2.8,
        // past white where it lands there.
        expect_that!(data[..5], eq([700, 900, 1100, 1300, 1500]));
        expect_that!(data[5..], eq([700, 900, 1100, 1300, 1500]));
    }

    #[gtest]
    fn map_polynomial_and_map_table_remap_levels() {
        let area = [0, 0, 1, 3, 0, 1, 1, 1];
        // 0.25 + 0.5 v on 0, 0.5, 1.
        let poly = Params::default().u(&area).u(&[1]).d(&[0.25, 0.5]);
        let mut data = vec![100, 600, 1100];
        run(2, MAP_POLYNOMIAL, &poly.0, &mut data, 3).unwrap();
        expect_that!(data, eq(&[350, 600, 850]));
        // In list 1 a table maps stored values, the last entry holding past its end.
        let table = Params::default().u(&area).u(&[3]).h(&[7, 9, 11]);
        let mut data = vec![0, 2, 40];
        run(1, MAP_TABLE, &table.0, &mut data, 3).unwrap();
        expect_that!(data, eq(&[7, 11, 11]));
    }

    #[gtest]
    fn vignette_gain_grows_with_the_radius() {
        // 1 + r^2 about the centre of a 5 x 3 image, 0.2 above black everywhere.
        let params = Params::default().d(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5]);
        let mut data = vec![300; 15];
        run(3, FIX_VIGNETTE_RADIAL, &params.0, &mut data, 5).unwrap();
        // The middle pixel's centre is the optical centre; the corner pixel's is 2 across
        // and 1 down from it, r^2 = 5 / 8.5 of the way to the corner.
        expect_that!(data[7], eq(300));
        expect_that!(data[0], eq(418));
    }

    #[gtest]
    fn bad_pixels_take_their_same_colour_neighbours() {
        let mut data: Vec<u16> = (0..25).map(|i| 10 + i).collect();
        data[12] = 0;
        run(
            1,
            FIX_BAD_PIXELS_CONSTANT,
            &Params::default().u(&[0, 0]).0,
            &mut data,
            5,
        )
        .unwrap();
        // The mean of 20, 24, 12 and 32 (two away each way).
        expect_that!(data[12], eq(22));
        let mut data: Vec<u16> = (0..25).map(|i| 10 + i).collect();
        // A point at (1, 1) and a rectangle over column 3 of rows 0 and 1.
        let params = Params::default().u(&[0, 1, 1, 1, 1, 0, 3, 2, 4]);
        run(1, FIX_BAD_PIXELS_LIST, &params.0, &mut data, 5).unwrap();
        // (1, 3) is in the rectangle, so (1, 1) has only (3, 1) left; (1, 3) only (3, 3).
        expect_that!(data[6], eq(26));
        expect_that!(data[3], eq((11 + 23) / 2));
        expect_that!(data[8], eq(28));
    }

    #[gtest]
    fn warp_reads_its_coefficients_and_an_identity_leaves_the_image() {
        let params = Params::default()
            .u(&[1])
            .d(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5]);
        let warp = run(3, WARP_RECTILINEAR, &params.0, &mut [0; 4], 2)
            .unwrap()
            .unwrap();
        expect_that!(warp.planes, eq(&[[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]));
        let rgb: Vec<f32> = (0..4 * 3 * 3).map(|i| i as f32).collect();
        expect_that!(super::warp(&rgb, 4, 3, &warp), eq(&rgb));
        // Halving the radius about the centre pulls every pixel from nearer it.
        let zoom = Warp {
            planes: vec![[0.5, 0.0, 0.0, 0.0, 0.0, 0.0]],
            centre: [0.5, 0.5],
        };
        let out = super::warp(&rgb, 4, 3, &zoom);
        expect_that!(out[0], gt(rgb[0]));
    }
}
