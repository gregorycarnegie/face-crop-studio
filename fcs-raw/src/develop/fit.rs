//! Colour for camera files that carry no colour matrix, fitted to the camera's own
//! rendering of the shot: the JPEG preview nearly every RAW file embeds. A 3x3 matrix from
//! the camera's channels to linear sRGB is fitted by least squares over a coarse grid of
//! cells, so white balance, colour and exposure come out close to what the camera rendered,
//! from the file itself rather than from a table of cameras.

use crate::codecs::jpeg_strips;
use crate::develop::color::{self, Matrix};
use crate::{Cfa, Raw, Rgb8};
use rayon::prelude::*;
use std::sync::OnceLock;
use wide::{f32x8, i32x8, u16x8};
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::{colorspace::ColorSpace, options::DecoderOptions};

/// Cells across and down the image that the fit compares.
const GRID: (usize, usize) = (48, 32);

/// Previews narrower than this are a last resort: their cells blur across edges.
const SMALL: usize = 300;

/// What the fit decides: a colour matrix and neutral for [`Raw`], and its exposure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Fitted {
    pub xyz_to_cam: Matrix,
    pub neutral: [f32; 3],
    pub exposure: f32,
}

/// The previews a raw's colour is fitted to: JPEG streams, the smallest of at least
/// [`SMALL`] pixels across first as it decodes fastest, then uncompressed RGB thumbnails.
/// Each is decoded and averaged once, however many readings of the raw's filter are fitted
/// against it; the first JPEG can be done ahead, while the raw itself decodes.
pub(crate) struct Previews<'a> {
    jpegs: Vec<&'a [u8]>,
    thumbnails: &'a [Rgb8],
    /// The curve the image will be developed with, undone from a preview before fitting.
    tone: &'a [[f32; 2]],
    /// Each preview averaged for a raw that is taller than wide, and for one that is not.
    seen: Vec<[OnceLock<Option<Seen>>; 2]>,
}

impl<'a> Previews<'a> {
    pub(crate) fn new(jpegs: &[&'a [u8]], thumbnails: &'a [Rgb8], tone: &'a [[f32; 2]]) -> Self {
        let mut sized: Vec<(usize, &[u8])> = jpegs
            .iter()
            .filter_map(|&jpeg| Some((preview_width(jpeg)?, jpeg)))
            .collect();
        sized.sort_by_key(|&(w, _)| (w < SMALL, if w < SMALL { usize::MAX - w } else { w }));
        let jpegs: Vec<&[u8]> = sized.into_iter().take(3).map(|(_, jpeg)| jpeg).collect();
        Self {
            seen: (0..jpegs.len() + thumbnails.len())
                .map(|_| Default::default())
                .collect(),
            jpegs,
            thumbnails,
            tone,
        }
    }

    /// Decode the first JPEG that decodes, which a fit tries first, to have it ready when
    /// the raw is, which is taken to be no taller than wide.
    pub(crate) fn prefetch(&self) {
        (0..self.jpegs.len()).find(|&k| self.seen(k, true).is_some());
    }

    fn seen(&self, k: usize, landscape: bool) -> Option<&Seen> {
        let look = || {
            let untone = inverse_tone(self.tone);
            match k.checked_sub(self.jpegs.len()) {
                None => seen_jpeg(self.jpegs[k], landscape, &untone),
                Some(t) => Some(seen(&self.thumbnails[t], landscape, &untone)),
            }
        };
        self.seen[k][usize::from(landscape)]
            .get_or_init(look)
            .as_ref()
    }

    /// Fit `raw`, in any reading of its filter, to the first preview that decodes and fits.
    /// Returned with how far the fit is off, relative
    /// to the image's energy.
    /// `taken` keeps the raw's averages from one reading of its filter to the next.
    pub(crate) fn fit(&self, raw: &Raw, taken: &mut Taken) -> Option<(Fitted, f32)> {
        if raw.cpp == 1 && raw.cfa.is_none() {
            return None;
        }
        let landscape = raw.crop.2 >= raw.crop.3;
        (0..self.seen.len()).find_map(|k| fit_seen(raw, self.seen(k, landscape)?, taken))
    }
}

/// A raw's cells by the 2x2 filter it was read with and the area they cover.
pub(crate) type Taken = Vec<(Option<[u8; 4]>, Area, Vec<Option<[f32; 3]>>)>;

/// White balance by the grey world, for a file without a usable preview: the camera's
/// channels are taken as sRGB, balanced so the image's mean is grey.
pub(crate) fn grey_world(raw: &Raw) -> Option<Fitted> {
    let (_, _, w, h) = raw.crop;
    let cells = raw_cells(raw, crop_area(raw, w as usize, h as usize), GRID)?;
    let mut sum = [0.0f64; 3];
    for c in cells.iter().flatten() {
        (0..3).for_each(|k| sum[k] += f64::from(c[k]));
    }
    let top = sum.iter().copied().fold(0.0, f64::max);
    if top <= 0.0 || sum.iter().any(|&s| s <= 0.0) {
        return None;
    }
    let neutral = sum.map(|s| (s / top) as f32);
    Some(Fitted {
        xyz_to_cam: color::xyz_to_cam_for(&color::IDENTITY)?,
        neutral,
        exposure: 0.0,
    })
}

fn preview_width(jpeg: &[u8]) -> Option<usize> {
    let mut decoder = zune_jpeg::JpegDecoder::new(std::io::Cursor::new(jpeg));
    decoder.decode_headers().ok()?;
    decoder.dimensions().map(|(w, _)| w)
}

/// How previews are decoded.
fn preview_options() -> DecoderOptions {
    DecoderOptions::default()
        .jpeg_set_out_colorspace(ColorSpace::RGB)
        .set_max_width(16_384)
        .set_max_height(16_384)
}

/// A preview JPEG decoded to RGB, or `None` when it does not decode.
fn decode_preview(jpeg: &[u8]) -> Option<Rgb8> {
    let mut decoder = JpegDecoder::new_with_options(std::io::Cursor::new(jpeg), preview_options());
    decoder.decode_headers().ok()?;
    let (width, height) = decoder.dimensions()?;
    let pixels = decoder.decode().ok()?;
    (pixels.len() == width * height * 3).then_some(Rgb8 {
        width,
        height,
        pixels,
    })
}

/// A region of the active area: left, top, width, height.
type Area = (usize, usize, usize, usize);

/// The crop, narrowed to `aspect_w`:`aspect_h` about its centre, its corner kept on the
/// filter's even rows and columns.
fn crop_area(raw: &Raw, aspect_w: usize, aspect_h: usize) -> Area {
    let (cx, cy, cw, ch) = raw.crop;
    let (cx, cy, cw, ch) = (cx as usize, cy as usize, cw as usize, ch as usize);
    let (w, h) = if cw * aspect_h > ch * aspect_w {
        (ch * aspect_w / aspect_h.max(1), ch)
    } else {
        (cw, cw * aspect_h / aspect_w.max(1))
    };
    let (x, y) = (cx + (cw - w) / 2, cy + (ch - h) / 2);
    (x & !1, y & !1, w, h)
}

/// The places of a filter quad.
const QUAD: [(usize, usize); 4] = [(0, 0), (0, 1), (1, 0), (1, 1)];

/// [`raw_cells`] where every quad of a cell has the colours and levels of its first: `gx` x `gy`
/// cells of `cw` x `ch` from (`ax`, `ay`), a quad every `step`. Eight cells at a time, side by
/// side, so that each still adds its samples up in turn.
fn filter_cells(
    raw: &Raw,
    cfa: Cfa,
    (x0, y0): (usize, usize),
    (ax, ay, cw, ch): Area,
    (gx, gy): (usize, usize),
    step: usize,
) -> Vec<Option<[f32; 3]>> {
    let row_of_cells = |j: usize| {
        let top = ay + j * ch;
        let colours =
            |i: usize| QUAD.map(|(dy, dx)| usize::from(cfa.at(top + dy, ax + i * cw + dx)));
        let mut cells = vec![None; gx];
        let mut left: Vec<usize> = (0..gx).collect();
        while let Some(&first) = left.first() {
            // Eight whose quads have the same colours, or fewer, the first again for the rest.
            let quad = colours(first);
            let mut lanes = [first; 8];
            let alike = left.iter().copied().filter(|&i| colours(i) == quad);
            for (lane, i) in lanes.iter_mut().zip(alike) {
                *lane = i;
            }
            left.retain(|i| !lanes.contains(i));
            let levels = QUAD.map(|(dy, dx)| {
                let black = lanes.map(|i| raw.black.at(top + dy, ax + i * cw + dx, 0, 1));
                let span = black.map(|black| (raw.white[0] - black).max(1.0));
                (f32x8::from(black), f32x8::from(span))
            });
            let mut sum = [f32x8::ZERO; 3];
            let mut count = [0u32; 3];
            let (mut most, mut zeros) = (f32x8::ZERO, f32x8::ZERO);
            let mut add = |k: usize, v: f32x8| {
                let (black, span) = levels[k];
                let under = v.simd_eq(f32x8::ZERO) & black.simd_gt(f32x8::ZERO);
                zeros += under & f32x8::ONE;
                let v = (v - black) / span;
                most = most.max(v);
                sum[quad[k]] += v;
                count[quad[k]] += 1;
            };
            for y in (top..top + ch - 1).step_by(step) {
                // Each cell's part of the quads' two rows.
                let rows = [y, y + 1].map(|y| {
                    lanes.map(|i| &raw.data[(y0 + y) * raw.width + x0 + ax + i * cw..][..cw])
                });
                let mut done = 0;
                // Quads side by side: eight samples of a cell are one load, then turned.
                while step == 2 && done + 8 <= cw {
                    let turned = rows.map(|rows| {
                        f32x8::transpose(rows.map(|row| {
                            let eight = row[done..].first_chunk::<8>().expect("eight are left");
                            i32x8::from_u16x8(u16x8::from(*eight)).round_float()
                        }))
                    });
                    for x in [0, 2, 4, 6] {
                        for (k, (dy, dx)) in QUAD.into_iter().enumerate() {
                            add(k, turned[dy][x + dx]);
                        }
                    }
                    done += 8;
                }
                for x in (done..cw - 1).step_by(step) {
                    for (k, (dy, dx)) in QUAD.into_iter().enumerate() {
                        add(k, f32x8::from(rows[dy].map(|row| f32::from(row[x + dx]))));
                    }
                }
            }
            let (most, zeros) = (most.to_array(), zeros.to_array());
            let sum = sum.map(f32x8::to_array);
            let sound = count.iter().all(|&n| n > 0);
            let all = count.iter().sum::<u32>() as f32;
            for (l, &i) in lanes.iter().enumerate() {
                cells[i] = (sound && most[l] <= 0.95 && 2.0 * zeros[l] <= all)
                    .then(|| [0, 1, 2].map(|c| sum[c][l] / count[c] as f32));
            }
        }
        cells
    };
    (0..gy)
        .into_par_iter()
        .flat_map_iter(row_of_cells)
        .collect()
}

/// Each cell's mean of every camera channel, black 0 and white 1; `None` for a cell that
/// nears clipping, as clipped samples no longer measure colour, or that is mostly zeros under
/// a black level above them: what a damaged file is filled with (a stray zero is a dead
/// pixel and counts as it always has).
fn raw_cells(
    raw: &Raw,
    (ax, ay, aw, ah): Area,
    (gx, gy): (usize, usize),
) -> Option<Vec<Option<[f32; 3]>>> {
    let (x0, y0) = (raw.active_area.0 as usize, raw.active_area.1 as usize);
    let (cw, ch) = (aw / gx, ah / gy);
    if cw < 2 || ch < 2 {
        return None;
    }
    // About a thousand filter quads a cell, on even rows and columns.
    let step = ((cw * ch / 4000) as f64).sqrt().max(1.0) as usize * 2;
    let cpp = raw.cpp;
    // A place's black level and its span to white.
    let levels = |y: usize, x: usize, s: usize| {
        let black = raw.black.at(y, x, s, cpp);
        (black, (raw.white[s] - black).max(1.0))
    };
    // The sample, black 0 and white 1, and whether it is a zero under the black level.
    let sample = |y: usize, x: usize, s: usize, (black, span): (f32, f32)| -> (f32, bool) {
        let v = raw.data[((y0 + y) * raw.width + x0 + x) * cpp + s];
        ((f32::from(v) - black) / span, v == 0 && black > 0.0)
    };
    // Whether every quad of a cell has the same colours and levels.
    let (rows, cols) = raw.black.repeat;
    let (across, down) = raw.cfa.map_or((1, 1), |cfa| cfa.size());
    let steady = raw.black.rows.is_empty()
        && raw.black.cols.is_empty()
        && [rows, cols, across, down]
            .iter()
            .all(|&n| step.is_multiple_of(n));
    if let (Some(cfa), true) = (raw.cfa, steady) {
        return Some(filter_cells(
            raw,
            cfa,
            (x0, y0),
            (ax, ay, cw, ch),
            (gx, gy),
            step,
        ));
    }
    // Cells are independent, and each sums in the same order on whichever thread takes it.
    let cells = (0..gx * gy)
        .into_par_iter()
        .map(|cell| {
            let (i, j) = (cell % gx, cell / gx);
            let (left, top) = (ax + i * cw, ay + j * ch);
            let mut sum = [0.0f32; 3];
            let mut count = [0u32; 3];
            let (mut clipped, mut zeros) = (false, 0u32);
            for y in (top..top + ch - 1).step_by(step) {
                for x in (left..left + cw - 1).step_by(step) {
                    let mut add = |c: usize, (v, zero): (f32, bool)| {
                        clipped |= v > 0.95;
                        zeros += u32::from(zero);
                        sum[c] += v;
                        count[c] += 1;
                    };
                    match raw.cfa {
                        Some(cfa) => {
                            for (dy, dx) in QUAD {
                                let (y, x) = (y + dy, x + dx);
                                add(usize::from(cfa.at(y, x)), sample(y, x, 0, levels(y, x, 0)));
                            }
                        }
                        None => (0..3).for_each(|s| add(s, sample(y, x, s, levels(y, x, s)))),
                    }
                }
            }
            (!clipped && 2 * zeros <= count.iter().sum() && count.iter().all(|&n| n > 0))
                .then(|| [0, 1, 2].map(|c| sum[c] / count[c] as f32))
        })
        .collect();
    Some(cells)
}

/// The preview without the black bars some cameras pad their thumbnails with.
fn trim_bars(p: &Rgb8) -> Area {
    let dark_row = |y: usize| {
        p.pixels[y * p.width * 3..(y + 1) * p.width * 3]
            .iter()
            .all(|&v| v <= 8)
    };
    let dark_col = |x: usize| {
        (0..p.height).all(|y| {
            p.pixels[(y * p.width + x) * 3..][..3]
                .iter()
                .all(|&v| v <= 8)
        })
    };
    let top = (0..p.height / 4).take_while(|&y| dark_row(y)).count();
    let bottom = (0..p.height / 4)
        .take_while(|&y| dark_row(p.height - 1 - y))
        .count();
    let left = (0..p.width / 4).take_while(|&x| dark_col(x)).count();
    let right = (0..p.width / 4)
        .take_while(|&x| dark_col(p.width - 1 - x))
        .count();
    (left, top, p.width - left - right, p.height - top - bottom)
}

/// Each cell's linear mean, the tone curve undone; `None` where the preview clipped or is
/// too dark to say anything.
fn preview_cells(
    p: &Rgb8,
    (ax, ay, aw, ah): Area,
    (gx, gy): (usize, usize),
    untone: &(impl Fn(f32) -> f32 + Sync),
) -> Vec<Option<[f32; 3]>> {
    let linear = linear();
    (0..gy)
        .into_par_iter()
        .flat_map_iter(|j| {
            let (y0, y1) = (ay + j * ah / gy, ay + (j + 1) * ah / gy);
            let mut cells = Cells::default();
            for y in y0..y1 {
                cells.add(&p.pixels[(y * p.width + ax) * 3..][..aw * 3], gx, &linear);
            }
            cells.means(gx, aw, y1 - y0, untone)
        })
        .collect()
}

/// What a preview's levels stand for, linear.
fn linear() -> [f32; 256] {
    std::array::from_fn(|v| srgb_decode(v as f32 / 255.0))
}

/// A row of cells being averaged.
#[derive(Default)]
struct Cells {
    /// Each cell's channels added up,
    sums: Vec<[f32; 3]>,
    /// and how many of its pixels near clipping.
    clipped: Vec<usize>,
}

impl Cells {
    /// Be `gx` cells, if not so already.
    fn make(&mut self, gx: usize) {
        self.sums.resize(gx, [0.0; 3]);
        self.clipped.resize(gx, 0);
    }

    /// Take in a row of pixels, cut into `gx` cells.
    fn add(&mut self, row: &[u8], gx: usize, linear: &[f32; 256]) {
        self.make(gx);
        let across = row.len() / 3;
        let cells = self.sums.iter_mut().zip(&mut self.clipped);
        for (i, (sum, clipped)) in cells.enumerate() {
            let cell = &row[i * across / gx * 3..(i + 1) * across / gx * 3];
            let ([mut r, mut g, mut b], mut near) = (*sum, 0);
            for px in cell.as_chunks::<3>().0 {
                near += usize::from(px[0].max(px[1]).max(px[2]) >= 250);
                r += linear[usize::from(px[0])];
                g += linear[usize::from(px[1])];
                b += linear[usize::from(px[2])];
            }
            *sum = [r, g, b];
            *clipped += near;
        }
    }

    /// The means of the `gx` cells of rows `across` pixels long, `down` of them.
    fn means(
        mut self,
        gx: usize,
        across: usize,
        down: usize,
        untone: impl Fn(f32) -> f32,
    ) -> Vec<Option<[f32; 3]>> {
        self.make(gx);
        let cells = self.sums.into_iter().zip(self.clipped).enumerate();
        cells
            .map(|(i, (sum, clipped))| {
                let n = (((i + 1) * across / gx - i * across / gx) * down).max(1);
                let mean = sum.map(|s| s / n as f32);
                (clipped * 20 < n && mean.iter().sum::<f32>() > 0.01).then(|| mean.map(&untone))
            })
            .collect()
    }
}

fn srgb_decode(v: f32) -> f32 {
    if v <= 0.040_45 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// The inverse of the tone curve through `points`, channel by channel.
fn inverse_tone(points: &[[f32; 2]]) -> impl Fn(f32) -> f32 + use<> {
    let table = color::tone_table(points);
    let n = table.len() - 1;
    move |y: f32| {
        let i = table.partition_point(|&t| t < y).clamp(1, n);
        let (a, b) = (table[i - 1], table[i]);
        let f = if b > a {
            ((y - a) / (b - a)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (i as f32 - 1.0 + f) / n as f32
    }
}

/// A preview averaged over the grid, read the way round the raw's crop allows: the turns
/// to try, the shape of its picture, and its cells, `grid` across and down.
struct Seen {
    turns: &'static [u8],
    size: (usize, usize),
    grid: (usize, usize),
    cells: Vec<Option<[f32; 3]>>,
}

impl Seen {
    /// Of a picture of `size`, whose `cells` over a grid are asked for.
    fn new(
        (pw, ph): (usize, usize),
        landscape: bool,
        cells: impl FnOnce((usize, usize)) -> Vec<Option<[f32; 3]>>,
    ) -> Self {
        let (gx, gy) = GRID;
        // Both turns of a pair see the preview the same shape, so they share its cells.
        let (turns, size, grid): (&[u8], _, _) = if (pw >= ph) == landscape {
            (&[0, 2], (pw, ph), (gx, gy))
        } else {
            (&[1, 3], (ph, pw), (gy, gx))
        };
        Self {
            turns,
            size,
            grid,
            cells: cells(grid),
        }
    }
}

fn seen(preview: &Rgb8, landscape: bool, untone: &(impl Fn(f32) -> f32 + Sync)) -> Seen {
    let bars = trim_bars(preview);
    Seen::new((bars.2, bars.3), landscape, |grid| {
        preview_cells(preview, bars, grid, untone)
    })
}

/// [`seen`] of a preview JPEG. A large one is averaged a few rows at a time as they decode, while
/// they are in the cache: its pixels are never all in memory.
fn seen_jpeg(jpeg: &[u8], landscape: bool, untone: &(impl Fn(f32) -> f32 + Sync)) -> Option<Seen> {
    seen_in_bands(jpeg, landscape, untone)
        .or_else(|| Some(seen(&decode_preview(jpeg)?, landscape, untone)))
}

/// [`seen_jpeg`] for one of which [`strips`] can make bands, and that has no bars to trim.
fn seen_in_bands(
    jpeg: &[u8],
    landscape: bool,
    untone: &(impl Fn(f32) -> f32 + Sync),
) -> Option<Seen> {
    /// A row of cells, and whether the edges the band has are dark: left, right, top, bottom.
    #[derive(Default)]
    struct Band(Cells, Option<[bool; 4]>);

    let options = preview_options();
    let mut decoder = JpegDecoder::new_with_options(std::io::Cursor::new(jpeg), options);
    decoder.decode_headers().ok()?;
    let (w, h) = decoder.dimensions()?;
    let linear = linear();
    let mut edges = [true, true, false, false];
    let mut all = Some(());
    let seen = Seen::new((w, h), landscape, |(gx, gy)| {
        let cuts: Vec<usize> = (0..=gy).map(|j| j * h / gy).collect();
        let bands = jpeg_strips::bands(jpeg, options, &cuts, |band: &mut Band, y, rows| {
            let edges = band.1.get_or_insert([true, true, false, false]);
            let dark = |px: &[u8]| px.iter().all(|&v| v <= 8);
            for (y, row) in (y..).zip(rows.chunks_exact(w * 3)) {
                band.0.add(row, gx, &linear);
                edges[0] &= dark(&row[..3]);
                edges[1] &= dark(&row[w * 3 - 3..]);
                edges[2] |= y == 0 && dark(row);
                edges[3] |= y == h - 1 && dark(row);
            }
        });
        let Some(bands) = bands else {
            all = None;
            return Vec::new();
        };
        let cells = bands
            .into_iter()
            .zip(cuts.windows(2))
            .flat_map(|(band, cut)| {
                if let Some([left, right, top, bottom]) = band.1 {
                    edges[0] &= left;
                    edges[1] &= right;
                    edges[2] |= top;
                    edges[3] |= bottom;
                }
                band.0.means(gx, w, cut[1] - cut[0], untone)
            });
        cells.collect()
    });
    all.filter(|()| edges == [false; 4]).map(|()| seen)
}

/// Fit to one averaged preview, trying each turn its shape allows.
fn fit_seen(raw: &Raw, seen: &Seen, taken: &mut Taken) -> Option<(Fitted, f32)> {
    let (gx, gy) = GRID;
    let area = crop_area(raw, seen.size.0, seen.size.1);
    let filter = raw.cfa.and_then(|cfa| cfa.as_bayer());
    let swapped = filter.map(|f| f.map(|c| 2 - c));
    let known = |f| taken.iter().position(|(by, of, _)| (*by, *of) == (f, area));
    // The same filter with red and blue the other way round has the same cells but for that.
    let (at, swap) = match (known(filter), known(swapped)) {
        (Some(at), _) => (at, false),
        (None, Some(at)) => (at, true),
        (None, None) => {
            taken.push((filter, area, raw_cells(raw, area, GRID)?));
            (taken.len() - 1, false)
        }
    };
    let cell = |k: usize| {
        let [r, g, b] = taken[at].2[k]?;
        Some(if swap { [b, g, r] } else { [r, g, b] })
    };
    seen.turns
        .iter()
        .filter_map(|&turn| {
            let pairs: Vec<([f32; 3], [f32; 3])> = (0..gy)
                .flat_map(|j| (0..gx).map(move |i| (i, j)))
                .filter_map(|(i, j)| {
                    let (pi, pj) = match turn {
                        0 => (i, j),
                        1 => (gy - 1 - j, i),
                        2 => (gx - 1 - i, gy - 1 - j),
                        _ => (j, gx - 1 - i),
                    };
                    Some((cell(j * gx + i)?, seen.cells[pj * seen.grid.0 + pi]?))
                })
                .collect();
            solve(&pairs, if raw.cpp == 3 { LEAN_FULL_COLOUR } else { LEAN })
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .and_then(|(m, residual)| Some((fitted(&m)?, residual)))
}

/// A typical balanced-camera to linear sRGB matrix: the median over the camera DNGs of the
/// raw.pixls.us archive (169 files) of their matrices, rows scaled to sum to one. The fit
/// leans on it where a scene has too little colour to pin a matrix down.
const PRIOR: Matrix = [
    [1.465, -0.440, -0.025],
    [-0.217, 1.443, -0.226],
    [0.011, -0.562, 1.551],
];

/// How hard the fit leans on [`PRIOR`], against the camera data's own energy.
const LEAN: f64 = 0.05;

/// The same for full-colour samples (Canon's sRAW), which are not camera RGB the prior
/// describes, and whose chroma scale varies by camera: leaning harder held their colour
/// down to the prior's saturation (measured on 16 cameras' sRAW).
const LEAN_FULL_COLOUR: f64 = LEAN / 500.0;

/// The 3x3 system `a x = b`, in f64.
fn solve3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let det = |m: [[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det(a);
    if d.abs() < 1e-18 || !d.is_finite() {
        return None;
    }
    // Cramer's rule: column k replaced by b.
    Some([0, 1, 2].map(|k| {
        let mut m = a;
        (0..3).for_each(|r| m[r][k] = b[r]);
        det(m) / d
    }))
}

/// The matrix taking camera to target, in two steps: white-balance gains through
/// [`PRIOR`], which a grey scene still pins down; then every coefficient, leaning on the
/// balanced prior by [`LEAN`]. Fitted again without the fifth of cells it fits worst
/// (edges, misregistration); returned with its relative residual.
fn solve(pairs: &[([f32; 3], [f32; 3])], lean: f64) -> Option<(Matrix, f32)> {
    if pairs.len() < 40 {
        return None;
    }
    let once = |pairs: &[&([f32; 3], [f32; 3])]| -> Option<Matrix> {
        // Gains g: target_k = sum_c PRIOR[k][c] g_c r_c.
        let (mut a, mut b) = ([[0.0f64; 3]; 3], [0.0f64; 3]);
        for (r, t) in pairs {
            for k in 0..3 {
                let row = [0, 1, 2].map(|c| f64::from(PRIOR[k][c]) * f64::from(r[c]));
                for p in 0..3 {
                    b[p] += row[p] * f64::from(t[k]);
                    (0..3).for_each(|q| a[p][q] += row[p] * row[q]);
                }
            }
        }
        let gains = solve3(a, b)?;
        if gains.iter().any(|&g| g.is_nan() || g <= 0.0) {
            return None;
        }
        let prior = PRIOR.map(|row| [0, 1, 2].map(|c| f64::from(row[c]) * gains[c]));
        // Every coefficient: (R'R + lean I) m_k = R't_k + lean prior_k.
        let mut rr = [[0.0f64; 3]; 3];
        let mut rt = [[0.0f64; 3]; 3];
        for (r, t) in pairs {
            for p in 0..3 {
                for q in 0..3 {
                    rr[p][q] += f64::from(r[p]) * f64::from(r[q]);
                    rt[q][p] += f64::from(r[p]) * f64::from(t[q]);
                }
            }
        }
        let lean = lean * (rr[0][0] + rr[1][1] + rr[2][2]) / 3.0;
        (0..3).for_each(|p| rr[p][p] += lean);
        let rows: Option<Vec<[f64; 3]>> = (0..3)
            .map(|k| solve3(rr, [0, 1, 2].map(|p| rt[k][p] + lean * prior[k][p])))
            .collect();
        let rows = rows?;
        Some([0, 1, 2].map(|k| rows[k].map(|v| v as f32)))
    };
    let err = |m: &Matrix, (r, t): &([f32; 3], [f32; 3])| {
        let o = color::apply(m, *r);
        (0..3).map(|k| (o[k] - t[k]).powi(2)).sum::<f32>()
    };
    let all: Vec<_> = pairs.iter().collect();
    let first = once(&all)?;
    let mut ranked: Vec<_> = pairs.iter().map(|p| (err(&first, p), p)).collect();
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
    let kept: Vec<_> = ranked[..ranked.len() * 4 / 5]
        .iter()
        .map(|&(_, p)| p)
        .collect();
    let m = once(&kept)?;
    let energy: f32 = kept
        .iter()
        .map(|(_, t)| t.iter().map(|v| v * v).sum::<f32>())
        .sum();
    let residual: f32 = kept.iter().map(|p| err(&m, p)).sum();
    Some((m, residual / energy.max(1e-9)))
}

/// The matrix taking camera colour to linear sRGB, as [`Raw`] holds colour: the camera's
/// neutral is what the matrix takes to white, and the exposure makes up what white balance
/// scaled away (see `develop`, which balances by the neutral before the matrix).
fn fitted(m: &Matrix) -> Option<Fitted> {
    let neutral = color::apply(&color::inverse(m)?, [1.0; 3]);
    if neutral.iter().any(|&n| !(n.is_finite() && n > 0.0)) {
        return None;
    }
    let top = neutral.iter().copied().fold(0.0, f32::max);
    let to_srgb = color::mul(m, &color::diag(neutral));
    Some(Fitted {
        xyz_to_cam: color::xyz_to_cam_for(&to_srgb)?,
        neutral,
        exposure: (-top.log2()).clamp(-4.0, 4.0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Black;
    use googletest::prelude::*;

    /// A flat-field `raw` whose cells are the camera colours `cam(i, j)`, on an RGGB filter.
    fn mosaic(width: usize, height: usize, cam: impl Fn(usize, usize) -> [f32; 3]) -> Raw {
        let cfa = [0, 1, 1, 2];
        let data = (0..width * height)
            .map(|p| {
                let (x, y) = (p % width, p / width);
                let c = cam(x * GRID.0 / width, y * GRID.1 / height)
                    [usize::from(cfa[(y & 1) * 2 + (x & 1)])];
                (c * 1000.0) as u16
            })
            .collect();
        Raw {
            width,
            height,
            cpp: 1,
            data,
            cfa: Some(Cfa::bayer(cfa)),
            active_area: (0, 0, width as u32, height as u32),
            crop: (0, 0, width as u32, height as u32),
            black: Black {
                repeat: (1, 1),
                levels: vec![0.0],
                ..Black::default()
            },
            white: [1000.0; 3],
            neutral: [1.0; 3],
            xyz_to_cam: None,
            hue_sat_map: None,
            look_table: None,
            tone_curve: None,
            exposure: 0.0,
            warp: None,
            orientation: 1,
            partial: false,
        }
    }

    /// Distinct, unclipped colours across the grid.
    fn scene(i: usize, j: usize) -> [f32; 3] {
        let h = (i * 7 + j * 13) % 29;
        [
            0.1 + 0.02 * (h % 7) as f32,
            0.15 + 0.03 * (h % 5) as f32,
            0.05 + 0.015 * (h % 11) as f32,
        ]
    }

    /// The preview a camera would render of `raw` (whose cells are `cam`) through `m`,
    /// rotated by `turn` quarter turns.
    fn render(raw: &Raw, cam: impl Fn(usize, usize) -> [f32; 3], m: &Matrix, turn: u8) -> Rgb8 {
        let (w, h) = (raw.width / 4, raw.height / 4);
        let encode = |v: f32| {
            let v = v.clamp(0.0, 1.0);
            let s = if v <= 0.003_130_8 {
                v * 12.92
            } else {
                1.055 * v.powf(1.0 / 2.4) - 0.055
            };
            (s * 255.0 + 0.5) as u8
        };
        let at =
            |x: usize, y: usize| color::apply(m, cam(x * GRID.0 / w, y * GRID.1 / h)).map(encode);
        let (ow, oh) = if turn.is_multiple_of(2) {
            (w, h)
        } else {
            (h, w)
        };
        let mut pixels = Vec::with_capacity(ow * oh * 3);
        for oy in 0..oh {
            for ox in 0..ow {
                let (x, y) = match turn {
                    0 => (ox, oy),
                    1 => (oy, h - 1 - ox),
                    2 => (w - 1 - ox, h - 1 - oy),
                    _ => (w - 1 - oy, ox),
                };
                pixels.extend(at(x, y));
            }
        }
        Rgb8 {
            width: ow,
            height: oh,
            pixels,
        }
    }

    const CAMERA: Matrix = [[1.9, -0.6, -0.1], [-0.2, 1.5, -0.3], [0.05, -0.45, 2.1]];

    #[rstest::rstest]
    fn a_rendering_is_fitted_back_whichever_way_round(#[values(0, 1, 2, 3)] turn: u8) {
        let raw = mosaic(384, 256, scene);
        let preview = render(&raw, scene, &CAMERA, turn);
        // Recovered to within what leaning on the prior costs on this scene's colours.
        let (m, residual) = {
            let (fitted, _) = fit_seen(
                &raw,
                &seen(&preview, raw.crop.2 >= raw.crop.3, &|v| v),
                &mut Vec::new(),
            )
            .unwrap();
            let to_srgb = color::srgb_from_camera(Some(&fitted.xyz_to_cam));
            // What develop does: balance by the neutral, lift by the exposure, then the matrix.
            let top = fitted.neutral.iter().copied().fold(0.0, f32::max);
            let gains = fitted.neutral.map(|n| top / n);
            let lift = fitted.exposure.exp2();
            let m = color::mul(&to_srgb, &color::diag(gains.map(|g| g * lift)));
            (m, 0.0)
        };
        let _ = residual;
        for (row, want) in m.iter().zip(CAMERA) {
            for (got, want) in row.iter().zip(want) {
                assert_that!(*got, near(want, 0.2));
            }
        }
    }

    #[gtest]
    fn averages_kept_from_other_readings_of_the_filter_fit_the_same() {
        let mut raw = mosaic(384, 256, scene);
        raw.black.repeat = (2, 2);
        raw.black.levels = vec![0.0, 3.0, 5.0, 7.0];
        let seen = seen(&render(&raw, scene, &CAMERA, 0), true, &|v| v);
        let mut taken = Vec::new();
        for filter in [[0, 1, 1, 2], [2, 1, 1, 0], [1, 0, 2, 1], [1, 2, 0, 1]] {
            raw.cfa = Some(Cfa::bayer(filter));
            let afresh = fit_seen(&raw, &seen, &mut Vec::new());
            expect_that!(fit_seen(&raw, &seen, &mut taken), eq(afresh));
        }
        expect_that!(taken, len(eq(2)));
    }

    #[gtest]
    fn a_grey_scene_keeps_the_prior_and_balances_it() {
        // Greys at many levels under a warm light: nothing to fit colour from but the gains.
        let cam = |i: usize, j: usize| {
            let v = 0.05 + 0.6 * ((i * 7 + j * 13) % 29) as f32 / 29.0;
            [v * 0.5, v, v * 0.8]
        };
        let raw = mosaic(384, 256, cam);
        let grey = render(&raw, cam, &color::diag([2.0, 1.0, 1.25]), 0);
        let (fitted, _) = fit_seen(
            &raw,
            &seen(&grey, raw.crop.2 >= raw.crop.3, &|v| v),
            &mut Vec::new(),
        )
        .unwrap();
        let to_srgb = color::srgb_from_camera(Some(&fitted.xyz_to_cam));
        for (row, prior) in to_srgb.iter().zip(PRIOR) {
            for (got, want) in row.iter().zip(prior) {
                expect_that!(*got, near(want, 0.1));
            }
        }
        expect_that!(fitted.neutral[0] / fitted.neutral[1], near(0.5, 0.02));
        expect_that!(fitted.neutral[2] / fitted.neutral[1], near(0.8, 0.02));
    }

    #[gtest]
    fn the_neutral_is_what_the_matrix_takes_to_white() {
        let fitted = fitted(&CAMERA).unwrap();
        let white = color::apply(&CAMERA, fitted.neutral);
        expect_that!(white, each(near(1.0, 1e-4)));
        expect_that!(
            fitted.exposure,
            near(
                -fitted.neutral.iter().copied().fold(0.0, f32::max).log2(),
                1e-6
            )
        );
    }

    #[gtest]
    fn a_matrix_taking_white_off_the_positive_is_refused() {
        expect_that!(
            fitted(&[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]),
            none()
        );
    }

    #[gtest]
    fn cells_a_damaged_file_zeroed_are_left_out() {
        let (w, h) = (96, 64);
        let mut raw = mosaic(w, h, |_, _| [0.3, 0.5, 0.2]);
        raw.black.levels = vec![10.0];
        raw.data[..w * 16].fill(0);
        let cells = raw_cells(&raw, (0, 0, w, h), (4, 4)).unwrap();
        expect_that!(cells[..4].iter().all(Option::is_none), eq(true));
        expect_that!(cells[4..].iter().all(Option::is_some), eq(true));
        // A stray zero is a dead pixel, not damage.
        raw.data[..w * 16].fill(300);
        raw.data[w * 2 + 2] = 0;
        let cells = raw_cells(&raw, (0, 0, w, h), (4, 4)).unwrap();
        expect_that!(cells.iter().all(Option::is_some), eq(true));
        raw.data[..w * 16].fill(0);
        // Under a black level of zero, a zero is a measurement.
        raw.black.levels = vec![0.0];
        let cells = raw_cells(&raw, (0, 0, w, h), (4, 4)).unwrap();
        expect_that!(cells.iter().all(Option::is_some), eq(true));
    }

    #[gtest]
    fn black_bars_are_trimmed() {
        let mut p = Rgb8 {
            width: 10,
            height: 8,
            pixels: vec![120; 10 * 8 * 3],
        };
        for x in 0..10 {
            for y in [0, 7] {
                p.pixels[(y * 10 + x) * 3..][..3].fill(2);
            }
        }
        expect_that!(trim_bars(&p), eq((0, 1, 10, 6)));
    }

    #[gtest]
    fn the_tone_curve_is_undone() {
        let points = [[0.0, 0.0], [0.25, 0.5], [1.0, 1.0]];
        let table = color::tone_table(&points);
        let untone = inverse_tone(&points);
        for x in [0.05f32, 0.25, 0.6, 0.9] {
            let y = table[(x * (table.len() - 1) as f32) as usize];
            expect_that!(untone(y), near(x, 2e-3));
        }
    }

    #[gtest]
    fn grey_world_balances_the_mean_to_grey() {
        let raw = mosaic(384, 256, |_, _| [0.2, 0.4, 0.1]);
        let fitted = grey_world(&raw).unwrap();
        expect_that!(
            fitted.neutral,
            elements_are![near(0.5, 1e-3), near(1.0, 1e-3), near(0.25, 1e-3)]
        );
    }
}
