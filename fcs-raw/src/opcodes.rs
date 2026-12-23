//! DNG opcode lists (DNG specification 1.6, chapter 7): fixes the camera asks a reader to
//! apply. OpcodeList1 works on the stored samples, OpcodeList2 on the samples mapped to
//! linear 0..1 over the active area, OpcodeList3 on the demosaiced image. List 3's
//! per-pixel gains are applied here before demosaicing, to each sample's colour plane, as
//! they commute with it; its warp waits for [`warp`] after demosaicing.

use crate::{Black, Cfa, Result};
use rayon::prelude::*;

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
            return Err(format!(
                "DNG OpcodeList{n} has required opcode {id}, which is not supported"
            )
            .into());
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

    /// Applies `f` (given the sample's plane, its row and column, and its value) to the
    /// samples of the area an opcode's first eight values give.
    fn each_in_area(
        &mut self,
        r: &mut Reader,
        f: impl Fn(usize, usize, usize, f32) -> f32 + Sync,
    ) -> Option<()> {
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
        let (ax, ay, w, h) = self.area;
        let (rows, cols) = (top?..bottom?.min(h), left?..right?.min(w));
        let planes = plane?..plane?.saturating_add(planes?);
        let (row_pitch, col_pitch) = (row_pitch?.max(1), col_pitch?.max(1));
        // Rows are independent: each thread reads and writes only its own sample, mapped to
        // 0..1 by [`range`] and back.
        let (cpp, cfa, levels) = (self.cpp, self.cfa, self.levels);
        let row_len = (self.width * cpp).max(1);
        self.data
            .par_chunks_mut(row_len)
            .enumerate()
            .filter(|&(r, _)| {
                r >= ay + rows.start
                    && r < ay + rows.end
                    && (r - ay - rows.start).is_multiple_of(row_pitch)
            })
            .for_each(|(r, row)| {
                let y = r - ay;
                for x in cols.clone().step_by(col_pitch) {
                    for s in 0..cpp {
                        let p = cfa.map_or(s, |c| usize::from(c.at(y, x)));
                        if planes.contains(&p) {
                            let (black, range) = range(levels, cpp, y, x, s);
                            let i = (ax + x) * cpp + s;
                            let v = f(p - planes.start, y, x, (f32::from(row[i]) - black) / range);
                            row[i] = (black + v * range).round().clamp(0.0, 65535.0) as u16;
                        }
                    }
                }
            });
        Some(())
    }
}

/// A sample's black and its span to white, mapping it to 0..1.
fn range(
    levels: Option<(&Black, [f32; 3])>,
    cpp: usize,
    y: usize,
    x: usize,
    s: usize,
) -> (f32, f32) {
    match levels {
        Some((black, white)) => {
            let b = black.at(y, x, s, cpp);
            (b, (white[s] - b).max(1.0))
        }
        None => (0.0, 65535.0),
    }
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
    for op in ops {
        let bad = || format!("DNG opcode {} has damaged parameters", op.id);
        let mut r = Reader {
            b: op.params,
            at: 0,
        };
        match op.id {
            GAIN_MAP => gain_map(stage, &mut r).ok_or_else(bad)?,
            MAP_TABLE => {
                let mut table_at = r.clone_at(32).ok_or_else(bad)?;
                let n = table_at.u32().ok_or_else(bad)? as usize;
                let table: Vec<u16> = (0..n).map_while(|_| table_at.u16()).collect();
                if table.len() != n || n == 0 {
                    return Err(bad().into());
                }
                stage
                    .each_in_area(&mut r, |_, _, _, v| {
                        let i = (v * 65535.0).round().clamp(0.0, (n - 1) as f32) as usize;
                        f32::from(table[i]) / 65535.0
                    })
                    .ok_or_else(bad)?;
            }
            MAP_POLYNOMIAL => {
                let mut c = r.clone_at(32).ok_or_else(bad)?;
                let degree = c.u32().filter(|&d| d <= 8).ok_or_else(bad)? as usize;
                let k: Vec<f64> = (0..=degree).map_while(|_| c.f64()).collect();
                if k.len() != degree + 1 {
                    return Err(bad().into());
                }
                stage
                    .each_in_area(&mut r, |_, _, _, v| {
                        let v = f64::from(v);
                        k.iter()
                            .rev()
                            .fold(0.0, |acc, &c| acc * v + c)
                            .clamp(0.0, 1.0) as f32
                    })
                    .ok_or_else(bad)?;
            }
            FIX_VIGNETTE_RADIAL => vignette(stage, &mut r).ok_or_else(bad)?,
            FIX_BAD_PIXELS_CONSTANT => {
                let constant = r.u32().ok_or_else(bad)?;
                let (w, h) = (stage.area.2, stage.area.3);
                let mut mask = vec![false; w * h];
                for y in 0..h {
                    for x in 0..w {
                        mask[y * w + x] = (0..stage.cpp)
                            .any(|s| u32::from(stage.data[stage.index(y, x, s)]) == constant);
                    }
                }
                fix_pixels(stage, &mask);
            }
            FIX_BAD_PIXELS_LIST => {
                let _phase = r.u32().ok_or_else(bad)?;
                let (points, rects) = (r.u32().ok_or_else(bad)?, r.u32().ok_or_else(bad)?);
                let (w, h) = (stage.area.2, stage.area.3);
                let mut mask = vec![false; w * h];
                for _ in 0..points {
                    let (y, x) = (
                        r.u32().ok_or_else(bad)? as usize,
                        r.u32().ok_or_else(bad)? as usize,
                    );
                    if y < h && x < w {
                        mask[y * w + x] = true;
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
                        mask[y * w + l.min(w)..y * w + rr.min(w).max(l.min(w))].fill(true);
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
fn gain_map(stage: &mut Stage, r: &mut Reader) -> Option<()> {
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
    stage.each_in_area(r, |plane, y, x, v| {
        let ((iv, fv), (ih, fh)) = (down[y], across[x]);
        let mp = plane.min(map_planes - 1);
        let g = |dv: usize, dh: usize| {
            let (a, b) = ((iv + dv).min(points_v - 1), (ih + dh).min(points_h - 1));
            gains[(a * points_h + b) * map_planes + mp]
        };
        let top = g(0, 0) + (g(0, 1) - g(0, 0)) * fh;
        let bottom = g(1, 0) + (g(1, 1) - g(1, 0)) * fh;
        v * (top + (bottom - top) * fv)
    })
}

/// FixVignetteRadial: a gain of 1 + k0 r^2 + k1 r^4 + ... + k4 r^10, r the distance from
/// the optical centre over the distance to the farthest corner.
fn vignette(stage: &mut Stage, r: &mut Reader) -> Option<()> {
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
    // Rows are independent: each thread reads and writes only its own sample, mapped to
    // 0..1 by [`range`] and back.
    let across: Vec<f64> = (0..w).map(|x| (x as f64 + 0.5 - cx).powi(2)).collect();
    let (ax, ay) = (stage.area.0, stage.area.1);
    let (cpp, levels) = (stage.cpp, stage.levels);
    let row_len = (stage.width * cpp).max(1);
    stage
        .data
        .par_chunks_mut(row_len)
        .enumerate()
        .filter(|&(r, _)| r >= ay && r < ay + h)
        .for_each(|(r, row)| {
            let y = r - ay;
            let down = (y as f64 + 0.5 - cy).powi(2);
            for (x, &dx2) in across.iter().enumerate() {
                let r2 = (dx2 + down) / (far * far);
                let gain = 1.0 + r2 * (k[0] + r2 * (k[1] + r2 * (k[2] + r2 * (k[3] + r2 * k[4]))));
                for s in 0..cpp {
                    let (black, range) = range(levels, cpp, y, x, s);
                    let i = (ax + x) * cpp + s;
                    let v = (f32::from(row[i]) - black) / range;
                    row[i] = (black + v * gain as f32 * range)
                        .round()
                        .clamp(0.0, 65535.0) as u16;
                }
            }
        });
    Some(())
}

/// Replaces each masked pixel with the mean of its unmasked same-colour neighbours (two
/// away across and down, else diagonally).
fn fix_pixels(stage: &mut Stage, mask: &[bool]) {
    let (_, _, w, h) = stage.area;
    for y in 0..h {
        for x in 0..w {
            if !mask[y * w + x] {
                continue;
            }
            for s in 0..stage.cpp {
                for ring in [
                    [(0, -2), (0, 2), (-2, 0), (2, 0)],
                    [(-2, -2), (-2, 2), (2, -2), (2, 2)],
                ] {
                    let near: Vec<u32> = ring
                        .iter()
                        .filter_map(|&(dy, dx)| {
                            let (yy, xx) = (y.checked_add_signed(dy)?, x.checked_add_signed(dx)?);
                            (yy < h && xx < w && !mask[yy * w + xx])
                                .then(|| u32::from(stage.data[stage.index(yy, xx, s)]))
                        })
                        .collect();
                    if !near.is_empty() {
                        let i = stage.index(y, x, s);
                        stage.data[i] = (near.iter().sum::<u32>() / near.len() as u32) as u16;
                        break;
                    }
                }
            }
        }
    }
}

/// A sample's corners (x0, y0, x1, y1) and its weights across and down.
type Lands = (usize, usize, usize, usize, f32, f32);

/// The corners and weights of the sample at (`sx`, `sy`), held to the `w` x `h` image.
fn corners(sx: f64, sy: f64, w: usize, h: usize) -> Lands {
    let (sx, sy) = (sx.clamp(0.0, (w - 1) as f64), sy.clamp(0.0, (h - 1) as f64));
    let (x0, y0) = (sx as usize, sy as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    (
        x0,
        y0,
        x1,
        y1,
        (sx - x0 as f64) as f32,
        (sy - y0 as f64) as f32,
    )
}

/// The demosaiced `w` x `h` RGB image corrected for distortion, a row at a time: each pixel
/// taken, between its four nearest, from where the lens put it.
pub(crate) struct Warper<'a> {
    rgb: &'a [f32],
    w: usize,
    h: usize,
    warp: &'a Warp,
    /// The centre and the distance from it to the farthest corner, in pixels.
    centre: (f64, f64),
    far: f64,
    /// Whether each channel's plane matches the one before, bit for bit (so it lands where
    /// that one does).
    shared: [bool; 3],
    /// Each column's distance from the centre across, as a fraction of `far`.
    across: Vec<f64>,
}

impl<'a> Warper<'a> {
    /// `None` when the image or its centre leaves no distance to scale by: it stays as it is.
    pub(crate) fn new(rgb: &'a [f32], w: usize, h: usize, warp: &'a Warp) -> Option<Self> {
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
        let plane = |c: usize| warp.planes[c.min(warp.planes.len() - 1)];
        let same =
            |a: [f64; 6], b: [f64; 6]| a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits());
        Some(Warper {
            rgb,
            w,
            h,
            warp,
            centre: (cx, cy),
            far,
            shared: [false, same(plane(0), plane(1)), same(plane(1), plane(2))],
            across: (0..w).map(|x| (x as f64 + 0.5 - cx) / far).collect(),
        })
    }

    /// Row `y`, interleaved RGB, into `row`.
    pub(crate) fn row(&self, y: usize, row: &mut [f32]) {
        let (w, h, rgb, far) = (self.w, self.h, self.rgb, self.far);
        let (cx, cy) = self.centre;
        let dy = (y as f64 + 0.5 - cy) / far;
        for (x, &dx) in self.across.iter().enumerate() {
            let r2 = dx * dx + dy * dy;
            let mut lands = (0, 0, 0, 0, 0.0f32, 0.0f32);
            for c in 0..3 {
                if !self.shared[c] {
                    let [k0, k1, k2, k3, t0, t1] =
                        self.warp.planes[c.min(self.warp.planes.len() - 1)];
                    let radial = k0 + r2 * (k1 + r2 * (k2 + r2 * k3));
                    let sx = dx * radial + 2.0 * t0 * dx * dy + t1 * (r2 + 2.0 * dx * dx);
                    let sy = dy * radial + t0 * (r2 + 2.0 * dy * dy) + 2.0 * t1 * dx * dy;
                    // Back from where the pixel centre lands to sample indices.
                    lands = corners(cx + sx * far - 0.5, cy + sy * far - 0.5, w, h);
                }
                let (x0, y0, x1, y1, fx, fy) = lands;
                let at = |yy: usize, xx: usize| rgb[(yy * w + xx) * 3 + c];
                let top = at(y0, x0) + (at(y0, x1) - at(y0, x0)) * fx;
                let bottom = at(y1, x0) + (at(y1, x1) - at(y1, x0)) * fx;
                row[x * 3 + c] = top + (bottom - top) * fy;
            }
        }
    }
}

/// The whole of [`Warper`]'s image.
#[cfg(test)]
pub(crate) fn warp(rgb: &[f32], w: usize, h: usize, warp: &Warp) -> Vec<f32> {
    let Some(warper) = Warper::new(rgb, w, h, warp) else {
        return rgb.to_vec();
    };
    let mut out = vec![0.0; rgb.len()];
    out.par_chunks_exact_mut(w * 3)
        .enumerate()
        .for_each(|(y, row)| warper.row(y, row));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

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
