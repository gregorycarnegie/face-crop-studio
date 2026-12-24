//! Bayer demosaicing by Malvar, He and Cutler, "High-quality linear interpolation for
//! demosaicing of Bayer-patterned color images" (ICASSP 2004): bilinear interpolation
//! corrected by the gradient of the colour that was sampled. Fixed 5x5 linear filters, so
//! it vectorises well; edges reflect the image, keeping the filter pattern in step.
//!
//! Other patterns (X-Trans) are demosaiced by colour difference: green from its nearest
//! samples, then red and blue as green plus the nearby difference from green.

use std::ops::Range;
use wide::f32x8;

/// A colour filter's repeating pattern (0 red, 1 green, 2 blue), row by row from the
/// active area's top-left corner: 2x2 for Bayer sensors, 6x6 for X-Trans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cfa {
    width: usize,
    height: usize,
    colours: [u8; 36],
}

impl Cfa {
    /// A 2x2 pattern; colours past blue are taken as blue.
    pub fn bayer(colours: [u8; 4]) -> Self {
        let mut c = [0; 36];
        for (o, v) in c.iter_mut().zip(colours) {
            *o = v.min(2);
        }
        Cfa {
            width: 2,
            height: 2,
            colours: c,
        }
    }

    /// A pattern of up to 6x6, or `None` if the colours do not fill it or one is not red,
    /// green or blue.
    pub fn new(width: usize, height: usize, colours: &[u8]) -> Option<Self> {
        if !(1..=6).contains(&width)
            || !(1..=6).contains(&height)
            || colours.len() != width * height
            || colours.iter().any(|&c| c > 2)
        {
            return None;
        }
        let mut c = [0; 36];
        c[..colours.len()].copy_from_slice(colours);
        Some(Cfa {
            width,
            height,
            colours: c,
        })
    }

    /// The colour at row `y`, column `x` of the active area.
    pub fn at(&self, y: usize, x: usize) -> u8 {
        self.colours[y % self.height * self.width + x % self.width]
    }

    /// The pattern's width and height.
    pub fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// The four colours of a 2x2 pattern.
    pub fn as_bayer(&self) -> Option<[u8; 4]> {
        (self.size() == (2, 2)).then(|| [0, 1, 2, 3].map(|i| self.colours[i]))
    }
}

/// Rows made one at a time, the last few of them kept: a row of the demosaic reads those near it,
/// and a whole image of floats costs more to get from the system than to work out.
struct Window {
    rows: Vec<f32>,
    width: usize,
    /// The row each slot holds.
    held: Vec<usize>,
}

impl Window {
    /// Room for `count` rows, none made yet.
    fn new(count: usize, width: usize) -> Self {
        Window {
            rows: vec![0.0; count * width],
            width,
            held: vec![usize::MAX; count],
        }
    }

    /// Forget the rows made, those to come being `width` long.
    fn reset(&mut self, width: usize) {
        self.width = width;
        self.rows.resize(self.held.len() * width, 0.0);
        self.held.fill(usize::MAX);
    }

    /// Have `make` make row `y` unless it is held already.
    fn need(&mut self, y: usize, make: impl FnOnce(&mut [f32])) {
        let slot = y % self.held.len();
        if self.held[slot] != y {
            make(&mut self.rows[slot * self.width..][..self.width]);
            self.held[slot] = y;
        }
    }

    /// Row `y`, one of the last few made.
    fn row(&self, y: usize) -> &[f32] {
        &self.rows[y % self.held.len() * self.width..][..self.width]
    }
}

/// The rows a demosaic keeps between one row and the next.
pub struct Lines([Window; 2]);

impl Lines {
    /// Forget the rows held: other columns are next.
    pub fn reset(&mut self) {
        for window in &mut self.0 {
            window.reset(window.width);
        }
    }
}

/// Demosaic `plane` under any pattern by colour difference, into interleaved RGB clamped
/// to [0, 1]: green from the green samples around each pixel (orthogonal ones counting
/// twice as much as diagonal ones, the next ring out if there are none), then red and blue
/// as green plus the difference from green at that colour's samples within two pixels,
/// nearer ones counting more.
#[cfg(test)]
pub fn by_difference(plane: &[f32], width: usize, height: usize, cfa: &Cfa) -> Vec<f32> {
    let d = Difference::new(width, height, *cfa, |y, row: &mut [f32]| {
        row.copy_from_slice(&plane[y * width..(y + 1) * width])
    });
    let mut lines = d.lines();
    all_rows(width, height, |y, row| d.row(y, &mut lines, row))
}

/// Demosaic `plane` (`width` x `height`, values in [0, 1]) under the 2x2 filter `cfa`
/// (0 red, 1 green, 2 blue, row by row) into interleaved RGB clamped to [0, 1].
#[cfg(test)]
pub fn malvar(plane: &[f32], width: usize, height: usize, cfa: [u8; 4]) -> Vec<f32> {
    let m = Malvar::new(
        width,
        height,
        cfa,
        |y, xs: Range<usize>, row: &mut [f32]| row.copy_from_slice(&plane[y * width..][xs]),
    );
    let mut lines = m.lines();
    all_rows(width, height, |y, row| m.row(y, 0..width, &mut lines, row))
}

/// Every row of a `width` x `height` image as `row` fills them, interleaved.
#[cfg(test)]
fn all_rows(width: usize, height: usize, mut row: impl FnMut(usize, &mut [f32])) -> Vec<f32> {
    let mut planes = vec![0.0f32; width * 3];
    let mut out = Vec::new();
    for y in 0..height {
        row(y, &mut planes);
        out.extend((0..width * 3).map(|i| planes[i % 3 * width + i / 3]));
    }
    out
}

/// The demosaic by colour difference (green from its nearest samples, then red and blue) a row
/// at a time, from the plane's rows as `fill` fills them.
pub struct Difference<F> {
    fill: F,
    width: usize,
    height: usize,
    cfa: Cfa,
    /// Per pattern position, then radius (1 to 3) and colour: the neighbours [`Self::mean`]
    /// weighs away from the image's edges, in its order, with their weights.
    taps: Vec<[[Vec<Tap>; 3]; 3]>,
    /// Per row of the pattern: green within one pixel, then red and blue within two, eight
    /// pixels at a time.
    wide: Vec<[Option<Taps>; 3]>,
}

/// A neighbour's row and column offsets, and its weight.
type Tap = (isize, isize, f32);

/// [`Tap`]s of a pattern row's positions eight at a time, from each of its columns on.
struct Taps {
    radius: usize,
    /// By rows down from two above and columns across from two before: 0 for the positions whose
    /// tap it is not, which leaves their sums as they are.
    weights: Vec<[[f32x8; 5]; 5]>,
    total: Vec<f32x8>,
}

impl Taps {
    /// The weighted mean at the eight pixels from column `x` on, `rows` those from two above.
    #[inline(always)]
    fn mean(&self, rows: &[&[f32]; 5], x: usize) -> f32x8 {
        // Everything the eight read, one bounds check a row.
        let near = rows.map(|row| row[x - 2..].first_chunk::<12>().unwrap_or(&[0.0; 12]));
        let phase = x % self.total.len();
        let weights = &self.weights[phase];
        let sum = if self.radius == 1 {
            Self::sum::<1>(weights, near)
        } else {
            Self::sum::<2>(weights, near)
        };
        sum / self.total[phase]
    }

    #[inline(always)]
    fn sum<const RADIUS: usize>(weights: &[[f32x8; 5]; 5], near: [&[f32; 12]; 5]) -> f32x8 {
        let mut sum = f32x8::ZERO;
        for (down, (weights, near)) in weights.iter().zip(near).enumerate() {
            for (across, &weight) in weights.iter().enumerate() {
                let far = down.abs_diff(2).max(across.abs_diff(2));
                if (1..=RADIUS).contains(&far) {
                    sum += weight * eight(near, across);
                }
            }
        }
        sum
    }
}

/// The eight of `row` from `x` on.
#[inline(always)]
fn eight(row: &[f32], x: usize) -> f32x8 {
    f32x8::from(&row[x..x + 8])
}

impl<F: Fn(usize, &mut [f32])> Difference<F> {
    /// How far [`Self::mean`] reaches.
    const REACH: usize = 3;

    pub fn new(width: usize, height: usize, cfa: Cfa, fill: F) -> Self {
        let (pw, ph) = cfa.size();
        let taps: Vec<[[Vec<Tap>; 3]; 3]> = (0..pw * ph)
            .map(|phase| {
                let (py, px) = (phase / pw, phase % pw);
                std::array::from_fn(|r| {
                    let radius = r as isize + 1;
                    std::array::from_fn(|want| {
                        let mut taps = Vec::new();
                        for dy in -radius..=radius {
                            for dx in -radius..=radius {
                                // Positions offset by whole patterns, so never negative.
                                let (yy, xx) =
                                    ((py + 6 * ph) as isize + dy, (px + 6 * pw) as isize + dx);
                                if (dy, dx) != (0, 0)
                                    && cfa.at(yy as usize, xx as usize) == want as u8
                                {
                                    taps.push((dy, dx, 1.0 / (dy * dy + dx * dx) as f32));
                                }
                            }
                        }
                        taps
                    })
                })
            })
            .collect();
        let eights = |py: usize, radius: isize, want: usize| {
            let at = |px: usize| &taps[py * pw + px % pw][radius as usize - 1][want];
            // A position of another colour with no tap looks farther out: a pixel at a time.
            if (0..pw).any(|px| usize::from(cfa.at(py, px)) != want && at(px).is_empty()) {
                return None;
            }
            let lanes = |px: usize, of: &dyn Fn(usize) -> f32| {
                f32x8::from(std::array::from_fn::<f32, 8, _>(|l| of(px + l)))
            };
            let weight = |px: usize, down: usize, across: usize| {
                let tap = (down as isize - 2, across as isize - 2);
                let tap = at(px).iter().find(|t| (t.0, t.1) == tap);
                tap.map_or(0.0, |t| t.2)
            };
            let square = |px| {
                std::array::from_fn(|down| {
                    std::array::from_fn(|across| lanes(px, &|px| weight(px, down, across)))
                })
            };
            let total = |px: usize| at(px).iter().fold(0.0, |total, t| total + t.2);
            Some(Taps {
                radius: radius as usize,
                weights: (0..pw).map(square).collect(),
                total: (0..pw).map(|px| lanes(px, &total)).collect(),
            })
        };
        let wide = (0..ph)
            .map(|py| [eights(py, 2, 0), eights(py, 1, 1), eights(py, 2, 2)])
            .collect();
        Difference {
            fill,
            width,
            height,
            cfa,
            taps,
            wide,
        }
    }

    pub fn lines(&self) -> Lines {
        // Of the plane, and of green with the plane's difference from it after it.
        Lines([Window::new(11, self.width), Window::new(7, 2 * self.width)])
    }

    /// The `want` samples' `value` within `radius` of (`y`, `x`), weighted by inverse squared
    /// distance, or `None` without any.
    fn mean(
        &self,
        y: usize,
        x: usize,
        radius: isize,
        want: u8,
        value: impl Fn(usize, usize) -> f32,
    ) -> Option<f32> {
        let (mut sum, mut weight) = (0.0f32, 0.0f32);
        let inside = y >= Self::REACH
            && x >= Self::REACH
            && y + Self::REACH < self.height
            && x + Self::REACH < self.width;
        if inside {
            let (pw, ph) = self.cfa.size();
            let phase = (y % ph) * pw + x % pw;
            for &(dy, dx, w) in &self.taps[phase][radius as usize - 1][usize::from(want)] {
                sum += w * value(y.wrapping_add_signed(dy), x.wrapping_add_signed(dx));
                weight += w;
            }
            return (weight > 0.0).then(|| sum / weight);
        }
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                let (yy, xx) = (y as isize + dy, x as isize + dx);
                if (dy, dx) == (0, 0) || yy < 0 || xx < 0 {
                    continue;
                }
                let (yy, xx) = (yy as usize, xx as usize);
                if yy >= self.height || xx >= self.width || self.cfa.at(yy, xx) != want {
                    continue;
                }
                let w = 1.0 / (dy * dy + dx * dx) as f32;
                sum += w * value(yy, xx);
                weight += w;
            }
        }
        (weight > 0.0).then(|| sum / weight)
    }

    /// The columns of row `y` to work out eight at a time under `taps`.
    fn eights(&self, y: usize, taps: &Option<Taps>) -> std::iter::StepBy<std::ops::Range<usize>> {
        let r = Self::REACH;
        let inside = taps.is_some() && y >= r && y + r < self.height && self.width >= 2 * r;
        let count = if inside { (self.width - 2 * r) / 8 } else { 0 };
        (r..r + count * 8).step_by(8)
    }

    /// Which of the eight pixels from (`y`, `x`) on are `colour`.
    fn own(&self, y: usize, x: usize, colour: u8) -> f32x8 {
        let own = |l| f32::from(u8::from(self.cfa.at(y, x + l) == colour));
        f32x8::from(std::array::from_fn::<f32, 8, _>(own)).simd_gt(f32x8::ZERO)
    }

    /// Row `y`'s green, then how far the plane is from it.
    fn green(&self, y: usize, plane: &Window, out: &mut [f32]) {
        let (green, apart) = out.split_at_mut(self.width);
        let own = plane.row(y);
        let sample = |y: usize, x: usize| plane.row(y)[x];
        let taps = &self.wide[y % self.cfa.size().1][1];
        let eights = self.eights(y, taps);
        let (from, to) = (Self::REACH, Self::REACH + 8 * eights.len());
        if let Some(taps) = taps
            && eights.len() > 0
        {
            let rows = std::array::from_fn(|k| plane.row(y + k - 2));
            let greens: Vec<f32x8> = (0..self.cfa.size().0).map(|x| self.own(y, x, 1)).collect();
            for x in eights {
                let mean = taps.mean(&rows, x);
                let v = greens[x % greens.len()].select(eight(own, x), mean);
                green[x..x + 8].copy_from_slice(&v.to_array());
            }
        }
        for x in (0..self.width).filter(|x| !(from..to).contains(x)) {
            green[x] = if self.cfa.at(y, x) == 1 {
                own[x]
            } else {
                self.mean(y, x, 1, 1, sample)
                    .or_else(|| self.mean(y, x, 2, 1, sample))
                    .unwrap_or(own[x])
            };
        }
        for ((d, v), g) in apart.iter_mut().zip(own).zip(green) {
            *d = v - *g;
        }
    }

    /// Row `y`'s red, then its green, then its blue.
    pub fn row(&self, y: usize, Lines([plane, green]): &mut Lines, out: &mut [f32]) {
        let (width, last) = (self.width, self.height - 1);
        for near in y.saturating_sub(3)..=(y + 3).min(last) {
            for row in near.saturating_sub(2)..=(near + 2).min(last) {
                plane.need(row, |out| (self.fill)(row, out));
            }
            green.need(near, |out| self.green(near, plane, out));
        }
        let (plane, green) = (&*plane, &*green);
        let (own, g) = (plane.row(y), &green.row(y)[..width]);
        let difference = |y: usize, x: usize| green.row(y)[width + x];
        for (c, out) in out.chunks_exact_mut(width).enumerate() {
            if c == 1 {
                out.copy_from_slice(g);
            } else {
                let colour = c as u8;
                let taps = &self.wide[y % self.cfa.size().1][c];
                let eights = self.eights(y, taps);
                let (from, to) = (Self::REACH, Self::REACH + 8 * eights.len());
                if let Some(taps) = taps
                    && eights.len() > 0
                {
                    let rows = std::array::from_fn(|k| &green.row(y + k - 2)[width..]);
                    let here: Vec<f32x8> = (0..self.cfa.size().0)
                        .map(|x| self.own(y, x, colour))
                        .collect();
                    for x in eights {
                        let v = eight(g, x) + taps.mean(&rows, x);
                        let v = here[x % here.len()].select(eight(own, x), v);
                        out[x..x + 8].copy_from_slice(&v.to_array());
                    }
                }
                for x in (0..width).filter(|x| !(from..to).contains(x)) {
                    out[x] = if self.cfa.at(y, x) == colour {
                        own[x]
                    } else {
                        g[x] + self
                            .mean(y, x, 2, colour, difference)
                            .or_else(|| self.mean(y, x, 3, colour, difference))
                            .unwrap_or(0.0)
                    };
                }
            }
            for v in out {
                *v = v.clamp(0.0, 1.0);
            }
        }
    }
}

// Which of Malvar's sums a channel takes, in `row`'s eight-wide loop.
const ROW: usize = 0;
const COL: usize = 1;
const CENTRE: usize = 2;
const GREEN: usize = 3;
const OPPOSITE: usize = 4;

/// Malvar's demosaic a row at a time, from the plane's rows as `fill` fills the columns asked
/// for of them.
pub struct Malvar<F> {
    fill: F,
    width: usize,
    height: usize,
    cfa: [u8; 4],
}

impl<F: Fn(usize, Range<usize>, &mut [f32])> Malvar<F> {
    pub fn new(width: usize, height: usize, cfa: [u8; 4], fill: F) -> Self {
        Malvar {
            fill,
            width,
            height,
            cfa,
        }
    }

    /// For any columns: [`Lines::reset`] says when others are next.
    pub fn lines(&self) -> Lines {
        Lines([Window::new(5, 0), Window::new(1, 0)])
    }

    /// The columns `xs` and two on either side of row `y - 2` of the plane, reflected where
    /// outside the image. Reflecting about the edge pixel keeps every padded pixel's filter
    /// colour that of its position.
    fn padded(&self, y: usize, xs: &Range<usize>, out: &mut [f32]) {
        // Both count from two before the first.
        let reflect = |i: usize, n: usize| -> usize {
            let (i, n) = (i as isize - 2, n as isize);
            let r = if i < 0 {
                -i
            } else if i >= n {
                2 * n - 2 - i
            } else {
                i
            };
            r.clamp(0, n - 1) as usize
        };
        let (from, to) = (xs.start.saturating_sub(2), (xs.end + 2).min(self.width));
        let inside = &mut out[from + 2 - xs.start..][..to - from];
        (self.fill)(reflect(y, self.height), from..to, inside);
        for i in [0, 1, xs.len() + 2, xs.len() + 3] {
            let x = xs.start + i;
            if x < 2 || x >= self.width + 2 {
                out[i] = out[reflect(x, self.width) + 2 - xs.start];
            }
        }
    }

    /// The red of row `y`'s columns `xs`, then their green, then their blue. `xs` starts at an
    /// even column.
    pub fn row(&self, y: usize, xs: Range<usize>, Lines([lines, _]): &mut Lines, out: &mut [f32]) {
        if lines.width != xs.len() + 4 {
            lines.reset(xs.len() + 4);
        }
        for near in y..y + 5 {
            lines.need(near, |out| self.padded(near, &xs, out));
        }
        let rows: [&[f32]; 5] = std::array::from_fn(|k| lines.row(y + k));
        let (width, cfa) = (xs.len(), self.cfa);
        let (red, rest) = out.split_at_mut(width);
        let (green, blue) = rest.split_at_mut(width);
        let done = width / 8 * 8;
        // Eight pixels at a time, every lane working both sites' sums as the loop below
        // does, then taking its own: a row's sites alternate by column, from an even one.
        let sources = [0, 1].map(|p| {
            let colour = cfa[(y & 1) * 2 + p];
            if colour == 1 {
                if cfa[(y & 1) * 2 + (1 - p)] == 0 {
                    [ROW, CENTRE, COL]
                } else {
                    [COL, CENTRE, ROW]
                }
            } else if colour == 0 {
                [CENTRE, GREEN, OPPOSITE]
            } else {
                [OPPOSITE, GREEN, CENTRE]
            }
        });
        let even =
            f32x8::from([0, 1, 2, 3, 4, 5, 6, 7].map(|l| if l % 2 == 0 { -1.0 } else { 1.0 }))
                .simd_lt(f32x8::ZERO);
        let outs = red
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(green.as_chunks_mut::<8>().0)
            .zip(blue.as_chunks_mut::<8>().0);
        for (chunk, ((r, g), b)) in outs.enumerate() {
            // Everything the eight read, one bounds check a row.
            let near = rows.map(|row| row[chunk * 8..].first_chunk::<12>().unwrap_or(&[0.0; 12]));
            let v = |dy: isize, dx: isize| eight(near[(dy + 2) as usize], (dx + 2) as usize);
            let s = f32x8::splat;
            let centre = v(0, 0);
            let cross_far = v(-2, 0) + v(2, 0) + v(0, -2) + v(0, 2);
            let diagonal = v(-1, -1) + v(-1, 1) + v(1, -1) + v(1, 1);
            // An eighth is exact: multiplying by it is dividing by 8.
            let along_row =
                (s(5.0) * centre + s(4.0) * (v(0, -1) + v(0, 1)) - (v(0, -2) + v(0, 2)) - diagonal
                    + s(0.5) * (v(-2, 0) + v(2, 0)))
                    * s(0.125);
            let along_col =
                (s(5.0) * centre + s(4.0) * (v(-1, 0) + v(1, 0)) - (v(-2, 0) + v(2, 0)) - diagonal
                    + s(0.5) * (v(0, -2) + v(0, 2)))
                    * s(0.125);
            let cross = v(-1, 0) + v(1, 0) + v(0, -1) + v(0, 1);
            let green = (s(4.0) * centre + s(2.0) * cross - cross_far) * s(0.125);
            let opposite = (s(6.0) * centre + s(2.0) * diagonal - s(1.5) * cross_far) * s(0.125);
            let sums = [along_row, along_col, centre, green, opposite];
            for (k, o) in [r, g, b].into_iter().enumerate() {
                let pick = even.select(sums[sources[0][k]], sums[sources[1][k]]);
                *o = crate::develop::color::clamp8(pick, 0.0, 1.0).to_array();
            }
        }
        for x in done..width {
            let v = |dy: isize, dx: isize| rows[(dy + 2) as usize][(x + 2).wrapping_add_signed(dx)];
            let centre = v(0, 0);
            let cross_far = v(-2, 0) + v(2, 0) + v(0, -2) + v(0, 2);
            let diagonal = v(-1, -1) + v(-1, 1) + v(1, -1) + v(1, 1);
            let colour = cfa[(y & 1) * 2 + (x & 1)];
            let rgb = if colour == 1 {
                // Green: the other two from the row's and the column's neighbours.
                let along_row =
                    (5.0 * centre + 4.0 * (v(0, -1) + v(0, 1)) - (v(0, -2) + v(0, 2)) - diagonal
                        + 0.5 * (v(-2, 0) + v(2, 0)))
                        / 8.0;
                let along_col =
                    (5.0 * centre + 4.0 * (v(-1, 0) + v(1, 0)) - (v(-2, 0) + v(2, 0)) - diagonal
                        + 0.5 * (v(0, -2) + v(0, 2)))
                        / 8.0;
                if cfa[(y & 1) * 2 + ((x + 1) & 1)] == 0 {
                    [along_row, centre, along_col]
                } else {
                    [along_col, centre, along_row]
                }
            } else {
                let cross = v(-1, 0) + v(1, 0) + v(0, -1) + v(0, 1);
                let green = (4.0 * centre + 2.0 * cross - cross_far) / 8.0;
                let opposite = (6.0 * centre + 2.0 * diagonal - 1.5 * cross_far) / 8.0;
                if colour == 0 {
                    [centre, green, opposite]
                } else {
                    [opposite, green, centre]
                }
            };
            [red[x], green[x], blue[x]] = rgb.map(|c| c.clamp(0.0, 1.0));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use proptest::prelude::*;
    use rstest::rstest;

    const PATTERNS: [[u8; 4]; 4] = [[0, 1, 1, 2], [2, 1, 1, 0], [1, 0, 2, 1], [1, 2, 0, 1]];

    /// Fujifilm's X-Trans pattern.
    const XTRANS: [u8; 36] = [
        1, 1, 0, 1, 1, 2, 1, 1, 2, 1, 1, 0, 2, 0, 1, 0, 2, 1, 1, 1, 2, 1, 1, 0, 1, 1, 0, 1, 1, 2,
        0, 2, 1, 2, 0, 1,
    ];

    #[gtest]
    fn patterns_wrap_and_refuse_what_is_not_a_filter() {
        let x = Cfa::new(6, 6, &XTRANS).unwrap();
        expect_that!(x.at(7, 8), eq(x.at(1, 2)));
        expect_that!(x.as_bayer(), none());
        expect_that!(Cfa::bayer([0, 1, 1, 2]).as_bayer(), some(eq([0, 1, 1, 2])));
        expect_that!(Cfa::new(6, 6, &XTRANS[..35]), none());
        expect_that!(Cfa::new(2, 2, &[0, 1, 3, 2]), none());
        expect_that!(Cfa::new(7, 1, &[1; 7]), none());
    }

    proptest! {
        #[test]
        fn a_flat_colour_survives_any_pattern(
            rgb in [0.05f32..0.95, 0.05f32..0.95, 0.05f32..0.95],
            bayer in any::<bool>(),
        ) {
            let cfa = if bayer { Cfa::bayer([1, 0, 2, 1]) } else { Cfa::new(6, 6, &XTRANS).unwrap() };
            let (w, h) = (13, 11);
            let plane: Vec<f32> = (0..w * h).map(|i| rgb[usize::from(cfa.at(i / w, i % w))]).collect();
            let out = by_difference(&plane, w, h, &cfa);
            for px in out.chunks(3) {
                for c in 0..3 {
                    prop_assert!((px[c] - rgb[c]).abs() < 1e-5);
                }
            }
        }
    }

    #[gtest]
    fn a_gradient_stays_a_gradient_under_x_trans() {
        // Grey ramping left to right: every channel follows it to within a step.
        let cfa = Cfa::new(6, 6, &XTRANS).unwrap();
        let (w, h) = (24, 12);
        let plane: Vec<f32> = (0..w * h).map(|i| (i % w) as f32 / w as f32).collect();
        let out = by_difference(&plane, w, h, &cfa);
        for y in 2..h - 2 {
            for x in 2..w - 2 {
                for c in 0..3 {
                    let v = out[(y * w + x) * 3 + c];
                    expect_that!((v - x as f32 / w as f32).abs(), lt(1.0 / w as f32));
                }
            }
        }
    }

    /// A flat colour mosaicked under `cfa`.
    fn mosaic(rgb: [f32; 3], width: usize, height: usize, cfa: [u8; 4]) -> Vec<f32> {
        (0..width * height)
            .map(|i| rgb[cfa[((i / width) & 1) * 2 + ((i % width) & 1)] as usize])
            .collect()
    }

    #[rstest]
    fn a_flat_colour_comes_back_everywhere(
        #[values(0, 1, 2, 3)] pattern: usize,
        #[values((8, 6), (1, 1), (2, 3), (5, 2))] size: (usize, usize),
    ) {
        let (width, height) = size;
        let rgb = [0.6, 0.3, 0.1];
        let cfa = PATTERNS[pattern];
        let out = malvar(&mosaic(rgb, width, height, cfa), width, height, cfa);
        assert_that!(out.len(), eq(width * height * 3));
        // The filters' weights sum to one, so a flat field is reproduced exactly; the
        // tiniest images reflect onto themselves and are only held in range.
        if width >= 3 && height >= 3 {
            for px in out.as_chunks::<3>().0 {
                assert_that!(
                    px,
                    elements_are![near(0.6, 1e-5), near(0.3, 1e-5), near(0.1, 1e-5)]
                );
            }
        }
    }

    #[gtest]
    fn sampled_values_pass_through() {
        let (width, height) = (6, 6);
        let cfa = PATTERNS[0];
        let plane: Vec<f32> = (0..width * height).map(|i| (i % 7) as f32 / 7.0).collect();
        let out = malvar(&plane, width, height, cfa);
        for (i, &v) in plane.iter().enumerate() {
            let colour = cfa[((i / width) & 1) * 2 + ((i % width) & 1)] as usize;
            expect_that!(out[i * 3 + colour], near(v, 1e-6));
        }
    }

    #[rstest]
    fn linear_ramps_are_reproduced_away_from_the_edges(#[values(0, 1, 2, 3)] pattern: usize) {
        // Each channel its own plane a + bx + cy, slopes distinct and non-zero in both
        // directions: Malvar's symmetric filters reproduce any plane exactly, so a tap
        // moved to the wrong side shows wherever the slope along it is non-zero.
        let planes = [
            (0.2, 0.011, 0.023),
            (0.3, 0.031, -0.013),
            (0.6, -0.017, 0.007),
        ];
        let (width, height) = (11, 9);
        let cfa = PATTERNS[pattern];
        let value = |c: usize, x: usize, y: usize| {
            let (a, b, d) = planes[c];
            a + b * x as f32 + d * y as f32
        };
        let plane: Vec<f32> = (0..width * height)
            .map(|i| {
                let (x, y) = (i % width, i / width);
                value(usize::from(cfa[(y & 1) * 2 + (x & 1)]), x, y)
            })
            .collect();
        let out = malvar(&plane, width, height, cfa);
        for y in 2..height - 2 {
            for x in 2..width - 2 {
                for c in 0..3 {
                    assert_that!(out[(y * width + x) * 3 + c], near(value(c, x, y), 1e-5));
                }
            }
        }
    }

    #[test]
    fn padding_reflects_about_the_edge_pixels() {
        // A 5x3 plane numbered row by row; two reflected pixels on every side.
        let plane: Vec<f32> = (0..15).map(|v| v as f32).collect();
        let m = Malvar::new(5, 3, PATTERNS[0], |y, xs: Range<usize>, row: &mut [f32]| {
            row.copy_from_slice(&plane[y * 5..][xs])
        });
        let row = |r: usize| {
            let mut out = vec![0.0; 9];
            m.padded(r, &(0..5), &mut out);
            out
        };
        assert_that!(row(2), eq(&[2.0, 1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0]));
        // Row -2 reflects to row 2, row -1 to row 1, and row 3 (past the bottom) to row 1.
        assert_that!(row(0)[2..7], eq(&plane[10..15]));
        assert_that!(row(1)[2..7], eq(&plane[5..10]));
        assert_that!(row(5)[2..7], eq(&plane[5..10]));
    }

    proptest! {
        #[test]
        fn output_stays_in_range(
            width in 1usize..30, height in 1usize..12, pattern in 0usize..4,
            seed in any::<u32>(), from in 0usize..30, count in 0usize..30,
        ) {
            let mut s = seed | 1;
            let plane: Vec<f32> = (0..width * height)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 17;
                    s ^= s << 5;
                    (s % 1001) as f32 / 1000.0
                })
                .collect();
            let out = malvar(&plane, width, height, PATTERNS[pattern]);
            prop_assert!(out.iter().all(|v| (0.0..=1.0).contains(v)));
            // Any columns alone are what they are among the rest.
            let from = from % width / 2 * 2;
            let to = from + 1 + count % (width - from);
            let m = Malvar::new(width, height, PATTERNS[pattern], |y, xs: Range<usize>, row: &mut [f32]| {
                row.copy_from_slice(&plane[y * width..][xs])
            });
            let (mut lines, mut part) = (m.lines(), vec![0.0; (to - from) * 3]);
            for y in 0..height {
                m.row(y, from..to, &mut lines, &mut part);
                for (i, v) in part.iter().enumerate() {
                    let (c, x) = (i / (to - from), from + i % (to - from));
                    prop_assert_eq!(*v, out[(y * width + x) * 3 + c]);
                }
            }
        }
    }
}
