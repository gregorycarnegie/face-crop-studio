//! Olympus (and OM System) compressed ORF: an adaptive code over a predicted value.
//!
//! Format semantics from public descriptions, checked bit for bit against LibRaw's output;
//! no code is taken from another decoder.

mod lines;

use crate::bits::chains::{PIECE, one_pass};
use crate::bits::msb::Bits;
use crate::bits::rows::area;
use crate::camera::{self, Packing, four};
use crate::tiff::tags::*;
use crate::tiff::{Ifd, Tiff};
use crate::{Error, Result};
use lines::{Lengths, olympus_codes, olympus_line, olympus_lines};
use rayon::prelude::*;
use std::collections::VecDeque;
use wide::i32x8;

pub(crate) const OLYMPUS_CAMERA_SETTINGS: u16 = 0x2020;
pub(crate) const OLYMPUS_IMAGE_PROCESSING: u16 = 0x2040;
pub(crate) const OLYMPUS_PREVIEW_START: u16 = 0x101;
pub(crate) const OLYMPUS_PREVIEW_LENGTH: u16 = 0x102;
pub(crate) const OLYMPUS_BLACK_LEVEL2: u16 = 0x600;
pub(crate) const OLYMPUS_VALID_BITS: u16 = 0x611;
pub(crate) const OLYMPUS_BLACK_LEVEL: u16 = 0x1012;

/// What comes before the bit stream: seven bytes, or eight in the OM-1 Mark II's 14-bit
/// high-resolution files (its code is the same).
const PREAMBLES: [&[u8]; 2] = [&[0, 0, 0, 0, 1, 0, 0], &[0, 0, 0, 0, 0, 1, 0, 0]];

/// Rows whose differences are worked out while the ones before are summed.
const BAND: usize = 64;

/// The `w` x `h` samples of a compressed ORF strip.
pub(crate) fn decode(data: &[u8], w: usize, h: usize) -> Result<Vec<u16>> {
    let stream = PREAMBLES
        .iter()
        .find_map(|p| data.strip_prefix(*p))
        .ok_or_else(|| {
            Error::Unsupported("this Olympus RAW compression is not supported yet".into())
        })?;
    if area(w, h).ok_or_else(|| Error::TooLarge("Olympus RAW is too large".into()))? == 0 {
        return Ok(Vec::new());
    }
    if !one_pass()
        && stream.len() >= 2 * PIECE
        && let Some(samples) = on_every_core(stream, w, h)
    {
        return Ok(samples);
    }
    // One reader for all of it, which judges how much a stream may lack.
    let mut bits = Bits::new(stream);
    image(w, h, |first, lines| {
        olympus_lines(&mut bits, lines, w, first, lines.len() / w, h)
    })
    .ok_or_else(|| "Olympus RAW data ends early".into())
}

/// The samples of a whole stream, its codes read on every core; `None` for one cut short.
fn on_every_core(stream: &[u8], w: usize, h: usize) -> Option<Vec<u16>> {
    // No band of rows takes more bits, its codes being of 31 at most.
    let most = 31 * BAND * w;
    let mut window = Window::default();
    let mut chain = Chain {
        stream,
        at: 0,
        near: 0,
    };
    let first = window.blank(stream, 2 * most);
    window.add(
        first
            .into_par_iter()
            .map(|(k, p)| p.read(stream, k))
            .collect(),
    );
    let mut ahead = chain.rows(&window, w, BAND.min(h), Rows::default());
    let mut spare = Rows::default();
    image(w, h, |first, lines| {
        let Some(rows) = ahead.take() else {
            return false;
        };
        // The chain runs a band ahead of its differences, as they do of the samples, and
        // the pieces are read a band ahead of the chain.
        let next = BAND.min(h.saturating_sub(first + BAND));
        let begin = chain.at;
        let further = window.blank(stream, begin + 2 * most);
        let (next, further) = rayon::join(
            || chain.rows(&window, w, next, std::mem::take(&mut spare)),
            || {
                let differences = || {
                    let lines = lines.par_chunks_exact_mut(w).enumerate();
                    lines.for_each(|(y, line)| rows.differences(&window, y, line));
                };
                let further = || {
                    let further = further.into_par_iter();
                    further.map(|(k, p)| p.read(stream, k)).collect::<Vec<_>>()
                };
                rayon::join(differences, further).1
            },
        );
        window.add(further);
        window.drop_before(begin);
        spare = rows;
        ahead = next;
        true
    })
}

/// The samples from `read`, which puts the differences of the rows from the given one on in
/// its slice, a band at a time, or gives false if it cannot.
fn image(
    w: usize,
    h: usize,
    mut read: impl FnMut(usize, &mut Vec<i32>) -> bool + Send,
) -> Option<Vec<u16>> {
    let mut read = |first: usize, lines: &mut Vec<i32>| {
        lines.resize(w * BAND.min(h.saturating_sub(first)), 0);
        read(first, lines)
    };
    let (mut lines, mut next) = (Vec::new(), Vec::new());
    if !read(0, &mut lines) {
        return None;
    }
    let mut out = vec![0; w * h];
    let mut sums = Sums::new(w);
    // A band's prediction needs only rows above it: predict one while the next is read.
    for (b, out) in out.chunks_mut(w * BAND).enumerate() {
        let (read, ()) = rayon::join(
            || read((b + 1) * BAND, &mut next),
            || {
                let four = lines.chunks(4 * w).zip(out.chunks_mut(4 * w));
                four.for_each(|(lines, out)| sums.add(lines, out));
            },
        );
        if !read {
            return None;
        }
        std::mem::swap(&mut lines, &mut next);
    }
    Some(out)
}

/// Samples from their differences, four rows at a time. A sample is predicted from its colour's
/// left, upper and corner neighbours, two away, so the two columns of a pair and the two rows
/// of one are four sums that do not wait for each other; the next two rows, a pair of
/// columns behind, make eight.
struct Sums {
    /// The image's columns, and those rounded up to pairs.
    columns: usize,
    width: usize,
    /// The two rows above, not yet cut to 16 bits; zeros, which predict nothing, above the
    /// image.
    above: Vec<i32>,
    /// The differences and the samples of the four rows, one after another.
    lines: Vec<i32>,
    out: Vec<u16>,
}

impl Sums {
    fn new(w: usize) -> Self {
        let width = w.next_multiple_of(2);
        Sums {
            columns: w,
            width,
            above: vec![0; 2 * width],
            lines: vec![0; 4 * width],
            out: vec![0; 4 * width],
        }
    }

    /// The samples `out` of up to four rows from their differences `lines`.
    fn add(&mut self, lines: &[i32], out: &mut [u16]) {
        let w = self.width;
        // Rows past the image's last keep what they had: nothing comes after them.
        let narrow = self.columns;
        for (to, from) in self
            .lines
            .chunks_exact_mut(w)
            .zip(lines.chunks_exact(narrow))
        {
            to[..narrow].copy_from_slice(from);
        }
        let mut rows = self.lines.chunks_exact(w).map(|row| row.as_chunks::<2>().0);
        let [Some(a), Some(b), Some(c), Some(d)] = [(); 4].map(|()| rows.next()) else {
            return;
        };
        let mut rows = self
            .out
            .chunks_exact_mut(w)
            .map(|row| row.as_chunks_mut::<2>().0);
        let [Some(oa), Some(ob), Some(oc), Some(od)] = [(); 4].map(|()| rows.next()) else {
            return;
        };
        let (above_a, above_b) = self.above.split_at_mut(w);
        let (above_a, above_b) = (
            above_a.as_chunks_mut::<2>().0,
            above_b.as_chunks_mut::<2>().0,
        );
        let pairs = w / 2;
        let none = [0; 2];
        // With no neighbour to the left, equal ones there leave the upper: zeros do.
        let (mut left, mut corner) = (i32x8::ZERO, i32x8::ZERO);
        let mut last = [0i32; 8];
        for t in 0..=pairs {
            let at = |row: &[[i32; 2]]| row.get(t).copied().unwrap_or(none);
            let behind = |row: &[[i32; 2]]| {
                t.checked_sub(1)
                    .and_then(|t| row.get(t))
                    .copied()
                    .unwrap_or(none)
            };
            let four = |p: [[i32; 2]; 4]| {
                let [[a, b], [c, d], [e, f], [g, h]] = p;
                i32x8::from_array([a, b, c, d, e, f, g, h])
            };
            let [p, q, r, s, ..] = last;
            let up = four([at(above_a), at(above_b), [p, q], [r, s]]);
            let v = predicted(left, up, corner) + four([at(a), at(b), behind(c), behind(d)]);
            last = v.to_array();
            let cut = v.max(i32x8::ZERO).min(i32x8::splat(0xffff)).to_array();
            let cut = |k: usize| [cut[k] as u16, cut[k + 1] as u16];
            if t < pairs {
                oa[t] = cut(0);
                ob[t] = cut(2);
            }
            (left, corner) = (v, up);
            if t > 0 {
                let [.., e, f, g, h] = last;
                oc[t - 1] = cut(4);
                od[t - 1] = cut(6);
                above_a[t - 1] = [e, f];
                above_b[t - 1] = [g, h];
            } else {
                // The later rows have not begun.
                let begun = i32x8::from_array([-1, -1, -1, -1, 0, 0, 0, 0]);
                (left, corner) = (left & begun, corner & begun);
            }
        }
        for (to, from) in out.chunks_exact_mut(narrow).zip(self.out.chunks_exact(w)) {
            to.copy_from_slice(&from[..narrow]);
        }
    }
}

/// The prediction from the left, upper and corner neighbours: across the two when the corner
/// lies between them (their gradient if either is far from it), else the one further from it.
#[inline(always)]
fn predicted(left: i32x8, up: i32x8, corner: i32x8) -> i32x8 {
    let far = i32x8::splat(32);
    let (dl, du) = ((left - corner).abs(), (up - corner).abs());
    let between =
        (corner.simd_gt(left) & up.simd_gt(corner)) | (corner.simd_gt(up) & left.simd_gt(corner));
    let steep = dl.simd_gt(far) | du.simd_gt(far);
    let sum = left + up;
    let across = steep.select(sum - corner, sum >> 1);
    between.select(across, dl.simd_gt(du).select(left, up))
}

/// The bits of a piece read apart.
const PIECE_BITS: usize = 8 * PIECE;

/// Codes between a piece's marks. As many are read before looking whether they are in step
/// with a piece's, then twice as many, and so on: looking costs about as much as reading.
const MARK: usize = 64;

/// The codes of a piece of the stream, read from its first bit as if a row began there and
/// never ended. How long a code is depends only on the few before it in its row, so a reader
/// that begins anywhere falls into step with the true one sooner or later; at every row's end,
/// where the true one begins anew, it does so again.
#[derive(Default)]
struct Piece {
    units: Vec<u32>,
    /// Where each [`MARK`]th code begins and where the last ends, in the stream's bits.
    marks: Vec<usize>,
    end: usize,
}

impl Piece {
    /// Piece `k` of `stream`, in the memory of this one.
    fn read(self, stream: &[u8], k: usize) -> Piece {
        let bytes = &stream[k * PIECE..];
        let stop = 8 * PIECE.min(bytes.len()) as u32;
        let (mut units, mut marks) = (self.units, self.marks);
        units.clear();
        marks.clear();
        let (mut bits, mut state, mut at) = (Bits::new(bytes), ROW, 0);
        while at < stop {
            marks.push(k * PIECE_BITS + at as usize);
            let took;
            (bits, state, took) = olympus_codes(bits, state, stop - at, MARK, &mut units);
            at += took;
        }
        let end = k * PIECE_BITS + at as usize;
        Piece { units, marks, end }
    }

    /// Where code `i`, or the end of the last, is.
    fn at(&self, i: usize) -> usize {
        if i >= self.units.len() {
            return self.end;
        }
        let past = &self.units[i / MARK * MARK..i];
        self.marks[i / MARK] + past.iter().map(|u| (u & 31) as usize).sum::<usize>()
    }

    /// The first code from `i` on, itself before bit `at`, that is not.
    fn seek(&self, i: usize, at: usize) -> (usize, usize) {
        let marks = &self.marks[(i / MARK).min(self.marks.len())..];
        let mark = i / MARK + marks.iter().take_while(|&&mark| mark <= at).count();
        let mut i = mark.saturating_sub(1) * MARK;
        let mut near = self.at(i);
        while near < at && i < self.units.len() {
            near += (self.units[i] & 31) as usize;
            i += 1;
        }
        (i, near)
    }

    /// What the lengths of the codes from `i` on depend on: `None` near the start.
    fn state(&self, i: usize) -> Option<Lengths> {
        let past = self.units.get(i.checked_sub(6)?..i)?;
        let small = |c: usize| {
            let few = (0..3).rev().take_while(|&k| past[c + 2 * k] >> 8 <= 16);
            few.count() as i32
        };
        Some(Lengths {
            magnitude: past[4] >> 8,
            small: small(0),
            other: past[5] >> 8,
            other_small: small(1),
        })
    }
}

/// Before a row's first code.
const ROW: Lengths = Lengths {
    magnitude: 0,
    small: 0,
    other: 0,
    other_small: 0,
};

/// The pieces in use, from the `first`, and the memory of those that were.
#[derive(Default)]
struct Window {
    first: usize,
    pieces: VecDeque<Piece>,
    spare: Vec<Piece>,
}

impl Window {
    fn piece(&self, k: usize) -> &Piece {
        &self.pieces[k - self.first]
    }

    /// The pieces still to be read up to that of bit `to`, or the stream's last.
    fn blank(&mut self, stream: &[u8], to: usize) -> Vec<(usize, Piece)> {
        let to = (to / PIECE_BITS + 1).min(stream.len().div_ceil(PIECE));
        (self.first + self.pieces.len()..to)
            .map(|k| (k, self.spare.pop().unwrap_or_default()))
            .collect()
    }

    /// Those of [`Window::blank`], read.
    fn add(&mut self, pieces: Vec<Piece>) {
        self.pieces.extend(pieces);
    }

    /// Give up the pieces before that of bit `at`.
    fn drop_before(&mut self, at: usize) {
        while self.first < at / PIECE_BITS
            && let Some(piece) = self.pieces.pop_front()
        {
            self.spare.push(piece);
            self.first += 1;
        }
    }
}

/// The true chain of codes through the pieces.
struct Chain<'a> {
    stream: &'a [u8],
    /// The bit it is at.
    at: usize,
    /// Where to look for it in its piece.
    near: usize,
}

/// Where the codes of some rows are: runs of them, and how many of the runs come before the
/// end of each row.
#[derive(Default)]
struct Rows {
    /// The codes read one by one, between a row's start and where a piece is in step.
    singles: Vec<u32>,
    runs: Vec<Run>,
    ends: Vec<usize>,
}

/// `count` codes from `from` on, of a piece or (`None`) of those read one by one.
struct Run {
    piece: Option<usize>,
    from: usize,
    count: usize,
}

impl Chain<'_> {
    /// The next `count` rows, in the memory of `rows`; `None` if the stream ends before them.
    fn rows(&mut self, window: &Window, w: usize, count: usize, mut rows: Rows) -> Option<Rows> {
        let end = 8 * self.stream.len();
        rows.singles.clear();
        rows.runs.clear();
        rows.ends.clear();
        for _ in 0..count {
            let (mut x, mut state) = (0, ROW);
            let mut reader = None;
            let mut blind = 0;
            while x < w {
                if self.at >= end {
                    return None;
                }
                let k = self.at / PIECE_BITS;
                let piece = window.piece(k);
                let (i, near) = piece.seek(self.near, self.at);
                self.near = i;
                if near == self.at && i < piece.units.len() && piece.state(i) == Some(state) {
                    let count = (w - x).min(piece.units.len() - i);
                    rows.runs.push(Run {
                        piece: Some(k),
                        from: i,
                        count,
                    });
                    x += count;
                    self.near = i + count;
                    self.at = piece.at(self.near);
                    state = piece.state(self.near)?;
                    reader = None;
                    blind = 0;
                } else {
                    let bits = reader.take().unwrap_or_else(|| {
                        let mut bits = Bits::new(&self.stream[self.at / 8..]);
                        bits.take((self.at % 8) as u32);
                        bits
                    });
                    let from = rows.singles.len();
                    blind += MARK;
                    let count = blind.min(w - x).min(1 << 16);
                    let stop = 32 * count as u32;
                    let (bits, after, took) =
                        olympus_codes(bits, state, stop, count, &mut rows.singles);
                    rows.runs.push(Run {
                        piece: None,
                        from,
                        count,
                    });
                    x += count;
                    self.at += took as usize;
                    state = after;
                    reader = Some(bits);
                }
                if self.at / PIECE_BITS != k {
                    self.near = 0;
                }
            }
            if self.at > end {
                return None;
            }
            rows.ends.push(rows.runs.len());
        }
        Some(rows)
    }
}

impl Rows {
    /// The differences of row `y`.
    fn differences(&self, window: &Window, y: usize, line: &mut [i32]) {
        let first = y.checked_sub(1).map_or(0, |y| self.ends[y]);
        let (mut x, mut averages) = (0, [0; 2]);
        for run in &self.runs[first..self.ends[y]] {
            let units = run.piece.map_or(&self.singles, |k| &window.piece(k).units);
            olympus_line(&units[run.from..][..run.count], line, x, &mut averages);
            x += run.count;
        }
    }
}

/// The `w` x `h` 12-bit samples of an older Olympus raw (C5050Z, SP-series) stored as two
/// fields: the even rows, then from the next 2048-byte boundary the odd rows.
pub(crate) fn fields(data: &[u8], w: usize, h: usize) -> Result<Vec<u16>> {
    let row = w * 3 / 2;
    let even = h.div_ceil(2);
    let second = (even * row).next_multiple_of(2048);
    let unpack =
        |bytes: &[u8], rows| camera::unpack_as(bytes, w, rows, 12, Packing::Msb, row, "Olympus");
    let first = unpack(data, even)?;
    let odd = unpack(
        data.get(second..).ok_or("Olympus RAW data ends early")?,
        h / 2,
    )?;
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        let (field, at) = if y % 2 == 0 {
            (&first, y / 2)
        } else {
            (&odd, y / 2)
        };
        out.extend_from_slice(&field[at * w..(at + 1) * w]);
    }
    Ok(out)
}

/// Olympus's maker note: "OLYMPUS\0" or "OM SYSTEM\0", a byte order, then a directory
/// whose offsets count from the note's start; or the older "OLYMP\0", from the file's.
pub(crate) fn note_of<'a>(tiff: &Tiff<'a>, ifd0: &Ifd) -> Option<(Tiff<'a>, Ifd)> {
    let exif = tiff.ifd(tiff.uint(ifd0, EXIF_IFD).ok()? as usize).ok()?;
    let (at, note) = tiff.bytes_at(&exif, MAKER_NOTE).ok()??;
    let (bytes, little, first_ifd) = if note.starts_with(b"OLYMPUS\0") {
        (note, note.get(8..10)? == b"II", 12)
    } else if note.starts_with(b"OM SYSTEM\0") {
        (note, note.get(12..14)? == b"II", 16)
    } else if note.starts_with(b"OLYMP\0") {
        (tiff.bytes, tiff.little, at + 8)
    } else {
        return None;
    };
    let inner = Tiff {
        bytes,
        little,
        first_ifd,
    };
    let ifd = inner.ifd(first_ifd).ok()?;
    Some((inner, ifd))
}

/// One of the Olympus note's directories: at an offset, or written in place (older notes).
pub(crate) fn sub_directory(note: &Tiff, ifd: &Ifd, tag: u16) -> Option<Ifd> {
    let at = match ifd.find(tag)?.kind {
        7 => note.bytes_at(ifd, tag).ok()??.0,
        _ => note.uint(ifd, tag).ok()? as usize,
    };
    note.ifd(at).ok()
}

/// Olympus's black per filter colour: ImageProcessing's, at 12 bits whatever the samples'
/// depth (its valid bits say), else the older note's own, as the samples hold it.
/// shortcut: taken in red, green, green, blue order as an RGGB filter has them, which every
/// ORF here is; map by colour if one is not.
pub(crate) fn black(tiff: &Tiff, ifd0: &Ifd) -> Option<[f32; 4]> {
    let (note, ifd) = note_of(tiff, ifd0)?;
    if let Some(p) = sub_directory(&note, &ifd, OLYMPUS_IMAGE_PROCESSING)
        && let Some(black) = note
            .get(&p, OLYMPUS_BLACK_LEVEL2)
            .ok()
            .flatten()
            .and_then(four)
    {
        let bits = note.uint_or(&p, OLYMPUS_VALID_BITS, 12).unwrap_or(12);
        return Some(black.map(|v| v * (bits as f32 - 12.0).exp2()));
    }
    four(note.get(&ifd, OLYMPUS_BLACK_LEVEL).ok()??)
}

/// Olympus's preview JPEG, which CameraSettings places.
pub(crate) fn preview<'a>(tiff: &Tiff<'a>, ifd0: &Ifd) -> Option<&'a [u8]> {
    let (note, ifd) = note_of(tiff, ifd0)?;
    let settings = sub_directory(&note, &ifd, OLYMPUS_CAMERA_SETTINGS)?;
    let at = note.uint(&settings, OLYMPUS_PREVIEW_START).ok()? as usize;
    let len = note.uint(&settings, OLYMPUS_PREVIEW_LENGTH).ok()? as usize;
    note.bytes
        .get(at..at.checked_add(len)?)
        .filter(|j| j.starts_with(&[0xFF, 0xD8]))
}

#[cfg(test)]
pub(crate) mod tests {
    /// A 64x`h` stream for the fuzzer's seeds, its samples rising by `step` along a row.
    pub(crate) fn fuzz_strip(h: usize, step: i32) -> Vec<u8> {
        let samples: Vec<i32> = (0..64 * h as i32).map(|i| 500 + i * step % 192).collect();
        encode(&samples, 64, h, PREAMBLES[0])
    }

    use super::*;
    use googletest::prelude::*;
    use lines::Carry;
    use proptest::prelude::*;

    /// The prediction for a sample from its same-colour neighbours (two away), a branch at a
    /// time.
    fn predict(left: Option<i32>, up: Option<i32>, corner: Option<i32>) -> i32 {
        let (w, n, nw) = match (left, up, corner) {
            (Some(w), Some(n), Some(nw)) => (w, n, nw),
            (one, other, _) => return one.or(other).unwrap_or(0),
        };
        let (dw, dn) = ((w - nw).abs(), (n - nw).abs());
        if (w < nw && nw < n) || (n < nw && nw < w) {
            if dw > 32 || dn > 32 {
                w + n - nw
            } else {
                (w + n) >> 1
            }
        } else if dw > dn {
            w
        } else {
            n
        }
    }

    #[gtest]
    fn the_low_bit_count_is_the_fewest_that_hold_the_last_magnitude() {
        for magnitude in 0..=0x1ffff {
            for small in [0, 2, 3, 9] {
                let wide = if small < 3 { 2 } else { 0 };
                let mut want = 2 + wide;
                while want < 16 && (magnitude & 0xffff) as u32 >> (want + wide) != 0 {
                    want += 1;
                }
                let c = Carry {
                    magnitude,
                    average: 0,
                    small,
                };
                assert_eq!(c.bits(), want, "magnitude {magnitude} small {small}");
            }
        }
    }

    /// MSB-first bit writer.
    #[derive(Default)]
    struct Writer {
        bytes: Vec<u8>,
        acc: u64,
        n: u32,
    }

    impl Writer {
        fn put(&mut self, v: u32, n: u32) {
            for i in (0..n).rev() {
                self.acc = self.acc << 1 | u64::from(v >> i & 1);
                self.n += 1;
                if self.n == 8 {
                    self.bytes.push(self.acc as u8);
                    (self.acc, self.n) = (0, 0);
                }
            }
        }

        fn finish(mut self) -> Vec<u8> {
            self.put(0, (8 - self.n) % 8);
            self.bytes.extend([0; 8]);
            self.bytes
        }
    }

    /// The inverse of [`decode`], for samples the code can hold, after `preamble`.
    fn encode(samples: &[i32], w: usize, h: usize, preamble: &[u8]) -> Vec<u8> {
        let mut out = Writer::default();
        out.bytes.extend(preamble);
        for y in 0..h {
            let mut carry = [Carry::new(); 2];
            for x in 0..w {
                let c = &mut carry[x & 1];
                let n = c.bits();
                let at = |dy: usize, dx: usize| -> Option<i32> {
                    Some(samples[(y.checked_sub(dy)?) * w + x.checked_sub(dx)?])
                };
                let residual = samples[y * w + x] - predict(at(0, 2), at(2, 0), at(2, 2));
                let (diff, low) = (residual >> 2, residual & 3);
                let signed = diff - c.average;
                let negative = signed < 0;
                let magnitude = if negative { !signed } else { signed };
                let high = (magnitude >> n) as u32;
                out.put(u32::from(negative), 1);
                out.put(low as u32, 2);
                if high < 12 {
                    out.put(1, high + 1);
                } else {
                    out.put(0, 12);
                    out.put(high << 1, 16 - n);
                }
                out.put(magnitude as u32 & ((1 << n) - 1), n);
                assert_eq!(c.update(magnitude, negative), diff);
            }
        }
        out.finish()
    }

    #[gtest]
    fn predicts_from_the_flatter_neighbour_or_the_gradient() {
        expect_that!(predict(None, None, None), eq(0));
        expect_that!(predict(Some(7), None, None), eq(7));
        expect_that!(predict(None, Some(9), None), eq(9));
        // The corner between the two: average when close, the gradient when far.
        expect_that!(predict(Some(10), Some(30), Some(20)), eq(20));
        expect_that!(predict(Some(10), Some(130), Some(50)), eq(90));
        expect_that!(predict(Some(10), Some(130), Some(100)), eq(40));
        // Otherwise the neighbour further from the corner.
        expect_that!(predict(Some(50), Some(30), Some(20)), eq(50));
        expect_that!(predict(Some(25), Some(90), Some(20)), eq(90));
    }

    #[gtest]
    fn refuses_a_strip_shorter_than_its_header() {
        expect_that!(decode(&[0; 3], 4, 4), err(anything()));
    }

    #[gtest]
    fn interleaves_the_two_fields() {
        // Four 2-sample rows: even rows 0x111 0x222 and 0x333 0x444, odd rows 0x555 0x666.
        let mut data = vec![0x11, 0x12, 0x22, 0x33, 0x34, 0x44];
        data.resize(2048, 0);
        data.extend([0x55, 0x56, 0x66, 0x55, 0x56, 0x66]);
        let got = fields(&data, 2, 4).unwrap();
        expect_that!(
            got,
            eq(&[0x111, 0x222, 0x555, 0x666, 0x333, 0x444, 0x555, 0x666])
        );
        expect_that!(fields(&data[..2048], 2, 4), err(anything()));
    }

    #[gtest]
    fn refuses_another_preamble() {
        let mut bytes = encode(&[5; 16], 4, 4, PREAMBLES[0]);
        bytes[5] = 1;
        expect_that!(decode(&bytes, 4, 4), err(anything()));
    }

    #[rstest::rstest]
    // Rows that cross pieces, and more pieces than are kept at once.
    #[case::wide(3001, 130)]
    #[case::tall(3001, 900)]
    fn a_stream_read_in_pieces_is_the_one_read_through(#[case] w: usize, #[case] h: usize) {
        // Noise, a flat patch and a step.
        let mut seed = 1u32;
        let samples: Vec<i32> = (0..w * h)
            .map(|i| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (seed >> 24) as i32;
                match (i % w, i / w) {
                    (500..900, _) => 600,
                    (2000.., 40..130) => 9000 + 9 * noise,
                    _ => 500 + noise,
                }
            })
            .collect();
        let bytes = encode(&samples, w, h, PREAMBLES[0]);
        let stream = &bytes[PREAMBLES[0].len()..];
        let mut window = Window::default();
        let all = window.blank(stream, 8 * stream.len());
        window.add(all.into_iter().map(|(k, p)| p.read(stream, k)).collect());
        let chain = |stream| Chain {
            stream,
            at: 0,
            near: 0,
        };
        let rows = chain(stream).rows(&window, w, h, Rows::default()).unwrap();
        // Much of it is read in pieces, or this would test the other reader.
        assert!(rows.singles.len() < w * h * 3 / 4, "{}", rows.singles.len());
        let mut line = vec![0; w];
        let mut whole = vec![0; w * h];
        assert!(olympus_lines(
            &mut Bits::new(stream),
            &mut whole,
            w,
            0,
            h,
            h
        ));
        for (y, want) in whole.chunks_exact(w).enumerate() {
            rows.differences(&window, y, &mut line);
            assert_eq!(line, want, "row {y}");
        }
        let want: Vec<u16> = samples.iter().map(|&v| v as u16).collect();
        assert_eq!(on_every_core(stream, w, h).unwrap(), want);
        // Cut short, it is left to the reader that judges how much is missing.
        let cut = &stream[..stream.len() * 3 / 4];
        assert!(on_every_core(cut, w, h).is_none());
    }

    #[gtest]
    fn refuses_a_stream_that_ends_early() {
        let samples: Vec<i32> = (0..64 * 16).map(|i| i * 37 % 4001).collect();
        let bytes = encode(&samples, 64, 16, PREAMBLES[0]);
        expect_that!(decode(&bytes[..bytes.len() / 4], 64, 16), err(anything()));
    }

    proptest! {
        #[test]
        fn round_trips(
            (w, h, samples) in (2usize..24, 2usize..12).prop_flat_map(|(w, h)| {
                (Just(w), Just(h), proptest::collection::vec(0i32..16384, w * h))
            }),
            preamble in 0usize..2,
        ) {
            let bytes = encode(&samples, w, h, PREAMBLES[preamble]);
            let want: Vec<u16> = samples.iter().map(|&v| v as u16).collect();
            prop_assert_eq!(decode(&bytes, w, h).unwrap(), want);
        }
    }
}
