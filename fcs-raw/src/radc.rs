// Ported from FlashRaw (<https://github.com/ybouane/flashraw>, crates/flashraw-codecs/src/kodak.rs
// at b589404090c992b051dc314d5cbe638a2c177187), under its MIT licence (it is MIT OR Apache-2.0).
// FlashRaw states no provenance for this coder; see the README.
// Modified for fcs-raw (2026): its error type, an owned output, and tests.
//
// MIT License
//
// Copyright (c) 2026 Yassine Bouanane and FlashRaw contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//! Kodak's RADC coder (compression 32867, the DC40 and DC50): rows four at a time, each band
//! three planes (a luma pass of two line pairs and two chroma passes) of prefix-coded
//! differences against a spatial predictor, runs and literals, scaled by a per-band
//! multiplier; the chroma sites then become colour differences and a tone curve maps all.

use crate::{Error, Result};

/// The 18 prefix codes as (length, symbol); each tree's entries tile the 256 eight-bit patterns.
const CODES: [&[(u8, i8)]; 18] = [
    &[
        (1, 1),
        (2, 3),
        (3, 4),
        (4, 2),
        (5, 7),
        (6, 5),
        (7, 6),
        (7, 8),
    ],
    &[
        (1, 0),
        (2, 1),
        (3, 3),
        (4, 4),
        (5, 2),
        (6, 7),
        (7, 6),
        (8, 5),
        (8, 8),
    ],
    &[
        (2, 1),
        (2, 3),
        (3, 0),
        (3, 2),
        (3, 4),
        (4, 6),
        (5, 5),
        (6, 7),
        (6, 8),
    ],
    &[
        (2, 0),
        (2, 1),
        (2, 3),
        (3, 2),
        (4, 4),
        (5, 6),
        (6, 7),
        (7, 5),
        (7, 8),
    ],
    &[
        (2, 1),
        (2, 4),
        (3, 0),
        (3, 2),
        (3, 3),
        (4, 7),
        (5, 5),
        (6, 6),
        (6, 8),
    ],
    &[
        (2, 3),
        (3, 1),
        (3, 2),
        (3, 4),
        (3, 5),
        (3, 6),
        (4, 7),
        (5, 0),
        (5, 8),
    ],
    &[
        (2, 3),
        (2, 6),
        (3, 0),
        (3, 1),
        (4, 4),
        (4, 5),
        (4, 7),
        (5, 2),
        (5, 8),
    ],
    &[
        (2, 4),
        (2, 7),
        (3, 3),
        (3, 6),
        (4, 1),
        (4, 2),
        (4, 5),
        (5, 0),
        (5, 8),
    ],
    &[
        (2, 6),
        (3, 1),
        (3, 3),
        (3, 5),
        (3, 7),
        (3, 8),
        (4, 0),
        (5, 2),
        (5, 4),
    ],
    &[
        (2, 0),
        (2, 1),
        (3, 2),
        (3, 3),
        (4, 4),
        (4, 5),
        (5, 6),
        (5, 7),
        (4, 8),
    ],
    &[(1, 0), (2, 2), (2, -2)],
    &[(1, -3), (1, 3)],
    &[(2, -17), (2, -5), (2, 5), (2, 17)],
    &[(2, -7), (2, 2), (2, 9), (2, 18)],
    &[(2, -18), (2, -9), (2, -2), (2, 7)],
    &[
        (2, -28),
        (2, 28),
        (3, -49),
        (3, -9),
        (3, 9),
        (4, 49),
        (5, -79),
        (5, 79),
    ],
    &[
        (2, -1),
        (2, 13),
        (2, 26),
        (3, 39),
        (4, -16),
        (5, 55),
        (6, -37),
        (6, 76),
    ],
    &[
        (2, -26),
        (2, -13),
        (2, 1),
        (3, -39),
        (4, 16),
        (5, -55),
        (6, -76),
        (6, 37),
    ],
];

/// Peek-8 lookup: entry = length << 8 | symbol (as u8).
static LUT: [[u16; 256]; 18] = {
    let mut lut = [[0u16; 256]; 18];
    let mut t = 0;
    while t < 18 {
        let mut at = 0usize;
        let mut k = 0;
        while k < CODES[t].len() {
            let (l, s) = CODES[t][k];
            let span = 1usize << (8 - l);
            let mut j = 0;
            while j < span {
                lut[t][at + j] = ((l as u16) << 8) | (s as u8 as u16);
                j += 1;
            }
            at += span;
            k += 1;
        }
        t += 1;
    }
    lut
};

/// Output tone curve for inputs 0..=4095, to 14 bits.
static CURVE: [u16; 4096] = {
    const PTS: [(u32, u32); 5] = [
        (0, 0),
        (1280, 1344),
        (2320, 3616),
        (3328, 8000),
        (4095, 16383),
    ];
    let mut t = [0u16; 4096];
    let mut seg = 0;
    while seg < 4 {
        let (x0, y0) = PTS[seg];
        let (x1, y1) = PTS[seg + 1];
        let mut c = x0;
        while c <= x1 {
            let v = (c - x0) as f32 / (x1 - x0) as f32 * (y1 - y0) as f32 + y0 as f32 + 0.5;
            t[c as usize] = v as u16;
            c += 1;
        }
        seg += 1;
    }
    t
};

/// The white of the curve's output.
pub(crate) const WHITE: f32 = 16383.0;

/// MSB-first bit reader with zero padding past the end; counts the bits it supplied.
struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    acc: u64,
    nb: u32,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Bits {
            data,
            pos: 0,
            acc: 0,
            nb: 0,
        }
    }

    fn fill(&mut self) {
        if self.nb < 16 {
            let mut w = 0u32;
            for i in 0..4 {
                w = (w << 8) | u32::from(self.data.get(self.pos + i).copied().unwrap_or(0));
            }
            self.acc = (self.acc << 32) | u64::from(w);
            self.nb += 32;
            self.pos += 4;
        }
    }

    fn bits(&mut self, n: u32) -> u32 {
        self.fill();
        self.nb -= n;
        ((self.acc >> self.nb) & ((1u64 << n) - 1)) as u32
    }

    fn sym(&mut self, tree: usize) -> i32 {
        self.fill();
        let b = ((self.acc >> (self.nb - 8)) & 0xFF) as usize;
        let e = LUT[tree][b];
        self.nb -= u32::from(e >> 8);
        i32::from(e as u8 as i8)
    }

    /// True when more than 64 bits beyond the end of the data have been supplied.
    fn overrun(&self) -> bool {
        let used = (self.pos as u64) * 8 - u64::from(self.nb);
        used > (self.data.len() as u64) * 8 + 64
    }
}

const COLS: usize = 386;
type Plane = [[i16; COLS]; 3];

fn pred<const LUMA: bool>(a: &Plane, y: usize, x: usize) -> i32 {
    if LUMA {
        (i32::from(a[y - 1][x + 1]) + 2 * i32::from(a[y - 1][x]) + i32::from(a[y][x + 1])) / 4
    } else {
        (i32::from(a[y - 1][x]) + i32::from(a[y][x + 1])) / 2
    }
}

/// Decode one pass of a plane: fills rows 1 and 2 of `a` over columns `0..h`.
fn pass<const LUMA: bool>(rd: &mut Bits, a: &mut Plane, h: usize, m: i32, lit_shift: u32) {
    const CELLS: [(usize, usize); 4] = [(1, 1), (1, 0), (2, 1), (2, 0)];
    let mut col = h as isize;
    let mut s = 1usize;
    while col > 0 {
        s = (rd.sym(s) as usize).min(8);
        match s {
            1..=7 => {
                if col < 2 {
                    break;
                }
                col -= 2;
                let q = col as usize;
                for (y, dx) in CELLS {
                    let x = q + dx;
                    let r = rd.sym(10 + s);
                    a[y][x] = (r * 16 + pred::<LUMA>(a, y, x)) as i16;
                }
            }
            8 => {
                if col < 2 {
                    break;
                }
                col -= 2;
                let q = col as usize;
                for (y, dx) in CELLS {
                    let v = rd.bits(8 - lit_shift);
                    let lit = ((v << lit_shift) | (1 << (lit_shift - 1))) as i32;
                    a[y][q + dx] = (lit * m) as i16;
                }
            }
            _ => loop {
                let n = if col > 2 { rd.sym(9) + 1 } else { 1 };
                let mut k = 0;
                while k < 8 && k < n && col > 0 {
                    if col < 2 {
                        col = 0;
                        break;
                    }
                    col -= 2;
                    let q = col as usize;
                    for (y, dx) in CELLS {
                        let x = q + dx;
                        a[y][x] = pred::<LUMA>(a, y, x) as i16;
                    }
                    if k & 1 == 1 {
                        let d = (rd.sym(10) * 16) as i16;
                        for (y, dx) in CELLS {
                            let c = &mut a[y][q + dx];
                            *c = c.wrapping_add(d);
                        }
                    }
                    k += 1;
                }
                if n != 9 {
                    break;
                }
            },
        }
    }
}

/// Scale the three working rows from multiplier `last` to `m`.
fn rescale(a: &mut Plane, h: usize, last: i32, m: i32) {
    let v = (((1i64 << 24) / i64::from(last) + 2047) >> 12) * i64::from(m);
    let s = if v > 65564 { 10 } else { 12 };
    let v = v << (12 - s);
    let add = (1i64 << (s - 1)) - 1;
    for row in a.iter_mut() {
        for e in &mut row[..=h] {
            let t = (i64::from(*e) * v + add).min(i64::from(i32::MAX));
            *e = (t >> s) as i16;
        }
    }
}

/// Write the two lines of a decoded pass into the mosaic. `rows[y]`/`offs[y]` give the mosaic
/// row and first column of line `y`; values are `A * 16 / m`, floored at zero.
fn emit(
    a: &Plane,
    h: usize,
    m: i32,
    out: &mut [u16],
    width: usize,
    rows: [usize; 2],
    offs: [usize; 2],
) {
    let recip = (1u64 << 40) / m as u64 + 1;
    for y in 0..2 {
        let row = &mut out[rows[y] * width..(rows[y] + 1) * width];
        for (d, &v) in row[offs[y]..].iter_mut().step_by(2).zip(&a[y + 1][..h]) {
            *d = if v < 0 {
                0
            } else {
                ((v as u64 * 16 * recip) >> 40) as u16
            };
        }
    }
}

/// Replace the chroma positions of rows `r0..r0+4` by their interpolation and apply the curve.
fn finish_band(out: &mut [u16], width: usize, r0: usize) {
    for y in r0..r0 + 4 {
        let row = &mut out[y * width..(y + 1) * width];
        for x in ((y + 1) & 1..width).step_by(2) {
            let a = if x > 0 { x - 1 } else { x + 1 };
            let b = if x + 1 < width { x + 1 } else { x - 1 };
            let v = (i32::from(row[x]) - 2048) * 2 + ((i32::from(row[a]) + i32::from(row[b])) >> 1);
            row[x] = v.max(0) as u16;
        }
        for v in row.iter_mut() {
            *v = CURVE[usize::from(*v).min(4095)];
        }
    }
}

/// `width` x `height` samples coded in `data` at `rate` compressed bits a pixel (2.43 codes
/// literals one bit wider).
pub(crate) fn decode(data: &[u8], width: usize, height: usize, rate: f64) -> Result<Vec<u16>> {
    if !(4..=768).contains(&width)
        || !width.is_multiple_of(2)
        || height > 512
        || !height.is_multiple_of(4)
    {
        return Err(Error::from("Kodak RADC has an unsupported size"));
    }
    let mut out = vec![0u16; width * height];
    let h = width / 2;
    let lit_shift = if (rate - 2.43).abs() < 0.005 { 2 } else { 3 };
    let mut rd = Bits::new(data);
    let mut planes: [Plane; 3] = [[[2048; COLS]; 3]; 3];
    let mut last = [16i32; 3];
    for r0 in (0..height).step_by(4) {
        let mut m = [0i32; 3];
        for v in &mut m {
            *v = rd.bits(6) as i32;
        }
        if m.contains(&0) {
            return Err(Error::from("Kodak RADC data is corrupt"));
        }
        for c in 0..3 {
            let a = &mut planes[c];
            rescale(a, h, last[c], m[c]);
            last[c] = m[c];
            let passes = if c == 0 { 2 } else { 1 };
            for r in 0..passes {
                a[1][h] = (m[c] << 7) as i16;
                a[2][h] = (m[c] << 7) as i16;
                if c == 0 {
                    pass::<true>(&mut rd, a, h, m[c], lit_shift);
                    emit(
                        a,
                        h,
                        m[c],
                        &mut out,
                        width,
                        [r0 + 2 * r, r0 + 2 * r + 1],
                        [0, 1],
                    );
                    for j in (1..=h).rev() {
                        a[0][j] = a[2][j - 1];
                    }
                } else {
                    pass::<false>(&mut rd, a, h, m[c], lit_shift);
                    let (rows, offs) = if c == 1 {
                        ([r0, r0 + 2], [1, 1])
                    } else {
                        ([r0 + 1, r0 + 3], [0, 0])
                    };
                    emit(a, h, m[c], &mut out, width, rows, offs);
                    let (top, rest) = a.split_at_mut(1);
                    top[0][..=h].copy_from_slice(&rest[1][..=h]);
                }
                if rd.overrun() {
                    return Err(Error::from("Kodak RADC data ends early"));
                }
            }
        }
        finish_band(&mut out, width, r0);
    }
    Ok(out)
}

/// A valid `width` x `height` stream at multiplier 1: all-zero bits decode as symbols
/// whatever the planes hold, and every pass of them reads the same number of bits.
#[cfg(test)]
pub(crate) fn flat_stream(width: usize, height: usize) -> Vec<u8> {
    let mut plane: Plane = [[2048; COLS]; 3];
    let zeros = vec![0u8; width * 8];
    let mut rd = Bits::new(&zeros);
    pass::<true>(&mut rd, &mut plane, width / 2, 1, 3);
    let per_pass = rd.pos * 8 - rd.nb as usize;
    let band = "000001".repeat(3) + &"0".repeat(4 * per_pass);
    let mut bits = band.repeat(height / 4);
    bits.push_str(&"0".repeat(64 + (8 - bits.len() % 8) % 8));
    (0..bits.len() / 8)
        .map(|i| u8::from_str_radix(&bits[i * 8..i * 8 + 8], 2).unwrap())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn every_tree_tiles_all_eight_bit_patterns() {
        for codes in CODES {
            let covered: usize = codes.iter().map(|&(l, _)| 1usize << (8 - l)).sum();
            expect_that!(covered, eq(256));
        }
    }

    #[gtest]
    fn the_curve_runs_from_black_to_white() {
        expect_that!(CURVE[0], eq(0));
        expect_that!(CURVE[1280], eq(1344));
        expect_that!(CURVE[4095], eq(WHITE as u16));
        expect_true!(CURVE.windows(2).all(|w| w[0] <= w[1]));
    }

    #[gtest]
    fn refuses_odd_sizes_zero_multipliers_and_cut_data() {
        expect_that!(decode(&[0xff; 64], 768, 510, 1.52), err(anything()));
        expect_that!(decode(&[0xff; 64], 770, 512, 1.52), err(anything()));
        // Six zero bits: a zero multiplier.
        expect_that!(decode(&[0; 64], 16, 4, 1.52), err(anything()));
        // Multipliers of 63 and then nothing: the passes run past the data.
        expect_that!(decode(&[0xff; 3], 768, 512, 1.52), err(anything()));
    }
}
