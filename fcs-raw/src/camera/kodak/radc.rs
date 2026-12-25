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

use crate::camera::kodak::radc_lines::{self, Fault};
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

/// `width` x `height` samples coded in `data` at `rate` compressed bits a pixel (2.43 codes
/// literals one bit wider).
pub(crate) fn decode(data: &[u8], width: usize, height: usize, rate: f64) -> Result<Vec<u16>> {
    let wide = (rate - 2.43).abs() < 0.005;
    radc_lines::samples(data, width, height, wide, &LUT, &CURVE).map_err(|f| {
        Error::from(match f {
            Fault::Size => return Error::Unsupported("Kodak RADC has an unsupported size".into()),
            Fault::Corrupt => "Kodak RADC data is corrupt",
            Fault::Short => "Kodak RADC data ends early",
        })
    })
}

#[cfg(test)]
pub(crate) fn flat_stream(width: usize, height: usize) -> Vec<u8> {
    let mut plane = vec![2048; radc_lines::PLANE];
    let zeros = vec![0u8; width * 8];
    let mut rd = radc_lines::Bits::new(&zeros);
    radc_lines::pass(&mut rd, &LUT, &mut plane, 0, width / 2, 1, 3, true);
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
