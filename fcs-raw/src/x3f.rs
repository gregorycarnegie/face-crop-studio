// Ported from the Kalpanika X3F tools, under their BSD-style licence:
//
// Copyright (c) 2015,
//   Roland Karlsson (roland@proxel.se)
//   Erik Karlsson (erik.r.karlsson@gmail.com)
//   Mark Roden (mmroden@gmail.com) - [anisotropic filtering parts]
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without modification, are
// permitted provided that the following conditions are met:
//     * Redistributions of source code must retain the above copyright notice, this list of
//       conditions and the following disclaimer.
//     * Redistributions in binary form must reproduce the above copyright notice, this list
//       of conditions and the following disclaimer in the documentation and/or other
//       materials provided with the distribution.
//     * Neither the name of the organization nor the names of its contributors may be used
//       to endorse or promote products derived from this software without specific prior
//       written permission.
//
// THIS SOFTWARE IS PROVIDED BY COPYRIGHT HOLDERS ''AS IS'' AND ANY EXPRESS OR IMPLIED
// WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND
// FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL COPYRIGHT HOLDERS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
// LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR
// OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

//! Sigma's X3F: Foveon sensors, three stacked layers a pixel rather than a colour filter.
//!
//! Ported from the Kalpanika X3F tools (<https://github.com/Kalpanika/x3f>, `x3f_io.c`,
//! `x3f_meta.c`, `x3f_image.c`, `x3f_process.c`), BSD-style licence above. The layers are
//! Huffman-coded differences (SD9 to SD14) or the TRUE engine's (DP1 onwards; Quattro's
//! two lower layers at half size). The CAMF block, obfuscated three ways, holds the areas,
//! the dark shields black is measured on, the saturation level and the colour calibration.
//! Not ported: bad-pixel interpolation, denoising and the spatial (vignetting) gain.

use crate::camera::{self, Image};
use crate::color::{self, Matrix};
use crate::dng::{Black, DEFAULT_TONE_CURVE};
use crate::{Raw, Result};

const MAGIC: &[u8] = b"FOVb";
const IMAGE: &[u8] = b"SECi";
const CAMF: &[u8] = b"SECc";
/// Identifier, version, then five words of image or CAMF header.
const SECTION_HEADER: usize = 28;
const HUFFMAN_X530: u32 = 0x0003_0005;
const HUFFMAN_10BIT: u32 = 0x0003_0006;
const TRUE: u32 = 0x0003_001e;
const MERRILL: u32 = 0x0001_001e;
const QUATTRO: u32 = 0x0001_0023;
const SD_QUATTRO: u32 = 0x0001_0025;
const SD_QUATTRO_H: u32 = 0x0001_0027;
const JPEG_THUMB: u32 = 0x0002_0012;
/// In the order the tools look for them.
const RAW_TYPES: [u32; 7] = [
    HUFFMAN_X530,
    HUFFMAN_10BIT,
    TRUE,
    MERRILL,
    QUATTRO,
    SD_QUATTRO,
    SD_QUATTRO_H,
];
/// The sd Quattro H, whose DarkShieldBottom is wrong.
const CAMERA_ID_SDQH: u32 = 41;
/// The header's white balance name, version 2.1 to 3.x.
const WHITE_BALANCE: usize = 40;
/// Caps what a CAMF block may claim to decode to.
const CAMF_LIMIT: usize = 64 << 20;

pub(crate) fn is_x3f(bytes: &[u8]) -> bool {
    bytes.starts_with(MAGIC)
}

fn le16(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(at..at + 2)?.try_into().ok()?))
}

fn le32(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

/// A NUL-terminated string at `at`.
fn c_str(b: &[u8], at: usize) -> Option<&str> {
    let s = b.get(at..)?;
    std::str::from_utf8(&s[..s.iter().position(|&c| c == 0)?]).ok()
}

/// The sections the directory at the file's end lists: each one's bytes, header included.
fn sections(bytes: &[u8]) -> Result<Vec<&[u8]>> {
    let bad = || "X3F directory is damaged";
    let dir = le32(bytes, bytes.len().saturating_sub(4)).ok_or_else(bad)? as usize;
    if bytes.get(dir..dir + 4) != Some(b"SECd") {
        return Err(bad().into());
    }
    let n = le32(bytes, dir + 8).ok_or_else(bad)? as usize;
    (0..n.min(bytes.len() / 12))
        .map(|i| {
            let at = dir + 12 + 12 * i;
            let offset = le32(bytes, at).ok_or_else(bad)? as usize;
            let size = le32(bytes, at + 4).ok_or_else(bad)? as usize;
            Ok(offset
                .checked_add(size)
                .and_then(|end| bytes.get(offset..end))
                .unwrap_or_default())
        })
        .collect()
}

/// An image section's type and format, as one word.
fn image_type(section: &[u8]) -> Option<u32> {
    (section.get(..4)? == IMAGE).then(|| Some((le32(section, 8)? << 16) + le32(section, 12)?))?
}

/// The bitstream every X3F code is read from: most significant bit first.
struct Bits<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Bits<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    /// The next 32 bits, zeros past the end.
    fn peek(&self) -> u32 {
        let mut word = [0u8; 8];
        let tail = self.bytes.get(self.at / 8..).unwrap_or_default();
        let n = tail.len().min(8);
        word[..n].copy_from_slice(&tail[..n]);
        (u64::from_be_bytes(word) << (self.at % 8) >> 32) as u32
    }

    fn skip(&mut self, n: usize) -> Result<()> {
        self.at += n;
        if self.at > self.bytes.len() * 8 {
            return Err("X3F image data ends early".into());
        }
        Ok(())
    }

    fn get(&mut self, n: u32) -> Result<u32> {
        let v = if n == 0 { 0 } else { self.peek() >> (32 - n) };
        self.skip(n as usize)?;
        Ok(v)
    }
}

/// A prefix code: the codes of up to 12 bits looked up at once, longer ones searched.
struct Codes {
    short: Vec<(u8, u16)>,
    long: Vec<(u8, u32, u16)>,
}

impl Codes {
    const SHORT: u8 = 12;

    /// From (length, code, value); a code given twice keeps its last value, as the tools'
    /// tree does.
    fn new(entries: impl IntoIterator<Item = (u8, u32, u16)>) -> Result<Self> {
        let mut short = vec![(0, 0); 1 << Self::SHORT];
        let mut long = Vec::new();
        for (len, code, value) in entries {
            match len {
                1..=12 => {
                    let spare = Self::SHORT - len;
                    let first = ((code & ((1 << len) - 1)) << spare) as usize;
                    short[first..first + (1 << spare)].fill((len, value));
                }
                13..=32 => long.insert(0, (len, code, value)),
                _ => return Err("X3F Huffman table holds a code longer than 32 bits".into()),
            }
        }
        Ok(Self { short, long })
    }

    fn get(&self, bits: &mut Bits) -> Result<u16> {
        let next = bits.peek();
        let (len, value) = self.short[(next >> (32 - Self::SHORT)) as usize];
        if len != 0 {
            bits.skip(len.into())?;
            return Ok(value);
        }
        for &(len, code, value) in &self.long {
            if next >> (32 - len) == code {
                bits.skip(len.into())?;
                return Ok(value);
            }
        }
        Err("X3F image holds a code outside its Huffman table".into())
    }
}

/// The TRUE engine's difference: a code for its length in bits, then the bits, a leading 0
/// marking a negative difference (as JPEG codes them).
fn true_diff(codes: &Codes, bits: &mut Bits) -> Result<i32> {
    let n = u32::from(codes.get(bits)?);
    if n == 0 {
        return Ok(0);
    }
    if n > 31 {
        return Err("X3F difference is too long".into());
    }
    let v = bits.get(n)? as i32;
    Ok(if v >> (n - 1) == 0 {
        v - ((1 << n) - 1)
    } else {
        v
    })
}

/// The TRUE engine's table: (code length, code in the byte's top bits) pairs up to a zero
/// length, a code's value its place in the table. Returns the codes and the bytes read.
fn true_codes(b: &[u8]) -> Result<(Codes, usize)> {
    let mut entries = Vec::new();
    let mut at = 0;
    loop {
        let pair = b.get(at..at + 2).ok_or("X3F Huffman table is cut short")?;
        at += 2;
        let (len, code) = (pair[0], pair[1]);
        if len == 0 {
            break;
        }
        if len > 8 {
            return Err("X3F TRUE code is longer than a byte".into());
        }
        entries.push((len, u32::from(code >> (8 - len)), (at / 2 - 1) as u16));
    }
    Ok((Codes::new(entries)?, at))
}

/// One TRUE plane, `rows` x `cols` differences, each against the value two columns back,
/// or at the row's start against the same colour two rows up. Written every `step`th
/// sample of `out`, the columns past `width` dropped.
#[allow(clippy::too_many_arguments)]
fn true_plane(
    codes: &Codes,
    data: &[u8],
    seed: i32,
    (rows, cols): (usize, usize),
    out: &mut [u16],
    width: usize,
    step: usize,
) -> Result<()> {
    let mut bits = Bits::new(data);
    let mut row_start = [[seed; 2]; 2];
    let mut at = 0;
    for row in 0..rows {
        let mut acc = [0i32; 2];
        for col in 0..cols {
            let diff = true_diff(codes, &mut bits)?;
            let prev = if col < 2 {
                row_start[row & 1][col & 1]
            } else {
                acc[col & 1]
            };
            let value = prev.wrapping_add(diff);
            acc[col & 1] = value;
            if col < 2 {
                row_start[row & 1][col & 1] = value;
            }
            if col < width {
                *out.get_mut(at)
                    .ok_or("X3F plane is larger than its image")? = value as u16;
                at += step;
            }
        }
    }
    Ok(())
}

/// Decoded layers: `width` x `height` pixels of three samples. Quattro's two lower layers
/// are at half size, its top layer (left out of `data`) in `top` at full size.
struct Layers {
    width: usize,
    height: usize,
    data: Vec<u16>,
    top: Option<(usize, usize, Vec<u16>)>,
}

fn size_ok(w: usize, h: usize, max_pixels: usize) -> Result<()> {
    if w == 0 || h == 0 || w.saturating_mul(h) > max_pixels {
        return Err(format!("X3F has unsupported size {w}x{h}").into());
    }
    Ok(())
}

/// The TRUE engine's layers (`x3f_load_true`): three planes of differences, each 16-byte
/// aligned after one table.
fn decode_true(
    section: &[u8],
    kind: u32,
    (cols, rows): (usize, usize),
    max_pixels: usize,
) -> Result<Layers> {
    let b = section.get(SECTION_HEADER..).unwrap_or_default();
    let bad = || "X3F TRUE header is damaged";
    let quattro = matches!(kind, QUATTRO | SD_QUATTRO | SD_QUATTRO_H);
    let mut at = 0;
    let mut planes = [(cols, rows); 3];
    if quattro {
        for p in &mut planes {
            *p = (
                le16(b, at).ok_or_else(bad)?.into(),
                le16(b, at + 2).ok_or_else(bad)?.into(),
            );
            at += 4;
        }
    }
    let mut seeds = [0i32; 3];
    for (i, s) in seeds.iter_mut().enumerate() {
        *s = le16(b, at + 2 * i).ok_or_else(bad)?.into();
    }
    at += 8;
    let (codes, n) = true_codes(b.get(at..).ok_or_else(bad)?)?;
    at += n + if quattro { 4 } else { 0 };
    let mut starts = [0usize; 3];
    for i in 1..3 {
        let size = le32(b, at + 4 * (i - 1)).ok_or_else(bad)? as usize;
        starts[i] = starts[i - 1].saturating_add(size.div_ceil(16) * 16);
    }
    let data = b.get(at + 12..).ok_or_else(bad)?;
    let plane = |i: usize| {
        data.get(starts[i]..)
            .ok_or("X3F plane lies outside its section")
    };
    let split = quattro && planes[0].1 == rows / 2;
    if quattro && !split && planes[0].1 != rows {
        return Err("X3F Quattro layout is not supported".into());
    }
    if split {
        let ((w, h), (tw, th)) = (planes[0], planes[2]);
        if planes[1] != planes[0] {
            return Err("X3F Quattro lower layers differ in size".into());
        }
        size_ok(w, h, max_pixels)?;
        size_ok(tw, th, max_pixels)?;
        let mut low = vec![0u16; w * h * 3];
        for c in 0..2 {
            true_plane(&codes, plane(c)?, seeds[c], (h, w), &mut low[c..], w, 3)?;
        }
        let mut top = vec![0u16; tw * th];
        true_plane(&codes, plane(2)?, seeds[2], (th, tw), &mut top, tw, 1)?;
        return Ok(Layers {
            width: w,
            height: h,
            data: low,
            top: Some((tw, th, top)),
        });
    }
    size_ok(cols, rows, max_pixels)?;
    let mut out = vec![0u16; cols * rows * 3];
    for (c, &(pc, pr)) in planes.iter().enumerate() {
        if pr != rows || pc < cols {
            return Err("X3F plane does not cover its image".into());
        }
        true_plane(
            &codes,
            plane(c)?,
            seeds[c],
            (pr, pc),
            &mut out[c..],
            cols,
            3,
        )?;
    }
    Ok(Layers {
        width: cols,
        height: rows,
        data: out,
        top: None,
    })
}

/// The older layers (`x3f_load_huffman`, 10 bits): a mapping from codes to differences,
/// the code table, the rows each starting where the footer says, three colours a pixel
/// accumulating as 16-bit integers from 0. Should any go negative, all are lifted by the
/// most negative, as the tools' automatic legacy offset does. With a row `stride` the
/// codes are uncoded (`simple_decode`): after the mapping, each pixel is a 32-bit word of
/// three 10-bit codes, the first colour lowest.
fn decode_huffman(
    section: &[u8],
    (cols, rows): (usize, usize),
    stride: u32,
    max_pixels: usize,
) -> Result<Layers> {
    size_ok(cols, rows, max_pixels)?;
    let b = section.get(SECTION_HEADER..).unwrap_or_default();
    let bad = || "X3F Huffman image is damaged";
    const ENTRIES: usize = 1 << 10;
    if stride != 0 {
        let stride = stride as usize;
        let map = |i: u32| le16(b, 2 * i as usize).map(|v| v as i16).ok_or_else(bad);
        let mut sums = vec![0i16; cols * rows * 3];
        for (row, out) in sums.chunks_exact_mut(cols * 3).enumerate() {
            let mut c = [0i16; 3];
            for (col, px) in out.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let word = le32(b, ENTRIES * 2 + row * stride + 4 * col).ok_or_else(bad)?;
                for (colour, (s, v)) in c.iter_mut().zip(px).enumerate() {
                    *s = s.wrapping_add(map(word >> (10 * colour) & 0x3ff)?);
                    *v = *s;
                }
            }
        }
        return Ok(lifted(sums, cols, rows));
    }
    let start = ENTRIES * 2 + ENTRIES * 4;
    let footer = b
        .len()
        .checked_sub(rows * 4)
        .filter(|&f| f >= start)
        .ok_or_else(bad)?;
    let mut entries = Vec::new();
    for i in 0..ENTRIES {
        let e = le32(b, ENTRIES * 2 + 4 * i).ok_or_else(bad)?;
        if e != 0 {
            let value = le16(b, 2 * i).ok_or_else(bad)?;
            entries.push(((e >> 27) as u8, e & 0x07ff_ffff, value));
        }
    }
    let codes = Codes::new(entries)?;
    let data = &b[start..footer];
    let mut sums = vec![0i16; cols * rows * 3];
    for (row, out) in sums.chunks_exact_mut(cols * 3).enumerate() {
        let offset = le32(b, footer + 4 * row).ok_or_else(bad)? as usize;
        let mut bits = Bits::new(data.get(offset..).ok_or_else(bad)?);
        let mut c = [0i16; 3];
        for px in out.as_chunks_mut::<3>().0 {
            for (s, v) in c.iter_mut().zip(px) {
                *s = s.wrapping_add(codes.get(&mut bits)? as i16);
                *v = *s;
            }
        }
    }
    Ok(lifted(sums, cols, rows))
}

/// Sums lifted by the most negative, so none is below 0.
fn lifted(sums: Vec<i16>, width: usize, height: usize) -> Layers {
    let lift = sums.iter().copied().fold(0, i16::min).wrapping_neg();
    Layers {
        width,
        height,
        data: sums
            .into_iter()
            .map(|v| v.wrapping_add(lift).max(0) as u16)
            .collect(),
        top: None,
    }
}

/// A CAMF matrix's element type, as the tools decode it.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Num {
    Int,
    Uint,
    Float,
}

/// The CAMF block decoded: entries of properties, text and matrices, found by name.
struct Camf {
    data: Vec<u8>,
    /// Each entry's (start, length, id) in `data`.
    entries: Vec<(usize, usize, [u8; 4])>,
}

impl Camf {
    fn parse(section: &[u8]) -> Result<Self> {
        let bad = || "X3F CAMF block is damaged";
        let word = |i: usize| le32(section, 8 + 4 * i).ok_or_else(bad);
        let (kind, v) = (word(0)?, [word(1)?, word(2)?, word(3)?, word(4)?]);
        let data = section.get(SECTION_HEADER..).unwrap_or_default();
        let size = v[0] as usize;
        if matches!(kind, 4 | 5) && !(1..=CAMF_LIMIT).contains(&size) {
            return Err(bad().into());
        }
        let decoded = match kind {
            2 => {
                let mut key = v[3];
                data.iter()
                    .map(|&old| {
                        key = key.wrapping_mul(1597).wrapping_add(51749) % 244_944;
                        let tmp = ((i64::from(key) * 301_593_171) >> 24) as u32;
                        old ^ (((((key << 8).wrapping_sub(tmp)) >> 1).wrapping_add(tmp)) >> 17)
                            as u8
                    })
                    .collect()
            }
            4 => {
                let (codes, _) = true_codes(data)?;
                let mut bits = Bits::new(data.get(32..).ok_or_else(bad)?);
                let (bias, cols, rows) = (v[1] as i32, v[2] as usize, v[3] as usize);
                let mut out = vec![0u8; size];
                let mut row_start = [[bias; 2]; 2];
                let (mut dst, mut odd) = (0, false);
                'rows: for row in 0..rows {
                    let mut acc = [0i32; 2];
                    for col in 0..cols {
                        let diff = true_diff(&codes, &mut bits)?;
                        let prev = if col < 2 {
                            row_start[row & 1][col & 1]
                        } else {
                            acc[col & 1]
                        };
                        let value = prev.wrapping_add(diff);
                        acc[col & 1] = value;
                        if col < 2 {
                            row_start[row & 1][col & 1] = value;
                        }
                        // Twelve bits a value, packed.
                        if odd {
                            out[dst] |= (value >> 8 & 0x0f) as u8;
                            dst += 1;
                            if dst >= size {
                                break 'rows;
                            }
                            out[dst] = value as u8;
                            dst += 1;
                        } else {
                            out[dst] = (value >> 4) as u8;
                            dst += 1;
                            if dst < size {
                                out[dst] = (value << 4 & 0xf0) as u8;
                            }
                        }
                        if dst >= size {
                            break 'rows;
                        }
                        odd = !odd;
                    }
                }
                out
            }
            5 => {
                let (codes, _) = true_codes(data)?;
                let mut bits = Bits::new(data.get(32..).ok_or_else(bad)?);
                let mut acc = v[1] as i32;
                (0..size)
                    .map(|_| {
                        acc = acc.wrapping_add(true_diff(&codes, &mut bits)?);
                        Ok(acc as u8)
                    })
                    .collect::<Result<_>>()?
            }
            k => return Err(format!("X3F CAMF type {k} is not supported").into()),
        };
        let mut entries = Vec::new();
        let mut at = 0;
        while let Some(id) = decoded.get(at..at + 4) {
            let id: [u8; 4] = id.try_into().expect("four bytes");
            if !matches!(&id, b"CMbP" | b"CMbT" | b"CMbM") {
                break;
            }
            let len = le32(&decoded, at + 8).unwrap_or(0) as usize;
            if len < 20 || at + len > decoded.len() {
                break;
            }
            entries.push((at, len, id));
            at += len;
        }
        Ok(Self {
            data: decoded,
            entries,
        })
    }

    /// The entry named `name` of kind `id`, and where its value starts in it.
    fn entry(&self, name: &str, id: &[u8; 4]) -> Option<(&[u8], usize)> {
        self.entries.iter().find_map(|&(at, len, kind)| {
            let e = &self.data[at..at + len];
            if kind != *id || c_str(e, le32(e, 12)? as usize)? != name {
                return None;
            }
            Some((e, le32(e, 16)? as usize))
        })
    }

    /// A matrix of exactly `dims` elements of type `num`, row by row.
    fn matrix(&self, name: &str, dims: &[usize], num: Num) -> Option<Vec<f64>> {
        let (e, v) = self.entry(name, b"CMbM")?;
        let (kind, n_dims, off) = (
            le32(e, v)?,
            le32(e, v + 4)? as usize,
            le32(e, v + 8)? as usize,
        );
        let sizes = (0..n_dims)
            .map(|i| le32(e, v + 12 + 12 * i).map(|s| s as usize))
            .collect::<Option<Vec<_>>>()?;
        let (size, decoded) = match kind {
            0 => (2, Num::Int),
            1 | 2 => (4, Num::Uint),
            3 => (4, Num::Float),
            5 => (1, Num::Uint),
            6 => (2, Num::Uint),
            _ => return None,
        };
        if decoded != num || sizes != dims {
            return None;
        }
        let count: usize = sizes.iter().product();
        let bytes = e.get(off..off.checked_add(count.checked_mul(size)?)?)?;
        Some(
            bytes
                .chunks_exact(size)
                .map(|b| match (size, num) {
                    (1, _) => f64::from(b[0]),
                    (2, Num::Int) => f64::from(i16::from_le_bytes([b[0], b[1]])),
                    (2, _) => f64::from(u16::from_le_bytes([b[0], b[1]])),
                    (_, Num::Float) => f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                    _ => f64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                })
                .collect(),
        )
    }

    fn uint(&self, name: &str) -> Option<u32> {
        Some(self.matrix(name, &[1], Num::Uint)?[0] as u32)
    }

    fn float(&self, name: &str) -> Option<f64> {
        Some(self.matrix(name, &[1], Num::Float)?[0])
    }

    fn vector(&self, name: &str, num: Num) -> Option<[f64; 3]> {
        self.matrix(name, &[3], num)?.try_into().ok()
    }

    fn has_list(&self, list: &str) -> bool {
        self.entry(list, b"CMbP").is_some()
    }

    /// The value of `key` in the property list `list`.
    fn property(&self, list: &str, key: &str) -> Option<&str> {
        let (e, v) = self.entry(list, b"CMbP")?;
        let (n, off) = (le32(e, v)? as usize, le32(e, v + 4)? as usize);
        (0..n.min(e.len() / 8)).find_map(|i| {
            let name = off.checked_add(le32(e, v + 8 + 8 * i)? as usize)?;
            let value = off.checked_add(le32(e, v + 12 + 8 * i)? as usize)?;
            (c_str(e, name)? == key).then(|| c_str(e, value))?
        })
    }

    /// The 3x3 matrix (or 3-vector) the list names for the white balance `wb`.
    fn for_wb(&self, list: &str, wb: &str, dims: &[usize]) -> Option<Vec<f64>> {
        match self.property(list, wb) {
            Some(name) => self.matrix(name, dims, Num::Float),
            // The SD1 lists daylight as sunlight.
            None if wb == "Daylight" => self.for_wb(list, "Sunlight", dims),
            None => None,
        }
    }
}

/// A layer image: `width` x `height` pixels of `channels` samples.
struct Plane<'a> {
    data: &'a [u16],
    width: usize,
    height: usize,
    channels: usize,
}

/// A CAMF rectangle (left, top, right, bottom, inclusive) moved into `plane`'s pixels:
/// clipped to KeepImageArea, relative to its corner, and with `rescale` scaled from its
/// resolution to the plane's (`x3f_transform_rect_to_keep_image` and `x3f_crop_area`).
fn keep_rect(camf: &Camf, plane: &Plane, rescale: bool, mut rect: [u32; 4]) -> Option<[usize; 4]> {
    let keep: [u32; 4] = camf
        .matrix("KeepImageArea", &[4], Num::Uint)?
        .iter()
        .map(|&v| v as u32)
        .collect::<Vec<_>>()
        .try_into()
        .ok()?;
    let keep_cols = keep[2].checked_sub(keep[0])? as u64 + 1;
    let keep_rows = keep[3].checked_sub(keep[1])? as u64 + 1;
    if rect[0] > keep[2] || rect[1] > keep[3] || rect[2] < keep[0] || rect[3] < keep[1] {
        return None;
    }
    for i in 0..4 {
        rect[i] = rect[i].clamp(keep[i % 2], keep[2 + i % 2]) - keep[i % 2];
    }
    let (w, h) = (plane.width as u64, plane.height as u64);
    let rect = if rescale {
        let scale = |v: u32, to: u64, from: u64| (u64::from(v) * to / from) as usize;
        [
            scale(rect[0], w, keep_cols),
            scale(rect[1], h, keep_rows),
            scale(rect[2], w, keep_cols),
            scale(rect[3], h, keep_rows),
        ]
    } else if keep_cols > w || keep_rows > h {
        return None;
    } else {
        rect.map(|v| v as usize)
    };
    (rect[0] <= rect[2] && rect[1] <= rect[3] && rect[2] < plane.width && rect[3] < plane.height)
        .then_some(rect)
}

/// The first `colors` samples' black, averaged over the dark shields above and below the
/// image and the dark columns either side (`get_black_level`).
fn black_level(camf: &Camf, plane: &Plane, rescale: bool, colors: usize) -> Option<Vec<f64>> {
    let rect = |name: &str| -> Option<[u32; 4]> {
        camf.matrix(name, &[4], Num::Uint)?
            .iter()
            .map(|&v| v as u32)
            .collect::<Vec<_>>()
            .try_into()
            .ok()
    };
    let mut rects = vec![rect("DarkShieldTop")];
    // The sd Quattro H's DarkShieldBottom is wrong. (So is the DP2's, which the tools tell
    // by its PROP CAMMODEL; no DP2 file has turned up to port that for.)
    if camf.uint("CAMERAID") != Some(CAMERA_ID_SDQH) {
        rects.push(rect("DarkShieldBottom"));
    }
    if let Some(c) = camf.matrix("DarkShieldColRange", &[2, 2], Num::Uint) {
        let c = c.iter().map(|&v| v as u32).collect::<Vec<_>>();
        rects.push(Some([c[0], 0, c[1], u32::MAX]));
        rects.push(Some([c[2], 0, c[3], u32::MAX]));
    }
    // Each rect's mean, then their median: the Merrills' right "dark" columns glow (a ramp
    // from about 1x to 3x black), and averaging them in, as the tools do, tints the image.
    let mut means: Vec<Vec<f64>> = Vec::new();
    for r in rects.into_iter().flatten() {
        let Some([x0, y0, x1, y1]) = keep_rect(camf, plane, rescale, r) else {
            continue;
        };
        let mut sums = vec![0u64; colors];
        for y in y0..=y1 {
            for x in x0..=x1 {
                let px = &plane.data[(y * plane.width + x) * plane.channels..];
                for (s, &v) in sums.iter_mut().zip(px) {
                    *s += u64::from(v);
                }
            }
        }
        let pixels = ((x1 - x0 + 1) * (y1 - y0 + 1)) as f64;
        means.push(sums.iter().map(|&s| s as f64 / pixels).collect());
    }
    (!means.is_empty()).then(|| {
        (0..colors)
            .map(|c| {
                let mut v: Vec<f64> = means.iter().map(|m| m[c]).collect();
                v.sort_by(f64::total_cmp);
                let n = v.len();
                (v[(n - 1) / 2] + v[n / 2]) / 2.0
            })
            .collect()
    })
}

/// The saturation level per layer (`x3f_get_max_raw`).
fn max_raw(camf: &Camf) -> Option<[f64; 3]> {
    if let Some(depth) = camf.uint("ImageDepth").filter(|d| (1..=16).contains(d)) {
        return Some([f64::from((1u32 << depth) - 1); 3]);
    }
    // The TRUE engine's files keep it in RawSaturationLevel, older ones in SaturationLevel.
    let listed = |a: &str| camf.has_list(a) || camf.has_list(&format!("DP1_{a}"));
    let true_engine = listed("WhiteBalanceColorCorrections") && listed("WhiteBalanceGains");
    let name = if true_engine {
        "RawSaturationLevel"
    } else {
        "SaturationLevel"
    };
    camf.vector(name, Num::Int)
}

/// The white balance the shot was taken under, by name (`x3f_get_wb`).
fn white_balance(camf: &Camf, bytes: &[u8]) -> String {
    const NAMES: [(u32, &str); 10] = [
        (1, "Auto"),
        (2, "Sunlight"),
        (3, "Shadow"),
        (4, "Overcast"),
        (5, "Incandescent"),
        (6, "Florescent"),
        (7, "Flash"),
        (8, "Custom"),
        (11, "ColorTemp"),
        (12, "AutoLSP"),
    ];
    if let Some(wb) = camf.uint("WhiteBalance") {
        let name = NAMES
            .iter()
            .find(|(k, _)| *k == wb)
            .map_or("Auto", |(_, n)| n);
        return name.to_owned();
    }
    let header = bytes
        .get(WHITE_BALANCE..WHITE_BALANCE + 32)
        .unwrap_or_default();
    let end = header.iter().position(|&c| c == 0).unwrap_or(header.len());
    String::from_utf8_lossy(&header[..end]).into_owned()
}

fn matrix3(v: &[f64]) -> Option<Matrix> {
    let m: [f64; 9] = v.try_into().ok()?;
    Some(std::array::from_fn(|r| {
        std::array::from_fn(|c| m[3 * r + c] as f32)
    }))
}

/// The older files' calibration: a correction applied to the illuminant's camera-to-XYZ,
/// and the camera's response to D65 white under it.
fn raw_to_xyz_and_neutral(camf: &Camf, wb: &str) -> Option<(Matrix, [f32; 3])> {
    let illuminant = matrix3(&camf.for_wb("WhiteBalanceIlluminants", wb, &[3, 3])?)?;
    let correction = matrix3(&camf.for_wb("WhiteBalanceCorrections", wb, &[3, 3])?)?;
    let raw_to_xyz = color::mul(&correction, &illuminant);
    let neutral = color::apply(&color::inverse(&raw_to_xyz)?, color::D65);
    Some((raw_to_xyz, neutral))
}

/// The gains that balance the layers for `wb` (`x3f_get_gain`).
fn gain(camf: &Camf, wb: &str) -> Option<[f32; 3]> {
    let listed = camf
        .for_wb("WhiteBalanceGains", wb, &[3])
        .or_else(|| camf.for_wb("DP1_WhiteBalanceGains", wb, &[3]));
    let mut gain = match listed {
        Some(g) => [g[0] as f32, g[1] as f32, g[2] as f32],
        None => raw_to_xyz_and_neutral(camf, wb)?.1.map(|n| 1.0 / n),
    };
    // DigitalISOGain is ours: the sd Quattro H records its lower layers at half the top's
    // gain, and the tools, which skip it, render it purple.
    for fact in [
        "SensorAdjustmentGainFact",
        "TempGainFact",
        "FNumberGainFact",
        "DigitalISOGain",
    ] {
        if let Some(f) = camf.vector(fact, Num::Float) {
            for (g, f) in gain.iter_mut().zip(f) {
                *g *= f as f32;
            }
        }
    }
    gain.iter()
        .all(|g| g.is_finite() && *g > 0.0)
        .then_some(gain)
}

/// Balanced layers to XYZ (D65) for `wb` (`x3f_get_bmt_to_xyz`).
fn bmt_to_xyz(camf: &Camf, wb: &str) -> Option<Matrix> {
    let corrections = camf
        .for_wb("WhiteBalanceColorCorrections", wb, &[3, 3])
        .or_else(|| camf.for_wb("DP1_WhiteBalanceColorCorrections", wb, &[3, 3]));
    match corrections {
        Some(cc) => Some(color::mul(&color::XYZ_FROM_SRGB, &matrix3(&cc)?)),
        None => {
            let (raw_to_xyz, neutral) = raw_to_xyz_and_neutral(camf, wb)?;
            Some(color::mul(&raw_to_xyz, &color::diag(neutral)))
        }
    }
}

/// Quattro's lower layers brought up to the top layer's size (`x3f_expand_quattro`): each
/// is its own half-size layer interpolated, plus the top layer's detail (the top less its
/// own 2x2 average, interpolated), weighted by `k`, the two layers' relative gain.
/// shortcut: bilinear where the tools resize bicubically; switch if edges show it.
fn expand_quattro(low: &Layers, (tw, top): (usize, &[u16]), k: [f32; 2]) -> Vec<u16> {
    let (w, h) = (low.width, low.height);
    let (ow, oh) = (2 * w, 2 * h);
    let avg = |x: usize, y: usize| {
        let at = |dx, dy| f32::from(top[(2 * y + dy) * tw + 2 * x + dx]);
        (at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1)) / 4.0
    };
    // Per lower layer, the half-size layer less k times the top's average.
    let rest: Vec<[f32; 2]> = (0..w * h)
        .map(|i| {
            let t = avg(i % w, i / w);
            [0, 1].map(|c| f32::from(low.data[3 * i + c]) - k[c] * t)
        })
        .collect();
    // Pixel centres: full-size x sits at (x + 0.5) / 2 - 0.5 in the half-size layer.
    let taps = |x: usize, n: usize| {
        let s = ((x as f32 + 0.5) / 2.0 - 0.5).clamp(0.0, (n - 1) as f32);
        let i = (s as usize).min(n.saturating_sub(2));
        (i, (i + 1).min(n - 1), s - i as f32)
    };
    let mut out = vec![0u16; ow * oh * 3];
    for y in 0..oh {
        let (y0, y1, fy) = taps(y, h);
        for x in 0..ow {
            let (x0, x1, fx) = taps(x, w);
            let t = f32::from(top[y * tw + x]);
            let px = &mut out[(y * ow + x) * 3..][..3];
            for c in 0..2 {
                let at = |xx: usize, yy: usize| rest[yy * w + xx][c];
                let up = (at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx) * (1.0 - fy)
                    + (at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx) * fy;
                px[c] = (up + k[c] * t).round().clamp(0.0, 65535.0) as u16;
            }
            px[2] = top[y * tw + x];
        }
    }
    out
}

pub(crate) fn decode_within(bytes: &[u8], max_pixels: usize) -> Result<Raw> {
    let sections = sections(bytes)?;
    let raw = RAW_TYPES
        .iter()
        .find_map(|&t| sections.iter().find(|s| image_type(s) == Some(t)))
        .ok_or("X3F has no raw image")?;
    let camf = sections
        .iter()
        .find(|s| s.starts_with(CAMF))
        .ok_or("X3F has no CAMF block")?;
    let camf = Camf::parse(camf)?;
    let kind = image_type(raw).expect("found by its type");
    let bad = || "X3F image header is damaged";
    let field = |i: usize| le32(raw, 16 + 4 * i).ok_or_else(bad);
    let dims = (field(0)? as usize, field(1)? as usize);
    let layers = match kind {
        HUFFMAN_X530 | HUFFMAN_10BIT => decode_huffman(raw, dims, field(2)?, max_pixels)?,
        _ => decode_true(raw, kind, dims, max_pixels)?,
    };
    let mut max = max_raw(&camf).ok_or("X3F has no saturation level")?;
    // The Polaroid x530 states 900 of layers whose highlights clip near 4100: where the
    // brightest thousandth of the samples is past twice the stated level, take where they
    // clip. (The SD10's pass its level by a fifth, and its calibration expects that.)
    let past = 2.0 * max.iter().copied().fold(0.0, f64::max);
    let n = layers.data.len();
    if layers.data.iter().filter(|&&v| f64::from(v) > past).count() > n / 1000 {
        let mut sorted = layers.data.clone();
        let (_, &mut clip, _) = sorted.select_nth_unstable(n - n / 1000 - 1);
        max = [f64::from(clip); 3];
    }
    let wb = white_balance(&camf, bytes);
    let gains = gain(&camf, &wb);
    let low = Plane {
        data: &layers.data,
        width: layers.width,
        height: layers.height,
        channels: 3,
    };
    let no_black = || "X3F has no dark area to measure black on";
    let (width, height, data, black) = match &layers.top {
        None => {
            let black = black_level(&camf, &low, true, 3).ok_or_else(no_black)?;
            (layers.width, layers.height, layers.data.clone(), black)
        }
        Some((tw, th, top)) => {
            let (ow, oh) = (2 * layers.width, 2 * layers.height);
            if *tw < ow || *th < oh {
                return Err("X3F Quattro top layer is smaller than its lower layers".into());
            }
            size_ok(ow, oh, max_pixels)?;
            let mut black = black_level(&camf, &low, true, 2).ok_or_else(no_black)?;
            let top_plane = Plane {
                data: top,
                width: *tw,
                height: *th,
                channels: 1,
            };
            black.extend(black_level(&camf, &top_plane, false, 1).ok_or_else(no_black)?);
            // Detail moves between layers at the ratio their balanced levels scale by.
            let g = gains.unwrap_or([1.0; 3]);
            let span = |c: usize| (max[c] - black[c]).max(1.0) as f32;
            let k = [0, 1].map(|c| g[2] / g[c] * span(c) / span(2));
            (ow, oh, expand_quattro(&layers, (*tw, top), k), black)
        }
    };
    let out = Plane {
        data: &data,
        width,
        height,
        channels: 3,
    };
    let quattro = layers.top.is_some();
    let area = camf
        .matrix("ActiveImageArea", &[4], Num::Uint)
        .and_then(|r| {
            keep_rect(
                &camf,
                &out,
                !quattro,
                [r[0], r[1], r[2], r[3]].map(|v| v as u32),
            )
        })
        .map_or((0, 0, width as u32, height as u32), |[x0, y0, x1, y1]| {
            (
                x0 as u32,
                y0 as u32,
                (x1 - x0 + 1) as u32,
                (y1 - y0 + 1) as u32,
            )
        });
    let black = [black[0] as f32, black[1] as f32, black[2] as f32];
    let white = max.map(|m| m as f32);
    let Some((gains, bmt)) = gains.zip(bmt_to_xyz(&camf, &wb)) else {
        // No calibration to read: fit the colour to the JPEG preview, as for any camera
        // without a matrix.
        let preview = sections
            .iter()
            .find(|s| image_type(s) == Some(JPEG_THUMB))
            .and_then(|s| s.get(SECTION_HEADER..));
        let image = Image {
            width,
            height,
            data,
            cfa: None,
            hint: None,
            area,
            crop: (0, 0, area.2, area.3),
            black: Some([black[0], black[1], black[2], 0.0]),
            white: Some(white.iter().copied().fold(0.0, f32::max)),
        };
        return Ok(camera::finish(
            image,
            &preview.into_iter().collect::<Vec<_>>(),
            1,
        ));
    };
    let iso = camf.float("CaptureISO").zip(camf.float("SensorISO"));
    let exposure = match iso {
        Some((capture, sensor)) if capture > 0.0 && sensor > 0.0 => {
            ((capture / sensor).log2() as f32).clamp(-16.0, 16.0)
        }
        _ => 0.0,
    };
    Ok(Raw {
        width,
        height,
        cpp: 3,
        data,
        cfa: None,
        active_area: area,
        crop: (0, 0, area.2, area.3),
        black: Black {
            repeat: (1, 1),
            levels: black.to_vec(),
            ..Black::default()
        },
        white,
        neutral: gains.map(|g| 1.0 / g),
        xyz_to_cam: color::inverse(&bmt),
        hue_sat_map: None,
        look_table: None,
        tone_curve: Some(DEFAULT_TONE_CURVE.to_vec()),
        exposure,
        warp: None,
        orientation: 1,
        partial: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use proptest::prelude::*;
    use rstest::rstest;

    /// Bits written most significant first.
    #[derive(Default)]
    struct Writer {
        bytes: Vec<u8>,
        bits: usize,
    }

    impl Writer {
        fn put(&mut self, v: u32, n: u32) {
            for i in (0..n).rev() {
                if self.bits.is_multiple_of(8) {
                    self.bytes.push(0);
                }
                let bit = (v >> i & 1) as u8;
                *self.bytes.last_mut().unwrap() |= bit << (7 - self.bits % 8);
                self.bits += 1;
            }
        }
    }

    /// The TRUE table the tests code with: a 4-bit code per difference length 0 to 13.
    fn true_table() -> Vec<u8> {
        let mut t: Vec<u8> = (0..14u8).flat_map(|n| [4, n << 4]).collect();
        t.extend([0, 0]);
        t
    }

    fn put_diff(w: &mut Writer, d: i32) {
        let n = 32 - d.unsigned_abs().leading_zeros();
        w.put(n, 4);
        if n > 0 {
            w.put(if d > 0 { d } else { d + (1 << n) - 1 } as u32, n);
        }
    }

    /// A TRUE plane coded the way `true_plane` reads it.
    fn true_plane_bytes(values: &[i32], cols: usize, seed: i32) -> Vec<u8> {
        let mut w = Writer::default();
        let mut row_start = [[seed; 2]; 2];
        for (row, line) in values.chunks_exact(cols).enumerate() {
            let mut acc = [0i32; 2];
            for (col, &v) in line.iter().enumerate() {
                let prev = if col < 2 {
                    row_start[row & 1][col & 1]
                } else {
                    acc[col & 1]
                };
                put_diff(&mut w, v - prev);
                acc[col & 1] = v;
                if col < 2 {
                    row_start[row & 1][col & 1] = v;
                }
            }
        }
        w.bytes
    }

    fn section_header(id: &[u8], words: [u32; 5]) -> Vec<u8> {
        let mut s = id.to_vec();
        s.extend(0x0002_0000u32.to_le_bytes());
        s.extend(words.iter().flat_map(|w| w.to_le_bytes()));
        s
    }

    /// A Merrill-type TRUE image section: three full-size planes, `planes[c]` row by row.
    fn true_section(planes: [&[i32]; 3], cols: usize, rows: usize, seeds: [i32; 3]) -> Vec<u8> {
        let coded: Vec<Vec<u8>> = (0..3)
            .map(|c| true_plane_bytes(planes[c], cols, seeds[c]))
            .collect();
        let mut s = section_header(IMAGE, [1, 0x1e, cols as u32, rows as u32, 0]);
        s.extend(seeds.iter().flat_map(|&v| (v as u16).to_le_bytes()));
        s.extend([0, 0]);
        s.extend(true_table());
        s.extend(coded.iter().flat_map(|p| (p.len() as u32).to_le_bytes()));
        let data = s.len();
        for p in &coded {
            s.extend(p);
            s.resize(data + (s.len() - data).next_multiple_of(16), 0);
        }
        s
    }

    /// A CAMF entry: header, name, then `value(at)` placed at offset `at` in the entry.
    fn entry(id: &[u8; 4], name: &str, value: impl FnOnce(usize) -> Vec<u8>) -> Vec<u8> {
        let at = 20 + name.len() + 1;
        let mut e = id.to_vec();
        e.extend([0; 8]);
        e.extend(20u32.to_le_bytes());
        e.extend((at as u32).to_le_bytes());
        e.extend(name.bytes());
        e.push(0);
        e.extend(value(at));
        let len = e.len() as u32;
        e[8..12].copy_from_slice(&len.to_le_bytes());
        e
    }

    fn matrix(name: &str, kind: u32, dims: &[u32], data: Vec<u8>) -> Vec<u8> {
        entry(b"CMbM", name, |at| {
            let off = at + 12 + 12 * dims.len();
            let mut m = [kind, dims.len() as u32, off as u32]
                .map(u32::to_le_bytes)
                .concat();
            m.extend(
                dims.iter()
                    .flat_map(|&d| [d, 0, 0])
                    .flat_map(u32::to_le_bytes),
            );
            m.extend(data);
            m
        })
    }

    fn floats(name: &str, dims: &[u32], v: &[f32]) -> Vec<u8> {
        matrix(
            name,
            3,
            dims,
            v.iter().flat_map(|f| f.to_le_bytes()).collect(),
        )
    }

    fn uints(name: &str, dims: &[u32], v: &[u32]) -> Vec<u8> {
        matrix(
            name,
            2,
            dims,
            v.iter().flat_map(|u| u.to_le_bytes()).collect(),
        )
    }

    fn props(name: &str, pairs: &[(&str, &str)]) -> Vec<u8> {
        entry(b"CMbP", name, |at| {
            let off = at + 8 + 8 * pairs.len();
            let mut text = Vec::new();
            let mut index = Vec::new();
            for (k, v) in pairs {
                for s in [k, v] {
                    index.extend((text.len() as u32).to_le_bytes());
                    text.extend(s.bytes());
                    text.push(0);
                }
            }
            let mut p = [pairs.len() as u32, off as u32]
                .map(u32::to_le_bytes)
                .concat();
            p.extend(index);
            p.extend(text);
            p
        })
    }

    /// A type 2 (XOR-obscured) CAMF section holding `entries`.
    fn camf_section(entries: &[Vec<u8>]) -> Vec<u8> {
        const KEY: u32 = 0x1234_5678;
        let plain = entries.concat();
        // The key stream is its own inverse: decoding the plain text obscures it.
        let mut once = section_header(CAMF, [2, 0, 0, 0, KEY]);
        once.extend(&plain);
        let mut s = section_header(CAMF, [2, 0, 0, 0, KEY]);
        s.extend(Camf::parse(&once).unwrap().data);
        s
    }

    fn camf(entries: &[Vec<u8>]) -> Camf {
        Camf::parse(&camf_section(entries)).unwrap()
    }

    /// An X3F file of `sections`, the directory after them.
    fn x3f(sections: &[Vec<u8>]) -> Vec<u8> {
        let mut f = MAGIC.to_vec();
        f.resize(256, 0);
        let mut dir = Vec::new();
        for s in sections {
            dir.extend(
                [f.len() as u32, s.len() as u32, 0]
                    .map(u32::to_le_bytes)
                    .concat(),
            );
            f.extend(s);
        }
        let at = f.len() as u32;
        f.extend(b"SECd");
        f.extend(0x0002_0000u32.to_le_bytes());
        f.extend((sections.len() as u32).to_le_bytes());
        f.extend(dir);
        f.extend(at.to_le_bytes());
        f
    }

    #[gtest]
    fn camf_lookups_find_matrices_properties_and_the_sunlight_entry_for_daylight() {
        let c = camf(&[
            uints("KeepImageArea", &[4], &[4, 2, 13, 9]),
            matrix("ImageDepth", 6, &[1], 12u16.to_le_bytes().to_vec()),
            floats("SunGain", &[3], &[2.0, 1.0, 0.5]),
            props(
                "WhiteBalanceGains",
                &[("Shade", "ShadeGain"), ("Sunlight", "SunGain")],
            ),
        ]);
        expect_that!(c.entries.len(), eq(4));
        expect_that!(
            c.matrix("KeepImageArea", &[4], Num::Uint),
            some(eq(&vec![4.0, 2.0, 13.0, 9.0]))
        );
        expect_that!(c.matrix("KeepImageArea", &[2, 2], Num::Uint), none());
        expect_that!(c.matrix("KeepImageArea", &[4], Num::Float), none());
        expect_that!(c.uint("ImageDepth"), some(eq(12)));
        expect_that!(
            c.property("WhiteBalanceGains", "Sunlight"),
            some(eq("SunGain"))
        );
        expect_that!(c.property("WhiteBalanceGains", "Flash"), none());
        expect_that!(
            c.for_wb("WhiteBalanceGains", "Daylight", &[3]),
            some(eq(&vec![2.0, 1.0, 0.5]))
        );
        expect_that!(max_raw(&c), some(eq([4095.0; 3])));
    }

    #[gtest]
    fn gain_multiplies_the_listed_gains_by_every_factor_digital_iso_included() {
        let c = camf(&[
            props("WhiteBalanceGains", &[("Sunlight", "SunGain")]),
            floats("SunGain", &[3], &[2.0, 1.0, 0.5]),
            floats("TempGainFact", &[3], &[1.5, 1.0, 1.0]),
            floats("DigitalISOGain", &[3], &[4.0, 4.0, 2.0]),
        ]);
        expect_that!(gain(&c, "Daylight"), some(eq([12.0, 4.0, 1.0])));
        expect_that!(gain(&c, "Flash"), none());
    }

    #[rstest]
    #[case::listed(7, "Flash")]
    #[case::unknown(99, "Auto")]
    fn white_balance_names_the_camf_setting(#[case] wb: u32, #[case] name: &str) {
        let c = camf(&[uints("WhiteBalance", &[1], &[wb])]);
        assert_that!(white_balance(&c, &[]), eq(name));
    }

    #[gtest]
    fn white_balance_without_a_camf_setting_reads_the_header() {
        let mut header = vec![0u8; WHITE_BALANCE];
        header.extend(b"Overcast\0junk");
        header.resize(WHITE_BALANCE + 32, 0);
        expect_that!(white_balance(&camf(&[]), &header), eq("Overcast"));
    }

    #[rstest]
    #[case::rescaled(20, 16, true, Some([4, 0, 10, 6]))]
    #[case::same_size(10, 8, false, Some([2, 0, 5, 3]))]
    #[case::plane_smaller_than_keep(9, 8, false, None)]
    fn keep_rect_clips_moves_and_scales_into_the_plane(
        #[case] width: usize,
        #[case] height: usize,
        #[case] rescale: bool,
        #[case] want: Option<[usize; 4]>,
    ) {
        let c = camf(&[uints("KeepImageArea", &[4], &[4, 2, 13, 9])]);
        let data = vec![0u16; width * height];
        let plane = Plane {
            data: &data,
            width,
            height,
            channels: 1,
        };
        assert_that!(keep_rect(&c, &plane, rescale, [6, 1, 9, 5]), eq(want));
        assert_that!(keep_rect(&c, &plane, rescale, [14, 0, 20, 3]), none());
    }

    /// 8 x 6 with dark row 0 (10), dark row 5 (12), dark column 0 (11) and a glowing
    /// column 7 (90) between them; 100 inside.
    fn shielded() -> Vec<u16> {
        let (w, h) = (8, 6);
        (0..w * h)
            .flat_map(|i| {
                let (x, y) = (i % w, i / w);
                let v = match (x, y) {
                    (_, 0) => 10,
                    (_, 5) => 12,
                    (0, _) => 11,
                    (7, _) => 90,
                    _ => 100,
                };
                [v; 3]
            })
            .collect()
    }

    // Rect means 10, 12, 11 and 63.67: the median keeps the glowing column out.
    #[rstest]
    #[case::all_shields(1, 11.5)]
    #[case::sd_quattro_h_without_its_bottom(CAMERA_ID_SDQH, 11.0)]
    fn black_level_is_the_median_of_the_shields_means(#[case] camera: u32, #[case] want: f64) {
        let c = camf(&[
            uints("CAMERAID", &[1], &[camera]),
            uints("KeepImageArea", &[4], &[0, 0, 7, 5]),
            uints("DarkShieldTop", &[4], &[0, 0, 7, 0]),
            uints("DarkShieldBottom", &[4], &[0, 5, 7, 5]),
            uints("DarkShieldColRange", &[2, 2], &[0, 0, 7, 7]),
        ]);
        let data = shielded();
        let plane = Plane {
            data: &data,
            width: 8,
            height: 6,
            channels: 3,
        };
        let black = black_level(&c, &plane, true, 3).unwrap();
        for b in black {
            assert_that!(b, near(want, 1e-9));
        }
    }

    #[gtest]
    fn black_level_without_shields_is_none() {
        let c = camf(&[uints("KeepImageArea", &[4], &[0, 0, 7, 5])]);
        let data = shielded();
        let plane = Plane {
            data: &data,
            width: 8,
            height: 6,
            channels: 3,
        };
        expect_that!(black_level(&c, &plane, true, 3), none());
    }

    proptest! {
        #[test]
        fn true_planes_decode_what_was_coded(
            values in proptest::collection::vec(0i32..4096, 3 * 5 * 4),
            seeds in proptest::array::uniform3(0i32..4096),
        ) {
            let (cols, rows) = (5, 4);
            let planes: Vec<Vec<i32>> = (0..3).map(|c| values[c..].iter().step_by(3).copied().collect()).collect();
            let section = true_section([&planes[0], &planes[1], &planes[2]], cols, rows, seeds);
            let layers = decode_true(&section, MERRILL, (cols, rows), usize::MAX).unwrap();
            prop_assert_eq!(layers.data, values.iter().map(|&v| v as u16).collect::<Vec<_>>());
            prop_assert!(layers.top.is_none());
        }

        #[test]
        fn quattro_expansion_keeps_flat_layers_flat(
            low in proptest::array::uniform2(0u16..16384),
            top in 0u16..16384,
            k in proptest::array::uniform2(0.1f32..4.0),
        ) {
            let (w, h) = (3, 2);
            let layers = Layers { width: w, height: h, data: [low[0], low[1], 0].repeat(w * h), top: None };
            let out = expand_quattro(&layers, (2 * w, &vec![top; 4 * w * h]), k);
            prop_assert_eq!(out, [low[0], low[1], top].repeat(4 * w * h));
        }
    }

    /// A Huffman section of `rows` rows of `diffs` (three per pixel), coded with 2-bit
    /// codes for the differences -3, 5, 0 and 100.
    fn huffman_section(rows: &[Vec<i16>], cols: usize) -> Vec<u8> {
        let values: [i16; 4] = [-3, 5, 0, 100];
        let mut s = section_header(IMAGE, [3, 6, cols as u32, rows.len() as u32, 0]);
        let mut mapping = vec![0u8; 2 << 10];
        let mut table = vec![0u8; 4 << 10];
        for (i, v) in values.iter().enumerate() {
            mapping[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
            table[4 * i..4 * i + 4].copy_from_slice(&((2u32 << 27) | i as u32).to_le_bytes());
        }
        s.extend(mapping);
        s.extend(table);
        let mut data = Vec::new();
        let mut offsets = Vec::new();
        for row in rows {
            offsets.extend((data.len() as u32).to_le_bytes());
            let mut w = Writer::default();
            for d in row {
                w.put(values.iter().position(|v| v == d).unwrap() as u32, 2);
            }
            data.extend(w.bytes);
        }
        s.extend(data);
        s.extend(offsets);
        s
    }

    #[gtest]
    fn huffman_layers_accumulate_per_row_and_lift_by_the_lowest() {
        let section = huffman_section(&[vec![-3, 5, 100, -3, -3, 0], vec![5, 5, 5, 5, 5, 100]], 2);
        let layers = decode_huffman(&section, (2, 2), 0, usize::MAX).unwrap();
        // Sums -3 5 100, -6 2 100 / 5 5 5, 10 10 105, lifted by 6.
        expect_that!(
            layers.data,
            eq(&vec![3, 11, 106, 0, 8, 106, 11, 11, 11, 16, 16, 111])
        );
    }

    #[gtest]
    fn uncoded_huffman_layers_map_each_ten_bit_code() {
        let mut section = vec![0; SECTION_HEADER];
        let mut map = [0i16; 1 << 10];
        (map[1], map[2], map[5]) = (7, -3, 100);
        section.extend(map.iter().flat_map(|v| v.to_le_bytes()));
        let px = |c: [u32; 3]| (c[0] | c[1] << 10 | c[2] << 20).to_le_bytes();
        // Rows of 12 bytes: two pixels and 4 of padding.
        for row in [[[1, 2, 5], [1, 1, 0]], [[5, 5, 5], [2, 2, 2]]] {
            section.extend(row.into_iter().flat_map(px));
            section.extend([0xee; 4]);
        }
        let layers = decode_huffman(&section, (2, 2), 12, usize::MAX).unwrap();
        // Sums 7 -3 100, 14 4 100 / 100 100 100, 97 97 97, lifted by 3.
        expect_that!(
            layers.data,
            eq(&vec![10, 0, 103, 17, 7, 103, 103, 103, 103, 100, 100, 100])
        );
        section.truncate(section.len() - 5);
        expect_that!(
            decode_huffman(&section, (2, 2), 12, usize::MAX)
                .err()
                .unwrap()
                .to_string(),
            contains_substring("damaged")
        );
    }

    #[rstest]
    #[case::cut_short(0, "ends early")]
    fn huffman_refusals(#[case] stride: u32, #[case] message: &str) {
        let section = huffman_section(&[vec![-3, 5, 100]], 1);
        let err = decode_huffman(&section, (2, 1), stride, usize::MAX)
            .err()
            .unwrap();
        assert_that!(err.to_string(), contains_substring(message));
    }

    #[gtest]
    fn codes_refuse_overlong_codes_and_codes_not_in_the_table() {
        expect_that!(
            Codes::new([(33, 0, 0)]).err().unwrap().to_string(),
            contains_substring("longer than 32")
        );
        let codes = Codes::new([(2, 0b01, 7), (14, 0b11_0000_0000_0000, 9)]).unwrap();
        let bytes = [0b0111_0000, 0, 0, 0];
        let mut bits = Bits::new(&bytes);
        expect_that!(codes.get(&mut bits).unwrap(), eq(7));
        expect_that!(codes.get(&mut bits).unwrap(), eq(9));
        let mut zeros = Bits::new(&[0; 4]);
        expect_that!(
            codes.get(&mut zeros).err().unwrap().to_string(),
            contains_substring("outside")
        );
    }

    #[gtest]
    fn camf_refuses_unknown_types_and_empty_coded_blocks() {
        let unknown = section_header(CAMF, [3, 0, 0, 0, 0]);
        expect_that!(
            Camf::parse(&unknown).err().unwrap().to_string(),
            contains_substring("type 3")
        );
        let empty = section_header(CAMF, [5, 0, 0, 0, 0]);
        expect_that!(
            Camf::parse(&empty).err().unwrap().to_string(),
            contains_substring("damaged")
        );
    }

    #[gtest]
    fn camf_type_5_accumulates_bytes_from_its_bias() {
        let mut w = Writer::default();
        for d in [3, -1, 120] {
            put_diff(&mut w, d);
        }
        let mut s = section_header(CAMF, [5, 3, 40, 0, 0]);
        let mut data = true_table();
        data.resize(32, 0);
        data.extend(w.bytes);
        s.extend(data);
        expect_that!(Camf::parse(&s).unwrap().data, eq(&vec![43, 42, 162]));
    }

    /// A Merrill-type file: 8 x 6, row 0 dark, the image 1 to 4 across and down.
    fn merrill() -> Vec<u8> {
        let (cols, rows) = (8, 6);
        let plane = |c: i32| -> Vec<i32> {
            (0..cols * rows)
                .map(|i| {
                    if i < cols {
                        30 + c
                    } else {
                        1000 + 37 * (i % cols) as i32 + 101 * (i / cols) as i32 + 7 * c
                    }
                })
                .collect()
        };
        let (p0, p1, p2) = (plane(0), plane(1), plane(2));
        let image = true_section([&p0, &p1, &p2], cols, rows, [512, 512, 512]);
        let camf = camf_section(&[
            uints("KeepImageArea", &[4], &[0, 0, 7, 5]),
            uints("ActiveImageArea", &[4], &[1, 1, 6, 4]),
            uints("DarkShieldTop", &[4], &[0, 0, 7, 0]),
            matrix("ImageDepth", 6, &[1], 12u16.to_le_bytes().to_vec()),
            uints("WhiteBalance", &[1], &[2]),
            props("WhiteBalanceGains", &[("Sunlight", "SunGain")]),
            floats("SunGain", &[3], &[2.0, 1.0, 0.5]),
            props("WhiteBalanceColorCorrections", &[("Sunlight", "SunCC")]),
            floats(
                "SunCC",
                &[3, 3],
                &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            ),
            floats("CaptureISO", &[1], &[400.0]),
            floats("SensorISO", &[1], &[100.0]),
        ]);
        x3f(&[camf, image])
    }

    #[gtest]
    fn a_merrill_file_decodes_with_its_shield_black_and_camf_colour() {
        let raw = decode_within(&merrill(), usize::MAX).unwrap();
        expect_that!((raw.width, raw.height, raw.cpp), eq((8, 6, 3)));
        expect_that!(raw.data[..3], eq(&[30, 31, 32]));
        expect_that!(raw.data[3 * (8 + 1)..3 * (8 + 2)], eq(&[1138, 1145, 1152]));
        expect_that!(raw.active_area, eq((1, 1, 6, 4)));
        expect_that!(raw.black.levels, eq(&vec![30.0, 31.0, 32.0]));
        expect_that!(raw.white, eq([4095.0; 3]));
        expect_that!(raw.neutral, eq([0.5, 1.0, 2.0]));
        expect_that!(raw.exposure, eq(2.0));
        let srgb = color::mul(&raw.xyz_to_cam.unwrap(), &color::XYZ_FROM_SRGB);
        for (r, row) in srgb.iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                expect_that!(v, near(if r == c { 1.0 } else { 0.0 }, 1e-5));
            }
        }
    }

    #[rstest]
    #[case::no_directory(b"FOVb and nothing else".to_vec(), "directory is damaged")]
    #[case::no_raw(x3f(&[camf_section(&[])]), "no raw image")]
    #[case::no_camf(x3f(&[true_section([&[0; 4], &[0; 4], &[0; 4]], 2, 2, [0; 3])]), "no CAMF")]
    fn decode_refusals(#[case] file: Vec<u8>, #[case] message: &str) {
        assert!(is_x3f(&file));
        let err = decode_within(&file, usize::MAX).err().unwrap();
        assert_that!(err.to_string(), contains_substring(message));
    }
}
