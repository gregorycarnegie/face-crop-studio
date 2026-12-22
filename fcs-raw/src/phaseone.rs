//! Phase One (and Leaf) IIQ: a TIFF holding a thumbnail, and at byte 8 Phase One's own
//! block, "IIII" and "CwaR", whose directory gives sizes, margins and the samples. Format
//! 0 stores them as 16-bit words; formats 3 ("IIQ L") and 5 ("IIQ S") as rows of
//! variable-length differences, 5 square-root companded.
//!
//! Format semantics from public descriptions, checked bit for bit against LibRaw's output;
//! no code is taken from another decoder.

use crate::camera::{self, Image};
use crate::{Raw, Result};

const BASE: usize = 8;
const MAGIC: &[u8] = b"IIIICwaR";

const FLIP: u32 = 0x100;
const RAW_WIDTH: u32 = 0x108;
const RAW_HEIGHT: u32 = 0x109;
const LEFT: u32 = 0x10a;
const TOP: u32 = 0x10b;
const WIDTH: u32 = 0x10c;
const HEIGHT: u32 = 0x10d;
const FORMAT: u32 = 0x10e;
const DATA: u32 = 0x10f;
const ROWS: u32 = 0x21c;
const BLACK: u32 = 0x21d;

/// The bit lengths a row's unary prefixes choose between, two to a prefix length.
const LENGTHS: [u32; 10] = [8, 7, 6, 9, 11, 10, 5, 12, 14, 13];
/// The length that means a whole 16-bit sample follows.
const LITERAL: u32 = 14;

pub(crate) fn is_iiq(bytes: &[u8]) -> bool {
    bytes.get(BASE..BASE + MAGIC.len()) == Some(MAGIC)
}

fn le32(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        b.get(at..at.checked_add(4)?)?.try_into().ok()?,
    ))
}

/// The directory: tag, then the value (a size and offset for data over four bytes).
struct Directory<'a> {
    bytes: &'a [u8],
    entries: Vec<(u32, u32, u32)>,
}

impl<'a> Directory<'a> {
    fn read(bytes: &'a [u8]) -> Option<Self> {
        let at = BASE.checked_add(le32(bytes, BASE + 8)? as usize)?;
        let n = le32(bytes, at)?.min(4096) as usize;
        let entries = (0..n)
            .map(|i| {
                let e = at + 8 + 16 * i;
                Some((le32(bytes, e)?, le32(bytes, e + 8)?, le32(bytes, e + 12)?))
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Directory { bytes, entries })
    }

    fn value(&self, tag: u32) -> Option<u32> {
        self.entries.iter().find(|e| e.0 == tag).map(|e| e.2)
    }

    /// A tag's data, which starts its offset past the block.
    fn data(&self, tag: u32) -> Option<&'a [u8]> {
        let &(_, size, at) = self.entries.iter().find(|e| e.0 == tag)?;
        let at = BASE.checked_add(at as usize)?;
        self.bytes.get(at..at.checked_add(size as usize)?)
    }
}

/// MSB-first bits in little-endian 32-bit words, reading zeros past the end.
pub(crate) struct Words<'a> {
    data: &'a [u8],
    at: usize,
    buf: u64,
    count: u32,
}

impl<'a> Words<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Words {
            data,
            at: 0,
            buf: 0,
            count: 0,
        }
    }

    /// The next `n` bits (1 to 32), not consumed; zeros past the end.
    pub(crate) fn peek(&mut self, n: u32) -> u32 {
        if self.count < n {
            let word = le32(self.data, self.at).unwrap_or(0);
            self.at += 4;
            self.buf |= u64::from(word) << (32 - self.count);
            self.count += 32;
        }
        (self.buf >> (64 - n)) as u32
    }

    /// Bytes read so far, past the end once the data has run out.
    pub(crate) fn read(&self) -> usize {
        self.at
    }

    pub(crate) fn take(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek(n);
        self.buf <<= n;
        self.count -= n;
        v
    }
}

/// One row of `w` samples coded from `data`: every eight columns a unary prefix per
/// column parity picks a bit length; each sample adds a difference to the last of its
/// parity, or at the literal length replaces it. The last columns are all literal.
fn row(data: &[u8], w: usize) -> Vec<u16> {
    let mut bits = Words::new(data);
    let (mut len, mut pred) = ([0u32; 2], [0i32; 2]);
    let mut out = Vec::with_capacity(w);
    for x in 0..w {
        if x >= w & !7 {
            len = [LITERAL; 2];
        } else if x % 8 == 0 {
            for l in &mut len {
                let mut zeros = 0;
                while zeros < 5 && bits.take(1) == 0 {
                    zeros += 1;
                }
                // A one at once keeps the length; one to five zeros pick from the table.
                if zeros > 0 {
                    *l = LENGTHS[(zeros - 1) * 2 + bits.take(1) as usize];
                }
            }
        }
        let p = &mut pred[x & 1];
        let n = len[x & 1];
        *p = if n == LITERAL {
            bits.take(16) as i32
        } else {
            // A length never chosen (damage) reads nothing and adds nothing.
            *p + bits.take(n) as i32 + 1 - (1 << n.saturating_sub(1))
        };
        out.push((*p).clamp(0, 0xffff) as u16);
    }
    out
}

pub(crate) fn decode_within(bytes: &[u8], max_pixels: usize) -> Result<Raw> {
    let bad = || "Phase One RAW directory is damaged";
    let dir = Directory::read(bytes).ok_or_else(bad)?;
    let need = |tag| dir.value(tag).ok_or_else(bad);
    let (w, h) = (need(RAW_WIDTH)? as usize, need(RAW_HEIGHT)? as usize);
    if w == 0 || h == 0 || w.saturating_mul(h) > max_pixels {
        return Err(format!("Phase One RAW has unsupported size {w}x{h}").into());
    }
    let samples = dir
        .data(DATA)
        .ok_or("Phase One RAW data lies outside the file")?;
    let format = need(FORMAT)?;
    let data = match format {
        0 => camera::unpack_as(samples, w, h, 16, camera::Packing::Le16, w * 2, "Phase One")?,
        3 | 5 => {
            let offsets = dir.data(ROWS).ok_or_else(bad)?;
            let mut out = Vec::with_capacity(w * h);
            for y in 0..h {
                let at = le32(offsets, y * 4).ok_or_else(bad)? as usize;
                out.extend(row(samples.get(at..).ok_or_else(bad)?, w));
            }
            // 14-bit samples, which LibRaw and the black level count in 16; format 5's
            // under 256 are square roots, the rest (literals) as they are.
            for v in &mut out {
                let s = if format == 5 && *v < 256 {
                    (f64::from(*v) * f64::from(*v) / 3.969 + 0.5) as u32
                } else {
                    u32::from(*v)
                };
                *v = (s << 2).min(0xffff) as u16;
            }
            out
        }
        f => return Err(format!("Phase One RAW format {f} is not supported yet").into()),
    };
    let full = (0, 0, w as u32, h as u32);
    let crop = match (
        dir.value(LEFT),
        dir.value(TOP),
        dir.value(WIDTH),
        dir.value(HEIGHT),
    ) {
        (Some(x), Some(y), Some(cw), Some(ch)) => {
            crate::geometry::default_crop(w as u32, h as u32, x, y, cw, ch).unwrap_or(full)
        }
        _ => full,
    };
    let black = match dir.value(BLACK) {
        Some(b) => Some([b as f32; 4]),
        None => camera::masked_black(&data, w, crop),
    };
    let image = Image {
        width: w,
        height: h,
        data,
        cfa: None,
        hint: None,
        area: full,
        crop,
        black,
        white: Some(65535.0),
    };
    // Phase One's flip counts quarter turns; EXIF names them.
    let orientation = match dir.value(FLIP) {
        Some(1) => 6,
        Some(2) => 3,
        Some(3) => 8,
        _ => 1,
    };
    // The wrapping TIFF holds an RGB thumbnail to fit the colour to.
    let thumbnails = crate::tiff::Tiff::new(bytes)
        .and_then(|t| Some(camera::thumbnails(&t, &[t.ifd(t.first_ifd).ok()?])))
        .unwrap_or_default();
    Ok(camera::finish_with(image, &[], &thumbnails, orientation))
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    /// MSB-first bits packed into little-endian 32-bit words.
    fn words(bits: &str) -> Vec<u8> {
        let mut bits = bits.to_owned();
        while !bits.len().is_multiple_of(32) {
            bits.push('0');
        }
        (0..bits.len() / 32)
            .flat_map(|i| {
                u32::from_str_radix(&bits[i * 32..i * 32 + 32], 2)
                    .unwrap()
                    .to_le_bytes()
            })
            .collect()
    }

    #[gtest]
    fn rows_add_differences_per_parity_and_end_literal() {
        // Ten columns: eight coded, the last two (past the multiple of eight) literal.
        // Prefix "01" + "0" picks length 8 for even columns, "001" + "1" length 9 for odd.
        let mut s = String::from("010") + "0011";
        // Even columns +3 each (stored 3 - 1 + 128), odd +5 (stored 5 - 1 + 256).
        for _ in 0..4 {
            s += &format!("{:08b}", 3 - 1 + 128);
            s += &format!("{:09b}", 5 - 1 + 256);
        }
        s += &format!("{:016b}{:016b}", 1000, 2000);
        let got = row(&words(&s), 10);
        expect_that!(got, eq(&[3, 5, 6, 10, 9, 15, 12, 20, 1000, 2000]));
        // A "1" for both keeps both lengths for the next eight.
        let mut t = s[..s.len() - 32].to_owned() + "11";
        for _ in 0..4 {
            t += &format!("{:08b}", 128); // +1
            t += &format!("{:09b}", 256); // +1
        }
        let got = row(&words(&t), 16);
        expect_that!(got[8..], eq([13, 21, 14, 22, 15, 23, 16, 24]));
    }

    #[gtest]
    fn reads_the_directory_and_refuses_damage() {
        expect_that!(is_iiq(b"II*\0\0\0\0\0IIIICwaR"), eq(true));
        expect_that!(is_iiq(b"II*\0\0\0\0\0IIII"), eq(false));
        // A directory past the end.
        let mut bytes = b"II*\0\0\0\0\0IIIICwaR".to_vec();
        bytes.extend(1000u32.to_le_bytes());
        expect_that!(decode_within(&bytes, 1 << 20), err(anything()));
    }
}
