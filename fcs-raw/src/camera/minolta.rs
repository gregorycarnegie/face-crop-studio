//! Minolta's MRW: a header of tagged blocks (PRD gives the sizes and packing, TTW is a
//! TIFF with the EXIF), then the samples, big-endian at the sensor's full size.

use crate::camera::headerless::expand8;
use crate::camera::{self, Image, Packing};
use crate::tiff::Tiff;
use crate::{Cfa, Error, Raw, Result};

const MAGIC: &[u8] = b"\0MRM";
const ORIENTATION: u16 = 274;
const JPEG_OFFSET: u16 = 0x201;
const JPEG_LENGTH: u16 = 0x202;

pub(crate) fn is_mrw(bytes: &[u8]) -> bool {
    bytes.starts_with(MAGIC)
}

fn be16(b: &[u8], at: usize) -> Option<usize> {
    Some(usize::from(u16::from_be_bytes(
        b.get(at..at + 2)?.try_into().ok()?,
    )))
}

fn be32(b: &[u8], at: usize) -> Option<usize> {
    Some(u32::from_be_bytes(b.get(at..at + 4)?.try_into().ok()?) as usize)
}

/// A header block: its three-letter name and its body.
type Block<'a> = ([u8; 3], &'a [u8]);

/// The header's blocks, and where the samples start.
fn blocks(bytes: &[u8]) -> Option<(Vec<Block<'_>>, usize)> {
    let data = be32(bytes, 4)?.checked_add(8)?;
    let mut out = Vec::new();
    let mut at = 8;
    while at + 8 <= data && out.len() < 64 {
        let name = bytes.get(at + 1..at + 4)?.try_into().ok()?;
        let len = be32(bytes, at + 4)?;
        let body = bytes.get(at + 8..(at + 8).checked_add(len)?)?;
        out.push((name, body));
        at += 8 + len;
    }
    Some((out, data))
}

pub(crate) fn decode_within(bytes: &[u8], max_pixels: usize) -> Result<Raw> {
    let bad = || "Minolta MRW header is damaged";
    let (blocks, start) = blocks(bytes).ok_or_else(bad)?;
    let find = |name: &[u8; 3]| blocks.iter().find(|(n, _)| n == name).map(|(_, b)| *b);
    let prd = find(b"PRD").ok_or_else(bad)?;
    let field = |at| be16(prd, at).ok_or_else(bad);
    let (h, w, crop_h, crop_w) = (field(8)?, field(10)?, field(12)?, field(14)?);
    if w == 0 || h == 0 || w.saturating_mul(h) > max_pixels {
        return Err(Error::size("Minolta RAW", w, h, max_pixels));
    }
    let (bits, packing) = match prd.get(16..19) {
        Some(&[12, 12, 0x59]) => (12, Packing::Msb),
        Some(&[16, 12, 0x52]) => (16, Packing::Be16),
        _ => {
            return Err(Error::Unsupported(
                "Minolta MRW sample layout is not supported yet".into(),
            ));
        }
    };
    let samples = bytes.get(start..).ok_or_else(bad)?;
    let stride = if bits == 12 { w * 3 / 2 } else { w * 2 };
    let data = camera::unpack_as(samples, w, h, bits, packing, stride, "Minolta")?;
    // The filter, as the colour of the top-left two: 1 is red then green, 4 green then blue.
    let hint = match be16(prd, 22) {
        Some(1) => Some([0, 1, 1, 2]),
        Some(4) => Some([1, 2, 0, 1]),
        _ => None,
    };
    let full = (0, 0, w as u32, h as u32);
    let crop = (0, 0, crop_w.min(w) as u32, crop_h.min(h) as u32);
    let image = Image {
        width: w,
        height: h,
        data,
        cfa: None,
        hint,
        area: full,
        crop,
        black: None,
        white: Some(4095.0),
    };
    let ttw = find(b"TTW").and_then(Tiff::new);
    let ifd0 = ttw.as_ref().and_then(|t| t.ifd(t.first_ifd).ok());
    let (orientation, preview) = match (&ttw, &ifd0) {
        (Some(t), Some(ifd)) => {
            let jpeg = match (t.uint(ifd, JPEG_OFFSET), t.uint(ifd, JPEG_LENGTH)) {
                (Ok(at), Ok(len)) => t
                    .bytes
                    .get(at as usize..(at as usize).saturating_add(len as usize))
                    .filter(|j| j.starts_with(&[0xFF, 0xD8])),
                _ => None,
            };
            (t.uint_or(ifd, ORIENTATION, 1).unwrap_or(1), jpeg)
        }
        _ => (1, None),
    };
    let previews: Vec<&[u8]> = preview.into_iter().collect();
    Ok(camera::finish(image, &previews, orientation))
}

/// The RD-175's MDC: no header this reads, known by its length. After 512 bytes come its
/// three CCDs' 768-byte lines, read out interleaved: six groups of 82 lines of the odd rows'
/// green then 82 of the red and blue, then six groups of 82 of the even rows' green, and the
/// last row of each apart. Measured against LibRaw's samples.
const RD175_LINE: usize = 768;
const RD175_ROWS: usize = 493;
const RD175_LEN: usize = 512 + 3 * RD175_LINE * 494;

/// File lines of sensor row `k`'s odd-row green, red and blue, and even-row green.
fn rd175_lines(k: usize) -> (usize, usize, usize) {
    if k < 492 {
        let (g, j) = (k % 6, k / 6);
        (g * 164 + j, g * 164 + 82 + j, 984 + g * 82 + j)
    } else {
        (1480, 1478, 1476)
    }
}

/// The RD-175's samples as a GRBG mosaic twice each CCD's size, as LibRaw lays them: the
/// two greens' CCDs sit half a pixel apart diagonally; the third holds red on even columns
/// and blue on odd, doubled where its colour falls in the mosaic and its two neighbours
/// summed where it does not (greens doubled to match).
pub(crate) fn rd175(bytes: &[u8]) -> Option<Raw> {
    if bytes.len() != RD175_LEN {
        return None;
    }
    let line = |r: usize| &bytes[512 + r * RD175_LINE..][..RD175_LINE];
    // Column 0 of each line is not a sample.
    let (w, h) = (2 * (RD175_LINE - 1), 2 * RD175_ROWS);
    let mut data = vec![0u16; w * h];
    for k in 0..RD175_ROWS {
        let (odd, colours, even) = rd175_lines(k);
        let (g2, c, g1) = (line(odd), line(colours), line(even));
        let at = |d: &[u8], i: usize| u32::from(expand8(u16::from(d[i])));
        // At the edges the one neighbour that is a sample stands alone.
        let pick = |red: bool, col: usize| {
            (match (col.is_multiple_of(2) == red, col) {
                (true, _) => at(c, col),
                (false, 1) => at(c, 2),
                (false, _) if col + 1 == RD175_LINE => at(c, col - 1),
                _ => (at(c, col - 1) + at(c, col + 1)) / 2,
            }) as u16
        };
        for j in 0..RD175_LINE - 1 {
            let col = j + 1;
            let (top, bottom) = (2 * k * w + 2 * j, (2 * k + 1) * w + 2 * j);
            data[top] = at(g1, col) as u16;
            data[top + 1] = pick(true, col);
            data[bottom] = pick(false, col);
            data[bottom + 1] = at(g2, col) as u16;
        }
    }
    let full = (0, 0, w as u32, h as u32);
    let image = Image {
        width: w,
        height: h,
        data,
        cfa: Some(Cfa::bayer([1, 0, 2, 1])),
        hint: None,
        area: full,
        crop: full,
        black: Some([0.0; 4]),
        white: Some(f32::from(expand8(255))),
    };
    Some(camera::finish(image, &[], 1))
}

#[cfg(test)]
pub(crate) mod tests {
    pub(crate) fn fuzz_seeds() -> Vec<(&'static str, Vec<u8>)> {
        let mut bytes = header(8, 6, [12, 12, 0x59]);
        bytes.extend([0xAB, 0xC1, 0x23].repeat(24));
        vec![("minolta.mrw", bytes)]
    }

    use super::*;
    use googletest::prelude::*;

    /// An MRW header with a PRD block for `w` x `h` samples in `layout`.
    fn header(w: u16, h: u16, layout: [u8; 3]) -> Vec<u8> {
        let mut prd = b"21860002".to_vec();
        for v in [h, w, h - 2, w - 4] {
            prd.extend(v.to_be_bytes());
        }
        prd.extend(layout);
        prd.extend([0, 0, 0, 0, 1]);
        let mut body = b"\0PRD".to_vec();
        body.extend((prd.len() as u32).to_be_bytes());
        body.extend(prd);
        let mut out = MAGIC.to_vec();
        out.extend((body.len() as u32).to_be_bytes());
        out.extend(body);
        out
    }

    #[gtest]
    fn the_rd175s_lines_are_put_in_their_rows() {
        // Every line holds its own number (mod 251) in each byte.
        let mut bytes = vec![0u8; 512];
        for r in 0..3 * 494 {
            bytes.extend([(r % 251) as u8; RD175_LINE]);
        }
        let raw = rd175(&bytes).unwrap();
        let w = raw.width;
        expect_that!((w, raw.height), eq((1534, 986)));
        let level = |line: usize| expand8((line % 251) as u16);
        for (k, (odd, colours, even)) in [
            (0, (0, 82, 984)),
            (7, (165, 247, 1067)),
            (492, (1480, 1478, 1476)),
        ] {
            let (top, bottom) = (2 * k * w + 10, (2 * k + 1) * w + 10);
            expect_that!(raw.data[top], eq(level(even)));
            expect_that!(raw.data[top + 1], eq(level(colours)));
            expect_that!(raw.data[bottom], eq(level(colours)));
            expect_that!(raw.data[bottom + 1], eq(level(odd)));
        }
        expect_that!(rd175(&bytes[1..]).is_none(), eq(true));
    }

    #[gtest]
    fn reads_the_blocks_up_to_the_samples() {
        let bytes = header(8, 6, [12, 12, 0x59]);
        let (blocks, start) = blocks(&bytes).unwrap();
        expect_that!(blocks.len(), eq(1));
        expect_that!(&blocks[0].0, eq(b"PRD"));
        expect_that!(start, eq(bytes.len()));
    }

    #[gtest]
    fn unpacks_twelve_bit_samples_most_significant_first() {
        let (w, h) = (8u16, 6u16);
        let mut bytes = header(w, h, [12, 12, 0x59]);
        // Pairs of samples 0xABC, 0x123 in three bytes.
        for _ in 0..(w as usize * h as usize / 2) {
            bytes.extend([0xAB, 0xC1, 0x23]);
        }
        let raw = decode_within(&bytes, 1 << 20).unwrap();
        expect_that!((raw.width, raw.height), eq((8, 6)));
        expect_that!(raw.data[..4], eq([0xABC, 0x123, 0xABC, 0x123]));
        // The crop PRD gives, from the corner.
        expect_that!(raw.crop, eq((0, 0, 4, 4)));
    }

    #[gtest]
    fn refuses_other_layouts_and_short_data() {
        expect_that!(
            decode_within(&header(8, 6, [10, 10, 0x59]), 1 << 20),
            err(anything())
        );
        expect_that!(
            decode_within(&header(8, 6, [16, 12, 0x52]), 1 << 20),
            err(anything())
        );
        expect_that!(decode_within(b"\0MRM\0\0\0\x40", 1 << 20), err(anything()));
    }
}
