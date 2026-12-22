//! Minolta's MRW: a header of tagged blocks (PRD gives the sizes and packing, TTW is a
//! TIFF with the EXIF), then the samples, big-endian at the sensor's full size.

use crate::camera::{self, Image, Packing};
use crate::tiff::Tiff;
use crate::{Raw, Result};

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
        return Err(format!("Minolta RAW has unsupported size {w}x{h}").into());
    }
    let (bits, packing) = match prd.get(16..19) {
        Some(&[12, 12, 0x59]) => (12, Packing::Msb),
        Some(&[16, 12, 0x52]) => (16, Packing::Be16),
        _ => return Err("Minolta MRW sample layout is not supported yet".into()),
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

#[cfg(test)]
mod tests {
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
