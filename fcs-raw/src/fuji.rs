//! Fujifilm's RAF: a header naming a JPEG preview, a table of tagged values (sizes, crop,
//! filter) and the raw section, which in all but the oldest files is a TIFF whose
//! directory 0xF000 describes the samples.

use crate::camera::{self, Image};
use crate::tiff::Tiff;
use crate::{Cfa, Raw, Result};

const MAGIC: &[u8] = b"FUJIFILMCCD-RAW ";

const CROP_ORIGIN: u16 = 0x110;
const CROP_SIZE: u16 = 0x111;
const XTRANS: u16 = 0x131;

const RAF_DIRECTORY: u16 = 0xF000;
const RAF_WIDTH: u16 = 0xF001;
const RAF_HEIGHT: u16 = 0xF002;
const RAF_BITS: u16 = 0xF003;
const RAF_OFFSET: u16 = 0xF007;
const RAF_LENGTH: u16 = 0xF008;
const RAF_BLACK: u16 = 0xF00A;

const ORIENTATION: u16 = 274;

pub(crate) fn is_raf(bytes: &[u8]) -> bool {
    bytes.starts_with(MAGIC)
}

fn be32(bytes: &[u8], at: usize) -> Option<usize> {
    Some(u32::from_be_bytes(bytes.get(at..at + 4)?.try_into().ok()?) as usize)
}

/// The header's table: a count, then tag, size and value, all big-endian.
fn tags(table: &[u8]) -> Vec<(u16, &[u8])> {
    let mut out = Vec::new();
    let mut at = 4;
    let n = be32(table, 0).unwrap_or(0).min(1024);
    while out.len() < n {
        let Some(head) = table.get(at..at + 4) else {
            break;
        };
        let tag = u16::from_be_bytes([head[0], head[1]]);
        let size = usize::from(u16::from_be_bytes([head[2], head[3]]));
        let Some(value) = table.get(at + 4..at + 4 + size) else {
            break;
        };
        out.push((tag, value));
        at += 4 + size;
    }
    out
}

/// A tag holding two big-endian u16s.
fn pair(tags: &[(u16, &[u8])], tag: u16) -> Option<(u32, u32)> {
    let (_, v) = tags.iter().find(|(t, _)| *t == tag)?;
    let v = v.get(..4)?;
    Some((
        u32::from(u16::from_be_bytes([v[0], v[1]])),
        u32::from(u16::from_be_bytes([v[2], v[3]])),
    ))
}

/// The orientation in a JPEG's EXIF, or 1.
pub(crate) fn jpeg_orientation(jpeg: &[u8]) -> u32 {
    let mut at = 2;
    while let Some(&[0xFF, marker, hi, lo]) = jpeg.get(at..at + 4) {
        let len = usize::from(u16::from_be_bytes([hi, lo]));
        if marker == 0xE1
            && let Some(seg) = jpeg.get(at + 4..at + 2 + len)
            && let Some(body) = seg.strip_prefix(b"Exif\0\0")
            && let Some(tiff) = Tiff::new(body)
            && let Ok(ifd0) = tiff.ifd(tiff.first_ifd)
        {
            return tiff.uint_or(&ifd0, ORIENTATION, 1).unwrap_or(1);
        }
        if marker == 0xDA {
            break;
        }
        at += 2 + len;
    }
    1
}

pub(crate) fn decode_within(bytes: &[u8], max_pixels: usize) -> Result<Raw> {
    let bad = || "Fujifilm RAF header is damaged";
    let section = |at: usize| -> Option<&[u8]> {
        let (off, len) = (be32(bytes, at)?, be32(bytes, at + 4)?);
        bytes.get(off..off.checked_add(len)?)
    };
    let preview = section(84).filter(|j| j.starts_with(&[0xFF, 0xD8]));
    let table = tags(section(92).ok_or_else(bad)?);
    let raw = section(100).ok_or_else(bad)?;
    if !matches!(raw.get(..2), Some(b"II" | b"MM")) {
        return Err("Fujifilm SuperCCD RAF is not supported yet".into());
    }
    let tiff = Tiff::new(raw).ok_or_else(bad)?;
    let ifd0 = tiff.ifd(tiff.first_ifd)?;
    let dir = tiff.ifd(tiff.uint(&ifd0, RAF_DIRECTORY)? as usize)?;
    let (w, h) = (
        tiff.uint(&dir, RAF_WIDTH)? as usize,
        tiff.uint(&dir, RAF_HEIGHT)? as usize,
    );
    if w == 0 || h == 0 || w.saturating_mul(h) > max_pixels {
        return Err(format!("Fujifilm RAW has unsupported size {w}x{h}").into());
    }
    let bits = tiff.uint(&dir, RAF_BITS)?;
    let (off, len) = (
        tiff.uint(&dir, RAF_OFFSET)? as usize,
        tiff.uint(&dir, RAF_LENGTH)? as usize,
    );
    let samples = raw
        .get(off..off.saturating_add(len).min(raw.len()))
        .ok_or("Fujifilm RAW data lies outside the file")?;
    if samples.len() < w * h * bits as usize / 8 {
        return Err("Fujifilm compressed RAF is not supported yet".into());
    }
    let xtrans = table.iter().any(|(t, _)| *t == XTRANS);
    // Packed samples: most significant first in little-endian 32-bit words, but least
    // significant first in some 12-bit files (X-Pro1), so the two are compared.
    let data = if samples.len() < w * h * 2 && matches!(bits, 12 | 14) {
        let candidates = [camera::Packing::Msb32, camera::Packing::Lsb]
            .map(|p| (p, crate::geometry::row_bytes(w, bits as usize).unwrap_or(0)));
        camera::unpack_among(samples, w, h, bits, "Fujifilm", &candidates, false)?
    } else {
        camera::unpack_choose(samples, w, h, bits, "Fujifilm", !xtrans)?
    };
    let full = (0, 0, w as u32, h as u32);
    let crop = match (pair(&table, CROP_ORIGIN), pair(&table, CROP_SIZE)) {
        (Some((y, x)), Some((ch, cw))) => {
            crate::geometry::default_crop(w as u32, h as u32, x, y, cw, ch).unwrap_or(full)
        }
        _ => full,
    };
    let black = camera::masked_black(&data, w, crop).or_else(|| {
        let v = tiff.get(&dir, RAF_BLACK).ok()??;
        Some([*v.first()?, *v.get(1)?, *v.get(2)?, *v.get(3)?].map(|b| b as f32))
    });
    // X-Trans: the 6x6 pattern from the sensor's corner, stored last cell first.
    let cfa = table.iter().find(|(t, _)| *t == XTRANS).and_then(|(_, p)| {
        let reversed: Vec<u8> = p.iter().rev().copied().collect();
        Cfa::new(6, 6, &reversed)
    });
    let image = Image {
        width: w,
        height: h,
        data,
        cfa,
        hint: None,
        area: full,
        crop,
        black,
        white: None,
    };
    let previews: Vec<&[u8]> = preview.into_iter().collect();
    let orientation = preview.map_or(1, jpeg_orientation);
    Ok(camera::finish(image, &previews, orientation))
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn the_header_table_is_read_until_its_count() {
        let mut t = 3u32.to_be_bytes().to_vec();
        t.extend([0x01, 0x00, 0, 4, 0x0f, 0xae, 0x17, 0x80]);
        t.extend([0x01, 0x10, 0, 2, 7, 8]);
        // The third runs past the end and is dropped.
        t.extend([0x01, 0x11, 0, 9, 1]);
        let got = tags(&t);
        expect_that!(got.len(), eq(2));
        expect_that!(pair(&got, 0x100), some(eq((4014, 6016))));
        expect_that!(pair(&got, CROP_ORIGIN), none());
    }

    #[gtest]
    fn orientation_comes_from_the_previews_exif() {
        // A big-endian TIFF with one entry: orientation 6.
        let mut tiff = b"MM\0\x2a\0\0\0\x08\0\x01".to_vec();
        tiff.extend([0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, 6, 0, 0, 0, 0, 0, 0]);
        let mut app1 = b"Exif\0\0".to_vec();
        app1.extend(&tiff);
        let mut jpeg = vec![0xFF, 0xD8, 0xFF, 0xE1];
        jpeg.extend(((app1.len() + 2) as u16).to_be_bytes());
        jpeg.extend(&app1);
        jpeg.extend([0xFF, 0xDA, 0, 2]);
        expect_that!(jpeg_orientation(&jpeg), eq(6));
        expect_that!(jpeg_orientation(&[0xFF, 0xD8, 0xFF, 0xDA, 0, 2]), eq(1));
    }

    #[gtest]
    fn only_raf_magic_is_taken() {
        expect_that!(is_raf(b"FUJIFILMCCD-RAW 0201"), eq(true));
        expect_that!(is_raf(b"FUJIFILM"), eq(false));
    }
}
