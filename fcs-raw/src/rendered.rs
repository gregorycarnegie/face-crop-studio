//! Finished pictures that are not camera RAW data: a JPEG under any name (phones have saved
//! them as `.dng`), and Casio's CAM files. They come back as linear RGB that
//! [`Raw::develop`](crate::Raw::develop) turns into the same picture: the sRGB curve undone,
//! no colour matrix, neutral balance and no exposure.

use crate::tiff::Tiff;
use crate::{Black, Error, Raw, Result, Rgb8};

/// True for a JPEG: a start-of-image marker and another marker.
pub(crate) fn is_jpeg(bytes: &[u8]) -> bool {
    bytes.starts_with(&[0xff, 0xd8, 0xff])
}

/// The picture of a JPEG, refusing more than `max_pixels`.
pub(crate) fn jpeg(bytes: &[u8], max_pixels: usize) -> Result<Raw> {
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    let (width, height, pixels) = decoded(bytes, ColorSpace::RGB, max_pixels)?;
    let rgb = Rgb8 {
        width,
        height,
        pixels,
    };
    Ok(linear(&rgb, exif_orientation(bytes).unwrap_or(1)))
}

/// A JPEG's samples in `colours`, with its width and height.
fn decoded(
    bytes: &[u8],
    colours: zune_jpeg::zune_core::colorspace::ColorSpace,
    max_pixels: usize,
) -> Result<(usize, usize, Vec<u8>)> {
    use zune_jpeg::JpegDecoder;
    use zune_jpeg::zune_core::options::DecoderOptions;
    let options = DecoderOptions::default()
        .jpeg_set_out_colorspace(colours)
        .set_max_width(1 << 16)
        .set_max_height(1 << 16);
    let mut decoder = JpegDecoder::new_with_options(std::io::Cursor::new(bytes), options);
    let bad = || Error::from("JPEG does not decode");
    decoder.decode_headers().map_err(|_| bad())?;
    let (width, height) = decoder.dimensions().ok_or_else(bad)?;
    if width == 0 || height == 0 || width.saturating_mul(height) > max_pixels {
        return Err(format!("JPEG has unsupported size {width}x{height}").into());
    }
    let pixels = decoder.decode().map_err(|_| bad())?;
    if pixels.len() != width * height * colours.num_components() {
        return Err(bad());
    }
    Ok((width, height, pixels))
}

/// True for a Casio QV camera's CAM file.
pub(crate) fn is_cam(bytes: &[u8]) -> bool {
    bytes.starts_with(b"\x07\x20MM")
}

/// The picture of a CAM file: after the magic, a count of 16-byte entries (tag, size and
/// padding) and then each entry's data in turn. Tag 12 is a whole JPEG (QV-5000SX); tag 3 is
/// the QV-10 series' own coding.
pub(crate) fn cam(bytes: &[u8], max_pixels: usize) -> Result<Raw> {
    let bad = || Error::from("CAM directory runs past the end of the file");
    let be = |at: usize, n: usize| {
        bytes
            .get(at..at + n)
            .map(|b| b.iter().fold(0usize, |v, &x| v << 8 | usize::from(x)))
            .ok_or_else(bad)
    };
    let count = be(4, 2)?;
    let mut at = 6 + 16 * count;
    for entry in (6..at).step_by(16) {
        let size = be(entry + 2, 4)?;
        let data = bytes.get(at..at.saturating_add(size)).ok_or_else(bad)?;
        at += size;
        match be(entry, 2)? {
            12 => return jpeg(data, max_pixels),
            3 if 320 * 240 <= max_pixels => return Ok(linear(&qv10(data)?, 1)),
            _ => {}
        }
    }
    Err("CAM file holds no picture this decoder reads".into())
}

/// A QV-10 series picture: a count of 3, the byte sizes of three scans, a luma and a chroma
/// quantisation table (64 bytes each, zigzag order), then baseline JPEG scans with the
/// standard Huffman tables of a 480x240 luma plane and 160x120 Cb and Cr planes. Luma
/// pixels are two-thirds as wide as tall, so the picture comes back 320x240.
fn qv10(data: &[u8]) -> Result<Rgb8> {
    let bad = || Error::from("CAM picture does not decode");
    let word = |i: usize| {
        data.get(2 * i..2 * i + 2)
            .map(|b| usize::from(u16::from_be_bytes([b[0], b[1]])))
    };
    if word(0) != Some(3) {
        return Err(bad());
    }
    let tables = data.get(8..136).ok_or_else(bad)?;
    let mut at = 136;
    let mut planes = Vec::new();
    for plane in 0..3 {
        let size = word(1 + plane).ok_or_else(bad)?;
        let scan = data.get(at..at + size).ok_or_else(bad)?;
        at += size;
        let (w, h) = if plane == 0 {
            (480u16, 240u16)
        } else {
            (160, 120)
        };
        let q = &tables[64 * usize::from(plane > 0)..][..64];
        let jpeg = greyscale_jpeg(scan, w, h, q, plane > 0);
        let colours = zune_jpeg::zune_core::colorspace::ColorSpace::Luma;
        planes.push(decoded(&jpeg, colours, usize::from(w) * usize::from(h))?.2);
    }
    let (luma, cb, cr) = (&planes[0], &planes[1], &planes[2]);
    let mut pixels = Vec::with_capacity(320 * 240 * 3);
    for y in 0..240 {
        for x in 0..320 {
            // Display column x sits at luma column 1.5x: between two columns when x is odd.
            let l = |c: usize| f32::from(luma[y * 480 + c]);
            let l = (l(3 * x / 2) + l((3 * x).div_ceil(2))) / 2.0;
            let c = (y / 2) * 160 + x / 2;
            let (b, r) = (f32::from(cb[c]) - 128.0, f32::from(cr[c]) - 128.0);
            let rgb = [
                l + 1.402 * r,
                l - 0.344_136 * b - 0.714_136 * r,
                l + 1.772 * b,
            ];
            pixels.extend(rgb.map(|v| v.round().clamp(0.0, 255.0) as u8));
        }
    }
    Ok(Rgb8 {
        width: 320,
        height: 240,
        pixels,
    })
}

/// A one-component baseline JPEG around an entropy-coded `scan`, quantised by `q`, with no
/// Huffman tables: the decoder supplies the standard ones, the chroma pair when `chroma`.
fn greyscale_jpeg(scan: &[u8], width: u16, height: u16, q: &[u8], chroma: bool) -> Vec<u8> {
    let tables = if chroma { 0x11 } else { 0 };
    let segment = |marker: u8, body: &[u8]| {
        let mut s = vec![0xff, marker];
        s.extend((body.len() as u16 + 2).to_be_bytes());
        s.extend(body);
        s
    };
    let mut frame = vec![8];
    frame.extend(height.to_be_bytes());
    frame.extend(width.to_be_bytes());
    frame.extend([1, 1, 0x11, 0]);
    let mut jpeg = vec![0xff, 0xd8];
    jpeg.extend(segment(0xdb, &[&[0][..], q].concat()));
    jpeg.extend(segment(0xc0, &frame));
    jpeg.extend(segment(0xda, &[1, 1, tables, 0, 63, 0]));
    jpeg.extend(scan);
    jpeg.extend([0xff, 0xd9]);
    jpeg
}

/// The orientation in a JPEG's EXIF segment, if it has one.
fn exif_orientation(jpeg: &[u8]) -> Option<u16> {
    let mut at = 2;
    while jpeg.get(at) == Some(&0xff) {
        let marker = *jpeg.get(at + 1)?;
        let len = usize::from(u16::from_be_bytes([*jpeg.get(at + 2)?, *jpeg.get(at + 3)?]));
        let payload = jpeg.get(at + 4..at + 2 + len)?;
        if marker == 0xe1 && payload.starts_with(b"Exif\0\0") {
            let tiff = Tiff::new(&payload[6..])?;
            let ifd = tiff.ifd(tiff.first_ifd).ok()?;
            let o = tiff.uint_or(&ifd, 274, 1).ok()?;
            return u16::try_from(o).ok().filter(|o| (1..=8).contains(o));
        }
        if marker == 0xda {
            return None;
        }
        at += 2 + len;
    }
    None
}

/// `rgb` (sRGB) as linear samples that develop back to it.
pub(crate) fn linear(rgb: &Rgb8, orientation: u16) -> Raw {
    let curve: Vec<u16> = (0..256)
        .map(|i| {
            let v = f64::from(i) / 255.0;
            let l = if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            };
            (l * 65535.0 + 0.5) as u16
        })
        .collect();
    let (w, h) = (rgb.width, rgb.height);
    Raw {
        width: w,
        height: h,
        cpp: 3,
        data: rgb.pixels.iter().map(|&v| curve[usize::from(v)]).collect(),
        cfa: None,
        active_area: (0, 0, w as u32, h as u32),
        crop: (0, 0, w as u32, h as u32),
        black: Black {
            repeat: (1, 1),
            levels: vec![0.0; 3],
            rows: Vec::new(),
            cols: Vec::new(),
        },
        white: [65535.0; 3],
        neutral: [1.0; 3],
        xyz_to_cam: None,
        hue_sat_map: None,
        look_table: None,
        tone_curve: None,
        exposure: 0.0,
        warp: None,
        orientation,
        partial: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn every_level_develops_back_to_itself() {
        let pixels: Vec<u8> = (0..=255u8).flat_map(|v| [v, 255 - v, v / 2]).collect();
        let rgb = Rgb8 {
            width: 16,
            height: 16,
            pixels: pixels.clone(),
        };
        let back = linear(&rgb, 6).develop().unwrap();
        expect_that!(back.pixels, eq(&pixels));
        expect_that!(linear(&rgb, 6).orientation, eq(6));
    }

    /// Bits as a JPEG scan holds them: padded with ones, any 0xff byte stuffed.
    fn scan(bits: &str) -> Vec<u8> {
        let padded = format!("{bits}{}", "1".repeat((8 - bits.len() % 8) % 8));
        padded
            .as_bytes()
            .chunks(8)
            .flat_map(
                |b| match u8::from_str_radix(std::str::from_utf8(b).unwrap(), 2) {
                    Ok(0xff) => vec![0xff, 0],
                    v => vec![v.unwrap()],
                },
            )
            .collect()
    }

    /// A flat 480x240 luma scan of 144: the first block's DC difference is +16 (category 5,
    /// code 110), each block ends at once (EOB 1010), and the quantiser is 8.
    fn luma_scan() -> Vec<u8> {
        scan(&format!("110100001010{}", "001010".repeat(1799)))
    }

    /// A QV-10 picture of luma 144 and Cr +16 (chroma category 5 is 11110, EOB 00).
    fn qv10_data() -> Vec<u8> {
        let scans = [
            luma_scan(),
            scan(&"0000".repeat(300)),
            scan(&format!("111101000000{}", "0000".repeat(299))),
        ];
        let mut data = vec![0, 3];
        for s in &scans {
            data.extend((s.len() as u16).to_be_bytes());
        }
        data.extend([8; 128]);
        scans.iter().for_each(|s| data.extend(s));
        data
    }

    fn cam_file(entries: &[(u16, &[u8])]) -> Vec<u8> {
        let mut file = b"\x07\x20MM".to_vec();
        file.extend((entries.len() as u16).to_be_bytes());
        for (tag, data) in entries {
            file.extend(tag.to_be_bytes());
            file.extend((data.len() as u32).to_be_bytes());
            file.extend([0; 10]);
        }
        entries.iter().for_each(|(_, data)| file.extend(*data));
        file
    }

    #[gtest]
    fn a_qv10_picture_comes_back_at_its_display_size() -> crate::Result<()> {
        let file = cam_file(&[(1, b"QV-10 series"), (2, &[7; 5616]), (3, &qv10_data())]);
        let rgb = crate::decode(&file)?.develop()?;
        expect_that!((rgb.width, rgb.height), eq((320, 240)));
        // Luma 144 with Cr +16: R 144 + 1.402 * 16, G 144 - 0.714 * 16, B 144.
        for (i, want) in [166.0, 133.0, 144.0].into_iter().enumerate() {
            expect_that!(
                f32::from(rgb.pixels[3 * (240 * 320 - 1) + i]),
                near(want, 1.0)
            );
        }
        Ok(())
    }

    #[gtest]
    fn a_qv5000sx_picture_is_its_embedded_jpeg() -> crate::Result<()> {
        let jpeg = greyscale_jpeg(&luma_scan(), 480, 240, &[8; 64], false);
        let rgb = crate::decode(&cam_file(&[(1, &[0; 46]), (12, &jpeg)]))?.develop()?;
        expect_that!((rgb.width, rgb.height), eq((480, 240)));
        expect_that!(f32::from(rgb.pixels[1000]), near(144.0, 1.0));
        Ok(())
    }

    #[gtest]
    fn refuses_damaged_or_pictureless_cam_files() {
        let good = cam_file(&[(3, &qv10_data())]);
        expect_true!(cam(&good[..good.len() - 1], usize::MAX).is_err());
        expect_true!(cam(&good[..10], usize::MAX).is_err());
        expect_true!(cam(&good, 320 * 240 - 1).is_err());
        expect_true!(cam(&cam_file(&[(2, &[7; 9])]), usize::MAX).is_err());
        let mut two = qv10_data();
        two[1] = 2;
        expect_true!(cam(&cam_file(&[(3, &two)]), usize::MAX).is_err());
        // Scans that end early decode to an error, not a picture of padding.
        let mut short = qv10_data();
        short.truncate(136 + 900);
        short[2..4].copy_from_slice(&900u16.to_be_bytes());
        expect_true!(cam(&cam_file(&[(3, &short)]), usize::MAX).is_err());
    }

    #[gtest]
    fn reads_the_exif_orientation_and_stops_at_the_scan() {
        // SOI, APP1 "Exif" around a big-endian TIFF whose IFD0 says orientation 8, then SOS.
        let mut tiff = b"MM\0*\0\0\0\x08\0\x01".to_vec();
        tiff.extend([0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, 8, 0, 0, 0, 0, 0, 0]);
        let mut app1 = b"Exif\0\0".to_vec();
        app1.extend(&tiff);
        let mut jpeg = vec![0xff, 0xd8, 0xff, 0xe1];
        jpeg.extend(((app1.len() + 2) as u16).to_be_bytes());
        jpeg.extend(&app1);
        jpeg.extend([0xff, 0xda, 0, 2]);
        expect_that!(exif_orientation(&jpeg), some(eq(8)));
        expect_that!(exif_orientation(&[0xff, 0xd8, 0xff, 0xda, 0, 2]), none());
        // A segment running past the end is no orientation, not a panic.
        expect_that!(
            exif_orientation(&[0xff, 0xd8, 0xff, 0xe1, 0xff, 0xff]),
            none()
        );
    }
}
