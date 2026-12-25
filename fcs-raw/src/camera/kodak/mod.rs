//! Kodak's compressed DCR (compression 65000), and the DC120's rotated rows.

mod lines;
pub(crate) mod radc;
mod radc_lines;

use crate::camera::{Image, Packing, filter_letters, headerless::dark_edges, strips, unpack_as};
use crate::tiff::tags::*;
use crate::tiff::{Ifd, Tiff};
use crate::{Error, Result};

/// Kodak's private directory, and the linearisation curve in it.
pub(crate) const KODAK_IFD: u16 = 0x8290;
pub(crate) const KODAK_CURVE: u16 = 0x90d;

pub(crate) const KDC_WIDTH: u16 = 0xfa13;
pub(crate) const KDC_HEIGHT: u16 = 0xfa14;
pub(crate) const KDC_FILTER: u16 = 0xfa15;

/// Compression 65000: each row in blocks of up to 256 samples, read on from one block to the
/// next. A block opens with a 4-bit length per sample (rounded up to four samples), two to a
/// byte, low half first. If any length exceeds 12 the block is stored: every eight samples
/// as six 16-bit words in the file's byte order, whose low 12 bits are six samples and whose
/// top nibbles make the other two. Otherwise the differences follow, low bits first in
/// 16-bit big-endian words (two bytes on their own first when the rounded count is not a
/// multiple of eight), signed as lossless JPEG signs them, each added to the last sample of
/// its column parity in the block.
pub(crate) fn decode_65000(data: &[u8], w: usize, h: usize, little: bool) -> Result<Vec<u16>> {
    // Proved in camera/kodak/lines.rs.
    crate::camera::kodak::lines::decode_65000(data, w, h, little)
        .map_err(|_| "Kodak RAW data ends early".into())
}

/// The DC120's sensor: 848 by 976 pixels, a byte each, under a directory that says
/// 1280 by 960 (its pixels are half again as wide as tall).
pub(crate) const DC120: (usize, usize) = (848, 976);

/// The DC120's rows are each stored turned left by a multiple of the row's number, the
/// multiplier going by the row's place in fours (measured against LibRaw's reading).
pub(crate) fn dc120(data: &[u8]) -> Option<Vec<u16>> {
    const TURN: [usize; 4] = [50, 20, 25, 120];
    let (w, h) = DC120;
    let rows = data.get(..w * h)?.chunks_exact(w);
    let mut out = Vec::with_capacity(w * h);
    for (y, row) in rows.enumerate() {
        let turn = TURN[y % 4] * y % w;
        out.extend((0..w).map(|x| u16::from(row[(x + w - turn) % w])));
    }
    Some(out)
}

/// Kodak's DCS 460 and EOS DCS write companded 8-bit samples: the largest uncompressed
/// greyscale image, each sample the level IFD0's 256-entry GrayResponseCurve gives it.
pub(crate) fn companded(tiff: &Tiff, ifds: &[Ifd], max_pixels: usize) -> Result<Image> {
    let field = |ifd: &Ifd, tag, default| tiff.uint_or(ifd, tag, default).unwrap_or(0) as usize;
    let raw = ifds
        .iter()
        .filter(|ifd| {
            field(ifd, COMPRESSION, UNCOMPRESSED) == UNCOMPRESSED as usize
                && field(ifd, PHOTOMETRIC, 0) == 1
                && field(ifd, SAMPLES_PER_PIXEL, 1) == 1
                && field(ifd, BITS_PER_SAMPLE, 0) == 8
        })
        .max_by_key(|ifd| field(ifd, IMAGE_WIDTH, 0).saturating_mul(field(ifd, IMAGE_LENGTH, 0)))
        .ok_or("companded TIFF has no greyscale image")?;
    let (w, h) = (field(raw, IMAGE_WIDTH, 0), field(raw, IMAGE_LENGTH, 0));
    if w == 0 || h == 0 || w.saturating_mul(h) > max_pixels {
        return Err(Error::size("companded TIFF", w, h, max_pixels));
    }
    let curve: Vec<u16> = tiff
        .need(&ifds[0], GRAY_RESPONSE_CURVE)?
        .iter()
        .map(|&v| v.clamp(0.0, 65535.0) as u16)
        .collect();
    let bytes = strips(tiff, raw)?;
    let data: Vec<u16> = bytes
        .get(..w * h)
        .ok_or("companded TIFF is shorter than its pixels")?
        .iter()
        .map(|&b| curve[usize::from(b)])
        .collect();
    // The outer columns are masked (two a side on the DCS 460 and EOS DCS 3).
    let area = dark_edges(&data, w, h);
    Ok(Image {
        width: w,
        height: h,
        data,
        cfa: None,
        hint: None,
        area,
        crop: (0, 0, area.2, area.3),
        black: None,
        white: curve.last().map(|&v| f32::from(v)),
    })
}

/// Kodak's later KDCs (P712 to Z1015) hold 12-bit samples, most significant bits first, in
/// no directory: they follow the last of the header's directories and the values they
/// point at, and 16 bytes nothing points at after the first sub-directory's, then any 0xFF
/// padding.
pub(crate) fn kdc_packed(tiff: &Tiff, ifd0: &Ifd, max_pixels: usize) -> Result<Image> {
    let kdc_at = tiff.uint(ifd0, KDC_IFD)? as usize;
    let kdc = tiff.ifd(kdc_at)?;
    let (w, h) = (
        tiff.uint(&kdc, KDC_WIDTH)? as usize,
        tiff.uint(&kdc, KDC_HEIGHT)? as usize,
    );
    if w == 0 || h == 0 || w.saturating_mul(h) > max_pixels {
        return Err(Error::size("Kodak KDC", w, h, max_pixels));
    }
    let sub = tiff.uint(ifd0, SUB_IFDS)? as usize;
    let mut end = tiff.ifd_end(sub, &tiff.ifd(sub)?) + 16;
    end = end.max(tiff.ifd_end(tiff.first_ifd, ifd0));
    end = end.max(tiff.ifd_end(kdc_at, &kdc));
    if let Ok(at) = tiff.uint(ifd0, EXIF_IFD) {
        end = end.max(tiff.ifd_end(at as usize, &tiff.ifd(at as usize)?));
    }
    let pad = tiff
        .bytes
        .get(end..)
        .unwrap_or_default()
        .iter()
        .take_while(|&&b| b == 0xff)
        .count();
    let body = tiff.bytes.get(end + pad..).unwrap_or_default();
    let stride = Packing::Msb
        .row_bytes(w, 12)
        .ok_or_else(|| Error::TooLarge("Kodak KDC is too large".into()))?;
    let data = unpack_as(body, w, h, 12, Packing::Msb, stride, "Kodak KDC")?;
    // A hint: the Z981's and Z990's letters are wrong, and the P712's preview is grey.
    let hint = tiff.bytes_of(&kdc, KDC_FILTER)?.and_then(filter_letters);
    Ok(Image {
        width: w,
        height: h,
        data,
        cfa: None,
        hint,
        area: (0, 0, w as u32, h as u32),
        crop: (0, 0, w as u32, h as u32),
        black: None,
        white: Some(4095.0),
    })
}

/// The `w`x`h` samples of a directory of compression 65000, and their white when a curve in
/// Kodak's own directory gives it.
pub(crate) fn samples(
    tiff: &Tiff,
    ifd0: &Ifd,
    raw: &Ifd,
    w: usize,
    h: usize,
) -> Result<(Vec<u16>, Option<f32>)> {
    let mut data = decode_65000(&strips(tiff, raw)?, w, h, tiff.little)?;
    // Samples index the curve in Kodak's own directory, when it has one.
    let curve = tiff
        .uint(ifd0, KODAK_IFD)
        .ok()
        .and_then(|at| tiff.ifd(at as usize).ok())
        .and_then(|ifd| tiff.get(&ifd, KODAK_CURVE).ok().flatten())
        .filter(|c| !c.is_empty());
    let Some(curve) = curve else {
        return Ok((data, None));
    };
    let curve: Vec<u16> = curve
        .iter()
        .map(|&v| v.clamp(0.0, 65535.0) as u16)
        .collect();
    let last = curve[curve.len() - 1];
    for v in &mut data {
        *v = curve.get(usize::from(*v)).copied().unwrap_or(last);
    }
    Ok((data, Some(f32::from(last))))
}

/// A DC120's image, when a Kodak directory holds one: 8-bit samples of exactly its size.
pub(crate) fn dc120_image(tiff: &Tiff, raw: &Ifd) -> Result<Option<Image>> {
    let (w, h) = DC120;
    if tiff.uint_or(raw, BITS_PER_SAMPLE, 0)? != 8 {
        return Ok(None);
    }
    let stored = strips(tiff, raw)?;
    if stored.len() != w * h {
        return Ok(None);
    }
    // shortcut: its pixels are 1.53 times as wide as tall and are shown square, until
    // Raw carries a pixel aspect.
    Ok(Some(Image {
        width: w,
        height: h,
        data: dc120(&stored).ok_or("Kodak DC120 is short")?,
        cfa: None,
        hint: None,
        area: (0, 0, w as u32, h as u32),
        crop: (0, 0, w as u32, h as u32),
        black: None,
        white: Some(255.0),
    }))
}

#[cfg(test)]
pub(crate) mod tests {
    /// A 32x8 little-endian stream for the fuzzer's seeds.
    pub(crate) fn fuzz_strip() -> Vec<u8> {
        let samples: Vec<u16> = (0..256).map(|i| 4000 + i % 32 * 9).collect();
        encode(&samples, 32, &[false], true)
    }

    use super::*;
    use googletest::prelude::*;
    use proptest::prelude::*;

    #[gtest]
    fn dc120_rows_are_turned_back() {
        let (w, h) = DC120;
        // Each row's samples count up from its own start, stored turned left.
        let mut data = vec![0u8; w * h];
        for y in [0, 1, 2, 3, 34, 975] {
            let turn = [50, 20, 25, 120][y % 4] * y % w;
            for x in 0..w {
                data[y * w + (x + w - turn) % w] = (x % 251) as u8;
            }
        }
        let out = dc120(&data).unwrap();
        for y in [0, 1, 2, 3, 34, 975] {
            let want: Vec<u16> = (0..w).map(|x| (x % 251) as u16).collect();
            expect_that!(out[y * w..(y + 1) * w], eq(&want[..]));
        }
        expect_that!(dc120(&data[1..]), none());
    }

    /// Code rows as compression 65000, storing block `k` whole when `stored[k % len]`.
    fn encode(samples: &[u16], w: usize, stored: &[bool], little: bool) -> Vec<u8> {
        let mut data = Vec::new();
        let mut k = 0;
        for row in samples.chunks(w) {
            for block in row.chunks(256) {
                let size = block.len().next_multiple_of(4);
                let mut padded = block.to_vec();
                padded.resize(size.next_multiple_of(8), 0);
                if stored[k % stored.len()] {
                    for e in padded.chunks(8) {
                        let words: Vec<u16> = (0..6)
                            .map(|j| e[2 + j] | (e[j % 2] >> (8 - 4 * (j as u16 / 2)) & 15) << 12)
                            .collect();
                        for v in words {
                            data.extend(if little {
                                v.to_le_bytes()
                            } else {
                                v.to_be_bytes()
                            });
                        }
                    }
                } else {
                    let mut pred = [0i32; 2];
                    let diffs: Vec<i32> = (0..size)
                        .map(|i| {
                            let v = i32::from(padded[i]);
                            let d = v - pred[i & 1];
                            pred[i & 1] = v;
                            d
                        })
                        .collect();
                    let lens: Vec<u32> = diffs
                        .iter()
                        .map(|d| 32 - d.unsigned_abs().leading_zeros())
                        .collect();
                    data.extend(lens.chunks(2).map(|p| (p[0] | p[1] << 4) as u8));
                    let mut bits = Vec::new();
                    for (&d, &n) in diffs.iter().zip(&lens) {
                        let v = if d < 0 { d + (1 << n) - 1 } else { d } as u32;
                        bits.extend((0..n).map(|b| v >> b & 1));
                    }
                    let mut rest = &bits[..];
                    if size % 8 == 4 {
                        let (head, tail) = rest.split_at(16.min(rest.len()));
                        let v = head.iter().enumerate().fold(0u32, |a, (b, &x)| a | x << b);
                        data.extend([(v >> 8) as u8, v as u8]);
                        rest = tail;
                    }
                    for c in rest.chunks(32) {
                        let w = c.iter().enumerate().fold(0u32, |a, (b, &x)| a | x << b);
                        data.extend([(w >> 8) as u8, w as u8, (w >> 24) as u8, (w >> 16) as u8]);
                    }
                }
                k += 1;
            }
        }
        data
    }

    proptest! {
        #[test]
        fn blocks_round_trip(
            w in 1usize..600,
            h in 1usize..3,
            seed in proptest::collection::vec(0u16..4096, 1..40),
            little in any::<bool>(),
        ) {
            let samples: Vec<u16> = (0..w * h).map(|i| seed[(i * 7 + i / 5) % seed.len()]).collect();
            let data = encode(&samples, w, &[false], little);
            prop_assert_eq!(decode_65000(&data, w, h, little).unwrap(), samples);
        }
    }

    #[gtest]
    fn stored_blocks_and_short_data() {
        // A stored block is told apart by a length over 12 among its first bytes: the first
        // byte's low half is the top of the third sample.
        let samples: Vec<u16> = (0..16)
            .map(|i| [0x111, 0x222, 0xeee, 0x333][i % 4])
            .collect();
        let data = encode(&samples, 16, &[true], false);
        expect_that!(data[0] & 15, gt(12));
        expect_that!(decode_65000(&data, 16, 1, false).unwrap(), eq(&samples));
        expect_that!(
            decode_65000(&data[..5], 16, 1, false)
                .unwrap_err()
                .to_string(),
            contains_substring("ends early")
        );
        let coded = encode(&[4000; 300], 300, &[false], true);
        expect_that!(
            decode_65000(&coded[..coded.len() - 1], 300, 1, true)
                .unwrap_err()
                .to_string(),
            contains_substring("ends early")
        );
    }
}
