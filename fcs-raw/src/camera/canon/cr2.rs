//! Canon's TIFF-based raws: CR2, and the EOS-1D and 1Ds's TIF.

use crate::camera::ycc::ycc_rgb;
use crate::camera::{Image, maker_note_ifd, masked_black, strips};
use crate::codecs::jpeg::{self, lossless_frame};
use crate::geometry;
use crate::tiff::tags::*;
use crate::tiff::{Ifd, Tiff};
use crate::{Error, Result};
use rayon::prelude::*;

pub(crate) const CR2_SLICES: u16 = 50752;
pub(crate) const CANON_SENSOR_INFO: u16 = 0x00e0;
/// Where the EOS-1D and 1Ds TIF keep their lossless JPEG, in the maker note.
pub(crate) const CANON_RAW_DATA: u16 = 0x0081;

/// Canon CR2: the raw image is IFD3's lossless JPEG, cut into vertical slices that follow
/// one another in the stream (tag 0xc640: the count of full slices, their width, and the
/// last one's width). The maker note's SensorInfo gives the area the sensor exposes.
pub(crate) fn image(tiff: &Tiff, chain: &[Ifd], max_pixels: usize) -> Result<Image> {
    let raw = chain.get(3).ok_or("CR2 has no raw image directory")?;
    if tiff.uint_or(raw, COMPRESSION, 0)? != OLD_JPEG {
        return Err(Error::Unsupported(
            "CR2 raw image is not lossless JPEG".into(),
        ));
    }
    let stream = strips(tiff, raw)?;
    let slices = tiff.get(raw, CR2_SLICES)?.unwrap_or_default();
    lossless(tiff, &chain[0], &stream, &slices, max_pixels)
}

/// The EOS-1D and 1Ds write TIF: the maker note points at a lossless JPEG whose rows are
/// each two sensor rows, as one CR2 slice the width of a JPEG row's samples a component.
pub(crate) fn tif(tiff: &Tiff, ifd0: &Ifd, max_pixels: usize) -> Result<Image> {
    let none = "Canon file has no raw image fcs-raw can find";
    let at = maker_note_ifd(tiff, ifd0)
        .and_then(|note| tiff.uint(&note, CANON_RAW_DATA).ok())
        .ok_or(none)? as usize;
    let stream = tiff.bytes.get(at..).ok_or(none)?;
    let (_, jw, _, _) = lossless_frame(stream).ok_or(none)?;
    lossless(tiff, ifd0, stream, &[0.0, jw as f64, jw as f64], max_pixels)
}

/// A Canon lossless JPEG cut into `slices` (count, width, last width), whole if none.
pub(crate) fn lossless(
    tiff: &Tiff,
    ifd0: &Ifd,
    stream: &[u8],
    slices: &[f64],
    max_pixels: usize,
) -> Result<Image> {
    let (jh, jw, comps, luma) =
        lossless_frame(stream).ok_or("CR2 raw image has no lossless JPEG frame")?;
    let widths: Vec<usize> = match slices[..] {
        [n, w, last] if (0.0..64.0).contains(&n) && w > 0.0 => {
            let mut v = vec![w as usize; n as usize];
            v.push(last as usize);
            v
        }
        _ => vec![jw * comps],
    };
    // The widths come from the file: a wrapped sum could pass the tiling check below.
    let width = widths
        .iter()
        .try_fold(0usize, |a, &w| a.checked_add(w))
        .ok_or("CR2 slices are too wide")?;
    let total = jh
        .checked_mul(jw * comps)
        .ok_or_else(|| Error::TooLarge("CR2 is too large".into()))?;
    if total > max_pixels {
        return Err(Error::TooLarge(format!(
            "CR2 frame of {jw}x{jh}x{comps} is too large"
        )));
    }
    if width == 0 || total % width != 0 {
        return Err(
            format!("CR2 slices of {widths:?} do not tile a {jw}x{jh}x{comps} frame").into(),
        );
    }
    let height = total / width;
    if total / 8 > stream.len() {
        return Err("CR2 claims more samples than its data can hold".into());
    }
    if luma == 1
        && let Some(data) = in_slices(stream, &widths, width, total)
    {
        return whole_frame(tiff, ifd0, data, width, height);
    }
    let samples = jpeg::decode_lossless(stream, total..=total, false)?;
    // Slice by slice, each its rows top to bottom, back into the image's rows.
    let mut starts = Vec::with_capacity(widths.len());
    let mut at = 0;
    for &sw in &widths {
        starts.push(at);
        at += sw * height;
    }
    let mut data = vec![0u16; total];
    data.par_chunks_exact_mut(width)
        .enumerate()
        .for_each(|(y, row)| {
            let mut x0 = 0;
            for (&sw, &start) in widths.iter().zip(&starts) {
                row[x0..x0 + sw].copy_from_slice(&samples[start + y * sw..][..sw]);
                x0 += sw;
            }
        });
    if luma > 1 {
        let (data, w, h) = ycc_rgb(&data, width / comps, height, luma);
        return Ok(Image {
            width: w,
            height: h,
            data,
            cfa: None,
            hint: None,
            area: (0, 0, w as u32, h as u32),
            crop: (0, 0, w as u32, h as u32),
            black: None,
            white: None,
        });
    }
    whole_frame(tiff, ifd0, data, width, height)
}

/// The image of an undamaged stream, slice by slice, each its rows top to bottom, put where it
/// belongs as it is read.
pub(crate) fn in_slices(
    stream: &[u8],
    widths: &[usize],
    width: usize,
    total: usize,
) -> Option<Vec<u16>> {
    // No camera's are narrow, and each row of each is kept track of.
    widths.iter().all(|&w| w >= 64).then_some(())?;
    let mut data = vec![0u16; total];
    let mut slices: Vec<Vec<&mut [u16]>> = Vec::new();
    slices.resize_with(widths.len(), || Vec::with_capacity(total / width));
    for mut row in data.chunks_exact_mut(width) {
        for (slice, &w) in slices.iter_mut().zip(widths) {
            slice.push(row.split_off_mut(..w)?);
        }
    }
    jpeg::lossless_into(stream, total, slices.into_iter().flatten())?;
    Some(data)
}

/// What a CR2's maker note says of its whole frame's samples.
pub(crate) fn whole_frame(
    tiff: &Tiff,
    ifd0: &Ifd,
    data: Vec<u16>,
    width: usize,
    height: usize,
) -> Result<Image> {
    let (area, black) = match maker_note_ifd(tiff, ifd0)
        .and_then(|note| tiff.get(&note, CANON_SENSOR_INFO).ok()?)
    {
        Some(info) if info.len() > 8 => {
            let [left, top, right, bottom] = [info[5], info[6], info[7], info[8]].map(|v| v as u32);
            let area = geometry::active_area(
                width as u32,
                height as u32,
                top,
                left,
                bottom + 1,
                right + 1,
            )
            .unwrap_or((0, 0, width as u32, height as u32));
            (area, masked_black(&data, width, area))
        }
        _ => ((0, 0, width as u32, height as u32), None),
    };
    Ok(Image {
        width,
        height,
        data,
        cfa: None,
        hint: None,
        area,
        crop: (0, 0, area.2, area.3),
        black,
        white: None,
    })
}
