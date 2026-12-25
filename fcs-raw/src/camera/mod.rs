//! Camera makers' own RAW formats, as far as they are TIFF underneath: the raw image's
//! samples, filter, levels and crop from the file's directories and maker notes, and its
//! colour fitted to the camera's own JPEG preview (see `fit`), since these files carry no
//! colour matrix.

pub(crate) mod arri;
pub(crate) mod canon;
mod finish;
pub(crate) mod fuji;
mod hasselblad;
pub(crate) mod headerless;
mod kodak;
mod leaf;
pub(crate) mod light;
pub(crate) mod minolta;
mod nikon;
mod olympus;
mod packing;
mod panasonic;
mod pentax;
pub(crate) mod phaseone;
mod samsung;
pub(crate) mod sigma;
mod sony;
#[cfg(test)]
pub(crate) mod tests;
mod ycc;

pub(crate) use finish::{finish, finish_fitted, finish_with, masked_black, shifted};
pub(crate) use packing::{
    Packing, looks_like_noise, rough_score, unpack_among, unpack_as, unpack_choose, unpack_guess,
};

use crate::develop::{DEFAULT_TONE_CURVE, cmyg, fit};
use crate::dng::{self, Layout};
use crate::geometry::{self, Rect};
use crate::tiff::tags::*;
use crate::tiff::{Ifd, Tiff};
use crate::{Cfa, Error, Raw, Result, Rgb8};
use canon::cr2;
use kodak::radc;
use sony::{arw6, srf};
use ycc::{ycc_rgb, ycc_tiles};

pub(crate) const MAKE: u16 = 271;
pub(crate) const MODEL: u16 = 272;
pub(crate) const JPEG_OFFSET: u16 = 513;
pub(crate) const JPEG_LENGTH: u16 = 514;
pub(crate) const EXIF_CFA_PATTERN: u16 = 41730;
pub(crate) const SONY_BLACK_LEVEL: u16 = 0x7310;
pub(crate) const SONY_WHITE_LEVEL: u16 = 0x787f;
/// PackBits, which Pentax and Samsung write on samples that are only packed.
pub(crate) const PACKBITS: u32 = 32773;
pub(crate) const SAMSUNG_WORDS: u32 = 32769;
pub(crate) const SAMSUNG_PACKED: u32 = 32770;
pub(crate) const SAMSUNG_CODED: u32 = 32772;
pub(crate) const KODAK: u32 = 65000;
/// Where Samsung's compressed rows start, as offsets from the strip.
pub(crate) const SAMSUNG_ROWS: u16 = 0xa010;
pub(crate) const YCBCR: u32 = 6;
pub(crate) const NIKON: u32 = 34713;
/// Sony's ARW6 ("Compressed RAW 2"), a wavelet code.
pub(crate) const ARW6: u32 = 32766;
/// Kodak's RADC (the DC40 and DC50), and the bit rate that picks its literal width.
pub(crate) const RADC: u32 = 32867;
pub(crate) const COMPRESSED_BITS_PER_PIXEL: u16 = 0x9102;
pub(crate) const PANA_JPEG: u16 = 0x2e;

/// The raw image before colour: what each format's reader finds.
pub(crate) struct Image {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u16>,
    /// The filter from the file's metadata, when it says.
    pub cfa: Option<Cfa>,
    /// The filter the metadata suggests but that is not trusted over the preview fit.
    pub hint: Option<[u8; 4]>,
    pub area: Rect,
    pub crop: Rect,
    /// Black per filter position (row by row from the area's corner), when the file says.
    pub black: Option<[f32; 4]>,
    pub white: Option<f32>,
}

/// Decode a non-DNG camera RAW file, refusing images over `max_pixels`.
pub(crate) fn decode_within(bytes: &[u8], max_pixels: usize) -> Result<Raw> {
    let tiff = Tiff::new(bytes)
        .ok_or_else(|| Error::Unrecognized("not a RAW format fcs-raw knows".into()))?;
    let chain = chain(&tiff)?;
    let ifd0 = chain.first().ok_or("TIFF has no directories")?;
    let make = text(&tiff, ifd0, MAKE)?;
    let mut ifds = chain.clone();
    for ifd in &chain {
        for at in tiff
            .get(ifd, SUB_IFDS)?
            .unwrap_or_default()
            .into_iter()
            .take(8)
        {
            if let Ok(sub) = tiff.ifd(at as usize) {
                ifds.push(sub);
            }
        }
    }
    // IFD0's, else Leaf's rotation, else the first other directory's (Sinar's STI says it
    // only of the raw).
    let orientation = match tiff.uint_or(ifd0, ORIENTATION, 1)? {
        1 => leaf::rotation(&tiff, ifd0)
            .or_else(|| {
                ifds.iter()
                    .filter_map(|ifd| tiff.uint_or(ifd, ORIENTATION, 1).ok())
                    .find(|&o| o != 1)
            })
            .unwrap_or(1),
        o => o,
    };
    let mut previews = previews(&tiff, &ifds);
    if let Some(picture) = nikon::high_efficiency(&tiff, &ifds, &previews, max_pixels) {
        let orientation = match orientation {
            1..=8 => orientation as u16,
            _ => 1,
        };
        return Ok(Raw {
            orientation,
            ..picture?
        });
    }
    previews.extend(olympus::preview(&tiff, ifd0));
    let thumbnails = thumbnails(&tiff, &ifds);
    let previews = fit::Previews::new(&previews, &thumbnails, &DEFAULT_TONE_CURVE);
    // The preview the colour is fitted to decodes alongside the raw.
    let (image, ()) = rayon::join(
        || {
            if bytes.get(8..10) == Some(b"CR") {
                Ok((cr2::image(&tiff, &chain, max_pixels)?, false))
            } else if tiff.u16_at(2) == Some(0x55) {
                panasonic::image(&tiff, ifd0, &make, max_pixels)
            } else {
                tiff_image(&tiff, &ifds, &make, max_pixels)
            }
        },
        || previews.prefetch(),
    );
    let (image, partial) = image?;
    let raw = finish_fitted(image, &previews, orientation);
    Ok(Raw { partial, ..raw })
}

/// The directories' uncompressed 8-bit RGB thumbnails, for files without a JPEG preview.
pub(crate) fn thumbnails(tiff: &Tiff, ifds: &[Ifd]) -> Vec<Rgb8> {
    ifds.iter()
        .filter_map(|ifd| {
            let field = |tag, default| tiff.uint_or(ifd, tag, default).ok();
            let rgb = field(COMPRESSION, 0)? == UNCOMPRESSED
                && field(PHOTOMETRIC, 0)? == 2
                && field(SAMPLES_PER_PIXEL, 1)? == 3
                && tiff.get(ifd, BITS_PER_SAMPLE).ok()?? == [8.0; 3];
            let (w, h) = (
                field(IMAGE_WIDTH, 0)? as usize,
                field(IMAGE_LENGTH, 0)? as usize,
            );
            // At most a megapixel: a thumbnail, not some RGB main image.
            if !rgb || w == 0 || h == 0 || w * h > 1 << 20 {
                return None;
            }
            let bytes = strips(tiff, ifd).ok()?;
            let pixels = bytes.get(..w * h * 3)?.to_vec();
            Some(Rgb8 {
                width: w,
                height: h,
                pixels,
            })
        })
        .collect()
}

/// IFD0 and the directories chained after it.
fn chain(tiff: &Tiff) -> Result<Vec<Ifd>> {
    let mut out = vec![tiff.ifd(tiff.first_ifd)?];
    let mut at = tiff.first_ifd;
    while out.len() < 16 {
        match tiff.next_ifd(at) {
            Some(next) if next != at => match tiff.ifd(next) {
                Ok(ifd) => {
                    out.push(ifd);
                    at = next;
                }
                Err(_) => break,
            },
            _ => break,
        }
    }
    Ok(out)
}

fn text(tiff: &Tiff, ifd: &Ifd, tag: u16) -> Result<String> {
    let bytes = tiff.bytes_of(ifd, tag)?.unwrap_or_default();
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    Ok(String::from_utf8_lossy(&bytes[..end]).trim().to_owned())
}

/// The maker note's directory, for makers that write it as a plain IFD at its offset
/// with offsets from the start of the file (Canon).
fn maker_note_ifd(tiff: &Tiff, ifd0: &Ifd) -> Option<Ifd> {
    let exif = tiff.ifd(tiff.uint(ifd0, EXIF_IFD).ok()? as usize).ok()?;
    let (at, _) = tiff.bytes_at(&exif, MAKER_NOTE).ok()??;
    tiff.ifd(at).ok()
}

/// The raw image of a TIFF-based file (the largest whose samples are deeper than eight
/// bits), and whether damage cut it short.
fn tiff_image(tiff: &Tiff, ifds: &[Ifd], make: &str, max_pixels: usize) -> Result<(Image, bool)> {
    let size = |ifd: &Ifd| -> (usize, usize) {
        let w = tiff.uint_or(ifd, IMAGE_WIDTH, 0).unwrap_or(0) as usize;
        let h = tiff.uint_or(ifd, IMAGE_LENGTH, 0).unwrap_or(0) as usize;
        (w, h)
    };
    let raw = ifds
        .iter()
        .filter(|ifd| {
            let bits = tiff.uint_or(ifd, BITS_PER_SAMPLE, 0).unwrap_or(0);
            let photometric = tiff.uint_or(ifd, PHOTOMETRIC, 0).unwrap_or(0);
            // Old Olympus raws say RGB but hold one sample a pixel.
            let rgb = photometric == 2 && tiff.uint_or(ifd, SAMPLES_PER_PIXEL, 3).unwrap_or(3) != 1;
            photometric == CFA || (bits > 8 && !rgb)
        })
        // The largest; of equals (pixel-shift frames) the first, the primary one.
        .min_by_key(|ifd| {
            let (w, h) = size(ifd);
            std::cmp::Reverse(w.saturating_mul(h))
        });
    let Some(raw) = raw else {
        return match make {
            "Nikon" => nikon::scan(tiff, ifds, max_pixels),
            "Canon" => cr2::tif(tiff, &ifds[0], max_pixels),
            "SONY" if srf::is_srf(&text(tiff, &ifds[0], MODEL)?) => {
                let (w, h) = size(&ifds[0]);
                srf::image(tiff.bytes, w, h, max_pixels)
            }
            "SONY" => sony::a100(tiff, &ifds[0], max_pixels),
            _ if tiff.uint(&ifds[0], KDC_IFD).is_ok() => {
                kodak::kdc_packed(tiff, &ifds[0], max_pixels)
            }
            _ if tiff
                .get(&ifds[0], GRAY_RESPONSE_CURVE)?
                .is_some_and(|c| c.len() == 256) =>
            {
                kodak::companded(tiff, ifds, max_pixels)
            }
            _ => Err(Error::Unsupported(format!(
                "{make} file has no raw image fcs-raw can find"
            ))),
        }
        .map(|image| (image, false));
    };
    if make.starts_with("Eastman Kodak")
        && let Some(image) = kodak::dc120_image(tiff, raw)?
    {
        return Ok((image, false));
    }
    let (mut w, mut h) = size(raw);
    if w == 0 || h == 0 || w.saturating_mul(h + 8) > max_pixels {
        // The limit less those eight rows, so the refusal is of the same sizes as the check.
        let limit = max_pixels.saturating_sub(w.saturating_mul(8));
        return Err(Error::size(&format!("{make} RAW"), w, h, limit));
    }
    let ycc = tiff.uint_or(raw, PHOTOMETRIC, 0)? == YCBCR;
    // A four-colour (CMYG) filter, and how many colours it repeats across.
    let complementary = match tiff.bytes_of(raw, CFA_PATTERN)? {
        Some(p) if !ycc && p.iter().any(|&c| c > 2) => {
            let across = tiff
                .get(raw, CFA_REPEAT_PATTERN_DIM)?
                .and_then(|d| d.get(1).copied());
            Some((p, across.unwrap_or(2.0) as usize))
        }
        _ => None,
    };
    let bits = tiff.uint_or(raw, BITS_PER_SAMPLE, 16)?;
    let compression = tiff.uint_or(raw, COMPRESSION, UNCOMPRESSED)?;
    let mut pedestal = 0.0; // added to the black level, for samples lifted off zero
    let mut curve_top = None; // the white of samples mapped through a curve
    let mut unit = 1.0; // the samples' scale against the levels the tags give
    let mut partial = false; // damage cut the samples short
    let data = match compression {
        // Older Olympus raws ("IIRS") hold the even rows, then the odd, from the first strip
        // on: their strip byte counts cover only part of it.
        UNCOMPRESSED if make.starts_with("OLYMPUS") && tiff.bytes.get(2..4) == Some(b"RS") => {
            let at = tiff.uint(raw, STRIP_OFFSETS)? as usize;
            olympus::fields(tiff.bytes.get(at..).unwrap_or_default(), w, h)?
        }
        // Olympus marks its compressed strips uncompressed: they are shorter than 12 bits a sample.
        UNCOMPRESSED
            if (make.starts_with("OLYMPUS") || make.starts_with("OM Digital"))
                && strips(tiff, raw)?.len() < w * h * 3 / 2 =>
        {
            olympus::decode(&strips(tiff, raw)?, w, h)?
        }
        UNCOMPRESSED => {
            let data = strips(tiff, raw)?;
            // Too short for the 16 bits the tag says, but long enough for 12 (Olympus E-300).
            let bits = if bits == 16 && (w * h * 3 / 2..w * h * 2).contains(&data.len()) {
                12
            } else {
                bits
            };
            unpack_guess(&data, w, h, bits, make)?
        }
        LOSSLESS_JPEG if let Some(found) = hasselblad::samples(tiff, raw, w, h)? => {
            pedestal = found.1;
            found.0
        }
        LOSSLESS_JPEG if ycc => {
            let layout = Layout::of(tiff, raw, w, h, max_pixels)?;
            let (mcus, luma) = ycc_tiles(tiff, &layout, w, h)?;
            ycc_rgb(&mcus, w / 2, h / (luma / 2), luma).0
        }
        // Leaf's MOS mark their lossless JPEG 99.
        LOSSLESS_JPEG | 99 => {
            let layout = Layout::of(tiff, raw, w, h, max_pixels)?;
            match sony::quad_tiles(tiff, &layout, w, h)? {
                Some(data) => data,
                None => dng::read_tiles(
                    tiff,
                    &layout,
                    w,
                    h,
                    1,
                    LOSSLESS_JPEG,
                    bits,
                    CFA,
                    false,
                    None,
                    None,
                )?,
            }
        }
        NIKON => {
            let samples;
            (samples, partial) = nikon::samples(tiff, &ifds[0], raw, w, h, bits, make)?;
            samples
        }
        // Sony's 32767 is a block code at a byte a pixel, or else 12-bit packing.
        SONY if (w * h..w * (h + 1)).contains(&strips(tiff, raw)?.len()) => {
            sony::blocks(tiff, raw, &ifds[0], w, h)?
        }
        // The whole 768x512 sensor, whatever the tags say (756x504 on the DC50).
        RADC => {
            (w, h) = (768, 512);
            let rate = tiff.get(raw, COMPRESSED_BITS_PER_PIXEL)?;
            curve_top = Some(radc::WHITE);
            radc::decode(
                &strips(tiff, raw)?,
                w,
                h,
                rate.and_then(|r| r.first().copied()).unwrap_or(0.0),
            )?
        }
        // Its samples come out in units of half a 14-bit step (white 32766).
        ARW6 if bits == 14 => {
            unit = 2.0;
            curve_top = Some(16383.0);
            arw6::decode(&strips(tiff, raw)?, w, h)?
        }
        SONY if strips(tiff, raw)?.len() == w * h / 2 * 3 => {
            unpack_guess(&strips(tiff, raw)?, w, h, bits, make)?
        }
        SONY => {
            h += 8;
            sony::decode_columns(&strips(tiff, raw)?, w, h)?
        }
        PENTAX => pentax::samples(tiff, &ifds[0], raw, w, h)?,
        // Samsung's 32773 (PackBits to others) is coded unless the strip holds every sample.
        PACKBITS
            if make.eq_ignore_ascii_case("samsung")
                && strips(tiff, raw)?.len() < w * h * bits as usize / 8 =>
        {
            samsung::decode_v3(
                tiff.bytes
                    .get(tiff.uint(raw, STRIP_OFFSETS)? as usize..)
                    .ok_or("Samsung RAW data lies outside the file")?,
                w,
                h,
                bits,
            )?
        }
        // Pentax and Samsung label plain packed samples PackBits. 32769 holds 16-bit words
        // (Samsung) or padded 12-bit packing (Epson); Samsung's 32770 without a table of
        // row starts, 12-bit packing.
        PACKBITS | SAMSUNG_WORDS => unpack_guess(&strips(tiff, raw)?, w, h, bits, make)?,
        SAMSUNG_PACKED if !raw.has(SAMSUNG_ROWS) => {
            unpack_guess(&strips(tiff, raw)?, w, h, bits, make)?
        }
        SAMSUNG_CODED => samsung::decode_v2(
            tiff.bytes
                .get(tiff.uint(raw, STRIP_OFFSETS)? as usize..)
                .ok_or("Samsung RAW data lies outside the file")?,
            w,
            h,
        )?,
        SAMSUNG_PACKED => {
            // Little-endian, as the coded rows are, even in a big-endian file.
            let table = tiff.uint(raw, SAMSUNG_ROWS)? as usize;
            let starts = crate::tiff::reads::words(tiff.bytes, table, 4, h, true)
                .ok_or("Samsung RAW row table lies outside the file")?;
            let data = tiff
                .bytes
                .get(tiff.uint(raw, STRIP_OFFSETS)? as usize..)
                .ok_or("Samsung RAW data lies outside the file")?;
            samsung::decode_v1(data, &starts, w, h)?
        }
        KODAK => {
            let samples;
            (samples, curve_top) = kodak::samples(tiff, &ifds[0], raw, w, h)?;
            samples
        }
        c => {
            return Err(Error::Unsupported(format!(
                "{make} RAW compression {c} is not supported yet"
            )));
        }
    };
    let data = if leaf::folded(tiff, &ifds[0]) {
        leaf::unfold_rows(&data, w, h)
    } else {
        data
    };
    let area = (0, 0, w as u32, h as u32);
    let crop = match (
        tiff.get(raw, DEFAULT_CROP_ORIGIN)?,
        tiff.get(raw, DEFAULT_CROP_SIZE)?,
    ) {
        (Some(o), Some(s)) if o.len() == 2 && s.len() == 2 => geometry::default_crop(
            w as u32,
            h as u32,
            o[0] as u32,
            o[1] as u32,
            s[0] as u32,
            s[1] as u32,
        )
        .unwrap_or(area),
        _ => area,
    };
    let ifd0 = &ifds[0];
    let black = [raw, ifd0]
        .into_iter()
        .find_map(|ifd| four(tiff.get(ifd, SONY_BLACK_LEVEL).ok()??))
        .or_else(|| four(tiff.get(raw, BLACK_LEVEL).ok()??))
        .or_else(|| nikon::black(tiff, ifd0, bits))
        .or_else(|| olympus::black(tiff, ifd0))
        .map(|b| b.map(|v| (v + pedestal) * unit))
        // Sony's YCbCr keeps the sensor's black, given at 14 bits, as a luma pedestal at
        // the samples' depth (1024 at 15 bits, measured on 10 files): an offset in R, G and B.
        .map(|b| match ycc {
            true => b.map(|v| v * (bits as f32 - 14.0).exp2()),
            false => b,
        });
    let white = [raw, ifd0]
        .into_iter()
        .find_map(|ifd| Some(*tiff.get(ifd, SONY_WHITE_LEVEL).ok()??.first()? as f32))
        .or_else(|| Some(*tiff.get(raw, WHITE_LEVEL).ok()??.first()? as f32 + pedestal))
        .or(curve_top)
        .map(|v| v * unit)
        .filter(|_| !ycc); // the sensor's, not that of YCbCr developed from it
    // Nikon's CMYG Coolpix (the E5700) store the even rows, then the odd.
    // shortcut: keyed on make, seen on one camera; read it from the samples if another differs.
    let data = match complementary {
        Some(_) if make.starts_with("NIKON") => nikon::interleaved(&data, w, h),
        _ => data,
    };
    let image = Image {
        width: w,
        height: h,
        data,
        cfa: cfa_of(tiff, raw)
            .or_else(|| exif_cfa(tiff, ifd0))
            .map(Cfa::bayer),
        hint: leaf::filter(tiff, ifd0),
        area,
        crop,
        black,
        white,
    };
    match complementary {
        Some((pattern, across)) => cmyg::developed(image, pattern, across).ok_or_else(|| {
            Error::Unsupported(format!(
                "{make} RAW with this four-colour filter is not supported yet"
            ))
        }),
        None => Ok(image),
    }
    .map(|image| (image, partial))
}

/// One value repeated, or four, as black levels per filter position.
fn four(v: Vec<f64>) -> Option<[f32; 4]> {
    match v[..] {
        [a] => Some([a as f32; 4]),
        [a, b, c, d, ..] => Some([a, b, c, d].map(|x| x as f32)),
        _ => None,
    }
}

/// A directory's strips, joined.
fn strips<'a>(tiff: &Tiff<'a>, ifd: &Ifd) -> Result<std::borrow::Cow<'a, [u8]>> {
    // Tiles as wide as the image are strips by another name (Leaf's MOS, Sinar's STI).
    let tiled = !ifd.has(STRIP_OFFSETS)
        && tiff.uint_or(ifd, TILE_WIDTH, 0)? == tiff.uint_or(ifd, IMAGE_WIDTH, 1)?;
    let (offsets, counts) = if tiled {
        (TILE_OFFSETS, TILE_BYTE_COUNTS)
    } else {
        (STRIP_OFFSETS, STRIP_BYTE_COUNTS)
    };
    let (offsets, counts) = (tiff.need(ifd, offsets)?, tiff.need(ifd, counts)?);
    let piece = |o: f64, c: f64| {
        let (o, c) = (o as usize, c as usize);
        o.checked_add(c)
            .and_then(|end| tiff.bytes.get(o..end.min(tiff.bytes.len())))
            .ok_or("RAW strip lies outside the file")
    };
    if let ([o], [c]) = (&offsets[..], &counts[..]) {
        return Ok(std::borrow::Cow::Borrowed(piece(*o, *c)?));
    }
    let mut out = Vec::new();
    for (&o, &c) in offsets.iter().zip(&counts) {
        out.extend_from_slice(piece(o, c)?);
    }
    Ok(std::borrow::Cow::Owned(out))
}

/// The 2x2 filter a directory states, when it is a Bayer filter.
fn cfa_of(tiff: &Tiff, ifd: &Ifd) -> Option<[u8; 4]> {
    if tiff.get(ifd, CFA_REPEAT_PATTERN_DIM).ok()?? != [2.0, 2.0] {
        return None;
    }
    bayer(tiff.bytes_of(ifd, CFA_PATTERN).ok()??.try_into().ok()?)
}

/// The EXIF CFAPattern: horizontal and vertical repeat, then the filter colours.
fn exif_cfa(tiff: &Tiff, ifd0: &Ifd) -> Option<[u8; 4]> {
    let exif = tiff.ifd(tiff.uint(ifd0, EXIF_IFD).ok()? as usize).ok()?;
    let b = tiff.bytes_of(&exif, EXIF_CFA_PATTERN).ok()??;
    // The repeat is two shorts in either byte order; a 2x2 pattern reads 2 both ways round.
    if b.len() == 8 && (b[..4] == [0, 2, 0, 2] || b[..4] == [2, 0, 2, 0]) {
        bayer(b[4..8].try_into().ok()?)
    } else {
        None
    }
}

fn bayer(cfa: [u8; 4]) -> Option<[u8; 4]> {
    let mut sorted = cfa;
    sorted.sort_unstable();
    (sorted == [0, 1, 1, 2] && cfa[0] != cfa[3])
        .then_some(cfa)
        .filter(|c| c[0] == c[3] || c[1] == c[2])
}

/// A filter written as letters, "RGGB" and the like, as colour indices.
pub(crate) fn filter_letters(letters: &[u8]) -> Option<[u8; 4]> {
    let colour = |c: &u8| match c {
        b'R' => Some(0),
        b'G' => Some(1),
        b'B' => Some(2),
        _ => None,
    };
    let v: Option<Vec<u8>> = letters.get(..4)?.iter().map(colour).collect();
    v?.try_into().ok()
}

/// Every embedded JPEG: thumbnails by JPEGInterchangeFormat, and strips that are JPEG.
fn previews<'a>(tiff: &Tiff<'a>, ifds: &[Ifd]) -> Vec<&'a [u8]> {
    let mut out = Vec::new();
    for ifd in ifds {
        if let (Ok(Some(at)), Ok(Some(len))) =
            (tiff.get(ifd, JPEG_OFFSET), tiff.get(ifd, JPEG_LENGTH))
            && let (Some(&at), Some(&len)) = (at.first(), len.first())
            && let Some(b) = tiff
                .bytes
                .get(at as usize..(at as usize).saturating_add(len as usize))
        {
            out.push(b);
        }
        // Panasonic keeps a full JPEG (with its own EXIF) in IFD0's tag 0x2e.
        if let Ok(Some(b)) = tiff.bytes_of(ifd, PANA_JPEG) {
            out.push(b);
        }
        let jpeg_strip = matches!(
            tiff.uint_or(ifd, COMPRESSION, 0),
            Ok(OLD_JPEG | LOSSLESS_JPEG)
        ) && tiff.uint_or(ifd, BITS_PER_SAMPLE, 8).is_ok_and(|b| b == 8);
        if jpeg_strip
            && let Ok(std::borrow::Cow::Borrowed(b)) = strips(tiff, ifd)
            && b.starts_with(&[0xFF, 0xD8])
        {
            out.push(b);
        }
    }
    out.retain(|b| b.starts_with(&[0xFF, 0xD8]));
    out
}
