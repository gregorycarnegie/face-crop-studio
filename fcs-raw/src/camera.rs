//! Camera makers' own RAW formats, as far as they are TIFF underneath: the raw image's
//! samples, filter, levels and crop from the file's directories and maker notes, and its
//! colour fitted to the camera's own JPEG preview (see `fit`), since these files carry no
//! colour matrix.

use crate::cmyg;
use crate::dng::{self, DEFAULT_TONE_CURVE, Layout};
use crate::tiff::{Ifd, Tiff};
use crate::{
    Black, Cfa, Raw, Rect, Result, Rgb8, arw6, fit, geometry, hasselblad, jpeg, kodak, nikon,
    olympus, packed, panasonic, pentax, radc, samsung, sony, srf,
};
use rayon::prelude::*;

const IMAGE_WIDTH: u16 = 256;
const IMAGE_LENGTH: u16 = 257;
const BITS_PER_SAMPLE: u16 = 258;
const COMPRESSION: u16 = 259;
const PHOTOMETRIC: u16 = 262;
const SAMPLES_PER_PIXEL: u16 = 277;
const MAKE: u16 = 271;
const MODEL: u16 = 272;
const STRIP_OFFSETS: u16 = 273;
const ORIENTATION: u16 = 274;
const STRIP_BYTE_COUNTS: u16 = 279;
const TILE_WIDTH: u16 = 322;
const TILE_OFFSETS: u16 = 324;
const TILE_BYTE_COUNTS: u16 = 325;
const SUB_IFDS: u16 = 330;
const JPEG_OFFSET: u16 = 513;
const JPEG_LENGTH: u16 = 514;
const CFA_REPEAT_PATTERN_DIM: u16 = 33421;
const CFA_PATTERN: u16 = 33422;
const EXIF_IFD: u16 = 34665;
const MAKER_NOTE: u16 = 37500;
const OLYMPUS_CAMERA_SETTINGS: u16 = 0x2020;
const OLYMPUS_IMAGE_PROCESSING: u16 = 0x2040;
const OLYMPUS_PREVIEW_START: u16 = 0x101;
const OLYMPUS_PREVIEW_LENGTH: u16 = 0x102;
const OLYMPUS_BLACK_LEVEL2: u16 = 0x600;
const OLYMPUS_VALID_BITS: u16 = 0x611;
const OLYMPUS_BLACK_LEVEL: u16 = 0x1012;
const EXIF_CFA_PATTERN: u16 = 41730;
const CR2_SLICES: u16 = 50752;
const BLACK_LEVEL: u16 = 50714;
const WHITE_LEVEL: u16 = 50717;
const DEFAULT_CROP_ORIGIN: u16 = 50719;
const DEFAULT_CROP_SIZE: u16 = 50720;
const SONY_BLACK_LEVEL: u16 = 0x7310;
const SONY_WHITE_LEVEL: u16 = 0x787f;
const SONY_CURVE: u16 = 0x7010;
/// Pentax's Huffman-coded samples, and the maker-note tag holding the code.
const PENTAX: u32 = 65535;
const PENTAX_HUFFMAN: u16 = 0x220;
/// PackBits, which Pentax and Samsung write on samples that are only packed.
const PACKBITS: u32 = 32773;
const SAMSUNG_WORDS: u32 = 32769;
const SAMSUNG_PACKED: u32 = 32770;
const SAMSUNG_CODED: u32 = 32772;
const KODAK: u32 = 65000;
/// Kodak's private directory, and the linearisation curve in it.
const KODAK_IFD: u16 = 0x8290;
const KODAK_CURVE: u16 = 0x90d;
/// Where Samsung's compressed rows start, as offsets from the strip.
const SAMSUNG_ROWS: u16 = 0xa010;
const CANON_SENSOR_INFO: u16 = 0x00e0;
/// TIFF's table of the level each 8-bit sample stands for.
const GRAY_RESPONSE_CURVE: u16 = 0x123;
/// Kodak's KDC directory and in it the sensor's width, height and filter as letters.
const KDC_IFD: u16 = 0xfe00;
const KDC_WIDTH: u16 = 0xfa13;
const KDC_HEIGHT: u16 = 0xfa14;
const KDC_FILTER: u16 = 0xfa15;
/// Where the EOS-1D and 1Ds TIF keep their lossless JPEG, in the maker note.
const CANON_RAW_DATA: u16 = 0x0081;
const NIKON_BLACK_LEVEL: u16 = 0x003d;
const NIKON_COMPRESSION_HEADER: u16 = 0x0096;

const CFA: u32 = 32803;
const YCBCR: u32 = 6;
/// What signed Hasselblad samples are lifted by.
const SIGNED_PEDESTAL: u16 = 256;
const UNCOMPRESSED: u32 = 1;
const OLD_JPEG: u32 = 6;
const LOSSLESS_JPEG: u32 = 7;
const NIKON: u32 = 34713;
/// The D1 family's maker-note tag in the place of 0x96, and where 0x96's layout starts
/// in it (measured on the D1X).
const NIKON_OLD_HEADER: u16 = 0x8c;
const NIKON_OLD_HEADER_AT: usize = 2110;
const SONY: u32 = 32767;
/// Sony's ARW6 ("Compressed RAW 2"), a wavelet code.
const ARW6: u32 = 32766;
/// Kodak's RADC (the DC40 and DC50), and the bit rate that picks its literal width.
const RADC: u32 = 32867;
const COMPRESSED_BITS_PER_PIXEL: u16 = 0x9102;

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
    let tiff = Tiff::new(bytes).ok_or("not a RAW format fcs-raw knows")?;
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
    let mut previews = previews(&tiff, &ifds);
    previews.extend(olympus_preview(&tiff, ifd0));
    let thumbnails = thumbnails(&tiff, &ifds);
    let previews = fit::Previews::new(&previews, &thumbnails, &DEFAULT_TONE_CURVE);
    // The preview the colour is fitted to decodes alongside the raw.
    let (image, ()) = rayon::join(
        || {
            if bytes.get(8..10) == Some(b"CR") {
                Ok((cr2(&tiff, &chain, max_pixels)?, false))
            } else if tiff.u16_at(2) == Some(0x55) {
                panasonic_image(&tiff, ifd0, &make, max_pixels)
            } else {
                tiff_image(&tiff, &ifds, &make, max_pixels)
            }
        },
        || previews.prefetch(),
    );
    let (image, partial) = image?;
    // IFD0's, else Leaf's rotation, else the first other directory's (Sinar's STI says it
    // only of the raw).
    let orientation = match tiff.uint_or(ifd0, ORIENTATION, 1)? {
        1 => leaf_rotation(&tiff, ifd0)
            .or_else(|| {
                ifds.iter()
                    .filter_map(|ifd| tiff.uint_or(ifd, ORIENTATION, 1).ok())
                    .find(|&o| o != 1)
            })
            .unwrap_or(1),
        o => o,
    };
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

/// Nikon's Coolscan film scanners write NEF too: the scan is the largest uncompressed RGB
/// image, 8 or 16 bits a sample, taken as it is (8-bit samples scaled to 16), as LibRaw
/// takes it.
/// shortcut: scans are likely gamma-encoded and shown so, until a scan's curve is known.
fn scan_image(tiff: &Tiff, ifds: &[Ifd], max_pixels: usize) -> Result<Image> {
    let none = "Nikon file has no raw image fcs-raw can find";
    let field = |ifd: &Ifd, tag, default| tiff.uint_or(ifd, tag, default).unwrap_or(0) as usize;
    let scan = ifds
        .iter()
        .filter(|ifd| {
            field(ifd, COMPRESSION, UNCOMPRESSED) == UNCOMPRESSED as usize
                && field(ifd, PHOTOMETRIC, 0) == 2
                && field(ifd, SAMPLES_PER_PIXEL, 1) == 3
                && matches!(field(ifd, BITS_PER_SAMPLE, 0), 8 | 16)
        })
        .max_by_key(|ifd| field(ifd, IMAGE_WIDTH, 0).saturating_mul(field(ifd, IMAGE_LENGTH, 0)))
        .ok_or(none)?;
    let (w, h) = (field(scan, IMAGE_WIDTH, 0), field(scan, IMAGE_LENGTH, 0));
    let n = w.saturating_mul(h).saturating_mul(3);
    if w == 0 || h == 0 || w.saturating_mul(h) > max_pixels {
        return Err(format!("Nikon scan has unsupported size {w}x{h}").into());
    }
    let bytes = strips(tiff, scan)?;
    let short = || "Nikon scan is shorter than its pixels";
    let data: Vec<u16> = if field(scan, BITS_PER_SAMPLE, 0) == 8 {
        bytes
            .get(..n)
            .ok_or_else(short)?
            .iter()
            .map(|&b| u16::from(b) * 257)
            .collect()
    } else {
        let words = bytes.get(..n * 2).ok_or_else(short)?.as_chunks::<2>().0;
        words
            .iter()
            .map(|&b| {
                if tiff.little {
                    u16::from_le_bytes(b)
                } else {
                    u16::from_be_bytes(b)
                }
            })
            .collect()
    };
    Ok(Image {
        width: w,
        height: h,
        data,
        cfa: None,
        hint: None,
        area: (0, 0, w as u32, h as u32),
        crop: (0, 0, w as u32, h as u32),
        black: None,
        white: Some(65535.0),
    })
}

/// The raw image of a TIFF-shaped file: the largest image whose samples are deeper than
/// eight bits.
/// The raw image of a TIFF-based file, and whether damage cut it short.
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
            "Nikon" => scan_image(tiff, ifds, max_pixels),
            "Canon" => canon_tif(tiff, &ifds[0], max_pixels),
            "SONY" if srf::is_srf(&text(tiff, &ifds[0], MODEL)?) => {
                let (w, h) = size(&ifds[0]);
                srf::image(tiff.bytes, w, h, max_pixels)
            }
            "SONY" => sony_a100(tiff, &ifds[0], max_pixels),
            _ if tiff.uint(&ifds[0], KDC_IFD).is_ok() => kdc_packed(tiff, &ifds[0], max_pixels),
            _ if tiff
                .get(&ifds[0], GRAY_RESPONSE_CURVE)?
                .is_some_and(|c| c.len() == 256) =>
            {
                companded_image(tiff, ifds, max_pixels)
            }
            _ => Err(format!("{make} file has no raw image fcs-raw can find").into()),
        }
        .map(|image| (image, false));
    };
    if make.starts_with("Eastman Kodak")
        && tiff.uint_or(raw, BITS_PER_SAMPLE, 0)? == 8
        && strips(tiff, raw)?.len() == kodak::DC120.0 * kodak::DC120.1
    {
        let (w, h) = kodak::DC120;
        let data = kodak::dc120(&strips(tiff, raw)?).ok_or("Kodak DC120 is short")?;
        // shortcut: its pixels are 1.53 times as wide as tall and are shown square, until
        // Raw carries a pixel aspect.
        let image = Image {
            width: w,
            height: h,
            data,
            cfa: None,
            hint: None,
            area: (0, 0, w as u32, h as u32),
            crop: (0, 0, w as u32, h as u32),
            black: None,
            white: Some(255.0),
        };
        return Ok((image, false));
    }
    let (mut w, mut h) = size(raw);
    if w == 0 || h == 0 || w.saturating_mul(h + 8) > max_pixels {
        return Err(format!("{make} RAW has unsupported size {w}x{h}").into());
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
        LOSSLESS_JPEG
            if hasselblad::pairs_scan(
                tiff.bytes
                    .get(tiff.uint_or(raw, STRIP_OFFSETS, 0)? as usize..)
                    .unwrap_or_default(),
            )
            .is_some() =>
        {
            let stream = strips(tiff, raw)?;
            let scan = hasselblad::pairs_scan(&stream).ok_or("Hasselblad RAW scan is missing")?;
            let mut data = hasselblad::decode(&scan, w, h)?;
            // A stream with its own table (the H4D's 3FR, the only one in the corpus) holds
            // samples signed about black: lifted by 256, as LibRaw has them, the noise below
            // black stays positive.
            if scan.has_table() {
                data.iter_mut()
                    .for_each(|v| *v = v.wrapping_add(SIGNED_PEDESTAL));
                pedestal = f32::from(SIGNED_PEDESTAL);
            }
            data
        }
        LOSSLESS_JPEG if ycc => {
            let layout = Layout::of(tiff, raw, w, h, max_pixels)?;
            let (mcus, luma) = ycc_tiles(tiff, &layout, w, h)?;
            ycc_rgb(&mcus, w / 2, h / (luma / 2), luma).0
        }
        // Leaf's MOS mark their lossless JPEG 99.
        LOSSLESS_JPEG | 99 => {
            let layout = Layout::of(tiff, raw, w, h, max_pixels)?;
            match quad_tiles(tiff, &layout, w, h)? {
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
        NIKON => match nikon_note(tiff, &ifds[0]) {
            Some((note, ifd)) if ifd.has(NIKON_COMPRESSION_HEADER) => {
                let meta = note
                    .bytes_of(&ifd, NIKON_COMPRESSION_HEADER)?
                    .unwrap_or_default();
                let samples;
                (samples, partial) =
                    nikon::decode(&strips(tiff, raw)?, w, h, bits, meta, note.little)?;
                samples
            }
            // High Efficiency raws are a JPEG XS codestream (its SOC and CAP markers).
            _ if strips(tiff, raw)?.starts_with(&[0xFF, 0x10, 0xFF, 0x50]) => {
                return Err("Nikon High Efficiency (JPEG XS) RAW is not supported yet".into());
            }
            // The earliest (the D1X) write their note as a plain directory, whose 0x8c holds
            // what 0x96 would from byte 2110; a strip too short to be packed is so coded.
            _ if strips(tiff, raw)?.len() < w * h * bits as usize / 8
                && let Some(meta) = maker_note_ifd(tiff, &ifds[0])
                    .and_then(|ifd| tiff.bytes_of(&ifd, NIKON_OLD_HEADER).ok().flatten())
                    .and_then(|m| m.get(NIKON_OLD_HEADER_AT..)) =>
            {
                let samples;
                (samples, partial) =
                    nikon::decode(&strips(tiff, raw)?, w, h, bits, meta, tiff.little)?;
                samples
            }
            // Without the header Nikon's 34713 holds plain packed samples.
            _ => unpack_guess(&strips(tiff, raw)?, w, h, bits, make)?,
        },
        // Sony's 32767 is a block code at a byte a pixel, or else 12-bit packing.
        SONY if (w * h..w * (h + 1)).contains(&strips(tiff, raw)?.len()) => {
            // Without the tag, knees at the top leave the curve the identity.
            let knees = [raw, &ifds[0]]
                .into_iter()
                .find_map(|ifd| {
                    let k = tiff.get(ifd, SONY_CURVE).ok()??;
                    Some([k.first()?, k.get(1)?, k.get(2)?, k.get(3)?].map(|&v| v as u16))
                })
                .unwrap_or([0x3ffc; 4]);
            sony::decode(&strips(tiff, raw)?, w, h, &sony::curve(knees))?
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
        PENTAX => {
            let (note, ifd) =
                pentax_note(tiff, &ifds[0]).ok_or("Pentax compressed RAW lacks its maker note")?;
            let table = note
                .bytes_of(&ifd, PENTAX_HUFFMAN)?
                .ok_or("Pentax compressed RAW lacks its Huffman table")?;
            pentax::decode(&strips(tiff, raw)?, w, h, table, note.little)?
        }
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
            let starts = crate::tiff_reads::words(tiff.bytes, table, 4, h, true)
                .ok_or("Samsung RAW row table lies outside the file")?;
            let data = tiff
                .bytes
                .get(tiff.uint(raw, STRIP_OFFSETS)? as usize..)
                .ok_or("Samsung RAW data lies outside the file")?;
            samsung::decode_v1(data, &starts, w, h)?
        }
        KODAK => {
            let mut data = kodak::decode_65000(&strips(tiff, raw)?, w, h, tiff.little)?;
            // Samples index the curve in Kodak's own directory, when it has one.
            let curve = tiff
                .uint(&ifds[0], KODAK_IFD)
                .ok()
                .and_then(|at| tiff.ifd(at as usize).ok())
                .and_then(|ifd| tiff.get(&ifd, KODAK_CURVE).ok().flatten());
            if let Some(curve) = curve.filter(|c| !c.is_empty()) {
                let curve: Vec<u16> = curve
                    .iter()
                    .map(|&v| v.clamp(0.0, 65535.0) as u16)
                    .collect();
                let last = curve[curve.len() - 1];
                curve_top = Some(f32::from(last));
                for v in &mut data {
                    *v = curve.get(usize::from(*v)).copied().unwrap_or(last);
                }
            }
            data
        }
        c => return Err(format!("{make} RAW compression {c} is not supported yet").into()),
    };
    let data = if leaf_folded(tiff, &ifds[0]) {
        unfold_rows(&data, w, h)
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
        .or_else(|| nikon_black(tiff, ifd0, bits))
        .or_else(|| olympus_black(tiff, ifd0))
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
        Some(_) if make.starts_with("NIKON") => interleaved(&data, w, h),
        _ => data,
    };
    let image = Image {
        width: w,
        height: h,
        data,
        cfa: cfa_of(tiff, raw)
            .or_else(|| exif_cfa(tiff, ifd0))
            .map(Cfa::bayer),
        hint: leaf_filter(tiff, ifd0),
        area,
        crop,
        black,
        white,
    };
    match complementary {
        Some((pattern, across)) => cmyg::developed(image, pattern, across).ok_or_else(|| {
            format!("{make} RAW with this four-colour filter is not supported yet").into()
        }),
        None => Ok(image),
    }
    .map(|image| (image, partial))
}

/// `h` rows of `w` stored as two fields, the even rows then the odd, put back in order.
fn interleaved(data: &[u16], w: usize, h: usize) -> Vec<u16> {
    let even = h.div_ceil(2);
    (0..h)
        .flat_map(|y| {
            let at = if y % 2 == 0 { y / 2 } else { even + y / 2 };
            data[at * w..(at + 1) * w].iter().copied()
        })
        .collect()
}

/// Lossless tiles whose JPEG holds each 2x2 filter quad as one four-component sample, half
/// the tile's width and height (Sony); `None` when the first tile is not laid out so.
fn quad_tiles(tiff: &Tiff, layout: &Layout, w: usize, h: usize) -> Result<Option<Vec<u16>>> {
    let tile = |t: usize| -> Result<&[u8]> {
        let (start, len) = (layout.offsets[t] as usize, layout.counts[t] as usize);
        start
            .checked_add(len)
            .and_then(|end| tiff.bytes.get(start..end))
            .ok_or_else(|| "RAW tile lies outside the file".into())
    };
    let (tw, th) = (layout.tile_w, layout.tile_h);
    if lossless_frame(tile(0)?) != Some((th / 2, tw / 2, 4, 1)) || tw % 2 == 1 || th % 2 == 1 {
        return Ok(None);
    }
    let mut data = vec![0u16; w * h];
    layout.each_tile(&mut data, 1, |t, lines, scratch| {
        jpeg::lossless_runs(tile(t)?, tw * th..=tw * th, false, scratch, |at, run| {
            let rows = lines.chunks_mut(2).skip(at / (2 * tw));
            for (quads, pair) in run.chunks_exact(2 * tw).zip(rows) {
                for (c, line) in pair.iter_mut().enumerate() {
                    let ends = quads
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|q| [q[2 * c], q[2 * c + 1]]);
                    for (out, two) in line.chunks_mut(2).zip(ends) {
                        out.copy_from_slice(&two[..out.len()]);
                    }
                }
            }
        })
    })?;
    Ok(Some(data))
}

/// Decode tiles `across` to a band of `band_len` samples of `data` with `decode`, bands and
/// the tiles in each in parallel, and `place` each in its band; the first tile (in order)
/// that fails to decode gives the error.
fn in_bands(
    data: &mut [u16],
    band_len: usize,
    across: usize,
    decode: impl Fn(usize) -> Result<Vec<u16>> + Sync,
    place: impl Fn(&mut [u16], usize, Vec<u16>) + Sync,
) -> Result<()> {
    data.par_chunks_mut(band_len.max(1))
        .enumerate()
        .map(|(band, out)| {
            let tiles: Vec<Result<Vec<u16>>> = (band * across..(band + 1) * across)
                .into_par_iter()
                .map(&decode)
                .collect();
            for (t, samples) in (band * across..).zip(tiles) {
                place(out, t, samples?);
            }
            Ok(())
        })
        .collect::<Vec<Result<()>>>()
        .into_iter()
        .collect()
}

/// Lossless tiles of chroma-subsampled YCbCr (Sony's M and S sizes, 2x1 or 2x2 luma per
/// MCU), as the MCUs of the whole image, `w / 2` across: each its luma then Cb and Cr.
/// Returned with the luma samples per MCU.
fn ycc_tiles(tiff: &Tiff, layout: &Layout, w: usize, h: usize) -> Result<(Vec<u16>, usize)> {
    let tile = |t: usize| -> Result<&[u8]> {
        let (start, len) = (layout.offsets[t] as usize, layout.counts[t] as usize);
        start
            .checked_add(len)
            .and_then(|end| tiff.bytes.get(start..end))
            .ok_or_else(|| "RAW tile lies outside the file".into())
    };
    let frame = lossless_frame(tile(0)?);
    let luma = match frame {
        Some((th, tw, n, luma @ (2 | 4)))
            if n == luma + 2 && tw * 2 == layout.tile_w && th * luma / 2 == layout.tile_h =>
        {
            luma
        }
        _ => return Err("YCbCr RAW tile is not subsampled lossless JPEG".into()),
    };
    let (n, sv) = (luma + 2, luma / 2);
    let (tw, th) = (layout.tile_w / 2, layout.tile_h / sv); // in MCUs
    let (cols, rows) = (w / 2, h / sv);
    let mut mcus = vec![0u16; cols * rows * n];
    let tiles_across = layout.across;
    in_bands(
        &mut mcus,
        th * cols * n,
        tiles_across,
        |t| {
            if lossless_frame(tile(t)?) != frame {
                return Err("YCbCr RAW tiles differ in their sampling".into());
            }
            let total = tw * th * n;
            jpeg::decode_subsampled(tile(t)?, total..=total, jpeg::Luma::Sony)
        },
        |out, t, samples| {
            let x0 = t % tiles_across * tw;
            let across = tw.min(cols.saturating_sub(x0));
            for (r, row) in samples.chunks_exact(tw * n).enumerate() {
                let at = (r * cols + x0) * n;
                if across > 0 && at + across * n <= out.len() {
                    out[at..][..across * n].copy_from_slice(&row[..across * n]);
                }
            }
        },
    )?;
    Ok((mcus, luma))
}

/// One value repeated, or four, as black levels per filter position.
fn four(v: Vec<f64>) -> Option<[f32; 4]> {
    match v[..] {
        [a] => Some([a as f32; 4]),
        [a, b, c, d, ..] => Some([a, b, c, d].map(|x| x as f32)),
        _ => None,
    }
}

/// Nikon's black levels: maker-note tag 0x3d, in a maker note that is a TIFF of its own
/// after the "Nikon" header.
/// Nikon's black level, which the maker note gives at 14 bits whatever the file's depth.
fn nikon_black(tiff: &Tiff, ifd0: &Ifd, bits: u32) -> Option<[f32; 4]> {
    let (note, ifd) = nikon_note(tiff, ifd0)?;
    let scale = (14f32 - bits as f32).max(0.0).exp2();
    Some(four(note.get(&ifd, NIKON_BLACK_LEVEL).ok()??)?.map(|v| v / scale))
}

/// Nikon's maker note: a TIFF of its own after "Nikon\0" and a version.
fn nikon_note<'a>(tiff: &Tiff<'a>, ifd0: &Ifd) -> Option<(Tiff<'a>, Ifd)> {
    let exif = tiff.ifd(tiff.uint(ifd0, EXIF_IFD).ok()? as usize).ok()?;
    let note = tiff.bytes_of(&exif, MAKER_NOTE).ok()??;
    if !note.starts_with(b"Nikon\0") {
        return None;
    }
    let inner = Tiff::new(note.get(10..)?)?;
    let ifd = inner.ifd(inner.first_ifd).ok()?;
    Some((inner, ifd))
}

/// Pentax's maker note: "AOC\0" and a byte order, then a directory whose offsets count
/// from the file's start; or "PENTAX \0" and a byte order, offsets from the note's start.
fn pentax_note<'a>(tiff: &Tiff<'a>, ifd0: &Ifd) -> Option<(Tiff<'a>, Ifd)> {
    let exif = tiff.ifd(tiff.uint(ifd0, EXIF_IFD).ok()? as usize).ok()?;
    let (at, note) = tiff.bytes_at(&exif, MAKER_NOTE).ok()??;
    let (bytes, order, first_ifd) = if note.starts_with(b"AOC\0") {
        (tiff.bytes, note.get(4..6)?, at + 6)
    } else if note.starts_with(b"PENTAX \0") {
        (note, note.get(8..10)?, 10)
    } else {
        return None;
    };
    let inner = Tiff {
        bytes,
        little: order == b"II",
        first_ifd,
    };
    let ifd = inner.ifd(first_ifd).ok()?;
    Some((inner, ifd))
}

/// Olympus's maker note: "OLYMPUS\0" or "OM SYSTEM\0", a byte order, then a directory
/// whose offsets count from the note's start; or the older "OLYMP\0", from the file's.
fn olympus_note<'a>(tiff: &Tiff<'a>, ifd0: &Ifd) -> Option<(Tiff<'a>, Ifd)> {
    let exif = tiff.ifd(tiff.uint(ifd0, EXIF_IFD).ok()? as usize).ok()?;
    let (at, note) = tiff.bytes_at(&exif, MAKER_NOTE).ok()??;
    let (bytes, little, first_ifd) = if note.starts_with(b"OLYMPUS\0") {
        (note, note.get(8..10)? == b"II", 12)
    } else if note.starts_with(b"OM SYSTEM\0") {
        (note, note.get(12..14)? == b"II", 16)
    } else if note.starts_with(b"OLYMP\0") {
        (tiff.bytes, tiff.little, at + 8)
    } else {
        return None;
    };
    let inner = Tiff {
        bytes,
        little,
        first_ifd,
    };
    let ifd = inner.ifd(first_ifd).ok()?;
    Some((inner, ifd))
}

/// One of the Olympus note's directories: at an offset, or written in place (older notes).
fn olympus_sub(note: &Tiff, ifd: &Ifd, tag: u16) -> Option<Ifd> {
    let at = match ifd.find(tag)?.kind {
        7 => note.bytes_at(ifd, tag).ok()??.0,
        _ => note.uint(ifd, tag).ok()? as usize,
    };
    note.ifd(at).ok()
}

/// Olympus's black per filter colour: ImageProcessing's, at 12 bits whatever the samples'
/// depth (its valid bits say), else the older note's own, as the samples hold it.
/// shortcut: taken in red, green, green, blue order as an RGGB filter has them, which every
/// ORF here is; map by colour if one is not.
fn olympus_black(tiff: &Tiff, ifd0: &Ifd) -> Option<[f32; 4]> {
    let (note, ifd) = olympus_note(tiff, ifd0)?;
    if let Some(p) = olympus_sub(&note, &ifd, OLYMPUS_IMAGE_PROCESSING)
        && let Some(black) = note
            .get(&p, OLYMPUS_BLACK_LEVEL2)
            .ok()
            .flatten()
            .and_then(four)
    {
        let bits = note.uint_or(&p, OLYMPUS_VALID_BITS, 12).unwrap_or(12);
        return Some(black.map(|v| v * (bits as f32 - 12.0).exp2()));
    }
    four(note.get(&ifd, OLYMPUS_BLACK_LEVEL).ok()??)
}

/// Olympus's preview JPEG, which CameraSettings places.
fn olympus_preview<'a>(tiff: &Tiff<'a>, ifd0: &Ifd) -> Option<&'a [u8]> {
    let (note, ifd) = olympus_note(tiff, ifd0)?;
    let settings = olympus_sub(&note, &ifd, OLYMPUS_CAMERA_SETTINGS)?;
    let at = note.uint(&settings, OLYMPUS_PREVIEW_START).ok()? as usize;
    let len = note.uint(&settings, OLYMPUS_PREVIEW_LENGTH).ok()? as usize;
    note.bytes
        .get(at..at.checked_add(len)?)
        .filter(|j| j.starts_with(&[0xFF, 0xD8]))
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

/// How uncompressed samples are laid out in a row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Packing {
    /// 16-bit words, little-endian.
    Le16,
    /// 16-bit words, big-endian.
    Be16,
    /// Bits packed most significant first.
    Msb,
    /// Bits packed least significant first (two 12-bit samples in three bytes).
    Lsb,
    /// Bits packed most significant first in little-endian 32-bit words (Olympus).
    Msb32,
    /// As `Lsb`, with a byte of padding after every 15 (ten 12-bit samples in 16 bytes:
    /// Olympus E-300 and E-330).
    LsbPadded,
    /// As `Msb`, padded as `LsbPadded` is (Epson R-D1).
    MsbPadded,
    /// Bits packed most significant first in little-endian 16-bit words (CHDK dumps).
    Msb16,
    /// MIPI CSI-2: each sample's high byte, then the low bits of the group in one byte, least
    /// significant first (four 10-bit samples in five bytes, two 12-bit ones in three).
    Mipi,
}

impl Packing {
    /// The bytes a row of `w` samples of `bits` takes, before any padding.
    pub(crate) fn row_bytes(self, w: usize, bits: u32) -> Option<usize> {
        match self {
            Packing::Le16 | Packing::Be16 => w.checked_mul(2),
            Packing::Msb | Packing::Lsb => geometry::row_bytes(w, bits as usize),
            Packing::Msb32 => geometry::row_bytes(w, bits as usize).map(|n| n.next_multiple_of(4)),
            Packing::Msb16 => geometry::row_bytes(w, bits as usize).map(|n| n.next_multiple_of(2)),
            Packing::Mipi => geometry::row_bytes(w, bits as usize),
            Packing::LsbPadded | Packing::MsbPadded => {
                geometry::row_bytes(w, bits as usize).map(|n| n.div_ceil(15) * 16)
            }
        }
    }

    pub(crate) fn unpack_row(self, row: &[u8], w: usize, bits: u32) -> Option<Vec<u16>> {
        let mut out = vec![0; w];
        self.unpack_into(row, bits, &mut out)?;
        Some(out)
    }

    /// Fill `out` with the samples that `row` starts with.
    fn unpack_into(self, row: &[u8], bits: u32, out: &mut [u16]) -> Option<()> {
        let w = out.len();
        match self {
            Packing::Le16 => out
                .iter_mut()
                .zip(row.get(..w * 2)?.as_chunks::<2>().0)
                .for_each(|(v, &b)| *v = u16::from_le_bytes(b)),
            Packing::Be16 => out
                .iter_mut()
                .zip(row.get(..w * 2)?.as_chunks::<2>().0)
                .for_each(|(v, &b)| *v = u16::from_be_bytes(b)),
            Packing::Lsb => {
                let mut bytes = row.get(..self.row_bytes(w, bits)?)?.iter();
                let (mut acc, mut have) = (0u64, 0);
                for v in out {
                    while have < bits {
                        acc |= u64::from(*bytes.next()?) << have;
                        have += 8;
                    }
                    *v = (acc & ((1 << bits) - 1)) as u16;
                    acc >>= bits;
                    have -= bits;
                }
            }
            Packing::Msb => {
                let row = row.get(..self.row_bytes(w, bits)?)?;
                return packed::unpack_row(row, bits, out).then_some(());
            }
            Packing::Msb32 => {
                let mut row = row.get(..self.row_bytes(w, bits)?)?.to_vec();
                row.as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .for_each(|b| b.reverse());
                return packed::unpack_row(&row, bits, out).then_some(());
            }
            Packing::Mipi => {
                // A group: as many samples as their low bits fill one byte.
                let group = (8 / bits.checked_sub(8).filter(|&low| low > 0)?) as usize;
                let low = bits - 8;
                let bytes = row.get(..w.div_ceil(group) * (group + 1))?;
                for (g, out) in bytes.chunks_exact(group + 1).zip(out.chunks_mut(group)) {
                    let tail = g[group];
                    for (k, (v, &high)) in out.iter_mut().zip(&g[..group]).enumerate() {
                        let lo = (tail >> (k as u32 * low)) & ((1 << low) - 1);
                        *v = u16::from(high) << low | u16::from(lo);
                    }
                }
            }
            Packing::Msb16 => {
                let mut row = row.get(..self.row_bytes(w, bits)?)?.to_vec();
                row.as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .for_each(|b| b.reverse());
                return packed::unpack_row(&row, bits, out).then_some(());
            }
            Packing::LsbPadded | Packing::MsbPadded => {
                let n = self.row_bytes(w, bits)?;
                let bare: Vec<u8> = row
                    .get(..n)?
                    .chunks(16)
                    .flat_map(|c| &c[..c.len().min(15)])
                    .copied()
                    .collect();
                let inner = if self == Packing::LsbPadded {
                    Packing::Lsb
                } else {
                    Packing::Msb
                };
                return inner.unpack_into(&bare, bits, out);
            }
        }
        Some(())
    }
}

/// Uncompressed samples whose packing the file does not state, nor always their depth
/// truly (Sony's 12-bit files hold 14-bit levels): whichever packing and row stride make
/// the smoothest image, scored on a sample of rows. Samples no packing makes smooth are
/// compressed, and refused rather than shown as noise.
pub(crate) fn unpack_guess(
    bytes: &[u8],
    w: usize,
    h: usize,
    bits: u32,
    make: &str,
) -> Result<Vec<u16>> {
    unpack_choose(bytes, w, h, bits, make, true)
}

/// As [`unpack_guess`], refusing samples that look like noise only if `refuse_noise`: the
/// noise test assumes a 2x2 filter, so a 6x6 one (X-Trans) skips it.
pub(crate) fn unpack_choose(
    bytes: &[u8],
    w: usize,
    h: usize,
    bits: u32,
    make: &str,
    refuse_noise: bool,
) -> Result<Vec<u16>> {
    let mut candidates = Vec::new();
    for packing in [
        Packing::Le16,
        Packing::Be16,
        Packing::Msb,
        Packing::Lsb,
        Packing::Msb32,
        Packing::LsbPadded,
        Packing::MsbPadded,
    ] {
        if bits >= 16 && !matches!(packing, Packing::Le16 | Packing::Be16)
            || matches!(packing, Packing::LsbPadded | Packing::MsbPadded) && bits != 12
        {
            continue;
        }
        let Some(row) = packing.row_bytes(w, bits) else {
            continue;
        };
        // Rows back to back, or padded to fill the strip.
        for stride in [row, bytes.len() / h.max(1)] {
            if stride >= row
                && stride
                    .checked_mul(h - 1)
                    .and_then(|n| n.checked_add(row))
                    .is_some_and(|n| n <= bytes.len())
            {
                candidates.push((packing, stride));
            }
        }
    }
    candidates.dedup();
    unpack_among(bytes, w, h, bits, make, &candidates, refuse_noise)
}

/// The samples in whichever of `candidates` (packing and row stride) reads most like an
/// image, refusing samples that look like noise if `refuse_noise`.
pub(crate) fn unpack_among(
    bytes: &[u8],
    w: usize,
    h: usize,
    bits: u32,
    make: &str,
    candidates: &[(Packing, usize)],
    refuse_noise: bool,
) -> Result<Vec<u16>> {
    let short =
        || format!("uncompressed {make} RAW of {w}x{h} at {bits} bits is shorter than its rows");
    // Three bands of rows, a quarter, half and three quarters down (one may be damaged),
    // each scored as `roughness` scores images.
    let band = h.min(16);
    let bands = |packing: Packing, stride: usize| -> Option<Vec<Vec<u16>>> {
        (1..=3)
            .map(|quarter| {
                let first = (h - band) * quarter / 4;
                let mut v = Vec::with_capacity(w * band);
                for y in first..first + band {
                    v.extend(packing.unpack_row(bytes.get(y * stride..)?, w, bits)?);
                }
                Some(v)
            })
            .collect()
    };
    let scored: Vec<_> = candidates
        .par_iter()
        .filter_map(|&(packing, stride)| {
            let bands = bands(packing, stride)?;
            let score = bands.iter().map(|v| rough_score(v, w, band)).sum::<u64>();
            Some(((packing, stride), bands, score))
        })
        .collect();
    // The first of the best, whichever was done first.
    let (best, sampled, _) = scored
        .into_iter()
        .min_by_key(|&(_, _, score)| score)
        .ok_or_else(short)?;
    if refuse_noise
        && sampled
            .iter()
            .filter(|v| looks_like_noise(v, w, band))
            .count()
            >= 2
    {
        return Err(format!(
            "{make} RAW samples are compressed in a way fcs-raw does not read yet"
        )
        .into());
    }
    let (packing, stride) = best;
    unpack_as(bytes, w, h, bits, packing, stride, make)
}

/// Every row of `h` samples of `bits`, `stride` bytes apart, in a known packing.
pub(crate) fn unpack_as(
    bytes: &[u8],
    w: usize,
    h: usize,
    bits: u32,
    packing: Packing,
    stride: usize,
    make: &str,
) -> Result<Vec<u16>> {
    let short =
        || format!("uncompressed {make} RAW of {w}x{h} at {bits} bits is shorter than its rows");
    let mut out = vec![0; w * h];
    out.par_chunks_exact_mut(w.max(1))
        .enumerate()
        .try_for_each(|(y, line)| {
            let row = bytes.get(y.checked_mul(stride)?..)?;
            packing.unpack_into(row, bits, line)
        })
        .ok_or_else(short)?;
    Ok(out)
}

/// Two measures of how much neighbouring samples of the same filter colour (two apart
/// across and down) differ, per thousand: of their level, and of how much distant ones
/// differ. Misread samples are noise, high on both; an image is low on at least one (a
/// flat one on the first, a detailed one on the second).
fn roughness(v: &[u16], w: usize, rows: usize) -> (u64, u64) {
    let rows = rows.min(v.len() / w.max(1));
    let (far_x, far_y) = (2 * (w / 7).max(1), 2 * (rows / 5).max(1));
    let (mut near, mut far, mut level) = (0u64, 0u64, 0u64);
    for y in (0..rows.saturating_sub(far_y.max(2))).step_by(3) {
        for x in (0..w.saturating_sub(far_x.max(2))).step_by(3) {
            let at = |dy: usize, dx: usize| u64::from(v[(y + dy) * w + x + dx]);
            let here = at(0, 0);
            near += here.abs_diff(at(0, 2)) + here.abs_diff(at(2, 0));
            far += 2 * here.abs_diff(at(far_y, far_x));
            level += 2 * here;
        }
    }
    (near * 1000 / (level + 1), near * 1000 / (far + 1))
}

/// One score from [`roughness`]: lower reads more like an image.
pub(crate) fn rough_score(v: &[u16], w: usize, rows: usize) -> u64 {
    let (of_level, of_far) = roughness(v, w, rows);
    of_level * of_far
}

/// Whether [`roughness`] says noise: high on both measures.
pub(crate) fn looks_like_noise(v: &[u16], w: usize, rows: usize) -> bool {
    let (of_level, of_far) = roughness(v, w, rows);
    of_level > 250 && of_far > 700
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

/// Canon CR2: the raw image is IFD3's lossless JPEG, cut into vertical slices that follow
/// one another in the stream (tag 0xc640: the count of full slices, their width, and the
/// last one's width). The maker note's SensorInfo gives the area the sensor exposes.
fn cr2(tiff: &Tiff, chain: &[Ifd], max_pixels: usize) -> Result<Image> {
    let raw = chain.get(3).ok_or("CR2 has no raw image directory")?;
    if tiff.uint_or(raw, COMPRESSION, 0)? != OLD_JPEG {
        return Err("CR2 raw image is not lossless JPEG".into());
    }
    let stream = strips(tiff, raw)?;
    let slices = tiff.get(raw, CR2_SLICES)?.unwrap_or_default();
    canon_lossless(tiff, &chain[0], &stream, &slices, max_pixels)
}

/// The EOS-1D and 1Ds write TIF: the maker note points at a lossless JPEG whose rows are
/// each two sensor rows, as one CR2 slice the width of a JPEG row's samples a component.
fn canon_tif(tiff: &Tiff, ifd0: &Ifd, max_pixels: usize) -> Result<Image> {
    let none = "Canon file has no raw image fcs-raw can find";
    let at = maker_note_ifd(tiff, ifd0)
        .and_then(|note| tiff.uint(&note, CANON_RAW_DATA).ok())
        .ok_or(none)? as usize;
    let stream = tiff.bytes.get(at..).ok_or(none)?;
    let (_, jw, _, _) = lossless_frame(stream).ok_or(none)?;
    canon_lossless(tiff, ifd0, stream, &[0.0, jw as f64, jw as f64], max_pixels)
}

/// Where the DSLR-A100 keeps Minolta's MRW blocks.
const DNG_PRIVATE_DATA: u16 = 0xc634;

/// Sony's DSLR-A100: its SubIFDs tag points at the column-scanned samples themselves, and
/// DNGPrivateData at Minolta's blocks ("\0MRI", then named blocks, little-endian lengths),
/// whose "\0PRD" holds an 8-byte version and then the sensor's height and width.
fn sony_a100(tiff: &Tiff, ifd0: &Ifd, max_pixels: usize) -> Result<Image> {
    let none = "SONY file has no raw image fcs-raw can find";
    // Four BYTEs holding a pointer in the file's byte order.
    let at = match tiff.bytes_of(ifd0, DNG_PRIVATE_DATA)? {
        Some(&[a, b, c, d]) if tiff.little => u32::from_le_bytes([a, b, c, d]),
        Some(&[a, b, c, d]) => u32::from_be_bytes([a, b, c, d]),
        _ => return Err(none.into()),
    } as usize;
    let blocks = tiff
        .bytes
        .get(at..)
        .filter(|b| b.starts_with(b"\0MRI"))
        .ok_or(none)?;
    let mut p = 8;
    let prd = loop {
        let name = blocks.get(p..p + 4).ok_or(none)?;
        let len = blocks.get(p + 4..p + 8).ok_or(none)?;
        let len = u32::from_le_bytes([len[0], len[1], len[2], len[3]]);
        if name == b"\0PRD" {
            break blocks.get(p + 8..p + 8 + len as usize).ok_or(none)?;
        }
        p += 8 + len as usize;
    };
    let word = |i: usize| {
        prd.get(i..i + 2)
            .map(|b| usize::from(u16::from_le_bytes([b[0], b[1]])))
    };
    let (rows, w) = (word(8).ok_or(none)?, word(10).ok_or(none)?);
    if w == 0 || rows == 0 || w.saturating_mul(rows) > max_pixels {
        return Err(format!("SONY RAW has unsupported size {w}x{rows}").into());
    }
    let data = tiff
        .bytes
        .get(tiff.uint(ifd0, SUB_IFDS)? as usize..)
        .ok_or(none)?;
    Ok(Image {
        width: w,
        height: rows,
        data: sony::decode_columns(data, w, rows)?,
        cfa: None,
        hint: None,
        area: (0, 0, w as u32, rows as u32),
        crop: (0, 0, w as u32, rows as u32),
        black: None,
        white: Some(4095.0),
    })
}

/// Leaf's private data, named entries ("PKTS"), one of which marks rows stored folded.
const LEAF_DATA: u16 = 0x8606;

/// The value of the entry `name` in a Leaf file's private data.
/// Each entry: "PKTS", a 4-byte version, a 40-byte name, a 4-byte size, the value.
fn leaf_entry<'a>(tiff: &Tiff<'a>, ifd0: &Ifd, name: &[u8]) -> Option<&'a [u8]> {
    let data = tiff.bytes_of(ifd0, LEAF_DATA).ok()??;
    let at = data.windows(4).enumerate().find_map(|(at, w)| {
        let named = data.get(at + 8..at + 48)?.split(|&b| b == 0).next() == Some(name);
        (w == b"PKTS" && named).then_some(at)
    })?;
    let size = u32::from_be_bytes(data.get(at + 48..at + 52)?.try_into().ok()?) as usize;
    data.get(at + 52..(at + 52).checked_add(size)?)
}

/// Whether a Leaf file stores its rows folded, top and bottom in turn: its private data
/// has a non-zero "Rows_data" entry, as only the AFi-II 12 of the corpus's Leaf backs does.
fn leaf_folded(tiff: &Tiff, ifd0: &Ifd) -> bool {
    leaf_entry(tiff, ifd0, b"Rows_data").is_some_and(|v| v.iter().any(|&b| b != 0))
}

/// A Leaf back's filter, its entry giving each position's colour (0 blue, 1 red, 2 and 3
/// the greens): "1 3 2 0" is RGGB and "2 0 1 3" GBRG, as LibRaw reads the corpus's three.
fn leaf_filter(tiff: &Tiff, ifd0: &Ifd) -> Option<[u8; 4]> {
    let text = leaf_entry(tiff, ifd0, b"CaptProf_mosaic_pattern")?;
    let codes = text
        .split(|&b| b == 0)
        .next()?
        .split(|b| b.is_ascii_whitespace());
    let colours: Option<Vec<u8>> = codes
        .map(|c| match c {
            b"0" => Some(2),
            b"1" => Some(0),
            b"2" | b"3" => Some(1),
            _ => None,
        })
        .collect();
    colours?.try_into().ok()
}

/// A Leaf back's rotation of the image (degrees, as text) as an EXIF orientation.
fn leaf_rotation(tiff: &Tiff, ifd0: &Ifd) -> Option<u32> {
    let text = leaf_entry(tiff, ifd0, b"ImgProf_rotation_angle")?;
    match text.split(|&b| b == 0).next()? {
        b"90" => Some(6),
        b"180" => Some(3),
        b"270" => Some(8),
        _ => None,
    }
}

/// Rows stored top, bottom, second, second from the bottom and so on, in their order.
fn unfold_rows(data: &[u16], w: usize, h: usize) -> Vec<u16> {
    let mut out = vec![0; data.len()];
    for (i, row) in data.chunks_exact(w).take(h).enumerate() {
        let y = if i % 2 == 0 { i / 2 } else { h - 1 - i / 2 };
        out[y * w..][..w].copy_from_slice(row);
    }
    out
}

/// Kodak's DCS 460 and EOS DCS write companded 8-bit samples: the largest uncompressed
/// greyscale image, each sample the level IFD0's 256-entry GrayResponseCurve gives it.
fn companded_image(tiff: &Tiff, ifds: &[Ifd], max_pixels: usize) -> Result<Image> {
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
        return Err(format!("companded TIFF has unsupported size {w}x{h}").into());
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
    let area = crate::headerless::dark_edges(&data, w, h);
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
fn kdc_packed(tiff: &Tiff, ifd0: &Ifd, max_pixels: usize) -> Result<Image> {
    let kdc_at = tiff.uint(ifd0, KDC_IFD)? as usize;
    let kdc = tiff.ifd(kdc_at)?;
    let (w, h) = (
        tiff.uint(&kdc, KDC_WIDTH)? as usize,
        tiff.uint(&kdc, KDC_HEIGHT)? as usize,
    );
    if w == 0 || h == 0 || w.saturating_mul(h) > max_pixels {
        return Err(format!("Kodak KDC has unsupported size {w}x{h}").into());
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
        .ok_or("Kodak KDC is too large")?;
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

/// A Canon lossless JPEG cut into `slices` (count, width, last width), whole if none.
fn canon_lossless(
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
    let total = jh.checked_mul(jw * comps).ok_or("CR2 is too large")?;
    if width == 0 || total % width != 0 || total > max_pixels {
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
        return canon_image(tiff, ifd0, data, width, height);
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
    canon_image(tiff, ifd0, data, width, height)
}

/// The image of an undamaged stream, slice by slice, each its rows top to bottom, put where it
/// belongs as it is read.
fn in_slices(stream: &[u8], widths: &[usize], width: usize, total: usize) -> Option<Vec<u16>> {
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
fn canon_image(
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

/// Canon's sRAW chroma is stored at about a quarter to the full scale of JPEG's, by camera
/// generation: 2 fits all 16 corpus cameras' previews within a few tenths of their best,
/// and Sony's as well.
const CHROMA_GAIN: f32 = 2.0;

/// Subsampled YCbCr MCUs (Canon's sRAW 2x1 luma per MCU, its mRAW and Sony's 2x2), each
/// MCU's luma then Cb and Cr centred on 16384, as interleaved RGB the size of the luma
/// plane, chroma repeated over its MCU.
/// The coefficients are JPEG's with chroma doubled; the preview fit takes up the rest.
fn ycc_rgb(mcus: &[u16], cols: usize, rows: usize, luma: usize) -> (Vec<u16>, usize, usize) {
    let (sv, n) = (luma / 2, luma + 2);
    let (w, h) = (cols * 2, rows * sv);
    let mut rgb = vec![0u16; w * h * 3];
    for (i, mcu) in mcus.chunks_exact(n).enumerate() {
        let (r, m) = (i / cols, i % cols);
        let cb = (f32::from(mcu[luma]) - 16384.0) * CHROMA_GAIN;
        let cr = (f32::from(mcu[luma + 1]) - 16384.0) * CHROMA_GAIN;
        for (k, &y) in mcu[..luma].iter().enumerate() {
            let y = f32::from(y);
            let px = ((r * sv + k / 2) * w + m * 2 + k % 2) * 3;
            let out = [
                y + 1.402 * cr,
                y - 0.344_136 * cb - 0.714_136 * cr,
                y + 1.772 * cb,
            ];
            for (slot, v) in rgb[px..px + 3].iter_mut().zip(out) {
                *slot = v.clamp(0.0, 65535.0) as u16;
            }
        }
    }
    (rgb, w, h)
}

/// Panasonic's IFD0 tags: the sensor's size, the borders of the area it exposes, the raw
/// format's generation, its depth and compression, and where the samples start.
const PANA_WIDTH: u16 = 0x02;
const PANA_HEIGHT: u16 = 0x03;
const PANA_BORDERS: [u16; 4] = [0x04, 0x05, 0x06, 0x07]; // top, left, bottom, right
const PANA_CFA: u16 = 0x09;
const PANA_BITS: u16 = 0x0a;
const PANA_COMPRESSION: u16 = 0x0b;
const PANA_BLACK: [u16; 3] = [0x1c, 0x1d, 0x1e];
const PANA_FORMAT: u16 = 0x2d;
const PANA_DATA: u16 = 0x118;
const PANA_JPEG: u16 = 0x2e;
const PANA_COMPRESSED: u32 = 34316;

/// Panasonic RW2 and RWL, and the RAW files before them.
/// The image, and whether damage left only part of it.
fn panasonic_image(
    tiff: &Tiff,
    ifd0: &Ifd,
    make: &str,
    max_pixels: usize,
) -> Result<(Image, bool)> {
    let w = tiff.uint(ifd0, PANA_WIDTH)? as usize;
    let h = tiff.uint(ifd0, PANA_HEIGHT)? as usize;
    // The last clause is what `pana_lines::decode_packed` assumes; no real file comes near it.
    if w == 0
        || h == 0
        || w.saturating_mul(h) > max_pixels
        || (w + 128).saturating_mul(h) > usize::MAX / 32
    {
        return Err(format!("{make} RAW has unsupported size {w}x{h}").into());
    }
    let format = tiff.uint_or(ifd0, PANA_FORMAT, 0)?;
    let bits = tiff.uint_or(ifd0, PANA_BITS, 12)?;
    let compression = tiff.uint_or(ifd0, PANA_COMPRESSION, 0)?;
    let start = match tiff.get(ifd0, PANA_DATA)? {
        Some(v) if !v.is_empty() => v[0] as usize,
        _ => tiff.uint(ifd0, STRIP_OFFSETS)? as usize,
    };
    let data = tiff
        .bytes
        .get(start..)
        .ok_or("Panasonic raw data lies outside the file")?;
    let mut partial = false;
    let samples = match (format, compression) {
        (0..=5, _) => {
            // The generations differ in ways the tags do not all say: the 14-pixel codec, or
            // whole samples in 128-bit words with blocks swapped at 0x2008, 0x1ff8 or not at
            // all and rows aligned to words or not. Of the ways the data is long enough for,
            // whichever reads smoothest over the first rows is right.
            type Decode<'d> = Box<dyn Fn(usize) -> Vec<u16> + Sync + 'd>;
            let mut decoders: Vec<Decode> = Vec::new();
            // The codec takes 16 bytes per 14 pixels, whole samples 16 per 128/bits: a way of
            // reading that needs more data than the file has is not this file's.
            let fits = |bytes: usize| bytes <= data.len();
            if compression == PANA_COMPRESSED && format <= 4 && fits(w.div_ceil(14) * h * 16) {
                // RW2 and RWL (which point at their data with tag 0x118) swap their blocks'
                // parts at 0x2008; the RAW files before them do not.
                let split = if tiff.get(ifd0, PANA_DATA)?.is_some() {
                    0x2008
                } else {
                    0
                };
                decoders.push(Box::new(move |rows| {
                    panasonic::decode_v4(data, w, rows, split)
                }));
            }
            if compression != PANA_COMPRESSED {
                decoders.push(Box::new(move |rows| {
                    unpack_guess(data, w, rows, bits, make).unwrap_or_default()
                }));
            }
            let per_word = 128 / bits.max(1) as usize;
            if matches!(bits, 12 | 14)
                && (fits((w * h).div_ceil(per_word) * 16) || fits(w.div_ceil(per_word) * h * 16))
            {
                for split in [0, 0x2008, 0x1ff8] {
                    for aligned in [true, false] {
                        decoders.push(Box::new(move |rows| {
                            panasonic::decode_packed(data, w, rows, bits, split, aligned)
                        }));
                    }
                }
            }
            let rows = h.min(96);
            let scored: Vec<_> = decoders
                .par_iter()
                .map(|d| {
                    let v = d(rows);
                    let score = rough_score(&v, w, rows);
                    (d, v, score)
                })
                .collect();
            let (best, sample, _) = scored
                .into_iter()
                .min_by_key(|&(_, _, score)| score)
                .ok_or_else(|| {
                    format!("Panasonic raw format {format} at {bits} bits is not supported yet")
                })?;
            if looks_like_noise(&sample, w, rows) {
                return Err(format!(
                    "Panasonic raw format {format} is coded in a way fcs-raw does not read yet"
                )
                .into());
            }
            best(h)
        }
        (6, _) if matches!(bits, 12 | 14) => {
            let per_block = if bits == 12 { 14 } else { 11 };
            if data.len() < (w * h).div_ceil(per_block) * 16 {
                return Err("Panasonic raw data ends early".into());
            }
            panasonic::decode_v6(data, w, h, bits)
        }
        // Nine 14-bit samples to a 128-bit word, run on from row to row.
        (7, _) if bits == 14 => {
            if data.len() < (w * h).div_ceil(9) * 16 {
                return Err("Panasonic raw data ends early".into());
            }
            panasonic::decode_packed(data, w, h, bits, 0, false)
        }
        (8, _) => {
            let samples;
            (samples, partial) = panasonic::decode_v8(
                tiff.bytes,
                |t| {
                    tiff.bytes_of(ifd0, t)?
                        .ok_or_else(|| format!("Panasonic raw format 8 lacks tag {t:#x}").into())
                },
                w,
                h,
            )?;
            samples
        }
        (f, _) => return Err(format!("Panasonic raw format {f} is not supported yet").into()),
    };
    // A guess that could not read the data comes back empty, and may still score best.
    if samples.len() < w * h {
        return Err("Panasonic raw data ends early".into());
    }
    let [top, left, bottom, right] = PANA_BORDERS.map(|t| tiff.uint_or(ifd0, t, 0).unwrap_or(0));
    let area = geometry::active_area(w as u32, h as u32, top, left, bottom, right)
        .unwrap_or((0, 0, w as u32, h as u32));
    let black = masked_black(&samples, w, area).or_else(|| {
        let [r, g, b] = PANA_BLACK.map(|t| {
            tiff.get(ifd0, t)
                .ok()
                .flatten()
                .and_then(|v| v.first().copied())
        });
        Some([r?, g?, g?, b?].map(|v| v as f32))
    });
    // Tag 9 names the filter at the sensor's corner: 1 RGGB, 2 GRBG, 3 GBRG, 4 BGGR.
    let hint = match tiff.uint_or(ifd0, PANA_CFA, 0)? {
        1 => Some([0, 1, 1, 2]),
        2 => Some([1, 0, 2, 1]),
        3 => Some([1, 2, 0, 1]),
        4 => Some([2, 1, 1, 0]),
        _ => None,
    }
    .map(|c: [u8; 4]| shifted(c, area.0, area.1));
    let image = Image {
        width: w,
        height: h,
        data: samples,
        cfa: None,
        hint,
        area,
        crop: (0, 0, area.2, area.3),
        black,
        white: None,
    };
    Ok((image, partial))
}

/// A 2x2 filter given at the sensor's corner, as seen from `(x, y)`.
pub(crate) fn shifted(cfa: [u8; 4], x: u32, y: u32) -> [u8; 4] {
    let (dx, dy) = ((x & 1) as usize, (y & 1) as usize);
    [0, 1, 2, 3].map(|p| cfa[(((p >> 1) + dy) & 1) * 2 + (((p & 1) + dx) & 1)])
}

/// The lossless JPEG's frame: height, width and components.
/// A lossless JPEG's frame in MCUs: rows, columns, samples per MCU, and how many of those
/// are luma (1 unless chroma is subsampled, as in Canon's sRAW).
fn lossless_frame(data: &[u8]) -> Option<(usize, usize, usize, usize)> {
    let mut pos = 2;
    while pos + 4 <= data.len() {
        if data[pos] != 0xFF {
            return None;
        }
        let marker = data[pos + 1];
        let len = usize::from(u16::from_be_bytes([data[pos + 2], data[pos + 3]]));
        if marker == 0xC3 {
            let f = data.get(pos + 4..pos + 10)?;
            let h = usize::from(u16::from_be_bytes([f[1], f[2]]));
            let w = usize::from(u16::from_be_bytes([f[3], f[4]]));
            let (sh, sv) = match data.get(pos + 11) {
                Some(&s @ (0x21 | 0x22)) if f[5] == 3 => (2, usize::from(s & 15)),
                _ => (1, 1),
            };
            return Some((h / sv, w / sh, usize::from(f[5]) + sh * sv - 1, sh * sv));
        }
        pos += 2 + len;
    }
    None
}

/// Black per filter position from the masked columns left of `area` (or the rows above
/// it). Which of them are masked is read from the samples, not the maker note's borders,
/// which some cameras set past the first exposed columns: the run of columns from the edge
/// that stay at the darkest level, less one at each end where the sensor bleeds.
pub(crate) fn masked_black(data: &[u16], width: usize, (ax, ay, aw, ah): Rect) -> Option<[f32; 4]> {
    let (ax, ay, aw, ah) = (ax as usize, ay as usize, aw as usize, ah as usize);
    let mean = |pixels: &mut dyn Iterator<Item = usize>| {
        let (sum, n) = pixels.fold((0u64, 0u64), |(s, n), i| (s + u64::from(data[i]), n + 1));
        sum as f64 / n.max(1) as f64
    };
    let col_means: Vec<f64> = (0..ax)
        .map(|x| mean(&mut (ay..ay + ah).step_by(4).map(|y| y * width + x)))
        .collect();
    let row_means: Vec<f64> = (0..ay)
        .map(|y| mean(&mut (ax..ax + aw).step_by(4).map(|x| y * width + x)))
        .collect();
    let dark_run = |means: &[f64]| {
        let lo = means.iter().copied().fold(f64::INFINITY, f64::min);
        let n = means
            .iter()
            .take_while(|&&m| m <= lo + (lo * 0.02).max(16.0))
            .count();
        (n >= 6).then(|| 1..n - 1)
    };
    let (cols, rows) = if let Some(cols) = dark_run(&col_means) {
        (cols, ay..ay + ah)
    } else {
        (ax..ax + aw, dark_run(&row_means)?)
    };
    let mut sum = [0u64; 4];
    let mut n = [0u64; 4];
    for y in rows {
        for x in cols.clone() {
            // Positions counted from the area's corner, as Black holds them.
            let p = ((y + 2 - ay % 2) & 1) * 2 + ((x + 2 - ax % 2) & 1);
            sum[p] += u64::from(data[y * width + x]);
            n[p] += 1;
        }
    }
    (n.iter().all(|&c| c > 0)).then(|| [0, 1, 2, 3].map(|p| sum[p] as f32 / n[p] as f32))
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

/// The image's filter, from its metadata or else from its samples: the greens are the
/// diagonal whose neighbours correlate best (red and blue can match in level, as GITUP's
/// do, but not move together as closely). Which of the other two is red no longer matters
/// once the colour is fitted to the preview; without one it is a guess.
fn filter_of(image: &Image) -> [u8; 4] {
    let (ax, ay, aw, ah) = image.area;
    let (ax, ay, aw, ah) = (ax as usize, ay as usize, aw as usize, ah as usize);
    // Sums of a, b, a², b² and ab for each diagonal pair.
    let add = |s: &mut [u64; 5], a: u16, b: u16| {
        let (a, b) = (u64::from(a), u64::from(b));
        for (acc, v) in s.iter_mut().zip([a, b, a * a, b * b, a * b]) {
            *acc += v;
        }
    };
    let step = 2 * (ah / 128).max(1);
    let rows = ah.saturating_sub(1).div_ceil(step);
    let n = (rows * aw.saturating_sub(1).div_ceil(2)) as f64;
    let [main, anti] = (0..rows)
        .into_par_iter()
        .map(|k| {
            let row = |dy: usize| &image.data[(ay + k * step + dy) * image.width + ax..][..aw];
            let mut sums = [[0u64; 5]; 2];
            let quads = row(0)
                .as_chunks::<2>()
                .0
                .iter()
                .zip(row(1).as_chunks::<2>().0);
            for (&[a, b], &[c, d]) in quads {
                add(&mut sums[0], a, d);
                add(&mut sums[1], b, c);
            }
            sums
        })
        .reduce(
            || [[0; 5]; 2],
            |a, b| std::array::from_fn(|k| std::array::from_fn(|i| a[k][i] + b[k][i])),
        )
        .map(|sums| sums.map(|v| v as f64));
    let corr = |[a, b, aa, bb, ab]: [f64; 5]| {
        let cov = ab - a * b / n;
        cov / ((aa - a * a / n) * (bb - b * b / n))
            .sqrt()
            .max(f64::MIN_POSITIVE)
    };
    // Greens share a level where red and blue rarely do: a clear split of the diagonals'
    // levels decides first (Kodak's companded DCS 460, whose correlations tie).
    let close = |s: [f64; 5]| (s[0] - s[1]).abs() <= 0.03 * s[0].max(s[1]);
    let apart = |s: [f64; 5]| s[0].max(s[1]) > 1.25 * s[0].min(s[1]);
    let main_green = if close(main) && apart(anti) {
        true
    } else if close(anti) && apart(main) {
        false
    } else {
        corr(main) >= corr(anti)
    };
    let guess = if main_green {
        [1, 0, 2, 1]
    } else {
        [0, 1, 1, 2]
    };
    // A hint whose greens agree with the samples also says which of the others is red.
    match image.hint {
        Some(h) if (h[0] == 1) == (guess[0] == 1) => h,
        _ => guess,
    }
}

/// The finished [`Raw`]: levels, filter and colour.
pub(crate) fn finish(image: Image, previews: &[&[u8]], orientation: u32) -> Raw {
    finish_with(image, previews, &[], orientation)
}

/// As [`finish`], fitting to `thumbnails` (decoded RGB) where no JPEG preview fits.
pub(crate) fn finish_with(
    image: Image,
    previews: &[&[u8]],
    thumbnails: &[Rgb8],
    orientation: u32,
) -> Raw {
    let previews = fit::Previews::new(previews, thumbnails, &DEFAULT_TONE_CURVE);
    finish_fitted(image, &previews, orientation)
}

/// As [`finish_with`], to previews gathered (and perhaps decoded) already.
pub(crate) fn finish_fitted(image: Image, previews: &fit::Previews, orientation: u32) -> Raw {
    // Three samples a pixel are full colour (Canon's sRAW), with no filter to find.
    let cpp = if image.data.len() == image.width * image.height * 3 {
        3
    } else {
        1
    };
    let (guess, stated) = match image.cfa {
        _ if cpp == 3 => (None, true),
        Some(_) => (None, true),
        None => {
            let guess = filter_of(&image);
            (Some(guess), image.hint == Some(guess))
        }
    };
    let cfa = image.cfa.or(guess.map(Cfa::bayer));
    let (ax, ay, aw, ah) = image.area;
    let white = image.white.unwrap_or_else(|| {
        let rows = (ay as usize..(ay + ah) as usize).into_par_iter();
        let top = rows.map(|y| {
            let row = &image.data[(y * image.width + ax as usize) * cpp..][..aw as usize * cpp];
            row.iter().fold(0, |top, &v| v.max(top))
        });
        f32::from(top.max().unwrap_or(0))
    });
    let black = image.black.unwrap_or([0.0; 4]);
    let mut raw = Raw {
        width: image.width,
        height: image.height,
        cpp,
        data: image.data,
        cfa,
        active_area: image.area,
        crop: image.crop,
        black: Black {
            repeat: if cpp == 3 { (1, 1) } else { (2, 2) },
            levels: if cpp == 3 {
                black[..3].to_vec()
            } else {
                black.to_vec()
            },
            ..Black::default()
        },
        white: [white.max(black.iter().copied().fold(0.0, f32::max) + 1.0); 3],
        neutral: [1.0; 3],
        xyz_to_cam: None,
        hue_sat_map: None,
        look_table: None,
        tone_curve: Some(DEFAULT_TONE_CURVE.to_vec()),
        exposure: 0.0,
        warp: None,
        orientation: if (1..=8).contains(&orientation) {
            orientation as u16
        } else {
            1
        },
        partial: false,
    };
    let mut taken = Vec::new();
    let mut fit = |raw: &Raw| previews.fit(raw, &mut taken);
    let mut fitted = fit(&raw);
    if let Some(guess) = guess {
        // The filter was read from the samples: keep whichever reading fits the preview
        // best, red and blue either way round and the greens on either diagonal. A hint the
        // greens agree with gives way only to red and blue swapped fitting at least twice as
        // well: Kodak's Z990 says RGGB of a BGGR sensor (fits 4x apart), while a monochrome
        // preview (the P712's) fits either within a percent.
        let margin = if stated { 2.0 } else { 1.0 };
        let bayers = [[0, 1, 1, 2], [2, 1, 1, 0], [1, 0, 2, 1], [1, 2, 0, 1]];
        let swapped = guess.map(|c| 2 - c);
        for other in bayers
            .into_iter()
            .filter(|&b| b != guess && (!stated || b == swapped))
        {
            let keep = raw.cfa;
            raw.cfa = Some(Cfa::bayer(other));
            match fit(&raw) {
                Some(found) if fitted.is_none_or(|(_, residual)| found.1 * margin < residual) => {
                    fitted = Some(found)
                }
                _ => raw.cfa = keep,
            }
        }
    }
    if let Some(f) = fitted.map(|(f, _)| f).or_else(|| fit::grey_world(&raw)) {
        raw.xyz_to_cam = Some(f.xyz_to_cam);
        raw.neutral = f.neutral;
        raw.exposure = f.exposure;
    }
    raw
}

#[cfg(test)]
pub(crate) mod tests {
    type Entry = (u16, u16, u32, u32);

    /// A little-endian TIFF whose IFD0 holds a `w`x`h` CFA raw of `bits`, coded `compression`,
    /// in one strip. `tail(at)` gives more entries and the bytes to put at `at`, after the strip.
    fn camera_file(
        make: &str,
        compression: u32,
        (w, h, bits): (u32, u32, u32),
        strip: &[u8],
        tail: impl Fn(u32) -> (Vec<Entry>, Vec<u8>),
    ) -> Vec<u8> {
        let make = format!("{make}\0");
        let make_at = 8 + 2 + 12 * (8 + tail(0).0.len() as u32) + 4;
        let strip_at = make_at + make.len() as u32;
        let (extra, bytes) = tail(strip_at + strip.len() as u32);
        let mut entries = vec![
            (IMAGE_WIDTH, 4, 1, w),
            (IMAGE_LENGTH, 4, 1, h),
            (BITS_PER_SAMPLE, 3, 1, bits),
            (COMPRESSION, 3, 1, compression),
            (PHOTOMETRIC, 3, 1, CFA),
            (MAKE, 2, make.len() as u32, make_at),
            (STRIP_OFFSETS, 4, 1, strip_at),
            (STRIP_BYTE_COUNTS, 4, 1, strip.len() as u32),
        ];
        entries.extend(extra);
        entries.sort_by_key(|e| e.0);
        let mut file = b"II*\0\x08\0\0\0".to_vec();
        file.extend(directory(&entries));
        file.extend(make.as_bytes());
        file.extend(strip);
        file.extend(bytes);
        file
    }

    /// A CR2: "CR" at byte 8, and its fourth directory's lossless JPEG of 8x4 two-component
    /// samples, one slice 16 wide.
    fn cr2_file() -> Vec<u8> {
        let samples: Vec<u16> = (0..64).map(|i| 1000 + i % 16 * 6).collect();
        let stream = crate::jpeg::tests::encode(&samples, 8, 2, 12, 1);
        let mut file = b"II*\0\x10\0\0\0CR\x02\0\0\0\0\0".to_vec();
        // Directories at 16, 34, 52 and 70, each pointing at the next; Make and data after.
        file.extend(directory(&[(MAKE, 2, 6, 112)]));
        file.extend(directory(&[(IMAGE_WIDTH, 4, 1, 1)]));
        file.extend(directory(&[(IMAGE_WIDTH, 4, 1, 1)]));
        file.extend(directory(&[
            (COMPRESSION, 3, 1, OLD_JPEG),
            (STRIP_OFFSETS, 4, 1, 118),
            (STRIP_BYTE_COUNTS, 4, 1, stream.len() as u32),
        ]));
        for (next_at, next) in [(30, 34u32), (48, 52), (66, 70)] {
            file[next_at..next_at + 4].copy_from_slice(&next.to_le_bytes());
        }
        file.extend(b"Canon\0");
        file.extend(stream);
        file
    }

    fn no_tail(_: u32) -> (Vec<Entry>, Vec<u8>) {
        (vec![], vec![])
    }

    /// An EXIF directory at `at` whose maker note is `note`.
    fn exif_note(at: u32, note: &[u8]) -> (Vec<Entry>, Vec<u8>) {
        let mut bytes = directory(&[(MAKER_NOTE, 7, note.len() as u32, at + 18)]);
        bytes.extend(note);
        (vec![(EXIF_IFD, 4, 1, at)], bytes)
    }

    /// One file per maker codec, for the fuzzer's seeds.
    pub(crate) fn fuzz_seeds() -> Vec<(&'static str, Vec<u8>)> {
        let (nikon, header) = crate::nikon::tests::fuzz_strip();
        // Big-endian, as its compression header is: one entry, the header at 26.
        let mut nikon_note = b"Nikon\0\x02\x10\0\0MM\0*\0\0\0\x08\0\x01".to_vec();
        nikon_note.extend(NIKON_COMPRESSION_HEADER.to_be_bytes());
        nikon_note.extend(7u16.to_be_bytes());
        nikon_note.extend((header.len() as u32).to_be_bytes());
        nikon_note.extend(26u32.to_be_bytes());
        nikon_note.extend([0; 4]);
        nikon_note.extend(&header);
        let (pentax, table) = crate::pentax::tests::fuzz_strip();
        // Big-endian, as the K10D's table is: one entry, the table 28 bytes into the note.
        let mut pentax_note = b"PENTAX \0MM\0\x01".to_vec();
        pentax_note.extend(PENTAX_HUFFMAN.to_be_bytes());
        pentax_note.extend(7u16.to_be_bytes());
        pentax_note.extend((table.len() as u32).to_be_bytes());
        pentax_note.extend(28u32.to_be_bytes());
        pentax_note.extend([0; 4]);
        pentax_note.extend(&table);
        let [(v1, starts), (v2, _), (v3, _)] = crate::samsung::tests::fuzz_strips();
        // Each takes its maker's path only so: Olympus when shorter than packed 12-bit
        // samples, Hasselblad when its scan reads as pairs.
        let olympus = crate::olympus::tests::fuzz_strip();
        assert!(olympus.len() < 64 * 16 * 3 / 2);
        let hasselblad = crate::hasselblad::tests::fuzz_strip();
        assert!(hasselblad::pairs_scan(&hasselblad).is_some());
        let lossless: Vec<u16> = (0..128).map(|i| 1500 + i % 16 * 4).collect();
        // Panasonic's tags in IFD0 of an "IIU" file: its size, depth, format and codec.
        let mut rw2 = b"IIU\0\x08\0\0\0".to_vec();
        let pana_at = 8 + 2 + 12 * 6 + 4;
        rw2.extend(directory(&[
            (PANA_WIDTH, 3, 1, 28),
            (PANA_HEIGHT, 3, 1, 4),
            (PANA_BITS, 3, 1, 12),
            (PANA_COMPRESSION, 3, 1, PANA_COMPRESSED),
            (STRIP_OFFSETS, 4, 1, pana_at),
            (PANA_FORMAT, 3, 1, 4),
        ]));
        rw2.extend([0; 2 * 4 * 16]);
        vec![
            ("sony_lossless.arw", arw6_file(14, None).0),
            (
                "nikon.nef",
                camera_file("NIKON", NIKON, (6, 4, 12), &nikon, |at| {
                    exif_note(at, &nikon_note)
                }),
            ),
            (
                "pentax.pef",
                camera_file("PENTAX", PENTAX, (64, 16, 12), &pentax, |at| {
                    exif_note(at, &pentax_note)
                }),
            ),
            (
                "olympus.orf",
                camera_file("OLYMPUS", UNCOMPRESSED, (64, 16, 12), &olympus, no_tail),
            ),
            (
                "samsung_v1.srw",
                camera_file("SAMSUNG", SAMSUNG_PACKED, (16, 4, 12), &v1, |at| {
                    let table = starts.iter().flat_map(|s| s.to_le_bytes()).collect();
                    (vec![(SAMSUNG_ROWS, 4, 1, at)], table)
                }),
            ),
            (
                "samsung_v2.srw",
                camera_file("SAMSUNG", SAMSUNG_CODED, (20, 20, 12), &v2, no_tail),
            ),
            (
                "samsung_v3.srw",
                camera_file("SAMSUNG", PACKBITS, (64, 4, 12), &v3, no_tail),
            ),
            (
                "kodak.dcr",
                camera_file(
                    "Kodak",
                    KODAK,
                    (32, 8, 12),
                    &crate::kodak::tests::fuzz_strip(),
                    no_tail,
                ),
            ),
            (
                "hasselblad.3fr",
                camera_file(
                    "Hasselblad",
                    LOSSLESS_JPEG,
                    (8, 4, 16),
                    &hasselblad,
                    no_tail,
                ),
            ),
            (
                "leaf.mos",
                camera_file(
                    "Leaf",
                    LOSSLESS_JPEG,
                    (16, 8, 12),
                    &crate::jpeg::tests::encode(&lossless, 16, 1, 12, 1),
                    no_tail,
                ),
            ),
            (
                "sony_blocks.arw",
                camera_file("SONY", SONY, (32, 8, 12), &[0x55; 256], no_tail),
            ),
            ("panasonic.rw2", rw2),
            ("canon.cr2", cr2_file()),
            (
                "kodak_dc50.kdc",
                camera_file(
                    "Kodak",
                    RADC,
                    (756, 504, 8),
                    &radc::flat_stream(768, 512),
                    |at| {
                        let rate = [152u32, 100].iter().flat_map(|v| v.to_le_bytes()).collect();
                        (vec![(COMPRESSED_BITS_PER_PIXEL, 5, 1, at)], rate)
                    },
                ),
            ),
        ]
    }

    use super::*;
    use googletest::prelude::*;
    use rstest::rstest;

    /// A directory of `(tag, kind, count, value)` entries, little-endian.
    fn directory(entries: &[(u16, u16, u32, u32)]) -> Vec<u8> {
        let mut out = (entries.len() as u16).to_le_bytes().to_vec();
        for &(tag, kind, count, value) in entries {
            out.extend(tag.to_le_bytes());
            out.extend(kind.to_le_bytes());
            out.extend(count.to_le_bytes());
            out.extend(value.to_le_bytes());
        }
        out.extend([0; 4]);
        out
    }

    /// A TIFF whose IFD0 points at an EXIF directory holding `note` (at byte 44) as its
    /// maker note.
    fn with_maker_note(note: &[u8]) -> Vec<u8> {
        let mut file = b"II*\0\x08\0\0\0".to_vec();
        file.extend(directory(&[(EXIF_IFD, 4, 1, 26)]));
        file.extend(directory(&[(MAKER_NOTE, 7, note.len() as u32, 44)]));
        file.extend(note);
        file
    }

    #[gtest]
    fn olympus_notes_give_black_and_preview_either_way_they_are_written() {
        let jpeg = [0xFF, 0xD8, 0xFF, 0xD9];
        // Newer: offsets from the note's start, directories by offset, black at 12 bits
        // for samples of 14.
        let mut note = b"OLYMPUS\0II\x03\0".to_vec();
        note.extend(directory(&[
            (OLYMPUS_CAMERA_SETTINGS, 13, 1, 42),
            (OLYMPUS_IMAGE_PROCESSING, 13, 1, 72),
        ]));
        note.extend(directory(&[
            (OLYMPUS_PREVIEW_START, 4, 1, 110),
            (OLYMPUS_PREVIEW_LENGTH, 4, 1, 4),
        ]));
        note.extend(directory(&[
            (OLYMPUS_BLACK_LEVEL2, 3, 4, 102),
            (OLYMPUS_VALID_BITS, 3, 2, 14),
        ]));
        note.extend([255u16, 254, 253, 252].iter().flat_map(|v| v.to_le_bytes()));
        note.extend(jpeg);
        let file = with_maker_note(&note);
        let tiff = Tiff::new(&file).unwrap();
        let ifd0 = tiff.ifd(8).unwrap();
        expect_that!(
            olympus_black(&tiff, &ifd0),
            some(eq([1020.0, 1016.0, 1012.0, 1008.0]))
        );
        expect_that!(olympus_preview(&tiff, &ifd0), some(eq(&jpeg[..])));
        // Cut short, the note gives nothing.
        let file = with_maker_note(&note[..50]);
        let tiff = Tiff::new(&file).unwrap();
        expect_that!(olympus_black(&tiff, &ifd0), none());
        expect_that!(olympus_preview(&tiff, &ifd0), none());

        // Older: offsets from the file's start, directories written in place, black as the
        // samples hold it. The note starts at 44, its directory at 52.
        let mut note = b"OLYMP\0\x02\0".to_vec();
        note.extend(directory(&[
            (OLYMPUS_BLACK_LEVEL, 3, 4, 112),
            (OLYMPUS_CAMERA_SETTINGS, 7, 30, 82),
        ]));
        note.extend(directory(&[
            (OLYMPUS_PREVIEW_START, 4, 1, 120),
            (OLYMPUS_PREVIEW_LENGTH, 4, 1, 4),
        ]));
        note.extend([63u16, 64, 65, 66].iter().flat_map(|v| v.to_le_bytes()));
        note.extend(jpeg);
        let file = with_maker_note(&note);
        let tiff = Tiff::new(&file).unwrap();
        let ifd0 = tiff.ifd(8).unwrap();
        expect_that!(
            olympus_black(&tiff, &ifd0),
            some(eq([63.0, 64.0, 65.0, 66.0]))
        );
        expect_that!(olympus_preview(&tiff, &ifd0), some(eq(&jpeg[..])));
    }

    #[gtest]
    fn two_fields_are_put_back_in_row_order() {
        // Rows 0, 2, 4, then 1, 3, of two samples each.
        let stored = [0, 0, 2, 2, 4, 4, 1, 1, 3, 3];
        expect_that!(
            interleaved(&stored, 2, 5),
            eq(&vec![0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
        );
    }

    proptest::proptest! {
        #[test]
        fn lsb_first_rows_round_trip(
            bits in 10u32..=16,
            raw in proptest::collection::vec(proptest::num::u16::ANY, 1..40),
        ) {
            let samples: Vec<u16> = raw.iter().map(|&s| s & ((1 << bits) - 1) as u16).collect();
            let mut bytes = Vec::new();
            let (mut acc, mut have) = (0u64, 0);
            for &s in &samples {
                acc |= u64::from(s) << have;
                have += bits;
                while have >= 8 {
                    bytes.push(acc as u8);
                    acc >>= 8;
                    have -= 8;
                }
            }
            if have > 0 {
                bytes.push(acc as u8);
            }
            let got = Packing::Lsb.unpack_row(&bytes, samples.len(), bits);
            proptest::prop_assert_eq!(got, Some(samples.clone()));
            if bits == 12 {
                // The same bytes with a pad after every 15.
                let mut padded: Vec<u8> = bytes.chunks(15).flat_map(|c| {
                    let mut c = c.to_vec();
                    c.resize(16, 0xEE);
                    c
                }).collect();
                padded.resize(Packing::LsbPadded.row_bytes(samples.len(), 12).unwrap(), 0xEE);
                let got = Packing::LsbPadded.unpack_row(&padded, samples.len(), 12);
                proptest::prop_assert_eq!(got, Some(samples.clone()));
                // Most significant first, padded the same way.
                let msb: Vec<u8> = samples
                    .chunks(2)
                    .flat_map(|p| {
                        let (a, b) = (p[0], p.get(1).copied().unwrap_or(0));
                        [(a >> 4) as u8, ((a & 15) << 4 | b >> 8) as u8, b as u8]
                    })
                    .collect::<Vec<u8>>()
                    .chunks(15)
                    .flat_map(|c| {
                        let mut c = c.to_vec();
                        c.resize(16, 0xEE);
                        c
                    })
                    .collect();
                let got = Packing::MsbPadded.unpack_row(&msb, samples.len(), 12);
                proptest::prop_assert_eq!(got, Some(samples));
            }
        }
    }

    /// A one-directory Sony TIFF around an ARW6 strip of one 64 x 48 tile, and the strip.
    fn arw6_file(bits: u32, white: Option<u32>) -> (Vec<u8>, Vec<u8>) {
        use crate::arw6_testenc::{Qis, arw6_strip, one_tile_quantised};
        let (tile, _) = one_tile_quantised(64, 48, 0, Qis::REAL);
        let strip = arw6_strip(&[(0, 0, 64, 48, tile)]);
        let n = 9 + u32::from(white.is_some());
        let black_at = 8 + 2 + 12 * n + 4;
        let (make_at, data_at) = (black_at + 8, black_at + 14);
        let mut entries = vec![
            (IMAGE_WIDTH, 4, 1, 64),
            (IMAGE_LENGTH, 4, 1, 48),
            (BITS_PER_SAMPLE, 3, 1, bits),
            (COMPRESSION, 3, 1, ARW6),
            (PHOTOMETRIC, 3, 1, CFA),
            (MAKE, 2, 6, make_at),
            (STRIP_OFFSETS, 4, 1, data_at),
            (STRIP_BYTE_COUNTS, 4, 1, strip.len() as u32),
            (SONY_BLACK_LEVEL, 3, 4, black_at),
        ];
        entries.extend(white.map(|w| (WHITE_LEVEL, 4, 1, w)));
        entries.sort_by_key(|e| e.0);
        let mut file = b"II*\0\x08\0\0\0".to_vec();
        file.extend(directory(&entries));
        file.extend([512u16; 4].iter().flat_map(|v| v.to_le_bytes()));
        file.extend(b"SONY\0\0");
        file.extend(&strip);
        (file, strip)
    }

    #[gtest]
    fn a_dc50_decodes_its_whole_sensor_through_the_radc_coder() {
        // The tags say 756x504; the coder fills the 768x512 sensor.
        let stream = radc::flat_stream(768, 512);
        let entries = 11;
        let make_at = 8 + 2 + 12 * entries + 4;
        let (rate_at, data_at) = (make_at + 6, make_at + 14);
        let mut file = b"II*\0\x08\0\0\0".to_vec();
        file.extend(directory(&[
            (IMAGE_WIDTH, 4, 1, 756),
            (IMAGE_LENGTH, 4, 1, 504),
            (BITS_PER_SAMPLE, 3, 1, 8),
            (COMPRESSION, 3, 1, RADC),
            (PHOTOMETRIC, 3, 1, CFA),
            (MAKE, 2, 6, make_at),
            (STRIP_OFFSETS, 4, 1, data_at),
            (STRIP_BYTE_COUNTS, 4, 1, stream.len() as u32),
            (CFA_REPEAT_PATTERN_DIM, 3, 2, 2 | 2 << 16),
            (CFA_PATTERN, 1, 4, u32::from_le_bytes([1, 0, 2, 1])),
            (COMPRESSED_BITS_PER_PIXEL, 5, 1, rate_at),
        ]));
        file.extend(b"Kodak\0");
        file.extend([152u32, 100].iter().flat_map(|v| v.to_le_bytes()));
        file.extend(&stream);
        let raw = decode_within(&file, 1 << 20).unwrap();
        expect_that!((raw.width, raw.height), eq((768, 512)));
        expect_that!(raw.white, eq([radc::WHITE; 3]));
        expect_that!(
            raw.data,
            eq(&radc::decode(&stream, 768, 512, 1.52).unwrap())
        );
        // Cut short, the stream is refused rather than read as zeros.
        let cut = file.len() - stream.len() / 2;
        file.truncate(cut);
        expect_true!(decode_within(&file, 1 << 20).is_err());
    }

    #[gtest]
    fn a_panasonic_guess_that_reads_nothing_is_refused() {
        // Found by the fuzzer: format 3, uncompressed, too short for any reading; the empty
        // guess scored best and its image indexed past the end.
        let mut file = b"IIU\0\x08\0\0\0".to_vec();
        file.extend(directory(&[
            (PANA_WIDTH, 3, 1, 28),
            (PANA_HEIGHT, 3, 1, 4),
            (PANA_BITS, 3, 1, 12),
            (STRIP_OFFSETS, 4, 1, 8 + 2 + 12 * 5 + 4),
            (PANA_FORMAT, 3, 1, 3),
        ]));
        file.extend([0x55; 16]);
        let error = decode_within(&file, 1 << 20).err().map(|e| e.to_string());
        expect_that!(error, some(contains_substring("ends early")));
    }

    #[gtest]
    fn cr2_slice_widths_that_wrap_around_are_refused() {
        let stream = crate::jpeg::tests::encode(&[100; 16], 4, 1, 12, 1);
        let file = b"II*\0\x08\0\0\0"
            .iter()
            .copied()
            .chain(directory(&[]))
            .collect::<Vec<_>>();
        let tiff = Tiff::new(&file).unwrap();
        let ifd0 = tiff.ifd(8).unwrap();
        // 1e20 saturates to usize::MAX; adding 5 wraps to 4, the frame's own width.
        let error = canon_lossless(&tiff, &ifd0, &stream, &[1.0, 1e20, 5.0], 1 << 20);
        expect_that!(
            error.err().map(|e| e.to_string()),
            some(contains_substring("too wide"))
        );
    }

    #[gtest]
    fn an_f828_srf_decrypts_and_develops_its_four_colours() {
        let (w, h) = (3400, 4);
        // Emerald, red / blue, green, over a black of 500 in the masked columns.
        let level = [800u16, 2500, 1200, 3000];
        let samples: Vec<u16> = (0..w * h)
            .map(|i| match i % w {
                x if (3293..3343).contains(&x) => 500,
                x => level[i / w % 2 * 2 + x % 2],
            })
            .collect();
        let mut file = srf::test_file(w, h, &samples, 0x2468_ace0);
        let make_at = 8 + 2 + 12 * 4 + 4;
        let mut head = b"II*\0\x08\0\0\0".to_vec();
        head.extend(directory(&[
            (IMAGE_WIDTH, 4, 1, w as u32),
            (IMAGE_LENGTH, 4, 1, h as u32),
            (MAKE, 2, 5, make_at),
            (MODEL, 2, 9, make_at + 5),
        ]));
        head.extend(b"SONY\0DSC-F828\0");
        file[..head.len()].copy_from_slice(&head);
        let raw = decode_within(&file, 1 << 24).unwrap();
        expect_that!((raw.width, raw.height, raw.cpp), eq((w, h, 3)));
        expect_that!(raw.crop, eq((6, 0, 3287, 4)));
        // Red 2000, green (2500 + 300) / 2, blue 700, over the pedestal of 256.
        expect_that!(raw.data[(w + 10) * 3..][..3], eq([2256, 1656, 956]));
        // Another camera's SRF-shaped file is not taken for one.
        file[make_at as usize + 5..][..8].copy_from_slice(b"DSC-F717");
        expect_true!(decode_within(&file, 1 << 24).is_err());
    }

    #[gtest]
    fn an_srf_too_large_to_address_is_refused_under_any_cap() {
        let mut file = srf::test_file(3400, 4, &vec![1000; 3400 * 4], 7);
        let make_at = 8 + 2 + 12 * 4 + 4;
        let mut head = b"II*\0\x08\0\0\0".to_vec();
        // Twice this many pixels overflows a 64-bit usize.
        head.extend(directory(&[
            (IMAGE_WIDTH, 4, 1, 0xFFFF_FFFE),
            (IMAGE_LENGTH, 4, 1, 0xFFFF_FFFF),
            (MAKE, 2, 5, make_at),
            (MODEL, 2, 9, make_at + 5),
        ]));
        head.extend(b"SONY\0DSC-F828\0");
        file[..head.len()].copy_from_slice(&head);
        expect_true!(crate::decode_within(&file, usize::MAX).is_err());
    }

    #[rstest]
    #[case::white_from_its_tag(Some(15360), 30720.0)]
    #[case::white_at_the_top_of_fourteen_bits(None, 32766.0)]
    fn arw6_levels_are_doubled_to_its_samples_units(#[case] white: Option<u32>, #[case] want: f32) {
        let (file, strip) = arw6_file(14, white);
        let tiff = Tiff::new(&file).unwrap();
        let (image, _) = tiff_image(&tiff, &chain(&tiff).unwrap(), "SONY", 1 << 20).unwrap();
        assert_that!(image.black, some(eq([1024.0; 4])));
        assert_that!(image.white, some(eq(want)));
        assert_that!(image.data, eq(&arw6::decode(&strip, 64, 48).unwrap()));
    }

    #[gtest]
    fn arw6_at_twelve_bits_is_refused() {
        let (file, _) = arw6_file(12, None);
        let tiff = Tiff::new(&file).unwrap();
        let ifds = chain(&tiff).unwrap();
        expect_that!(tiff_image(&tiff, &ifds, "SONY", 1 << 20).is_err(), eq(true));
    }

    #[rstest]
    fn a_film_scan_is_taken_as_rgb(#[values(8, 16)] bits: u16) {
        let (w, h) = (4u32, 2u32);
        let samples: Vec<u16> = (0..w * h * 3).map(|i| (i * 7 + 3) as u16).collect();
        let pixels: Vec<u8> = if bits == 8 {
            samples.iter().map(|&s| s as u8).collect()
        } else {
            samples
                .iter()
                .flat_map(|&s| (s * 300).to_le_bytes())
                .collect()
        };
        let (bps_at, make_at, data_at) = (122u32, 128u32, 134u32);
        let entries: [(u16, u16, u32, u32); 9] = [
            (IMAGE_WIDTH, 4, 1, w),
            (IMAGE_LENGTH, 4, 1, h),
            (BITS_PER_SAMPLE, 3, 3, bps_at),
            (COMPRESSION, 3, 1, 1),
            (PHOTOMETRIC, 3, 1, 2),
            (MAKE, 2, 6, make_at),
            (STRIP_OFFSETS, 4, 1, data_at),
            (SAMPLES_PER_PIXEL, 3, 1, 3),
            (STRIP_BYTE_COUNTS, 4, 1, pixels.len() as u32),
        ];
        let mut file = b"II*\0\x08\0\0\0\x09\0".to_vec();
        for (tag, kind, count, value) in entries {
            file.extend(tag.to_le_bytes());
            file.extend(kind.to_le_bytes());
            file.extend(count.to_le_bytes());
            file.extend(value.to_le_bytes());
        }
        file.extend([0; 4]);
        file.extend([bits, bits, bits].iter().flat_map(|b| b.to_le_bytes()));
        file.extend(b"Nikon\0");
        file.extend(&pixels);
        let tiff = Tiff::new(&file).unwrap();
        let ifds = chain(&tiff).unwrap();
        let image = scan_image(&tiff, &ifds, 1 << 20).unwrap();
        let scale = if bits == 8 { 257 } else { 300 };
        let want: Vec<u16> = samples.iter().map(|&s| s * scale).collect();
        assert_that!(image.data, eq(&want));
        assert_that!((image.width, image.height), eq((4, 2)));
        assert_that!(scan_image(&tiff, &ifds, 7).is_err(), eq(true));
        let short = Tiff::new(&file[..file.len() - 1]).unwrap();
        assert_that!(scan_image(&short, &ifds, 1 << 20).is_err(), eq(true));
    }

    #[rstest]
    fn words_are_read_in_whichever_order_keeps_them_smooth(#[values(true, false)] le: bool) {
        let (w, h) = (16, 8);
        // Levels past 12 bits, as Sony's 12-bit files have.
        let samples: Vec<u16> = (0..w * h)
            .map(|i| (3000 + (i % w) * 37 + (i / w) * 11) as u16)
            .collect();
        let bytes: Vec<u8> = samples
            .iter()
            .flat_map(|&s| if le { s.to_le_bytes() } else { s.to_be_bytes() })
            .collect();
        assert_that!(
            unpack_guess(&bytes, w, h, 12, "Test").unwrap(),
            eq(&samples)
        );
    }

    #[gtest]
    fn rows_packed_in_little_endian_words_are_unpacked() {
        let (w, h) = (16usize, 8usize);
        let samples: Vec<u16> = (0..w * h)
            .map(|i| (300 + (i % w) * 53 + (i / w) * 7) as u16 & 0xFFF)
            .collect();
        let msb: Vec<u8> = samples
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|&[a, b]| [(a >> 4) as u8, ((a & 15) << 4 | b >> 8) as u8, b as u8])
            .collect();
        let swapped: Vec<u8> = msb
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|&[a, b, c, d]| [d, c, b, a])
            .collect();
        expect_that!(
            unpack_guess(&swapped, w, h, 12, "Test").unwrap(),
            eq(&samples)
        );
    }

    #[gtest]
    fn noise_is_refused_as_compressed() {
        // splitmix64: no structure between samples two apart, unlike a linear generator.
        let bytes: Vec<u8> = (0..16 * 8 * 2u64)
            .map(|i| {
                let mut x = i.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                (x ^ (x >> 31)) as u8
            })
            .collect();
        expect_that!(
            unpack_guess(&bytes, 16, 8, 16, "Test"),
            err(displays_as(contains_substring("compressed")))
        );
    }

    #[gtest]
    fn twelve_bit_rows_packed_either_way_are_unpacked() {
        let (w, h) = (16usize, 8usize);
        let samples: Vec<u16> = (0..w * h)
            .map(|i| (300 + (i % w) * 53 + (i / w) * 7) as u16 & 0xFFF)
            .collect();
        let msb: Vec<u8> = samples
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|&[a, b]| [(a >> 4) as u8, ((a & 15) << 4 | b >> 8) as u8, b as u8])
            .collect();
        let lsb: Vec<u8> = samples
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|&[a, b]| [a as u8, ((a >> 8) | (b & 15) << 4) as u8, (b >> 4) as u8])
            .collect();
        expect_that!(unpack_guess(&msb, w, h, 12, "Test").unwrap(), eq(&samples));
        expect_that!(unpack_guess(&lsb, w, h, 12, "Test").unwrap(), eq(&samples));
    }

    #[gtest]
    fn the_greens_are_found_on_their_diagonal() {
        // Greens of 500 on one diagonal, following the scene together; red and blue far
        // apart on the other, each with noise of its own.
        for (cfa, hint, want) in [
            ([500u16, 100, 900, 500], None, [1, 0, 2, 1]),
            ([100, 500, 500, 900], None, [0, 1, 1, 2]),
            // A hint with the same greens decides red and blue; one without is ignored.
            ([500, 100, 900, 500], Some([1, 2, 0, 1]), [1, 2, 0, 1]),
            ([100, 500, 500, 900], Some([2, 1, 1, 0]), [2, 1, 1, 0]),
            ([100, 500, 500, 900], Some([1, 2, 0, 1]), [0, 1, 1, 2]),
        ] {
            let (w, h) = (8, 8);
            let data = (0..w * h)
                .map(|i| {
                    let (y, x) = (i / w, i % w);
                    let level = cfa[(y & 1) * 2 + (x & 1)];
                    let scene = ((y / 2 * 3 + x / 2 * 5) % 17) as u16;
                    level
                        + if level == 500 {
                            scene
                        } else {
                            (i * 7 % 11) as u16
                        }
                })
                .collect();
            let image = Image {
                width: w,
                height: h,
                data,
                cfa: None,
                hint,
                area: (0, 0, 8, 8),
                crop: (0, 0, 8, 8),
                black: None,
                white: None,
            };
            expect_that!(filter_of(&image), eq(want));
        }
    }

    #[gtest]
    fn the_a100s_size_comes_from_minoltas_prd_block() {
        let block = |name: &[u8; 4], data: &[u8]| {
            let mut b = name.to_vec();
            b.extend((data.len() as u32).to_le_bytes());
            b.extend(data);
            b
        };
        let mut prd = b"21870002".to_vec();
        for v in [6u16, 10, 4, 8] {
            prd.extend(v.to_le_bytes());
        }
        let inner = [block(b"\0TTW", &[7; 5]), block(b"\0PRD", &prd)].concat();
        let blocks = block(b"\0MRI", &inner);
        // IFD0: SubIFDs pointing at the samples, DNGPrivateData pointing at the blocks.
        let (blocks_at, data_at) = (8 + 2 + 2 * 12 + 4, 8 + 2 + 2 * 12 + 4 + blocks.len());
        let mut file = b"II*\0\x08\0\0\0\x02\0".to_vec();
        for (tag, kind, value) in [
            (SUB_IFDS, 4u16, data_at as u32),
            (DNG_PRIVATE_DATA, 1, blocks_at as u32),
        ] {
            file.extend(tag.to_le_bytes());
            file.extend(kind.to_le_bytes());
            file.extend(if kind == 1 { 4u32 } else { 1 }.to_le_bytes());
            file.extend(value.to_le_bytes());
        }
        file.extend([0; 4]);
        file.extend(&blocks);
        // All-zero codes read as no change: a flat frame.
        file.extend([0xff; 64]);
        let tiff = Tiff::new(&file).unwrap();
        let ifd0 = tiff.ifd(8).unwrap();
        let image = sony_a100(&tiff, &ifd0, 1 << 20).unwrap();
        expect_that!(
            (image.width, image.height, image.data.len()),
            eq((10, 6, 60))
        );
        expect_that!(sony_a100(&tiff, &ifd0, 59).is_err(), eq(true));
    }

    #[gtest]
    fn leaf_entries_give_filter_rotation_and_folding() {
        let entry = |name: &str, value: &[u8]| {
            let mut e = b"PKTS\0\0\0\x01".to_vec();
            let mut n = name.as_bytes().to_vec();
            n.resize(40, 0);
            e.extend(n);
            e.extend((value.len() as u32).to_be_bytes());
            e.extend(value);
            e
        };
        let mut blob = entry("CaptProf_mosaic_pattern", b"2\n0\n1\n3\0");
        blob.extend(entry("ImgProf_rotation_angle", b"90\0"));
        blob.extend(entry("Rows_data", &[0, 0, 0, 1]));
        // One directory holding the blob as an ASCII tag.
        let mut file = b"II*\0\x08\0\0\0\x01\0".to_vec();
        file.extend(LEAF_DATA.to_le_bytes());
        file.extend(2u16.to_le_bytes());
        file.extend((blob.len() as u32).to_le_bytes());
        file.extend(26u32.to_le_bytes());
        file.extend([0; 4]);
        file.extend(&blob);
        let tiff = Tiff::new(&file).unwrap();
        let ifd0 = tiff.ifd(8).unwrap();
        expect_that!(leaf_filter(&tiff, &ifd0), some(eq([1, 2, 0, 1])));
        expect_that!(leaf_rotation(&tiff, &ifd0), some(eq(6)));
        expect_that!(leaf_folded(&tiff, &ifd0), eq(true));
        expect_that!(leaf_entry(&tiff, &ifd0, b"Rows"), none());
    }

    #[rstest]
    fn folded_rows_are_put_in_order(#[values(5, 6)] h: usize) {
        let w = 3;
        let stored: Vec<u16> = (0..w * h).map(|i| (i / w) as u16).collect();
        let out = unfold_rows(&stored, w, h);
        let rows: Vec<u16> = out.iter().step_by(w).copied().collect();
        let want: Vec<u16> = if h == 5 {
            vec![0, 2, 4, 3, 1]
        } else {
            vec![0, 2, 4, 5, 3, 1]
        };
        assert_that!(rows, eq(&want));
    }

    #[rstest]
    fn greens_are_told_by_their_shared_level(#[values(false, true)] transposed: bool) {
        // Red and blue follow the scene exactly, each green has noise of its own: the
        // correlations point at red and blue, the levels at the greens.
        let (w, h) = (16, 16);
        let data = (0..w * h)
            .map(|i| {
                let (y, x) = (i / w, i % w);
                let scene = ((y / 2 * 3 + x / 2 * 5) % 17) as u16 * 10;
                let site = (y & 1) * 2 + ((x + usize::from(transposed)) & 1);
                match site {
                    0 | 3 => 700 + (i * 7 % 13) as u16,
                    1 => 200 + scene,
                    _ => 450 + scene * 2,
                }
            })
            .collect();
        let image = Image {
            width: w,
            height: h,
            data,
            cfa: None,
            hint: None,
            area: (0, 0, w as u32, h as u32),
            crop: (0, 0, w as u32, h as u32),
            black: None,
            white: None,
        };
        let want = if transposed {
            [0, 1, 1, 2]
        } else {
            [1, 0, 2, 1]
        };
        assert_that!(filter_of(&image), eq(want));
    }

    #[gtest]
    fn masked_columns_give_black_per_filter_position() {
        let (w, h) = (40usize, 6usize);
        // Masked columns 0..10 read 60 + position; exposed ones from 10 read 1000, though
        // the area is said to start at column 16, row 1.
        let mut data = vec![1000u16; w * h];
        for y in 0..h {
            for x in 0..10 {
                data[y * w + x] = 60 + (((y + 1) & 1) * 2 + (x & 1)) as u16;
            }
        }
        expect_that!(
            masked_black(&data, w, (16, 1, 24, 5)),
            some(eq([60.0, 61.0, 62.0, 63.0]))
        );
    }

    #[gtest]
    fn masked_rows_serve_when_no_columns_are() {
        let (w, h) = (12usize, 20usize);
        let mut data = vec![900u16; w * h];
        data[..8 * w].fill(50);
        expect_that!(masked_black(&data, w, (0, 10, 12, 10)), some(eq([50.0; 4])));
        // No margin, nothing masked to measure.
        expect_that!(masked_black(&data, w, (0, 0, 12, 20)), none());
    }

    #[gtest]
    fn a_filter_is_seen_from_an_offset_corner() {
        let rggb = [0, 1, 1, 2];
        expect_that!(shifted(rggb, 0, 0), eq(rggb));
        expect_that!(shifted(rggb, 1, 0), eq([1, 0, 2, 1]));
        expect_that!(shifted(rggb, 0, 1), eq([1, 2, 0, 1]));
        expect_that!(shifted(rggb, 3, 5), eq([2, 1, 1, 0]));
    }

    #[gtest]
    fn a_lossless_frame_header_is_read() {
        let stream = crate::jpeg::tests::encode(&[1, 2, 3, 4, 5, 6, 7, 8], 2, 2, 12, 1);
        expect_that!(lossless_frame(&stream), some(eq((2, 2, 2, 1))));
        // Canon's mRAW: 2x2 luma per MCU, so 3 rows x 1 column of MCUs of 6 samples.
        let mraw = crate::jpeg::tests::encode_sampled(&[9; 18], 1, 4, 15, crate::jpeg::Luma::Canon);
        expect_that!(lossless_frame(&mraw), some(eq((3, 1, 6, 4))));
    }

    #[gtest]
    fn sraw_luma_lands_in_raster_order_with_chroma_shared() {
        // Two 2x2 MCUs side by side: grey, then one with Cr above neutral by 100.
        let mcus = [10, 20, 30, 40, 16384, 16384, 50, 60, 70, 80, 16384, 16484];
        let (rgb, w, h) = ycc_rgb(&mcus, 2, 1, 4);
        expect_that!((w, h), eq((4, 2)));
        let red: Vec<u16> = rgb.iter().step_by(3).copied().collect();
        let green: Vec<u16> = rgb.iter().skip(1).step_by(3).copied().collect();
        let lift = (1.402 * 100.0 * CHROMA_GAIN) as u16;
        expect_that!(green[..2], eq([10, 20]));
        expect_that!(
            red,
            eq(&[10, 20, 50 + lift, 60 + lift, 30, 40, 70 + lift, 80 + lift])
        );
    }

    #[gtest]
    fn ycc_tiles_are_placed_and_cut_at_the_image_edge() {
        use crate::jpeg::{Luma, tests::encode_sampled};
        // Tiles of 4x4 luma (2x2 MCUs of 2x2) for an image 6 wide: the second tile's right
        // column of MCUs lies past the edge.
        let first: Vec<u16> = (0..24).map(|v| 100 + v).collect();
        let second: Vec<u16> = (0..24).map(|v| 200 + v).collect();
        let mut bytes = encode_sampled(&first, 2, 4, 15, Luma::Sony);
        let at = bytes.len();
        bytes.extend(encode_sampled(&second, 2, 4, 15, Luma::Sony));
        let tiff = Tiff {
            bytes: &bytes,
            little: true,
            first_ifd: 0,
        };
        let layout = Layout {
            tile_w: 4,
            tile_h: 4,
            across: 2,
            height: 4,
            offsets: vec![0.0, at as f64],
            counts: vec![at as f64, (bytes.len() - at) as f64],
        };
        let (mcus, luma) = ycc_tiles(&tiff, &layout, 6, 4).unwrap();
        expect_that!(luma, eq(4));
        // MCU rows of three: two from the first tile, one from the second.
        expect_that!(
            mcus[..18],
            eq(&[first[..12].to_vec(), second[..6].to_vec()].concat()[..])
        );
        expect_that!(
            mcus[18..],
            eq(&[first[12..].to_vec(), second[12..18].to_vec()].concat()[..])
        );
    }

    #[gtest]
    fn full_colour_samples_develop_without_a_filter() {
        let (w, h) = (4, 2);
        let image = Image {
            width: w,
            height: h,
            data: (0..w * h * 3).map(|v| v as u16 * 100).collect(),
            cfa: None,
            hint: Some([0, 1, 1, 2]),
            area: (0, 0, w as u32, h as u32),
            crop: (0, 0, w as u32, h as u32),
            black: None,
            white: None,
        };
        let raw = finish_with(image, &[], &[], 1);
        expect_that!((raw.cpp, raw.cfa.is_none()), eq((3, true)));
        expect_that!(raw.white[0], eq(2300.0));
        expect_that!(raw.black.at(1, 3, 2, 3), eq(0.0));
    }
}
