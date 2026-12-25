//! Nikon's compressed NEF (TIFF compression 34713). Each sample is a Huffman-coded JPEG
//! difference from the sample two columns left; a row's first two take theirs from the
//! same column two rows up, starting from values in maker-note tag 0x96. Lossy files then
//! map the result through a curve from the same tag, and some change table at a row the
//! tag names, to one whose larger differences drop low bits.
//!
//! The tables were measured, not copied: given the samples a black-box decoder returns,
//! each pixel's difference and its bits are known, and the code before them is what the
//! stream holds. Codes no corpus file used (categories its curve cannot reach) fill each
//! table's code space with the likeliest category, so that damaged data still decodes.

mod lines;

use crate::bits::chain_runs::{Far, Steps};
use crate::bits::chains::{self, Stored};
use crate::bits::huffman::Huffman;
use crate::camera::{Image, NIKON, four, maker_note_ifd, strips, unpack_guess};
use crate::tiff::tags::*;
use crate::tiff::{Ifd, Tiff};
use crate::{Error, Raw, Result, rendered};
use lines::{curve, row_from};
use rayon::prelude::*;

pub(crate) const NIKON_COMPRESSION_HEADER: u16 = 0x0096;
/// The D1 family's maker-note tag in the place of 0x96, and where 0x96's layout starts
/// in it (measured on the D1X).
pub(crate) const NIKON_OLD_HEADER: u16 = 0x8c;
pub(crate) const NIKON_OLD_HEADER_AT: usize = 2110;

pub(crate) const NIKON_BLACK_LEVEL: u16 = 0x003d;

/// Counts of codes of length 1..=16, and the symbols in code order: a JPEG category in
/// the low nibble, and in the high one how many low bits the difference dropped.
type Table = ([u8; 16], &'static [u8]);

const LOSSLESS_12: Table = (
    [0, 1, 4, 2, 3, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    &[5, 4, 6, 3, 7, 2, 8, 1, 9, 0, 10, 11, 12],
);
const LOSSLESS_14: Table = (
    [0, 1, 4, 2, 2, 3, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0],
    &[7, 6, 8, 5, 9, 4, 10, 3, 11, 12, 2, 0, 1, 13, 14],
);
// Unused: 11 and 12 here (a curve domain under 1024 keeps differences below them), 13
// in the 14-bit table, 0x5b and 0x6d in the split ones.
const LOSSY_12: Table = (
    [0, 1, 5, 1, 1, 1, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0],
    &[5, 4, 3, 6, 2, 7, 1, 0, 8, 9, 11, 10, 12],
);
const LOSSY_14: Table = (
    [0, 1, 4, 3, 1, 1, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0],
    &[5, 6, 4, 7, 8, 3, 9, 2, 1, 0, 10, 11, 12, 13],
);
/// The tables lossy streams change to at their split row.
const SPLIT_12: Table = (
    [0, 1, 5, 1, 1, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0],
    &[0x39, 0x5a, 0x38, 0x27, 0x16, 5, 4, 3, 2, 1, 0, 0x5b],
);
const SPLIT_14: Table = (
    [0, 1, 5, 1, 1, 1, 1, 1, 1, 2, 0, 0, 0, 0, 0, 0],
    &[8, 0x5c, 0x4b, 0x3a, 0x29, 7, 6, 5, 4, 3, 2, 1, 0, 0x6d],
);

/// The version byte of tag 0x96 that marks a lossless file.
const LOSSLESS: u8 = 0x46;

/// Where tag 0x96 gives the row a lossy stream changes table at.
const SPLIT: usize = 562;

/// Decode `w`x`h` samples of `bits` depth from `data`, given tag 0x96 `meta` in the maker
/// note's byte order, and whether damage cut them short: the rows from the damage on are
/// zeros. The stream has no markers to resync at, so damage shows as a code the table lacks or
/// a sample past the depth, which no camera writes.
pub(crate) fn decode(
    data: &[u8],
    w: usize,
    h: usize,
    bits: u32,
    meta: &[u8],
    little: bool,
) -> Result<(Vec<u16>, bool)> {
    let u16_at = |at: usize| -> Option<u16> {
        let b = [*meta.get(at)?, *meta.get(at + 1)?];
        Some(if little {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        })
    };
    let bad = || "Nikon RAW has a damaged compression header (maker-note tag 0x96)";
    let lossless = *meta.first().ok_or_else(bad)? == LOSSLESS;
    let (first, after) = match (lossless, bits) {
        (true, 12) => (LOSSLESS_12, LOSSLESS_12),
        (true, 14) => (LOSSLESS_14, LOSSLESS_14),
        (false, 12) => (LOSSY_12, SPLIT_12),
        (false, 14) => (LOSSY_14, SPLIT_14),
        _ => {
            return Err(Error::Unsupported(format!(
                "Nikon compressed RAW at {bits} bits is not supported"
            )));
        }
    };
    let build = |(counts, symbols): Table| Huffman::new(&counts, symbols);
    let (first, after) = build(first)
        .zip(build(after))
        .ok_or("Nikon Huffman table is invalid")?;
    let mut vpred = [0i32; 4];
    for (i, v) in vpred.iter_mut().enumerate() {
        *v = i32::from(u16_at(2 + 2 * i).ok_or_else(bad)? as i16);
    }
    let mut split = h;
    let map = if lossless {
        None
    } else {
        let n = usize::from(u16_at(10).ok_or_else(bad)?);
        let points: Option<Vec<u16>> = (0..n).map(|i| u16_at(12 + 2 * i)).collect();
        // Past a short curve, the row where the stream changes table (0 when it never does).
        if 12 + 2 * n <= SPLIT
            && let Some(row) = u16_at(SPLIT)
        {
            split = usize::from(row);
        }
        Some(curve(&points.ok_or_else(bad)?).ok_or_else(bad)?)
    };
    if (split == 0 || split >= h)
        && let Some(out) = on_every_core(data, w, h, bits, &first, vpred, map.as_deref())
    {
        return Ok((out, false));
    }
    // Proved in camera/nikon/lines.rs: every write in the image, every curve lookup in the curve.
    let (out, good) = lines::samples(
        data,
        w,
        h,
        bits,
        &first,
        &after,
        split,
        vpred,
        map.as_deref(),
    )
    .ok_or_else(|| Error::TooLarge("Nikon RAW is too large".into()))?;
    if good == 0 {
        return Err("Nikon RAW data is damaged from its first row".into());
    }
    Ok((out, good < h))
}

/// What [`samples`] reads of an undamaged stream that keeps to one table, its differences read
/// on every core and its rows rebuilt from them; `None` for any other.
fn on_every_core(
    data: &[u8],
    w: usize,
    h: usize,
    bits: u32,
    table: &Huffman,
    mut up: [i32; 4],
    map: Option<&[u16]>,
) -> Option<Vec<u16>> {
    let total = w.checked_mul(h).filter(|&n| n > 0)?;
    let depth = 1 << bits;
    let codes = Steps {
        steps: vec![table.steps()],
        far: Far::Nikon(table),
    };
    let n = w.min(2);
    let mut out = vec![0u16; total];
    let (mut left, mut next) = (&mut out[..], 0);
    let whole = chains::rows(&codes, Stored::Plain(data), total, w, |count, diffs| {
        // Each row's first two samples add up down the image, even rows and odd ones apart.
        let mut starts = Vec::with_capacity(count);
        for first in diffs.columns(count, w, n).chunks_exact(n) {
            let mut start = [0u16; 2];
            for (x, &d) in first.iter().enumerate() {
                let v = &mut up[next % 2 * 2 + x];
                *v += i32::from(d);
                if !(0..depth).contains(v) {
                    return None;
                }
                start[x] = *v as u16;
            }
            starts.push(start);
            next += 1;
        }
        let rows = left.split_off_mut(..count * w)?;
        rows.par_chunks_exact_mut(w)
            .zip(starts)
            .enumerate()
            .all(|(y, (row, start))| {
                diffs.copy(y * w, row);
                row_from(row, start, depth, map)
            })
            .then_some(())
    })?;
    // Data that runs out before three quarters down is damaged.
    (whole >= h * 3 / 4 * w).then_some(out)
}

/// Nikon's Coolscan film scanners write NEF too: the scan is the largest uncompressed RGB
/// image, 8 or 16 bits a sample, taken as it is (8-bit samples scaled to 16), as LibRaw
/// takes it.
/// shortcut: scans are likely gamma-encoded and shown so, until a scan's curve is known.
pub(crate) fn scan(tiff: &Tiff, ifds: &[Ifd], max_pixels: usize) -> Result<Image> {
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
        return Err(Error::size("Nikon scan", w, h, max_pixels));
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

/// A High Efficiency (HE or HE*) NEF's picture, or `None` for any other file: the full-size
/// JPEG the camera rendered beside the raw. The raw is a patented TicoRAW (JPEG XS)
/// codestream, so it is told by its first two markers (SOC, CAP) and read no further.
/// shortcut: a shot set to Adobe RGB shows as sRGB, a little muted, until a sample turns up.
pub(crate) fn high_efficiency(
    tiff: &Tiff,
    ifds: &[Ifd],
    previews: &[&[u8]],
    max_pixels: usize,
) -> Option<Result<Raw>> {
    let (w, h) = ifds.iter().find_map(|ifd| {
        let field = |tag| tiff.uint(ifd, tag).ok().map(|v| v as usize);
        let strip = tiff.bytes.get(field(STRIP_OFFSETS)?..)?;
        if field(COMPRESSION)? != NIKON as usize || !strip.starts_with(&[0xFF, 0x10, 0xFF, 0x50]) {
            return None;
        }
        Some((field(IMAGE_WIDTH)?, field(IMAGE_LENGTH)?))
    })?;
    // The raw has a border of a few pixels the full-size JPEG lacks; the other is 1620 wide.
    let full = previews.iter().find(|jpeg| {
        rendered::size(jpeg).is_some_and(|(jw, jh)| jw >= w - w / 10 && jh >= h - h / 10)
    });
    Some(match full {
        Some(jpeg) => rendered::jpeg(jpeg, max_pixels),
        None => Err(Error::Unsupported(
            "Nikon High Efficiency NEF holds no full-size JPEG".into(),
        )),
    })
}

/// Nikon's black levels: maker-note tag 0x3d, in a maker note that is a TIFF of its own
/// after the "Nikon" header.
/// Nikon's black level, which the maker note gives at 14 bits whatever the file's depth.
pub(crate) fn black(tiff: &Tiff, ifd0: &Ifd, bits: u32) -> Option<[f32; 4]> {
    let (note, ifd) = note(tiff, ifd0)?;
    let scale = (14f32 - bits as f32).max(0.0).exp2();
    Some(four(note.get(&ifd, NIKON_BLACK_LEVEL).ok()??)?.map(|v| v / scale))
}

/// Nikon's maker note: a TIFF of its own after "Nikon\0" and a version.
pub(crate) fn note<'a>(tiff: &Tiff<'a>, ifd0: &Ifd) -> Option<(Tiff<'a>, Ifd)> {
    let exif = tiff.ifd(tiff.uint(ifd0, EXIF_IFD).ok()? as usize).ok()?;
    let note = tiff.bytes_of(&exif, MAKER_NOTE).ok()??;
    if !note.starts_with(b"Nikon\0") {
        return None;
    }
    let inner = Tiff::new(note.get(10..)?)?;
    let ifd = inner.ifd(inner.first_ifd).ok()?;
    Some((inner, ifd))
}

/// `h` rows of `w` stored as two fields, the even rows then the odd, put back in order.
pub(crate) fn interleaved(data: &[u16], w: usize, h: usize) -> Vec<u16> {
    let even = h.div_ceil(2);
    (0..h)
        .flat_map(|y| {
            let at = if y % 2 == 0 { y / 2 } else { even + y / 2 };
            data[at * w..(at + 1) * w].iter().copied()
        })
        .collect()
}

/// The `w`x`h` samples of a directory of compression 34713, and whether damage cut them short.
pub(crate) fn samples(
    tiff: &Tiff,
    ifd0: &Ifd,
    raw: &Ifd,
    w: usize,
    h: usize,
    bits: u32,
    make: &str,
) -> Result<(Vec<u16>, bool)> {
    let data = strips(tiff, raw)?;
    match note(tiff, ifd0) {
        Some((note, ifd)) if ifd.has(NIKON_COMPRESSION_HEADER) => {
            let meta = note
                .bytes_of(&ifd, NIKON_COMPRESSION_HEADER)?
                .unwrap_or_default();
            decode(&data, w, h, bits, meta, note.little)
        }
        // The earliest (the D1X) write their note as a plain directory, whose 0x8c holds
        // what 0x96 would from byte 2110; a strip too short to be packed is so coded.
        _ if data.len() < w * h * bits as usize / 8
            && let Some(meta) = maker_note_ifd(tiff, ifd0)
                .and_then(|ifd| tiff.bytes_of(&ifd, NIKON_OLD_HEADER).ok().flatten())
                .and_then(|m| m.get(NIKON_OLD_HEADER_AT..)) =>
        {
            decode(&data, w, h, bits, meta, tiff.little)
        }
        // Without the header Nikon's 34713 holds plain packed samples.
        _ => Ok((unpack_guess(&data, w, h, bits, make)?, false)),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    /// A lossless 12-bit stream of `n` samples and its compression header, for the fuzzer's
    /// seeds.
    pub(crate) fn fuzz_strip(n: i32) -> (Vec<u8>, Vec<u8>) {
        let diffs: Vec<i32> = (0..n).map(|i| i % 5 - 2).collect();
        (encode(LOSSLESS_12, &diffs), meta(true, [500; 4], &[]))
    }

    use super::*;
    use googletest::prelude::*;
    use proptest::prelude::*;
    use rstest::rstest;

    /// Each category's code, rebuilt the canonical way (JPEG Annex C).
    fn codes((counts, symbols): Table) -> Vec<(u8, u32, u32)> {
        let (mut code, mut k, mut out) = (0u32, 0, Vec::new());
        for (l, &c) in counts.iter().enumerate() {
            for _ in 0..c {
                out.push((symbols[k], code, l as u32 + 1));
                code += 1;
                k += 1;
            }
            code <<= 1;
        }
        out
    }

    /// Append `diffs` coded with `table` to `bits`; a difference whose category drops low
    /// bits must hold the half they read back as.
    fn put_diffs(bits: &mut Vec<bool>, table: Table, diffs: &[i32]) {
        let codes = codes(table);
        let mut put = |v: u32, n: u32| bits.extend((0..n).rev().map(|i| v >> i & 1 == 1));
        for &d in diffs {
            let n = 32 - d.unsigned_abs().leading_zeros();
            let &(symbol, code, len) = codes.iter().find(|c| u32::from(c.0 & 15) == n).unwrap();
            let shift = u32::from(symbol >> 4);
            put(code, len);
            if shift == 0 {
                put(
                    if d < 0 {
                        (d + (1 << n) - 1) as u32
                    } else {
                        d as u32
                    },
                    n,
                );
            } else {
                let enc = if d < 0 { d + (1 << n) } else { d } as u32;
                assert_eq!(
                    enc & ((1 << shift) - 1),
                    1 << (shift - 1),
                    "{d} drops other bits"
                );
                put(enc >> shift, n - shift);
            }
        }
    }

    fn pack(bits: &[bool]) -> Vec<u8> {
        bits.chunks(8)
            .map(|c| {
                c.iter()
                    .enumerate()
                    .fold(0, |b, (i, &x)| b | u8::from(x) << (7 - i))
            })
            .collect()
    }

    fn encode(table: Table, diffs: &[i32]) -> Vec<u8> {
        let mut bits = Vec::new();
        put_diffs(&mut bits, table, diffs);
        pack(&bits)
    }

    #[rstest]
    fn every_table_fills_its_code_space(
        #[values(LOSSLESS_12, LOSSLESS_14, LOSSY_12, LOSSY_14, SPLIT_12, SPLIT_14)] table: Table,
    ) {
        let kraft: f64 = table
            .0
            .iter()
            .enumerate()
            .map(|(l, &c)| f64::from(c) / f64::from(1u32 << (l + 1)))
            .sum();
        assert_that!(kraft, eq(1.0));
        assert_that!(Huffman::new(&table.0, table.1).is_some(), eq(true));
        let used: usize = table.0.iter().map(|&c| usize::from(c)).sum();
        assert_that!(table.1.len(), eq(used));
    }

    #[gtest]
    fn codes_match_the_measured_ones() {
        // A few as the stream showed them: (category, bits).
        let lossless = codes(LOSSLESS_12);
        for (cat, code, len) in [(5u8, 0b00, 2), (0, 0b11110, 5), (12, 0b1111111, 7)] {
            expect_that!(lossless.contains(&(cat, code, len)), eq(true), "{cat}");
        }
        expect_that!(codes(LOSSY_14).contains(&(12, 0b111111110, 9)), eq(true));
        expect_that!(codes(LOSSY_12).contains(&(10, 0b111111110, 9)), eq(true));
        expect_that!(codes(SPLIT_12).contains(&(0x5a, 0b010, 3)), eq(true));
        expect_that!(codes(SPLIT_14).contains(&(0, 0b1111111110, 10)), eq(true));
    }

    #[gtest]
    fn a_lossy_stream_changes_table_at_its_split_row() {
        // An identity curve over 0..=1024, and the split at row 1 of 2.
        let points: Vec<u16> = (0..=16).map(|i| i * 64).collect();
        let mut m = meta(false, [100, 100, 500, 500], &points);
        m.resize(SPLIT + 2, 0);
        m[SPLIT..].copy_from_slice(&1u16.to_be_bytes());
        let mut bits = Vec::new();
        put_diffs(&mut bits, LOSSY_12, &[2, -1, 3, 4, -2, -3]);
        // 268 and -380 are category 9, which drops three low bits after the split.
        put_diffs(&mut bits, SPLIT_12, &[268, -5, 1, 0, -380, 7]);
        let (got, _) = decode(&pack(&bits), 6, 2, 12, &m, false).unwrap();
        expect_that!(
            got,
            eq(&vec![
                102, 99, 105, 103, 103, 100, 768, 495, 769, 495, 389, 502
            ])
        );
    }

    #[gtest]
    fn a_curve_runs_straight_between_its_points() {
        expect_that!(
            curve(&[0, 4, 8, 16]).unwrap(),
            eq(&vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16])
        );
        expect_that!(curve(&[0, 1, 2, 5]).unwrap(), eq(&vec![0, 1, 2, 5]));
        expect_that!(curve(&[4, 4]), none());
    }

    fn meta(lossless: bool, vpred: [i16; 4], points: &[u16]) -> Vec<u8> {
        let mut m = vec![if lossless { LOSSLESS } else { 0x44 }, 0x20];
        m.extend(vpred.iter().flat_map(|v| v.to_be_bytes()));
        m.extend((points.len() as u16).to_be_bytes());
        m.extend(points.iter().flat_map(|v| v.to_be_bytes()));
        m
    }

    proptest! {
        #[test]
        fn lossless_samples_round_trip(
            fourteen in any::<bool>(),
            samples in prop::collection::vec(0u16..4096, 6 * 4),
        ) {
            let (w, h, bits) = (6, 4, if fourteen { 14 } else { 12 });
            let samples: Vec<u16> = samples.iter().map(|&s| s << (bits - 12)).collect();
            let vpred = [512i16, 300, 700, 9];
            // The differences the encoder would see.
            let mut diffs = Vec::new();
            let mut up = [[512, 300], [700, 9]];
            for y in 0..h {
                for x in 0..w {
                    let s = i32::from(samples[y * w + x]);
                    let p = if x < 2 { up[y & 1][x] } else { i32::from(samples[y * w + x - 2]) };
                    if x < 2 { up[y & 1][x] = s; }
                    diffs.push(s - p);
                }
            }
            let table = if fourteen { LOSSLESS_14 } else { LOSSLESS_12 };
            let got = decode(&encode(table, &diffs), w, h, bits, &meta(true, vpred, &[]), false);
            prop_assert_eq!(got.unwrap(), (samples, false));
        }
    }

    #[gtest]
    fn lossy_samples_pass_through_the_curve() {
        // Raw values 0..=8 on a curve doubling past 4; one row, little-endian header.
        let points = [0u16, 2, 4, 8, 12];
        let mut m = meta(false, [3, 3, 3, 3], &points);
        for pair in m[2..].chunks_mut(2) {
            pair.swap(0, 1);
        }
        let diffs = [2, -1, 3, 4, -2, -3];
        let (got, _) = decode(&encode(LOSSY_12, &diffs), 6, 1, 12, &m, true).unwrap();
        // Raw 5, 2, 8, 6, 6, 3 through 0,1,2,3,4,6,8,10,12.
        expect_that!(got, eq(&vec![6, 2, 12, 8, 8, 3]));
    }

    #[gtest]
    fn damage_keeps_the_rows_before_it() {
        // Two good rows, then a difference that takes the third's first sample below zero.
        let mut diffs = vec![0; 12];
        diffs.extend([-600, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let m = meta(true, [500, 500, 500, 500], &[]);
        let got = decode(&encode(LOSSLESS_12, &diffs), 6, 4, 12, &m, false);
        let mut want = vec![500u16; 12];
        want.resize(24, 0);
        expect_that!(got, ok(eq(&(want, true))));
        // Damage in the first row leaves nothing.
        expect_that!(
            decode(&encode(LOSSLESS_12, &diffs[12..]), 6, 2, 12, &m, false),
            err(anything())
        );
    }

    #[gtest]
    fn damaged_headers_are_refused() {
        expect_that!(decode(&[0; 8], 2, 2, 12, &[], false), err(anything()));
        expect_that!(
            decode(&[0; 8], 2, 2, 16, &meta(true, [0; 4], &[]), false),
            err(anything())
        );
        expect_that!(
            decode(&[], 4, 64, 12, &meta(true, [0; 4], &[]), false),
            err(anything())
        );
    }
}
