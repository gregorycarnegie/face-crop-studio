//! Panasonic (and Leica) RW2, RWL and RAW: a TIFF with its own magic number whose raw
//! image is described by Panasonic's tags in IFD0, and coded by one of several generations
//! of Panasonic's compressor (tag 0x2d).

mod lines;
mod v8_lines;

use crate::bits::chain_runs::{Far, Steps};
use crate::bits::chains::{self, Stored};
use crate::bits::msb::steps;
use crate::bits::rows::Fault;
use crate::camera::{Image, looks_like_noise, masked_black, rough_score, shifted, unpack_guess};
use crate::geometry;
use crate::tiff::{Ifd, Tiff};
use crate::{Error, Result};
use v8_lines::{panasonic_codes, panasonic_pair, panasonic_prefixes, panasonic_strips};

// Proved in camera/panasonic/lines.rs.
use crate::tiff::tags::*;
use lines::BLOCK;
#[cfg(test)]
use lines::Bits;
use rayon::prelude::*;

/// Panasonic's IFD0 tags: the sensor's size, the borders of the area it exposes, the raw
/// format's generation, its depth and compression, and where the samples start.
pub(crate) const PANA_WIDTH: u16 = 0x02;
pub(crate) const PANA_HEIGHT: u16 = 0x03;
pub(crate) const PANA_BORDERS: [u16; 4] = [0x04, 0x05, 0x06, 0x07]; // top, left, bottom, right
pub(crate) const PANA_CFA: u16 = 0x09;
pub(crate) const PANA_BITS: u16 = 0x0a;
pub(crate) const PANA_COMPRESSION: u16 = 0x0b;
pub(crate) const PANA_BLACK: [u16; 3] = [0x1c, 0x1d, 0x1e];
pub(crate) const PANA_FORMAT: u16 = 0x2d;
pub(crate) const PANA_DATA: u16 = 0x118;
pub(crate) const PANA_COMPRESSED: u32 = 34316;

/// The 2007-2017 compressor, as [`crate::camera::panasonic::lines::decode_v4`] decodes it. A group of 14
/// pixels takes 128 bits whatever it holds, so when rows are whole groups runs of them decode
/// apart.
pub(crate) fn decode_v4(data: &[u8], width: usize, height: usize, split: usize) -> Vec<u16> {
    const GROUPS: usize = 8 * BLOCK / 16;
    if !width.is_multiple_of(14) || chains::one_pass() {
        return lines::decode_v4(data, width, height, split);
    }
    let mut out = vec![0u16; width * height];
    out.par_chunks_mut(GROUPS * 14)
        .enumerate()
        .for_each(|(k, run)| lines::groups_v4(data, k * GROUPS, split, run));
    out
}

/// Samples packed whole into 128-bit words, as [`lines::unpack_words`] reads them. With
/// `row_aligned` every row starts a new word, otherwise samples run on from row to row.
pub(crate) fn decode_packed(
    data: &[u8],
    width: usize,
    height: usize,
    bits: u32,
    split: usize,
    row_aligned: bool,
) -> Vec<u16> {
    let stride = if row_aligned {
        width.next_multiple_of(128 / bits as usize)
    } else {
        width
    };
    let mut out = vec![0u16; width * height];
    out.par_chunks_mut(width)
        .with_min_len(16)
        .enumerate()
        .for_each(|(y, row)| lines::unpack_words(data, y * stride, bits, split, row));
    out
}

/// RawFormat 6, as [`crate::camera::panasonic::lines::decode_v6`] decodes it, in parallel: each 16-byte
/// block stands alone, so runs of whole blocks decode apart.
pub(crate) fn decode_v6(data: &[u8], width: usize, height: usize, bits: u32) -> Vec<u16> {
    const BLOCKS: usize = 4096;
    let per_block = if bits == 12 { 14 } else { 11 };
    let mut out = vec![0u16; width * height];
    out.par_chunks_mut(BLOCKS * per_block)
        .enumerate()
        .for_each(|(k, run)| {
            let (from, to) = (k * BLOCKS * 16, (k + 1) * BLOCKS * 16);
            let bytes = &data[from.min(data.len())..to.min(data.len())];
            crate::camera::panasonic::lines::decode_v6(bytes, bits, run);
        });
    out
}

/// A tag's array: a little-endian count, then that many words of `N` bytes.
fn v8_array<const N: usize>(tag: &[u8]) -> Option<Vec<usize>> {
    let n = usize::from(u16::from_le_bytes([*tag.first()?, *tag.get(1)?]));
    let words = tag.get(2..2 + n * N)?.as_chunks::<N>().0;
    Some(
        words
            .iter()
            .map(|w| w.iter().rev().fold(0, |v, &b| v << 8 | usize::from(b)))
            .collect(),
    )
}

/// Decode Panasonic's 2021 compressor (RawFormat 8), worked out from LibRaw's output: the
/// image is cut into full-height strips side by side (tags 0x44, 0x46-0x48: offsets, lengths
/// in bits, widths, heights). Each strip is coded two rows at a time, column by column, the
/// top sample first; a sample is the one two columns left in its row plus a JPEG-style
/// difference whose bit count is Huffman coded (tag 0x40), and the first two of each row
/// start from the samples two rows up. Bits are read least significant first within bytes.
/// Damage comes back flagged partial, with zeros for what is lost: a strip the end of the
/// file cuts short keeps the rows read before its data ran out, but one that has all the
/// bytes it declares and still runs out is damaged somewhere unknown and none of it is kept.
/// With every strip lost there is no image.
pub(crate) fn decode_v8<'a>(
    file: &'a [u8],
    tag: impl Fn(u16) -> Result<&'a [u8]>,
    width: usize,
    height: usize,
) -> Result<(Vec<u16>, bool)> {
    let lut = panasonic_codes(tag(0x40)?)
        .ok_or("Panasonic raw format 8 has a malformed Huffman table")?;
    let bad = || Error::from("Panasonic raw format 8 has malformed strips");
    let [offsets, lengths] = [0x44, 0x46].map(|t| tag(t).map(v8_array::<4>));
    let [widths, heights] = [0x47, 0x48].map(|t| tag(t).map(v8_array::<2>));
    let (offsets, lengths, widths, heights) = (
        offsets?.ok_or_else(bad)?,
        lengths?.ok_or_else(bad)?,
        widths?.ok_or_else(bad)?,
        heights?.ok_or_else(bad)?,
    );
    if heights.len() != offsets.len() || heights.iter().any(|&h| h != height) {
        return Err(bad());
    }
    if offsets.iter().any(|&at| at > file.len()) {
        return Err("Panasonic raw data lies outside the file".into());
    }
    if let Some(out) = on_every_core(file, &lut, &offsets, &lengths, &widths, width, height) {
        return Ok((out, false));
    }
    // Proved in v8_lines.rs.
    panasonic_strips(file, &lut, &offsets, &lengths, &widths, width, height).map_err(|f| match f {
        Fault::Code => "Panasonic raw format 8 data is corrupt".into(),
        Fault::Short => "Panasonic raw data ends early".into(),
        Fault::Size => bad(),
    })
}

/// What [`panasonic_strips`] reads of undamaged strips, their differences read on every core
/// and their rows rebuilt from them; `None` for any other.
fn on_every_core(
    file: &[u8],
    lut: &Vec<(u32, u32)>,
    offsets: &[usize],
    lengths: &[usize],
    widths: &[usize],
    width: usize,
    height: usize,
) -> Option<Vec<u16>> {
    let tiled = widths.iter().try_fold(0usize, |sum, &sw| {
        (sw >= 2 && sw % 2 == 0).then(|| sum.checked_add(sw))?
    });
    if lengths.len() != offsets.len()
        || widths.len() != offsets.len()
        || tiled != Some(width)
        || width == 0
        || height == 0
        || !height.is_multiple_of(2)
    {
        return None;
    }
    let total = width.checked_mul(height)?;
    let steps = steps(&panasonic_prefixes(lut));
    let codes = Steps {
        steps: vec![&steps],
        far: Far::Panasonic(lut),
    };
    let mut out = vec![0u16; total];
    // Each strip's part of each pair of rows.
    let mut parts: Vec<Vec<[&mut [u16]; 2]>> = Vec::new();
    parts.resize_with(widths.len(), || Vec::with_capacity(height / 2));
    for rows in out.chunks_exact_mut(2 * width) {
        let (mut top, mut bottom) = rows.split_at_mut(width);
        for (part, &sw) in parts.iter_mut().zip(widths) {
            part.push([top.split_off_mut(..sw)?, bottom.split_off_mut(..sw)?]);
        }
    }
    parts
        .into_par_iter()
        .enumerate()
        .all(|(k, mut part)| {
            let mut strip = || {
                let data = file.get(offsets[k]..)?;
                let data = Stored::Reversed(&data[..data.len().min(lengths[k].div_ceil(8))]);
                let (sw, n) = (widths[k], widths[k].checked_mul(height)?);
                // The first two samples of the top row before a pair, then of the bottom one.
                let mut up = [0; 4];
                let whole = chains::rows(&codes, data, n, 2 * sw, |count, diffs| {
                    let mut starts = Vec::with_capacity(count);
                    for y in 0..count {
                        starts.push(up);
                        let (mut first, mut top, mut bottom) = ([0; 4], [0; 2], [0; 2]);
                        diffs.copy(y * 2 * sw, &mut first);
                        let wide: Vec<i32> = diffs.wide(y * 2 * sw, 4).collect();
                        up = panasonic_pair(&first, &wide, up, &mut top, &mut bottom);
                    }
                    let later = part.split_off(count.min(part.len()));
                    std::mem::replace(&mut part, later)
                        .into_par_iter()
                        .zip(starts)
                        .enumerate()
                        .for_each_init(Vec::new, |pair, (y, ([top, bottom], up))| {
                            pair.resize(2 * sw, 0);
                            diffs.copy(y * 2 * sw, pair);
                            let wide: Vec<i32> = diffs.wide(y * 2 * sw, 2 * sw).collect();
                            panasonic_pair(pair, &wide, up, top, bottom);
                        });
                    Some(())
                })?;
                (whole == n).then_some(())
            };
            strip().is_some()
        })
        .then_some(out)
}

/// Panasonic RW2 and RWL, and the RAW files before them.
/// The image, and whether damage left only part of it.
pub(crate) fn image(
    tiff: &Tiff,
    ifd0: &Ifd,
    make: &str,
    max_pixels: usize,
) -> Result<(Image, bool)> {
    let w = tiff.uint(ifd0, PANA_WIDTH)? as usize;
    let h = tiff.uint(ifd0, PANA_HEIGHT)? as usize;
    // The last clause is what `lines::decode_packed` assumes; no real file comes near it.
    if w == 0
        || h == 0
        || w.saturating_mul(h) > max_pixels
        || (w + 128).saturating_mul(h) > usize::MAX / 32
    {
        return Err(Error::size(&format!("{make} RAW"), w, h, max_pixels));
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
                decoders.push(Box::new(move |rows| decode_v4(data, w, rows, split)));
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
                            decode_packed(data, w, rows, bits, split, aligned)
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
                    Error::Unsupported(format!(
                        "Panasonic raw format {format} at {bits} bits is not supported yet"
                    ))
                })?;
            if looks_like_noise(&sample, w, rows) {
                return Err(Error::Unsupported(format!(
                    "Panasonic raw format {format} is coded in a way fcs-raw does not read yet"
                )));
            }
            best(h)
        }
        (6, _) if matches!(bits, 12 | 14) => {
            let per_block = if bits == 12 { 14 } else { 11 };
            if data.len() < (w * h).div_ceil(per_block) * 16 {
                return Err("Panasonic raw data ends early".into());
            }
            decode_v6(data, w, h, bits)
        }
        // Nine 14-bit samples to a 128-bit word, run on from row to row.
        (7, _) if bits == 14 => {
            if data.len() < (w * h).div_ceil(9) * 16 {
                return Err("Panasonic raw data ends early".into());
            }
            decode_packed(data, w, h, bits, 0, false)
        }
        (8, _) => {
            let samples;
            (samples, partial) = decode_v8(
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
        (f, _) => {
            return Err(Error::Unsupported(format!(
                "Panasonic raw format {f} is not supported yet"
            )));
        }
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

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use googletest::prelude::*;
    use proptest::prelude::*;

    /// The inverse of [`Bits`] for one block: write values where the reader will read them.
    struct Writer {
        block: Vec<u8>,
        at: u32,
        split: usize,
    }

    impl Writer {
        fn new(split: usize) -> Self {
            Self {
                block: vec![0; BLOCK + 2],
                at: 0,
                split,
            }
        }

        fn put(&mut self, n: u32, v: u32) {
            self.at = self.at.wrapping_sub(n) & (BLOCK as u32 * 8 - 1);
            let byte = ((self.at >> 3) ^ 0x3ff0) as usize;
            let word = (v & ((1 << n) - 1)) << (self.at & 7);
            self.block[byte] |= word as u8;
            self.block[byte + 1] |= (word >> 8) as u8;
        }

        /// The block as stored: its two parts swapped back at `split`.
        fn finish(self) -> Vec<u8> {
            let tail = self.split;
            [&self.block[tail..BLOCK], &self.block[..tail]].concat()
        }
    }

    #[gtest]
    fn bits_are_read_where_the_format_puts_them_across_blocks() {
        // Two blocks of noise; the reference unswaps each block and reads bit by bit.
        let data: Vec<u8> = (0..2 * BLOCK as u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 11) as u8)
            .collect();
        let split = 0x2008;
        let unswapped: Vec<Vec<u8>> = data
            .chunks(BLOCK)
            .map(|b| [&b[BLOCK - split..], &b[..BLOCK - split]].concat())
            .collect();
        let mut r = Bits::new(&data, split);
        let mut at = 0u32;
        let mut block = 0;
        // Reads totalling 128 bits a group, as every 14-pixel group of the format does.
        let pattern = [2u32, 2, 4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8];
        assert_eq!(pattern.iter().sum::<u32>(), 128);
        for k in 0..30_000usize {
            let n = pattern[k % pattern.len()];
            if at == 0 && k > 0 {
                block += 1;
            }
            at = at.wrapping_sub(n) & (BLOCK as u32 * 8 - 1);
            let first = (((at >> 3) ^ 0x3ff0) * 8 + (at & 7)) as usize;
            let bit = |i: usize| {
                unswapped[block]
                    .get(i / 8)
                    .map_or(0, |&b| u32::from(b >> (i % 8)) & 1)
            };
            let want = (0..n as usize).map(|j| bit(first + j) << j).sum::<u32>();
            expect_that!(r.take(n), eq(want), "read {k}");
        }
        expect_that!(block, eq(1));
    }

    #[gtest]
    fn a_row_of_starts_and_steps_decodes() {
        // One row of 14: every channel starts at once (nonzero high byte), then steps.
        let mut w = Writer::new(0x2008);
        let mut want = Vec::new();
        let mut pred = [0i32; 2];
        for i in 0..14usize {
            if i % 3 == 2 {
                w.put(2, 3); // shift 4 >> 0 = 4
            }
            let c = i & 1;
            if i < 2 {
                w.put(8, 0x40 + c as u32);
                w.put(4, 5);
                pred[c] = ((0x40 + c as i32) << 4) | 5;
            } else {
                let shift = 4;
                w.put(8, 0x90);
                pred[c] -= 0x80 << shift;
                pred[c] &= (1 << shift) - 1;
                pred[c] += 0x90 << shift;
            }
            want.push(pred[c] as u16);
        }
        let data = w.finish();
        assert_that!(decode_v4(&data, 14, 1, 0x2008), eq(&want));
    }

    proptest! {
        /// Groups read as words are what the reader of a stream of bits makes of them, whatever
        /// they hold, where the blocks' parts meet and past the end of the data.
        #[test]
        fn groups_apart_are_those_of_the_stream(
            seed: u32,
            zeros in 1u32..9,
            len in 0usize..3 * BLOCK,
            split in prop_oneof![Just(0usize), Just(0x2008), 0..BLOCK + 1],
        ) {
            let mut x = seed | 1;
            let data: Vec<u8> = (0..len).map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                if (x >> 24).is_multiple_of(zeros) { (x >> 8) as u8 } else { 0 }
            }).collect();
            let rows = 2 * BLOCK / 16 + 9;
            prop_assert!(decode_v4(&data, 14, rows, split) == lines::decode_v4(&data, 14, rows, split));
        }
    }

    /// Fields packed from a 16-byte block's top bit down, as RawFormat 6 stores them.
    fn v6_block(fields: &[(u32, u32)]) -> Vec<u8> {
        let mut at = 128;
        let mut word = 0u128;
        for &(n, v) in fields {
            at -= n;
            word |= u128::from(v) << at;
        }
        word.to_le_bytes().to_vec()
    }

    #[gtest]
    fn v6_blocks_decode_as_libraw_reads_them() {
        // Blocks seen in DC-GH5M2 and DC-S1H files, with LibRaw's samples for them: steps
        // from samples above the midpoint, values taken whole below it and at scale 3.
        let v12 = |b: [u32; 2], g: [(u32, [u32; 3]); 4]| {
            let mut f = vec![(12, b[0]), (12, b[1])];
            for (s, vs) in g {
                f.push((2, s));
                f.extend(vs.map(|v| (8, v)));
            }
            v6_block(&f)
        };
        let data = [
            v12(
                [448, 934],
                [
                    (1, [110, 45, 93]),
                    (2, [61, 66, 118]),
                    (0, [160, 227, 168]),
                    (1, [201, 138, 142]),
                ],
            ),
            v12(
                [1440, 3502],
                [
                    (0, [233, 117, 78]),
                    (2, [95, 110, 45]),
                    (3, [76, 152, 56]),
                    (3, [108, 42, 61]),
                ],
            ),
        ]
        .concat();
        expect_that!(
            decode_v6(&data, 14, 2, 12),
            eq(&[
                433, 919, 397, 753, 327, 485, 249, 457, 281, 556, 321, 702, 341, 730, //
                1425, 3487, 1530, 3476, 1480, 3344, 1408, 3012, 1201, 2417, 881, 1713, 657, 961,
            ])
        );
        let mut f = vec![(14, 1121), (14, 1760)];
        for vs in [[509, 512, 511], [505, 507, 511], [525, 507, 516]] {
            f.push((2, 0));
            f.extend(vs.map(|v| (10, v)));
        }
        expect_that!(
            decode_v6(&v6_block(&f), 11, 1, 14),
            eq(&[
                1106, 1745, 1103, 1745, 1102, 1738, 1097, 1737, 1110, 1732, 1114
            ])
        );
        // Short data leaves the rest at zero rather than failing.
        expect_that!(decode_v6(&[], 3, 1, 14), eq(&[0, 0, 0]));
    }

    #[rstest::rstest]
    #[case::twelve_row_aligned(12, 0, true)]
    #[case::fourteen_running_on(14, 0, false)]
    #[case::twelve_swapped(12, 0x1ff8, false)]
    fn packed_words_unpack(#[case] bits: u32, #[case] split: usize, #[case] aligned: bool) {
        let (w, h) = (23usize, 900usize);
        let samples: Vec<u16> = (0..w * h)
            .map(|i| ((i * 37 + i / w * 5) % (1 << bits)) as u16)
            .collect();
        let per_word = 128 / bits as usize;
        let stride = if aligned {
            w.div_ceil(per_word) * per_word
        } else {
            w
        };
        let words = (stride * h).div_ceil(per_word);
        let mut stream = vec![0u8; (words * 16).next_multiple_of(BLOCK)];
        for (n, &v) in (0..h)
            .flat_map(|r| (0..w).map(move |c| r * stride + c))
            .zip(&samples)
        {
            let (k, j) = (n / per_word, n % per_word);
            let mut word = u128::from_le_bytes(stream[k * 16..k * 16 + 16].try_into().unwrap());
            word |= u128::from(v) << (bits as usize * j);
            stream[k * 16..k * 16 + 16].copy_from_slice(&word.to_le_bytes());
        }
        // Stored with each block's parts swapped back.
        let stored: Vec<u8> = stream
            .chunks(BLOCK)
            .flat_map(|b| [&b[split..], &b[..split]].concat())
            .collect();
        assert_that!(
            decode_packed(&stored, w, h, bits, split, aligned),
            eq(&samples)
        );
    }

    /// The table of Panasonic's 14-bit cameras, as `(length, code)` per symbol.
    const V8_TABLE: [(u16, u16); 17] = [
        (6, 62),
        (7, 126),
        (6, 61),
        (5, 28),
        (4, 12),
        (3, 4),
        (3, 2),
        (2, 0),
        (3, 3),
        (3, 5),
        (4, 13),
        (5, 29),
        (6, 60),
        (8, 254),
        (8, 255),
        (12, 4094),
        (12, 4095),
    ];

    /// A format 8 file of two strips, for the fuzzer's seeds.
    pub(crate) fn fuzz_file() -> Vec<u8> {
        let (w, h) = (64u32, 32u32);
        let samples: Vec<u16> = (0..w * h).map(|i| (900 + i * 37 % 211) as u16).collect();
        let (mut file, tags) = v8_file(&samples, w as usize, &[40, 24]);
        let at = file.len() as u32;
        file[..8].copy_from_slice(&[*b"IIU\0", at.to_le_bytes()].concat());
        let mut entries = vec![
            (PANA_WIDTH, 3, 1, w),
            (PANA_HEIGHT, 3, 1, h),
            (PANA_BITS, 3, 1, 14),
            (PANA_COMPRESSION, 3, 1, PANA_COMPRESSED),
            (PANA_FORMAT, 3, 1, 8),
        ];
        let mut end = at + 2 + 12 * (6 + tags.len() as u32) + 4;
        for (tag, bytes) in &tags {
            entries.push((*tag, 7, bytes.len() as u32, end));
            end += bytes.len() as u32;
        }
        entries.push((STRIP_OFFSETS, 4, 1, 8));
        entries.sort_by_key(|e| e.0);
        file.extend(crate::camera::tests::directory(&entries));
        file.extend(tags.into_iter().flat_map(|(_, bytes)| bytes));
        file
    }

    fn v8_table(table: &[(u16, u16)]) -> Vec<u8> {
        let mut out = (table.len() as u16).to_le_bytes().to_vec();
        for &(len, code) in table {
            out.extend(len.to_le_bytes());
            out.extend(code.to_le_bytes());
        }
        out
    }

    /// A format 8 file: its tags and data, coded from `samples` (`width` wide) in strips of
    /// `widths`, the inverse of [`decode_v8`].
    fn v8_file(samples: &[u16], width: usize, widths: &[usize]) -> (Vec<u8>, Vec<(u16, Vec<u8>)>) {
        let height = samples.len() / width;
        let mut file = vec![0u8; 8];
        let (mut offsets, mut lengths) = (Vec::new(), Vec::new());
        let mut left = 0;
        for &w in widths {
            let mut bits: Vec<bool> = Vec::new();
            let mut put = |n: u32, v: u32| bits.extend((0..n).rev().map(|i| v >> i & 1 == 1));
            for y0 in (0..height).step_by(2) {
                let mut pred = [[0i32; 2]; 2];
                if y0 > 0 {
                    for (dy, p) in pred.iter_mut().enumerate() {
                        let row = (y0 - 2 + dy) * width + left;
                        *p = [i32::from(samples[row]), i32::from(samples[row + 1])];
                    }
                }
                for x in 0..w {
                    for (dy, p) in pred.iter_mut().enumerate() {
                        let v = i32::from(samples[(y0 + dy) * width + left + x]);
                        let d = v - p[x & 1];
                        p[x & 1] = v;
                        let s = 32 - d.unsigned_abs().leading_zeros();
                        let (len, code) = V8_TABLE[s as usize];
                        put(u32::from(len), u32::from(code));
                        put(
                            s,
                            if d < 0 {
                                (d + (1 << s) - 1) as u32
                            } else {
                                d as u32
                            },
                        );
                    }
                }
            }
            offsets.push(file.len() as u32);
            lengths.push(bits.len() as u32);
            // Least significant bit first within each byte.
            file.extend(bits.chunks(8).map(|b| {
                b.iter()
                    .enumerate()
                    .fold(0u8, |a, (i, &on)| a | u8::from(on) << i)
            }));
            left += w;
        }
        let array = |words: Vec<Vec<u8>>| {
            let mut out = (words.len() as u16).to_le_bytes().to_vec();
            out.extend(words.concat());
            out
        };
        let tags = vec![
            (0x40, v8_table(&V8_TABLE)),
            (
                0x44,
                array(offsets.iter().map(|o| o.to_le_bytes().to_vec()).collect()),
            ),
            (
                0x46,
                array(lengths.iter().map(|o| o.to_le_bytes().to_vec()).collect()),
            ),
            (
                0x47,
                array(
                    widths
                        .iter()
                        .map(|&w| (w as u16).to_le_bytes().to_vec())
                        .collect(),
                ),
            ),
            (
                0x48,
                array(
                    widths
                        .iter()
                        .map(|_| (height as u16).to_le_bytes().to_vec())
                        .collect(),
                ),
            ),
        ];
        (file, tags)
    }

    fn v8_decode(
        file: &[u8],
        tags: &[(u16, Vec<u8>)],
        width: usize,
        height: usize,
    ) -> crate::Result<Vec<u16>> {
        v8_decoded(file, tags, width, height).map(|(samples, _)| samples)
    }

    fn v8_decoded(
        file: &[u8],
        tags: &[(u16, Vec<u8>)],
        width: usize,
        height: usize,
    ) -> crate::Result<(Vec<u16>, bool)> {
        decode_v8(
            file,
            |t| {
                tags.iter()
                    .find(|(k, _)| *k == t)
                    .map(|(_, v)| v.as_slice())
                    .ok_or_else(|| "missing".into())
            },
            width,
            height,
        )
    }

    proptest::proptest! {
        #[test]
        fn format_8_strips_decode_what_was_coded(
            halves in proptest::collection::vec(1usize..7, 1..4),
            pairs in 1usize..4,
            seed in proptest::prelude::any::<u64>(),
        ) {
            let widths: Vec<usize> = halves.iter().map(|h| h * 2).collect();
            let (width, height) = (widths.iter().sum::<usize>(), pairs * 2);
            // Smooth runs and 14-bit jumps, so every symbol up to 14 bits is used.
            let samples: Vec<u16> = (0..width * height as u64 as usize)
                .map(|i| {
                    let r = seed.wrapping_add(i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40;
                    (if r % 3 == 0 { r % 16384 } else { 8000 + r % 37 }) as u16
                })
                .collect();
            let (file, tags) = v8_file(&samples, width, &widths);
            proptest::prop_assert_eq!(v8_decode(&file, &tags, width, height).unwrap(), samples);
        }
    }

    #[gtest]
    fn a_format_8_code_that_another_begins_shadows_it() {
        let lut = panasonic_codes(&v8_table(&V8_TABLE)).unwrap();
        // (8, 0xff) begins both 12-bit codes, so a read of twelve ones finds it, not them.
        expect_that!(lut[0xfff0], eq((8, 14)));
        expect_that!(lut[0xff00], eq((8, 14)));
        expect_that!(lut[0x0000], eq((2, 7)));
        expect_that!(lut.iter().any(|&(len, _)| len == 12), eq(false));
    }

    #[rstest::rstest]
    #[case::too_many_symbols(v8_table(&[(4, 1); 18]))]
    #[case::no_symbols(v8_table(&[]))]
    #[case::zero_length(v8_table(&[(0, 0), (1, 1)]))]
    #[case::code_too_long_for_its_length(v8_table(&[(2, 4), (1, 0)]))]
    #[case::cut(v8_table(&V8_TABLE)[..20].to_vec())]
    fn malformed_format_8_tables_are_refused(#[case] table: Vec<u8>) {
        assert_that!(panasonic_codes(&table), none());
    }

    #[rstest::rstest]
    #[case::widths_short_of_the_image(14, 4, "malformed strips")]
    #[case::odd_height(10, 3, "malformed strips")]
    fn format_8_strips_must_tile_the_image(
        #[case] width: usize,
        #[case] height: usize,
        #[case] error: &str,
    ) {
        let samples = vec![9u16; 10 * 4];
        let (file, tags) = v8_file(&samples, 10, &[6, 4]);
        assert_that!(
            v8_decode(&file, &tags, width, height)
                .unwrap_err()
                .to_string(),
            contains_substring(error)
        );
    }

    #[gtest]
    fn format_8_data_cut_short_keeps_the_rows_before_the_cut() {
        let samples: Vec<u16> = (0..10 * 8).map(|i| (i * 977 % 16384) as u16).collect();
        let (mut file, tags) = v8_file(&samples, 10, &[6, 4]);
        let (full, _) = v8_decoded(&file, &tags, 10, 8).unwrap();
        expect_that!(full, eq(&samples));
        // Half of the last strip's data is gone: its first rows survive, the rest are zero.
        let offsets = &tags.iter().find(|(k, _)| *k == 0x44).unwrap().1;
        let start = u32::from_le_bytes(offsets[6..10].try_into().unwrap()) as usize;
        file.truncate(start + (file.len() - start) / 2);
        let (cut, partial) = v8_decoded(&file, &tags, 10, 8).unwrap();
        expect_that!(partial, eq(true));
        let rows = |v: &[u16], range: std::ops::Range<usize>| -> Vec<Vec<u16>> {
            v.chunks(10).map(|r| r[range.clone()].to_vec()).collect()
        };
        expect_that!(rows(&cut, 0..6), eq(&rows(&samples, 0..6)));
        let kept = rows(&cut, 6..10)
            .iter()
            .zip(rows(&samples, 6..10))
            .take_while(|(a, b)| *a == b)
            .count();
        expect_that!(kept, ge(2));
        expect_that!(kept, lt(8));
        expect_that!(kept % 2, eq(0));
        expect_that!(rows(&cut, 6..10)[kept..].concat(), each(eq(&0)));
        // A strip declaring fewer bits than its rows need is damaged: none of it is kept.
        let (file, mut tags) = v8_file(&samples, 10, &[6, 4]);
        let lengths = &mut tags.iter_mut().find(|(k, _)| *k == 0x46).unwrap().1;
        let half = u32::from_le_bytes(lengths[6..10].try_into().unwrap()) / 2;
        lengths[6..10].copy_from_slice(&half.to_le_bytes());
        let (lost, partial) = v8_decoded(&file, &tags, 10, 8).unwrap();
        expect_that!(partial, eq(true));
        expect_that!(rows(&lost, 0..6), eq(&rows(&samples, 0..6)));
        expect_that!(rows(&lost, 6..10).concat(), each(eq(&0)));
        // With every strip lost there is no image.
        let lengths = &mut tags.iter_mut().find(|(k, _)| *k == 0x46).unwrap().1;
        let half = u32::from_le_bytes(lengths[2..6].try_into().unwrap()) / 2;
        lengths[2..6].copy_from_slice(&half.to_le_bytes());
        expect_that!(
            v8_decode(&file, &tags, 10, 8).unwrap_err().to_string(),
            contains_substring("ends early")
        );
        // A strip starting past the end of the file is still refused.
        let offsets = &mut tags.iter_mut().find(|(k, _)| *k == 0x44).unwrap().1;
        offsets[6..10].copy_from_slice(&u32::MAX.to_le_bytes());
        expect_that!(
            v8_decode(&file, &tags, 10, 8).unwrap_err().to_string(),
            contains_substring("outside the file")
        );
    }

    #[gtest]
    fn a_format_8_code_outside_the_table_is_refused() {
        let (_, mut tags) = v8_file(&[9; 4], 2, &[2]);
        // Codes 0 and 10 only: a run of ones matches neither.
        tags[0].1 = v8_table(&[(1, 0), (2, 2)]);
        let file = [0xffu8; 16];
        tags[1].1 = [1u16.to_le_bytes().to_vec(), 0u32.to_le_bytes().to_vec()].concat();
        tags[2].1 = [1u16.to_le_bytes().to_vec(), 128u32.to_le_bytes().to_vec()].concat();
        expect_that!(
            v8_decode(&file, &tags, 2, 2).unwrap_err().to_string(),
            contains_substring("corrupt")
        );
    }
}
