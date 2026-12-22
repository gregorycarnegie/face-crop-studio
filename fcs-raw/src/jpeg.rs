//! The JPEG flavours DNG tiles use: lossless (SOF3, T.81 Annex H), decoded here over the
//! verified bit reader, Huffman tables and row reconstruction; and baseline (lossy DNG),
//! handed to zune-jpeg after its size is checked.

use crate::huffman::{Bits, Huffman};
use std::ops::RangeInclusive;

use crate::{Result, tiles};

/// Decode one lossless (SOF3) Huffman JPEG into its samples in stream order: rows of
/// interleaved components. Any precision from 2 to 16 bits; sampling must be 1x1 and the
/// whole image one interleaved scan, as DNG requires. Errors unless the number of samples
/// it holds is in `expected`. `dng_1_0` is for files of DNGVersion 1.0, whose encoders
/// followed the 32768 difference with 16 bits T.81 does not have (DNG 1.1 dropped them).
pub(crate) fn decode_lossless(
    data: &[u8],
    expected: RangeInclusive<usize>,
    dng_1_0: bool,
) -> Result<Vec<u16>> {
    decode(data, expected, dng_1_0, Luma::Canon)
}

/// How a chroma-subsampled scan predicts its luma samples: makers disagree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Luma {
    /// From the luma sample decoded before (Canon's sRAW).
    Canon,
    /// From the left neighbour in the luma plane, as T.81 has it; but a row's first sample
    /// from the one two lines up, the first of the MCU above (Sony's YCbCr raws).
    Sony,
}

/// [`decode_lossless`] for a scan whose chroma is subsampled, with `luma` predicted as
/// that maker does. Matched against LibRaw's development of Sony files and smoothness of
/// Canon's.
pub(crate) fn decode_subsampled(
    data: &[u8],
    expected: RangeInclusive<usize>,
    luma: Luma,
) -> Result<Vec<u16>> {
    decode(data, expected, false, luma)
}

fn decode(
    data: &[u8],
    expected: RangeInclusive<usize>,
    dng_1_0: bool,
    order: Luma,
) -> Result<Vec<u16>> {
    let short = || "lossless JPEG is truncated";
    if data.get(0..2) != Some(&[0xFF, 0xD8][..]) {
        return Err("lossless JPEG lacks its start marker".into());
    }
    let mut tables: [Option<Huffman>; 4] = Default::default();
    // precision, height and width in MCUs, components, luma samples per MCU
    let mut frame: Option<(u8, usize, usize, usize, usize)> = None;
    let mut interval = 0; // pixels per restart interval, 0 for none
    let mut pos = 2;
    loop {
        while data.get(pos) == Some(&0xFF) && data.get(pos + 1) == Some(&0xFF) {
            pos += 1; // fill bytes
        }
        if data.get(pos) != Some(&0xFF) {
            return Err("lossless JPEG marker expected".into());
        }
        let marker = *data.get(pos + 1).ok_or_else(short)?;
        let len = data
            .get(pos + 2..pos + 4)
            .map(|b| usize::from(u16::from_be_bytes([b[0], b[1]])))
            .ok_or_else(short)?;
        let seg = data.get(pos + 4..pos + 2 + len.max(2)).ok_or_else(short)?;
        pos += 2 + len;
        match marker {
            0xC4 => {
                let mut s = seg;
                while let [class_id, rest @ ..] = s {
                    let counts: [u8; 16] = rest.get(..16).ok_or_else(short)?.try_into().unwrap();
                    let n: usize = counts.iter().map(|&c| usize::from(c)).sum();
                    let symbols = rest.get(16..16 + n).ok_or_else(short)?;
                    if class_id >> 4 == 0 {
                        let slot = tables
                            .get_mut(usize::from(class_id & 15))
                            .ok_or("lossless JPEG table id out of range")?;
                        *slot = Some(
                            Huffman::new(&counts, symbols)
                                .ok_or("lossless JPEG Huffman table is invalid")?,
                        );
                    }
                    s = &rest[16 + n..];
                }
            }
            0xC3 => {
                let &[precision, h1, h0, w1, w0, n, ref comps @ ..] = seg else {
                    return Err(short().into());
                };
                let n = usize::from(n);
                if !(2..=16).contains(&precision) || !(1..=4).contains(&n) {
                    return Err("lossless JPEG frame header is invalid".into());
                }
                let sampling = comps.chunks(3).take(n).map(|c| c[1]).collect::<Vec<_>>();
                let (h, w) = (u16::from_be_bytes([h1, h0]), u16::from_be_bytes([w1, w0]));
                let (h, w) = (usize::from(h), usize::from(w));
                // Canon's sRAW subsamples chroma: an MCU of H x V luma samples then Cb and Cr,
                // decoded as one pixel of H*V + 2 samples.
                let (sh, sv) = match sampling[..] {
                    _ if sampling.len() < n => (0, 0),
                    [0x21 | 0x22, 0x11, 0x11] => (2, usize::from(sampling[0] & 15)),
                    _ if sampling.iter().all(|&s| s == 0x11) => (1, 1),
                    _ => (0, 0),
                };
                if sh == 0 || w % sh != 0 || h % sv != 0 {
                    return Err("lossless JPEG with subsampled components is not supported".into());
                }
                frame = Some((precision, h / sv, w / sh, n, sh * sv));
            }
            0xC0..=0xCF if marker != 0xC8 && marker != 0xCC => {
                return Err(format!("JPEG frame type {marker:#X} is not lossless").into());
            }
            0xDD => {
                let b = seg.get(..2).ok_or_else(short)?;
                interval = usize::from(u16::from_be_bytes([b[0], b[1]]));
            }
            0xDA => {
                let (precision, height, width, n, luma) =
                    frame.ok_or("lossless JPEG scan before its frame header")?;
                if seg.first() != Some(&(n as u8)) || seg.len() < 1 + 2 * n + 3 {
                    return Err("lossless JPEG must be a single interleaved scan".into());
                }
                let comp_tables = (0..n)
                    .map(|c| {
                        tables
                            .get(usize::from(seg[2 + 2 * c] >> 4))
                            .and_then(Option::as_ref)
                            .ok_or("lossless JPEG scan names a missing table")
                    })
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let predictor = seg[1 + 2 * n];
                let point_transform = u32::from(seg[3 + 2 * n] & 15);
                // The luma table serves each of an MCU's luma samples.
                let comp_tables: Vec<_> = (0..n + luma - 1)
                    .map(|k| comp_tables[k.saturating_sub(luma - 1)])
                    .collect();
                let n = comp_tables.len();
                if !(1..=7).contains(&predictor) || point_transform >= u32::from(precision) {
                    return Err("lossless JPEG scan header is invalid".into());
                }
                let total = width * height * n;
                if !expected.contains(&total) {
                    return Err(format!(
                        "lossless JPEG holds {total} samples where {expected:?} were expected"
                    )
                    .into());
                }
                // Every sample costs at least a one-bit Huffman code. Without this a crafted
                // tile could claim billions of samples, and failing to allocate them aborts.
                if total / 8 > data.len() {
                    return Err("lossless JPEG claims more samples than its data can hold".into());
                }
                // Samsung phones restart every row or every 16; an interval that ends inside a
                // row would need the predictors reset mid-row, which nothing writes.
                let rows = match interval {
                    0 => height,
                    i if i % width.max(1) == 0 => i / width.max(1),
                    _ => {
                        return Err(
                            "lossless JPEG restart intervals that split a row are not supported"
                                .into(),
                        );
                    }
                };
                let initial = 1u16 << (u32::from(precision) - point_transform - 1);
                let stride = width * n;
                let mut out = vec![0u16; total];
                let mut rest = Some(&data[pos.min(data.len())..]);
                for chunk in out.chunks_mut((rows * stride).max(1)) {
                    let entropy = rest.ok_or("lossless JPEG is missing a restart marker")?;
                    // Each interval starts afresh after its RSTn marker, byte-aligned.
                    let (coded, next) = match entropy
                        .windows(2)
                        .position(|w| w[0] == 0xFF && (0xD0..=0xD7).contains(&w[1]))
                    {
                        Some(at) if interval > 0 => (&entropy[..at], Some(&entropy[at + 2..])),
                        _ => (entropy, None),
                    };
                    rest = next;
                    if luma > 1 {
                        if predictor != 1 || interval != 0 {
                            return Err(
                                "subsampled lossless JPEG must use predictor 1 and no restarts"
                                    .into(),
                            );
                        }
                        decode_sampled(
                            &mut Bits::new(coded),
                            &comp_tables,
                            chunk,
                            stride,
                            (luma, order),
                            initial,
                        )?;
                        continue;
                    }
                    decode_rows(
                        &mut Bits::new(coded),
                        &comp_tables,
                        chunk,
                        stride,
                        predictor,
                        initial,
                        dng_1_0,
                    )?;
                }
                if point_transform > 0 {
                    out.iter_mut().for_each(|v| *v <<= point_transform);
                }
                return Ok(out);
            }
            0xD9 => return Err("lossless JPEG has no scan".into()),
            _ => {} // APPn, COM, DQT and the like
        }
    }
}

/// Decode the rows of `out` from one restart interval (or the whole scan): its first row is
/// predicted as a scan's first row is.
fn decode_rows(
    bits: &mut Bits,
    tables: &[&Huffman],
    out: &mut [u16],
    stride: usize,
    predictor: u8,
    initial: u16,
    dng_1_0: bool,
) -> Result<()> {
    let n = tables.len();
    // A row's differences are decoded first, then its samples rebuilt by the verified
    // `reconstruct_row`; the categories below keep every difference in (-32768, 32768].
    let mut diffs = vec![0i32; stride];
    for row in 0..out.len() / stride.max(1) {
        for (k, slot) in diffs.iter_mut().enumerate() {
            *slot = decode_difference(tables[k % n], bits, dng_1_0)?;
        }
        tiles::reconstruct_row(out, row, stride, n, predictor, initial, &diffs);
    }
    Ok(())
}

/// Decode a subsampled scan predicted from the left (predictor 1): each MCU is `luma` luma
/// samples (2 x 1 or 2 x 2, in raster order) then one of each chroma, the luma predicted as
/// `order` says; chroma from the previous MCU's, a row's first from the one above, and the
/// very first sample of each from `initial`.
fn decode_sampled(
    bits: &mut Bits,
    tables: &[&Huffman],
    out: &mut [u16],
    stride: usize,
    (luma, order): (usize, Luma),
    initial: u16,
) -> Result<()> {
    let n = tables.len();
    for i in 0..out.len() {
        let (row, k) = (i / stride, i % stride % n);
        let first = i % stride < n; // the row's first MCU
        let diff = decode_difference(tables[k], bits, false)?;
        let (dx, dy) = (k % 2, k / 2);
        let predicted = match order {
            _ if k >= luma && !first => out[i - n],
            Luma::Canon if k > 0 && k < luma => out[i - 1],
            Luma::Canon if k == 0 && !first => out[i - n + luma - 1],
            Luma::Sony if k < luma && dx == 1 => out[i - 1],
            Luma::Sony if k < luma && !first => out[i - n + 1],
            Luma::Sony if k < luma && dy == 1 => out[i - 2],
            _ if row > 0 => out[i - stride],
            _ => initial,
        };
        out[i] = (i32::from(predicted) + diff) as u16;
    }
    Ok(())
}

/// One Huffman-coded difference, as T.81 Annex H codes it, or with DNG 1.0's 16 bits after
/// the 32768 difference.
fn decode_difference(table: &Huffman, bits: &mut Bits, dng_1_0: bool) -> Result<i32> {
    let symbol = table
        .decode_symbol(bits)
        .ok_or("lossless JPEG holds an invalid Huffman code")?;
    Ok(match symbol {
        0 => 0,
        16 => {
            if dng_1_0 {
                bits.take(16);
            }
            32768
        }
        s @ 1..=15 => {
            let v = bits.take(u32::from(s)) as i32;
            if v < 1 << (s - 1) {
                v - (1 << s) + 1
            } else {
                v
            }
        }
        s => return Err(format!("lossless JPEG difference category {s} is invalid").into()),
    })
}

/// Decode one baseline JPEG tile of at most `tile_w` x `tile_h` pixels into 8-bit RGB
/// samples, returned with the samples per decoded row.
pub(crate) fn decode_baseline(
    tile: &[u8],
    tile_w: usize,
    tile_h: usize,
) -> Result<(Vec<u16>, usize)> {
    use zune_jpeg::JpegDecoder;
    use zune_jpeg::zune_core::{colorspace::ColorSpace, options::DecoderOptions};

    // Decoding allocates the JPEG's own size, which a crafted file can make enormous, so
    // zune-jpeg refuses headers larger than the tile before anything is decoded.
    let options = DecoderOptions::default()
        .jpeg_set_out_colorspace(ColorSpace::RGB)
        .set_max_width(tile_w)
        .set_max_height(tile_h);
    let mut decoder = JpegDecoder::new_with_options(std::io::Cursor::new(tile), options);
    let failed = |e| format!("lossy DNG tile: {e:?}");
    decoder.decode_headers().map_err(failed)?;
    let (width, _) = decoder.dimensions().ok_or("lossy DNG tile has no size")?;
    let pixels = decoder.decode().map_err(failed)?;
    Ok((pixels.into_iter().map(u16::from).collect(), width * 3))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use googletest::prelude::*;
    use proptest::prelude::*;
    use rstest::rstest;

    /// A lossless-JPEG encoder written straight from T.81, independent of the decoder:
    /// every difference category gets a 5-bit code equal to its number.
    pub(crate) fn encode(
        samples: &[u16],
        width: usize,
        comps: usize,
        precision: u8,
        predictor: u8,
    ) -> Vec<u8> {
        encode_restarting(samples, width, comps, precision, predictor, 0, false)
    }

    /// [`encode`], restarting every `rows` rows (never when 0), as T.81 H.1.2.1 has it, and
    /// with `dng_1_0` writing 16 zero bits after each 32768 difference as DNG 1.0 encoders did.
    pub(crate) fn encode_restarting(
        samples: &[u16],
        width: usize,
        comps: usize,
        precision: u8,
        predictor: u8,
        rows: usize,
        dng_1_0: bool,
    ) -> Vec<u8> {
        let height = samples.len() / (width * comps);
        let mut out = vec![0xFF, 0xD8];
        let mut segment = |marker: u8, body: &[u8]| {
            out.extend([0xFF, marker]);
            out.extend(((body.len() + 2) as u16).to_be_bytes());
            out.extend(body);
        };
        let mut dht = vec![0x00, 0, 0, 0, 0, 17];
        dht.extend([0; 11]);
        dht.extend(0..=16u8);
        segment(0xC4, &dht);
        let mut sof = vec![precision];
        sof.extend((height as u16).to_be_bytes());
        sof.extend((width as u16).to_be_bytes());
        sof.push(comps as u8);
        (0..comps).for_each(|c| sof.extend([c as u8 + 1, 0x11, 0]));
        segment(0xC3, &sof);
        if rows > 0 {
            segment(0xDD, &((rows * width) as u16).to_be_bytes());
        }
        let mut sos = vec![comps as u8];
        (0..comps).for_each(|c| sos.extend([c as u8 + 1, 0x00]));
        sos.extend([predictor, 0, 0]);
        segment(0xDA, &sos);

        let mut w = Writer::default();
        let mut restarts = 0;
        let px =
            |row: usize, col: usize, c: usize| i32::from(samples[(row * width + col) * comps + c]);
        for row in 0..height {
            // The first row of each interval is predicted as the scan's first row.
            let first = if rows > 0 { row % rows == 0 } else { row == 0 };
            if first && row > 0 {
                w.flush();
                w.bytes.extend([0xFF, 0xD0 + restarts % 8]);
                restarts += 1;
            }
            for col in 0..width {
                for c in 0..comps {
                    let predicted = if first && col == 0 {
                        1 << (precision - 1)
                    } else if first {
                        px(row, col - 1, c)
                    } else if col == 0 {
                        px(row - 1, col, c)
                    } else {
                        let (a, b, d) = (
                            px(row, col - 1, c),
                            px(row - 1, col, c),
                            px(row - 1, col - 1, c),
                        );
                        match predictor {
                            1 => a,
                            2 => b,
                            3 => d,
                            4 => a + b - d,
                            5 => a + (b - d).div_euclid(2),
                            6 => b + (a - d).div_euclid(2),
                            _ => (a + b) / 2,
                        }
                    };
                    w.difference(px(row, col, c) - predicted, dng_1_0);
                }
            }
        }
        w.flush();
        let bytes = w.bytes;
        out.extend(bytes);
        out.extend([0xFF, 0xD9]);
        out
    }

    /// A subsampled stream: `rows` x `cols` MCUs of `luma` luma samples (2 for 2x1, 4 for
    /// 2x2) then Cb and Cr, predicted from the left. Canon's luma comes from the sample
    /// before it; Sony's from its left neighbour in the luma plane (x, y) = (2 col + k % 2,
    /// 2 row + k / 2), a line's first from two lines up. Chroma from the previous MCU's, a
    /// row's first MCU from the one above.
    pub(crate) fn encode_sampled(
        mcus: &[u16],
        cols: usize,
        luma: usize,
        precision: u8,
        order: Luma,
    ) -> Vec<u8> {
        let n = luma + 2;
        let rows = mcus.len() / (cols * n);
        let mut out = vec![0xFF, 0xD8];
        let mut segment = |marker: u8, body: &[u8]| {
            out.extend([0xFF, marker]);
            out.extend(((body.len() + 2) as u16).to_be_bytes());
            out.extend(body);
        };
        let mut dht = vec![0x00, 0, 0, 0, 0, 17];
        dht.extend([0; 11]);
        dht.extend(0..=16u8);
        segment(0xC4, &dht);
        let mut sof = vec![precision];
        sof.extend(((rows * luma / 2) as u16).to_be_bytes());
        sof.extend(((cols * 2) as u16).to_be_bytes());
        sof.extend([3, 1, 0x20 | (luma / 2) as u8, 0, 2, 0x11, 0, 3, 0x11, 0]);
        segment(0xC3, &sof);
        segment(0xDA, &[3, 1, 0, 2, 0, 3, 0, 1, 0, 0]);
        let mut w = Writer::default();
        let stride = cols * n;
        for (i, &v) in mcus.iter().enumerate() {
            let (row, col, k) = (i / stride, i % stride / n, i % n);
            // Sony's luma plane, read back by coordinates.
            let plane = |x: usize, y: usize| {
                mcus[(y / (luma / 2) * cols + x / 2) * n + y % (luma / 2) * 2 + x % 2]
            };
            let (x, y) = (col * 2 + k % 2, row * (luma / 2) + k / 2);
            let predicted = match (order, k < luma) {
                (Luma::Canon, true) if k > 0 => mcus[i - 1],
                (Luma::Canon, true) if col > 0 => mcus[i - n + luma - 1],
                (Luma::Sony, true) if x > 0 => plane(x - 1, y),
                (Luma::Sony, true) if k > 0 => plane(x, y - 1),
                (_, true) if row > 0 => mcus[i - stride],
                (_, false) if col > 0 => mcus[i - n],
                (_, false) if row > 0 => mcus[i - stride],
                _ => 1 << (precision - 1),
            };
            w.difference(i32::from(v) - i32::from(predicted), false);
        }
        w.flush();
        out.extend(w.bytes);
        out.extend([0xFF, 0xD9]);
        out
    }

    #[derive(Default)]
    struct Writer {
        acc: u64,
        nbits: u32,
        bytes: Vec<u8>,
    }

    impl Writer {
        /// Pad the last byte with ones, as T.81 F.1.2.3 does before a marker.
        fn flush(&mut self) {
            if self.nbits > 0 {
                self.put((1 << (8 - self.nbits)) - 1, 8 - self.nbits);
            }
        }

        /// A difference, taken modulo 2^16 into (-32768, 32768], as its 5-bit category and
        /// extra bits (16 zero bits after 32768 with `dng_1_0`).
        fn difference(&mut self, diff: i32, dng_1_0: bool) {
            let mut diff = diff.rem_euclid(65536);
            if diff > 32768 {
                diff -= 65536;
            }
            let category = 32 - diff.unsigned_abs().leading_zeros();
            self.put(category, 5);
            if category == 16 && dng_1_0 {
                self.put(0, 16);
            }
            if (1..16).contains(&category) {
                let extra = if diff > 0 {
                    diff
                } else {
                    diff + (1 << category) - 1
                };
                self.put(extra as u32, category);
            }
        }

        fn put(&mut self, value: u32, n: u32) {
            self.acc = (self.acc << n) | u64::from(value);
            self.nbits += n;
            while self.nbits >= 8 {
                self.nbits -= 8;
                let byte = (self.acc >> self.nbits) as u8;
                self.bytes.push(byte);
                if byte == 0xFF {
                    self.bytes.push(0); // byte stuffing
                }
            }
        }
    }

    pub(crate) fn pseudo_random(len: usize, max: u16) -> Vec<u16> {
        let mut state = 0x2545_F491_u32;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 16) % (u32::from(max) + 1)) as u16
            })
            .collect()
    }

    proptest! {
        #[test]
        fn subsampled_scans_round_trip(
            luma in prop_oneof![Just(2usize), Just(4)],
            order in prop_oneof![Just(Luma::Canon), Just(Luma::Sony)],
            cols in 1usize..6,
            rows in 1usize..5,
            seed in 0u16..1000,
        ) {
            let len = cols * rows * (luma + 2);
            let mcus: Vec<u16> = pseudo_random(len + usize::from(seed), 32767)[usize::from(seed)..].to_vec();
            let got = decode_subsampled(&encode_sampled(&mcus, cols, luma, 15, order), len..=len, order);
            prop_assert_eq!(got.ok(), Some(mcus));
        }
    }

    #[gtest]
    fn subsampled_scans_need_predictor_1() {
        let mut stream = encode_sampled(&[1000; 12], 2, 4, 15, Luma::Canon);
        let p = at(&stream, 0xDA) + 4 + 7; // the predictor
        stream[p] = 2;
        let err = decode_lossless(&stream, 12..=12, false)
            .err()
            .map(|e| e.to_string());
        expect_that!(err, some(contains_substring("predictor 1")));
    }

    #[rstest]
    fn lossless_round_trips_every_predictor(
        #[values(1, 2, 3, 4, 5, 6, 7)] predictor: u8,
        #[values((3, 8), (1, 12), (2, 16))] layout: (usize, u8),
    ) {
        let (comps, precision) = layout;
        let (width, height) = (7, 5);
        let max = ((1u32 << precision) - 1) as u16;
        let mut samples = pseudo_random(width * height * comps, max);
        samples[0] = max; // extremes stress the difference categories
        samples[1] = 0;
        let encoded = encode(&samples, width, comps, precision, predictor);
        assert_that!(
            decode_lossless(&encoded, samples.len()..=samples.len(), false),
            ok(eq(&samples))
        );
    }

    proptest! {
        /// Any image of any precision and predictor survives a round trip.
        #[test]
        fn lossless_round_trips_any_image(
            width in 1usize..9,
            height in 1usize..6,
            comps in 1usize..5,
            precision in 2u8..=16,
            predictor in 1u8..=7,
            seed in any::<u64>(),
        ) {
            let max = ((1u32 << precision) - 1) as u64;
            let mut state = seed | 1;
            let samples: Vec<u16> = (0..width * height * comps)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state % (max + 1)) as u16
                })
                .collect();
            let encoded = encode(&samples, width, comps, precision, predictor);
            prop_assert_eq!(decode_lossless(&encoded, samples.len()..=samples.len(), false).unwrap(), samples);
        }

        /// Arbitrary bytes after a start marker error or decode; they never panic.
        #[test]
        fn lossless_never_panics(tail in proptest::collection::vec(any::<u8>(), 0..256)) {
            let mut data = vec![0xFF, 0xD8];
            data.extend(tail);
            let _ = decode_lossless(&data, 12..=12, false);
        }
    }

    #[test]
    fn malformed_lossless_errors_instead_of_panicking() {
        let samples = pseudo_random(4 * 3 * 3, 255);
        let encoded = encode(&samples, 4, 3, 8, 1);
        assert!(decode_lossless(&encoded, samples.len() + 1..=samples.len() + 1, false).is_err());
        // Every cut inside the headers must fail; past them it is truncated entropy data,
        // which decodes to garbage but must still not panic.
        let scan = encoded.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap() + 2 + 12;
        for cut in 0..encoded.len() {
            let result = decode_lossless(&encoded[..cut], samples.len()..=samples.len(), false);
            if cut < scan {
                assert!(result.is_err(), "cut {cut}");
            }
        }
    }

    #[test]
    fn crafted_sizes_are_refused_before_allocating() {
        // A lossless stream whose header claims 65535x65535 pixels: refused instead of
        // allocating 51 GB, which would abort the process.
        let mut stream = encode(&[0; 12], 2, 3, 8, 1);
        let sof = stream.windows(2).position(|w| w == [0xFF, 0xC3]).unwrap();
        stream[sof + 5..sof + 9].copy_from_slice(&[0xFF; 4]);
        let err = decode_lossless(&stream, 0..=usize::MAX, false).unwrap_err();
        assert_that!(err.to_string(), contains_substring("more samples"));
    }

    /// A 4x3 three-component 8-bit stream and its samples.
    fn stream() -> (Vec<u16>, Vec<u8>) {
        let samples = pseudo_random(4 * 3 * 3, 255);
        let encoded = encode(&samples, 4, 3, 8, 1);
        (samples, encoded)
    }

    /// Where the first `marker` segment starts (its 0xFF).
    fn at(stream: &[u8], marker: u8) -> usize {
        stream.windows(2).position(|w| w == [0xFF, marker]).unwrap()
    }

    /// `stream` with `bytes` inserted at `pos`.
    fn insert(stream: &[u8], pos: usize, bytes: &[u8]) -> Vec<u8> {
        let mut out = stream[..pos].to_vec();
        out.extend(bytes);
        out.extend(&stream[pos..]);
        out
    }

    /// `stream` with the last `n` bytes of the `marker` segment cut, its length to match.
    fn shorten(stream: &[u8], marker: u8, n: usize) -> Vec<u8> {
        let s = at(stream, marker);
        let len = usize::from(u16::from_be_bytes([stream[s + 2], stream[s + 3]]));
        let mut out = stream.to_vec();
        out.drain(s + 2 + len - n..s + 2 + len);
        out[s + 2..s + 4].copy_from_slice(&((len - n) as u16).to_be_bytes());
        out
    }

    fn decode_exactly(stream: &[u8], len: usize) -> crate::Result<Vec<u16>> {
        decode_lossless(stream, len..=len, false)
    }

    #[gtest]
    fn fill_bytes_dac_and_an_empty_restart_interval_are_skipped() {
        let (samples, encoded) = stream();
        let dht = at(&encoded, 0xC4);
        expect_that!(
            decode_exactly(&insert(&encoded, dht, &[0xFF, 0xFF]), samples.len()),
            ok(eq(&samples))
        );
        for segment in [[0xFF, 0xCC, 0, 2], [0xFF, 0xC8, 0, 2]] {
            expect_that!(
                decode_exactly(&insert(&encoded, dht, &segment), samples.len()),
                ok(eq(&samples))
            );
        }
        let dri = [0xFF, 0xDD, 0, 4, 0, 0];
        expect_that!(
            decode_exactly(&insert(&encoded, dht, &dri), samples.len()),
            ok(eq(&samples))
        );
    }

    #[rstest]
    fn restart_intervals_reset_the_predictors(
        #[values(1, 2, 3, 4, 5, 6, 7)] predictor: u8,
        #[values(1, 2, 4)] rows: usize,
    ) {
        // Five rows: with two or four to an interval the last interval is short.
        let samples = pseudo_random(7 * 5 * 3, 4095);
        let encoded = encode_restarting(&samples, 7, 3, 12, predictor, rows, false);
        assert_that!(decode_exactly(&encoded, samples.len()), ok(eq(&samples)));
    }

    #[test]
    fn dng_1_0_streams_carry_16_bits_after_the_32768_difference() {
        // 0 after the 16-bit initial prediction 32768, and 32768 after 0: two such differences.
        let samples = [0, 32768, 0, 5, 32773, 5].repeat(2);
        let old = encode_restarting(&samples, 2, 3, 16, 1, 0, true);
        assert_that!(decode_lossless(&old, 12..=12, true), ok(eq(&samples)));
        assert_that!(decode_lossless(&old, 12..=12, false), not(ok(eq(&samples))));
        let new = encode(&samples, 2, 3, 16, 1);
        assert_that!(decode_lossless(&new, 12..=12, false), ok(eq(&samples)));
    }

    #[test]
    fn a_missing_restart_marker_is_refused() {
        let samples = pseudo_random(7 * 5 * 3, 4095);
        let encoded = encode_restarting(&samples, 7, 3, 12, 1, 2, false);
        let rst = encoded.windows(2).rposition(|w| w == [0xFF, 0xD1]).unwrap();
        let cut = [&encoded[..rst], &encoded[rst + 2..]].concat();
        let err = decode_exactly(&cut, samples.len()).unwrap_err();
        assert_that!(
            err.to_string(),
            contains_substring("missing a restart marker")
        );
    }

    #[test]
    fn ac_tables_do_not_replace_dc_tables() {
        let (samples, encoded) = stream();
        // An AC table (class 1) numbered 0 that would decode nothing like the DC table 0.
        let mut dht = vec![0xFF, 0xC4, 0, 20, 0x10, 1];
        dht.extend([0; 15]);
        dht.push(0);
        let with_ac = insert(&encoded, at(&encoded, 0xC3), &dht);
        assert_that!(decode_exactly(&with_ac, samples.len()), ok(eq(&samples)));
    }

    #[test]
    fn each_component_uses_the_table_its_scan_names() {
        let (samples, mut encoded) = stream();
        // Renumber the only table 1, and point every component of the scan at it.
        let dht = at(&encoded, 0xC4);
        encoded[dht + 4] = 0x01;
        let sos = at(&encoded, 0xDA);
        for c in 0..3 {
            encoded[sos + 6 + 2 * c] = 0x10;
        }
        assert_that!(decode_exactly(&encoded, samples.len()), ok(eq(&samples)));
    }

    #[test]
    fn point_transformed_samples_are_shifted_back() {
        // Six significant bits sent of eight (Al = 2): the samples come back times four.
        let samples = pseudo_random(4 * 3, 63);
        let mut encoded = encode(&samples, 4, 1, 6, 1);
        let (sof, sos) = (at(&encoded, 0xC3), at(&encoded, 0xDA));
        encoded[sof + 4] = 8;
        encoded[sos + 9] = 2;
        let shifted: Vec<u16> = samples.iter().map(|&v| v << 2).collect();
        assert_that!(decode_exactly(&encoded, samples.len()), ok(eq(&shifted)));
    }

    #[rstest]
    #[case::precision_too_high(|s: &mut Vec<u8>| { let p = at(s, 0xC3) + 4; s[p] = 17; }, "frame header")]
    #[case::precision_too_low(|s: &mut Vec<u8>| { let p = at(s, 0xC3) + 4; s[p] = 1; }, "frame header")]
    #[case::five_components(|s: &mut Vec<u8>| { let p = at(s, 0xC3) + 9; s[p] = 5; }, "frame header")]
    #[case::subsampled(|s: &mut Vec<u8>| { let p = at(s, 0xC3) + 11; s[p] = 0x12; }, "subsampled")]
    #[case::components_missing(|s: &mut Vec<u8>| *s = shorten(s, 0xC3, 3), "subsampled")]
    #[case::lossy_frame(|s: &mut Vec<u8>| { let p = at(s, 0xC3) + 1; s[p] = 0xC1; }, "not lossless")]
    #[case::restart_inside_a_row(|s: &mut Vec<u8>| *s = insert(s, 2, &[0xFF, 0xDD, 0, 4, 0, 3]), "split a row")]
    #[case::restart_interval_cut(|s: &mut Vec<u8>| *s = insert(s, 2, &[0xFF, 0xDD, 0, 3, 0]), "truncated")]
    #[case::scan_of_two_components(|s: &mut Vec<u8>| { let p = at(s, 0xDA) + 4; s[p] = 2; }, "single interleaved")]
    #[case::scan_header_cut(|s: &mut Vec<u8>| *s = shorten(s, 0xDA, 1), "single interleaved")]
    #[case::predictor_zero(|s: &mut Vec<u8>| { let p = at(s, 0xDA) + 11; s[p] = 0; }, "scan header")]
    #[case::predictor_eight(|s: &mut Vec<u8>| { let p = at(s, 0xDA) + 11; s[p] = 8; }, "scan header")]
    #[case::point_transform_of_all_bits(|s: &mut Vec<u8>| { let p = at(s, 0xDA) + 13; s[p] = 8; }, "scan header")]
    #[case::end_before_any_scan(|s: &mut Vec<u8>| *s = vec![0xFF, 0xD8, 0xFF, 0xD9, 0, 0], "no scan")]
    fn malformed_headers_are_refused(#[case] change: fn(&mut Vec<u8>), #[case] message: &str) {
        let (samples, mut encoded) = stream();
        change(&mut encoded);
        let err = decode_exactly(&encoded, samples.len()).unwrap_err();
        assert_that!(err.to_string(), contains_substring(message));
    }

    /// A 16x16 mid-grey baseline JPEG (made with FFmpeg's lavfi colour source).
    fn grey_jpeg() -> Vec<u8> {
        include_bytes!("../testdata/grey16.jpg").to_vec()
    }

    #[gtest]
    fn a_lossy_tile_larger_than_declared_is_refused_before_decoding() {
        let jpeg = grey_jpeg();
        let (samples, row) = decode_baseline(&jpeg, 16, 16).unwrap();
        expect_that!(row, eq(48));
        expect_that!(samples.len(), eq(16 * 16 * 3));
        // FFmpeg's RGB to YCbCr and back leaves mid-grey within a few levels.
        expect_that!(samples.iter().all(|&v| v.abs_diff(128) <= 4), eq(true));
        expect_that!(decode_baseline(&jpeg, 8, 16), err(anything()));
        expect_that!(decode_baseline(&jpeg, 16, 8), err(anything()));
        // A tile smaller than declared decodes; the DNG reader then finds it short.
        expect_that!(decode_baseline(&jpeg, 32, 32), ok(anything()));
    }
}
