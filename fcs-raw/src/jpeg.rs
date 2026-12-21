//! The JPEG flavours DNG tiles use: lossless (SOF3, T.81 Annex H), decoded here over the
//! verified bit reader, Huffman tables and row reconstruction; and baseline (lossy DNG),
//! handed to zune-jpeg after its size is checked.

use crate::huffman::{Bits, Huffman};
use std::ops::RangeInclusive;

use crate::{Result, tiles};

/// Decode one lossless (SOF3) Huffman JPEG into its samples in stream order: rows of
/// interleaved components. Any precision from 2 to 16 bits; sampling must be 1x1 and the
/// whole image one interleaved scan, as DNG requires. Errors unless the number of samples
/// it holds is in `expected`.
pub(crate) fn decode_lossless(data: &[u8], expected: RangeInclusive<usize>) -> Result<Vec<u16>> {
    let short = || "lossless JPEG is truncated";
    if data.get(0..2) != Some(&[0xFF, 0xD8][..]) {
        return Err("lossless JPEG lacks its start marker".into());
    }
    let mut tables: [Option<Huffman>; 4] = Default::default();
    let mut frame: Option<(u8, usize, usize, usize)> = None; // precision, height, width, components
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
                if comps.len() < n * 3 || comps.chunks(3).take(n).any(|c| c[1] != 0x11) {
                    return Err("lossless JPEG with subsampled components is not supported".into());
                }
                let (h, w) = (u16::from_be_bytes([h1, h0]), u16::from_be_bytes([w1, w0]));
                frame = Some((precision, usize::from(h), usize::from(w), n));
            }
            0xC0..=0xCF if marker != 0xC8 && marker != 0xCC => {
                return Err(format!("JPEG frame type {marker:#X} is not lossless").into());
            }
            0xDD if seg.get(..2) != Some(&[0, 0][..]) => {
                // shortcut: no restart-interval support; add it if a real DNG needs it.
                return Err("lossless JPEG restart intervals are not supported".into());
            }
            0xDA => {
                let (precision, height, width, n) =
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
                let initial = 1u16 << (u32::from(precision) - point_transform - 1);
                return decode_scan(
                    &mut Bits::new(&data[pos.min(data.len())..]),
                    &comp_tables,
                    width,
                    total,
                    predictor,
                    initial,
                    point_transform,
                );
            }
            0xD9 => return Err("lossless JPEG has no scan".into()),
            _ => {} // APPn, COM, DQT and the like
        }
    }
}

fn decode_scan(
    bits: &mut Bits,
    tables: &[&Huffman],
    width: usize,
    total: usize,
    predictor: u8,
    initial: u16,
    point_transform: u32,
) -> Result<Vec<u16>> {
    let n = tables.len();
    let stride = width * n;
    let mut out = vec![0u16; total];
    // A row's differences are decoded first, then its samples rebuilt by the verified
    // `reconstruct_row`; the categories below keep every difference in (-32768, 32768].
    let mut diffs = vec![0i32; stride];
    for row in 0..total / stride.max(1) {
        for (k, slot) in diffs.iter_mut().enumerate() {
            *slot = decode_difference(tables[k % n], bits)?;
        }
        tiles::reconstruct_row(&mut out, row, stride, n, predictor, initial, &diffs);
    }
    if point_transform > 0 {
        out.iter_mut().for_each(|v| *v <<= point_transform);
    }
    Ok(out)
}

/// One Huffman-coded difference, as T.81 Annex H codes it.
fn decode_difference(table: &Huffman, bits: &mut Bits) -> Result<i32> {
    let symbol = table
        .decode_symbol(bits)
        .ok_or("lossless JPEG holds an invalid Huffman code")?;
    Ok(match symbol {
        0 => 0,
        16 => 32768,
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
    // the header's size is held to the tile's before anything is decoded.
    let options = DecoderOptions::default()
        .jpeg_set_out_colorspace(ColorSpace::RGB)
        .set_max_width(tile_w)
        .set_max_height(tile_h);
    let mut decoder = JpegDecoder::new_with_options(std::io::Cursor::new(tile), options);
    let failed = |e| format!("lossy DNG tile: {e:?}");
    decoder.decode_headers().map_err(failed)?;
    let (width, height) = decoder.dimensions().ok_or("lossy DNG tile has no size")?;
    if width > tile_w || height > tile_h {
        return Err("lossy DNG tile is larger than its declared size".into());
    }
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
        let mut sos = vec![comps as u8];
        (0..comps).for_each(|c| sos.extend([c as u8 + 1, 0x00]));
        sos.extend([predictor, 0, 0]);
        segment(0xDA, &sos);

        let mut w = Writer::default();
        let px =
            |row: usize, col: usize, c: usize| i32::from(samples[(row * width + col) * comps + c]);
        for row in 0..height {
            for col in 0..width {
                for c in 0..comps {
                    let predicted = if row == 0 && col == 0 {
                        1 << (precision - 1)
                    } else if row == 0 {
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
                    // Differences are taken modulo 2^16, into (-32768, 32768].
                    let mut diff = (px(row, col, c) - predicted).rem_euclid(65536);
                    if diff > 32768 {
                        diff -= 65536;
                    }
                    let category = 32 - diff.unsigned_abs().leading_zeros();
                    w.put(category, 5);
                    if (1..16).contains(&category) {
                        let extra = if diff > 0 {
                            diff
                        } else {
                            diff + (1 << category) - 1
                        };
                        w.put(extra as u32, category);
                    }
                }
            }
        }
        if w.nbits > 0 {
            w.put((1 << (8 - w.nbits)) - 1, 8 - w.nbits);
        }
        let bytes = w.bytes;
        out.extend(bytes);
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
            decode_lossless(&encoded, samples.len()..=samples.len()),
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
            prop_assert_eq!(decode_lossless(&encoded, samples.len()..=samples.len()).unwrap(), samples);
        }

        /// Arbitrary bytes after a start marker error or decode; they never panic.
        #[test]
        fn lossless_never_panics(tail in proptest::collection::vec(any::<u8>(), 0..256)) {
            let mut data = vec![0xFF, 0xD8];
            data.extend(tail);
            let _ = decode_lossless(&data, 12..=12);
        }
    }

    #[test]
    fn malformed_lossless_errors_instead_of_panicking() {
        let samples = pseudo_random(4 * 3 * 3, 255);
        let encoded = encode(&samples, 4, 3, 8, 1);
        assert!(decode_lossless(&encoded, samples.len() + 1..=samples.len() + 1).is_err());
        // Every cut inside the headers must fail; past them it is truncated entropy data,
        // which decodes to garbage but must still not panic.
        let scan = encoded.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap() + 2 + 12;
        for cut in 0..encoded.len() {
            let result = decode_lossless(&encoded[..cut], samples.len()..=samples.len());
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
        let err = decode_lossless(&stream, 0..=usize::MAX).unwrap_err();
        assert_that!(err.to_string(), contains_substring("more samples"));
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
    }
}
