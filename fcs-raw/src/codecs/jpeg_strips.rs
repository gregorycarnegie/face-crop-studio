//! A baseline JPEG decoded on every core: cut into strips of whole MCU rows, each made a JPEG
//! of its own, which zune-jpeg decodes. Without chroma halved down the image a strip's pixels
//! depend on nothing outside it, so they are exactly those of decoding the whole.
//!
//! A strip can start where a restart marker does. Between markers it can start at any MCU once
//! [`chains`] has found the bit that MCU begins at, by giving its first blocks their DC values
//! outright instead of the differences from blocks the strip does not have.

use crate::bits::chain_runs::{Scan, ac, at, dc, reader};
use crate::bits::chains;
use crate::bits::huffman::Huffman;
use rayon::prelude::*;
use std::sync::Mutex;
use zune_jpeg::{JpegDecoder, zune_core::options::DecoderOptions};

/// Smaller JPEGs decode in a few milliseconds whole.
const WORTHWHILE: usize = if cfg!(fuzzing) { 1 << 9 } else { 1 << 17 };

/// MCU rows to a strip, at least: few enough that a core's cache holds its pixels.
const ROWS: usize = 4;

/// Appends the coded data of the MCUs from one number to another to a JPEG's header.
type Coded<'a> = dyn Fn(usize, usize, &mut Vec<u8>) -> Option<()> + Sync + 'a;

/// The parts of a JPEG a strip of it is made from.
struct Parts<'a> {
    /// Everything before the coded data that decoding it needs.
    head: Vec<u8>,
    /// Where `head` states the height.
    height_at: usize,
    width: usize,
    height: usize,
    /// Of an MCU's blocks, which component each belongs to.
    components: Vec<usize>,
    /// Pixels across an MCU.
    mcu_width: usize,
    /// Each component's DC and AC tables, as their counts and symbols.
    tables: Vec<[&'a [u8]; 2]>,
    /// MCUs between restart markers, or 0.
    interval: usize,
    /// What follows the scan's header.
    coded: &'a [u8],
}

/// What `each` makes of the pixels of `jpeg`, as `options` give RGB ones, in bands of rows that
/// start and end at `cuts`: a value of [`Default`] to a band, which `each` is given with the number
/// of a row and that and the next few rows' pixels, in order. `None` when the JPEG is small,
/// damaged or of a kind strips do not suit, which decoding it whole settles.
pub(crate) fn bands<T: Default + Send>(
    jpeg: &[u8],
    options: DecoderOptions,
    cuts: &[usize],
    each: impl Fn(&mut T, usize, &[u8]) + Sync,
) -> Option<Vec<T>> {
    (jpeg.len() >= WORTHWHILE && !chains::one_pass())
        .then(|| in_bands(jpeg, options, cuts, each))
        .flatten()
}

/// [`bands`] for a JPEG of any size.
fn in_bands<T: Default + Send>(
    jpeg: &[u8],
    options: DecoderOptions,
    cuts: &[usize],
    each: impl Fn(&mut T, usize, &[u8]) + Sync,
) -> Option<Vec<T>> {
    let parts = parts(jpeg)?;
    let across = parts.width.div_ceil(parts.mcu_width);
    let down = parts.height.div_ceil(8);
    // Whether damaged or not, a strip must fail where decoding it all would have carried on.
    let options = options.set_strict_mode(true);
    let row = parts.width * 3;
    // The bands, a strip that can start at every `unit`th MCU row at a time.
    let in_strips = |unit: usize, coded: &Coded<'_>| -> Option<Vec<T>> {
        let rows = unit * ROWS.div_ceil(unit);
        let spare = Mutex::new(Vec::new());
        cuts.par_windows(2)
            .map(|cut| {
                let mut pixels: Vec<u8> = spare.lock().ok()?.pop().unwrap_or_default();
                let mut band = T::default();
                let end = cut[1].div_ceil(8).next_multiple_of(unit).min(down);
                for first in (cut[0] / 8 / unit * unit..end).step_by(rows) {
                    let last = (first + rows).min(end);
                    let (top, bottom) = (first * 8, (last * 8).min(parts.height));
                    let mut jpeg = parts.head.clone();
                    let height = ((bottom - top) as u16).to_be_bytes();
                    jpeg[parts.height_at..][..2].copy_from_slice(&height);
                    coded(first * across, last * across, &mut jpeg)?;
                    jpeg.extend([0xFF, 0xD9]);
                    let mut decoder =
                        JpegDecoder::new_with_options(std::io::Cursor::new(jpeg), options);
                    pixels.resize((bottom - top) * row, 0);
                    decoder.decode_into(&mut pixels).ok()?;
                    let (from, to) = (cut[0].max(top), cut[1].min(bottom));
                    each(
                        &mut band,
                        from,
                        &pixels[(from - top) * row..(to - top) * row],
                    );
                }
                spare.lock().ok()?.push(pixels);
                Some(band)
            })
            .collect()
    };
    if parts.interval > 0 {
        // Only every so many rows starts with a restart marker.
        let unit = parts.interval / gcd(parts.interval, across);
        let intervals = chains::intervals(parts.coded);
        let coded = |from: usize, to: usize, jpeg: &mut Vec<u8>| {
            let (from, to) = (from / parts.interval, to.div_ceil(parts.interval));
            for (i, part) in intervals.get(from..to)?.iter().enumerate() {
                if i > 0 {
                    jpeg.extend([0xFF, 0xD0 + (i as u8 - 1) % 8]);
                }
                let marker = part.windows(2).position(|w| w[0] == 0xFF && w[1] != 0);
                match marker {
                    None => jpeg.extend(*part),
                    // Only the image's end may follow, and only its last interval.
                    Some(at)
                        if from + i + 1 == (across * down).div_ceil(parts.interval)
                            && part[at + 1] == 0xD9 =>
                    {
                        jpeg.extend(&part[..at])
                    }
                    Some(_) => return None,
                }
            }
            Some(())
        };
        // Bands would each decode much of their neighbours.
        return (unit <= 2 * ROWS)
            .then(|| in_strips(unit, &coded))
            .flatten();
    }
    let tables = parts
        .tables
        .iter()
        .map(|pair| {
            let [dc, ac] = pair.map(|t| Huffman::new(t[..16].try_into().ok()?, &t[16..]));
            Some((dc?, ac?))
        })
        .collect::<Option<Vec<_>>>()?;
    let scan = Scan {
        blocks: parts
            .components
            .iter()
            .map(|&c| (&tables[c].0, &tables[c].1))
            .collect(),
    };
    let data = chains::unstuffed(parts.coded);
    let n = scan.blocks.len();
    let total = across * down * n;
    let (diffs, units) = chains::units(&scan, &data, total)?;
    let mut diffs = diffs.iter();
    // Each component's DC value before each row of MCUs.
    let mut levels = vec![0i32; tables.len()];
    let mut starts = Vec::new();
    for mcu in 0..across * down {
        if mcu % across == 0 {
            starts.push(levels.clone());
        }
        for (&c, d) in parts.components.iter().zip(&mut diffs) {
            levels[c] += i32::from(d);
        }
    }
    let coded = |from: usize, to: usize, jpeg: &mut Vec<u8>| {
        let mut out = Writer::new(jpeg);
        let mut bits = reader(&data, units[from]);
        let mut here = units[from];
        let mut levels = starts[from / across].clone();
        for &c in &parts.components {
            let d = dc(&mut bits, &tables[c].0)?;
            // The first block of a component differs from nothing.
            out.dc(d + std::mem::take(&mut levels[c]), parts.tables[c][0])?;
            here = at(&bits);
            if !ac(&mut bits, &tables[c].1) {
                return None;
            }
            out.copy(&data, here, at(&bits));
            here = at(&bits);
        }
        out.copy(
            &data,
            here,
            units.get(to).copied().unwrap_or(data.len() * 8),
        );
        out.finish();
        Some(())
    };
    in_strips(1, &coded)
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Take apart a baseline JPEG of three components in one scan, none halved down the image.
fn parts(jpeg: &[u8]) -> Option<Parts<'_>> {
    let mut head = jpeg.get(..2).filter(|m| *m == [0xFF, 0xD8])?.to_vec();
    let mut tables: [[&[u8]; 4]; 2] = [[&[]; 4]; 2];
    // Height's place in `head`, width, height and components: identifier and blocks across.
    type Frame = (usize, usize, usize, Vec<(u8, usize)>);
    let mut frame: Option<Frame> = None;
    let mut interval = 0;
    let mut pos = 2;
    loop {
        let &[0xFF, marker, l1, l0] = jpeg.get(pos..pos + 4)? else {
            return None;
        };
        let segment = jpeg.get(pos..pos + 2 + usize::from(u16::from_be_bytes([l1, l0])))?;
        pos += segment.len();
        let body = segment.get(4..)?;
        match marker {
            0xC0 if frame.is_none() => {
                let &[8, h1, h0, w1, w0, 3, ref components @ ..] = body else {
                    return None;
                };
                let components = components.as_chunks::<3>().0.iter();
                let components: Vec<_> = components
                    .filter(|c| matches!(c[1], 0x11 | 0x21))
                    .map(|c| (c[0], usize::from(c[1] >> 4)))
                    .collect();
                let size = |a, b| usize::from(u16::from_be_bytes([a, b]));
                (components.len() == 3).then_some(())?;
                frame = Some((head.len() + 5, size(w1, w0), size(h1, h0), components));
            }
            0xC4 => {
                let mut rest = body;
                while let [slot, spec @ ..] = rest {
                    let n: usize = spec.get(..16)?.iter().map(|&c| usize::from(c)).sum();
                    let (class, id) = (usize::from(slot >> 4), usize::from(slot & 15));
                    *tables.get_mut(class)?.get_mut(id)? = spec.get(..16 + n)?;
                    rest = &spec[16 + n..];
                }
            }
            0xDB | 0xE0 | 0xEE => {}
            0xDD => interval = usize::from(u16::from_be_bytes([*body.first()?, *body.get(1)?])),
            0xDA => {
                let (height_at, width, height, components) =
                    frame.filter(|f| f.1 > 0 && f.2 > 0)?;
                let &[3, a, at, b, bt, c, ct, 0, 63, 0] = body else {
                    return None;
                };
                if [a, b, c] != [0, 1, 2].map(|k: usize| components[k].0) {
                    return None;
                }
                head.extend(segment);
                return Some(Parts {
                    head,
                    height_at,
                    width,
                    height,
                    mcu_width: 8 * components.iter().map(|c| c.1).max()?,
                    components: (0..3).flat_map(|k| vec![k; components[k].1]).collect(),
                    tables: [at, bt, ct]
                        .iter()
                        .map(|&t| {
                            let pair = [
                                *tables[0].get(usize::from(t >> 4))?,
                                *tables[1].get(usize::from(t & 15))?,
                            ];
                            pair.iter().all(|t| !t.is_empty()).then_some(pair)
                        })
                        .collect::<Option<Vec<_>>>()?,
                    interval,
                    coded: &jpeg[pos..],
                });
            }
            // Metadata, which no pixel depends on.
            0xE1..=0xEF | 0xFE => continue,
            _ => return None,
        }
        head.extend(segment);
    }
}

/// Bits written after a JPEG's header, stuffed as it has them.
struct Writer<'a> {
    out: &'a mut Vec<u8>,
    /// The last `count` bits, fewer than 8, in the low bits.
    pending: u64,
    count: u32,
}

impl<'a> Writer<'a> {
    fn new(out: &'a mut Vec<u8>) -> Self {
        Self {
            out,
            pending: 0,
            count: 0,
        }
    }

    /// The low `n` bits of `v`, up to 32.
    fn put(&mut self, v: u32, n: u32) {
        self.pending = self.pending << n | u64::from(v) & ((1 << n) - 1);
        self.count += n;
        while self.count >= 8 {
            self.count -= 8;
            let byte = (self.pending >> self.count) as u8;
            self.out.push(byte);
            if byte == 0xFF {
                self.out.push(0);
            }
        }
    }

    /// The difference `d` under the table of `spec`, when it has a code for one so large.
    fn dc(&mut self, d: i32, spec: &[u8]) -> Option<()> {
        let n = 32 - d.unsigned_abs().leading_zeros();
        let place = spec[16..].iter().position(|&s| u32::from(s) == n)?;
        // Codes of a length follow one another, each length from twice where the last ended.
        let (mut code, mut before) = (0, 0);
        for (len, &count) in (1..).zip(&spec[..16]) {
            let count = usize::from(count);
            if place < before + count {
                self.put(code + (place - before) as u32, len);
                let low = if d < 0 { d + (1 << n) - 1 } else { d };
                self.put(low as u32, n);
                return Some(());
            }
            code = (code + count as u32) << 1;
            before += count;
        }
        None
    }

    /// Bits `from..to` of `data`.
    fn copy(&mut self, data: &[u8], mut from: usize, to: usize) {
        while from < to {
            let n = (to - from).min(32);
            let word = data.get(from / 8..).and_then(|d| d.first_chunk::<8>());
            let word = word.copied().unwrap_or_else(|| {
                std::array::from_fn(|i| data.get(from / 8 + i).copied().unwrap_or(0))
            });
            let word = u64::from_be_bytes(word) << (from % 8);
            self.put((word >> (64 - n)) as u32, n as u32);
            from += n;
        }
    }

    /// Fill the last byte with ones.
    fn finish(mut self) {
        self.put(0xFF, (8 - self.count) % 8);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use googletest::prelude::*;
    use proptest::prelude::*;
    use zune_jpeg::zune_core::colorspace::ColorSpace;

    /// Codes of 4 bits for categories 0 to 11, and of 8 for every AC symbol.
    fn specs() -> [Vec<u8>; 2] {
        let counts = |at: usize, n: u8| {
            let mut c = vec![0; 16];
            c[at - 1] = n;
            c
        };
        let ac = (0..=15u8).flat_map(|zeros| (0..=10u8).map(move |n| zeros << 4 | n));
        let ac: Vec<u8> = ac
            .filter(|s| s & 15 != 0 || s >> 4 == 0 || s >> 4 == 15)
            .collect();
        [
            [counts(4, 12), (0..12).collect()].concat(),
            [counts(8, ac.len() as u8), ac].concat(),
        ]
    }

    /// A `w`x`h` JPEG of noise with a restart marker every `interval` MCUs, chroma halved
    /// across if `halved`.
    pub(crate) fn jpeg(w: u16, h: u16, halved: bool, interval: u16, seed: u32) -> Vec<u8> {
        let specs = specs();
        let segment = |marker: u8, body: &[u8]| {
            let len = (body.len() as u16 + 2).to_be_bytes();
            [&[0xFF, marker], &len[..], body].concat()
        };
        let [[h1, h0], [w1, w0]] = [h, w].map(u16::to_be_bytes);
        let luma = if halved { 0x21 } else { 0x11 };
        let mut out = vec![0xFF, 0xD8];
        out.extend(segment(0xE1, b"Exif"));
        out.extend(segment(0xDB, &[&[0][..], &[3; 64]].concat()));
        out.extend(segment(
            0xC0,
            &[8, h1, h0, w1, w0, 3, 1, luma, 0, 2, 0x11, 0, 3, 0x11, 0],
        ));
        out.extend(segment(0xC4, &[&[0][..], &specs[0]].concat()));
        out.extend(segment(0xC4, &[&[0x10][..], &specs[1]].concat()));
        out.extend(segment(0xDD, &interval.to_be_bytes()));
        out.extend(segment(0xDA, &[3, 1, 0, 2, 0, 3, 0, 0, 63, 0]));
        let mut state = seed | 1;
        let mut random = |n: u32| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 8) % n
        };
        let across = usize::from(w).div_ceil(if halved { 16 } else { 8 });
        let blocks: &[usize] = if halved { &[0, 0, 1, 2] } else { &[0, 1, 2] };
        let mut levels = [0i32; 3];
        let mut writer = Writer::new(&mut out);
        for mcu in 0..across * usize::from(h).div_ceil(8) {
            if interval > 0 && mcu > 0 && mcu % usize::from(interval) == 0 {
                writer.finish();
                out.extend([0xFF, 0xD0 + ((mcu / usize::from(interval) - 1) % 8) as u8]);
                writer = Writer::new(&mut out);
                levels = [0; 3];
            }
            for &c in blocks {
                let level = random(600) as i32 - 300;
                writer.dc(level - levels[c], &specs[0]).unwrap();
                levels[c] = level;
                for _ in 0..random(4) {
                    let (zeros, n) = (random(6) as u8, 1 + random(5) as u8);
                    let at = specs[1][16..].iter().position(|&s| s == zeros << 4 | n);
                    writer.put(at.unwrap() as u32, 8);
                    writer.put(random(32), n.into());
                }
                writer.put(0, 8);
            }
        }
        writer.finish();
        out.extend([0xFF, 0xD9]);
        out
    }

    fn whole(jpeg: &[u8], options: DecoderOptions) -> Vec<u8> {
        let mut decoder = JpegDecoder::new_with_options(std::io::Cursor::new(jpeg), options);
        decoder.decode().unwrap()
    }

    fn options() -> DecoderOptions {
        DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB)
    }

    /// The pixels of every band, and that each band's rows came in turn.
    fn in_strips(jpeg: &[u8], cuts: &[usize]) -> Option<Vec<u8>> {
        let bands = in_bands(
            jpeg,
            options(),
            cuts,
            |band: &mut Vec<(usize, Vec<u8>)>, y, rows| band.push((y, rows.to_vec())),
        )?;
        let rows = bands.into_iter().flatten();
        Some(rows.flat_map(|(_, rows)| rows).collect())
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]
        #[test]
        fn bands_hold_the_pixels_of_the_whole(
            w in 17u16..400,
            h in 1u16..400,
            halved in any::<bool>(),
            interval in prop_oneof![Just(0u16), 1u16..60],
            seed in any::<u32>(),
            bands in 1usize..40,
        ) {
            let jpeg = jpeg(w, h, halved, interval, seed);
            let cuts: Vec<usize> = (0..=bands).map(|j| j * usize::from(h) / bands).collect();
            let got = in_strips(&jpeg, &cuts);
            let across = w.div_ceil(if halved { 16 } else { 8 });
            let suits = interval == 0 || interval / gcd(interval.into(), across.into()) as u16 <= 8;
            prop_assert!(got == suits.then(|| whole(&jpeg, options())));
        }
    }

    #[gtest]
    fn a_damaged_or_unsuitable_jpeg_is_left_to_be_decoded_whole() {
        let good = jpeg(300, 200, true, 0, 5);
        expect_that!(in_strips(&good, &[0, 200]), some(anything()));
        expect_that!(in_strips(&good[..good.len() / 2], &[0, 200]), none());
        // Chroma halved down the image too.
        let mut tall = good.clone();
        let frame = tall.windows(2).position(|m| m == [0xFF, 0xC0]).unwrap();
        tall[frame + 11] = 0x22;
        expect_that!(in_strips(&tall, &[0, 200]), none());
        let restarts = jpeg(300, 200, true, 5, 5);
        expect_that!(
            in_strips(&restarts[..restarts.len() / 2], &[0, 200]),
            none()
        );
        expect_that!(in_strips(&good[..100], &[0, 200]), none());
    }
}
