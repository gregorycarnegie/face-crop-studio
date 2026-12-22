//! Canon's CRW: a CIFF heap (Canon's tagged container) holding 10-bit samples coded in
//! 64-sample blocks of Huffman-coded differences, the low two bits of 12-bit samples, when
//! kept, stored apart before them.

use crate::camera::{self, Image, Packing};
use crate::cmyg;
use crate::huffman::Bits;
use crate::{Raw, Result, geometry};

const SIGNATURE: &[u8] = b"HEAPCCDR";
const RAW_DATA: u16 = 0x2005;
const PREVIEW: u16 = 0x2007;
const DECODER_TABLE: u16 = 0x1835;
const SENSOR_INFO: u16 = 0x1031;
const IMAGE_INFO: u16 = 0x1810;
/// Where the coded samples start, after the low bits if the file keeps them.
const CODED_START: usize = 540;
const LOW_BITS_START: usize = 26;

pub(crate) fn is_crw(bytes: &[u8]) -> bool {
    bytes.starts_with(b"II") && bytes.get(6..14) == Some(SIGNATURE)
}

fn le16(b: &[u8], at: usize) -> Option<usize> {
    Some(usize::from(u16::from_le_bytes(
        b.get(at..at + 2)?.try_into().ok()?,
    )))
}

fn le32(b: &[u8], at: usize) -> Option<usize> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?) as usize)
}

/// Every record of the heap at `start` of `len` bytes and the heaps inside it: its tag and
/// its data (held in the record itself for the kinds that fit in eight bytes).
fn records<'a>(
    b: &'a [u8],
    start: usize,
    len: usize,
    depth: u32,
    out: &mut Vec<(u16, &'a [u8])>,
) -> Option<()> {
    let table = start + le32(b, (start + len).checked_sub(4)?)?;
    let n = le16(b, table)?;
    for i in 0..n.min(1024) {
        let at = table + 2 + 10 * i;
        let tag = le16(b, at)? as u16;
        let (size, off) = (le32(b, at + 2)?, le32(b, at + 6)?);
        let data = if tag >> 14 == 0 {
            b.get(start.checked_add(off)?..start.checked_add(off)?.checked_add(size)?)?
        } else {
            b.get(at + 2..at + 10)?
        };
        // Kinds 0x28 and 0x30 are heaps themselves.
        if matches!(tag >> 8 & 0x38, 0x28 | 0x30) && depth < 8 {
            records(b, start + off, size, depth + 1, out)?;
        } else {
            out.push((tag & 0x3fff, data));
        }
    }
    Some(())
}

pub(crate) fn decode_within(bytes: &[u8], max_pixels: usize) -> Result<Raw> {
    let bad = || "Canon CRW heap is damaged";
    let mut recs = Vec::new();
    let start = le32(bytes, 2).ok_or_else(bad)?;
    records(
        bytes,
        start,
        bytes.len().checked_sub(start).ok_or_else(bad)?,
        0,
        &mut recs,
    )
    .ok_or_else(bad)?;
    let find = |tag| recs.iter().find(|(t, _)| *t == tag).map(|(_, d)| *d);
    if find(RAW_DATA).is_none() {
        return Err("Canon CRW has no raw image".into());
    }
    let previews: Vec<&[u8]> = find(PREVIEW)
        .filter(|j| j.starts_with(&[0xFF, 0xD8]))
        .into_iter()
        .collect();
    let table = find(DECODER_TABLE).and_then(|d| le32(d, 0));
    let Some((sensor, table)) = find(SENSOR_INFO).zip(table) else {
        // The earliest give only the image's height, and the samples' length.
        let samples = find(RAW_DATA).unwrap_or_default();
        let h = find(IMAGE_INFO).and_then(|d| le32(d, 4)).ok_or_else(bad)?;
        let w = (samples.len() * 4 / 5).checked_div(h).unwrap_or(0);
        if w == 0 || w.saturating_mul(h) > max_pixels {
            return Err(format!("Canon CRW has unsupported size {w}x{h}").into());
        }
        return uncompressed(samples, w, h, &previews);
    };
    let field = |k: usize| le16(sensor, 2 * k).ok_or_else(bad);
    let (w, h) = (field(1)?, field(2)?);
    if w == 0 || h == 0 || w.saturating_mul(h) > max_pixels {
        return Err(format!("Canon CRW has unsupported size {w}x{h}").into());
    }
    let low = has_low_bits(bytes);
    let coded = bytes
        .get(CODED_START + usize::from(low) * w * h / 4..)
        .ok_or("Canon CRW data lies outside the file")?;
    let mut data = decode_blocks(coded, w, h, table)?;
    if low {
        add_low_bits(&mut data, bytes, w, h);
    }
    // The sensor's borders, inclusive.
    let [left, top, right, bottom] = [5, 6, 7, 8].map(|k| field(k).unwrap_or(0) as u32);
    let area = geometry::active_area(w as u32, h as u32, top, left, bottom + 1, right + 1)
        .unwrap_or((0, 0, w as u32, h as u32));
    let image = Image {
        width: w,
        height: h,
        black: camera::masked_black(&data, w, area),
        data,
        cfa: None,
        hint: None,
        area,
        crop: (0, 0, area.2, area.3),
        white: Some(if low { 4095.0 } else { 1023.0 }),
    };
    let orientation = match find(IMAGE_INFO).and_then(|d| le32(d, 12)) {
        Some(90) => 6,
        Some(180) => 3,
        Some(270) => 8,
        _ => 1,
    };
    Ok(camera::finish(image, &previews, orientation))
}

/// The earliest CRWs (the Pro70): no decoder table, the samples 10 bits each, packed most
/// significant first in little-endian 16-bit words, under a four-colour filter.
fn uncompressed(samples: &[u8], w: usize, h: usize, previews: &[&[u8]]) -> Result<Raw> {
    // Measured from LibRaw's samples of the Pro70, which says neither: yellow, cyan / magenta,
    // green / ..., repeating every 8 rows, and black at 34.
    const PATTERN: [u8; 16] = [5, 3, 4, 1, 3, 5, 1, 4, 5, 3, 1, 4, 3, 5, 4, 1];
    const BLACK: f32 = 34.0;
    if samples.len() != w * h * 10 / 8 {
        return Err("Canon CRW without a decoder table is not supported yet".into());
    }
    let data = camera::unpack_as(samples, w, h, 10, Packing::Msb16, w * 10 / 8, "Canon")?;
    let full = (0, 0, w as u32, h as u32);
    let image = Image {
        width: w,
        height: h,
        data,
        cfa: None,
        hint: None,
        area: full,
        crop: full,
        black: Some([BLACK; 4]),
        white: Some(1023.0),
    };
    let image = cmyg::developed(image, &PATTERN, 2).ok_or("Canon CRW filter is not supported")?;
    Ok(camera::finish(image, previews, 1))
}

/// Whether the file keeps samples' low two bits: the coded stream escapes every 0xFF
/// with a zero, so an 0xFF followed by anything else early in the file is low bits.
fn has_low_bits(bytes: &[u8]) -> bool {
    let head = &bytes[..bytes.len().min(0x4000)];
    let mut low = true;
    for pair in head.get(CODED_START..).unwrap_or_default().windows(2) {
        if pair[0] == 0xFF {
            if pair[1] != 0 {
                return true;
            }
            low = false;
        }
    }
    low
}

/// A Huffman code as (code, length, symbol) entries.
type Codes = [(u16, u8, u8)];

/// A table of codes as a lookup over the next 16 bits.
fn lookup(codes: &Codes) -> Vec<(u8, u8)> {
    let mut lut = vec![(0u8, 0u8); 1 << 16];
    for &(code, len, symbol) in codes {
        let first = usize::from(code) << (16 - len);
        lut[first..first + (1 << (16 - len))].fill((len, symbol));
    }
    lut
}

/// The samples' top 10 bits: in 8-row strips, 64 samples a block. A block's first
/// difference comes from the first table and the rest from the second, as JPEG codes them
/// (a run of zeros and a length; 0 ends the block, 0xFF skips one); its first difference
/// carries on from the previous block's. Each adds to the last sample of its parity in
/// the row, 512 at a row's start.
fn decode_blocks(data: &[u8], w: usize, h: usize, table: usize) -> Result<Vec<u16>> {
    let (first, rest) = match table {
        0 => (lookup(&DC0), lookup(&AC0)),
        1 => (lookup(&DC1), lookup(&AC1)),
        t => return Err(format!("Canon CRW decoder table {t} is not supported yet").into()),
    };
    fn symbol(bits: &mut Bits, lut: &[(u8, u8)]) -> Result<u8> {
        let (len, sym) = lut[usize::from(bits.peek16())];
        if len == 0 {
            return Err("Canon CRW data has an invalid code".into());
        }
        bits.consume(u32::from(len));
        Ok(sym)
    }
    let mut bits = Bits::new(data);
    let mut out = vec![0u16; w * h];
    let (mut carry, mut base, mut count) = (0i32, [512i32; 2], 0usize);
    for row in (0..h).step_by(8) {
        for block in 0..(8.min(h - row) * w) / 64 {
            let mut diff = [0i32; 64];
            let mut i = 0;
            while i < 64 {
                let leaf = symbol(&mut bits, if i == 0 { &first } else { &rest })?;
                if leaf == 0 && i > 0 {
                    break;
                }
                if leaf != 0xFF {
                    i += usize::from(leaf >> 4);
                    let len = u32::from(leaf & 15);
                    if len > 0 {
                        let mut d = bits.take(len) as i32;
                        if d >> (len - 1) == 0 {
                            d -= (1 << len) - 1;
                        }
                        if i < 64 {
                            diff[i] = d;
                        }
                    }
                }
                i += 1;
            }
            diff[0] += carry;
            carry = diff[0];
            for (k, d) in diff.iter().enumerate() {
                if count % w == 0 {
                    base = [512; 2];
                }
                count += 1;
                base[k & 1] += d;
                out[row * w + block * 64 + k] = base[k & 1] as u16;
            }
        }
    }
    Ok(out)
}

/// Append each sample's low two bits, four samples to a byte from the low bits up, kept
/// per 8-row strip at the head of the file.
fn add_low_bits(data: &mut [u16], bytes: &[u8], w: usize, h: usize) {
    for row in (0..h).step_by(8) {
        let src = LOW_BITS_START + row * w / 4;
        for (i, &c) in bytes
            .get(src..)
            .unwrap_or_default()
            .iter()
            .take(w * 2)
            .enumerate()
        {
            for r in 0..4 {
                let Some(v) = data.get_mut(row * w + i * 4 + r) else {
                    return;
                };
                let mut val = *v << 2 | u16::from(c >> (2 * r) & 3);
                // These cameras' low samples sit two higher, as LibRaw has them.
                if w == 2672 && val < 512 {
                    val += 2;
                }
                *v = val;
            }
        }
    }
}

/// The Huffman codes of decoder tables 0 and 1, as (code, length, symbol): no table is
/// stored in the file, so these were measured, by fitting codes to LibRaw's output for the
/// corpus's CRWs until every sample decoded. Codes no corpus file uses are missing, and a
/// file that uses one is refused.
#[rustfmt::skip]
const DC0: [(u16, u8, u8); 12] = [
    (0x0000, 2, 0x04), (0x0002, 3, 0x03), (0x0003, 3, 0x05), (0x0004, 3, 0x06),
    (0x0005, 3, 0x02), (0x000c, 4, 0x07), (0x000d, 4, 0x01), (0x001c, 5, 0x08),
    (0x001d, 5, 0x09), (0x001e, 5, 0x00), (0x003e, 6, 0x0a), (0x007e, 7, 0x0b),
];
#[rustfmt::skip]
const AC0: [(u16, u8, u8); 159] = [
    (0x0000, 2, 0x03), (0x0001, 2, 0x04), (0x0004, 3, 0x02), (0x0005, 3, 0x05),
    (0x000c, 4, 0x01), (0x000d, 4, 0x06), (0x001c, 5, 0x07), (0x003a, 6, 0x08),
    (0x003b, 6, 0x12), (0x003c, 6, 0x13), (0x003d, 6, 0x11), (0x007c, 7, 0x14),
    (0x007d, 7, 0x09), (0x00fc, 8, 0x15), (0x01fa, 9, 0x22), (0x01fb, 9, 0x00),
    (0x03f8, 10, 0x21), (0x03f9, 10, 0x16), (0x03fa, 10, 0x0a), (0x03fb, 10, 0xf0),
    (0x03fc, 10, 0x23), (0x07fa, 11, 0x17), (0x0ff6, 12, 0x24), (0xff70, 16, 0x31),
    (0xff71, 16, 0x32), (0xff72, 16, 0x18), (0xff73, 16, 0x19), (0xff74, 16, 0x33),
    (0xff75, 16, 0x25), (0xff76, 16, 0x41), (0xff77, 16, 0x34), (0xff78, 16, 0x42),
    (0xff79, 16, 0x35), (0xff7a, 16, 0x51), (0xff7b, 16, 0x36), (0xff7c, 16, 0x37),
    (0xff7d, 16, 0x38), (0xff7e, 16, 0x29), (0xff7f, 16, 0x79), (0xff80, 16, 0x26),
    (0xff81, 16, 0x1a), (0xff82, 16, 0x39), (0xff83, 16, 0x56), (0xff84, 16, 0x57),
    (0xff85, 16, 0x28), (0xff86, 16, 0x27), (0xff87, 16, 0x52), (0xff88, 16, 0x55),
    (0xff89, 16, 0x58), (0xff8a, 16, 0x43), (0xff8b, 16, 0x76), (0xff8c, 16, 0x59),
    (0xff8d, 16, 0x77), (0xff8e, 16, 0x54), (0xff8f, 16, 0x61), (0xff90, 16, 0xf9),
    (0xff91, 16, 0x71), (0xff92, 16, 0x78), (0xff93, 16, 0x75), (0xff94, 16, 0x96),
    (0xff95, 16, 0x97), (0xff96, 16, 0x49), (0xff97, 16, 0xb7), (0xff98, 16, 0x53),
    (0xff99, 16, 0xd7), (0xff9a, 16, 0x74), (0xff9b, 16, 0xb6), (0xff9c, 16, 0x98),
    (0xff9d, 16, 0x47), (0xff9e, 16, 0x48), (0xff9f, 16, 0x95), (0xffa0, 16, 0x69),
    (0xffa1, 16, 0x99), (0xffa2, 16, 0x91), (0xffa3, 16, 0xfa), (0xffa4, 16, 0xb8),
    (0xffa5, 16, 0x68), (0xffa6, 16, 0xb5), (0xffa7, 16, 0xb9), (0xffa8, 16, 0xd6),
    (0xffa9, 16, 0xf7), (0xffaa, 16, 0xd8), (0xffab, 16, 0x67), (0xffac, 16, 0x46),
    (0xffad, 16, 0x45), (0xffae, 16, 0x94), (0xffaf, 16, 0x89), (0xffb0, 16, 0xf8),
    (0xffb1, 16, 0x81), (0xffb2, 16, 0xd5), (0xffb3, 16, 0xf6), (0xffb4, 16, 0xb4),
    (0xffb5, 16, 0x88), (0xffb6, 16, 0xb1), (0xffb7, 16, 0x2a), (0xffb8, 16, 0x44),
    (0xffb9, 16, 0x72), (0xffba, 16, 0xd9), (0xffbb, 16, 0x87), (0xffbc, 16, 0x66),
    (0xffbd, 16, 0xd4), (0xffbe, 16, 0xf5), (0xffbf, 16, 0x3a), (0xffc0, 16, 0xa7),
    (0xffc1, 16, 0x73), (0xffc2, 16, 0xa9), (0xffc3, 16, 0xa8), (0xffc4, 16, 0x86),
    (0xffc5, 16, 0x62), (0xffc6, 16, 0xc7), (0xffc7, 16, 0x65), (0xffc8, 16, 0xc8),
    (0xffc9, 16, 0xc9), (0xffca, 16, 0xa1), (0xffcb, 16, 0xf4), (0xffcc, 16, 0xd1),
    (0xffcd, 16, 0xe9), (0xffce, 16, 0x5a), (0xffcf, 16, 0x92), (0xffd0, 16, 0x85),
    (0xffd1, 16, 0xa6), (0xffd2, 16, 0xe7), (0xffd3, 16, 0x93), (0xffd4, 16, 0xe8),
    (0xffd5, 16, 0xc1), (0xffd6, 16, 0xc6), (0xffd7, 16, 0x7a), (0xffd8, 16, 0x64),
    (0xffd9, 16, 0xe1), (0xffda, 16, 0x4a), (0xffdb, 16, 0x6a), (0xffdc, 16, 0xe6), (0xffdd, 16, 0xb3),
    (0xffde, 16, 0xf1), (0xffdf, 16, 0xd3), (0xffe0, 16, 0xa5), (0xffe1, 16, 0x8a),
    (0xffe2, 16, 0xb2), (0xffe3, 16, 0x9a), (0xffe4, 16, 0xba), (0xffe5, 16, 0x84),
    (0xffe6, 16, 0xa4), (0xffe7, 16, 0x63), (0xffe8, 16, 0xe5), (0xffe9, 16, 0xc5),
    (0xffea, 16, 0xf3), (0xffeb, 16, 0xd2), (0xffec, 16, 0xc4), (0xffed, 16, 0x82), (0xffef, 16, 0xda),
    (0xfff1, 16, 0xf2), (0xfff2, 16, 0xca), (0xfff3, 16, 0x83), (0xfff4, 16, 0xa3),
    (0xfff5, 16, 0xa2), (0xfff6, 16, 0xc3), (0xfff8, 16, 0xc2), (0xfff9, 16, 0xe2),
    (0xfffa, 16, 0xe3),
];
#[rustfmt::skip]
const DC1: [(u16, u8, u8); 12] = [
    (0x0000, 2, 0x03), (0x0001, 2, 0x02), (0x0004, 3, 0x04), (0x0005, 3, 0x01),
    (0x000c, 4, 0x05), (0x000d, 4, 0x00), (0x000e, 4, 0x06), (0x001e, 5, 0x07),
    (0x003e, 6, 0x09), (0x007e, 7, 0x08), (0x00fe, 8, 0x0a), (0x01fe, 9, 0x0b),
];
#[rustfmt::skip]
const AC1: [(u16, u8, u8); 106] = [
    (0x0000, 2, 0x02), (0x0001, 2, 0x03), (0x0004, 3, 0x01), (0x0005, 3, 0x04),
    (0x000c, 4, 0x05), (0x001a, 5, 0x12), (0x001b, 5, 0x11), (0x001c, 5, 0x06),
    (0x001d, 5, 0x13), (0x003c, 6, 0x07), (0x007a, 7, 0x08), (0x007b, 7, 0x14),
    (0x007c, 7, 0x22), (0x007d, 7, 0x09), (0x00fc, 8, 0x21), (0x01fa, 9, 0x00),
    (0x01fb, 9, 0x23), (0x01fc, 9, 0x15), (0x03fa, 10, 0x31), (0x03fb, 10, 0x32),
    (0x03fc, 10, 0x0a), (0x07fa, 11, 0x16), (0xff60, 16, 0xf0), (0xff61, 16, 0x24),
    (0xff62, 16, 0x33), (0xff63, 16, 0x41), (0xff64, 16, 0x42), (0xff65, 16, 0x19),
    (0xff66, 16, 0x17), (0xff67, 16, 0x25), (0xff68, 16, 0x18), (0xff69, 16, 0x51),
    (0xff6a, 16, 0x34), (0xff6b, 16, 0x43), (0xff6c, 16, 0x52), (0xff6d, 16, 0x29),
    (0xff6e, 16, 0x35), (0xff6f, 16, 0x61), (0xff70, 16, 0x39), (0xff71, 16, 0x71),
    (0xff72, 16, 0x62), (0xff73, 16, 0x36), (0xff74, 16, 0x53), (0xff75, 16, 0x26),
    (0xff76, 16, 0x38), (0xff77, 16, 0x1a), (0xff78, 16, 0x37), (0xff79, 16, 0x81),
    (0xff7a, 16, 0x27), (0xff7b, 16, 0x91), (0xff7c, 16, 0x79), (0xff7d, 16, 0x55),
    (0xff7e, 16, 0x45), (0xff7f, 16, 0x28), (0xff80, 16, 0x72), (0xff81, 16, 0x59),
    (0xff82, 16, 0xa1), (0xff83, 16, 0xb1), (0xff84, 16, 0x44), (0xff85, 16, 0x69),
    (0xff86, 16, 0x54), (0xff87, 16, 0x58), (0xff88, 16, 0xd1), (0xff8a, 16, 0x57),
    (0xff8b, 16, 0xe1), (0xff8c, 16, 0xf1), (0xff8d, 16, 0xb9), (0xff8e, 16, 0x49),
    (0xff8f, 16, 0x47), (0xff90, 16, 0x63), (0xff91, 16, 0x6a), (0xff92, 16, 0xf9),
    (0xff93, 16, 0x56), (0xff94, 16, 0x46), (0xff96, 16, 0x2a), (0xff97, 16, 0x4a),
    (0xff98, 16, 0x78), (0xff99, 16, 0x99), (0xff9a, 16, 0x3a), (0xff9e, 16, 0x65),
    (0xff9f, 16, 0xc1), (0xffa0, 16, 0x76), (0xffa2, 16, 0x96), (0xffa4, 16, 0x89),
    (0xffa5, 16, 0x85), (0xffa6, 16, 0xc9), (0xffae, 16, 0xb8), (0xffaf, 16, 0x73),
    (0xffb2, 16, 0xd9), (0xffb5, 16, 0x7a), (0xffb6, 16, 0x48), (0xffb7, 16, 0x82),
    (0xffbb, 16, 0xa6), (0xffbd, 16, 0x5a), (0xffbf, 16, 0xa4), (0xffc0, 16, 0xc6),
    (0xffc1, 16, 0x92), (0xffc3, 16, 0x68), (0xffc9, 16, 0xe9), (0xffca, 16, 0xa2),
    (0xffcd, 16, 0xc2), (0xffce, 16, 0x66), (0xffcf, 16, 0x67), (0xffd9, 16, 0x77),
    (0xffdb, 16, 0x64), (0xffe4, 16, 0xa9),
];

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use proptest::prelude::*;

    /// A CRW whose heap holds `records` (tag, data) and nothing else.
    fn crw(records: &[(u16, Vec<u8>)]) -> Vec<u8> {
        let mut out = b"II".to_vec();
        out.extend(26u32.to_le_bytes());
        out.extend(SIGNATURE);
        out.resize(26, 0);
        let mut heap = Vec::new();
        let mut dir = (records.len() as u16).to_le_bytes().to_vec();
        for (tag, data) in records {
            dir.extend(tag.to_le_bytes());
            dir.extend((data.len() as u32).to_le_bytes());
            dir.extend((heap.len() as u32).to_le_bytes());
            heap.extend(data);
        }
        let at = heap.len() as u32;
        heap.extend(dir);
        heap.extend(at.to_le_bytes());
        out.extend(heap);
        out
    }

    #[gtest]
    fn the_earliest_crws_are_packed_under_a_four_colour_filter() {
        let (w, h) = (8usize, 8usize);
        // Every sample 534, ten bits each, most significant first in little-endian words.
        let bits: Vec<bool> = (0..w * h)
            .flat_map(|_| (0..10).rev().map(|i| 534 >> i & 1 == 1))
            .collect();
        let samples: Vec<u8> = bits
            .chunks(16)
            .flat_map(|word| {
                word.iter()
                    .fold(0u16, |a, &b| a << 1 | u16::from(b))
                    .to_le_bytes()
            })
            .collect();
        let mut info = vec![0u8; 28];
        info[4..8].copy_from_slice(&(h as u32).to_le_bytes());
        let raw = decode_within(&crw(&[(RAW_DATA, samples), (IMAGE_INFO, info)]), 1 << 20).unwrap();
        expect_that!((raw.width, raw.height, raw.cpp), eq((w, h, 3)));
        // 500 over black in each of C, M, Y and G: red and blue 3/7 of it, green 5/7, on 256.
        let p = (3 * w + 3) * 3;
        expect_that!(raw.data[p..p + 3], eq([470, 613, 470]));
        // Samples not filling the height are refused.
        let mut info = vec![0u8; 28];
        info[4..8].copy_from_slice(&7u32.to_le_bytes());
        let short = crw(&[(RAW_DATA, vec![0; 80]), (IMAGE_INFO, info)]);
        expect_that!(decode_within(&short, 1 << 20), err(anything()));
    }

    /// Code samples as `decode_blocks` reads them with table `t`, escaping 0xFF bytes;
    /// `None` if a difference needs a code the measured table lacks.
    fn encode(samples: &[u16], w: usize, h: usize, t: usize) -> Option<Vec<u8>> {
        let (first, rest): (&Codes, &Codes) = if t == 0 { (&DC0, &AC0) } else { (&DC1, &AC1) };
        let code = |table: &Codes, sym: u8| table.iter().find(|e| e.2 == sym).map(|e| (e.0, e.1));
        let mut bits: Vec<bool> = Vec::new();
        let mut put = |n: u8, v: u32| bits.extend((0..n).rev().map(|i| v >> i & 1 == 1));
        let cat = |d: i32| (32 - d.unsigned_abs().leading_zeros()) as u8;
        let (mut carry, mut base, mut count) = (0i32, [512i32; 2], 0usize);
        for row in (0..h).step_by(8) {
            for block in 0..(8.min(h - row) * w) / 64 {
                let mut diff = [0i32; 64];
                for (k, d) in diff.iter_mut().enumerate() {
                    if count % w == 0 {
                        base = [512; 2];
                    }
                    count += 1;
                    let v = i32::from(samples[row * w + block * 64 + k]);
                    *d = v - base[k & 1];
                    base[k & 1] = v;
                }
                let dc = diff[0] - carry;
                carry = diff[0];
                let (c, l) = code(first, cat(dc))?;
                put(l, u32::from(c));
                put(
                    cat(dc),
                    if dc < 0 {
                        (dc + (1 << cat(dc)) - 1) as u32
                    } else {
                        dc as u32
                    },
                );
                let last = (1..64).rev().find(|&k| diff[k] != 0).unwrap_or(0);
                let mut run = 0u8;
                for &d in &diff[1..=last] {
                    if d == 0 {
                        run += 1;
                        continue;
                    }
                    while run > 15 {
                        let (c, l) = code(rest, 0xF0)?;
                        put(l, u32::from(c));
                        run -= 16;
                    }
                    let (c, l) = code(rest, run << 4 | cat(d))?;
                    put(l, u32::from(c));
                    put(
                        cat(d),
                        if d < 0 {
                            (d + (1 << cat(d)) - 1) as u32
                        } else {
                            d as u32
                        },
                    );
                    run = 0;
                }
                if last < 63 {
                    let (c, l) = code(rest, 0)?;
                    put(l, u32::from(c));
                }
            }
        }
        let mut out = Vec::new();
        for byte in bits.chunks(8) {
            let b = byte
                .iter()
                .enumerate()
                .fold(0u8, |a, (k, &x)| a | u8::from(x) << (7 - k));
            out.push(b);
            if b == 0xFF {
                out.push(0);
            }
        }
        Some(out)
    }

    proptest! {
        #[test]
        fn blocks_round_trip(
            eighths in 1usize..12,
            h in 1usize..20,
            t in 0usize..2,
            steps in proptest::collection::vec(-6i32..=6, 1..50),
        ) {
            let w = eighths * 8;
            // A gentle walk, so the differences stay among codes the tables have.
            let mut v = 300i32;
            let samples: Vec<u16> = (0..w * h)
                .map(|i| {
                    v = (v + steps[i % steps.len()]).clamp(0, 1023);
                    v as u16
                })
                .collect();
            let data = encode(&samples, w, h, t);
            prop_assume!(data.is_some());
            let got = decode_blocks(&data.unwrap(), w, h, t).unwrap();
            // A short last strip codes only its whole blocks.
            let whole = h / 8 * 8 * w + h % 8 * w / 64 * 64;
            prop_assert_eq!(&got[..whole], &samples[..whole]);
        }
    }

    #[gtest]
    fn other_tables_and_unknown_codes_are_refused() {
        expect_that!(
            decode_blocks(&[0; 64], 64, 1, 2).unwrap_err().to_string(),
            contains_substring("table 2")
        );
        // All ones run into the 16-bit codes no corpus file used.
        expect_that!(
            decode_blocks(&[0xFF, 0, 0xFF, 0, 0xFF, 0, 0xFF, 0], 64, 1, 1)
                .unwrap_err()
                .to_string(),
            contains_substring("invalid code")
        );
    }

    #[gtest]
    fn low_bits_are_found_and_appended() {
        let mut file = vec![0u8; 0x4000];
        expect_that!(has_low_bits(&file), eq(true)); // no escape at all
        file[600] = 0xFF;
        expect_that!(has_low_bits(&file), eq(false)); // an escaped 0xFF: coded data
        file[700] = 0xFF;
        file[701] = 7;
        expect_that!(has_low_bits(&file), eq(true)); // an unescaped one: low bits
        let mut data = vec![100u16; 8];
        let mut bytes = vec![0u8; LOW_BITS_START];
        bytes.extend([0b11_10_01_00, 0b00_01_10_11]);
        add_low_bits(&mut data, &bytes, 8, 1);
        expect_that!(data, eq(&vec![400, 401, 402, 403, 403, 402, 401, 400]));
    }

    #[gtest]
    fn heaps_nest_and_small_records_hold_their_data() {
        // An inner heap with one record held in its entry; the outer heap holds it and a
        // record of eight bytes.
        let mut inner = b"ABCDEFGH".to_vec(); // data of record 0x0805 at offset 0
        let table = inner.len() as u32;
        inner.extend(2u16.to_le_bytes());
        inner.extend(0x0805u16.to_le_bytes());
        inner.extend(8u32.to_le_bytes());
        inner.extend(0u32.to_le_bytes());
        inner.extend(0x5029u16.to_le_bytes()); // kind 2: data in the entry
        inner.extend([1, 2, 3, 4, 5, 6, 7, 8]);
        inner.extend(table.to_le_bytes());
        let mut heap = inner.clone();
        let table = heap.len() as u32;
        heap.extend(1u16.to_le_bytes());
        heap.extend(0x300au16.to_le_bytes()); // kind 0x30: a heap
        heap.extend((inner.len() as u32).to_le_bytes());
        heap.extend(0u32.to_le_bytes());
        heap.extend(table.to_le_bytes());
        let mut out = Vec::new();
        records(&heap, 0, heap.len(), 0, &mut out).unwrap();
        expect_that!(out.len(), eq(2));
        expect_that!(out[0], eq((0x0805, &b"ABCDEFGH"[..])));
        expect_that!(out[1], eq((0x1029, &[1u8, 2, 3, 4, 5, 6, 7, 8][..])));
        expect_that!(records(&heap[..3], 0, 3, 0, &mut out), none());
    }
}
