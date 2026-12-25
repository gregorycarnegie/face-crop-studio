//! Canon's CR3: an ISO base media file whose largest CRX track holds the sensor image,
//! split into four colour planes and one or two tiles. Each tile plane is coded directly
//! (lossless RAW) or after three levels of an integer 5/3 wavelet (C-RAW), by an adaptive
//! Rice coder with a run mode. Written from the libcrx format description (SPEC.md,
//! <https://github.com/kamenlevi/libcrx>, Apache-2.0) and checked against LibRaw's output; no
//! decoder's source was read.

use crate::camera::canon::cr3_lines::Lines;
use crate::camera::canon::cr3_wavelet::Level;
use crate::camera::{self, Image};
use crate::develop::DEFAULT_TONE_CURVE;
use crate::develop::fit;
use crate::tiff::Tiff;
use crate::{Cfa, Error, Raw, Result};
use rayon::prelude::*;

const CANON_UUID: [u8; 16] = [
    0x85, 0xc0, 0xb6, 0x87, 0x82, 0x0f, 0x11, 0xe0, 0x81, 0x11, 0xf4, 0xce, 0x46, 0x2b, 0x6a, 0x48,
];
const ORIENTATION: u16 = 274;
const CANON_SENSOR_INFO: u16 = 0x00e0;
const LEVELS: usize = 3;

pub(crate) fn is_cr3(bytes: &[u8]) -> bool {
    bytes.get(4..12) == Some(b"ftypcrx ")
}

/// The boxes in `bytes`, as (type, payload).
fn boxes(bytes: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    let mut at = 0usize;
    std::iter::from_fn(move || {
        let head = bytes.get(at..at + 8)?;
        let kind: [u8; 4] = head[4..8].try_into().ok()?;
        let (size, h) = match u32::from_be_bytes(head[..4].try_into().ok()?) {
            0 => (bytes.len() - at, 8),
            1 => (
                usize::try_from(u64::from_be_bytes(
                    bytes.get(at + 8..at + 16)?.try_into().ok()?,
                ))
                .ok()?,
                16,
            ),
            s => (s as usize, 8),
        };
        let payload = bytes
            .get(at + h..at.checked_add(size)?)
            .filter(|_| size >= h)?;
        at += size;
        Some((kind, payload))
    })
}

fn child<'a>(bytes: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    boxes(bytes).find(|(k, _)| k == kind).map(|(_, p)| p)
}

fn path<'a>(bytes: &'a [u8], kinds: &[&[u8; 4]]) -> Option<&'a [u8]> {
    kinds.iter().try_fold(bytes, |b, k| child(b, k))
}

fn be16(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes(b.get(at..at + 2)?.try_into().ok()?))
}

fn be32(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

/// Each track's sample entry (its `CRAW` payload, if any) and its sample's bytes.
fn tracks(file: &[u8]) -> Vec<(Option<&[u8]>, &[u8])> {
    let Some(moov) = child(file, b"moov") else {
        return Vec::new();
    };
    boxes(moov)
        .filter(|(k, _)| k == b"trak")
        .filter_map(|(_, trak)| {
            let stbl = path(trak, &[b"mdia", b"minf", b"stbl"])?;
            let craw = child(child(stbl, b"stsd")?.get(8..)?, b"CRAW");
            let stsz = child(stbl, b"stsz")?;
            let size = match be32(stsz, 4)? {
                0 => be32(stsz, 12)?,
                s => s,
            } as usize;
            let at = match child(stbl, b"co64") {
                Some(co) => {
                    usize::try_from(u64::from_be_bytes(co.get(8..16)?.try_into().ok()?)).ok()?
                }
                None => be32(child(stbl, b"stco")?, 8)? as usize,
            };
            Some((craw, file.get(at..at.checked_add(size)?)?))
        })
        .collect()
}

/// CMP1, the image header.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Header {
    v2: bool,
    width: usize,
    height: usize,
    tile_width: usize,
    /// Where red sits: 0 RGGB, 1 GRBG, 2 GBRG, 3 BGGR.
    layout: u8,
    levels: usize,
    headers: usize,
}

fn header(cmp1: &[u8]) -> Result<Header> {
    let short = "CR3 image header is truncated";
    let v2 = match be16(cmp1, 4).ok_or(short)? {
        0x100 => false,
        0x200 => true,
        v => {
            return Err(Error::Unsupported(format!(
                "CR3 codec version {v:#x} is not supported"
            )));
        }
    };
    let field = |at| be32(cmp1, at).map(|v| v as usize).ok_or(short);
    let (width, height, tile_width, tile_height) = (field(8)?, field(12)?, field(16)?, field(20)?);
    let [bits, planes, kind, _] = cmp1
        .get(24..28)
        .ok_or(short)?
        .try_into()
        .map_err(|_| short)?;
    let extended = cmp1.get(32).ok_or(short)? >> 7;
    let levels = usize::from(kind & 15);
    if bits != 14 || planes >> 4 != 4 || kind >> 4 != 0 || extended != 0 || !matches!(levels, 0 | 3)
    {
        return Err(Error::Unsupported(format!(
            "CR3 coding ({bits} bits, planes {planes:#x}, type {kind:#x}) is not supported"
        )));
    }
    if tile_height != height
        || tile_width == 0
        || tile_width > width
        || (width | height | tile_width) % 2 != 0
        || width.div_ceil(tile_width) > 2
    {
        return Err(
            format!("CR3 tiles of {tile_width}x{tile_height} do not fit {width}x{height}").into(),
        );
    }
    Ok(Header {
        v2,
        width,
        height,
        tile_width,
        layout: planes & 3,
        levels,
        headers: field(28)?,
    })
}

/// One subband's bitstream and its quantisation: v1's q, or v2's (qbase, qmult).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Band<'a> {
    data: &'a [u8],
    q: u32,
    qbase: u32,
    qmult: u32,
}

/// A tile's QP table (v2) and its four planes' subbands.
#[derive(Debug, Default, PartialEq)]
struct Tile<'a> {
    qp: &'a [u8],
    planes: Vec<Vec<Band<'a>>>,
}

/// A tile before its data is cut out: (QP table size, extra bytes), and per plane its
/// subbands' (size, unused tail bytes, band).
type Pending<'a> = ((usize, usize), Vec<Vec<(usize, usize, Band<'a>)>>);

/// Read the codestream headers at the start of `sample` and cut its data into subbands.
fn tiles<'a>(sample: &'a [u8], h: &Header) -> Result<Vec<Tile<'a>>> {
    let bad = "CR3 codestream headers are malformed";
    let heads = sample.get(..h.headers).ok_or(bad)?;
    let mut layout: Vec<Pending> = Vec::new();
    let mut at = 0;
    while at + 4 <= heads.len() {
        let marker = be16(heads, at).ok_or(bad)?;
        let len = usize::from(be16(heads, at + 2).ok_or(bad)?);
        if marker == 0 {
            break;
        }
        let head = heads.get(at..at + 4 + len).ok_or(bad)?;
        let size = be32(head, 4).ok_or(bad)? as usize;
        match marker {
            0xff01 | 0xff11 => {
                let qp = if marker == 0xff11 && len == 16 {
                    (
                        be32(head, 12).ok_or(bad)? as usize,
                        usize::from(be16(head, 16).ok_or(bad)?),
                    )
                } else {
                    (0, 0)
                };
                layout.push((qp, Vec::new()));
            }
            0xff02 | 0xff12 => {
                if head.get(8).ok_or(bad)? & 0b110 != 0 {
                    return Err(Error::Unsupported(
                        "CR3 rounded-bits planes are not supported".into(),
                    ));
                }
                layout.last_mut().ok_or(bad)?.1.push(Vec::new());
            }
            0xff03 | 0xff13 => {
                let (q, qbase, qmult, tail) = if marker == 0xff03 {
                    let packed = be32(head, 8).ok_or(bad)?;
                    if packed >> 27 & 1 != 0 {
                        return Err(Error::Unsupported(
                            "CR3 partial subbands are not supported".into(),
                        ));
                    }
                    (packed >> 19 & 0xff, 0, 0, (packed & 0x7ffff) as usize)
                } else {
                    if be16(head, 8).ok_or(bad)? & 0xfff != 0 {
                        return Err(bad.into());
                    }
                    (
                        0,
                        be32(head, 12).ok_or(bad)?,
                        u32::from(be16(head, 10).ok_or(bad)?),
                        usize::from(be16(head, 16).ok_or(bad)?),
                    )
                };
                let band = Band {
                    data: &[],
                    q,
                    qbase,
                    qmult,
                };
                let planes = &mut layout.last_mut().ok_or(bad)?.1;
                planes.last_mut().ok_or(bad)?.push((size, tail, band));
            }
            _ => return Err(format!("CR3 codestream header {marker:#x} is unknown").into()),
        }
        at += 4 + len;
    }
    let bands = if h.levels == 0 { 1 } else { 1 + 3 * LEVELS };
    if layout.len() != h.width.div_ceil(h.tile_width)
        || layout
            .iter()
            .any(|(_, planes)| planes.len() != 4 || planes.iter().any(|p| p.len() != bands))
    {
        return Err(bad.into());
    }
    let mut at = h.headers;
    let mut take = |n: usize| -> Result<&'a [u8]> {
        let bytes = sample
            .get(at..at.saturating_add(n))
            .ok_or("CR3 image data is truncated")?;
        at += n;
        Ok(bytes)
    };
    let mut out = Vec::with_capacity(layout.len());
    for ((qp, extra), planes) in layout {
        let qp = take(qp)?;
        take(extra)?;
        let mut tile = Tile {
            qp,
            planes: Vec::new(),
        };
        for bands in planes {
            let mut plane = Vec::with_capacity(bands.len());
            for (size, tail, band) in bands {
                let data = take(size)?;
                let data = data.get(..size.saturating_sub(tail)).unwrap_or_default();
                plane.push(Band { data, ..band });
            }
            tile.planes.push(plane);
        }
        out.push(tile);
    }
    Ok(out)
}

/// The next line of a band through the proved decoder (camera/canon/cr3_lines.rs): its coefficients.
fn next_line<'b>(lines: &'b mut Lines, base: bool) -> Result<&'b [i32]> {
    let decoded = if base { lines.base() } else { lines.high() };
    if decoded.is_none() {
        return Err("CR3 run passes the end of its line".into());
    }
    if lines.bits.overran() {
        return Err("CR3 subband is truncated".into());
    }
    Ok(&lines.cur[1..=lines.width])
}

/// A whole band, `width` x `height`, each row through `scale(row, coefficients)`, and how many of its lines decoded: on damage the rest are zero.
fn band(
    data: &[u8],
    width: usize,
    height: usize,
    base: bool,
    scale: impl Fn(usize, &mut [i32]),
) -> (Vec<i32>, usize) {
    let mut out = Vec::with_capacity(width * height);
    let Some(mut lines) = Lines::new(data, width) else {
        out.resize(width * height, 0);
        return (out, 0);
    };
    for y in 0..height {
        let Ok(line) = next_line(&mut lines, base) else {
            out.resize(width * height, 0);
            return (out, y);
        };
        out.extend_from_slice(line);
        scale(y, &mut out[y * width..]);
    }
    (out, height)
}

/// The quantiser step for a q parameter (section 7.1).
fn step(q: u32) -> i32 {
    const T: [i32; 6] = [40, 45, 51, 57, 64, 72];
    let (i, e) = ((q % 6) as usize, q / 6);
    if e < 6 {
        T[i] >> (6 - e)
    } else {
        T[i].wrapping_shl(e - 6)
    }
}

/// A v2 tile's QP map: one value per 8 x 2 samples of a tile plane (section 7.3).
fn qp_map(data: &[u8], w: usize, h: usize) -> Result<(Vec<i32>, usize, usize)> {
    let (qw, qh) = (w.div_ceil(8), h.div_ceil(2));
    let (mut map, overran) = crate::camera::canon::cr3_lines::qp_values(data, qw, qh)
        .ok_or_else(|| Error::TooLarge("CR3 QP map is too large".into()))?;
    if overran {
        return Err("CR3 QP table is truncated".into());
    }
    map.iter_mut().for_each(|v| *v = v.wrapping_add(4));
    Ok((map, qw, qh))
}

/// The step tables per wavelet level from a QP map: level 1 one row per map row, level 2
/// and 3 the averages of 2 and 4 rows (C division), rows past the end repeating the last.
fn level_steps(map: &[i32], qw: usize, qh: usize, h: usize) -> Result<[Vec<i32>; LEVELS]> {
    let mut out: [Vec<i32>; LEVELS] = Default::default();
    for (l, table) in out.iter_mut().enumerate() {
        let n = 1usize << l;
        let rows = h.div_ceil(2 << l);
        for y in 0..rows {
            for x in 0..qw {
                let sum: i32 = (0..n)
                    .map(|i| map[(y * n + i).min(qh - 1) * qw + x])
                    .fold(0, i32::wrapping_add);
                let avg = sum / n as i32;
                if avg < 0 {
                    return Err("CR3 QP map is negative".into());
                }
                table.push(step(avg as u32));
            }
        }
    }
    Ok(out)
}

/// The width a stage's samples need for its coefficients at a right seam: the coefficients
/// to reconstruct `m` samples there (section 4.2, rule 1).
fn need(m: usize) -> usize {
    if m % 2 == 1 { m.div_ceil(2) } else { m / 2 + 1 }
}

/// Per level (finest first): the high-pass width (with a left seam's extra column), the
/// low-pass width, and the samples the level's synthesis produces.
fn widths(w: usize, left: bool, right: bool) -> [(usize, usize, usize); LEVELS] {
    let mut n = [w; LEVELS + 1];
    for l in 1..=LEVELS {
        n[l] = n[l - 1].div_ceil(2);
    }
    let mut out = [(0, 0, 0); LEVELS];
    if !right {
        for l in 0..LEVELS {
            out[l] = (n[l] / 2 + usize::from(left), n[l].div_ceil(2), n[l]);
        }
        return out;
    }
    // The least fixed point of section 4.2's need, produce and chain rules.
    let mut produce: [usize; LEVELS] = std::array::from_fn(|l| n[l]);
    loop {
        let needs = produce.map(need);
        let mut changed = false;
        for l in 1..LEVELS {
            if needs[l - 1] > produce[l] {
                produce[l] = needs[l - 1];
                changed = true;
            }
        }
        if !changed {
            for l in 0..LEVELS {
                let low = if l + 1 < LEVELS {
                    2 * needs[l + 1] - 1
                } else {
                    needs[l]
                };
                let made = if l == 0 { w } else { 2 * needs[l] - 1 };
                out[l] = (needs[l] + usize::from(left), low, made);
            }
            return out;
        }
    }
}

/// A sample as the raw stores it, from its value about the middle.
fn stored(v: i32) -> u16 {
    v.saturating_add(8192).clamp(0, 16383) as u16
}

/// A lossless tile plane into its `rows`, and how many of them were good.
fn lossless(data: &[u8], w: usize, rows: Vec<&mut [u16]>) -> usize {
    let Some(mut lines) = Lines::new(data, w) else {
        return 0;
    };
    let count = rows.len();
    for (y, row) in rows.into_iter().enumerate() {
        // Values are 14-bit samples less 8192: a line straying outside is where damage
        // began, though the data runs out only later.
        let Some(line) = next_line(&mut lines, true)
            .ok()
            // Every value looked at, damaged or not: eight at a time.
            .filter(|line| {
                line.iter()
                    .fold(true, |ok, v| ok & (-8192..8192).contains(v))
            })
        else {
            return y;
        };
        for (out, &v) in row.iter_mut().zip(line) {
            *out = stored(v);
        }
    }
    count
}

/// A tile plane into its `rows`, `w` wide, from its subbands, and how many of them are good.
fn tile_plane(
    bands: &[Band],
    w: usize,
    rows: Vec<&mut [u16]>,
    (left, right): (bool, bool),
    steps: Option<&[Vec<i32>; LEVELS]>,
    qw: usize,
) -> usize {
    let h = rows.len();
    let geo = widths(w, left, right);
    let mut m = [h; LEVELS + 1];
    for l in 1..=LEVELS {
        m[l] = m[l - 1].div_ceil(2);
    }
    let extra = usize::from(left);
    // Dequantise row `y` of a band at `level` (1 finest), its first `extra` the neighbour's.
    // shortcut: a right seam's extra columns take the last map column, not the last own
    // column's (section 7.3); they differ only for a two-tile v2 file, and none is known.
    let scale = |b: &Band, level: usize, extra: usize| {
        let Band {
            q, qbase, qmult, ..
        } = *b;
        let times = |part: &mut [i32], by: i32| {
            part.iter_mut().for_each(|v| *v = v.wrapping_mul(by));
        };
        move |y: usize, row: &mut [i32]| {
            let Some(steps) = steps else {
                return times(row, step(q));
            };
            let table = &steps[level - 1];
            let map = &table[y.min(table.len() / qw - 1) * qw..][..qw];
            let by = |x: usize| {
                let s = i64::from(map[x.min(qw - 1)]);
                (i64::from(qbase) + ((s * i64::from(qmult)) >> 3)).clamp(1, 0x168000) as i32
            };
            let (neighbour, own) = row.split_at_mut(extra);
            times(neighbour, by(0));
            for (x, part) in own.chunks_mut(1 << (LEVELS - level)).enumerate() {
                times(part, by(x));
            }
        }
    };
    // The bands are coded apart: LL, then each level's HL, LH and HH, coarsest first.
    let mut parts = vec![(geo[LEVELS - 1].1, m[LEVELS], LEVELS, 0)];
    for l in (1..=LEVELS).rev() {
        let (hw, lw, _) = geo[l - 1];
        let (top, bottom) = (m[l - 1].div_ceil(2), m[l - 1] / 2);
        parts.extend([
            (hw, top, l, extra),
            (lw, bottom, l, 0),
            (hw, bottom, l, extra),
        ]);
    }
    let decoded: Vec<(Vec<i32>, usize)> = parts
        .par_iter()
        .zip(bands)
        .enumerate()
        .map(|(i, (&(width, rows, level, extra), b))| {
            band(b.data, width, rows, i == 0, scale(b, level, extra))
        })
        .collect();
    // A damaged band of a transform spoils every row, so the plane is lost whole.
    if decoded.iter().zip(&parts).any(|(d, part)| d.1 < part.1) {
        return 0;
    }
    let mut decoded = decoded.into_iter().map(|(band, _)| band);
    let mut ll = decoded.next().unwrap_or_default();
    for l in (1..=LEVELS).rev() {
        let (hw, lw, ow) = geo[l - 1];
        let [hl, lh, hh] = [(); 3].map(|()| decoded.next().unwrap_or_default());
        // widths() makes every level fit the next (seam_widths_fit_the_synthesis).
        let bands = [&ll[..], &hl, &lh, &hh];
        let Some(level) = Level::new(bands, (lw, hw), left, (ow, m[l - 1])) else {
            return 0;
        };
        if l == 1 {
            level.store(rows, stored);
            return h;
        }
        ll = level.samples();
    }
    0
}

/// Decode a CR3, refusing images over `max_pixels`.
pub(crate) fn decode_within(bytes: &[u8], max_pixels: usize) -> Result<Raw> {
    let tracks = tracks(bytes);
    let (h, sample) = tracks
        .iter()
        .filter_map(|&(craw, sample)| {
            let cmp1 = child(craw?.get(82..)?, b"CMP1")?;
            Some((header(cmp1), sample))
        })
        // The first of the largest: the R5 and R7 add a second (dual-pixel) track as large.
        .rev()
        .max_by_key(|(h, _)| h.as_ref().map_or(0, |h| h.width * h.height))
        .ok_or("CR3 has no CRX image track")?;
    let h = h?;
    if h.width * h.height > max_pixels {
        return Err(Error::TooLarge(format!(
            "CR3 image of {}x{} is too large",
            h.width, h.height
        )));
    }
    let tiles = tiles(sample, &h)?;
    let mut data = vec![0u16; h.width * h.height];
    let (pw, ph) = (h.width / 2, h.height / 2);
    // Each tile's left edge and width, in plane samples.
    let mut x0 = 0;
    let spans: Vec<(usize, usize)> = tiles
        .iter()
        .map(|_| {
            let tw = (h.tile_width / 2).min(pw - x0);
            x0 += tw;
            (x0 - tw, tw)
        })
        .collect();
    let previews: Vec<&[u8]> = tracks
        .iter()
        .map(|&(_, s)| s)
        .filter(|s| s.starts_with(&[0xff, 0xd8]))
        .collect();
    let previews = fit::Previews::new(&previews, &[], &DEFAULT_TONE_CURVE);
    // Every plane of every tile is coded apart: all decode in parallel, with the preview
    // the colour is fitted to. A pair of image rows first holds a row of each plane of each
    // tile, one after another.
    let mut parts: Vec<Vec<Vec<&mut [u16]>>> = spans
        .iter()
        .map(|_| (0..4).map(|_| Vec::with_capacity(ph)).collect())
        .collect();
    for mut pair in data.chunks_exact_mut(2 * h.width) {
        for (planes, &(_, tw)) in parts.iter_mut().zip(&spans) {
            for plane in planes {
                let (row, rest) = pair.split_at_mut(tw);
                plane.push(row);
                pair = rest;
            }
        }
    }
    let (good, ()) = rayon::join(
        || {
            tiles
                .par_iter()
                .zip(parts)
                .enumerate()
                .map(|(t, (tile, parts))| -> Result<usize> {
                    let tw = spans[t].1;
                    let seams = (t > 0, t + 1 < tiles.len());
                    let qp = if h.v2 && h.levels > 0 {
                        let (map, qw, qh) = qp_map(tile.qp, tw, ph)?;
                        Some((level_steps(&map, qw, qh, ph)?, qw))
                    } else {
                        None
                    };
                    let good = tile.planes.par_iter().zip(parts).map(|(bands, rows)| {
                        if h.levels == 0 {
                            return lossless(bands[0].data, tw, rows);
                        }
                        let (steps, qw) = qp.as_ref().map_or((None, 1), |(s, qw)| (Some(s), *qw));
                        tile_plane(bands, tw, rows, seams, steps, qw)
                    });
                    Ok(good.min().unwrap_or(0))
                })
                .collect::<Vec<_>>()
        },
        || previews.prefetch(),
    );
    let good = good.into_iter().collect::<Result<Vec<usize>>>()?;
    // Each plane to its sites. Damage: a tile is zero from its first lost row, in every
    // plane alike.
    data.par_chunks_exact_mut(2 * h.width)
        .enumerate()
        .for_each_init(
            || vec![0; 2 * h.width],
            |planes, (y, pair)| {
                planes.copy_from_slice(pair);
                let (top, bottom) = pair.split_at_mut(h.width);
                let mut planes = &planes[..];
                for (&(x0, tw), &good) in spans.iter().zip(&good) {
                    let (tile, rest) = planes.split_at(4 * tw);
                    planes = rest;
                    let rows = [&mut *top, &mut *bottom].map(|row| &mut row[2 * x0..][..2 * tw]);
                    let (a, b) = tile.split_at(2 * tw);
                    let halves = if h.layout & 2 == 0 { [a, b] } else { [b, a] };
                    for (row, half) in rows.into_iter().zip(halves) {
                        if y >= good {
                            row.fill(0);
                            continue;
                        }
                        let (a, b) = half.split_at(tw);
                        let (a, b) = if h.layout & 1 == 0 { (a, b) } else { (b, a) };
                        let sites = row.as_chunks_mut::<2>().0.iter_mut();
                        sites
                            .zip(a.iter().zip(b))
                            .for_each(|(o, (&a, &b))| *o = [a, b]);
                    }
                }
            },
        );
    // Whether damage cost any rows, and how far down the most whole tile reaches.
    let partial = good.iter().any(|&rows| rows < ph);
    let reach = 2 * good.iter().max().copied().unwrap_or(0);
    let mut cfa = [0u8; 4];
    for (p, colour) in [0u8, 1, 1, 2].into_iter().enumerate() {
        let dy = (p >> 1) ^ usize::from(h.layout >> 1);
        let dx = (p & 1) ^ usize::from(h.layout & 1);
        cfa[dy * 2 + dx] = colour;
    }
    let meta = boxes(child(bytes, b"moov").unwrap_or_default())
        .find(|(k, u)| k == b"uuid" && u.starts_with(&CANON_UUID))
        .map(|(_, u)| &u[16..]);
    let tiff_of = |kind: &[u8; 4]| meta.and_then(|m| child(m, kind)).and_then(Tiff::new);
    let (width, height) = (h.width as u32, h.height as u32);
    let mut area = (0, 0, width, height);
    // The maker note's SensorInfo, as in a CR2.
    if let Some(note) = tiff_of(b"CMT3")
        && let Some(info) = note
            .ifd(note.first_ifd)
            .ok()
            .and_then(|ifd| note.get(&ifd, CANON_SENSOR_INFO).ok()?)
            .filter(|info| info.len() > 8)
    {
        let [left, top, right, bottom] = [info[5], info[6], info[7], info[8]].map(|v| v as u32);
        area = crate::geometry::active_area(width, height, top, left, bottom + 1, right + 1)
            .unwrap_or(area);
    }
    let orientation = tiff_of(b"CMT1")
        .and_then(|t| t.uint_or(&t.ifd(t.first_ifd).ok()?, ORIENTATION, 1).ok())
        .unwrap_or(1);
    if reach <= area.1 as usize {
        return Err("CR3 subband is truncated: none of the image survives".into());
    }
    let black = camera::masked_black(&data, h.width, area);
    let image = Image {
        width: h.width,
        height: h.height,
        data,
        cfa: Some(Cfa::bayer(camera::shifted(cfa, area.0, area.1))),
        hint: None,
        area,
        crop: (0, 0, area.2, area.3),
        black,
        white: None,
    };
    let raw = camera::finish_fitted(image, &previews, orientation);
    Ok(Raw { partial, ..raw })
}

#[cfg(test)]
pub(crate) mod tests {
    pub(crate) fn fuzz_seeds() -> Vec<(&'static str, Vec<u8>)> {
        vec![("canon.cr3", cr3(0, 14))]
    }

    use super::*;
    use crate::camera::canon::cr3_lines::{Bits, ESCAPE, ESCAPE_BITS, adapt, med, signed};
    use crate::camera::canon::cr3_wavelet::line;
    use googletest::prelude::*;
    use proptest::prelude::*;
    use rstest::rstest;

    /// Bytes from a string of bits, most significant first, padded with zeros.
    fn bits(s: &str) -> Vec<u8> {
        let b: Vec<u8> = s.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
        b.chunks(8)
            .map(|c| (0..8).fold(0, |v, i| v << 1 | u8::from(c.get(i) == Some(&b'1'))))
            .collect()
    }

    /// The Rice code of `code` at `k`, as bits (section 5.2, no escape).
    fn rice(code: u32, k: u32) -> String {
        let low = (0..k)
            .rev()
            .map(|i| if code >> i & 1 == 1 { '1' } else { '0' });
        "0".repeat((code >> k) as usize) + "1" + &low.collect::<String>()
    }

    fn unsigned(v: i32) -> u32 {
        if v >= 0 {
            2 * v as u32
        } else {
            (-2 * v - 1) as u32
        }
    }

    #[rstest]
    #[case("1", 0, 0)]
    #[case("001 10", 2, 10)]
    #[case("0000001 0", 1, 12)]
    fn rice_codes_read_as_the_spec_works_them(#[case] s: &str, #[case] k: u32, #[case] code: u32) {
        assert_that!(Bits::new(&bits(s)).code(k, ESCAPE, ESCAPE_BITS), eq(code));
    }

    #[gtest]
    fn rice_escape_reads_a_raw_value_across_bytes() {
        let s = "0".repeat(41) + "1" + "100000000000000000011";
        let data = bits(&s);
        let mut b = Bits::new(&data);
        expect_that!(b.code(3, ESCAPE, ESCAPE_BITS), eq(0x100003));
        expect_that!(b.overran(), eq(false));
        expect_that!(b.bits(8), eq(0));
        expect_that!(b.overran(), eq(true));
    }

    #[gtest]
    fn signs_adaptation_and_prediction_follow_the_spec_examples() {
        expect_that!([0, 1, 2, 3, 4].map(signed), eq([0, -1, 1, -2, 2]));
        expect_that!(
            [adapt(2, 10), adapt(1, 12), adapt(0, 0), adapt(3, 3)],
            eq([2, 3, 0, 2])
        );
        expect_that!(
            [med(10, 12, 11), med(10, 12, 13), med(12, 10, 9)],
            eq([11, 10, 12])
        );
        expect_that!([4, 16, 22, 26, 32, 40].map(step), eq([1, 4, 8, 12, 25, 64]));
    }

    #[rstest]
    #[case(0, "1110", 9, 3, 1)]
    #[case(8, "11011", 9, 8, 8)]
    #[case(0, "0", 9, 0, 0)]
    // Reaching the end of the line reads no extra bits and keeps the state.
    #[case(4, "111", 3, 3, 5)]
    fn runs_step_and_settle_their_state(
        #[case] s: usize,
        #[case] stream: &str,
        #[case] remaining: usize,
        #[case] n: usize,
        #[case] after: usize,
    ) {
        let data = bits(stream);
        let mut lines = Lines::new(&data, 9).unwrap();
        lines.s = s;
        assert_that!(lines.run(remaining), some(eq(n)));
        assert_that!(lines.s, eq(after));
    }

    #[gtest]
    fn first_base_line_decodes_the_worked_example() {
        let data = [0xE4];
        let mut lines = Lines::new(&data, 4).unwrap();
        expect_that!(next_line(&mut lines, true).unwrap(), eq(&[0, 0, 0, -1][..]));
    }

    #[gtest]
    fn later_base_lines_predict_run_and_blend() {
        // Line 1 [5, 5, 5, 7]: no run on the first line once the left is nonzero.
        let mut s = String::from("0") + &rice(10, 0);
        let mut k = adapt(0, 10).min(15);
        for r in [0, 0, 2] {
            s += &rice(unsigned(r), k);
            k = adapt(k, unsigned(r)).min(15);
        }
        // Line 2 [5, 5, 5, 6]: left, top and top-right agree at x = 0 (left pad = top), so a
        // run of 2, then the top predicts 5 at x = 2 (blended with 7 - 5), then MED gives 7.
        s += "1 1 0";
        let blended = (unsigned(0) + 4) >> 1;
        s += &rice(unsigned(0), k);
        k = adapt(k, blended).min(15);
        s += &rice(unsigned(-1), k);
        let data = bits(&s);
        let mut lines = Lines::new(&data, 4).unwrap();
        expect_that!(next_line(&mut lines, true).unwrap(), eq(&[5, 5, 5, 7][..]));
        expect_that!(next_line(&mut lines, true).unwrap(), eq(&[5, 5, 5, 6][..]));
    }

    #[gtest]
    fn high_pass_lines_run_zeros_and_shift_the_next_symbol() {
        // First line [0, 0, 3]: a run of 2 ends at the last pixel, which is shifted.
        let s = String::from("1 1 0") + &rice(unsigned(3) - 1, 0);
        let data = bits(&s);
        let mut lines = Lines::new(&data, 3).unwrap();
        expect_that!(next_line(&mut lines, false).unwrap(), eq(&[0, 0, 3][..]));
    }

    /// Section 4.2's table for three levels, by `w mod 8`: (H, L) extras, finest first.
    const EXTRAS: [[(usize, usize); 3]; 8] = [
        [(1, 1), (1, 1), (1, 1)],
        [(1, 0), (1, 0), (1, 0)],
        [(1, 2), (2, 2), (2, 1)],
        [(1, 1), (1, 2), (2, 1)],
        [(1, 1), (1, 2), (2, 1)],
        [(1, 0), (1, 1), (1, 1)],
        [(1, 2), (2, 1), (1, 1)],
        [(1, 1), (1, 1), (1, 1)],
    ];

    #[gtest]
    fn seam_widths_are_the_spec_table() {
        for w in 22..400 {
            let mut n = w;
            let got = widths(w, false, true);
            for (l, &(hw, lw, _)) in got.iter().enumerate() {
                let extras = (hw - n / 2, lw - n.div_ceil(2));
                expect_that!(extras, eq(EXTRAS[w % 8][l]), "w {w} level {}", l + 1);
                n = n.div_ceil(2);
            }
        }
    }

    #[gtest]
    fn eos_r_tiles_have_the_worked_example_widths() {
        expect_that!(
            widths(1722, false, true),
            eq([(862, 863, 1722), (432, 433, 863), (217, 217, 433)])
        );
        expect_that!(
            widths(1722, true, false),
            eq([(862, 861, 1722), (431, 431, 861), (216, 216, 431)])
        );
    }

    /// One line of 5/3 analysis (section 8.1), mirrored at both ends: (low, high).
    fn analyse(x: &[i32]) -> (Vec<i32>, Vec<i32>) {
        let m = x.len();
        let at = |i: usize| x[if i < m { i } else { m - 2 }];
        let h: Vec<i32> = (0..m / 2)
            .map(|i| x[2 * i + 1] - ((x[2 * i] + at(2 * i + 2)) >> 1))
            .collect();
        let hv = |i: isize| -> i32 {
            if h.is_empty() {
                0
            } else {
                h[i.clamp(0, h.len() as isize - 1) as usize]
            }
        };
        let l = (0..m.div_ceil(2))
            .map(|i| x[2 * i] + ((hv(i as isize - 1) + hv(i as isize) + 2) >> 2))
            .collect();
        (l, h)
    }

    #[gtest]
    fn synthesis_inverts_the_worked_example() {
        let mut out = vec![0; 5];
        line(&[10, 12, 11], &[1, -2], false, &mut out);
        expect_that!(out, eq(&[9, 11, 12, 10, 12]));
        expect_that!(analyse(&out), eq(&(vec![10, 12, 11], vec![1, -2])));
    }

    #[gtest]
    fn a_seam_continues_the_whole_line() {
        let x: Vec<i32> = (0..20).map(|i| (i * i * 37 % 101) - 50).collect();
        let (l, h) = analyse(&x);
        // The left tile has the right's first coefficients; the right tile the left's last
        // high-pass one.
        let [(hw, lw, ow), ..] = widths(10, false, true);
        let mut left = vec![0; ow];
        line(&l[..lw], &h[..hw], false, &mut left);
        expect_that!(left, eq(&x[..10].to_vec()));
        let mut right = vec![0; 10];
        line(&l[5..], &h[4..], true, &mut right);
        expect_that!(right, eq(&x[10..].to_vec()));
    }

    proptest! {
        /// What the synthesis indexes by (cr3_wavelet refuses what does not fit): every level's low-pass line covers half its
        /// output, a left seam has its extra column, and each level's output is as wide as
        /// the next finer level's low-pass line.
        #[test]
        fn seam_widths_fit_the_synthesis(w in 0usize..=u32::MAX as usize, left: bool, right: bool) {
            let g = widths(w, left, right);
            for l in 0..LEVELS {
                let (hw, lw, ow) = g[l];
                prop_assert!(lw >= ow.div_ceil(2), "{:?}", g);
                prop_assert!(!left || hw >= 1, "{:?}", g);
                prop_assert!(l == 0 || g[l - 1].1 <= ow, "{:?}", g);
            }
        }

        #[test]
        fn synthesis_inverts_analysis_of_any_line(x in prop::collection::vec(-8192i32..8192, 2..70)) {
            let (l, h) = analyse(&x);
            let mut out = vec![0; x.len()];
            line(&l, &h, false, &mut out);
            prop_assert_eq!(out, x);
        }

        #[test]
        fn two_d_synthesis_inverts_columns_then_rows(
            (w, m, px) in (2usize..12, 2usize..70)
                .prop_flat_map(|(w, m)| (Just(w), Just(m), prop::collection::vec(-8192i32..8192, w * m)))
        ) {
            // Columns first: low rows then high rows.
            let mut cols = vec![0; w * m];
            for c in 0..w {
                let (l, h) = analyse(&(0..m).map(|r| px[r * w + c]).collect::<Vec<_>>());
                for (r, v) in l.into_iter().chain(h).enumerate() {
                    cols[r * w + c] = v;
                }
            }
            let (mut low, mut high) = (Vec::new(), Vec::new());
            for r in 0..m {
                let (l, h) = analyse(&cols[r * w..][..w]);
                low.push(l);
                high.push(h);
            }
            let top = m.div_ceil(2);
            let bands = [&low[..top], &high[..top], &low[top..], &high[top..]]
                .map(<[Vec<i32>]>::concat);
            let bands = bands.each_ref().map(|b| &b[..]);
            let level = Level::new(bands, (w.div_ceil(2), w / 2), false, (w, m)).unwrap();
            prop_assert_eq!(level.samples(), px);
        }
    }

    #[gtest]
    fn qp_maps_give_each_level_its_step() {
        // One cell: an escape to the raw code 44, so 22, and qp 26.
        let data = bits(&("0".repeat(23) + "1" + "00101100"));
        let (map, qw, qh) = qp_map(&data, 8, 2).unwrap();
        expect_that!((map.clone(), qw, qh), eq(&(vec![26], 1, 1)));
        let steps = level_steps(&map, qw, qh, 2).unwrap();
        expect_that!(steps, eq(&[vec![12], vec![12], vec![12]]));
        expect_that!(
            qp_map(&[], 8, 2).err().unwrap().to_string(),
            contains_substring("truncated")
        );
    }

    /// A first base-band line of nonzero `values`, with no runs (section 5.6).
    fn first_line(values: &[i32]) -> Vec<u8> {
        let (mut s, mut k, mut left) = (String::from("0"), 0, 0);
        for &v in values {
            let code = unsigned(v - left);
            s += &rice(code, k);
            k = adapt(k, code).min(15);
            left = v;
        }
        bits(&s)
    }

    fn boxed(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = ((payload.len() + 8) as u32).to_be_bytes().to_vec();
        out.extend(kind);
        out.extend(payload);
        out
    }

    /// A lossless 4x2 CR3 whose plane `p` is `[3 + p, 2 - p]` (one tile, one line a plane).
    fn cr3(layout: u8, bits_field: u8) -> Vec<u8> {
        let mut cmp1 = vec![0; 36];
        cmp1[4..6].copy_from_slice(&0x100u16.to_be_bytes());
        for (at, v) in [(8, 4u32), (12, 2), (16, 4), (20, 2), (28, 112)] {
            cmp1[at..at + 4].copy_from_slice(&v.to_be_bytes());
        }
        cmp1[24..27].copy_from_slice(&[bits_field, 0x40 | layout, 0]);
        let planes: Vec<Vec<u8>> = (0..4).map(|p| first_line(&[3 + p, 2 - p])).collect();
        let total: usize = planes.iter().map(Vec::len).sum();
        let mut sample = [0xff, 0x01, 0, 8].to_vec();
        sample.extend((total as u32).to_be_bytes());
        sample.extend([0; 4]);
        for (p, data) in planes.iter().enumerate() {
            let size = (data.len() as u32).to_be_bytes();
            sample.extend([0xff, 0x02, 0, 8]);
            sample.extend(size);
            sample.extend([(p as u8) << 4 | 8, 0, 0, 0]);
            sample.extend([0xff, 0x03, 0, 8]);
            sample.extend(size);
            sample.extend((4u32 << 19).to_be_bytes());
        }
        sample.extend([0; 4]);
        assert_eq!(sample.len(), 112);
        sample.extend(planes.concat());
        let mut craw = vec![0; 82];
        craw.extend(boxed(b"CMP1", &cmp1));
        let mut stsd = vec![0, 0, 0, 0, 0, 0, 0, 1];
        stsd.extend(boxed(b"CRAW", &craw));
        let mut stsz = vec![0; 4];
        stsz.extend((sample.len() as u32).to_be_bytes());
        stsz.extend(1u32.to_be_bytes());
        let ftyp = boxed(b"ftyp", b"crx \0\0\0\x01crx isom");
        // The sample sits after ftyp, moov and mdat's header; moov's size does not depend
        // on the offset's value.
        let moov_of = |at: u64| {
            let mut co64 = vec![0, 0, 0, 0, 0, 0, 0, 1];
            co64.extend(at.to_be_bytes());
            let stbl = [
                boxed(b"stsd", &stsd),
                boxed(b"stsz", &stsz),
                boxed(b"co64", &co64),
            ]
            .concat();
            let trak = boxed(b"mdia", &boxed(b"minf", &boxed(b"stbl", &stbl)));
            boxed(b"moov", &boxed(b"trak", &trak))
        };
        let at = (ftyp.len() + moov_of(0).len() + 8) as u64;
        [ftyp, moov_of(at), boxed(b"mdat", &sample)].concat()
    }

    #[gtest]
    fn a_band_keeps_the_lines_before_its_data_runs_out() {
        let data = first_line(&[5, -3, 7]);
        let double = |_, row: &mut [i32]| row.iter_mut().for_each(|v| *v *= 2);
        expect_that!(band(&data, 3, 1, true, double), eq(&(vec![10, -6, 14], 1)));
        expect_that!(
            band(&data, 3, 2, true, double),
            eq(&(vec![10, -6, 14, 0, 0, 0], 1))
        );
        expect_that!(band(&[], 3, 2, true, double), eq(&(vec![0; 6], 0)));
        // A lossless value outside 14 bits is damage too, though the data has not run out.
        let plane = |values: &[i32]| {
            let (data, w) = (first_line(values), values.len());
            lossless(&data, w, vec![&mut vec![0; w]])
        };
        // Steps small enough for the Rice parameter to keep up.
        let ramp = |last: i32| [3, 9, 27, 81, 243, 729, 2187, 6000, last];
        expect_that!(plane(&ramp(8191)), eq(1));
        expect_that!(plane(&ramp(8192)), eq(0));
        expect_that!(plane(&ramp(-8192)), eq(1));
        expect_that!(plane(&ramp(-8193)), eq(0));
    }

    #[rstest]
    #[case(0, [[3, 4, 2, 1], [5, 6, 0, -1]])]
    #[case(1, [[4, 3, 1, 2], [6, 5, -1, 0]])]
    #[case(3, [[6, 5, -1, 0], [4, 3, 1, 2]])]
    fn planes_land_where_the_layout_puts_red(#[case] layout: u8, #[case] rows: [[i32; 4]; 2]) {
        let file = cr3(layout, 14);
        assert!(is_cr3(&file));
        let raw = decode_within(&file, 8).unwrap();
        let want: Vec<u16> = rows.concat().iter().map(|v| (8192 + v) as u16).collect();
        assert_that!((raw.width, raw.height, raw.data), eq(&(4, 2, want)));
    }

    #[rstest]
    #[case(cr3(0, 12), "not supported")]
    #[case(cr3(0, 14)[..100].to_vec(), "no CRX image track")]
    #[case({ let mut f = cr3(0, 14); let n = f.len(); f[n - 8..].fill(0); f }, "subband is truncated")]
    #[case({ let mut f = cr3(0, 14); f.pop(); f }, "no CRX image track")]
    #[case({ let mut f = cr3(0, 14); let at = f.windows(2).rposition(|w| w == [0xff, 0x03]).unwrap(); f[at + 1] = 0x7f; f }, "header 0xff7f is unknown")]
    fn bad_files_are_refused(#[case] file: Vec<u8>, #[case] message: &str) {
        assert_that!(
            decode_within(&file, 8).err().unwrap().to_string(),
            contains_substring(message)
        );
    }

    #[gtest]
    fn oversized_images_and_other_formats_are_refused() {
        expect_that!(
            decode_within(&cr3(0, 14), 7).err().unwrap().to_string(),
            contains_substring("too large")
        );
        expect_that!(is_cr3(b"\0\0\0\x18ftypheic"), eq(false));
    }
}
