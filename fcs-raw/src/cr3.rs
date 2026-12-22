//! Canon's CR3: an ISO base media file whose largest CRX track holds the sensor image,
//! split into four colour planes and one or two tiles. Each tile plane is coded directly
//! (lossless RAW) or after three levels of an integer 5/3 wavelet (C-RAW), by an adaptive
//! Rice coder with a run mode. Written from the libcrx format description (SPEC.md,
//! <https://github.com/kamenlevi/libcrx>, Apache-2.0) and checked against LibRaw's output; no
//! decoder's source was read.

use crate::camera::{self, Image};
use crate::tiff::Tiff;
use crate::{Cfa, Raw, Result};

const CANON_UUID: [u8; 16] = [
    0x85, 0xc0, 0xb6, 0x87, 0x82, 0x0f, 0x11, 0xe0, 0x81, 0x11, 0xf4, 0xce, 0x46, 0x2b, 0x6a, 0x48,
];
const ORIENTATION: u16 = 274;
const CANON_SENSOR_INFO: u16 = 0x00e0;
/// The Rice code's escape: this many zeros, then a raw value.
const ESCAPE: u32 = 41;
const ESCAPE_BITS: u32 = 21;
const QP_ESCAPE: u32 = 23;
const QP_ESCAPE_BITS: u32 = 8;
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
        v => return Err(format!("CR3 codec version {v:#x} is not supported").into()),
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
        return Err(format!(
            "CR3 coding ({bits} bits, planes {planes:#x}, type {kind:#x}) is not supported"
        )
        .into());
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
                    return Err("CR3 rounded-bits planes are not supported".into());
                }
                layout.last_mut().ok_or(bad)?.1.push(Vec::new());
            }
            0xff03 | 0xff13 => {
                let (q, qbase, qmult, tail) = if marker == 0xff03 {
                    let packed = be32(head, 8).ok_or(bad)?;
                    if packed >> 27 & 1 != 0 {
                        return Err("CR3 partial subbands are not supported".into());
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

/// A subband's bits, most significant first, reading as 0 past the end.
struct Bits<'a> {
    data: &'a [u8],
    at: usize,
    buf: u64,
    have: u32,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            at: 0,
            buf: 0,
            have: 0,
        }
    }

    fn refill(&mut self) {
        while self.have <= 56 {
            let byte = self.data.get(self.at).copied().unwrap_or(0);
            self.at += 1;
            self.buf |= u64::from(byte) << (56 - self.have);
            self.have += 8;
        }
    }

    fn bits(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        self.refill();
        let v = (self.buf >> (64 - n)) as u32;
        self.buf <<= n;
        self.have -= n;
        v
    }

    /// Zeros up to the next 1, which is consumed; gives up a few bytes past the end.
    fn zeros(&mut self) -> u32 {
        let mut q = 0;
        loop {
            self.refill();
            let lz = self.buf.leading_zeros();
            if lz < self.have {
                self.buf = self.buf << lz << 1;
                self.have -= lz + 1;
                return q + lz;
            }
            q += self.have;
            self.buf = 0;
            self.have = 0;
            if self.at > self.data.len() + 8 {
                return q;
            }
        }
    }

    /// Whether more bits were consumed than the data holds.
    fn overran(&self) -> bool {
        self.at * 8 - self.have as usize > self.data.len() * 8
    }

    /// The Rice code with escape (section 5.2).
    fn code(&mut self, k: u32, escape: u32, raw: u32) -> u32 {
        match self.zeros() {
            q if q >= escape => self.bits(raw),
            q => (q << k) | self.bits(k),
        }
    }
}

fn signed(code: u32) -> i32 {
    ((code >> 1) as i32) ^ -((code & 1) as i32)
}

/// The Rice parameter's adaptation to `c`, unclamped (section 5.4).
fn adapt(k: u32, c: u32) -> u32 {
    let down = u32::from(k > 0 && c < 1 << (k - 1));
    let q = c >> k;
    k - down + u32::from(q > 2) + u32::from(q > 5)
}

/// JPEG-LS's median-edge predictor.
fn med(a: i32, b: i32, cc: i32) -> i32 {
    if cc >= a.max(b) {
        a.min(b)
    } else if cc <= a.min(b) {
        a.max(b)
    } else {
        a.wrapping_add(b).wrapping_sub(cc)
    }
}

/// `(v + |2 (d - b)|) / 2`, the code blended with the line above's gradient.
fn blend(v: u32, d: i32, b: i32) -> u32 {
    ((u64::from(v) + u64::from(d.wrapping_sub(b).wrapping_mul(2).unsigned_abs())) >> 1) as u32
}

/// The run mode's step per state, as a power of two (section 5.5).
const RUN_BITS: [u32; 32] = [
    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 13,
    14, 15,
];

/// One subband's line decoder: the coder's state and the previous line, padded by one on
/// each side.
struct Lines<'a> {
    bits: Bits<'a>,
    k: u32,
    s: usize,
    width: usize,
    first: bool,
    prev: Vec<i32>,
    cur: Vec<i32>,
    /// High-pass bands: the k in force after each column of the previous line.
    kp: Vec<u32>,
}

impl<'a> Lines<'a> {
    fn new(data: &'a [u8], width: usize) -> Self {
        Self {
            bits: Bits::new(data),
            k: 0,
            s: 0,
            width,
            first: true,
            prev: vec![0; width + 2],
            cur: vec![0; width + 2],
            kp: vec![0; width + 1],
        }
    }

    fn code(&mut self) -> u32 {
        self.bits.code(self.k, ESCAPE, ESCAPE_BITS)
    }

    /// A run of up to `remaining` repeats (section 5.5).
    fn run(&mut self, remaining: usize) -> Result<usize> {
        if self.bits.bits(1) == 0 {
            return Ok(0);
        }
        let mut n = 1;
        while self.bits.bits(1) == 1 {
            n += 1 << RUN_BITS[self.s];
            if n > remaining {
                return Ok(remaining);
            }
            self.s = (self.s + 1).min(31);
            if n == remaining {
                return Ok(n);
            }
        }
        if n < remaining {
            n += self.bits.bits(RUN_BITS[self.s]) as usize;
            self.s = self.s.saturating_sub(1);
            if n > remaining {
                return Err("CR3 run passes the end of its line".into());
            }
        }
        Ok(n)
    }

    /// The next line of a base band (LL, or a lossless plane's only band): section 5.6.
    fn base(&mut self) -> Result<&[i32]> {
        std::mem::swap(&mut self.prev, &mut self.cur);
        let w = self.width;
        let mut x = 0;
        if self.first {
            self.cur[0] = 0;
            while x < w {
                if self.cur[x] == 0 {
                    let n = self.run(w - x)?;
                    self.cur[x + 1..x + 1 + n].fill(0);
                    x += n;
                    if x == w {
                        break;
                    }
                }
                let v = self.code();
                self.cur[x + 1] = self.cur[x].wrapping_add(signed(v));
                self.k = adapt(self.k, v).min(15);
                x += 1;
            }
        } else {
            self.cur[0] = self.prev[1];
            while x < w {
                let (a, b, cc, d) = (
                    self.cur[x],
                    self.prev[x + 1],
                    self.prev[x],
                    self.prev[x + 2],
                );
                if x + 1 == w || a != b || a != d {
                    self.symbol(x, med(a, b, cc), x + 1 < w);
                    x += 1;
                } else {
                    let n = self.run(w - x)?;
                    self.cur[x + 1..x + 1 + n].fill(a);
                    x += n;
                    if x < w {
                        self.symbol(x, self.prev[x + 1], x + 1 < w);
                        x += 1;
                    }
                }
            }
        }
        self.cur[w + 1] = self.cur[w].wrapping_add(1);
        self.first = false;
        self.finish()
    }

    fn symbol(&mut self, x: usize, pred: i32, more: bool) {
        let v = self.code();
        self.cur[x + 1] = pred.wrapping_add(signed(v));
        let v = if more {
            blend(v, self.prev[x + 2], self.prev[x + 1])
        } else {
            v
        };
        self.k = adapt(self.k, v).min(15);
    }

    /// The next line of a high-pass band: section 5.7.
    fn high(&mut self) -> Result<&[i32]> {
        std::mem::swap(&mut self.prev, &mut self.cur);
        if self.first {
            self.prev.fill(0);
        }
        let w = self.width;
        self.cur[0] = 0;
        let mut x = 0;
        while x + 1 < w {
            if self.prev[x + 2] != 0 || self.prev[x + 1] != 0 || self.cur[x] != 0 {
                self.high_symbol(x, 0);
                x += 1;
            } else {
                let n = self.run(w - x)?;
                self.cur[x + 1..x + 1 + n].fill(0);
                self.kp[x..x + n].fill(0);
                x += n;
                if x + 1 == w {
                    self.last(x, 1);
                    x += 1;
                } else if x + 1 < w {
                    self.high_symbol(x, 1);
                    x += 1;
                }
            }
        }
        if x + 1 == w {
            self.last(x, 0);
        }
        self.first = false;
        self.finish()
    }

    fn high_symbol(&mut self, x: usize, shift: u32) {
        let v = self.code();
        self.cur[x + 1] = signed(v + shift);
        let k = adapt(self.k, v);
        self.k = if self.kp[x + 1] as i64 - k as i64 <= 1 {
            k.min(15)
        } else {
            k + 1
        };
        self.kp[x] = self.k;
    }

    fn last(&mut self, x: usize, shift: u32) {
        let v = self.code();
        self.cur[x + 1] = signed(v + shift);
        self.k = adapt(self.k, v).min(15);
        self.kp[x] = self.k;
    }

    fn finish(&self) -> Result<&[i32]> {
        if self.bits.overran() {
            return Err("CR3 subband is truncated".into());
        }
        Ok(&self.cur[1..=self.width])
    }
}

/// A whole band, `width` x `height`, each coefficient multiplied by `scale(row, column)`,
/// and how many of its lines decoded: on damage the rest are zero.
fn band(
    data: &[u8],
    width: usize,
    height: usize,
    base: bool,
    scale: impl Fn(usize, usize) -> i32,
) -> (Vec<i32>, usize) {
    let mut lines = Lines::new(data, width);
    let mut out = Vec::with_capacity(width * height);
    for y in 0..height {
        let Ok(line) = (if base { lines.base() } else { lines.high() }) else {
            out.resize(width * height, 0);
            return (out, y);
        };
        out.extend(
            line.iter()
                .enumerate()
                .map(|(x, &v)| v.wrapping_mul(scale(y, x))),
        );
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
    let mut bits = Bits::new(data);
    let mut k = 0;
    let mut code = |k: u32| bits.code(k, QP_ESCAPE, QP_ESCAPE_BITS);
    let mut map = vec![0i32; qw * qh];
    let mut prev = vec![0i32; qw + 1];
    let mut cur = vec![0i32; qw + 1];
    for y in 0..qh {
        cur[0] = if y == 0 { 0 } else { prev[1] };
        for x in 0..qw {
            let pred = if y == 0 {
                cur[x]
            } else {
                med(cur[x], prev[x + 1], prev[x])
            };
            let v = code(k);
            cur[x + 1] = pred.wrapping_add(signed(v));
            let c = if y > 0 && x + 1 < qw {
                blend(v, prev[x + 2], prev[x + 1])
            } else {
                v
            };
            k = adapt(k, c).min(7);
        }
        for x in 0..qw {
            map[y * qw + x] = cur[x + 1].wrapping_add(4);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    if bits.overran() {
        return Err("CR3 QP table is truncated".into());
    }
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

/// One line of 5/3 synthesis (section 8.1): `out.len()` samples from `low` and `high`,
/// whose first element is the left neighbour's when `left`; mirrored at an edge with no
/// neighbour, and continued from the neighbour's coefficients where they are stored.
fn synth(low: &[i32], high: &[i32], left: bool, out: &mut [i32]) {
    let hi = if left { &high[1..] } else { high };
    let h = |i: isize| -> i32 {
        if i < 0 {
            high.first().copied().unwrap_or(0)
        } else {
            hi.get(i as usize).or(hi.last()).copied().unwrap_or(0)
        }
    };
    let even = |i: usize| {
        low[i].wrapping_sub(
            h(i as isize - 1)
                .wrapping_add(h(i as isize))
                .wrapping_add(2)
                >> 2,
        )
    };
    let m = out.len();
    for i in 0..m.div_ceil(2) {
        out[2 * i] = even(i);
    }
    for i in 0..m / 2 {
        let next = if 2 * i + 2 < m {
            out[2 * i + 2]
        } else if i + 1 < low.len() && i + 1 < hi.len() {
            even(i + 1)
        } else {
            out[2 * i]
        };
        out[2 * i + 1] = h(i as isize).wrapping_add(out[2 * i].wrapping_add(next) >> 1);
    }
}

/// One level of 2-D synthesis, rows then columns (section 8.2): LL, HL, LH and HH, whose
/// low-pass rows are `lw` wide and high-pass rows `hw`, give `ow` x `m` samples.
fn synth_2d(
    [ll, hl, lh, hh]: [&[i32]; 4],
    (lw, hw): (usize, usize),
    left: bool,
    ow: usize,
    m: usize,
) -> Vec<i32> {
    let (top, bottom) = (m.div_ceil(2), m / 2);
    let mut rows = vec![0i32; ow * m];
    for r in 0..top {
        synth(
            &ll[r * lw..][..lw],
            &hl[r * hw..][..hw],
            left,
            &mut rows[r * ow..][..ow],
        );
    }
    for r in 0..bottom {
        synth(
            &lh[r * lw..][..lw],
            &hh[r * hw..][..hw],
            left,
            &mut rows[(top + r) * ow..][..ow],
        );
    }
    let mut out = vec![0i32; ow * m];
    let row = |i: usize| &rows[i * ow..][..ow];
    // Low rows at even outputs, then the high rows between them, mirrored at the ends.
    for i in 0..top {
        let below = if i < bottom {
            row(top + i)
        } else {
            row(top + bottom - 1)
        };
        let above = if i > 0 { row(top + i - 1) } else { below };
        for (x, o) in out[2 * i * ow..][..ow].iter_mut().enumerate() {
            let hs = if bottom == 0 {
                0
            } else {
                above[x].wrapping_add(below[x])
            };
            *o = row(i)[x].wrapping_sub(hs.wrapping_add(2) >> 2);
        }
    }
    for i in 0..bottom {
        let (done, rest) = out.split_at_mut((2 * i + 1) * ow);
        let even = &done[2 * i * ow..];
        let next: Vec<i32> = if 2 * i + 2 < m {
            rest[ow..][..ow].to_vec()
        } else {
            even.to_vec()
        };
        for (x, o) in rest[..ow].iter_mut().enumerate() {
            *o = row(top + i)[x].wrapping_add(even[x].wrapping_add(next[x]) >> 1);
        }
    }
    out
}

/// A tile plane's samples, `w` x `h`, from its subbands.
fn tile_plane(
    bands: &[Band],
    w: usize,
    h: usize,
    levels: usize,
    (left, right): (bool, bool),
    steps: Option<&[Vec<i32>; LEVELS]>,
    qw: usize,
) -> (Vec<i32>, usize) {
    if levels == 0 {
        // Lossless values are 14-bit samples less 8192: a line straying outside is where
        // damage began, though the data runs out only later.
        let (plane, good) = band(bands[0].data, w, h, true, |_, _| 1);
        let good = plane
            .chunks_exact(w)
            .take(good)
            .position(|line| line.iter().any(|v| !(-8192..8192).contains(v)))
            .unwrap_or(good);
        return (plane, good);
    }
    let geo = widths(w, left, right);
    let mut m = [h; LEVELS + 1];
    for l in 1..=LEVELS {
        m[l] = m[l - 1].div_ceil(2);
    }
    let extra = usize::from(left);
    // The multiplier of a coefficient at (row, column) of a band at `level` (1 finest).
    // shortcut: a right seam's extra columns take the last map column, not the last own
    // column's (section 7.3); they differ only for a two-tile v2 file, and none is known.
    let scale = |b: &Band, level: usize, extra: usize| {
        let Band {
            q, qbase, qmult, ..
        } = *b;
        move |y: usize, x: usize| -> i32 {
            let Some(steps) = steps else {
                return step(q);
            };
            let table = &steps[level - 1];
            let rx = (x.saturating_sub(extra) >> (LEVELS - level)).min(qw - 1);
            let s = table[y.min(table.len() / qw - 1) * qw + rx];
            (i64::from(qbase) + ((i64::from(s) * i64::from(qmult)) >> 3)).clamp(1, 0x168000) as i32
        }
    };
    // A damaged band of a transform spoils every row, so the plane is lost whole.
    let mut whole = true;
    let ll = band(
        bands[0].data,
        geo[LEVELS - 1].1,
        m[LEVELS],
        true,
        scale(&bands[0], LEVELS, 0),
    );
    whole &= ll.1 == m[LEVELS];
    let mut ll = ll.0;
    for l in (1..=LEVELS).rev() {
        let (hw, lw, ow) = geo[l - 1];
        let b = &bands[1 + 3 * (LEVELS - l)..][..3];
        let (top, bottom) = (m[l - 1].div_ceil(2), m[l - 1] / 2);
        let hl = band(b[0].data, hw, top, false, scale(&b[0], l, extra));
        let lh = band(b[1].data, lw, bottom, false, scale(&b[1], l, 0));
        let hh = band(b[2].data, hw, bottom, false, scale(&b[2], l, extra));
        whole &= hl.1 == top && lh.1 == bottom && hh.1 == bottom;
        ll = synth_2d([&ll, &hl.0, &lh.0, &hh.0], (lw, hw), left, ow, m[l - 1]);
    }
    (ll, if whole { h } else { 0 })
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
        return Err(format!("CR3 image of {}x{} is too large", h.width, h.height).into());
    }
    let tiles = tiles(sample, &h)?;
    let mut data = vec![0u16; h.width * h.height];
    let (pw, ph) = (h.width / 2, h.height / 2);
    // Whether damage cost any rows, and how far down the most whole tile reaches.
    let (mut partial, mut reach) = (false, 0);
    let mut x0 = 0;
    for (t, tile) in tiles.iter().enumerate() {
        let tw = (h.tile_width / 2).min(pw - x0);
        let seams = (t > 0, t + 1 < tiles.len());
        let qp = if h.v2 && h.levels > 0 {
            let (map, qw, qh) = qp_map(tile.qp, tw, ph)?;
            Some((level_steps(&map, qw, qh, ph)?, qw))
        } else {
            None
        };
        let planes: Vec<(Vec<i32>, usize)> = tile
            .planes
            .iter()
            .map(|bands| {
                tile_plane(
                    bands,
                    tw,
                    ph,
                    h.levels,
                    seams,
                    qp.as_ref().map(|(s, _)| s),
                    qp.as_ref().map_or(1, |&(_, qw)| qw),
                )
            })
            .collect();
        let mut rows = ph;
        for (p, (samples, good)) in planes.iter().enumerate() {
            rows = rows.min(*good);
            let dy = (p >> 1) ^ usize::from(h.layout >> 1);
            let dx = (p & 1) ^ usize::from(h.layout & 1);
            for y in 0..ph {
                let row = &mut data[(2 * y + dy) * h.width..][..h.width];
                for (x, &v) in samples[y * tw..][..tw].iter().enumerate() {
                    row[2 * (x0 + x) + dx] = v.saturating_add(8192).clamp(0, 16383) as u16;
                }
            }
        }
        // Damage: zero the tile from its first lost row, in every plane alike.
        reach = reach.max(2 * rows);
        if rows < ph {
            partial = true;
            for row in data[2 * rows * h.width..].chunks_exact_mut(h.width) {
                row[2 * x0..2 * (x0 + tw)].fill(0);
            }
        }
        x0 += tw;
    }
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
    let previews: Vec<&[u8]> = tracks
        .iter()
        .map(|&(_, s)| s)
        .filter(|s| s.starts_with(&[0xff, 0xd8]))
        .collect();
    let raw = camera::finish(image, &previews, orientation);
    Ok(Raw { partial, ..raw })
}

#[cfg(test)]
mod tests {
    use super::*;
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
        let mut lines = Lines::new(&data, 9);
        lines.s = s;
        assert_that!(lines.run(remaining), ok(eq(&n)));
        assert_that!(lines.s, eq(after));
    }

    #[gtest]
    fn first_base_line_decodes_the_worked_example() {
        let data = [0xE4];
        let mut lines = Lines::new(&data, 4);
        expect_that!(lines.base().unwrap(), eq(&[0, 0, 0, -1][..]));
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
        let mut lines = Lines::new(&data, 4);
        expect_that!(lines.base().unwrap(), eq(&[5, 5, 5, 7][..]));
        expect_that!(lines.base().unwrap(), eq(&[5, 5, 5, 6][..]));
    }

    #[gtest]
    fn high_pass_lines_run_zeros_and_shift_the_next_symbol() {
        // First line [0, 0, 3]: a run of 2 ends at the last pixel, which is shifted.
        let s = String::from("1 1 0") + &rice(unsigned(3) - 1, 0);
        let data = bits(&s);
        let mut lines = Lines::new(&data, 3);
        expect_that!(lines.high().unwrap(), eq(&[0, 0, 3][..]));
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
        let mut out = [0; 5];
        synth(&[10, 12, 11], &[1, -2], false, &mut out);
        expect_that!(out, eq([9, 11, 12, 10, 12]));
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
        synth(&l[..lw], &h[..hw], false, &mut left);
        expect_that!(left, eq(&x[..10].to_vec()));
        let mut right = vec![0; 10];
        synth(&l[5..], &h[4..], true, &mut right);
        expect_that!(right, eq(&x[10..].to_vec()));
    }

    proptest! {
        #[test]
        fn synthesis_inverts_analysis_of_any_line(x in prop::collection::vec(-8192i32..8192, 2..70)) {
            let (l, h) = analyse(&x);
            let mut out = vec![0; x.len()];
            synth(&l, &h, false, &mut out);
            prop_assert_eq!(out, x);
        }

        #[test]
        fn two_d_synthesis_inverts_columns_then_rows(
            (w, m, px) in (2usize..12, 2usize..12)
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
            let flat = |v: &[Vec<i32>]| v.concat();
            let out = synth_2d(
                [&flat(&low[..top]), &flat(&high[..top]), &flat(&low[top..]), &flat(&high[top..])],
                (w.div_ceil(2), w / 2),
                false,
                w,
                m,
            );
            prop_assert_eq!(out, px);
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
        expect_that!(
            band(&data, 3, 1, true, |_, _| 2),
            eq(&(vec![10, -6, 14], 1))
        );
        expect_that!(
            band(&data, 3, 2, true, |_, _| 2),
            eq(&(vec![10, -6, 14, 0, 0, 0], 1))
        );
        expect_that!(band(&[], 3, 2, true, |_, _| 2), eq(&(vec![0; 6], 0)));
        // A lossless value outside 14 bits is damage too, though the data has not run out.
        let plane = |values: &[i32]| {
            let data = first_line(values);
            let bands = [Band {
                data: &data,
                q: 0,
                qbase: 0,
                qmult: 0,
            }];
            tile_plane(&bands, values.len(), 1, 0, (false, false), None, 1).1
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
