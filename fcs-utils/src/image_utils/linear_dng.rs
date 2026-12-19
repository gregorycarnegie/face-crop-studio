//! Linear (already demosaiced) DNGs that rawloader 0.37 cannot read: 8-bit lossless-JPEG
//! tiles (its decoder only takes 12-16 bit precision) and lossy DNG (compression 34892,
//! baseline-JPEG tiles). Adobe's reduced-size and lossy DNG exports are both of this kind.
//!
//! Only the pixels and the tags imagepipe needs are read here; colour stays imagepipe's.
//! Every read is bounds-checked: the file is untrusted input.

use super::tiles;
use rawloader::{CFA, Orientation, RawImage, RawImageData};

const LINEAR_RAW: u32 = 34892;
const LOSSLESS_JPEG: u32 = 7;
const LOSSY_JPEG: u32 = 34892;
/// Refuse absurd dimensions before allocating: the largest pixel-shift cameras are ~400 MP.
const MAX_PIXELS: usize = 600_000_000;

const NEW_SUBFILE_TYPE: u16 = 254;
const IMAGE_WIDTH: u16 = 256;
const IMAGE_LENGTH: u16 = 257;
const BITS_PER_SAMPLE: u16 = 258;
const COMPRESSION: u16 = 259;
const PHOTOMETRIC: u16 = 262;
const MAKE: u16 = 271;
const MODEL: u16 = 272;
const STRIP_OFFSETS: u16 = 273;
const ORIENTATION: u16 = 274;
const SAMPLES_PER_PIXEL: u16 = 277;
const ROWS_PER_STRIP: u16 = 278;
const STRIP_BYTE_COUNTS: u16 = 279;
const TILE_WIDTH: u16 = 322;
const TILE_LENGTH: u16 = 323;
const TILE_OFFSETS: u16 = 324;
const TILE_BYTE_COUNTS: u16 = 325;
const SUB_IFDS: u16 = 330;
const LINEARIZATION_TABLE: u16 = 50712;
const BLACK_LEVEL: u16 = 50714;
const WHITE_LEVEL: u16 = 50717;
const COLOR_MATRIX_1: u16 = 50721;
const COLOR_MATRIX_2: u16 = 50722;
const AS_SHOT_NEUTRAL: u16 = 50728;
const AS_SHOT_WHITE_XY: u16 = 50729;
const ACTIVE_AREA: u16 = 50829;

/// Decode `bytes` if it is a DNG of the kind described above; `Ok(None)` leaves it to
/// rawloader, so files rawloader already reads keep going through it unchanged.
pub(super) fn decode(bytes: &[u8]) -> Result<Option<RawImage>, String> {
    let Some(tiff) = Tiff::new(bytes) else {
        return Ok(None);
    };
    let ifd0 = tiff.ifd(tiff.first_ifd)?;
    let Some(raw) = main_image(&tiff, &ifd0)? else {
        return Ok(None);
    };

    let compression = tiff.uint(&raw, COMPRESSION)?;
    let bits = tiff.uint(&raw, BITS_PER_SAMPLE)?;
    let ours = tiff.uint(&raw, PHOTOMETRIC)? == LINEAR_RAW
        && (compression == LOSSY_JPEG || (compression == LOSSLESS_JPEG && bits == 8));
    if !ours {
        return Ok(None);
    }

    let width = tiff.uint(&raw, IMAGE_WIDTH)? as usize;
    let height = tiff.uint(&raw, IMAGE_LENGTH)? as usize;
    let cpp = tiff.uint(&raw, SAMPLES_PER_PIXEL)? as usize;
    if cpp != 3 {
        return Err(format!(
            "linear DNG with {cpp} samples per pixel is not supported"
        ));
    }
    if width == 0 || height == 0 || width.saturating_mul(height) > MAX_PIXELS {
        return Err(format!("linear DNG has unsupported size {width}x{height}"));
    }

    let mut data = read_tiles(&tiff, &raw, width, height, compression)?;

    let table = tiff.get(&raw, LINEARIZATION_TABLE)?.unwrap_or_default();
    if let Some(&last) = table.last() {
        for v in &mut data {
            *v = table.get(*v as usize).copied().unwrap_or(last) as u16;
        }
    }

    let black = per_channel(tiff.get(&raw, BLACK_LEVEL)?, 0.0);
    let default_white = if table.is_empty() {
        f64::from((1u32 << bits.min(16)) - 1)
    } else {
        table.iter().copied().fold(0.0, f64::max)
    };
    let white = per_channel(tiff.get(&raw, WHITE_LEVEL)?, default_white);

    let xyz_to_cam = color_matrix(&tiff, &ifd0)?;
    let wb_coeffs = white_balance(&tiff, &ifd0, &xyz_to_cam)?;

    let crops = match tiff.get(&raw, ACTIVE_AREA)? {
        Some(a) if a.len() >= 4 => [
            a[0] as usize,
            width.saturating_sub(a[3] as usize),
            height.saturating_sub(a[2] as usize),
            a[1] as usize,
        ],
        _ => [0; 4],
    };
    let orientation = tiff
        .get(&ifd0, ORIENTATION)?
        .and_then(|v| v.first().copied())
        .map_or(Orientation::Normal, |o| Orientation::from_u16(o as u16));
    let make = tiff.ascii(&ifd0, MAKE);
    let model = tiff.ascii(&ifd0, MODEL);

    Ok(Some(RawImage {
        clean_make: make.clone(),
        clean_model: model.clone(),
        make,
        model,
        width,
        height,
        cpp,
        wb_coeffs,
        whitelevels: white,
        blacklevels: black,
        xyz_to_cam,
        cfa: CFA::new(""),
        crops,
        blackareas: Vec::new(),
        orientation,
        data: RawImageData::Integer(data),
    }))
}

/// The full-resolution image: IFD0 or one of its SubIFDs, whichever has NewSubFileType 0.
fn main_image(tiff: &Tiff, ifd0: &Ifd) -> Result<Option<Ifd>, String> {
    let is_main = |ifd: &Ifd| -> Result<bool, String> {
        let kind = tiff.get(ifd, NEW_SUBFILE_TYPE)?;
        Ok(kind.and_then(|v| v.first().copied()).unwrap_or(0.0) == 0.0)
    };
    if is_main(ifd0)? && ifd0.has(COMPRESSION) {
        return Ok(Some(ifd0.clone()));
    }
    for offset in tiff.get(ifd0, SUB_IFDS)?.unwrap_or_default() {
        let sub = tiff.ifd(offset as usize)?;
        if is_main(&sub)? && sub.has(COMPRESSION) {
            return Ok(Some(sub));
        }
    }
    Ok(None)
}

/// Decode every tile (or strip) into one interleaved RGB buffer of raw sample values.
fn read_tiles(
    tiff: &Tiff,
    raw: &Ifd,
    width: usize,
    height: usize,
    compression: u32,
) -> Result<Vec<u16>, String> {
    let (tile_w, tile_h, offsets, counts) = match tiff.get(raw, TILE_OFFSETS)? {
        Some(offsets) => (
            tiff.uint(raw, TILE_WIDTH)? as usize,
            tiff.uint(raw, TILE_LENGTH)? as usize,
            offsets,
            tiff.need(raw, TILE_BYTE_COUNTS)?,
        ),
        None => {
            let rows = tiff
                .get(raw, ROWS_PER_STRIP)?
                .and_then(|v| v.first().copied())
                .map_or(height, |r| r as usize);
            (
                width,
                rows.min(height),
                tiff.need(raw, STRIP_OFFSETS)?,
                tiff.need(raw, STRIP_BYTE_COUNTS)?,
            )
        }
    };
    if tile_w == 0 || tile_h == 0 {
        return Err("linear DNG has a zero tile size".into());
    }
    let across = width.div_ceil(tile_w);
    let down = height.div_ceil(tile_h);
    if offsets.len() < across * down || counts.len() < across * down {
        return Err("linear DNG lists fewer tiles than its size needs".into());
    }

    let mut data = vec![0u16; width * height * 3];
    for ty in 0..down {
        for tx in 0..across {
            let t = ty * across + tx;
            let (start, len) = (offsets[t] as usize, counts[t] as usize);
            let tile = start
                .checked_add(len)
                .and_then(|end| tiff.bytes.get(start..end))
                .ok_or("linear DNG tile lies outside the file")?;
            let (samples, row_len) = if compression == LOSSLESS_JPEG {
                // A tile's lossless stream is its samples in row order, however the
                // encoder split them into JPEG rows and components.
                (decode_lossless_jpeg(tile, tile_w * tile_h * 3)?, tile_w * 3)
            } else {
                decode_baseline_jpeg(tile)?
            };

            let (x0, y0) = (tx * tile_w, ty * tile_h);
            let rows = tile_h.min(height - y0);
            let cols = tile_w.min(width - x0) * 3;
            let offset = (y0 * width + x0) * 3;
            if !tiles::copy_rows(&samples, row_len, &mut data, offset, width * 3, rows, cols) {
                return Err("linear DNG tile decoded smaller than its declared size".into());
            }
        }
    }
    Ok(data)
}

fn decode_baseline_jpeg(tile: &[u8]) -> Result<(Vec<u16>, usize), String> {
    let failed = |e: std::io::Error| format!("lossy DNG tile: {e}");
    let mut started = mozjpeg::Decompress::new_mem(tile)
        .map_err(failed)?
        .rgb()
        .map_err(failed)?;
    let width = started.width();
    let pixels: Vec<u8> = started.read_scanlines().map_err(failed)?;
    started.finish().map_err(failed)?;
    Ok((pixels.into_iter().map(u16::from).collect(), width * 3))
}

/// One value per RGB channel, as rawloader lays levels out (the fourth slot is unused).
fn per_channel(values: Option<Vec<f64>>, default: f64) -> [u16; 4] {
    let v = values.unwrap_or_default();
    let at = |i: usize| v.get(i).or(v.first()).copied().unwrap_or(default) as u16;
    [at(0), at(1), at(2), at(0)]
}

/// ColorMatrix2 over ColorMatrix1, sRGB if neither, as rawloader's DNG decoder chooses.
fn color_matrix(tiff: &Tiff, ifd0: &Ifd) -> Result<[[f32; 3]; 4], String> {
    let found = match tiff.get(ifd0, COLOR_MATRIX_2)? {
        Some(m) => Some(m),
        None => tiff.get(ifd0, COLOR_MATRIX_1)?,
    };
    let Some(m) = found else {
        return Ok([
            [0.412453, 0.357580, 0.180423],
            [0.212671, 0.715160, 0.072169],
            [0.019334, 0.119193, 0.950227],
            [0.0, 0.0, 0.0],
        ]);
    };
    if m.len() != 9 {
        return Err(format!("linear DNG colour matrix has {} entries", m.len()));
    }
    let mut out = [[0.0; 3]; 4];
    for (i, v) in m.iter().enumerate() {
        out[i / 3][i % 3] = *v as f32;
    }
    Ok(out)
}

/// Multipliers that make the as-shot white neutral: from AsShotNeutral, or from
/// AsShotWhiteXY through the colour matrix. NaN lets imagepipe pick its default.
fn white_balance(tiff: &Tiff, ifd0: &Ifd, xyz_to_cam: &[[f32; 3]; 4]) -> Result<[f32; 4], String> {
    let neutral = if let Some(n) = tiff.get(ifd0, AS_SHOT_NEUTRAL)?.filter(|n| n.len() >= 3) {
        [n[0] as f32, n[1] as f32, n[2] as f32]
    } else if let Some(xy) = tiff.get(ifd0, AS_SHOT_WHITE_XY)?.filter(|xy| xy.len() >= 2) {
        let (x, y) = (xy[0] as f32, xy[1] as f32);
        let xyz = [x / y, 1.0, (1.0 - x - y) / y];
        [0, 1, 2].map(|i| xyz_to_cam[i].iter().zip(xyz).map(|(m, v)| m * v).sum())
    } else {
        return Ok([f32::NAN; 4]);
    };
    Ok([
        neutral[0].recip(),
        neutral[1].recip(),
        neutral[2].recip(),
        f32::NAN,
    ])
}

#[derive(Clone, Copy)]
struct Entry {
    tag: u16,
    kind: u16,
    count: usize,
    /// Offset of the entry's 4-byte value field.
    field: usize,
}

#[derive(Clone)]
struct Ifd(Vec<Entry>);

impl Ifd {
    fn find(&self, tag: u16) -> Option<Entry> {
        self.0.iter().copied().find(|e| e.tag == tag)
    }

    fn has(&self, tag: u16) -> bool {
        self.find(tag).is_some()
    }
}

struct Tiff<'a> {
    bytes: &'a [u8],
    little: bool,
    first_ifd: usize,
}

impl<'a> Tiff<'a> {
    fn new(bytes: &'a [u8]) -> Option<Self> {
        let little = match bytes.get(0..2)? {
            b"II" => true,
            b"MM" => false,
            _ => return None,
        };
        let mut tiff = Tiff {
            bytes,
            little,
            first_ifd: 0,
        };
        if tiff.u16_at(2)? != 42 {
            return None;
        }
        tiff.first_ifd = tiff.u32_at(4)? as usize;
        Some(tiff)
    }

    fn u16_at(&self, at: usize) -> Option<u16> {
        let b: [u8; 2] = self.bytes.get(at..at.checked_add(2)?)?.try_into().ok()?;
        Some(if self.little {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        })
    }

    fn u32_at(&self, at: usize) -> Option<u32> {
        let b: [u8; 4] = self.bytes.get(at..at.checked_add(4)?)?.try_into().ok()?;
        Some(if self.little {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    }

    fn ifd(&self, at: usize) -> Result<Ifd, String> {
        let bad = || format!("DNG directory at {at} lies outside the file");
        let n = self.u16_at(at).ok_or_else(bad)? as usize;
        (0..n)
            .map(|i| {
                let e = at + 2 + i * 12;
                Ok(Entry {
                    tag: self.u16_at(e).ok_or_else(bad)?,
                    kind: self.u16_at(e + 2).ok_or_else(bad)?,
                    count: self.u32_at(e + 4).ok_or_else(bad)? as usize,
                    field: e + 8,
                })
            })
            .collect::<Result<_, _>>()
            .map(Ifd)
    }

    /// A numeric tag's values; `None` when the tag is absent.
    fn get(&self, ifd: &Ifd, tag: u16) -> Result<Option<Vec<f64>>, String> {
        let Some(e) = ifd.find(tag) else {
            return Ok(None);
        };
        let bad = || format!("DNG tag {tag} lies outside the file");
        let size = match e.kind {
            1 | 2 | 6 | 7 => 1usize,
            3 | 8 => 2,
            4 | 9 | 11 => 4,
            5 | 10 | 12 => 8,
            k => return Err(format!("DNG tag {tag} has unknown type {k}")),
        };
        let len = size.checked_mul(e.count).ok_or_else(bad)?;
        let start = if len <= 4 {
            e.field
        } else {
            self.u32_at(e.field).ok_or_else(bad)? as usize
        };
        start
            .checked_add(len)
            .filter(|&end| end <= self.bytes.len())
            .ok_or_else(bad)?;
        let values = (0..e.count).map(|i| {
            let at = start + i * size;
            // In range: the whole span was checked above.
            let u16v = || self.u16_at(at).unwrap_or(0);
            let u32v = |at| self.u32_at(at).unwrap_or(0);
            match e.kind {
                1 | 2 | 7 => f64::from(self.bytes[at]),
                6 => f64::from(self.bytes[at] as i8),
                3 => f64::from(u16v()),
                8 => f64::from(u16v() as i16),
                4 => f64::from(u32v(at)),
                9 => f64::from(u32v(at) as i32),
                11 => f64::from(f32::from_bits(u32v(at))),
                5 => f64::from(u32v(at)) / f64::from(u32v(at + 4)),
                10 => f64::from(u32v(at) as i32) / f64::from(u32v(at + 4) as i32),
                _ => {
                    let b: [u8; 8] = self.bytes[at..at + 8].try_into().unwrap_or_default();
                    if self.little {
                        f64::from_le_bytes(b)
                    } else {
                        f64::from_be_bytes(b)
                    }
                }
            }
        });
        Ok(Some(values.collect()))
    }

    fn need(&self, ifd: &Ifd, tag: u16) -> Result<Vec<f64>, String> {
        self.get(ifd, tag)?
            .ok_or_else(|| format!("linear DNG lacks tag {tag}"))
    }

    fn uint(&self, ifd: &Ifd, tag: u16) -> Result<u32, String> {
        let v = self.need(ifd, tag)?;
        v.first()
            .map(|&x| x as u32)
            .ok_or_else(|| format!("DNG tag {tag} is empty"))
    }

    fn ascii(&self, ifd: &Ifd, tag: u16) -> String {
        let text: Vec<u8> = self
            .get(ifd, tag)
            .ok()
            .flatten()
            .unwrap_or_default()
            .into_iter()
            .map(|b| b as u8)
            .take_while(|&b| b != 0)
            .collect();
        String::from_utf8_lossy(&text).into_owned()
    }
}

/// Decode one lossless (SOF3) Huffman JPEG into its samples in stream order: rows of
/// interleaved components. Any precision from 2 to 16 bits; sampling must be 1x1 and the
/// whole image one interleaved scan, as DNG requires. Errors unless it holds exactly
/// `expected` samples.
fn decode_lossless_jpeg(data: &[u8], expected: usize) -> Result<Vec<u16>, String> {
    let short = || "lossless JPEG is truncated".to_string();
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
                        *slot = Some(Huffman::new(&counts, symbols));
                    }
                    s = &rest[16 + n..];
                }
            }
            0xC3 => {
                let &[precision, h1, h0, w1, w0, n, ref comps @ ..] = seg else {
                    return Err(short());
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
                return Err(format!("JPEG frame type {marker:#X} is not lossless"));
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
                    .collect::<Result<Vec<_>, _>>()?;
                let predictor = seg[1 + 2 * n];
                let point_transform = u32::from(seg[3 + 2 * n] & 15);
                if !(1..=7).contains(&predictor) || point_transform >= u32::from(precision) {
                    return Err("lossless JPEG scan header is invalid".into());
                }
                if width * height * n != expected {
                    return Err(format!(
                        "lossless JPEG holds {} samples where {expected} were expected",
                        width * height * n
                    ));
                }
                let initial = 1u16 << (u32::from(precision) - point_transform - 1);
                return decode_scan(
                    &mut Bits::new(&data[pos.min(data.len())..]),
                    &comp_tables,
                    width,
                    expected,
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
) -> Result<Vec<u16>, String> {
    let n = tables.len();
    let stride = width * n;
    let mut out = vec![0u16; total];
    // A row's differences are decoded first, then its samples rebuilt by the verified
    // `reconstruct_row`; the categories below keep every difference in (-32768, 32768].
    let mut diffs = vec![0i32; stride];
    for row in 0..total / stride {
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
fn decode_difference(table: &Huffman, bits: &mut Bits) -> Result<i32, String> {
    Ok(match table.decode(bits)? {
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
        s => return Err(format!("lossless JPEG difference category {s} is invalid")),
    })
}

/// A canonical Huffman table, decoded by code length as T.81 Annex F describes.
#[derive(Default)]
struct Huffman {
    /// Per code length 1..=16: the largest code of that length (or -1), and the index into
    /// `symbols` minus the first code of that length.
    max_code: [i32; 17],
    offset: [i32; 17],
    symbols: Vec<u8>,
}

impl Huffman {
    fn new(counts: &[u8; 16], symbols: &[u8]) -> Self {
        let mut table = Huffman {
            symbols: symbols.to_vec(),
            ..Default::default()
        };
        let (mut code, mut index) = (0i32, 0i32);
        for len in 1..=16 {
            let count = i32::from(counts[len - 1]);
            table.offset[len] = index - code;
            table.max_code[len] = if count > 0 { code + count - 1 } else { -1 };
            code = (code + count) << 1;
            index += count;
        }
        table
    }

    fn decode(&self, bits: &mut Bits) -> Result<u8, String> {
        let peek = bits.peek16();
        for len in 1..=16 {
            let code = i32::from(peek >> (16 - len));
            if code <= self.max_code[len] {
                bits.consume(len as u32);
                let index = (code + self.offset[len]) as usize;
                return self
                    .symbols
                    .get(index)
                    .copied()
                    .ok_or_else(|| "lossless JPEG Huffman table is short".into());
            }
        }
        Err("lossless JPEG holds an invalid Huffman code".into())
    }
}

/// Entropy-coded bits with JPEG byte stuffing undone. Past the data (or at a marker) it
/// reads zeros, so a truncated tile decodes to garbage instead of reading out of bounds.
struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    buffer: u64,
    count: u32,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Bits {
            data,
            pos: 0,
            buffer: 0,
            count: 0,
        }
    }

    fn refill(&mut self) {
        while self.count <= 56 {
            let mut byte = 0;
            if let Some(&b) = self.data.get(self.pos) {
                if b != 0xFF {
                    byte = b;
                    self.pos += 1;
                } else if self.data.get(self.pos + 1) == Some(&0) {
                    byte = 0xFF;
                    self.pos += 2;
                } // else a marker: stay on it and feed zeros
            }
            self.buffer |= u64::from(byte) << (56 - self.count);
            self.count += 8;
        }
    }

    fn peek16(&mut self) -> u16 {
        self.refill();
        (self.buffer >> 48) as u16
    }

    fn consume(&mut self, n: u32) {
        self.buffer <<= n;
        self.count -= n;
    }

    fn take(&mut self, n: u32) -> u32 {
        self.refill();
        let v = (self.buffer >> (64 - n)) as u32;
        self.consume(n);
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A lossless-JPEG encoder written straight from T.81, independent of the decoder:
    /// every difference category gets a 5-bit code equal to its number.
    fn encode(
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

    fn pseudo_random(len: usize, max: u16) -> Vec<u16> {
        let mut state = 0x2545_F491_u32;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 16) % (u32::from(max) + 1)) as u16
            })
            .collect()
    }

    #[test]
    fn lossless_jpeg_round_trips_every_predictor() {
        for predictor in 1..=7 {
            for (comps, precision) in [(3, 8), (1, 12), (2, 16)] {
                let (width, height) = (7, 5);
                let max = ((1u32 << precision) - 1) as u16;
                let mut samples = pseudo_random(width * height * comps, max);
                samples[0] = max; // extremes stress the difference categories
                samples[1] = 0;
                let encoded = encode(&samples, width, comps, precision, predictor);
                let decoded = decode_lossless_jpeg(&encoded, samples.len())
                    .unwrap_or_else(|e| panic!("predictor {predictor}, {comps}x{precision}: {e}"));
                assert_eq!(
                    decoded, samples,
                    "predictor {predictor}, {comps}x{precision}"
                );
            }
        }
    }

    #[test]
    fn malformed_lossless_jpeg_errors_instead_of_panicking() {
        let samples = pseudo_random(4 * 3 * 3, 255);
        let encoded = encode(&samples, 4, 3, 8, 1);
        assert!(decode_lossless_jpeg(&encoded, samples.len() + 1).is_err());
        // Every cut inside the headers must fail; past them it is truncated entropy data,
        // which decodes to garbage but must still not panic.
        let scan = encoded.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap() + 2 + 12;
        for cut in 0..encoded.len() {
            let result = decode_lossless_jpeg(&encoded[..cut], samples.len());
            if cut < scan {
                assert!(result.is_err(), "cut {cut}");
            }
        }
    }

    #[test]
    fn non_tiff_bytes_are_left_to_rawloader() {
        assert!(matches!(decode(b"not a tiff at all"), Ok(None)));
    }

    /// A little-endian linear DNG of `width` x `height` RGB pixels in `tile` x `tile` 8-bit
    /// lossless-JPEG tiles, sample (x, y, c) holding `(y * width + x) * 3 + c`; `with_table`
    /// adds a linearization table that doubles every value.
    fn tiny_dng(width: usize, height: usize, tile: usize, with_table: bool) -> Vec<u8> {
        let mut tiles = Vec::new();
        for ty in 0..height.div_ceil(tile) {
            for tx in 0..width.div_ceil(tile) {
                let mut samples = vec![0u16; tile * tile * 3];
                for (i, s) in samples.iter_mut().enumerate() {
                    let (x, y, c) = (tx * tile + i / 3 % tile, ty * tile + i / 3 / tile, i % 3);
                    if x < width && y < height {
                        *s = ((y * width + x) * 3 + c) as u16;
                    }
                }
                tiles.push(encode(&samples, tile, 3, 8, 1));
            }
        }

        let entries = 11 + usize::from(with_table);
        let offsets_at = 8 + 2 + 12 * entries + 4;
        let counts_at = offsets_at + 4 * tiles.len();
        let table_at = counts_at + 4 * tiles.len();
        let mut data_at = table_at + 512;
        let tile_at: Vec<u32> = tiles
            .iter()
            .map(|t| {
                data_at += t.len();
                (data_at - t.len()) as u32
            })
            .collect();

        let n = tiles.len() as u32;
        // (tag, type, count, value or offset), in ascending tag order as TIFF requires.
        let mut fields = vec![
            (NEW_SUBFILE_TYPE, 4u16, 1u32, 0u32),
            (IMAGE_WIDTH, 4, 1, width as u32),
            (IMAGE_LENGTH, 4, 1, height as u32),
            (BITS_PER_SAMPLE, 3, 1, 8),
            (COMPRESSION, 3, 1, LOSSLESS_JPEG),
            (PHOTOMETRIC, 3, 1, LINEAR_RAW),
            (SAMPLES_PER_PIXEL, 3, 1, 3),
            (TILE_WIDTH, 4, 1, tile as u32),
            (TILE_LENGTH, 4, 1, tile as u32),
            (TILE_OFFSETS, 4, n, offsets_at as u32),
            (TILE_BYTE_COUNTS, 4, n, counts_at as u32),
        ];
        if with_table {
            fields.push((LINEARIZATION_TABLE, 3, 256, table_at as u32));
        }

        let mut out = b"II*\0\x08\0\0\0".to_vec();
        out.extend((entries as u16).to_le_bytes());
        for (tag, kind, count, value) in fields {
            out.extend(tag.to_le_bytes());
            out.extend(kind.to_le_bytes());
            out.extend(count.to_le_bytes());
            out.extend(value.to_le_bytes());
        }
        out.extend([0; 4]); // no next IFD
        out.extend(tile_at.iter().flat_map(|at| at.to_le_bytes()));
        out.extend(tiles.iter().flat_map(|t| (t.len() as u32).to_le_bytes()));
        out.extend((0..256u16).flat_map(|v| (v * 2).to_le_bytes()));
        tiles.iter().for_each(|t| out.extend(t));
        out
    }

    #[test]
    fn tiles_are_stitched_clipped_and_linearized() {
        // 5x3 in 2x2 tiles: a 3x2 grid whose last column and row are clipped.
        let (width, height) = (5, 3);
        let stored: Vec<u16> = (0..width * height * 3).map(|v| v as u16).collect();
        for (with_table, expected) in [
            (false, stored.clone()),
            (true, stored.iter().map(|v| v * 2).collect()),
        ] {
            let mut bytes = tiny_dng(width, height, 2, with_table);
            let raw = decode(&bytes)
                .unwrap()
                .expect("a linear DNG this decoder takes");
            assert_eq!((raw.width, raw.height, raw.cpp), (width, height, 3));
            let RawImageData::Integer(data) = &raw.data else {
                panic!("integer samples expected");
            };
            assert_eq!(*data, expected, "with_table {with_table}");
            // Without a table the white level is the 8-bit maximum; with one, the table's top.
            assert_eq!(raw.whitelevels[0], if with_table { 510 } else { 255 });

            // A tile cut short of its declared length is an error, not a panic.
            bytes.truncate(bytes.len() - 20);
            assert!(decode(&bytes).is_err());
        }
    }
}
