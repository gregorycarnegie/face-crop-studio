//! Uncompressed samples: how they can be packed into rows, and telling which way a file that
//! does not say has packed them.

use crate::bits::packed;
use crate::geometry;
use crate::{Error, Result};
use rayon::prelude::*;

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
        return Err(Error::Unsupported(format!(
            "{make} RAW samples are compressed in a way fcs-raw does not read yet"
        )));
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
pub(crate) fn roughness(v: &[u16], w: usize, rows: usize) -> (u64, u64) {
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
