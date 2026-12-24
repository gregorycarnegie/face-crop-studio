//! TIFF directories, as DNG uses them. The verified [`tiff_reads`] does every read of the
//! file, which is untrusted input; this only finds entries and interprets their words.

pub(crate) mod reads;
pub(crate) mod tags;

use crate::{Error, Result};

/// One directory entry.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Entry {
    pub tag: u16,
    pub kind: u16,
    pub count: usize,
    /// Offset of the entry's 4-byte value field.
    pub field: usize,
}

/// One image file directory.
#[derive(Clone, Debug, Default)]
pub(crate) struct Ifd(Vec<Entry>);

impl Ifd {
    pub fn find(&self, tag: u16) -> Option<Entry> {
        self.0.iter().copied().find(|e| e.tag == tag)
    }

    pub fn has(&self, tag: u16) -> bool {
        self.find(tag).is_some()
    }
}

/// A TIFF file: its bytes, byte order and first directory.
pub(crate) struct Tiff<'a> {
    pub bytes: &'a [u8],
    pub little: bool,
    pub first_ifd: usize,
}

impl<'a> Tiff<'a> {
    /// The file's header, or `None` if `bytes` is not a TIFF.
    pub fn new(bytes: &'a [u8]) -> Option<Self> {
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
        // 42, or the magic numbers Panasonic (0x55) and Olympus ("RO", "RS") write instead.
        if !matches!(tiff.u16_at(2)?, 42 | 0x55 | 0x4F52 | 0x5352) {
            return None;
        }
        tiff.first_ifd = tiff.u32_at(4)? as usize;
        Some(tiff)
    }

    pub fn u16_at(&self, at: usize) -> Option<u16> {
        reads::word(self.bytes, at, 2, self.little).map(|v| v as u16)
    }

    pub fn u32_at(&self, at: usize) -> Option<u32> {
        reads::word(self.bytes, at, 4, self.little)
    }

    pub fn ifd(&self, at: usize) -> Result<Ifd> {
        let bad = || Error::from(format!("TIFF directory at {at} lies outside the file"));
        let n = self.u16_at(at).ok_or_else(bad)? as usize;
        (0..n)
            .map(|i| {
                // Saturating: a directory near usize::MAX is refused by the reads, not wrapped.
                let e = at.saturating_add(2 + i * 12);
                Ok(Entry {
                    tag: self.u16_at(e).ok_or_else(bad)?,
                    kind: self.u16_at(e.saturating_add(2)).ok_or_else(bad)?,
                    count: self.u32_at(e.saturating_add(4)).ok_or_else(bad)? as usize,
                    field: e.saturating_add(8),
                })
            })
            .collect::<Result<_>>()
            .map(Ifd)
    }

    /// The offset of the directory after the one at `at`; `None` at the end of the chain.
    pub fn next_ifd(&self, at: usize) -> Option<usize> {
        let n = usize::from(self.u16_at(at)?);
        let next = self.u32_at(at.checked_add(2 + n * 12)?)? as usize;
        (next != 0).then_some(next)
    }

    /// Where `e`'s values start: in the entry itself when they fit in four bytes.
    fn start(&self, e: Entry, bytes: usize) -> Result<usize> {
        if bytes <= 4 {
            Ok(e.field)
        } else {
            self.u32_at(e.field)
                .map(|at| at as usize)
                .ok_or_else(|| format!("TIFF tag {} lies outside the file", e.tag).into())
        }
    }

    /// Where the directory at `at` ends: its entries and every value they point at.
    pub fn ifd_end(&self, at: usize, ifd: &Ifd) -> usize {
        ifd.0.iter().fold(at + 2 + ifd.0.len() * 12 + 4, |end, &e| {
            let width = match e.kind {
                3 | 8 => 2,
                4 | 9 | 11 | 13 => 4,
                5 | 10 | 12 => 8,
                _ => 1,
            };
            let bytes = e.count.saturating_mul(width);
            match self.start(e, bytes) {
                Ok(start) if bytes > 4 => end.max(start.saturating_add(bytes)),
                _ => end,
            }
        })
    }

    /// A numeric tag's values; `None` when the tag is absent.
    pub fn get(&self, ifd: &Ifd, tag: u16) -> Result<Option<Vec<f64>>> {
        let Some(e) = ifd.find(tag) else {
            return Ok(None);
        };
        let bad = || Error::from(format!("TIFF tag {tag} lies outside the file"));
        // Word width, and words per value: rationals and doubles are two 32-bit words.
        let (width, per_value) = match e.kind {
            1 | 2 | 6 | 7 => (1usize, 1usize),
            3 | 8 => (2, 1),
            4 | 9 | 11 | 13 => (4, 1),
            5 | 10 | 12 => (4, 2),
            k => return Err(format!("TIFF tag {tag} has unknown type {k}").into()),
        };
        let n = e.count.checked_mul(per_value).ok_or_else(bad)?;
        let start = self.start(e, n.checked_mul(width).ok_or_else(bad)?)?;
        let w = reads::words(self.bytes, start, width, n, self.little).ok_or_else(bad)?;
        let pairs = w.as_chunks::<2>().0.iter();
        let values: Vec<f64> = match e.kind {
            1 | 2 | 3 | 4 | 7 | 13 => w.iter().map(|&v| f64::from(v)).collect(),
            6 => w.iter().map(|&v| f64::from(v as u8 as i8)).collect(),
            8 => w.iter().map(|&v| f64::from(v as u16 as i16)).collect(),
            9 => w.iter().map(|&v| f64::from(v as i32)).collect(),
            11 => w.iter().map(|&v| f64::from(f32::from_bits(v))).collect(),
            5 => pairs.map(|p| f64::from(p[0]) / f64::from(p[1])).collect(),
            10 => pairs
                .map(|p| f64::from(p[0] as i32) / f64::from(p[1] as i32))
                .collect(),
            _ => pairs
                .map(|p| {
                    // The first word holds the low half in little-endian files, the high in big.
                    let (low, high) = if self.little {
                        (p[0], p[1])
                    } else {
                        (p[1], p[0])
                    };
                    f64::from_bits(u64::from(high) << 32 | u64::from(low))
                })
                .collect(),
        };
        Ok(Some(values))
    }

    /// A tag's raw bytes (BYTE, ASCII or UNDEFINED); `None` when the tag is absent.
    pub fn bytes_of(&self, ifd: &Ifd, tag: u16) -> Result<Option<&'a [u8]>> {
        Ok(self.bytes_at(ifd, tag)?.map(|(_, b)| b))
    }

    /// [`Tiff::bytes_of`], with the offset in the file the bytes start at.
    pub fn bytes_at(&self, ifd: &Ifd, tag: u16) -> Result<Option<(usize, &'a [u8])>> {
        let Some(e) = ifd.find(tag) else {
            return Ok(None);
        };
        if !matches!(e.kind, 1 | 2 | 6 | 7) {
            return Err(format!("TIFF tag {tag} is not a byte array").into());
        }
        let start = self.start(e, e.count)?;
        start
            .checked_add(e.count)
            .and_then(|end| self.bytes.get(start..end))
            .map(|b| Some((start, b)))
            .ok_or_else(|| format!("TIFF tag {tag} lies outside the file").into())
    }

    pub fn need(&self, ifd: &Ifd, tag: u16) -> Result<Vec<f64>> {
        self.get(ifd, tag)?
            .ok_or_else(|| format!("DNG lacks tag {tag}").into())
    }

    pub fn uint(&self, ifd: &Ifd, tag: u16) -> Result<u32> {
        self.need(ifd, tag)?
            .first()
            .map(|&x| x as u32)
            .ok_or_else(|| format!("TIFF tag {tag} is empty").into())
    }

    /// A tag's first value, or `default` when the tag is absent or empty.
    pub fn uint_or(&self, ifd: &Ifd, tag: u16, default: u32) -> Result<u32> {
        Ok(self
            .get(ifd, tag)?
            .and_then(|v| v.first().copied())
            .map_or(default, |x| x as u32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use rstest::rstest;

    /// A one-directory TIFF in either byte order: a SHORT, a RATIONAL out of line, an inline
    /// 4-byte UNDEFINED array, a DOUBLE, and negative SBYTE, SSHORT, SLONG and SRATIONAL
    /// values with a FLOAT.
    fn sample(little: bool) -> Vec<u8> {
        let w16 = |v: u16| {
            if little {
                v.to_le_bytes()
            } else {
                v.to_be_bytes()
            }
        };
        let w32 = |v: u32| {
            if little {
                v.to_le_bytes()
            } else {
                v.to_be_bytes()
            }
        };
        let mut out = if little {
            b"II".to_vec()
        } else {
            b"MM".to_vec()
        };
        out.extend(w16(42));
        out.extend(w32(8));
        out.extend(w16(9));
        let data = 8 + 2 + 9 * 12 + 4;
        // A 16-bit value inline sits in the entry's first two bytes, whichever the order.
        let short = |v: u16| {
            if little {
                u32::from(v)
            } else {
                u32::from(v) << 16
            }
        };
        for (tag, kind, count, value) in [
            (259u16, 3u16, 1u32, short(7)),
            (282, 5, 1, data),
            (33422, 1, 4, u32::from_ne_bytes([0, 1, 1, 2])),
            (50000, 12, 1, data + 8),
            (50001, 6, 1, u32::from_ne_bytes([0xFD, 0, 0, 0])),
            (50002, 8, 1, short((-300i16) as u16)),
            (50003, 9, 1, (-70_000i32) as u32),
            (50004, 11, 1, 1.25f32.to_bits()),
            (50005, 10, 1, data + 16),
        ] {
            out.extend(w16(tag));
            out.extend(w16(kind));
            out.extend(w32(count));
            // Inline bytes keep file order; numbers go in the file's byte order.
            if kind == 1 || kind == 6 {
                out.extend(value.to_ne_bytes());
            } else {
                out.extend(w32(value));
            }
        }
        out.extend([0; 4]);
        out.extend(w32(3));
        out.extend(w32(2));
        let bits = 2.5f64.to_bits();
        let (low, high) = (bits as u32, (bits >> 32) as u32);
        if little {
            out.extend(w32(low));
            out.extend(w32(high));
        } else {
            out.extend(w32(high));
            out.extend(w32(low));
        }
        out.extend(w32((-3i32) as u32));
        out.extend(w32(2));
        out
    }

    #[rstest]
    fn a_directory_ends_after_its_last_value(#[values(true, false)] little: bool) {
        let bytes = sample(little);
        let tiff = Tiff::new(&bytes).unwrap();
        let ifd = tiff.ifd(tiff.first_ifd).unwrap();
        // The SRATIONAL out of line is last; inline values reach no further than the entries.
        assert_that!(tiff.ifd_end(tiff.first_ifd, &ifd), eq(bytes.len()));
        let inline = Ifd(ifd
            .0
            .iter()
            .copied()
            .filter(|e| e.count * 8 > 4 && e.kind < 5)
            .collect());
        assert_that!(
            tiff.ifd_end(8, &inline),
            eq(8 + 2 + inline.0.len() * 12 + 4)
        );
    }

    #[rstest]
    fn reads_every_kind_in_both_byte_orders(#[values(true, false)] little: bool) {
        let bytes = sample(little);
        let tiff = Tiff::new(&bytes).unwrap();
        let ifd = tiff.ifd(tiff.first_ifd).unwrap();
        assert_that!(tiff.uint(&ifd, 259), ok(eq(&7)));
        assert_that!(tiff.need(&ifd, 282), ok(elements_are![near(1.5, 1e-12)]));
        assert_eq!(tiff.bytes_of(&ifd, 33422), Ok(Some(&[0u8, 1, 1, 2][..])));
        assert_that!(tiff.need(&ifd, 50000), ok(elements_are![eq(&2.5)]));
        assert_that!(tiff.need(&ifd, 50001), ok(elements_are![eq(&-3.0)]));
        assert_that!(tiff.need(&ifd, 50002), ok(elements_are![eq(&-300.0)]));
        assert_that!(tiff.need(&ifd, 50003), ok(elements_are![eq(&-70_000.0)]));
        assert_that!(tiff.need(&ifd, 50004), ok(elements_are![eq(&1.25)]));
        assert_that!(tiff.need(&ifd, 50005), ok(elements_are![eq(&-1.5)]));
        assert_that!(tiff.get(&ifd, 1), ok(none()));
        assert_that!(tiff.uint_or(&ifd, 1, 9), ok(eq(&9)));
    }

    #[test]
    fn non_tiff_and_cut_files_are_refused_without_panicking() {
        assert!(Tiff::new(b"not a tiff").is_none());
        let bytes = sample(true);
        for cut in 0..bytes.len() {
            if let Some(tiff) = Tiff::new(&bytes[..cut])
                && let Ok(ifd) = tiff.ifd(tiff.first_ifd)
            {
                let _ = tiff.get(&ifd, 50000);
                let _ = tiff.bytes_of(&ifd, 33422);
            }
        }
    }
}
