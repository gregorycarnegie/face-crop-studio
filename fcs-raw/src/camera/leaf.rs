//! What Leaf's digital backs keep in their private data: the filter, the rotation and how the
//! rows are stored.

use crate::tiff::{Ifd, Tiff};

/// Leaf's private data, named entries ("PKTS"), one of which marks rows stored folded.
pub(crate) const LEAF_DATA: u16 = 0x8606;

/// The value of the entry `name` in a Leaf file's private data.
/// Each entry: "PKTS", a 4-byte version, a 40-byte name, a 4-byte size, the value.
pub(crate) fn entry<'a>(tiff: &Tiff<'a>, ifd0: &Ifd, name: &[u8]) -> Option<&'a [u8]> {
    let data = tiff.bytes_of(ifd0, LEAF_DATA).ok()??;
    let at = data.windows(4).enumerate().find_map(|(at, w)| {
        let named = data.get(at + 8..at + 48)?.split(|&b| b == 0).next() == Some(name);
        (w == b"PKTS" && named).then_some(at)
    })?;
    let size = u32::from_be_bytes(data.get(at + 48..at + 52)?.try_into().ok()?) as usize;
    data.get(at + 52..(at + 52).checked_add(size)?)
}

/// Whether a Leaf file stores its rows folded, top and bottom in turn: its private data
/// has a non-zero "Rows_data" entry, as only the AFi-II 12 of the corpus's Leaf backs does.
pub(crate) fn folded(tiff: &Tiff, ifd0: &Ifd) -> bool {
    entry(tiff, ifd0, b"Rows_data").is_some_and(|v| v.iter().any(|&b| b != 0))
}

/// A Leaf back's filter, its entry giving each position's colour (0 blue, 1 red, 2 and 3
/// the greens): "1 3 2 0" is RGGB and "2 0 1 3" GBRG, as LibRaw reads the corpus's three.
pub(crate) fn filter(tiff: &Tiff, ifd0: &Ifd) -> Option<[u8; 4]> {
    let text = entry(tiff, ifd0, b"CaptProf_mosaic_pattern")?;
    let codes = text
        .split(|&b| b == 0)
        .next()?
        .split(|b| b.is_ascii_whitespace());
    let colours: Option<Vec<u8>> = codes
        .map(|c| match c {
            b"0" => Some(2),
            b"1" => Some(0),
            b"2" | b"3" => Some(1),
            _ => None,
        })
        .collect();
    colours?.try_into().ok()
}

/// A Leaf back's rotation of the image (degrees, as text) as an EXIF orientation.
pub(crate) fn rotation(tiff: &Tiff, ifd0: &Ifd) -> Option<u32> {
    let text = entry(tiff, ifd0, b"ImgProf_rotation_angle")?;
    match text.split(|&b| b == 0).next()? {
        b"90" => Some(6),
        b"180" => Some(3),
        b"270" => Some(8),
        _ => None,
    }
}

/// Rows stored top, bottom, second, second from the bottom and so on, in their order.
pub(crate) fn unfold_rows(data: &[u16], w: usize, h: usize) -> Vec<u16> {
    let mut out = vec![0; data.len()];
    for (i, row) in data.chunks_exact(w).take(h).enumerate() {
        let y = if i % 2 == 0 { i / 2 } else { h - 1 - i / 2 };
        out[y * w..][..w].copy_from_slice(row);
    }
    out
}
