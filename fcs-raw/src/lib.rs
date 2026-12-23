//! Camera RAW decoding in safe Rust, with its parsers and bit-level code machine-checked:
//! Verus proves the readers that touch untrusted bytes (`tiff_reads`, `huffman`, `tiles`,
//! `packed`) and Lean proves the geometry they are given (`geometry`).
//!
//! DNG is supported first: colour-filter and linear (demosaiced) images; uncompressed,
//! lossless-JPEG and lossy-JPEG tiles or strips; linearization tables, black-level
//! patterns and deltas, the active area and default crop, and the colour matrices.
//!
//! ```no_run
//! let bytes = std::fs::read("photo.dng")?;
//! let raw = fcs_raw::decode(&bytes)?;
//! let image = raw.develop()?; // 8-bit sRGB; rotate by `raw.orientation` to display
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
#![forbid(unsafe_code)]

mod arri;
mod arw6;
mod arw6_curve;
#[cfg(test)]
mod arw6_testenc;
mod bwt;
mod bzip2;
mod camera;
mod chain_runs;
mod chains;
mod cmyg;
mod color;
mod cr3;
mod cr3_lines;
mod cr3_wavelet;
mod crw;
mod crw_lines;
mod demosaic;
mod develop;
mod dng;
mod fit;
mod fuji;
mod geometry;
mod hasselblad;
mod headerless;
mod huffman;
mod inflate;
mod jpeg;
mod jpeg_lines;
mod kodak;
mod kodak_lines;
mod llvc;
mod lri;
mod minolta;
mod msb_bits;
mod msb_lines;
mod nikon;
mod nikon_lines;
mod olympus;
mod opcodes;
mod packed;
mod pana_lines;
mod panasonic;
mod pentax;
mod phaseone;
mod phaseone_lines;
mod radc;
mod radc_lines;
mod raf_lines;
mod rafc;
mod rendered;
mod samsung;
mod samsung_lines;
mod sony;
mod srf;
mod strips;
mod tiff;
mod tiff_reads;
mod tiles;
mod vc5;
mod vc5_lines;
mod vc5_wavelet;
mod words;
mod x3f;
mod x3f_lines;

pub use color::HueSatMap;
pub use demosaic::Cfa;
pub use develop::Rgb8;
pub use dng::{Black, MAX_PIXELS, Raw};
pub use geometry::Rect;
pub use opcodes::Warp;

/// Decode a RAW file's full-resolution image, refusing images over [`MAX_PIXELS`].
pub fn decode(bytes: &[u8]) -> Result<Raw> {
    decode_within(bytes, MAX_PIXELS)
}

/// Decode a RAW file's full-resolution image, refusing images over `max_pixels`: a DNG, or
/// a camera maker's own format. A JPEG, a Casio CAM file, or a RAW file compressed with bzip2,
/// opens too.
pub fn decode_within(bytes: &[u8], max_pixels: usize) -> Result<Raw> {
    // Every decoder's `w.saturating_mul(h) > max_pixels` then refuses a product that saturates,
    // and a few samples or bytes per pixel still fit in a usize.
    let max_pixels = max_pixels.min(usize::MAX / 16);
    if dng::is_dng(bytes) {
        dng::decode_within(bytes, max_pixels)
    } else if fuji::is_raf(bytes) {
        fuji::decode_within(bytes, max_pixels)
    } else if phaseone::is_iiq(bytes) {
        phaseone::decode_within(bytes, max_pixels)
    } else if arri::is_ari(bytes) {
        arri::decode_within(bytes, max_pixels)
    } else if minolta::is_mrw(bytes) {
        minolta::decode_within(bytes, max_pixels)
    } else if crw::is_crw(bytes) {
        crw::decode_within(bytes, max_pixels)
    } else if x3f::is_x3f(bytes) {
        x3f::decode_within(bytes, max_pixels)
    } else if cr3::is_cr3(bytes) {
        cr3::decode_within(bytes, max_pixels)
    } else if lri::is_lri(bytes) {
        lri::decode_within(bytes, max_pixels)
    } else if rendered::is_jpeg(bytes) {
        // A Raspberry Pi JPEG carries its sensor's samples after the picture.
        headerless::decode_within(bytes, max_pixels).or_else(|_| rendered::jpeg(bytes, max_pixels))
    } else if rendered::is_cam(bytes) {
        rendered::cam(bytes, max_pixels)
    } else if bzip2::is_bzip2(bytes) {
        // A RAW file someone compressed; one level only, so streams cannot nest.
        let inner = bzip2::decompress(bytes, max_pixels.saturating_mul(4))?;
        if bzip2::is_bzip2(&inner) {
            return Err("bzip2 stream holds another bzip2 stream".into());
        }
        decode_within(&inner, max_pixels)
    } else if tiff::Tiff::new(bytes).is_none() {
        headerless::decode_within(bytes, max_pixels)
    } else {
        camera::decode_within(bytes, max_pixels)
    }
}

/// Why a file could not be decoded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<&str> for Error {
    fn from(message: &str) -> Self {
        Self(message.to_owned())
    }
}

impl From<String> for Error {
    fn from(message: String) -> Self {
        Self(message)
    }
}

/// The result of decoding.
pub type Result<T> = std::result::Result<T, Error>;
