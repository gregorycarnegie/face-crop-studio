//! Camera RAW decoding in safe Rust, with its parsers and bit-level code machine-checked:
//! Verus proves the readers that touch untrusted bytes (`tiff::reads`, `bits`, and the
//! `lines` beside each format) and Lean proves the geometry they are given (`geometry`).
//!
//! It reads DNG (`dng`) and the camera makers' own formats (`camera`); `develop` turns
//! either into an sRGB picture.
//!
//! ```no_run
//! let bytes = std::fs::read("photo.dng")?;
//! let raw = fcs_raw::decode(&bytes)?;
//! let image = raw.develop()?; // 8-bit sRGB (`develop16` for 16-bit); rotate by `raw.orientation`
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
#![forbid(unsafe_code)]

mod bits;
mod camera;
mod codecs;
mod develop;
mod dng;
mod geometry;
mod raw;
mod rendered;
#[cfg(test)]
mod seeds;
mod tiff;

#[cfg(fuzzing)]
#[doc(hidden)]
pub use bits::chains::ONE_PASS;
pub use develop::color::HueSatMap;
pub use develop::demosaic::Cfa;
pub use develop::{Rgb8, Rgb16};
pub use dng::opcodes::Warp;
pub use geometry::Rect;
pub use raw::{Black, MAX_PIXELS, Raw};

use camera::canon::{cr3, crw};
use camera::{arri, fuji, headerless, light, minolta, phaseone, sigma};
use codecs::bzip2;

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
    } else if sigma::is_x3f(bytes) {
        sigma::decode_within(bytes, max_pixels)
    } else if cr3::is_cr3(bytes) {
        cr3::decode_within(bytes, max_pixels)
    } else if light::is_lri(bytes) {
        light::decode_within(bytes, max_pixels)
    } else if rendered::is_jpeg(bytes) {
        // A Raspberry Pi JPEG carries its sensor's samples after the picture.
        headerless::decode_within(bytes, max_pixels).or_else(|_| rendered::jpeg(bytes, max_pixels))
    } else if rendered::is_cam(bytes) {
        rendered::cam(bytes, max_pixels)
    } else if bzip2::is_bzip2(bytes) {
        // A RAW file someone compressed; one level only, so streams cannot nest.
        let inner = bzip2::decompress(bytes, max_pixels.saturating_mul(4))?;
        if bzip2::is_bzip2(&inner) {
            return Err(Error::Unsupported(
                "bzip2 stream holds another bzip2 stream".into(),
            ));
        }
        decode_within(&inner, max_pixels)
    } else if tiff::Tiff::new(bytes).is_none() {
        headerless::decode_within(bytes, max_pixels)
    } else {
        camera::decode_within(bytes, max_pixels)
    }
}

/// Why a file could not be decoded or developed, each with a message that says more.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// Not a RAW file, or not of a format this crate knows.
    Unrecognized(String),
    /// A format this crate knows, written in a way it does not read.
    Unsupported(String),
    /// Over the limit given to [`decode_within`], or too large to work on. The size is the
    /// file's own claim, so a damaged file can come back as this too.
    TooLarge(String),
    /// Cut short, corrupt, or against its own format: what a plain message becomes.
    Damaged(String),
    /// A [`Raw`] whose fields disagree, given to [`Raw::develop`].
    Inconsistent(String),
}

impl Error {
    /// Refuses the size of `what`: over `max_pixels`, or else one no such file has.
    pub(crate) fn size(what: &str, w: usize, h: usize, max_pixels: usize) -> Self {
        let message = format!("{what} has unsupported size {w}x{h}");
        if w.saturating_mul(h) > max_pixels {
            Self::TooLarge(message)
        } else {
            Self::Damaged(message)
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (Self::Unrecognized(message)
        | Self::Unsupported(message)
        | Self::TooLarge(message)
        | Self::Damaged(message)
        | Self::Inconsistent(message)) = self;
        f.write_str(message)
    }
}

impl std::error::Error for Error {}

impl From<&str> for Error {
    fn from(message: &str) -> Self {
        Self::Damaged(message.to_owned())
    }
}

impl From<String> for Error {
    fn from(message: String) -> Self {
        Self::Damaged(message)
    }
}

/// The result of decoding.
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use rstest::rstest;

    #[rstest]
    #[case::empty(3, 0, 8, Error::Damaged)]
    #[case::at_the_limit(4, 2, 8, Error::Damaged)]
    #[case::over_it(3, 3, 8, Error::TooLarge)]
    #[case::past_counting(usize::MAX, 2, 8, Error::TooLarge)]
    fn a_refused_size_is_too_large_only_over_the_limit(
        #[case] w: usize,
        #[case] h: usize,
        #[case] max_pixels: usize,
        #[case] kind: fn(String) -> Error,
    ) {
        let want = kind(format!("A RAW has unsupported size {w}x{h}"));
        assert_that!(Error::size("A RAW", w, h, max_pixels), eq(&want));
    }

    #[rstest]
    #[case::nothing(b"", Error::Unrecognized)]
    #[case::text(b"not a photo", Error::Unrecognized)]
    #[case::a_cut_jpeg(b"\xFF\xD8\xFF", Error::Damaged)]
    #[case::a_cut_bzip2(b"BZh9\x31\x41\x59\x26\x53\x59", Error::Damaged)]
    fn other_files_and_damaged_ones_are_told_apart(
        #[case] bytes: &[u8],
        #[case] kind: fn(String) -> Error,
    ) {
        let error = decode(bytes).unwrap_err();
        assert_that!(error, eq(&kind(error.to_string())));
    }
}
