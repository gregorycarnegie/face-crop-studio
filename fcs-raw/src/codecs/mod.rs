//! Codecs that more than one format uses, or that wrap a whole file.

mod bwt;
pub(crate) mod bzip2;
pub(crate) mod inflate;
pub(crate) mod jpeg;
pub(crate) mod jpeg_lines;
pub(crate) mod jpeg_strips;
pub(crate) mod tiles;
pub(crate) mod vc5;
mod vc5_lines;
mod vc5_wavelet;
