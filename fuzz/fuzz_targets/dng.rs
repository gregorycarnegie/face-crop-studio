#![no_main]
//! The linear-DNG rewrite over arbitrary bytes: TIFF parsing, Huffman tables, lossless JPEG,
//! tile placement and the in-place tag rewrite. Lossy tiles stop at the mozjpeg stub. The
//! modules sit at the crate root, where `linear_dng`'s `super::` finds its siblings.

use libfuzzer_sys::fuzz_target;

#[path = "../../fcs-utils/src/image_utils/huffman.rs"]
mod huffman;
#[path = "../../fcs-utils/src/image_utils/linear_dng.rs"]
#[allow(dead_code)]
mod linear_dng;
#[path = "../../fcs-utils/src/image_utils/tiff_reads.rs"]
mod tiff_reads;
#[path = "../../fcs-utils/src/image_utils/tiles.rs"]
mod tiles;

// A 1-megapixel limit keeps a crafted image size inside the fuzzer's 512 MiB allocation cap;
// production's 600-megapixel one is deliberate.
fuzz_target!(|data: &[u8]| {
    let _ = linear_dng::uncompress_within(data, 1 << 20);
});
