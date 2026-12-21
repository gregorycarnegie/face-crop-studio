#![no_main]
//! fcs-raw over arbitrary bytes: TIFF parsing, every tile decoder (packed, lossless and
//! lossy JPEG), levels and the colour tags, then development of whatever decodes.

use libfuzzer_sys::fuzz_target;

// A 1-megapixel limit keeps a crafted image size inside the fuzzer's 512 MiB allocation cap;
// production's 600-megapixel one is deliberate.
fuzz_target!(|data: &[u8]| {
    if let Ok(raw) = fcs_raw::decode_within(data, 1 << 20) {
        let _ = raw.develop();
    }
});
