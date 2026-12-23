#![no_main]
//! fcs-raw over arbitrary bytes: every container and decoder, then development of whatever
//! decodes. Streams read in pieces on every core must give what one pass over them gives, or
//! the same refusal; under `cfg(fuzzing)` pieces are small enough for these inputs to fill.

use libfuzzer_sys::fuzz_target;
use std::sync::atomic::Ordering::Relaxed;

// A 1-megapixel limit keeps a crafted image size inside the fuzzer's 512 MiB allocation cap;
// production's 600-megapixel one is deliberate.
// The fuzzer's thread does all of rayon's work: handing it to others takes longer than doing
// it on inputs this small, and would not repeat exactly.
fuzz_target!(init: {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).use_current_thread();
    pool.build_global().expect("the first pool");
}, |data: &[u8]| {
    let decode = |one_pass| {
        fcs_raw::ONE_PASS.store(one_pass, Relaxed);
        fcs_raw::decode_within(data, 1 << 20)
    };
    match (decode(true), decode(false)) {
        (Ok(want), Ok(raw)) => {
            assert_eq!((raw.width, raw.height), (want.width, want.height));
            assert_eq!(raw.partial, want.partial);
            assert!(raw.data == want.data, "samples differ from one pass's");
            let _ = raw.develop();
        }
        (Err(want), Err(e)) => assert_eq!(e.to_string(), want.to_string()),
        (want, got) => panic!("one pass: {:?}, in pieces: {:?}", want.err(), got.err()),
    }
});
