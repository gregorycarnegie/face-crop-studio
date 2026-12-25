//! The fuzz target's seeds, one per decoder path.

/// Regenerate the seeds of the `raw` fuzz target, which takes every format: one file per
/// DNG decoder path and one per other container, so the fuzzer starts past each magic. Run
/// with `FCS_RAW_SEEDS=../fuzz/seeds/raw cargo test -- --ignored write_fuzz_seeds`.
#[test]
#[ignore = "writes files"]
fn write_fuzz_seeds() {
    let dir = std::path::PathBuf::from(std::env::var_os("FCS_RAW_SEEDS").expect("FCS_RAW_SEEDS"));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, bytes) in all_seeds() {
        std::fs::write(dir.join(name), bytes).unwrap();
    }
}

#[test]
fn every_format_over_the_limit_is_too_large() {
    for (name, bytes) in all_seeds() {
        let got = crate::decode_within(&bytes, 1).map(|raw| (raw.width, raw.height));
        assert!(
            matches!(got, Err(crate::Error::TooLarge(_))),
            "{name}: {got:?}"
        );
    }
}

fn all_seeds() -> Vec<(&'static str, Vec<u8>)> {
    [
        crate::dng::tests::seed_files(),
        crate::camera::arri::tests::fuzz_seeds(),
        crate::camera::tests::fuzz_seeds(),
        crate::camera::canon::cr3::tests::fuzz_seeds(),
        crate::camera::canon::crw::tests::fuzz_seeds(),
        crate::camera::fuji::tests::fuzz_seeds(),
        crate::camera::light::tests::fuzz_seeds(),
        crate::camera::minolta::tests::fuzz_seeds(),
        crate::camera::phaseone::tests::fuzz_seeds(),
        crate::rendered::tests::fuzz_seeds(),
        crate::dng::tests::fuzz_seeds(),
        crate::camera::sigma::tests::fuzz_seeds(),
    ]
    .concat()
}

#[test]
fn every_seed_decodes_and_fits_the_fuzzers_input_cap() {
    for (name, bytes) in all_seeds() {
        // safety.yml runs the raw target with -max_len=65536; a longer seed is cut short.
        assert!(bytes.len() <= 65536, "{name}: {} bytes", bytes.len());
        crate::decode(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}
