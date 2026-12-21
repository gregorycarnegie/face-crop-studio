//! Opt-in: `FCS_RAW_SAMPLES=<dir>` decodes every DNG in the folder with fcs-raw and with
//! rawler, and requires the same samples wherever rawler can read the file. rawler is a
//! dev-dependency only, the oracle here; it is never linked into the library.

use std::path::PathBuf;

fn samples() -> Vec<PathBuf> {
    let Some(dir) = std::env::var_os("FCS_RAW_SAMPLES") else {
        eprintln!("FCS_RAW_SAMPLES is not set: skipped");
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("FCS_RAW_SAMPLES is a readable folder")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("dng")))
        .collect();
    files.sort();
    files
}

#[test]
fn dngs_match_rawler_sample_for_sample() {
    for path in samples() {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let bytes = std::fs::read(&path).unwrap();
        let ours = fcs_raw::decode(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        let developed = ours
            .develop()
            .unwrap_or_else(|e| panic!("{name}: develop: {e}"));
        assert_eq!(
            developed.pixels.len(),
            developed.width * developed.height * 3,
            "{name}"
        );

        let source = rawler::rawsource::RawSource::new_from_slice(&bytes);
        let theirs = match rawler::decode(&source, &rawler::decoders::RawDecodeParams::default()) {
            Ok(raw) => raw,
            Err(e) => {
                eprintln!(
                    "{name}: rawler cannot read it ({e}); fcs-raw decoded {}x{}",
                    ours.width, ours.height
                );
                continue;
            }
        };
        let rawler::RawImageData::Integer(data) = &theirs.data else {
            panic!("{name}: rawler returned float samples");
        };
        assert_eq!(
            (ours.width, ours.height, ours.cpp),
            (theirs.width, theirs.height, theirs.cpp),
            "{name}: size"
        );
        if ours.cpp == 1 {
            let differing = ours.data.iter().zip(data).filter(|(a, b)| a != b).count();
            assert_eq!(
                differing,
                0,
                "{name}: {differing} of {} samples differ",
                data.len()
            );
            eprintln!("{name}: {}x{} identical to rawler", ours.width, ours.height);
            continue;
        }
        // Linear DNGs: rawler dithers between linearization-table entries, overflowing to
        // black at the top entry, and its lossy-JPEG decode rounds differently. So: close
        // on average, and every large disagreement is a white of ours that rawler wrapped.
        let white = f64::from(ours.white[0]);
        let mean = ours
            .data
            .iter()
            .zip(data)
            .map(|(a, b)| f64::from(a.abs_diff(*b)))
            .sum::<f64>()
            / data.len() as f64;
        let unexplained = ours
            .data
            .iter()
            .zip(data)
            .filter(|&(&a, &b)| {
                f64::from(a.abs_diff(b)) > white / 4.0 && f64::from(a) < white * 0.9
            })
            .count();
        assert!(
            mean < white / 100.0,
            "{name}: mean difference {mean:.1} of {white}"
        );
        assert_eq!(
            unexplained, 0,
            "{name}: {unexplained} large differences that are not rawler's wrap"
        );
        eprintln!("{name}: within {mean:.1} of rawler on average, wraps aside");
    }
}
