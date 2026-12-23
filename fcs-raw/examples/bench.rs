//! Decode speed on real files: fcs-raw against rawler, both from bytes already in memory, best
//! of `BENCH_RUNS` (default 5). rawler runs on its default rayon pool (every thread); fcs-raw
//! as it is. Develop time is fcs-raw's alone, as rawler's develop differs in what it does.
//!
//! cargo run --release --example bench -- <file>...
//! BENCH_ONLY=fcs skips rawler; BENCH_DEVELOP=0 skips develop.

use std::time::{Duration, Instant};

fn best<T>(runs: usize, mut f: impl FnMut() -> T) -> (Duration, T) {
    let mut best = Duration::MAX;
    let mut last = None;
    for _ in 0..runs {
        let start = Instant::now();
        let value = f();
        best = best.min(start.elapsed());
        last = Some(value);
    }
    (best, last.unwrap())
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn main() {
    let runs: usize = std::env::var("BENCH_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    let rawler = std::env::var("BENCH_ONLY").as_deref() != Ok("fcs");
    let develop = std::env::var("BENCH_DEVELOP").as_deref() != Ok("0");
    println!(
        "{:<44} {:>7} {:>9} {:>9} {:>9} {:>7} {:>9}",
        "file", "MP", "fcs ms", "MP/s", "rawler", "ratio", "develop"
    );
    let (mut ours_total, mut theirs_total) = (0.0, 0.0);
    for file in std::env::args().skip(1) {
        let bytes = std::fs::read(&file).unwrap_or_else(|e| panic!("{file}: {e}"));
        let name: String = {
            let stem = std::path::Path::new(&file)
                .file_name()
                .unwrap()
                .to_string_lossy();
            let chars: Vec<char> = stem.chars().collect();
            chars[chars.len().saturating_sub(44)..].iter().collect()
        };
        let (ours, raw) = best(runs, || fcs_raw::decode(&bytes));
        let raw = match raw {
            Ok(raw) => raw,
            Err(e) => {
                println!("{name:<44} fcs-raw failed: {e}");
                continue;
            }
        };
        let mp = (raw.width * raw.height) as f64 / 1e6;
        let theirs = rawler.then(|| {
            best(runs, || {
                let source = rawler::rawsource::RawSource::new_from_slice(&bytes);
                rawler::decode(&source, &rawler::decoders::RawDecodeParams::default()).is_ok()
            })
        });
        let dev = develop.then(|| best(runs, || raw.develop().is_ok()).0);
        let (theirs_ms, ratio) = match theirs {
            Some((t, true)) => {
                theirs_total += ms(t);
                ours_total += ms(ours);
                (format!("{:.1}", ms(t)), format!("{:.2}x", ms(t) / ms(ours)))
            }
            Some((_, false)) => ("fails".into(), "-".into()),
            None => ("-".into(), "-".into()),
        };
        println!(
            "{name:<44} {mp:>7.1} {:>9.1} {:>9.0} {theirs_ms:>9} {ratio:>7} {:>9}",
            ms(ours),
            mp / ours.as_secs_f64(),
            dev.map_or("-".into(), |d| format!("{:.1}", ms(d))),
        );
    }
    println!(
        "total decode: fcs-raw {ours_total:.0} ms, rawler {theirs_total:.0} ms (where both decode)"
    );
}
