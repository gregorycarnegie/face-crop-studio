//! fcs-raw against rawler on real files: best-of-5 decode and develop times, and how far
//! apart the developed images are. rawler runs in a one-thread pool, as Face Crop Studio
//! runs it, and on all threads.
//!
//! cargo run --release --example compare -- [--out <dir>] <file.dng>...
//! With --out, both developments are written as PPM for a side-by-side look.

use std::path::PathBuf;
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

fn rawler_develop(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    let source = rawler::rawsource::RawSource::new_from_slice(bytes);
    let raw = rawler::decode(&source, &rawler::decoders::RawDecodeParams::default())
        .map_err(|e| e.to_string())?;
    let image = rawler::imgop::develop::RawDevelop::default()
        .develop_intermediate(&raw)
        .map_err(|e| e.to_string())?
        .to_dynamic_image()
        .ok_or("mismatched buffer")?
        .to_rgb8();
    Ok((
        image.width() as usize,
        image.height() as usize,
        image.into_raw(),
    ))
}

fn write_ppm(path: PathBuf, width: usize, height: usize, pixels: &[u8]) {
    let mut out = format!("P6\n{width} {height}\n255\n").into_bytes();
    out.extend_from_slice(pixels);
    std::fs::write(&path, out).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

fn main() {
    let mut args = std::env::args().skip(1).peekable();
    let out = if args.peek().map(String::as_str) == Some("--out") {
        args.next();
        Some(PathBuf::from(args.next().expect("--out needs a folder")))
    } else {
        None
    };
    let one_thread = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    println!(
        "{:<28} {:>9} {:>9} {:>10} {:>10} {:>8}",
        "file", "fcs-raw", "rawler1", "rawler-all", "speedup1", "diff"
    );
    for file in args {
        let bytes = std::fs::read(&file).unwrap_or_else(|e| panic!("{file}: {e}"));
        let name: String = PathBuf::from(&file)
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .chars()
            .rev()
            .take(28)
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        let (ours_t, ours) = best(5, || fcs_raw::decode(&bytes).and_then(|raw| raw.develop()));
        let ours = match ours {
            Ok(image) => image,
            Err(e) => {
                println!("{name:<28} fcs-raw failed: {e}");
                continue;
            }
        };
        let (theirs1_t, theirs) = best(5, || one_thread.install(|| rawler_develop(&bytes)));
        let (theirs_t, _) = best(5, || rawler_develop(&bytes));
        let diff = match &theirs {
            Ok((w, h, px)) if (*w, *h) == (ours.width, ours.height) => {
                let sum: u64 = px
                    .iter()
                    .zip(&ours.pixels)
                    .map(|(a, b)| u64::from(a.abs_diff(*b)))
                    .sum();
                format!("{:.2}", sum as f64 / px.len() as f64)
            }
            Ok((w, h, _)) => format!("{w}x{h}"),
            Err(_) => "n/a".into(),
        };
        let ms = |d: Duration| format!("{:.0}ms", d.as_secs_f64() * 1e3);
        let rawler_ms = |t: Duration| {
            if theirs.is_ok() {
                ms(t)
            } else {
                "fails".into()
            }
        };
        let speedup = if theirs.is_ok() {
            format!("{:.2}x", theirs1_t.as_secs_f64() / ours_t.as_secs_f64())
        } else {
            "-".into()
        };
        println!(
            "{name:<28} {:>9} {:>9} {:>10} {:>10} {:>8}",
            ms(ours_t),
            rawler_ms(theirs1_t),
            rawler_ms(theirs_t),
            speedup,
            diff
        );
        if let Some(dir) = &out {
            std::fs::create_dir_all(dir).unwrap();
            let stem = PathBuf::from(&file)
                .file_stem()
                .unwrap()
                .to_string_lossy()
                .into_owned();
            write_ppm(
                dir.join(format!("{stem}.fcs-raw.ppm")),
                ours.width,
                ours.height,
                &ours.pixels,
            );
            if let Ok((w, h, px)) = &theirs {
                write_ppm(dir.join(format!("{stem}.rawler.ppm")), *w, *h, px);
            }
        }
    }
}
