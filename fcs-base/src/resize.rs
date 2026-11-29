//! Image resizing on the CPU through `fast_image_resize`, with `image`'s resampler as the
//! fallback. Moved out of `fcs-utils::image_utils` so the detector can resize without the codecs.

use fast_image_resize::{
    self as fir,
    images::{Image as FirImage, ImageRef as FirImageRef},
};
use image::{DynamicImage, RgbImage, RgbaImage, imageops::FilterType};
use std::borrow::Cow;

/// Resize an image to the requested resolution using the provided filter.
///
/// # Arguments
///
/// * `image` - The image to resize.
/// * `width` - The target width.
/// * `height` - The target height.
/// * `filter` - The sampling filter to use for resizing.
pub fn resize_image(image: &DynamicImage, width: u32, height: u32, filter: FilterType) -> RgbImage {
    if let Some(fast) = resize_image_fast(image, width, height, fir_alg(filter)) {
        return fast;
    }
    image.resize_exact(width, height, filter).to_rgb8()
}

/// Map an `image` filter to the SIMD equivalent in `fast_image_resize`.
///
/// `image::imageops::resize` samples pixel-by-pixel through `GenericImageView`, which profiling
/// showed to be ~60% of the whole `Quality` detection pipeline. The kernels below are the same
/// filters, so output is equivalent up to rounding.
fn fir_alg(filter: FilterType) -> fir::ResizeAlg {
    let experiment = std::env::var_os("FCS_RESIZE_ALG");
    fir_alg_with(
        filter,
        experiment
            .as_deref()
            .map(|v| v.to_string_lossy())
            .as_deref(),
    )
}

/// [`fir_alg`] with the experiment variable passed in, so it can be tested without setting a
/// process-wide environment variable while other tests resize in parallel.
fn fir_alg_with(filter: FilterType, experiment: Option<&str>) -> fir::ResizeAlg {
    // Experiment 51: FCS_RESIZE_ALG swaps the algorithm used for the `Quality` filter so a
    // candidate can be evaluated against production without a second build. Candidates are
    // quality-changing and none is adopted; `examples/resize_quality.rs` is what decides.
    if filter == FilterType::Triangle
        && let Some(alg) = experiment
    {
        if let Some(multiplicity) = alg.strip_prefix("super") {
            let m: u8 = multiplicity.parse().unwrap_or(2);
            return fir::ResizeAlg::SuperSampling(fir::FilterType::Bilinear, m);
        }
        if alg == "interp" {
            return fir::ResizeAlg::Interpolation(fir::FilterType::Bilinear);
        }
        // The `Speed` setting the application already exposes, reachable from the same
        // harness so experiment 54 could measure what that setting costs a detection.
        if alg == "nearest" {
            return fir::ResizeAlg::Nearest;
        }
    }
    match filter {
        FilterType::Nearest => fir::ResizeAlg::Nearest,
        FilterType::Triangle => fir::ResizeAlg::Convolution(fir::FilterType::Bilinear),
        FilterType::CatmullRom => fir::ResizeAlg::Convolution(fir::FilterType::CatmullRom),
        FilterType::Gaussian => fir::ResizeAlg::Convolution(fir::FilterType::Gaussian),
        FilterType::Lanczos3 => fir::ResizeAlg::Convolution(fir::FilterType::Lanczos3),
    }
}

fn resize_image_fast(
    image: &DynamicImage,
    width: u32,
    height: u32,
    alg: fir::ResizeAlg,
) -> Option<RgbImage> {
    let rgb: Cow<'_, RgbImage> = match image.as_rgb8() {
        Some(rgb) => Cow::Borrowed(rgb),
        None => Cow::Owned(image.to_rgb8()),
    };

    let out = resize_pixels_fast(
        rgb.as_raw(),
        rgb.width(),
        rgb.height(),
        fir::PixelType::U8x3,
        width,
        height,
        alg,
    )?;
    RgbImage::from_raw(width, height, out)
}

/// The RGBA counterpart of [`resize_image`], for callers that carry an alpha channel.
///
/// `crop_face_from_image` resizes an RGBA canvas -- the fill colour has an alpha, and rotation
/// needs somewhere to put the corners -- so it could not use the RGB path above and was still
/// going through `image::imageops::resize`. A batch profile put that one call at 10.9% of all
/// CPU over a 1239-image folder, the largest single cost left once the GPU cropper had gone
/// (experiment 88).
///
/// Alpha is convolved as a plain fourth channel (`use_alpha(false)`), which is what
/// `image::imageops::resize` does, so this is a speed change rather than a quality one.
/// Premultiplying would handle a transparent fill colour better -- colour would stop bleeding
/// out of fully transparent pixels -- but that is different output and belongs in its own
/// experiment.
///
/// Returns `None` if `fast_image_resize` rejects the request, leaving the caller to fall back.
pub fn resize_rgba_fast(
    image: &RgbaImage,
    width: u32,
    height: u32,
    filter: FilterType,
) -> Option<RgbaImage> {
    let out = resize_pixels_fast(
        image.as_raw(),
        image.width(),
        image.height(),
        fir::PixelType::U8x4,
        width,
        height,
        fir_alg(filter),
    )?;
    RgbaImage::from_raw(width, height, out)
}

/// Run one `fast_image_resize` convolution over raw interleaved bytes.
fn resize_pixels_fast(
    src_bytes: &[u8],
    src_width: u32,
    src_height: u32,
    pixel_type: fir::PixelType,
    width: u32,
    height: u32,
    alg: fir::ResizeAlg,
) -> Option<Vec<u8>> {
    let src = FirImageRef::new(src_width, src_height, src_bytes, pixel_type).ok()?;

    let mut dst = FirImage::new(width, height, pixel_type);
    // `use_alpha` defaults on and would premultiply; see `resize_rgba_fast`. It is ignored for
    // pixel types without an alpha channel, so setting it here is safe for both callers.
    let options = fir::ResizeOptions::new().resize_alg(alg).use_alpha(false);
    let threaded = threading_pays(alg, src_width, src_height);

    // Taken out of the thread-local for the duration and put back after, rather than held
    // borrowed across the resize. `resize` spreads itself over rayon, and in batch work
    // rayon is already busy with other images, so a thread blocked in here steals another
    // image's task and re-enters this function *on the same thread*. Holding a `RefCell`
    // borrow across that call panicked with "RefCell already borrowed" -- only ever under
    // nested parallelism, so single images and the test suite never saw it.
    //
    // A re-entrant call finds `None` and builds its own `Resizer`; the buffer reuse this
    // cache exists for is lost for that call only, and correctness does not depend on it.
    let mut resizer = RESIZER
        .with(|slot| slot.borrow_mut().take())
        .unwrap_or_default();

    let result = if threaded {
        resizer.resize(&src, &mut dst, &options)
    } else if let Some(pool) = single_thread_pool() {
        pool.install(|| resizer.resize(&src, &mut dst, &options))
    } else {
        resizer.resize(&src, &mut dst, &options)
    };

    RESIZER.with(|slot| *slot.borrow_mut() = Some(resizer));
    result.ok()?;

    Some(dst.into_vec())
}

thread_local! {
    /// One `Resizer` per thread, kept alive between calls for its scratch buffer.
    ///
    /// A separable convolution writes an intermediate image between the horizontal and
    /// vertical passes, and `fast_image_resize` holds that buffer inside the `Resizer`,
    /// growing it on demand and zeroing the new part. Building a `Resizer` per call threw
    /// the buffer away every time, so every resize re-zeroed it: for a 10 MP source the
    /// intermediate is 640x4240x3 = 8.1 MB, and profiling warm detection put that `memset`
    /// at 4.1% of all CPU time -- more than the decode of the model outputs.
    ///
    /// Thread-local rather than shared: `resize` needs `&mut`, and a mutex here would
    /// serialise the batch path. The cost is one retained buffer per thread that has ever
    /// resized, sized to the largest source that thread has seen.
    ///
    /// `Option` so a caller can take it out for the length of the resize instead of holding
    /// a borrow across it -- see `resize_image_fast` for why that distinction is load-bearing.
    static RESIZER: std::cell::RefCell<Option<fir::Resizer>> =
        const { std::cell::RefCell::new(None) };
}

/// Source pixels below which threading the resize costs more than it saves.
///
/// Measured on this workstation (32 rayon threads) by alternating a one-thread pool against
/// the default pool in one process, 640x640 output, bilinear: 0.6 MP 0.79x, 1.1 MP 0.85x,
/// 2.5 MP 0.80-0.89x, 5.5 MP 1.27x, 10.1 MP 1.46-1.58x, 22.1 MP 1.16-1.26x. Fork and join
/// cost a roughly fixed 0.10-0.17 ms, which is most of a small resize and a fraction of a
/// large one, so the crossover sits near 4 MP.
///
/// ponytail: one constant for every machine. It is a function of core count and memory
/// bandwidth, so a smaller or larger box has a different crossover; `examples/resize_threading.rs`
/// in fcs-core re-measures it if this ever looks wrong.
const RESIZE_THREADING_MIN_PIXELS: u32 = 4_000_000;

/// Whether to let `fast_image_resize` spread this resize across the rayon pool.
///
/// The crate reads its thread count from `rayon::current_num_threads()` and has no per-call
/// switch, so the only way to say no is to run it inside a one-thread pool.
fn threading_pays(alg: fir::ResizeAlg, width: u32, height: u32) -> bool {
    // Nearest just gathers one source pixel per output pixel: 0.17-0.22 ms even for a 22 MP
    // source, which is less than the cost of handing it to other threads. Measured 0.54-0.73x
    // at every size.
    if matches!(alg, fir::ResizeAlg::Nearest) {
        return false;
    }
    // Inside a rayon worker, always. Splitting each resize again within a batch that is
    // already parallel across images looks like oversubscription, and twice now it has
    // measured better anyway:
    //
    //  - Experiment 63: threading throughout ran 14.7-17.1 s against 19.2-24.4 s gated over
    //    four order-alternated pairs of a 1239-image folder at `Quality`. Rayon's work
    //    stealing absorbs the nesting, and the gate leaves cores idle on uneven image sizes
    //    and at the tail of the batch.
    //  - Experiment 88: saying no is not free. It means `single_thread_pool().install()`,
    //    and from a worker that is a cross-registry hop (`Registry::in_worker_cross`, 17.9%
    //    of all CPU in a batch profile) rather than an ordinary join. Yielding here took the
    //    same folder from a median 9.77 s to 8.03 s, ~18%, winning every pair in both orders.
    if rayon::current_thread_index().is_some() {
        return true;
    }
    // Off a worker the hop is cheap and the size gate decides, which is the only place it was
    // ever measured: one image at a time, threading a sub-4 MP resize really is 0.79-0.89x.
    width.saturating_mul(height) >= RESIZE_THREADING_MIN_PIXELS
}

/// A one-thread rayon pool, built once, used to hold `fast_image_resize` to a single core.
///
/// Returns `None` if the pool cannot be built, which sends the caller down the threaded path
/// rather than failing the resize -- slower than intended is better than no image.
///
/// **One pool for the whole process, so concurrent non-worker callers serialise on it.**
/// `threading_pays` returns true on a rayon worker, so nothing in this application reaches
/// here concurrently: the CLI folder job and watch mode are `par_iter`, the GUI's detection
/// entry points are `rayon::spawn`, and GUI batch export is `pool.install`. A caller that
/// detects from plain threads would be a different matter -- experiment 24 profiled exactly
/// that and found eight threads' resizes running one after another on this pool's single
/// core, one thread holding 31.5% of all CPU in the run, and per-process throughput capped
/// at about half what it reaches through rayon. If a plain-threaded caller ever appears,
/// this is what it will hit, and confining per calling thread rather than per process is
/// the fix.
fn single_thread_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| rayon::ThreadPoolBuilder::new().num_threads(1).build().ok())
        .as_ref()
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgb};
    use rayon::prelude::*;
    use rstest::rstest;

    /// Resizing from inside a rayon parallel iterator must not panic.
    ///
    /// `fast_image_resize` spreads a large resize over rayon, so a thread blocked in
    /// `resize` steals other queued work -- and in batch processing that work is another
    /// image's resize, re-entering `resize_image_fast` on the same thread. The `Resizer`
    /// cache originally held a `RefCell` borrow across the resize and panicked with
    /// "RefCell already borrowed" the moment two levels of parallelism met. A real folder
    /// of 1239 photos lost two thirds of its output to it while the whole test suite passed.
    ///
    /// The pool is deliberately small and the item count well above it: stealing only
    /// happens when a worker runs out of its own work while blocked inside `resize`, so a
    /// wide pool with one item per thread -- which is what an earlier version of this test
    /// did -- never triggers it and passes against the broken code.
    #[test]
    fn concurrent_resizes_do_not_re_enter_the_resizer_cache() {
        // Under RESIZE_THREADING_MIN_PIXELS on purpose. That is the branch handing the
        // resize to the one-thread pool, and `install` from a rayon worker lets that worker
        // pick up outer work while it waits -- which is how the re-entry happens. The real
        // failure was on small images for exactly this reason.
        let (w, h) = (1200u32, 800u32);
        assert!(
            w * h < RESIZE_THREADING_MIN_PIXELS,
            "must stay under the threading gate"
        );
        let sources: Vec<DynamicImage> = (0..64)
            .map(|i| {
                DynamicImage::ImageRgb8(RgbImage::from_fn(w, h, |x, y| {
                    image::Rgb([(x + i) as u8, (y + i) as u8, ((x ^ y) + i) as u8])
                }))
            })
            .collect();

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .expect("build small pool");

        let sizes: Vec<(u32, u32)> = pool.install(|| {
            sources
                .par_iter()
                .map(|image| resize_image(image, 640, 640, FilterType::Triangle).dimensions())
                .collect()
        });

        assert_eq!(sizes.len(), sources.len());
        assert!(sizes.iter().all(|&d| d == (640, 640)));
    }

    /// Threading the resize must not change a single pixel.
    ///
    /// `resize_image` hands large sources to the rayon pool and keeps small ones on one
    /// thread, so the same image resized either way has to come out identical -- otherwise
    /// detections would depend on how many cores the machine has.
    #[test]
    fn threading_gate_yields_inside_a_rayon_worker() {
        // Off a worker the size gate decides, and a small source is held to one core.
        let alg = fir::ResizeAlg::Convolution(fir::FilterType::Lanczos3);
        assert!(
            !threading_pays(alg, 512, 512),
            "small source gated off-worker"
        );

        // On a worker it must not, because saying no there means a cross-registry
        // `install()` hop that costs more than the threading it avoids (experiment 88).
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .expect("pool");
        assert!(
            pool.install(|| threading_pays(alg, 512, 512)),
            "small source must thread when a worker is already running it"
        );

        // Nearest is still refused everywhere: one source pixel per output pixel is
        // cheaper than handing the work to anyone.
        assert!(!pool.install(|| threading_pays(fir::ResizeAlg::Nearest, 512, 512)));
    }

    #[test]
    fn rgba_fast_resize_matches_imageops_within_rounding() {
        // Smooth, which is what a photograph looks like to a resampler. High-frequency noise
        // is the wrong fixture here: Lanczos3 has negative lobes, so two implementations
        // disagree far more at a hard edge without either being wrong -- across a real
        // 1239-image folder the worst crop still differed by 23 (experiment 88).
        //
        // Alpha runs against the colour ramp rather than with it, so a path that
        // premultiplied would divide colour by a different factor at each end and diverge
        // by much more than rounding.
        let source = image::RgbaImage::from_fn(600, 400, |x, y| {
            image::Rgba([
                (x / 3) as u8,
                (y / 2) as u8,
                ((x + y) / 4) as u8,
                (255 - x / 3) as u8,
            ])
        });

        let fast = resize_rgba_fast(&source, 128, 96, FilterType::Lanczos3).expect("fir resize");
        let reference = image::imageops::resize(&source, 128, 96, FilterType::Lanczos3);

        assert_eq!(fast.dimensions(), reference.dimensions());
        let worst = fast
            .as_raw()
            .iter()
            .zip(reference.as_raw())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .expect("non-empty");
        assert!(worst <= 2, "max channel difference {worst} is not rounding");
    }

    #[rstest]
    fn threaded_and_single_threaded_resize_agree(
        #[values(FilterType::Triangle, FilterType::Lanczos3, FilterType::Nearest)]
        filter: FilterType,
    ) {
        // Over RESIZE_THREADING_MIN_PIXELS, so the default path threads it.
        let (w, h) = (2400u32, 1800u32);
        assert!(
            w * h >= RESIZE_THREADING_MIN_PIXELS,
            "source must cross the gate"
        );
        let source = RgbImage::from_fn(w, h, |x, y| {
            image::Rgb([(x % 251) as u8, (y % 241) as u8, ((x ^ y) % 233) as u8])
        });
        let dynamic = DynamicImage::ImageRgb8(source);

        let single = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("single-thread pool");

        let threaded = resize_image(&dynamic, 640, 640, filter);
        let serial = single.install(|| resize_image(&dynamic, 640, 640, filter));
        assert_eq!(
            threaded.as_raw(),
            serial.as_raw(),
            "{filter:?} resize differs between one thread and many"
        );
    }

    #[test]
    fn the_resize_experiment_only_overrides_the_quality_filter() {
        use fir::{FilterType as Fir, ResizeAlg as Alg};
        let alg = fir_alg_with;
        assert!(matches!(
            alg(FilterType::Triangle, None),
            Alg::Convolution(Fir::Bilinear)
        ));
        assert!(matches!(
            alg(FilterType::Triangle, Some("interp")),
            Alg::Interpolation(Fir::Bilinear)
        ));
        assert!(matches!(
            alg(FilterType::Triangle, Some("nearest")),
            Alg::Nearest
        ));
        assert!(matches!(
            alg(FilterType::Triangle, Some("super3")),
            Alg::SuperSampling(Fir::Bilinear, 3)
        ));
        assert!(matches!(
            alg(FilterType::Triangle, Some("unknown")),
            Alg::Convolution(Fir::Bilinear)
        ));
        // Triangle is the Quality filter; the experiment leaves every other filter alone.
        assert!(matches!(
            alg(FilterType::Nearest, Some("interp")),
            Alg::Nearest
        ));
        assert!(matches!(
            alg(FilterType::CatmullRom, Some("nearest")),
            Alg::Convolution(Fir::CatmullRom)
        ));
    }

    #[test]
    fn the_fast_resizer_and_its_single_thread_pool_are_available() {
        let image = DynamicImage::ImageRgb8(RgbImage::from_fn(37, 23, |x, y| {
            image::Rgb([x as u8, y as u8, (x ^ y) as u8])
        }));
        let out = resize_image_fast(
            &image,
            11,
            7,
            fir::ResizeAlg::Convolution(fir::FilterType::Bilinear),
        )
        .expect("fast resize handles RGB8");
        assert_eq!(out.dimensions(), (11, 7));
        assert_eq!(single_thread_pool().expect("pool").current_num_threads(), 1);
    }

    #[test]
    fn resize_image_triangle_path() {
        // Triangle now maps onto the fast (SIMD) bilinear path rather than image's sampler.
        let mut image = ImageBuffer::<Rgb<u8>, _>::new(4, 4);
        for (x, y, pixel) in image.enumerate_pixels_mut() {
            *pixel = Rgb([(x * 40) as u8, (y * 40) as u8, 128]);
        }
        let dynamic = DynamicImage::ImageRgb8(image);
        let result = super::resize_image(&dynamic, 2, 2, FilterType::Triangle);
        assert_eq!(result.dimensions(), (2, 2));
    }

    #[test]
    fn fast_resize_matches_reference_nearest() {
        let mut image = ImageBuffer::<Rgb<u8>, _>::new(5, 3);
        for (x, y, pixel) in image.enumerate_pixels_mut() {
            let r = (x * 50 + y * 30) as u8;
            let g = (x * 20 + y * 60) as u8;
            let b = (x * 90 + y * 10) as u8;
            *pixel = Rgb([r, g, b]);
        }
        let dynamic = DynamicImage::ImageRgb8(image.clone());

        let expected = dynamic.resize_exact(7, 4, FilterType::Nearest).to_rgb8();
        let fast = resize_image(&dynamic, 7, 4, FilterType::Nearest);

        assert_eq!(fast.as_raw(), expected.as_raw());
    }
}
