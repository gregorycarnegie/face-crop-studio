//! Image loading and decoding shared across the workspace: EXIF orientation, libjpeg-turbo for
//! JPEGs, and the optional RAW and HEIC decoders.

use anyhow::{Context, Result};
use image::{
    DynamicImage, ImageDecoder, ImageFormat, ImageReader, RgbImage, metadata::Orientation,
};
use std::path::Path;

/// Filename extensions recognized as decodable raster images across CLI and GUI.
/// Kept in lower-case; callers should normalize input before comparison.
///
/// Camera RAW extensions are only present when the `raw` feature is enabled, so file
/// dialogs and batch enqueue logic stay in sync with what [`load_image`] can decode.
pub const SUPPORTED_IMAGE_EXTENSIONS: &[&str] = &[
    "jpg",
    "jpeg",
    "png",
    "webp",
    "bmp",
    "tif",
    "tiff",
    // Unconditional, unlike raw/heic below: the `avif` and `avif-native` features
    // of the `image` dependency are always on, and dav1d is installed on all
    // three CI/release platforms for exactly this.
    "avif",
    #[cfg(feature = "raw")]
    "dng",
    #[cfg(feature = "raw")]
    "cr2",
    #[cfg(feature = "raw")]
    "cr3",
    #[cfg(feature = "raw")]
    "nef",
    #[cfg(feature = "raw")]
    "arw",
    #[cfg(feature = "raw")]
    "rw2",
    #[cfg(feature = "raw")]
    "orf",
    #[cfg(feature = "raw")]
    "raf",
    #[cfg(feature = "raw")]
    "srw",
    #[cfg(feature = "raw")]
    "pef",
    #[cfg(feature = "heic")]
    "heic",
    #[cfg(feature = "heic")]
    "heif",
    #[cfg(feature = "heic")]
    "hif",
];

/// Returns `true` if `ext` (case-insensitive) is one of the camera RAW formats routed
/// through [`fcs_raw`] (DNG) or [`rawler`] (the rest) rather than the `image` crate.
#[cfg(feature = "raw")]
fn is_raw_extension(ext: &str) -> bool {
    const RAW_EXTENSIONS: &[&str] = &[
        "dng", "cr2", "cr3", "nef", "arw", "rw2", "orf", "raf", "srw", "pef",
    ];
    RAW_EXTENSIONS
        .iter()
        .any(|raw| ext.eq_ignore_ascii_case(raw))
}

/// Decode a camera RAW file into an 8-bit sRGB image: demosaic, white balance, colour
/// calibration, the camera's default crop and sRGB gamma, then the file's orientation,
/// which is part of the photo here as it is for HEIC. DNGs go through our own `fcs_raw`;
/// other formats through `rawler`.
///
/// rawler catches panics in its decoders, but its develop step still has `panic!` and
/// `todo!` paths and runs on `rayon`. Simultaneous panics on many workers of the shared
/// global pool trip rayon's abort path, which a plain `catch_unwind`/thread join cannot
/// stop. Running in a dedicated single-thread pool means at most one panic occurs, so it
/// propagates cleanly to the `catch_unwind` here and becomes a recoverable `Err` instead of
/// crashing the app.
#[cfg(feature = "raw")]
fn load_raw_image(path: &Path) -> Result<DynamicImage> {
    use rawler::{
        Orientation as RawOrientation, decoders::RawDecodeParams, imgop::develop::RawDevelop,
        rawsource::RawSource,
    };

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .thread_name(|_| "fcs-raw-decode".into())
        .build()
        .context("failed to build RAW decode thread pool")?;

    let is_dng = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("dng"));
    let (developed, orientation) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.install(|| -> std::result::Result<_, String> {
            if is_dng {
                let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
                let mut raw = fcs_raw::decode(&bytes).map_err(|e| e.to_string())?;
                // Blackmagic DNGs ask for +2 to +4 EV on data already well exposed.
                raw.exposure = raw.exposure.min(1.0);
                let image = raw.develop().map_err(|e| e.to_string())?;
                let rgb = RgbImage::from_raw(image.width as u32, image.height as u32, image.pixels)
                    .ok_or("developed DNG has a mismatched buffer")?;
                return Ok((DynamicImage::ImageRgb8(rgb), raw.orientation));
            }
            let source = RawSource::new(path).map_err(|e| e.to_string())?;
            let params = RawDecodeParams::default();
            let decoder = rawler::get_decoder(&source).map_err(|e| e.to_string())?;
            let mut raw = decoder
                .raw_image(&source, &params, false)
                .map_err(|e| e.to_string())?;
            file_lone_unknown_matrix_under_d65(&mut raw.color_matrix);
            // DNGs carry the orientation on the raw image; CR2, NEF and others leave that
            // Normal and keep it only in their EXIF.
            let orientation = match raw.orientation {
                RawOrientation::Normal | RawOrientation::Unknown => decoder
                    .raw_metadata(&source, &params)
                    .ok()
                    .and_then(|m| m.exif.orientation)
                    .unwrap_or(1),
                o => o.to_u16(),
            };
            let developed = RawDevelop::default()
                .develop_intermediate(&raw)
                .map_err(|e| e.to_string())?
                .to_dynamic_image()
                .ok_or("developed RAW image has a mismatched buffer")?;
            Ok((developed, orientation))
        })
    }))
    .map_err(|_| {
        anyhow::anyhow!(
            "RAW decoder panicked on {} (unsupported camera/format variant)",
            path.display()
        )
    })?
    .map_err(|e| anyhow::anyhow!("failed to decode RAW image {}: {e}", path.display()))?;

    let mut image = DynamicImage::ImageRgb8(developed.to_rgb8());
    if let Some(o) = u8::try_from(orientation)
        .ok()
        .and_then(Orientation::from_exif)
    {
        image.apply_orientation(o);
    }
    Ok(image)
}

/// Without a CalibrationIlluminant tag (Adobe's linear DNG exports) the colour matrix is
/// filed under Unknown, which rawler's calibration skips for the identity: camera RGB is read
/// as XYZ and yellows come out red. D65 is the illuminant it looks for first, and how the
/// matrix was used before rawler. A file that names its illuminants is left alone.
#[cfg(feature = "raw")]
fn file_lone_unknown_matrix_under_d65(
    matrices: &mut std::collections::HashMap<
        rawler::imgop::xyz::Illuminant,
        rawler::imgop::xyz::FlatColorMatrix,
    >,
) {
    use rawler::imgop::xyz::Illuminant;
    if matrices.len() == 1
        && let Some(matrix) = matrices.remove(&Illuminant::Unknown)
    {
        matrices.insert(Illuminant::D65, matrix);
    }
}

/// Returns `true` if `ext` (case-insensitive) is a HEIC/HEIF container routed through
/// the native `libheif` decoder rather than the `image` crate.
#[cfg(feature = "heic")]
fn is_heic_extension(ext: &str) -> bool {
    const HEIC_EXTENSIONS: &[&str] = &["heic", "heif", "hif"];
    HEIC_EXTENSIONS.iter().any(|h| ext.eq_ignore_ascii_case(h))
}

/// Decode a HEIC/HEIF file into an 8-bit sRGB image via native `libheif`. libheif applies
/// the container's `irot`/`imir` orientation transforms during decode, so the result is
/// already upright (this is why HEIC routes the same way in `load_image_raw`).
#[cfg(feature = "heic")]
fn load_heic_image(path: &Path) -> Result<DynamicImage> {
    use libheif_rs::{ColorSpace, HeifContext, LibHeif, RgbChroma};

    let ctx = HeifContext::read_from_file(&path.to_string_lossy())
        .with_context(|| format!("failed to open HEIC image {}", path.display()))?;
    let handle = ctx
        .primary_image_handle()
        .with_context(|| format!("no primary image in {}", path.display()))?;
    let image = LibHeif::new()
        .decode(&handle, ColorSpace::Rgb(RgbChroma::Rgb), None)
        .with_context(|| format!("failed to decode HEIC image {}", path.display()))?;

    let planes = image.planes();
    let plane = planes
        .interleaved
        .context("HEIC decode returned no interleaved RGB plane")?;
    let width = plane.width as usize;
    let height = plane.height as usize;
    let buf = pack_rows(plane.data, width, height, plane.stride)
        .context("HEIC plane is shorter than its stride and size claim")?;

    let rgb = RgbImage::from_raw(width as u32, height as u32, buf)
        .context("HEIC decode produced a mismatched buffer")?;
    Ok(DynamicImage::ImageRgb8(rgb))
}

#[cfg(any(feature = "heic", test))]
use rows::pack_rows;

fn is_avif(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("avif"))
}

/// Decode an AVIF with its rotation and mirror applied. Like HEIC's, they are part of the
/// image rather than metadata, so `load_image_raw` applies them too.
fn load_avif(path: &Path) -> Result<DynamicImage> {
    let mut bytes =
        std::fs::read(path).with_context(|| format!("failed to open image {}", path.display()))?;
    let (transforms, _) = avif_boxes::prepare(&mut bytes);
    let image = ImageReader::with_format(std::io::Cursor::new(bytes), ImageFormat::Avif)
        .decode()
        .with_context(|| format!("failed to decode image {}", path.display()))?;
    Ok(apply_avif_transforms(image, &transforms))
}

/// `image` with `transforms` applied in order.
fn apply_avif_transforms(
    mut image: DynamicImage,
    transforms: &[avif_boxes::Transform],
) -> DynamicImage {
    use avif_boxes::Transform;

    for t in transforms {
        image = match t {
            Transform::Rotate(1) => image.rotate270(), // a quarter turn anticlockwise
            Transform::Rotate(2) => image.rotate180(),
            Transform::Rotate(3) => image.rotate90(),
            Transform::Mirror(0) => image.flipv(),
            Transform::Mirror(_) => image.fliph(),
            Transform::Rotate(_) => image,
        };
    }
    image
}
mod avif_boxes;
#[cfg(any(feature = "heic", test))]
mod rows;
mod unpack;
pub use unpack::unpack_rows;

/// Returns `true` if the given path's extension is in [`SUPPORTED_IMAGE_EXTENSIONS`].
pub fn is_supported_image_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|ext| {
            SUPPORTED_IMAGE_EXTENSIONS
                .iter()
                .any(|supported| ext.eq_ignore_ascii_case(supported))
        })
        .unwrap_or(false)
}

/// Load an image from disk into memory.
///
/// # Arguments
///
/// * `path` - The path to the image file.
pub fn load_image<P: AsRef<Path>>(path: P) -> Result<DynamicImage> {
    let path_ref = path.as_ref();

    // libjpeg-turbo decodes the fixture corpus about 1.23x faster, and decode is the
    // largest cost in processing a folder. It disagrees with the `image` decoder by up to
    // 5/255 on a channel -- the JPEG standard leaves IDCT precision open and both are
    // valid -- which moves detection boxes by about a pixel. That difference was reviewed
    // against real crops before this became the default.
    if path_ref
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg"))
        && let Some(image) = decode_jpeg_turbo(path_ref, true)
    {
        return Ok(image);
    }

    #[cfg(feature = "raw")]
    if path_ref
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(is_raw_extension)
    {
        return load_raw_image(path_ref);
    }

    #[cfg(feature = "heic")]
    if path_ref
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(is_heic_extension)
    {
        return load_heic_image(path_ref);
    }

    if is_avif(path_ref) {
        return load_avif(path_ref);
    }

    let reader = ImageReader::open(path_ref)
        .with_context(|| format!("failed to open image {}", path_ref.display()))?
        .with_guessed_format()
        .with_context(|| format!("failed to guess image format for {}", path_ref.display()))?;

    let mut decoder = reader
        .into_decoder()
        .with_context(|| format!("failed to create decoder for {}", path_ref.display()))?;

    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let mut image = DynamicImage::from_decoder(decoder)
        .with_context(|| format!("failed to decode image {}", path_ref.display()))?;
    image.apply_orientation(orientation);
    Ok(image)
}

/// Load an image from disk without applying EXIF orientation.
/// Decode a JPEG with libjpeg-turbo, or `None` to fall back to the ordinary path.
///
/// Needs NASM at build time. Without it `mozjpeg-sys` quietly compiles libjpeg-turbo's
/// scalar C fallback, which is *slower* than the decoder this replaces -- see
/// CONTRIBUTING.md. The release workflow installs NASM and fails if it is missing.
///
/// Returns `None` rather than an error for anything unusual -- a CMYK or 16-bit file, a
/// truncated one, a `.jpg` that is not a JPEG at all -- because the caller has a decoder
/// that handles more formats than this one does and should simply use it. Only the common
/// case is taken here.
///
/// With `apply_exif_orientation`, orientation comes from `image`'s EXIF parsing: building
/// the decoder reads headers and not pixels, so asking it costs nothing and avoids a second
/// EXIF implementation disagreeing with the first about which way a photo goes. Without it,
/// the pixels are returned as stored -- matching [`load_image_raw`].
fn decode_jpeg_turbo(path: &Path, apply_exif_orientation: bool) -> Option<DynamicImage> {
    let bytes = std::fs::read(path).ok()?;

    let orientation = if apply_exif_orientation {
        let mut decoder = ImageReader::new(std::io::Cursor::new(&bytes))
            .with_guessed_format()
            .ok()?
            .into_decoder()
            .ok()?;
        decoder.orientation().unwrap_or(Orientation::NoTransforms)
    } else {
        Orientation::NoTransforms
    };

    let decompress = mozjpeg::Decompress::new_mem(&bytes).ok()?;

    // libjpeg has no CMYK/YCCK -> RGB conversion, so `rgb()` below trips its fatal error
    // handler, and mozjpeg installs that handler as `extern "C-unwind"`: it unwinds out of C
    // instead of returning an error, so the panic escapes this function's `Option` and takes
    // the process down with it -- no message, no output file. One such image killed a batch
    // of 12,416 after 12,387 of them had been processed. The `image` crate decodes these, so
    // leave them to the fallback below.
    if matches!(
        decompress.color_space(),
        mozjpeg::ColorSpace::JCS_CMYK | mozjpeg::ColorSpace::JCS_YCCK
    ) {
        return None;
    }

    let mut started = decompress.rgb().ok()?;
    let (width, height) = (started.width(), started.height());
    let pixels: Vec<u8> = started.read_scanlines().ok()?;
    started.finish().ok()?;

    let buffer = RgbImage::from_raw(
        u32::try_from(width).ok()?,
        u32::try_from(height).ok()?,
        pixels,
    )?;
    let mut image = DynamicImage::ImageRgb8(buffer);
    image.apply_orientation(orientation);
    Some(image)
}

/// Decode an image without applying the normal EXIF-orientation correction.
///
/// Unlike [`load_image`], ordinary image formats retain their stored orientation.
/// This does not mean camera RAW specifically: camera RAW and HEIC files use
/// their dedicated decoders when the `raw` and `heic` features are enabled.
/// Returns an error if the file cannot be opened, identified, or decoded.
pub fn load_image_raw<P: AsRef<Path>>(path: P) -> Result<DynamicImage> {
    let path_ref = path.as_ref();

    // Here as well as in `load_image`: the GUI picks between the two loaders on the
    // auto-orient setting, so covering only one would decode a detection with one decoder
    // and its export with the other inside a single run.
    if path_ref
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg"))
        && let Some(image) = decode_jpeg_turbo(path_ref, false)
    {
        return Ok(image);
    }

    #[cfg(feature = "raw")]
    if path_ref
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(is_raw_extension)
    {
        return load_raw_image(path_ref);
    }

    #[cfg(feature = "heic")]
    if path_ref
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(is_heic_extension)
    {
        return load_heic_image(path_ref);
    }

    if is_avif(path_ref) {
        return load_avif(path_ref);
    }

    ImageReader::open(path_ref)
        .with_context(|| format!("failed to open image {}", path_ref.display()))?
        .with_guessed_format()
        .with_context(|| format!("failed to guess image format for {}", path_ref.display()))?
        .decode()
        .with_context(|| format!("failed to decode image {}", path_ref.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    /// A four-component JPEG must not take the process down.
    ///
    /// `decode_jpeg_turbo` returns `Option` so an awkward file falls through to the `image`
    /// crate, but a CMYK/YCCK source made libjpeg's fatal error handler unwind through C
    /// before that could happen: the whole run died with no message and wrote no output.
    /// Without the colour-space check this test fails on that panic; in the CLI, where
    /// nothing catches it, the same panic ends the run and writes no output at all.
    #[test]
    fn cmyk_jpeg_falls_back_instead_of_crashing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("cmyk.jpg");
        let (width, height) = (16usize, 8usize);

        let mut encoder = mozjpeg::Compress::new(mozjpeg::ColorSpace::JCS_CMYK);
        encoder.set_size(width, height);
        encoder.set_quality(90.0);
        let mut started = encoder
            .start_compress(std::fs::File::create(&path).expect("create fixture"))
            .expect("start CMYK compress");
        started
            .write_scanlines(&vec![128u8; width * height * 4])
            .expect("write CMYK scanlines");
        started.finish().expect("finish CMYK fixture");

        let image = load_image(&path).expect("a CMYK JPEG must decode via the fallback");
        assert_eq!(
            (image.width(), image.height()),
            (width as u32, height as u32)
        );
    }

    #[rstest]
    fn is_supported_image_path_rejects_other_extensions_and_bare_names(
        #[values(
            "notes.txt",
            "video.mp4",
            "archive.zip",
            "model.onnx",
            "settings.json",
            "README",
            "archive.tar.gz"
        )]
        name: &str,
    ) {
        // The function had only positive cases, so replacing it with `true`
        // wholesale went unnoticed — which would make the app try to decode
        // every file in a directory.
        assert!(
            !is_supported_image_path(Path::new(name)),
            "{name} must not be treated as an image"
        );

        // A representative positive case, so the test fails if the list breaks
        // rather than passing because everything returns false.
        assert!(is_supported_image_path(Path::new("photo.png")));
    }

    #[test]
    fn pack_rows_drops_the_stride_padding_and_rejects_a_short_plane() {
        // Two pixels (6 bytes) per row padded to a stride of 7: every seventh byte is padding.
        let data: Vec<u8> = (0..21).collect();
        let expected: Vec<u8> = [0..6, 7..13, 14..20].into_iter().flatten().collect();
        assert_eq!(pack_rows(&data, 2, 3, 7), Some(expected));
        assert_eq!(
            pack_rows(&data, 2, 4, 7),
            None,
            "a fourth row runs past the end"
        );
    }

    #[test]
    fn jpegs_decode_through_libjpeg_turbo_in_both_loaders() {
        // High-frequency content, where libjpeg-turbo's IDCT and the image crate's differ; the
        // assert_ne at the end proves this fixture can tell the two decoders apart at all.
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("noise.jpg");
        let noise = RgbImage::from_fn(64, 48, |x, y| {
            image::Rgb([
                ((x * 37 + y * 91) % 256) as u8,
                ((x * 53 + y * 17) % 256) as u8,
                ((x * 11 + y * 29) % 256) as u8,
            ])
        });
        DynamicImage::ImageRgb8(noise)
            .save(&path)
            .expect("encode jpeg");

        let turbo = decode_jpeg_turbo(&path, false)
            .expect("libjpeg-turbo decodes a plain JPEG")
            .to_rgb8();
        assert_eq!(turbo.dimensions(), (64, 48));
        assert_eq!(load_image(&path).expect("load_image").to_rgb8(), turbo);
        assert_eq!(
            load_image_raw(&path).expect("load_image_raw").to_rgb8(),
            turbo
        );

        let image_crate = ImageReader::open(&path)
            .expect("open")
            .decode()
            .expect("decode")
            .to_rgb8();
        assert_ne!(
            turbo, image_crate,
            "the fixture must separate the two decoders"
        );
    }

    #[test]
    fn load_image_errors_on_missing_file() {
        let result = super::load_image("/nonexistent/path/image.png");
        assert!(result.is_err());
    }

    #[test]
    fn avif_extension_is_supported_case_insensitively() {
        // Unconditional, unlike the raw/heic cases below — no feature gate.
        assert!(is_supported_image_path(Path::new("portrait.avif")));
        assert!(is_supported_image_path(Path::new("PORTRAIT.AVIF")));
    }

    #[test]
    fn avif_transforms_turn_anticlockwise_and_axis_0_swaps_top_and_bottom() {
        use super::avif_boxes::Transform;
        use image::GrayImage;
        // 1 2
        // 3 4
        let image = DynamicImage::ImageLuma8(GrayImage::from_raw(2, 2, vec![1, 2, 3, 4]).unwrap());
        let pixels = |t: &[Transform]| {
            super::apply_avif_transforms(image.clone(), t)
                .into_luma8()
                .into_raw()
        };
        assert_eq!(pixels(&[Transform::Rotate(1)]), [2, 4, 1, 3]);
        assert_eq!(pixels(&[Transform::Rotate(2)]), [4, 3, 2, 1]);
        assert_eq!(pixels(&[Transform::Rotate(3)]), [3, 1, 4, 2]);
        assert_eq!(pixels(&[Transform::Mirror(0)]), [3, 4, 1, 2]);
        assert_eq!(pixels(&[Transform::Mirror(1)]), [2, 1, 4, 3]);
        // Order matters: the kimono sample's rotate-then-mirror, and the reverse.
        assert_eq!(
            pixels(&[Transform::Rotate(1), Transform::Mirror(0)]),
            [1, 3, 2, 4]
        );
        assert_eq!(
            pixels(&[Transform::Mirror(0), Transform::Rotate(1)]),
            [4, 2, 3, 1]
        );
    }

    #[test]
    fn avif_round_trips_through_save_and_load() {
        // AVIF output was already wired up while the extension was missing from
        // SUPPORTED_IMAGE_EXTENSIONS, so the app could write a file it then
        // refused to open. This asserts both halves work, and doubles as the
        // check that dav1d is actually linked for decode — without it the
        // `avif-native` feature is dead weight on all three platforms.
        use crate::output::{
            ImageFormatHint, MetadataContext, OutputOptions, PngCompression, save_dynamic_image,
        };
        use image::GenericImageView as _;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("crop.avif");

        let mut src = image::RgbImage::new(16, 16);
        for (x, y, px) in src.enumerate_pixels_mut() {
            *px = image::Rgb([(x * 16) as u8, (y * 16) as u8, 128]);
        }
        let src = DynamicImage::ImageRgb8(src);

        let options = OutputOptions {
            format: Some(ImageFormatHint::Avif),
            auto_detect: true,
            jpeg_quality: 90,
            png_compression: PngCompression::Default,
            metadata: Default::default(),
        };
        save_dynamic_image(&src, &path, &options, &MetadataContext::default())
            .expect("AVIF encode");

        let loaded = super::load_image(&path).expect("AVIF decode");
        assert_eq!(loaded.dimensions(), (16, 16));
    }

    #[cfg(feature = "raw")]
    #[test]
    fn raw_extensions_are_supported_and_classified() {
        assert!(is_supported_image_path(Path::new("photo.DNG")));
        assert!(is_supported_image_path(Path::new("shot.cr2")));
        assert!(is_raw_extension("NeF"));
        assert!(!is_raw_extension("png"));
    }

    #[cfg(feature = "raw")]
    #[test]
    fn only_a_lone_unknown_colour_matrix_is_refiled_under_d65() {
        use rawler::imgop::xyz::Illuminant;
        use std::collections::HashMap;

        let mut lone = HashMap::from([(Illuminant::Unknown, vec![3.0; 9])]);
        file_lone_unknown_matrix_under_d65(&mut lone);
        assert_eq!(lone, HashMap::from([(Illuminant::D65, vec![3.0; 9])]));

        // Named illuminants beside it: rawler can pick one, so nothing moves.
        let named = HashMap::from([
            (Illuminant::Unknown, vec![3.0; 9]),
            (Illuminant::A, vec![7.0; 9]),
        ]);
        let mut kept = named.clone();
        file_lone_unknown_matrix_under_d65(&mut kept);
        assert_eq!(kept, named);
    }

    #[cfg(feature = "raw")]
    #[test]
    fn load_image_rejects_malformed_raw_without_panicking() {
        let dir = tempfile::tempdir().unwrap();
        let bogus = dir.path().join("not_really.dng");
        std::fs::write(&bogus, b"this is not a raw file").unwrap();
        // Must route to the RAW decoder and return an Err, not panic.
        assert!(super::load_image(&bogus).is_err());
    }

    #[cfg(feature = "heic")]
    #[test]
    fn heic_extensions_are_supported_and_classified() {
        assert!(is_supported_image_path(Path::new("photo.HEIC")));
        assert!(is_supported_image_path(Path::new("shot.heif")));
        assert!(is_heic_extension("Hif"));
        assert!(!is_heic_extension("png"));
    }

    /// What every `main` does before it decodes HEIC, so the test process does not load
    /// `C:\*.dll` (see `process_env::confine_libheif_plugins`).
    #[cfg(feature = "heic")]
    fn confine_libheif() {
        // SAFETY: it writes the environment only on Windows, where `_wputenv_s` and the OS
        // each lock their copy, so tests reading the environment concurrently are unaffected.
        unsafe { crate::process_env::confine_libheif_plugins() };
    }

    #[cfg(feature = "heic")]
    #[test]
    fn load_image_rejects_malformed_heic_without_panicking() {
        confine_libheif();
        let dir = tempfile::tempdir().unwrap();
        let bogus = dir.path().join("not_really.heic");
        std::fs::write(&bogus, b"this is not a heic file").unwrap();
        // Must route to the HEIC decoder and return an Err, not panic.
        assert!(super::load_image(&bogus).is_err());
    }

    /// Opt-in real-decode check: set `FCS_HEIC_SAMPLE` to a real HEIC file path.
    /// Skips when unset so CI without a sample asset stays green (matches the RAW pattern).
    #[cfg(feature = "heic")]
    #[test]
    fn load_image_decodes_real_heic_when_sample_provided() {
        let Ok(sample) = std::env::var("FCS_HEIC_SAMPLE") else {
            eprintln!("skipping: FCS_HEIC_SAMPLE not set");
            return;
        };
        confine_libheif();
        let img = super::load_image(&sample).expect("real HEIC sample should decode");
        assert!(img.width() > 0 && img.height() > 0);
    }

    /// Opt-in real-decode check: set `FCS_RAW_SAMPLE` to a real camera RAW file path.
    /// Skips when unset so CI without a sample asset stays green (matches the fixture pattern).
    #[cfg(feature = "raw")]
    #[test]
    fn load_image_decodes_real_raw_when_sample_provided() {
        let Ok(sample) = std::env::var("FCS_RAW_SAMPLE") else {
            eprintln!("skipping: FCS_RAW_SAMPLE not set");
            return;
        };
        let img = super::load_image(&sample).expect("real RAW sample should decode");
        assert!(img.width() > 0 && img.height() > 0);
    }
}
