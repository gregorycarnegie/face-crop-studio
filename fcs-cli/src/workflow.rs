//! Per-image detection and crop export workflow.

use std::{
    fs,
    ops::Range,
    path::{Path, PathBuf},
    sync::{Arc, atomic::Ordering},
    time::SystemTime,
};

use fcs_core::{BoundingBox, Detection, DetectionOutput, crop_face_from_image};
use fcs_utils::{OutputOptions, Quality, config::AppSettings, estimate_sharpness, load_image};
use image::{DynamicImage, GenericImageView};
use log::{debug, info, warn};

use crate::{
    annotate,
    args::DetectArgs,
    gpu,
    input::{self, resolve_override_output_path},
    output_path::{self, build_crop_output_path, normalized_output_extension, save_processed_crop},
    types::{DetectionRecord, ImageDetections, ProgressCounters},
};
#[cfg(test)]
use crate::{detector::build_cli_detector, gpu::init_cli_gpu_runtime};

/// State a batch run holds constant for every image.
///
/// These were threaded one by one through `process_single_image` and again through
/// `process_crops`, which is what pushed both past the argument-count lint. None of it varies
/// per image, so it is built once before the parallel loop and shared by reference.
pub(crate) struct BatchContext<'a> {
    pub(crate) settings: &'a Arc<AppSettings>,
    pub(crate) quality_filter: &'a Arc<fcs_utils::QualityFilter>,
    pub(crate) enhancement_settings: &'a Option<Arc<fcs_utils::EnhancementSettings>>,
    pub(crate) runtime: &'a Arc<gpu::CliGpuRuntime>,
    pub(crate) args: &'a DetectArgs,
    pub(crate) counters: &'a ProgressCounters,
    /// Better eye points for levelling crops, when the model is present.
    /// `None` is ordinary -- the detector's own landmarks are used instead. Built once and
    /// shared: immutable Rust weights allow concurrent runs without a lock.
    pub(crate) eye_refiner: &'a Option<fcs_core::EyeRefiner>,
    /// Output paths written so far, so same-named sources in different folders do not
    /// replace each other's crops.
    pub(crate) claims: fcs_utils::OutputClaims,
}

#[derive(Clone, Debug)]
pub(crate) struct ProcessedCrop {
    pub(crate) index: usize,
    pub(crate) image: DynamicImage,
    pub(crate) quality: Quality,
    pub(crate) quality_score: f64,
    pub(crate) score: f32,
}

pub(crate) fn process_single_image(
    ctx: &BatchContext<'_>,
    target: &input::ProcessingItem,
    detector: &Arc<fcs_core::FaceDetector>,
    annotate_dir: &Arc<Option<PathBuf>>,
    crop_enabled: bool,
    crop_output_dir: &Arc<Option<PathBuf>>,
) -> Option<ImageDetections> {
    if let Some(row) = target.mapping_row {
        debug!("Mapping row {} -> {}", row, target.source.display());
    }
    // Decode once and reuse for detection, annotation, and cropping. Detection
    // must see the same EXIF-oriented pixels the crops are taken from.
    let Some(img) = load_source_image(&target.source) else {
        ctx.counters
            .images_processed
            .fetch_add(1, Ordering::Relaxed);
        return None;
    };
    process_image(
        ctx,
        target,
        &img,
        detector,
        annotate_dir,
        crop_enabled,
        crop_output_dir,
    )
}

/// Detect, annotate and crop an image already decoded. `target.source` names it: in
/// annotation and crop file names, the JSON records and the log. A video frame's is a
/// stand-in carrying its time and frame number, with no file behind it.
pub(crate) fn process_image(
    ctx: &BatchContext<'_>,
    target: &input::ProcessingItem,
    img: &DynamicImage,
    detector: &Arc<fcs_core::FaceDetector>,
    annotate_dir: &Arc<Option<PathBuf>>,
    crop_enabled: bool,
    crop_output_dir: &Arc<Option<PathBuf>>,
) -> Option<ImageDetections> {
    ctx.counters
        .images_processed
        .fetch_add(1, Ordering::Relaxed);
    let image_path = &target.source;
    let override_target = target.output_override.as_ref();
    let mut output = detect_image(detector, img, image_path)?;
    // Before anything reads the landmarks: annotation draws them, the JSON records them, and
    // cropping levels by them, so refining here keeps all three consistent.
    if let Some(refiner) = ctx.eye_refiner {
        refiner.refine(img, &mut output.detections);
    }
    ctx.counters
        .faces_detected
        .fetch_add(output.detections.len(), Ordering::Relaxed);

    info!(
        "{} -> {} detection(s)",
        image_path.display(),
        output.detections.len()
    );
    let annotated_path =
        annotate_image_if_requested(Some(img), image_path, &output.detections, annotate_dir);

    if let (true, Some(out_dir)) = (crop_enabled, crop_output_dir.as_ref()) {
        process_crops(
            ctx,
            img,
            image_path,
            &output.detections,
            out_dir,
            override_target,
        );
    }

    let detection_records = build_detection_records(&output.detections, Some(img));

    Some(ImageDetections {
        image: image_path.display().to_string(),
        detections: detection_records,
        annotated: annotated_path,
    })
}

fn process_crops(
    ctx: &BatchContext<'_>,
    img: &image::DynamicImage,
    image_path: &Path,
    detections: &[fcs_core::Detection],
    out_dir: &Path,
    override_target: Option<&PathBuf>,
) {
    let BatchContext {
        settings,
        quality_filter,
        enhancement_settings,
        runtime,
        args,
        counters,
        claims,
        // Refinement already happened in `process_single_image`, before annotation, the JSON
        // records and this. Running it again here would pay for a second forward pass per face
        // to produce the points the detections already carry.
        eye_refiner: _,
    } = ctx;
    let output_options = OutputOptions::from_crop_settings(&settings.crop);
    let core_settings: fcs_core::CropFraming = (&settings.crop).into();
    let Some(faces) = faces_to_crop(args, detections.len(), image_path) else {
        return;
    };
    let processed = generate_processed_crops(
        img,
        detections,
        faces,
        settings,
        &core_settings,
        enhancement_settings.as_ref(),
        runtime.as_ref(),
    );

    if processed.is_empty() {
        debug!(
            "No crops generated for {} (no detections)",
            image_path.display()
        );
        return;
    }

    let best_quality = processed.iter().map(|c| c.quality).max();

    if quality_filter.should_skip_image(best_quality) {
        info!(
            "Skipping exports for {} because no face reached high quality",
            image_path.display()
        );
        counters
            .crops_skipped_quality
            .fetch_add(processed.len().max(1), Ordering::Relaxed);
        return;
    }

    let exports = filter_faces_for_export(processed, quality_filter, image_path);

    let multi_face = exports.len() > 1;
    for crop in exports.into_iter() {
        if quality_filter.should_skip(crop.quality) {
            info!(
                "Skipping crop for {} face {} due to {:?} quality (score {:.1})",
                image_path.display(),
                crop.index + 1,
                crop.quality,
                crop.quality_score
            );
            counters
                .crops_skipped_quality
                .fetch_add(1, Ordering::Relaxed);
            continue;
        }

        let ext = normalized_output_extension(settings.crop.output_format);
        let timestamp = if args.naming_template.is_some() {
            SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0)
        } else {
            0
        };

        let out_path = if let Some(custom) = override_target {
            resolve_override_output_path(out_dir, custom, ext, crop.index, multi_face)
        } else {
            build_crop_output_path(
                out_dir,
                image_path,
                output_path::CropFilenameSpec {
                    source_stem: "",
                    crop_index: crop.index,
                    output_width: settings.crop.output_width,
                    output_height: settings.crop.output_height,
                    ext,
                    naming_template: args.naming_template.as_deref(),
                    quality_suffix: quality_filter.suffix_for(crop.quality),
                    timestamp,
                },
            )
        };

        let out_path = claims.claim(out_path, image_path);

        if let Some(parent) = out_path.parent()
            && let Err(err) = fs::create_dir_all(parent)
        {
            warn!("Failed to create directory {}: {err}", parent.display());
        }

        match save_processed_crop(&crop, &out_path, image_path, settings, &output_options) {
            Ok(_) => {
                info!("Saved crop to {}", out_path.display());
                counters.crops_saved.fetch_add(1, Ordering::Relaxed);
            }
            Err(e) => {
                warn!("Failed to export crop {}: {e:?}", out_path.display());
                // Counted so the run can fail: the exit status is the interface for scripts.
                counters.crops_failed.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

fn detect_image(
    detector: &Arc<fcs_core::FaceDetector>,
    image: &DynamicImage,
    image_path: &Path,
) -> Option<DetectionOutput> {
    match detector.detect_image(image) {
        Ok(out) => Some(out),
        Err(err) => {
            warn!("Failed to process {}: {err}", image_path.display());
            None
        }
    }
}

fn load_source_image(image_path: &Path) -> Option<DynamicImage> {
    // load_image applies EXIF orientation, matching what the detector sees.
    match load_image(image_path) {
        Ok(img) => Some(img),
        Err(e) => {
            warn!("Failed to open image {}: {}", image_path.display(), e);
            None
        }
    }
}

fn annotate_image_if_requested(
    image: Option<&DynamicImage>,
    image_path: &Path,
    detections: &[Detection],
    annotate_dir: &Arc<Option<PathBuf>>,
) -> Option<String> {
    let dir = annotate_dir.as_ref().as_ref()?;
    let image = image?;

    match annotate::annotate_image(image, image_path, detections, dir) {
        Ok(path) => {
            info!("Annotated image saved to {}", path.display());
            Some(path.display().to_string())
        }
        Err(err) => {
            warn!("Failed to annotate {}: {err}", image_path.display());
            None
        }
    }
}

fn detection_crop_rect(
    bbox: &BoundingBox,
    image_width: u32,
    image_height: u32,
) -> Option<(u32, u32, u32, u32)> {
    let x1 = bbox.x.clamp(0.0, image_width as f32);
    let y1 = bbox.y.clamp(0.0, image_height as f32);
    let x2 = bbox.right().clamp(0.0, image_width as f32);
    let y2 = bbox.bottom().clamp(0.0, image_height as f32);
    let w = (x2 - x1).max(1.0).round() as u32;
    let h = (y2 - y1).max(1.0).round() as u32;
    let left = x1.round() as u32;
    let top = y1.round() as u32;

    if left + w <= image_width && top + h <= image_height {
        Some((left, top, w, h))
    } else {
        None
    }
}

fn detection_quality(image: &DynamicImage, bbox: &BoundingBox) -> Option<(f64, String)> {
    let (image_width, image_height) = image.dimensions();
    let (left, top, width, height) = detection_crop_rect(bbox, image_width, image_height)?;
    // Not `imageops::crop_imm(..).to_image()`, which copied the face a pixel at a time
    // through `DynamicImage::get_pixel`: 1.3 s of a folder job's 110 s of CPU, against ~0.9 s
    // for this (experiment 102). The same RGBA pixels either way, which `laplacian_variance`
    // needs to stay on its fast downscale.
    let sub = image.crop_imm(left, top, width, height).into_rgba8();
    let dynsub = image::DynamicImage::ImageRgba8(sub);
    let (score, quality) = estimate_sharpness(&dynsub);
    Some((score, format!("{:?}", quality)))
}

fn build_detection_record(det: &Detection, image: Option<&DynamicImage>) -> DetectionRecord {
    let mut record = DetectionRecord::from(det);
    if let Some(img) = image
        && let Some((score, quality)) = detection_quality(img, &det.bbox)
    {
        record.quality_score = Some(score);
        record.quality = Some(quality);
    }
    record
}

fn build_detection_records(
    detections: &[Detection],
    image: Option<&DynamicImage>,
) -> Vec<DetectionRecord> {
    detections
        .iter()
        .map(|det| build_detection_record(det, image))
        .collect()
}

fn build_processed_crop(
    index: usize,
    detection: &Detection,
    crop_img: DynamicImage,
    settings: &AppSettings,
    enhancement_settings: Option<&Arc<fcs_utils::EnhancementSettings>>,
    runtime: &gpu::CliGpuRuntime,
    (eyes, focus): (&[fcs_core::RedEye], (f32, f32)),
) -> ProcessedCrop {
    // Red-eye removal needs to know where the eyes are. This used to pass `None`, so in
    // the CLI it had nothing to aim at while the GUI aimed properly.
    let eyes = (!eyes.is_empty()).then_some(eyes);
    let finished = runtime.finish_crop_focused(
        crop_img,
        &settings.crop,
        enhancement_settings.map(Arc::as_ref),
        eyes,
        focus,
    );

    ProcessedCrop {
        index,
        image: finished.image,
        quality: finished.quality,
        quality_score: finished.quality_score,
        score: detection.score,
    }
}

/// The detections to crop: all of them, or the one `--face-index` names (1-based). `None` when
/// it names none, which is logged. Chosen before cropping so the other faces are never cropped
/// or enhanced.
fn faces_to_crop(args: &DetectArgs, detections: usize, image_path: &Path) -> Option<Range<usize>> {
    let Some(fidx) = args.face_index.filter(|_| detections > 0) else {
        return Some(0..detections);
    };
    if fidx == 0 {
        warn!(
            "--face-index is 1-based; ignoring 0 for {}",
            image_path.display()
        );
        return None;
    }
    if fidx > detections {
        warn!(
            "Requested face index {} not found for {} ({} detections)",
            fidx,
            image_path.display(),
            detections
        );
        return None;
    }
    Some(fidx - 1..fidx)
}

fn generate_processed_crops(
    img: &DynamicImage,
    detections: &[Detection],
    faces: Range<usize>,
    settings: &AppSettings,
    core_settings: &fcs_core::CropFraming,
    enhancement_settings: Option<&Arc<fcs_utils::EnhancementSettings>>,
    runtime: &gpu::CliGpuRuntime,
) -> Vec<ProcessedCrop> {
    let mut processed = Vec::with_capacity(faces.len());

    let (img_w, img_h) = (img.width(), img.height());
    for idx in faces {
        let det = &detections[idx];
        let crop_img = crop_face_from_image(img, det, core_settings);
        let eyes = fcs_core::eye_positions(det, img_w, img_h, core_settings);
        let focus = fcs_core::crop_face_center(det, img_w, img_h, core_settings);
        processed.push(build_processed_crop(
            idx,
            det,
            crop_img,
            settings,
            enhancement_settings,
            runtime,
            (&eyes, focus),
        ));
    }

    processed
}

fn retain_requested_face(processed: Vec<ProcessedCrop>, face_index: usize) -> Vec<ProcessedCrop> {
    processed
        .into_iter()
        .filter(|crop| crop.index == face_index)
        .collect()
}

/// Decide which faces survive into the export step based on quality-driven auto-selection
/// (`--face-index` was applied before cropping, by [`faces_to_crop`]).
fn filter_faces_for_export(
    mut exports: Vec<ProcessedCrop>,
    quality_filter: &fcs_utils::QualityFilter,
    image_path: &Path,
) -> Vec<ProcessedCrop> {
    // No length guard: the best of one face is that face.
    if quality_filter.auto_select
        && let Some(best_rel) = select_best_quality_index(&exports, quality_filter)
    {
        let best_idx = exports[best_rel].index;
        exports = retain_requested_face(exports, best_idx);
        debug!(
            "Auto-selected face {} for {} based on quality {:?}",
            best_idx + 1,
            image_path.display(),
            exports.first().map(|c| c.quality)
        );
    }

    exports
}

fn select_best_quality_index(
    processed: &[ProcessedCrop],
    quality_filter: &fcs_utils::QualityFilter,
) -> Option<usize> {
    let qualities: Vec<(Quality, f64)> = processed
        .iter()
        .map(|crop| (crop.quality, crop.quality_score))
        .collect();
    quality_filter.select_best_index(&qualities)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use clap::Parser;
    use fcs_base::RgbaColor;
    use fcs_core::Landmark;
    use fcs_utils::QualityFilter;
    use googletest::{
        assert_that,
        matchers::{all, anything, each, eq, field, len, some},
    };
    use image::{Rgba, RgbaImage};
    use rstest::rstest;
    use std::{fs, sync::Arc};
    use tempfile::tempdir;

    fn sample_image(width: u32, height: u32) -> DynamicImage {
        let mut image = RgbaImage::new(width, height);
        for (x, y, pixel) in image.enumerate_pixels_mut() {
            let value = ((x + y) % 255) as u8;
            *pixel = Rgba([value, value.wrapping_add(1), value.wrapping_add(2), 255]);
        }
        DynamicImage::ImageRgba8(image)
    }

    fn sample_detection(x: f32, y: f32, width: f32, height: f32, score: f32) -> Detection {
        Detection {
            bbox: BoundingBox {
                x,
                y,
                width,
                height,
            },
            landmarks: [
                Some(Landmark { x: 1.0, y: 1.0 }),
                Some(Landmark { x: 2.0, y: 1.0 }),
                Some(Landmark { x: 1.5, y: 1.5 }),
                Some(Landmark { x: 1.25, y: 2.0 }),
                Some(Landmark { x: 1.75, y: 2.0 }),
            ],
            score,
        }
    }

    fn sample_processed_crop(index: usize, quality: Quality, quality_score: f64) -> ProcessedCrop {
        ProcessedCrop {
            index,
            image: sample_image(2, 2),
            quality,
            quality_score,
            score: 0.5,
        }
    }

    fn solid_image(width: u32, height: u32, value: u8) -> DynamicImage {
        DynamicImage::ImageRgba8(RgbaImage::from_pixel(
            width,
            height,
            Rgba([value, value, value, 255]),
        ))
    }

    pub(crate) fn parse_args(args: &[&str]) -> DetectArgs {
        let mut full = vec!["fcs-cli"];
        full.extend_from_slice(args);
        DetectArgs::try_parse_from(full).expect("test CLI arguments should parse")
    }

    pub(crate) fn no_gpu_runtime() -> Arc<gpu::CliGpuRuntime> {
        let mut settings = AppSettings::default();
        settings.gpu.enabled = false;
        Arc::new(
            init_cli_gpu_runtime(&settings, None, None)
                .expect("disabled GPU runtime should initialize"),
        )
    }

    pub(crate) fn crop_settings_app() -> Arc<AppSettings> {
        let mut settings = AppSettings::default();
        settings.gpu.enabled = false;
        settings.crop.output_width = 16;
        settings.crop.output_height = 16;
        settings.crop.output_format = fcs_utils::ImageFormatHint::Png;
        settings.crop.fill_color = RgbaColor::default();
        Arc::new(settings)
    }

    /// `None` only when the model is absent, which `model_path` turns into a failure under
    /// FCS_STRICT_TESTS. Resolved against the manifest: `cargo test` runs from the crate
    /// directory, where a bare `models/...` does not exist, and every test using this used to
    /// return early having tested nothing.
    pub(crate) fn build_test_detector() -> Option<Arc<fcs_core::FaceDetector>> {
        let model_path =
            fcs_base::model_path("models/scrfd80k_500m_640.onnx").expect("resolve model")?;
        // No GPU context: the CPU graph, and no device per test (experiment 94).
        let detector = build_cli_detector(
            &model_path,
            &fcs_base::settings::DetectionSettings::default(),
            None,
            &fcs_base::settings::GpuSettings::default(),
            None,
        )
        .expect("the bundled model builds a detector");
        Some(Arc::new(detector))
    }

    /// No test here exercises the refiner: it needs its own model file, and
    /// these tests are about the plumbing around detection. A `static` rather than a parameter
    /// so `batch_ctx`'s signature and every caller stay untouched; `'static` coerces to any
    /// `'a`, and `EyeRefiner` is `Sync` because its weights are immutable.
    static NO_EYE_REFINER: Option<fcs_core::EyeRefiner> = None;

    /// Assemble the per-run context the workflow functions take. Every field is a reference,
    /// so the caller's locals must outlive it -- which they do, being test-body locals.
    pub(crate) fn batch_ctx<'a>(
        settings: &'a Arc<AppSettings>,
        quality_filter: &'a Arc<QualityFilter>,
        enhancement_settings: &'a Option<Arc<fcs_utils::EnhancementSettings>>,
        runtime: &'a Arc<gpu::CliGpuRuntime>,
        args: &'a DetectArgs,
        counters: &'a ProgressCounters,
    ) -> BatchContext<'a> {
        BatchContext {
            settings,
            quality_filter,
            enhancement_settings,
            runtime,
            args,
            counters,
            eye_refiner: &NO_EYE_REFINER,
            claims: Default::default(),
        }
    }

    pub(crate) fn write_sample_png(path: &Path) {
        sample_image(32, 32)
            .save(path)
            .expect("sample PNG should be written");
    }

    #[test]
    fn detection_crop_rect_clamps_to_image_bounds() {
        let rect = detection_crop_rect(
            &BoundingBox {
                x: -3.4,
                y: 2.4,
                width: 8.2,
                height: 12.0,
            },
            10,
            10,
        );
        assert_eq!(rect, Some((0, 2, 5, 8)));
    }

    #[test]
    fn detection_crop_rect_returns_none_when_rounded_rect_exceeds_bounds() {
        let rect = detection_crop_rect(
            &BoundingBox {
                x: 9.6,
                y: 9.6,
                width: 1.0,
                height: 1.0,
            },
            10,
            10,
        );
        assert_eq!(rect, None);
    }

    /// The per-face suffix on an override name only applies with more than one face, and the
    /// existing override test has one, where `1 > 1` and `1 < 1` agree.
    #[test]
    fn two_faces_with_one_override_write_two_distinct_crops() {
        let settings = crop_settings_app();
        let runtime = no_gpu_runtime();
        let filter = Arc::new(QualityFilter::new(None));
        let args = parse_args(&["--input", "x.jpg"]);
        let dir = tempdir().expect("temp directory should be created");
        let counters = ProgressCounters::default();
        let detections = vec![
            sample_detection(2.0, 2.0, 8.0, 8.0, 0.9),
            sample_detection(12.0, 12.0, 8.0, 8.0, 0.8),
        ];
        let override_target = PathBuf::from("nested/custom-name.jpg");
        let enhancement = None;
        let ctx = batch_ctx(&settings, &filter, &enhancement, &runtime, &args, &counters);
        process_crops(
            &ctx,
            &sample_image(24, 24),
            Path::new("input.png"),
            &detections,
            dir.path(),
            Some(&override_target),
        );
        assert_eq!(counters.crops_saved.load(Ordering::Relaxed), 2);
        // Without the per-face suffix both crops would land on one path, leaving one file.
        let written = fs::read_dir(dir.path().join("nested"))
            .expect("nested dir")
            .count();
        assert_eq!(written, 2);
    }

    /// `a/portrait.jpg` and `b/portrait.jpg` both default to `portrait_face1.png`. The second
    /// used to replace the first while the summary counted two saves.
    #[test]
    fn same_named_sources_in_different_folders_keep_both_crops() {
        let settings = crop_settings_app();
        let runtime = no_gpu_runtime();
        let filter = Arc::new(QualityFilter::new(None));
        let args = parse_args(&["--input", "x.jpg"]);
        let dir = tempdir().expect("temp directory should be created");
        let counters = ProgressCounters::default();
        let detections = vec![sample_detection(2.0, 2.0, 8.0, 8.0, 0.9)];
        let enhancement = None;
        let ctx = batch_ctx(&settings, &filter, &enhancement, &runtime, &args, &counters);
        for source in ["a/portrait.jpg", "b/portrait.jpg"] {
            process_crops(
                &ctx,
                &sample_image(24, 24),
                Path::new(source),
                &detections,
                dir.path(),
                None,
            );
        }
        assert_eq!(counters.crops_saved.load(Ordering::Relaxed), 2);
        assert_eq!(fs::read_dir(dir.path()).expect("output dir").count(), 2);
    }

    /// A crop left by an earlier run is replaced by default and kept under `--keep-existing`,
    /// where the new one is saved beside it as `(2)`.
    #[rstest]
    #[case::overwrite(&["--input", "x.jpg"][..], 1)]
    #[case::keep_existing(&["--input", "x.jpg", "--keep-existing"][..], 2)]
    fn keep_existing_saves_beside_an_earlier_runs_crop(
        #[case] flags: &[&str],
        #[case] expected: usize,
    ) {
        let settings = crop_settings_app();
        let runtime = no_gpu_runtime();
        let filter = Arc::new(QualityFilter::new(None));
        let detections = vec![sample_detection(2.0, 2.0, 8.0, 8.0, 0.9)];
        let enhancement = None;
        let dir = tempdir().expect("temp directory should be created");
        fs::write(dir.path().join("portrait_face1.png"), b"earlier run").unwrap();
        let args = parse_args(flags);
        let counters = ProgressCounters::default();
        let mut ctx = batch_ctx(&settings, &filter, &enhancement, &runtime, &args, &counters);
        ctx.claims = fcs_utils::OutputClaims::new(args.overwrite_policy());
        process_crops(
            &ctx,
            &sample_image(24, 24),
            Path::new("portrait.jpg"),
            &detections,
            dir.path(),
            None,
        );
        assert_eq!(counters.crops_saved.load(Ordering::Relaxed), 1);
        assert_eq!(
            fs::read_dir(dir.path()).expect("output dir").count(),
            expected,
            "{flags:?}"
        );
    }

    /// A crop that cannot be written is counted, which is what makes `main` exit non-zero.
    #[test]
    fn a_failed_save_is_counted() {
        let settings = crop_settings_app();
        let runtime = no_gpu_runtime();
        let filter = Arc::new(QualityFilter::new(None));
        let args = parse_args(&["--input", "x.jpg"]);
        let dir = tempdir().expect("temp directory should be created");
        // A directory where the crop's file should go makes the final rename fail.
        fs::create_dir(dir.path().join("portrait_face1.png")).expect("blocking directory");
        let counters = ProgressCounters::default();
        let detections = vec![sample_detection(2.0, 2.0, 8.0, 8.0, 0.9)];
        let enhancement = None;
        let ctx = batch_ctx(&settings, &filter, &enhancement, &runtime, &args, &counters);
        process_crops(
            &ctx,
            &sample_image(24, 24),
            Path::new("portrait.jpg"),
            &detections,
            dir.path(),
            None,
        );
        assert_eq!(counters.crops_saved.load(Ordering::Relaxed), 0);
        assert_eq!(counters.crops_failed.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn a_box_overrunning_only_the_right_edge_has_no_crop_rect() {
        // x rounds to 10 on a 10-wide image, so the 1-pixel minimum width runs one column
        // past it; y fits, so an `||` between the two axis checks would accept it.
        let bbox = BoundingBox {
            x: 9.6,
            y: 2.0,
            width: 0.4,
            height: 1.0,
        };
        assert_eq!(detection_crop_rect(&bbox, 10, 10), None);
    }

    #[test]
    fn build_detection_record_populates_quality_for_valid_crop() {
        let image = sample_image(10, 10);
        let detection = sample_detection(1.0, 2.0, 4.0, 4.0, 0.95);

        let record = build_detection_record(&detection, Some(&image));
        assert_eq!(record.score, 0.95);
        assert!(record.quality_score.is_some());
        assert!(record.quality.is_some());
    }

    #[test]
    fn build_detection_record_leaves_quality_empty_without_image() {
        let detection = sample_detection(1.0, 2.0, 4.0, 4.0, 0.95);

        let record = build_detection_record(&detection, None);
        assert_eq!(record.score, 0.95);
        assert_eq!(record.quality_score, None);
        assert_eq!(record.quality, None);
    }

    #[test]
    fn retain_requested_face_keeps_only_matching_index() {
        let crops = vec![
            sample_processed_crop(0, Quality::Low, 0.2),
            sample_processed_crop(1, Quality::Medium, 0.5),
            sample_processed_crop(2, Quality::High, 0.8),
        ];

        let filtered = retain_requested_face(crops, 1);
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].index, 1);
        assert_eq!(filtered[0].quality, Quality::Medium);
    }

    #[test]
    fn select_best_quality_index_prefers_quality_then_score() {
        let crops = vec![
            sample_processed_crop(0, Quality::High, 0.1),
            sample_processed_crop(1, Quality::Medium, 1.0),
            sample_processed_crop(2, Quality::High, 0.9),
        ];
        let filter = QualityFilter {
            min_quality: None,
            auto_select: true,
            auto_skip_no_high: false,
            suffix_enabled: false,
        };

        let selected = select_best_quality_index(&crops, &filter);
        assert_eq!(selected, Some(2));
    }

    #[test]
    fn detect_image_returns_output_for_valid_image() {
        let Some(detector) = build_test_detector() else {
            return;
        };
        let dir = tempdir().expect("temp directory should be created");
        let image_path = dir.path().join("sample.png");
        write_sample_png(&image_path);

        let image = load_source_image(&image_path).expect("sample image should load");
        assert!(detect_image(&detector, &image, &image_path).is_some());
    }

    #[test]
    fn load_source_image_handles_success_and_failure() {
        let dir = tempdir().expect("temp directory should be created");
        let valid = dir.path().join("ok.png");
        write_sample_png(&valid);
        let missing = dir.path().join("missing.png");

        assert!(load_source_image(&valid).is_some());
        assert!(load_source_image(&missing).is_none());
    }

    #[test]
    fn annotate_image_if_requested_covers_none_success_and_failure() {
        let dir = tempdir().expect("temp directory should be created");
        let image_path = dir.path().join("annotate.png");
        write_sample_png(&image_path);
        let detections = vec![sample_detection(4.0, 4.0, 12.0, 12.0, 0.9)];

        let image = sample_image(32, 32);

        let none_dir = Arc::new(None);
        assert_eq!(
            annotate_image_if_requested(None, &image_path, &detections, &none_dir),
            None
        );

        let annotate_dir = Arc::new(Some(dir.path().join("annotated")));
        let success =
            annotate_image_if_requested(Some(&image), &image_path, &detections, &annotate_dir);
        assert!(
            success
                .as_ref()
                .is_some_and(|p| p.ends_with("annotate.png"))
        );

        let blocked_file = dir.path().join("blocked");
        fs::write(&blocked_file, b"not a dir").expect("blocked path file should be written");
        let blocked_dir = Arc::new(Some(blocked_file));
        assert_eq!(
            annotate_image_if_requested(Some(&image), &image_path, &detections, &blocked_dir),
            None
        );
    }

    fn crop_test_rgb() -> DynamicImage {
        DynamicImage::ImageRgb8(image::RgbImage::from_fn(23, 17, |x, y| {
            image::Rgb([
                (x * 7 % 251) as u8,
                (y * 13 % 241) as u8,
                ((x + y) % 239) as u8,
            ])
        }))
    }

    /// The typed crop must hand `estimate_sharpness` the same RGBA pixels the per-pixel copy
    /// did, or quality scores and labels in the JSON move (experiment 102). Every pixel is
    /// distinct, and the formats cover widening (RGB, grey) and narrowing (16-bit).
    #[rstest]
    #[case::rgb(crop_test_rgb())]
    #[case::rgba(DynamicImage::ImageRgba8(crop_test_rgb().to_rgba8()))]
    #[case::grey(DynamicImage::ImageLuma8(crop_test_rgb().to_luma8()))]
    // Not multiples of 257, so narrowing to u8 has to round.
    #[case::rgb16(DynamicImage::ImageRgb16(image::ImageBuffer::from_fn(
        23, 17, |x, y| image::Rgb([x as u16 * 2851, y as u16 * 3701, 40_001]),
    )))]
    fn detection_crop_matches_the_per_pixel_copy(#[case] image: DynamicImage) {
        let before = image::imageops::crop_imm(&image, 3, 2, 15, 11).to_image();
        let after = image.crop_imm(3, 2, 15, 11).into_rgba8();
        assert_eq!(after, before, "{:?}", image.color());
    }

    #[test]
    fn detection_quality_returns_none_when_bbox_cannot_form_valid_crop() {
        let image = sample_image(10, 10);
        let bbox = BoundingBox {
            x: 9.6,
            y: 9.6,
            width: 1.0,
            height: 1.0,
        };

        assert_eq!(detection_quality(&image, &bbox), None);
    }

    #[test]
    fn build_detection_records_preserves_detection_count() {
        let image = sample_image(20, 20);
        let detections = vec![
            sample_detection(1.0, 1.0, 5.0, 5.0, 0.8),
            sample_detection(8.0, 8.0, 5.0, 5.0, 0.9),
        ];

        let records = build_detection_records(&detections, Some(&image));
        assert_that!(
            records,
            all!(
                len(eq(2)),
                each(field!(DetectionRecord.quality, some(anything())))
            )
        );
    }

    #[test]
    fn generate_processed_crops_produces_one_crop_per_detection() {
        let settings = crop_settings_app();
        let runtime = no_gpu_runtime();
        let core_settings: fcs_core::CropFraming = (&settings.crop).into();
        let detections = vec![sample_detection(2.0, 2.0, 10.0, 10.0, 0.95)];

        let crops = generate_processed_crops(
            &sample_image(24, 24),
            &detections,
            0..detections.len(),
            settings.as_ref(),
            &core_settings,
            None,
            runtime.as_ref(),
        );

        assert_eq!(crops.len(), 1);
        assert_eq!(crops[0].index, 0);
        assert_eq!(crops[0].score, 0.95);
    }

    #[test]
    fn process_crops_returns_early_when_there_are_no_detections() {
        let settings = crop_settings_app();
        let runtime = no_gpu_runtime();
        let filter = Arc::new(QualityFilter::new(None));
        let args = parse_args(&["--input", "x.jpg"]);
        let dir = tempdir().expect("temp directory should be created");
        let counters = ProgressCounters::default();

        let enhancement = None;
        let ctx = batch_ctx(&settings, &filter, &enhancement, &runtime, &args, &counters);
        process_crops(
            &ctx,
            &sample_image(24, 24),
            Path::new("input.png"),
            &[],
            dir.path(),
            None,
        );

        assert_eq!(counters.crops_saved.load(Ordering::Relaxed), 0);
        assert_eq!(counters.crops_skipped_quality.load(Ordering::Relaxed), 0);
        assert_eq!(
            fs::read_dir(dir.path())
                .expect("temp output directory should be readable")
                .count(),
            0
        );
    }

    #[test]
    fn process_crops_skips_image_when_no_high_quality_face_exists() {
        let settings = crop_settings_app();
        let runtime = no_gpu_runtime();
        let filter = Arc::new(QualityFilter {
            min_quality: None,
            auto_select: false,
            auto_skip_no_high: true,
            suffix_enabled: false,
        });
        let args = parse_args(&["--input", "x.jpg"]);
        let dir = tempdir().expect("temp directory should be created");
        let counters = ProgressCounters::default();
        let detections = vec![sample_detection(2.0, 2.0, 10.0, 10.0, 0.9)];

        let enhancement = None;
        let ctx = batch_ctx(&settings, &filter, &enhancement, &runtime, &args, &counters);
        process_crops(
            &ctx,
            &solid_image(24, 24, 80),
            Path::new("input.png"),
            &detections,
            dir.path(),
            None,
        );

        assert_eq!(counters.crops_saved.load(Ordering::Relaxed), 0);
        assert_eq!(counters.crops_skipped_quality.load(Ordering::Relaxed), 1);
        assert_eq!(
            fs::read_dir(dir.path())
                .expect("temp output directory should be readable")
                .count(),
            0
        );
    }

    #[test]
    fn process_crops_ignores_face_index_zero() {
        let settings = crop_settings_app();
        let runtime = no_gpu_runtime();
        let filter = Arc::new(QualityFilter::new(None));
        let args = parse_args(&["--input", "x.jpg", "--face-index", "0"]);
        let dir = tempdir().expect("temp directory should be created");
        let counters = ProgressCounters::default();
        let detections = vec![
            sample_detection(1.0, 1.0, 8.0, 8.0, 0.9),
            sample_detection(10.0, 10.0, 8.0, 8.0, 0.95),
        ];

        let enhancement = None;
        let ctx = batch_ctx(&settings, &filter, &enhancement, &runtime, &args, &counters);
        process_crops(
            &ctx,
            &sample_image(24, 24),
            Path::new("input.png"),
            &detections,
            dir.path(),
            None,
        );

        assert_eq!(counters.crops_saved.load(Ordering::Relaxed), 0);
        assert_eq!(counters.crops_skipped_quality.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn process_crops_skips_low_quality_export_when_threshold_is_high() {
        let settings = crop_settings_app();
        let runtime = no_gpu_runtime();
        let filter = Arc::new(QualityFilter {
            min_quality: Some(Quality::High),
            auto_select: false,
            auto_skip_no_high: false,
            suffix_enabled: false,
        });
        let args = parse_args(&["--input", "x.jpg"]);
        let dir = tempdir().expect("temp directory should be created");
        let counters = ProgressCounters::default();
        let detections = vec![sample_detection(2.0, 2.0, 10.0, 10.0, 0.9)];

        let enhancement = None;
        let ctx = batch_ctx(&settings, &filter, &enhancement, &runtime, &args, &counters);
        process_crops(
            &ctx,
            &solid_image(24, 24, 64),
            Path::new("input.png"),
            &detections,
            dir.path(),
            None,
        );

        assert_eq!(counters.crops_saved.load(Ordering::Relaxed), 0);
        assert_eq!(counters.crops_skipped_quality.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn process_crops_warns_when_requested_face_is_missing() {
        let settings = crop_settings_app();
        let runtime = no_gpu_runtime();
        let filter = Arc::new(QualityFilter::new(None));
        let args = parse_args(&["--input", "x.jpg", "--face-index", "3"]);
        let dir = tempdir().expect("temp directory should be created");
        let counters = ProgressCounters::default();
        let detections = vec![sample_detection(2.0, 2.0, 10.0, 10.0, 0.9)];

        let enhancement = None;
        let ctx = batch_ctx(&settings, &filter, &enhancement, &runtime, &args, &counters);
        process_crops(
            &ctx,
            &sample_image(24, 24),
            Path::new("input.png"),
            &detections,
            dir.path(),
            None,
        );

        assert_eq!(counters.crops_saved.load(Ordering::Relaxed), 0);
        assert_eq!(
            fs::read_dir(dir.path())
                .expect("temp output directory should be readable")
                .count(),
            0
        );
    }

    #[test]
    fn process_crops_auto_selects_the_best_face() {
        let settings = crop_settings_app();
        let runtime = no_gpu_runtime();
        let filter = Arc::new(QualityFilter {
            min_quality: None,
            auto_select: true,
            auto_skip_no_high: false,
            suffix_enabled: false,
        });
        let args = parse_args(&["--input", "x.jpg"]);
        let dir = tempdir().expect("temp directory should be created");
        let counters = ProgressCounters::default();

        let mut image = RgbaImage::from_pixel(40, 20, Rgba([80, 80, 80, 255]));
        for y in 0..20 {
            for x in 20..40 {
                let value = ((x + y) % 255) as u8;
                image.put_pixel(x, y, Rgba([value, value.wrapping_add(20), value, 255]));
            }
        }
        let detections = vec![
            sample_detection(0.0, 0.0, 18.0, 18.0, 0.8),
            sample_detection(20.0, 0.0, 18.0, 18.0, 0.9),
        ];

        let enhancement = None;
        let ctx = batch_ctx(&settings, &filter, &enhancement, &runtime, &args, &counters);
        process_crops(
            &ctx,
            &DynamicImage::ImageRgba8(image),
            Path::new("input.png"),
            &detections,
            dir.path(),
            None,
        );

        assert_eq!(counters.crops_saved.load(Ordering::Relaxed), 1);
        assert_eq!(
            fs::read_dir(dir.path())
                .expect("temp output directory should be readable")
                .count(),
            1
        );
    }

    #[test]
    fn process_crops_saves_to_override_target_and_updates_counter() {
        let settings = crop_settings_app();
        let runtime = no_gpu_runtime();
        let filter = Arc::new(QualityFilter::new(None));
        let args = parse_args(&["--input", "x.jpg"]);
        let dir = tempdir().expect("temp directory should be created");
        let counters = ProgressCounters::default();
        let detections = vec![sample_detection(2.0, 2.0, 10.0, 10.0, 0.9)];
        let override_target = PathBuf::from("nested/custom-name.jpg");

        let enhancement = None;
        let ctx = batch_ctx(&settings, &filter, &enhancement, &runtime, &args, &counters);
        process_crops(
            &ctx,
            &sample_image(24, 24),
            Path::new("input.png"),
            &detections,
            dir.path(),
            Some(&override_target),
        );

        assert_eq!(counters.crops_saved.load(Ordering::Relaxed), 1);
        assert_eq!(counters.crops_skipped_quality.load(Ordering::Relaxed), 0);
        assert!(dir.path().join("nested").join("custom-name.png").exists());
    }

    #[test]
    fn process_crops_handles_parent_directory_creation_errors() {
        let settings = crop_settings_app();
        let runtime = no_gpu_runtime();
        let filter = Arc::new(QualityFilter::new(None));
        let args = parse_args(&["--input", "x.jpg"]);
        let dir = tempdir().expect("temp directory should be created");
        let blocked = dir.path().join("blocked");
        fs::write(&blocked, b"file").expect("blocked output path should be written");
        let counters = ProgressCounters::default();
        let detections = vec![sample_detection(2.0, 2.0, 10.0, 10.0, 0.9)];
        let override_target = PathBuf::from("nested/output.png");

        let enhancement = None;
        let ctx = batch_ctx(&settings, &filter, &enhancement, &runtime, &args, &counters);
        process_crops(
            &ctx,
            &sample_image(24, 24),
            Path::new("input.png"),
            &detections,
            &blocked,
            Some(&override_target),
        );

        assert_eq!(counters.crops_saved.load(Ordering::Relaxed), 0);
        assert_eq!(counters.crops_skipped_quality.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn process_single_image_handles_mapping_rows_and_annotation_output() {
        let Some(detector) = build_test_detector() else {
            return;
        };
        let dir = tempdir().expect("temp directory should be created");
        let image_path = dir.path().join("single.png");
        write_sample_png(&image_path);
        let target = input::ProcessingItem {
            source: image_path.clone(),
            output_override: None,
            mapping_row: Some(7),
        };
        let annotate_dir = Arc::new(Some(dir.path().join("annotated")));
        let settings = crop_settings_app();
        let quality_filter = Arc::new(QualityFilter::new(None));
        let runtime = no_gpu_runtime();
        let args = parse_args(&[
            "--input",
            image_path
                .to_str()
                .expect("temp image path should be valid UTF-8"),
        ]);
        let crop_output_dir = Arc::new(None);
        let counters = ProgressCounters::default();

        let enhancement = None;
        let ctx = batch_ctx(
            &settings,
            &quality_filter,
            &enhancement,
            &runtime,
            &args,
            &counters,
        );
        let result = process_single_image(
            &ctx,
            &target,
            &detector,
            &annotate_dir,
            false,
            &crop_output_dir,
        )
        .expect("processing one test image should succeed");

        assert_eq!(counters.images_processed.load(Ordering::Relaxed), 1);
        assert_eq!(result.image, image_path.display().to_string());
        assert!(
            result
                .annotated
                .as_ref()
                .is_some_and(|p| p.ends_with("single.png"))
        );
    }

    #[test]
    fn face_index_selects_the_one_based_face() {
        // `--face-index 2` is the second face, index 1 internally. Off by one
        // in either direction picks the wrong crop, or none at all.
        let path = Path::new("input.png");
        let second = parse_args(&["--input", "x.jpg", "--face-index", "2"]);
        assert_eq!(faces_to_crop(&second, 3, path), Some(1..2));
        assert_eq!(faces_to_crop(&second, 2, path), Some(1..2), "the last face");
        assert_eq!(faces_to_crop(&second, 1, path), None, "past the end");
        let zero = parse_args(&["--input", "x.jpg", "--face-index", "0"]);
        assert_eq!(faces_to_crop(&zero, 3, path), None);
        let all = parse_args(&["--input", "x.jpg"]);
        assert_eq!(faces_to_crop(&all, 3, path), Some(0..3));
    }

    /// The eye positions reach red-eye removal. Given, it recolours the eye; empty, it has
    /// nothing to aim at. Dropping the `!` swaps the two, so a crop with eyes would get none.
    #[test]
    fn build_processed_crop_passes_the_eyes_to_red_eye_removal() {
        let settings = AppSettings::default();
        let runtime = no_gpu_runtime();
        let red = DynamicImage::ImageRgba8(RgbaImage::from_pixel(16, 16, Rgba([220, 30, 30, 255])));
        let enhancement = Arc::new(fcs_utils::EnhancementSettings {
            red_eye_removal: true,
            ..fcs_utils::EnhancementSettings::default()
        });
        let det = sample_detection(0.0, 0.0, 16.0, 16.0, 0.9);
        let eyes = [fcs_core::RedEye {
            x: 8.0,
            y: 8.0,
            radius: 6.0,
        }];
        let crop = |eyes: &[fcs_core::RedEye]| {
            build_processed_crop(
                0,
                &det,
                red.clone(),
                &settings,
                Some(&enhancement),
                &runtime,
                (eyes, (0.5, 0.5)),
            )
            .image
            .to_rgba8()
        };
        assert_ne!(
            crop(&eyes),
            crop(&[]),
            "passing the eyes must change what red-eye removal does"
        );
    }
}
