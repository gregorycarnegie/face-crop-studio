//! Webcam capture mode functionality.

use std::{fs, path::PathBuf, sync::Arc};

use anyhow::{Context, Result};
use fcs_base::normalize_path;
use fcs_core::{FaceDetector, crop_face_from_image};
use fcs_utils::{
    MetadataContext, OutputOptions, QualityFilter, WebcamCapture, append_suffix_to_filename,
    config::AppSettings, list_webcam_devices, save_dynamic_image,
};
use log::{debug, info, warn};

use crate::{annotate::annotate_image, args::DetectArgs, gpu::CliGpuRuntime};

/// Process frames from webcam in real-time.
pub fn run_webcam_mode(
    args: &DetectArgs,
    detector: Arc<FaceDetector>,
    settings: Arc<AppSettings>,
    gpu_runtime: Arc<CliGpuRuntime>,
    quality_filter: Arc<QualityFilter>,
    enhancement_settings: Option<Arc<fcs_utils::EnhancementSettings>>,
) -> Result<()> {
    info!(
        "Opening webcam device {} at {}x{} @ {} fps",
        args.webcam_device, args.webcam_width, args.webcam_height, args.webcam_fps
    );

    // List available devices
    match list_webcam_devices() {
        Ok(devices) => {
            info!("Available webcam devices:");
            for (idx, name) in devices {
                info!("  [{}] {}", idx, name);
            }
        }
        Err(e) => warn!("Could not enumerate webcam devices: {}", e),
    }

    let mut webcam = WebcamCapture::with_device_index(
        args.webcam_device,
        args.webcam_width,
        args.webcam_height,
        args.webcam_fps,
    )
    .context("Failed to open webcam")?;

    let (actual_width, actual_height) = webcam.resolution();
    info!(
        "Webcam opened successfully: {}x{} @ {} fps",
        actual_width,
        actual_height,
        webcam.frame_rate()
    );

    let annotate_dir = if let Some(dir) = args.annotate.as_ref() {
        fs::create_dir_all(dir)
            .with_context(|| format!("failed to create annotation directory {}", dir.display()))?;
        Some(normalize_path(dir)?)
    } else {
        None
    };

    let crop_enabled = args.crop;
    let crop_output_dir = if crop_enabled {
        if let Some(dir) = args.output_dir.as_ref() {
            fs::create_dir_all(dir)
                .with_context(|| format!("failed to create output dir {}", dir.display()))?;
            Some(normalize_path(dir)?)
        } else {
            anyhow::bail!("--crop requires --output-dir to be specified");
        }
    } else {
        None
    };

    // Load weights once, outside the frame loop. `None` when alignment is off or the
    // model cannot load -- see `fcs_core::EyeRefiner::load`.
    let eye_refiner = settings
        .crop
        .eye_line_align
        .then(fcs_core::EyeRefiner::load)
        .flatten();

    let max_frames = args.webcam_frames;
    let continuous_mode = max_frames == 0;
    let mut frame_count = 0u32;
    // Frame numbers restart at 1 every session, so without `--keep-existing` a new session
    // replaces the last one's crops.
    let claims = fcs_utils::OutputClaims::new(args.overwrite_policy());
    let mut total_faces = 0usize;

    if continuous_mode {
        info!("Starting webcam detection loop (continuous mode - press Ctrl+C to stop)");
    } else {
        info!(
            "Starting webcam detection loop (capturing {} frames)",
            max_frames
        );
    }

    loop {
        if !continuous_mode && frame_count >= max_frames {
            break;
        }

        let frame = match webcam.capture_frame() {
            Ok(f) => f,
            Err(e) => {
                warn!("Failed to capture frame: {}", e);
                continue;
            }
        };

        frame_count += 1;

        // Run detection on the frame
        let mut output = match detector.detect_image(&frame) {
            Ok(out) => out,
            Err(e) => {
                warn!("Detection failed on frame {}: {}", frame_count, e);
                continue;
            }
        };
        // Before the landmarks are logged, annotated or cropped, so every consumer in this
        // loop sees the same points.
        if let Some(refiner) = eye_refiner.as_ref() {
            refiner.refine(&frame, &mut output.detections);
        }

        let num_faces = output.detections.len();
        total_faces += num_faces;

        info!("Frame {}: detected {} face(s)", frame_count, num_faces);

        // Print detection results
        for (idx, det) in output.detections.iter().enumerate() {
            debug!(
                "  Face {}: score={:.3}, bbox=[{:.1}, {:.1}, {:.1}, {:.1}]",
                idx + 1,
                det.score,
                det.bbox.x,
                det.bbox.y,
                det.bbox.width,
                det.bbox.height
            );
        }

        // Save annotated frame if requested
        if let Some(dir) = annotate_dir.as_ref() {
            let synthetic_name = PathBuf::from(format!("frame_{:06}.png", frame_count));
            match annotate_image(&frame, &synthetic_name, &output.detections, dir) {
                Ok(path) => debug!("Saved annotated frame to {}", path.display()),
                Err(e) => warn!("Failed to annotate frame {}: {}", frame_count, e),
            }
        }

        // Crop faces if requested
        if crop_enabled
            && !output.detections.is_empty()
            && let Some(out_dir) = crop_output_dir.as_ref()
        {
            let core_settings: fcs_core::CropFraming = (&settings.crop).into();
            let output_options = OutputOptions::from_crop_settings(&settings.crop);

            for (idx, det) in output.detections.iter().enumerate() {
                let crop_img = crop_face_from_image(&frame, det, &core_settings);
                let eyes =
                    fcs_core::eye_positions(det, frame.width(), frame.height(), &core_settings);
                let focus =
                    fcs_core::crop_face_center(det, frame.width(), frame.height(), &core_settings);
                let finished = gpu_runtime.finish_crop_focused(
                    crop_img,
                    &settings.crop,
                    enhancement_settings.as_deref(),
                    (!eyes.is_empty()).then_some(&eyes[..]),
                    focus,
                );
                let (crop_img, quality, quality_score) =
                    (finished.image, finished.quality, finished.quality_score);

                if quality_filter.should_skip(quality) {
                    debug!(
                        "Skipping frame {} face {} due to {:?} quality",
                        frame_count,
                        idx + 1,
                        quality
                    );
                    continue;
                }

                let ext =
                    crate::output_path::normalized_output_extension(settings.crop.output_format);

                let mut out_name =
                    format!("webcam_frame{:06}_face{}.{}", frame_count, idx + 1, ext);
                if let Some(suffix) = quality_filter.suffix_for(quality) {
                    out_name = append_suffix_to_filename(&out_name, suffix);
                }

                let out_path =
                    claims.claim(out_dir.join(&out_name), std::path::Path::new("webcam"));

                let metadata_ctx = MetadataContext {
                    source_path: None,
                    crop_settings: Some(&settings.crop),
                    detection_score: Some(det.score),
                    quality: Some(quality),
                    quality_score: Some(quality_score),
                    face: None,
                };

                match save_dynamic_image(&crop_img, &out_path, &output_options, &metadata_ctx) {
                    Ok(_) => info!("Saved crop to {}", out_path.display()),
                    Err(e) => warn!("Failed to save crop: {}", e),
                }
            }
        }
    }

    info!(
        "Webcam capture complete: {} frames processed, {} total faces detected",
        frame_count, total_faces
    );

    webcam.stop().context("Failed to stop webcam")?;
    Ok(())
}
