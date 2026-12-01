//! Faces from a video file: the frames `--at`, `--frames`, `--every` or `--all-frames` pick,
//! each detected and cropped like a photo.

use std::{
    path::{Path, PathBuf},
    sync::{Arc, mpsc::sync_channel},
};

use anyhow::{Result, anyhow};
use image::DynamicImage;
use log::info;
use rayon::prelude::*;

use crate::{
    input::ProcessingItem,
    types::ImageDetections,
    workflow::{BatchContext, process_image},
};

/// Decode on one thread while the rayon pool detects and crops the frames already decoded.
/// Results come back in time order.
pub(crate) fn process_video(
    path: &Path,
    ctx: &BatchContext<'_>,
    detector: &Arc<fcs_core::FaceDetector>,
    annotate_dir: &Arc<Option<PathBuf>>,
    crop_enabled: bool,
    crop_output_dir: &Arc<Option<PathBuf>>,
) -> Result<Vec<ImageDetections>> {
    let video = fcs_video::Video::open(path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
    let selection = ctx.args.video_selection();
    info!(
        "{}: {:.3} fps, {}; taking {selection:?}",
        path.display(),
        video.frame_rate(),
        video
            .duration()
            .map_or("unknown length".into(), |d| format!("{d:.1} s"))
    );
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let ext = path.extension().unwrap_or_default().to_string_lossy();
    // Bounded, so decoding cannot run ahead of detection by more than a few full frames.
    let (frames, decoded) = sync_channel(rayon::current_num_threads() * 2);
    let (mut results, decoding) = std::thread::scope(|scope| {
        let decoder = scope.spawn(move || {
            for frame in video.frames(selection) {
                if frames.send(frame?).is_err() {
                    break;
                }
            }
            Ok::<_, fcs_video::VideoError>(())
        });
        let results: Vec<ImageDetections> = decoded
            .into_iter()
            .par_bridge()
            .filter_map(|frame: fcs_video::Frame| {
                // A stand-in name: crops, annotations and records are named after it.
                let target = ProcessingItem {
                    source: path.with_file_name(format!("{stem}_{}.{ext}", frame.label())),
                    output_override: None,
                    mapping_row: None,
                };
                let image = DynamicImage::ImageRgba8(frame.image);
                process_image(
                    ctx,
                    &target,
                    &image,
                    detector,
                    annotate_dir,
                    crop_enabled,
                    crop_output_dir,
                )
            })
            .collect();
        (results, decoder.join())
    });
    decoding
        .map_err(|_| anyhow!("video decoder thread panicked"))?
        .map_err(|e| anyhow!("{}: {e}", path.display()))?;
    // The labels are zero-padded, so name order is time order.
    results.sort_by(|a, b| a.image.cmp(&b.image));
    if results.is_empty() {
        anyhow::bail!("no frames were taken from {}", path.display());
    }
    Ok(results)
}
