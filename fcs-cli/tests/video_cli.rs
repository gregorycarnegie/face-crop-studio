//! A video input end to end: frames picked by time, detected, cropped, and named after
//! where they were taken from.

mod common;

use std::{error::Error, fs, path::Path};

use assert_cmd::cargo::cargo_bin_cmd;
use tempfile::tempdir;

/// `frames` copies of the photo at `photo` as a 10 fps 4:4:4 Y4M clip: video that needs no
/// encoder to make.
fn photo_clip(photo: &Path, frames: usize, out: &Path) -> Result<(), Box<dyn Error>> {
    let rgb = image::open(photo)?.thumbnail(480, 480).to_rgb8();
    let (w, h) = (rgb.width() as usize & !1, rgb.height() as usize & !1);
    let mut planes = [vec![], vec![], vec![]];
    for y in 0..h {
        for x in 0..w {
            let [r, g, b] = rgb.get_pixel(x as u32, y as u32).0.map(f32::from);
            // BT.601, limited range: what FFmpeg assumes of an untagged Y4M.
            let luma = 16.0 + 0.257 * r + 0.504 * g + 0.098 * b;
            let cb = 128.0 - 0.148 * r - 0.291 * g + 0.439 * b;
            let cr = 128.0 + 0.439 * r - 0.368 * g - 0.071 * b;
            for (plane, v) in planes.iter_mut().zip([luma, cb, cr]) {
                plane.push(v.round().clamp(0.0, 255.0) as u8);
            }
        }
    }
    let mut data = format!("YUV4MPEG2 W{w} H{h} F10:1 Ip A1:1 C444\n").into_bytes();
    for _ in 0..frames {
        data.extend_from_slice(b"FRAME\n");
        planes.iter().for_each(|p| data.extend_from_slice(p));
    }
    fs::write(out, data)?;
    Ok(())
}

#[test]
fn crops_from_the_frames_asked_for_are_named_by_time_and_frame() -> Result<(), Box<dyn Error>> {
    let (Some(model), Some(photo)) = (common::find_model_path(), common::find_fixture_image())
    else {
        return Ok(());
    };
    let dir = tempdir()?;
    let clip = dir.path().join("clip.y4m");
    photo_clip(&photo, 10, &clip)?;
    let out = dir.path().join("crops");
    let json = dir.path().join("out.json");

    cargo_bin_cmd!("fcs-cli")
        .arg("--input")
        .arg(&clip)
        .arg("--model")
        .arg(&model)
        .arg("--no-gpu")
        .arg("--crop")
        .arg("--output-dir")
        .arg(&out)
        .arg("--json")
        .arg(&json)
        .args(["--at", "0.9,0:00.35"])
        .assert()
        .success();

    let mut crops: Vec<String> = fs::read_dir(&out)?
        .map(|e| e.map(|e| e.file_name().to_string_lossy().into_owned()))
        .collect::<Result<_, _>>()?;
    crops.sort();
    assert!(!crops.is_empty(), "no crops saved");
    // 0.35 s is frame 3 (0.3-0.4 s at 10 fps).
    for crop in &crops {
        assert!(
            crop.starts_with("clip_t00-00-00.300_f000003_face")
                || crop.starts_with("clip_t00-00-00.900_f000009_face"),
            "{crop}"
        );
    }
    assert!(crops.iter().any(|c| c.contains("_f000003_")), "{crops:?}");
    assert!(crops.iter().any(|c| c.contains("_f000009_")), "{crops:?}");

    // One record per frame, in time order.
    let records: Vec<serde_json::Value> = serde_json::from_str(&fs::read_to_string(&json)?)?;
    let images: Vec<&str> = records.iter().filter_map(|r| r["image"].as_str()).collect();
    assert_eq!(images.len(), 2, "{images:?}");
    assert!(
        images[0].ends_with("clip_t00-00-00.300_f000003.y4m"),
        "{images:?}"
    );
    assert!(
        images[1].ends_with("clip_t00-00-00.900_f000009.y4m"),
        "{images:?}"
    );
    Ok(())
}

#[test]
fn a_video_that_cannot_be_read_fails_the_run() {
    let Some(model) = common::find_model_path() else {
        return;
    };
    let dir = tempdir().unwrap();
    let clip = dir.path().join("broken.mp4");
    fs::write(&clip, b"not a video").unwrap();
    cargo_bin_cmd!("fcs-cli")
        .arg("--input")
        .arg(&clip)
        .arg("--model")
        .arg(&model)
        .arg("--no-gpu")
        .assert()
        .failure();
}
