//! The camera stream's callbacks.

use super::*;

impl Studio {
    pub(super) fn stop_camera(&mut self) {
        if let Some(camera) = self.camera.take() {
            camera.stop.store(true, Ordering::Relaxed);
            self.note("info", "Camera off".into());
        }
        self.camera_frame = None;
        self.camera_live = false;
        self.camera_url.clear();
        self.camera_faces.clear();
        images::remove("camera/0");
        images::remove("camera/1");
        self.camera_frame_changed();
    }

    pub(super) fn camera_started(&mut self, name: String, width: u32, height: u32) {
        if self.camera.is_some() {
            self.camera_status = format!("{name} · {width}×{height}");
            self.note("ok", format!("Camera on: {name}, {width}×{height}"));
            self.camera_changed();
        }
    }

    pub(super) fn camera_failed(&mut self, message: String) {
        warn!("{message}");
        self.note("error", message.clone());
        self.camera = None;
        self.camera_status = message;
        self.camera_changed();
    }

    pub(super) fn camera_frame_ready(
        &mut self,
        frame: Arc<DynamicImage>,
        rgb: RgbImage,
        faces: Vec<Value>,
    ) {
        // Closed while this frame was on its way.
        let Some(camera) = &self.camera else {
            return;
        };
        camera.busy.store(false, Ordering::Release);
        self.camera_frames += 1;
        // Alternating keys: a new URL each frame, without keeping more than two frames.
        let key = format!("camera/{}", self.camera_frames % 2);
        self.camera_url = images::put(&key, Pixels::Rgb(rgb));
        self.camera_faces = faces;
        self.camera_frame = Some(frame);
        self.camera_frame_changed();
    }
}

/// Detected faces as boxes in fractions of a `width` x `height` frame.
pub(super) fn frame_faces(
    detections: &[fcs_core::Detection],
    width: u32,
    height: u32,
) -> Vec<Value> {
    let (w, h) = (width.max(1) as f32, height.max(1) as f32);
    detections
        .iter()
        .map(|d| {
            let b = d.bbox;
            let (x, y) = ((b.x / w).clamp(0.0, 1.0), (b.y / h).clamp(0.0, 1.0));
            json!({ "x": x, "y": y, "w": (b.width / w).min(1.0 - x), "h": (b.height / h).min(1.0 - y) })
        })
        .collect()
}
