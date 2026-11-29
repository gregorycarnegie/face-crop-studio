//! The current photo's canvas and crop previews.

use super::*;

impl Studio {
    pub(super) fn publish_image(&mut self) {
        // The current photo may have changed.
        self.publish_summary();
        self.can_undo = !self.undo_stack.is_empty();
        self.can_redo = !self.redo_stack.is_empty();
        let turn = self.current_entry().map(|e| e.turn).unwrap_or_default();
        self.quarter_turns = i32::from(turn.quarters);
        self.tilt = f64::from(turn.tilt_deg);
        // Shown once its canvas copy is in the store; until then the canvas says it is opening.
        let Some(entry) = self
            .current_entry()
            .filter(|e| matches!(e.status, Status::Done) && self.canvases.contains(&e.uid))
        else {
            self.image_url.clear();
            self.faces.clear();
            self.image_changed();
            return;
        };
        let (w, h) = (entry.size.0.max(1) as f32, entry.size.1.max(1) as f32);
        let core: fcs_core::CropFraming = (&self.settings.crop).into();
        let image_url = images::url(&canvas_key(entry.uid));
        let size = entry.size;
        let faces = entry
            .faces
            .iter()
            .zip(&entry.selected)
            .enumerate()
            .map(|(i, (face, on))| {
                let b = face.detection.bbox;
                let x = (b.x / w).clamp(0.0, 1.0);
                let y = (b.y / h).clamp(0.0, 1.0);
                let crop = fcs_core::calculate_crop_region(size.0, size.1, b, &core);
                json!({
                    "index": i,
                    "x": x,
                    "y": y,
                    "w": (b.width / w).min(1.0 - x),
                    "h": (b.height / h).min(1.0 - y),
                    "score": face.detection.score,
                    "quality": format!("{:?}", face.quality),
                    "selected": on,
                    "manual": face.manual,
                    "modified": face.detection.bbox != face.original,
                    // Where this face's crop falls, in fractions of the photo: the overlay.
                    "crop": {
                        "x": crop.x as f32 / w,
                        "y": crop.y as f32 / h,
                        "w": crop.width as f32 / w,
                        "h": crop.height as f32 / h,
                    },
                })
            })
            .collect();
        self.image_url = image_url;
        self.image_width = size.0 as i32;
        self.image_height = size.1 as i32;
        self.faces = faces;
        self.image_changed();
    }

    /// Decode the current photo for previews, and remake its canvas copy if that was evicted.
    pub(super) fn load_current_image(&mut self) {
        let Some(uid) = self.current_uid() else {
            return;
        };
        if self.image.as_ref().is_some_and(|(held, _)| *held == uid) {
            self.request_previews();
            return;
        }
        self.image = None;
        let Some(entry) = self
            .current_entry()
            .filter(|e| matches!(e.status, Status::Done))
        else {
            return;
        };
        let source = entry.source.clone();
        let turn = entry.turn;
        let orient = self.settings.crop.auto_orient_exif;
        let handle = self.get_thread_handle();
        thread::spawn(move || {
            let loaded = pipeline::load(&source, orient, turn)
                .map(|image| (pipeline::canvas(&image), image));
            handle.invoke_mut(move |studio| studio.current_image_loaded(uid, loaded));
        });
    }

    pub(super) fn current_image_loaded(
        &mut self,
        uid: u64,
        loaded: anyhow::Result<(RgbImage, DynamicImage)>,
    ) {
        match loaded {
            Ok((canvas, image)) => {
                if self.current_uid() != Some(uid) {
                    return;
                }
                self.image = Some((uid, Arc::new(image)));
                if !self.canvases.contains(&uid) {
                    self.cache_canvas(uid, canvas);
                    self.publish_image();
                }
                self.request_previews();
            }
            // Read once already, so the file changed or went away since.
            Err(err) => {
                let err = format!("{err:#}");
                warn!("{err}");
                self.note("error", err.clone());
                if let Some(position) = self.position(uid) {
                    self.entries[position].status = Status::Failed(err);
                    self.publish_row(position);
                }
                self.publish_image();
            }
        }
    }

    /// Hold `canvas` as photo `uid`'s copy, evicting the oldest other one past
    /// [`CANVAS_CACHE`]. Never the current photo's: it is on screen.
    pub(super) fn cache_canvas(&mut self, uid: u64, canvas: RgbImage) {
        images::put(&canvas_key(uid), Pixels::Rgb(canvas));
        self.canvases.retain(|&held| held != uid);
        self.canvases.push_back(uid);
        let current = self.current_uid();
        while self.canvases.len() > CANVAS_CACHE {
            let Some(oldest) = self.canvases.iter().position(|&held| Some(held) != current) else {
                break;
            };
            if let Some(evicted) = self.canvases.remove(oldest) {
                images::remove(&canvas_key(evicted));
            }
        }
    }

    /// Render the selected faces of the current photo with the current settings. One render
    /// at a time: edits that land meanwhile (a dragged slider) coalesce into one more.
    pub(super) fn request_previews(&mut self) {
        if self.preview_running {
            self.preview_dirty = true;
            return;
        }
        let (Some(engine), Some((uid, image))) = (self.engine.clone(), self.image.clone()) else {
            return;
        };
        let Some(entry) = self.current_entry().filter(|e| e.uid == uid) else {
            return;
        };
        let faces: Vec<(usize, Face)> = entry
            .faces
            .iter()
            .zip(&entry.selected)
            .enumerate()
            .filter(|(_, (_, on))| **on)
            .map(|(i, (face, _))| (i, face.clone()))
            .collect();
        self.preview_running = true;
        self.preview_seq += 1;
        let seq = self.preview_seq;
        let settings = self.settings.clone();
        let handle = self.get_thread_handle();
        thread::spawn(move || {
            let previews: Vec<(usize, RgbaImage)> = faces
                .into_iter()
                .map(|(i, face)| {
                    let crop = pipeline::finish(&engine, &image, &face.detection, &settings);
                    (i, pipeline::preview(&crop.image))
                })
                .collect();
            handle.invoke_mut(move |studio| studio.previews_ready(uid, seq, previews));
        });
    }

    pub(super) fn previews_ready(&mut self, uid: u64, seq: u64, previews: Vec<(usize, RgbaImage)>) {
        self.preview_running = false;
        // Fresh keys each render, so QML never shows a cached older one; the last set is
        // already on screen and can leave the store.
        for key in self.preview_keys.drain(..) {
            images::remove(&key);
        }
        if self.current_uid() == Some(uid) {
            let mut keys = Vec::with_capacity(previews.len());
            self.previews = previews
                .into_iter()
                .map(|(i, pixels)| {
                    let key = format!("preview/{seq}/{i}");
                    let url = images::put(&key, Pixels::Rgba(pixels));
                    keys.push(key);
                    json!({ "index": i, "url": url })
                })
                .collect();
            self.preview_keys = keys;
            self.previews_changed();
        }
        if std::mem::take(&mut self.preview_dirty) {
            self.request_previews();
        }
    }
}

pub(super) fn canvas_key(uid: u64) -> String {
    format!("canvas/{uid}")
}

/// `shape`'s outline drawn into a `width` x `height` box, as [x, y] fractions of it.
pub(super) fn outline(shape: &CropShape, width: f32, height: f32) -> Vec<Value> {
    // Traced at a real pixel size (longest side 200), so curves get enough points to look
    // smooth at any size QML draws them.
    let scale = 200.0 / width.max(height).max(1.0);
    let (w, h) = ((width * scale).max(1.0), (height * scale).max(1.0));
    outline_points_for_rect(w, h, shape)
        .into_iter()
        .map(|(x, y)| json!([x / w, y / h]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_catalogue_shape_has_an_outline_inside_its_box() {
        for (label, shape) in fcs_utils::shape_catalogue() {
            let points = outline(&shape, 400.0, 300.0);
            assert!(points.len() >= 3, "{label}");
            for p in points {
                let (x, y) = (p[0].as_f64().unwrap(), p[1].as_f64().unwrap());
                assert!(
                    (-0.01..=1.01).contains(&x) && (-0.01..=1.01).contains(&y),
                    "{label}: ({x}, {y})"
                );
            }
        }
    }
}
