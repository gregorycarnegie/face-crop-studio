//! The current photo's canvas and crop previews.

use super::*;

/// Photos whose canvas copy is in the image store, oldest first. The list and the store change
/// together, so a photo is listed exactly while its copy can be shown.
#[derive(Default)]
pub(super) struct Canvases {
    held: VecDeque<(u64, u64)>,
    /// Numbers each copy, second in `held`: a photo that is drawn again needs a new URL.
    seq: u64,
}

impl Canvases {
    pub(super) fn contains(&self, uid: u64) -> bool {
        self.url(uid).is_some()
    }

    /// Where QML loads photo `uid`'s copy from, if one is held.
    pub(super) fn url(&self, uid: u64) -> Option<String> {
        let held = self.held.iter().find(|held| held.0 == uid)?;
        Some(images::url(&canvas_key(*held)))
    }

    /// Hold `canvas` as photo `uid`'s copy, evicting the oldest others past [`CANVAS_CACHE`];
    /// never `keep`'s (the current photo's: it is on screen).
    pub(super) fn put(&mut self, uid: u64, canvas: RgbImage, keep: Option<u64>) {
        self.forget(uid);
        self.seq += 1;
        images::put(&canvas_key((uid, self.seq)), Pixels::Rgb(canvas));
        self.held.push_back((uid, self.seq));
        while self.held.len() > CANVAS_CACHE {
            let Some(oldest) = self.held.iter().position(|held| Some(held.0) != keep) else {
                break;
            };
            if let Some(evicted) = self.held.remove(oldest) {
                images::remove(&canvas_key(evicted));
            }
        }
    }

    /// Drop photo `uid`'s copy, if one is held.
    pub(super) fn forget(&mut self, uid: u64) {
        self.held.retain(|&held| {
            if held.0 == uid {
                images::remove(&canvas_key(held));
            }
            held.0 != uid
        });
    }
}

/// The preview render: one at a time, with any requests that land meanwhile (a dragged slider)
/// folded into one more.
#[derive(Default)]
pub(super) struct Renders {
    running: bool,
    again: bool,
    /// Names each render's image keys, so QML never shows a cached older one.
    seq: u64,
    /// Image-store keys of the previews on screen.
    keys: Vec<String>,
}

impl Renders {
    /// Whether a render may start now. While one runs, false, and one more is owed.
    fn may_start(&mut self) -> bool {
        self.again |= self.running;
        !self.running
    }

    /// A render begins: its sequence number.
    fn start(&mut self) -> u64 {
        self.running = true;
        self.seq += 1;
        self.seq
    }

    /// The render finished: free the previews it replaces. True when one more is owed.
    fn finish(&mut self) -> bool {
        self.running = false;
        for key in self.keys.drain(..) {
            images::remove(&key);
        }
        std::mem::take(&mut self.again)
    }

    /// The finished render's previews went on screen under `keys`.
    fn hold(&mut self, keys: Vec<String>) {
        self.keys = keys;
    }
}

impl Studio {
    pub(super) fn publish_image(&mut self) {
        // The current photo may have changed.
        self.publish_summary();
        self.can_undo = self.history.can_undo();
        self.can_redo = self.history.can_redo();
        let turn = self.current_entry().map(|e| e.turn).unwrap_or_default();
        self.quarter_turns = i32::from(turn.quarters);
        self.tilt = f64::from(turn.tilt_deg);
        self.publish_develop();
        // Shown once its canvas copy is in the store; until then the canvas says it is opening.
        let Some((entry, image_url)) = self
            .current_entry()
            .filter(|e| matches!(e.status, Status::Done))
            .and_then(|e| Some((e, self.canvases.url(e.uid)?)))
        else {
            self.image_url.clear();
            self.faces.clear();
            self.image_changed();
            return;
        };
        let (w, h) = (entry.size.0.max(1) as f32, entry.size.1.max(1) as f32);
        let core: fcs_core::CropFraming = (&self.settings.crop).into();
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
                    "name": face.name.clone().unwrap_or_default(),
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
        let edit = entry.edit.clone().flatten();
        let orient = self.settings.crop.auto_orient_exif;
        let handle = self.get_thread_handle();
        thread::spawn(move || {
            let loaded = pipeline::load(&source, orient, turn, &edit)
                .map(|image| (pipeline::canvas(&image), image));
            handle.invoke_mut(move |studio| studio.current_image_loaded(uid, edit, loaded));
        });
    }

    pub(super) fn current_image_loaded(
        &mut self,
        uid: u64,
        edit: Edit,
        loaded: anyhow::Result<(RgbImage, DynamicImage)>,
    ) {
        // Edited meanwhile: what follows that brings the new pixels.
        if self
            .current_entry()
            .is_some_and(|e| e.uid == uid && e.edit != Some(edit))
        {
            return;
        }
        match loaded {
            Ok((canvas, image)) => {
                if self.current_uid() != Some(uid) {
                    return;
                }
                if !self.canvases.contains(uid) {
                    let keep = self.current_uid();
                    self.canvases.put(uid, canvas, keep);
                    self.publish_image();
                }
                self.hold_image(uid, Arc::new(image));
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

    /// Render the selected faces of the current photo with the current settings. One render
    /// at a time: edits that land meanwhile (a dragged slider) coalesce into one more.
    pub(super) fn request_previews(&mut self) {
        if !self.renders.may_start() {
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
        let seq = self.renders.start();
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
        let again = self.renders.finish();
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
            self.renders.hold(keys);
            self.previews_changed();
        }
        if again {
            self.request_previews();
        }
    }
}

/// Ends in what changes when a photo is drawn again: CanvasView.qml goes by the rest.
fn canvas_key((uid, seq): (u64, u64)) -> String {
    format!("canvas/{uid}/{seq}")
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
    fn canvases_evict_the_oldest_past_the_limit_but_never_the_kept_one() {
        // uids far from any other test's, as the image store is shared.
        let base = 9_000_000;
        let mut canvases = Canvases::default();
        let pixel = || RgbImage::new(1, 1);
        for uid in base..base + CANVAS_CACHE as u64 {
            canvases.put(uid, pixel(), Some(base));
        }
        canvases.put(base + 100, pixel(), Some(base));
        assert!(canvases.contains(base), "the current photo's copy stays");
        assert!(!canvases.contains(base + 1), "the oldest other one goes");
        assert!(
            !images::holds(&canvas_key((base + 1, 2))),
            "and leaves the store with it"
        );
        let first = (base + 100, canvases.seq);
        assert!(images::holds(&canvas_key(first)));
        assert_eq!(canvases.held.len(), CANVAS_CACHE);

        let url = canvases.url(base + 100);
        canvases.put(base + 100, pixel(), Some(base));
        assert_ne!(
            canvases.url(base + 100),
            url,
            "drawn again, it is loaded again"
        );
        assert!(!images::holds(&canvas_key(first)));
        assert_eq!(canvases.held.len(), CANVAS_CACHE);

        canvases.forget(base + 100);
        assert!(!canvases.contains(base + 100));
        for (uid, _) in canvases.held.clone() {
            canvases.forget(uid);
        }
    }

    #[test]
    fn renders_run_one_at_a_time_and_fold_requests_into_one_more() {
        let mut renders = Renders::default();
        assert!(renders.may_start());
        let first = renders.start();
        assert!(!renders.may_start());
        assert!(
            !renders.may_start(),
            "two requests while running still owe just one"
        );
        assert!(renders.finish(), "one more is owed");
        assert!(renders.may_start());
        assert!(renders.start() > first, "each render gets fresh keys");
        assert!(!renders.finish(), "nothing came in meanwhile");

        images::put("preview/test-only/0", Pixels::Rgb(RgbImage::new(1, 1)));
        renders.hold(vec!["preview/test-only/0".into()]);
        renders.start();
        renders.finish();
        assert!(
            !images::holds("preview/test-only/0"),
            "a finished render frees the old previews"
        );
    }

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
