//! The Develop tab: editing the current photo when it is a camera RAW file.

use super::*;
use fcs_utils::raw_edit::{DevelopParams, RawEditor, WhiteBalance, save_edit, unedited};
use std::{collections::HashMap, time::Duration};

/// How long an edit rests before it is written beside the photo: a dragged slider makes many.
const SAVE_AFTER: Duration = Duration::from_millis(300);

/// Writes edits beside their photos on a thread of its own.
struct Saver {
    edits: mpsc::Sender<(PathBuf, Edit)>,
    thread: thread::JoinHandle<()>,
}

impl Saver {
    fn start(failed: impl Fn(String) + Send + 'static) -> Self {
        let (edits, waiting) = mpsc::channel::<(PathBuf, Edit)>();
        let thread = thread::spawn(move || {
            while let Ok(first) = waiting.recv() {
                let mut newest = HashMap::from([first]);
                while let Ok((photo, edit)) = waiting.recv_timeout(SAVE_AFTER) {
                    newest.insert(photo, edit);
                }
                for (photo, edit) in newest {
                    if let Err(err) = save_edit(&photo, edit.as_ref()) {
                        failed(format!("{err:#}"));
                    }
                }
            }
        });
        Self { edits, thread }
    }

    /// Write what is still waiting, and stop.
    fn finish(self) {
        drop(self.edits);
        let _ = self.thread.join();
    }
}

/// The photo being edited and the renders of it: the canvas copy after every change, one at a
/// time as [`Renders`] are, then the full size once the changes rest.
#[derive(Default)]
pub(super) struct Develop {
    /// The current photo, once the tab has asked for it.
    editor: Option<(u64, Arc<RawEditor>)>,
    opening: bool,
    drawing: bool,
    again: bool,
    /// Stops the full-size render under way.
    stop: Arc<AtomicBool>,
    saver: Option<Saver>,
}

impl Develop {
    /// Another photo became current.
    pub(super) fn close(&mut self) {
        self.editor = None;
        self.stop.store(true, Ordering::Relaxed);
    }

    /// Wait for the edits still to be written, as the app closes.
    pub(super) fn finish_saving(&mut self) {
        if let Some(saver) = self.saver.take() {
            saver.finish();
        }
    }
}

impl Studio {
    /// The current photo, if it can be edited.
    fn raw_entry(&self) -> Option<&Entry> {
        self.current_entry()
            .filter(|e| matches!(e.status, Status::Done) && e.source.raw().is_some())
    }

    /// The current photo's editor, if it is open.
    fn raw_editor(&self) -> Option<Arc<RawEditor>> {
        let uid = self.current_uid();
        let (_, editor) = self.develop.editor.as_ref().filter(|e| Some(e.0) == uid)?;
        Some(editor.clone())
    }

    /// What the Develop tab shows: whether the photo can be edited (`available`) and is open for
    /// it (`ready`), its settings, and its light in kelvin and tint, null where the file does not
    /// let them be known. `others` is how many photos `copyDevelop` reaches, `replaces` how many of
    /// those lose an edit to it.
    pub(super) fn publish_develop(&mut self) {
        let shown = match self.raw_entry() {
            None => json!({ "available": false }),
            Some(entry) => {
                let editor = self.raw_editor();
                let edit = entry.edit.clone().flatten();
                let edited = edit.is_some();
                let params = edit.unwrap_or_else(unedited);
                let as_shot = editor.as_ref().and_then(|editor| editor.as_shot());
                let light = match params.white_balance {
                    WhiteBalance::Temperature { kelvin, tint } => Some((kelvin, tint)),
                    _ => as_shot,
                };
                let others = self.copy_targets();
                let replaces = others.iter().filter(|&&i| {
                    let theirs = self.entries[i].edit.as_ref();
                    theirs.is_some_and(|theirs| {
                        theirs.is_some() && Some(theirs) != entry.edit.as_ref()
                    })
                });
                json!({
                    "available": true,
                    "ready": editor.is_some(),
                    "edited": edited,
                    "others": others.len(),
                    "replaces": replaces.count(),
                    "kelvin": light.map(|l| l.0),
                    "tint": light.map(|l| l.1),
                    "params": params,
                })
            }
        };
        if shown != self.develop_json {
            self.develop_json = shown;
            self.develop_changed();
        }
    }

    /// Decode the current photo for editing, unless that is done or under way.
    pub(super) fn open_raw(&mut self) {
        if self.develop.opening || self.raw_editor().is_some() {
            return;
        }
        let Some((uid, source)) = self.raw_entry().map(|e| (e.uid, e.source.clone())) else {
            return;
        };
        self.develop.opening = true;
        let handle = self.get_thread_handle();
        thread::spawn(move || {
            let editor = RawEditor::open(source.name());
            handle.invoke_mut(move |studio| {
                studio.develop.opening = false;
                if studio.current_uid() != Some(uid) {
                    return studio.open_raw();
                }
                match editor {
                    Ok(editor) => studio.develop.editor = Some((uid, Arc::new(editor))),
                    Err(err) => studio.develop_failed(format!("{err:#}")),
                }
                studio.publish_develop();
            });
        });
    }

    fn develop_failed(&mut self, message: String) {
        warn!("{message}");
        self.note("error", message.clone());
        self.toast(message, String::new());
    }

    /// Merge `patch` into the current photo's edit.
    pub(super) fn patch_edit(&mut self, patch: Value) {
        let Some(entry) = self.raw_entry() else {
            return;
        };
        let params = entry.edit.clone().flatten().unwrap_or_else(unedited);
        match patched(&params, patch.clone()) {
            Ok(params) => {
                let edit = (params != unedited()).then_some(params);
                self.edit_photo(edit, &setting(&patch));
            }
            Err(err) => self.develop_failed(format!("Couldn't apply that setting: {err:#}")),
        }
    }

    /// Give the current photo `edit`, as a step to undo. Steps of the same `setting` in a row
    /// are one.
    pub(super) fn edit_photo(&mut self, edit: Edit, setting: &str) {
        let Some(entry) = self.raw_entry() else {
            return;
        };
        let old = entry.edit.clone().flatten();
        if old == edit {
            return;
        }
        let before = (entry.faces.clone(), entry.selected.clone(), old);
        if let Some(entry) = self.current_entry_mut() {
            entry.edit = Some(edit);
        }
        self.history.record_run(before, setting);
        self.photo_edited();
    }

    /// The current photo's edit is a new one: save it, and bring everything drawn up to date.
    pub(super) fn photo_edited(&mut self) {
        // An export from here on must not take the old pixels.
        self.image = None;
        self.save_edits(&[self.current as usize]);
        self.publish_image();
        self.draw_edit();
    }

    fn save_edits(&mut self, positions: &[usize]) {
        let handle = self.get_thread_handle();
        let saver = self.develop.saver.get_or_insert_with(|| {
            Saver::start(move |err| handle.invoke_mut(move |studio| studio.develop_failed(err)))
        });
        for entry in positions.iter().filter_map(|&i| self.entries.get(i)) {
            if let Some(photo) = entry.source.raw() {
                let edit = entry.edit.clone().flatten();
                let _ = saver.edits.send((photo.to_path_buf(), edit));
            }
        }
    }

    /// Draw the current photo's canvas copy with its edit: now, or after the one being drawn.
    fn draw_edit(&mut self) {
        self.develop.stop.store(true, Ordering::Relaxed);
        if self.develop.drawing {
            self.develop.again = true;
            return;
        }
        let Some(entry) = self.raw_entry() else {
            return;
        };
        let (uid, turn, edit) = (entry.uid, entry.turn, entry.edit.clone().flatten());
        let Some(editor) = self.raw_editor() else {
            self.canvases.forget(uid);
            return self.load_current_image();
        };
        self.develop.drawing = true;
        let handle = self.get_thread_handle();
        thread::spawn(move || {
            let params = edit.clone().unwrap_or_else(unedited);
            let go = AtomicBool::new(false);
            let drawn = editor
                .render(&params, Some(pipeline::CANVAS_SIDE), &go)
                .map(|image| {
                    let image = DynamicImage::ImageRgb8(image.unwrap_or_default());
                    let image = pipeline::apply_turn(image, turn);
                    (pipeline::canvas(&image), pipeline::thumb(&image))
                });
            handle.invoke_mut(move |studio| studio.edit_drawn(uid, turn, edit, drawn));
        });
    }

    fn edit_drawn(
        &mut self,
        uid: u64,
        turn: Turn,
        edit: Edit,
        drawn: anyhow::Result<(RgbImage, RgbImage)>,
    ) {
        self.develop.drawing = false;
        let again = std::mem::take(&mut self.develop.again);
        let is_current = self.current_uid() == Some(uid);
        let position = self.position(uid).filter(|&i| {
            // Turned meanwhile: its new detection draws it.
            matches!(self.entries[i].status, Status::Done) && self.entries[i].turn == turn
        });
        let newest = position.is_some_and(|i| self.entries[i].edit.as_ref() == Some(&edit));
        match (drawn, position) {
            (Err(err), _) => self.develop_failed(format!("{err:#}")),
            (Ok((canvas, thumb)), Some(position)) if newest || is_current => {
                let keep = self.current_uid();
                self.canvases.put(uid, canvas, keep);
                if newest {
                    self.put_thumb(position, thumb);
                }
                if is_current {
                    self.publish_image();
                }
                if is_current && newest {
                    self.finish_edit();
                }
            }
            // Left with its last change not drawn.
            (Ok(_), Some(_)) => self.redraw(vec![uid]),
            (Ok(_), None) => {}
        }
        if again {
            self.draw_edit();
        }
    }

    /// Render the current photo at full size, for the crop previews and the export.
    fn finish_edit(&mut self) {
        let (Some(entry), Some(editor)) = (self.raw_entry(), self.raw_editor()) else {
            return;
        };
        let (uid, turn, source) = (entry.uid, entry.turn, entry.source.clone());
        let edit = entry.edit.clone().flatten();
        let orient = self.settings.crop.auto_orient_exif;
        let stop = Arc::new(AtomicBool::new(false));
        self.develop.stop = stop.clone();
        let handle = self.get_thread_handle();
        thread::spawn(move || {
            let image = match &edit {
                Some(params) => editor.render(params, None, &stop).map(|image| {
                    image.map(|i| pipeline::apply_turn(DynamicImage::ImageRgb8(i), turn))
                }),
                // To the pixel what it was before it was edited.
                None => pipeline::load(&source, orient, turn, &edit).map(Some),
            };
            handle.invoke_mut(move |studio| {
                let same = studio
                    .raw_entry()
                    .is_some_and(|e| (e.uid, e.turn) == (uid, turn) && e.edit == Some(edit));
                match image {
                    Ok(Some(image)) if same => {
                        studio.image = Some((uid, Arc::new(image)));
                        studio.request_previews();
                    }
                    Ok(_) => {}
                    Err(err) => studio.develop_failed(format!("{err:#}")),
                }
            });
        });
    }

    /// The other RAW photos in the queue, less those whose own edit is not known yet.
    fn copy_targets(&self) -> Vec<usize> {
        (0..self.entries.len())
            .filter(|&i| i != self.current as usize)
            .filter(|&i| self.entries[i].source.raw().is_some() && self.entries[i].edit.is_some())
            .collect()
    }

    /// Give every other RAW photo the current one's edit.
    pub(super) fn copy_edit(&mut self) {
        let Some(edit) = self.raw_entry().map(|e| e.edit.clone().flatten()) else {
            return;
        };
        let mut others = self.copy_targets();
        others.retain(|&i| self.entries[i].edit != Some(edit.clone()));
        for &i in &others {
            self.entries[i].edit = Some(edit.clone());
        }
        self.save_edits(&others);
        self.publish_develop();
        self.redraw(others.iter().map(|&i| self.entries[i].uid).collect());
        self.toast(
            format!("Copied the settings to {}", photos(others.len())),
            String::new(),
        );
    }

    /// Draw photos `uids` again after their edits changed: their queue pictures now, one after
    /// the other, and the rest when one is shown.
    pub(super) fn redraw(&mut self, uids: Vec<u64>) {
        let mut jobs = Vec::new();
        for uid in uids {
            self.canvases.forget(uid);
            if self.current_uid() == Some(uid) {
                self.image = None;
                self.load_current_image();
            }
            // One that waits for its detection is drawn after that.
            if let Some(entry) = self
                .position(uid)
                .map(|i| &self.entries[i])
                .filter(|e| matches!(e.status, Status::Done))
            {
                let edit = entry.edit.clone().flatten();
                jobs.push((uid, entry.source.clone(), entry.turn, edit));
            }
        }
        let orient = self.settings.crop.auto_orient_exif;
        let handle = self.get_thread_handle();
        thread::spawn(move || {
            for (uid, source, turn, edit) in jobs {
                let thumb = pipeline::load(&source, orient, turn, &edit)
                    .map(|image| pipeline::thumb(&image));
                handle.invoke_mut(move |studio| {
                    let position = studio.position(uid).filter(|&i| {
                        let entry = &studio.entries[i];
                        matches!(entry.status, Status::Done)
                            && entry.turn == turn
                            && entry.edit == Some(edit)
                    });
                    match (thumb, position) {
                        (Ok(thumb), Some(position)) => studio.put_thumb(position, thumb),
                        (Err(err), Some(_)) => studio.develop_failed(format!("{err:#}")),
                        (_, None) => {}
                    }
                });
            }
        });
    }

    fn put_thumb(&mut self, position: usize, thumb: RgbImage) {
        let entry = &mut self.entries[position];
        images::remove(&thumb_key(entry.uid, entry.rev));
        entry.rev += 1;
        images::put(&thumb_key(entry.uid, entry.rev), Pixels::Rgb(thumb));
        self.publish_row(position);
    }
}

/// `params` with `patch` merged into their serialized form, as QML sends changes.
fn patched(params: &DevelopParams, patch: Value) -> anyhow::Result<DevelopParams> {
    let mut value = serde_json::to_value(params)?;
    if let (Some(light), Value::Object(value)) = (patch.get("white_balance"), &mut value) {
        // One kind of light takes another's place: merged, it would be both.
        value.insert("white_balance".into(), light.clone());
    }
    merge(&mut value, patch);
    let params: DevelopParams = serde_json::from_value(value)?;
    params.check()?;
    Ok(params)
}

/// Which setting a patch is for, as `tone.contrast`.
fn setting(patch: &Value) -> String {
    match patch {
        Value::Object(fields) => fields
            .iter()
            .map(|(key, value)| format!("{key}.{}", setting(value)))
            .collect(),
        _ => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fcs_utils::raw_edit::read_edit;

    fn fixture() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../fixtures/raw/linear.dng")
    }

    #[test]
    fn a_patch_changes_one_setting_and_a_light_takes_the_place_of_another() {
        let mut params = unedited();
        params.white_balance = WhiteBalance::Neutral([0.5, 1.0, 0.6]);
        let light =
            json!({ "white_balance": { "temperature": { "kelvin": 5000.0, "tint": 8.0 } } });
        let params = patched(&params, light).unwrap();
        let light = WhiteBalance::Temperature {
            kelvin: 5000.0,
            tint: 8.0,
        };
        assert_eq!(params.white_balance, light);

        let patch = json!({ "tone": { "contrast": 0.25 } });
        assert_eq!(setting(&patch), "tone.contrast.");
        let params = patched(&params, patch).unwrap();
        assert_eq!((params.tone.contrast, params.tone.shadows), (0.25, 0.0));
        assert_eq!(params.white_balance, light);

        let back = json!({ "tone": { "contrast": 0.0 }, "white_balance": "as_shot" });
        assert_eq!(patched(&params, back).unwrap(), unedited());
        assert!(patched(&params, json!({ "tone": { "contrast": 9.0 } })).is_err());
    }

    #[test]
    fn the_last_of_many_edits_is_written_though_the_app_closes() {
        let dir = std::env::temp_dir().join(format!("fcs-qt-saver-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let photo = dir.join("photo.dng");
        let saver = Saver::start(|err| panic!("{err}"));
        for step in 1..=20 {
            let mut edit = unedited();
            edit.exposure = step as f32 / 10.0;
            saver.edits.send((photo.clone(), Some(edit))).unwrap();
        }
        saver.finish();
        let saved = read_edit(&photo).unwrap().expect("an edit");
        assert_eq!(saved.exposure, 2.0);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_photo_loads_with_its_edit_at_the_size_it_had() {
        let source = Source::File(fixture());
        let turn = Turn {
            quarters: 1,
            tilt_deg: 0.0,
        };
        let load = |edit: &Edit| pipeline::load(&source, true, turn, edit).unwrap().to_rgb8();
        let mut edit = unedited();
        edit.exposure = 1.0;
        let (plain, lighter) = (load(&None), load(&Some(edit)));
        assert_eq!(plain.dimensions(), (60, 40));
        assert_eq!(lighter.dimensions(), plain.dimensions());
        let sum = |image: &RgbImage| image.iter().map(|&v| u64::from(v)).sum::<u64>();
        assert!(sum(&lighter) > sum(&plain));
    }

    /// The copy button asks before it replaces an edit, going by these counts.
    #[test]
    fn the_copy_counts_follow_other_photos_as_they_load_and_leave() {
        let entry = |uid, status, edit| Entry {
            uid,
            source: Source::File(format!("{uid}.nef").into()),
            turn: Turn::default(),
            edit,
            rev: 0,
            status,
            size: (1, 1),
            faces: Vec::new(),
            selected: Vec::new(),
            mapped: None,
        };
        let mut studio = Studio::default();
        studio.entries = vec![
            entry(1, Status::Done, Some(None)),
            entry(2, Status::Queued, None),
        ];
        studio.pending = 1;
        studio.current = 0;
        studio.publish_queue();
        studio.publish_image();
        let counts = |studio: &Studio| {
            let shown = &studio.develop_json;
            (shown["others"].as_u64(), shown["replaces"].as_u64())
        };
        assert_eq!(counts(&studio), (Some(0), Some(0)));

        let mut edit = unedited();
        edit.exposure = 1.0;
        let detected = pipeline::Detected {
            edit: Some(edit),
            image: Arc::new(DynamicImage::new_rgb8(1, 1)),
            faces: Vec::new(),
            canvas: RgbImage::new(1, 1),
            thumb: RgbImage::new(1, 1),
        };
        studio.detected(2, Ok(detected));
        assert_eq!(counts(&studio), (Some(1), Some(1)));

        studio.remove(1);
        assert_eq!(counts(&studio), (Some(0), Some(0)));
    }

    #[test]
    fn only_raw_files_can_be_edited() {
        assert!(Source::File("a.NEF".into()).raw().is_some());
        assert!(Source::File("a.jpg".into()).raw().is_none());
        let image = Arc::new(DynamicImage::new_rgb8(1, 1));
        let name = "a.nef".into();
        assert!(Source::Memory { name, image }.raw().is_none());
    }
}
