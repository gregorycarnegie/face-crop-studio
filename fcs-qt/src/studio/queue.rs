//! The photo queue, detection, and editing the current photo's faces.

use super::*;

/// Edits of the current photo, as undo and redo steps. Both go when another photo becomes
/// current or this one's faces are found again: the steps describe boxes that no longer exist.
#[derive(Default)]
pub(super) struct History {
    undo: Vec<Snapshot>,
    redo: Vec<Snapshot>,
    /// The setting the last step changed, and when it last did: see [`History::record_run`].
    run: Option<(String, Instant)>,
}

impl History {
    /// An edit was made: `before` becomes an undo step, and the redo steps no longer apply.
    pub(super) fn record(&mut self, before: Snapshot) {
        self.undo.push(before);
        if self.undo.len() > UNDO_LIMIT {
            self.undo.remove(0);
        }
        self.redo.clear();
        self.run = None;
    }

    /// [`History::record`] for one of the many steps of a dragged slider, `setting`: those that
    /// follow each other closely are undone together.
    pub(super) fn record_run(&mut self, before: Snapshot, setting: &str) {
        let now = Instant::now();
        let follows = self.run.as_ref().is_some_and(|(last, at)| {
            last == setting && now.duration_since(*at) < std::time::Duration::from_secs(1)
        });
        if !follows {
            self.record(before);
        }
        self.run = Some((setting.to_string(), now));
    }

    /// Undo (`back`) or redo: swap the photo's faces, selection and edit for the step's, keeping
    /// the swapped-out ones to step back to. False, changing nothing, with no step that way.
    pub(super) fn step(
        &mut self,
        back: bool,
        faces: &mut Vec<Face>,
        selected: &mut Vec<bool>,
        edit: &mut Edit,
    ) -> bool {
        self.run = None;
        let (from, to) = if back {
            (&mut self.undo, &mut self.redo)
        } else {
            (&mut self.redo, &mut self.undo)
        };
        let Some((f, s, e)) = from.pop() else {
            return false;
        };
        to.push((
            std::mem::replace(faces, f),
            std::mem::replace(selected, s),
            std::mem::replace(edit, e),
        ));
        true
    }

    pub(super) fn clear(&mut self) {
        self.undo.clear();
        self.redo.clear();
        self.run = None;
    }

    pub(super) fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub(super) fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }
}

impl Studio {
    /// Queue an image that has no file (a snapshot or a paste) and show it.
    pub(super) fn add_memory(&mut self, name: PathBuf, image: Arc<DynamicImage>) {
        let label = file_name(&name);
        let entry = Entry {
            uid: self.next_uid,
            source: Source::Memory { name, image },
            turn: Turn::default(),
            edit: None,
            rev: 0,
            status: Status::Queued,
            size: (0, 0),
            faces: Vec::new(),
            selected: Vec::new(),
            mapped: None,
        };
        self.next_uid += 1;
        self.send_detection(&entry);
        self.entries.push(entry);
        self.pending += 1;
        self.toast(format!("Added {label} to the photos"), String::new());
        self.current = self.entries.len() as i32 - 1;
        if self.mapping.is_some() {
            self.apply_mapping();
        }
        self.publish_queue();
        self.current_changed();
    }

    pub(super) fn add_paths(&mut self, dropped: Vec<PathBuf>) {
        let mut paths = Vec::new();
        let mut videos = Vec::new();
        // Absolute, as dialogs and drops give them: command-line paths are relative to wherever
        // the app was started, and the queue list and reports must not depend on that.
        let dropped = dropped
            .into_iter()
            .map(|p| std::path::absolute(&p).unwrap_or(p));
        for path in dropped {
            if path.is_dir() {
                let mut found: Vec<_> = fs::read_dir(&path)
                    .into_iter()
                    .flatten()
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| is_supported_image_path(p))
                    .collect();
                found.sort();
                paths.extend(found);
                let mut found: Vec<_> = fs::read_dir(&path)
                    .into_iter()
                    .flatten()
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| fcs_video::is_video_path(p))
                    .collect();
                found.sort();
                videos.extend(found);
            } else if is_supported_image_path(&path) {
                paths.push(path);
            } else if fcs_video::is_video_path(&path) {
                videos.push(path);
            } else if is_mapping_file(&path) {
                // A spreadsheet dropped with the photos names their exports.
                self.open_mapping(path);
            }
        }
        paths.retain(|p| {
            !self
                .entries
                .iter()
                .any(|e| e.source.file() == Some(p.as_path()))
        });
        // Asked about once the photos are in: which frames to take.
        self.queue_videos(videos);
        if paths.is_empty() {
            if self.mapping.is_none() && !self.videos.has_pending() {
                self.toast("No new supported photos there".into(), String::new());
            }
            return;
        }
        self.note("info", format!("Added {}", photos(paths.len())));
        for path in paths {
            let entry = Entry {
                uid: self.next_uid,
                source: Source::File(path),
                turn: Turn::default(),
                edit: None,
                rev: 0,
                status: Status::Queued,
                size: (0, 0),
                faces: Vec::new(),
                selected: Vec::new(),
                mapped: None,
            };
            self.next_uid += 1;
            self.send_detection(&entry);
            self.entries.push(entry);
            self.pending += 1;
        }
        if self.current < 0 {
            self.current = 0;
            self.publish_image();
        }
        if self.mapping.is_some() {
            // The new photos may be in the open mapping.
            self.apply_mapping();
        }
        self.publish_queue();
    }

    pub(super) fn send_detection(&self, entry: &Entry) {
        if let Some(jobs) = &self.jobs {
            let _ = jobs.send(DetectJob {
                uid: entry.uid,
                source: entry.source.clone(),
                orient: self.settings.crop.auto_orient_exif,
                turn: entry.turn,
                edit: entry.edit.clone(),
                detection: self.settings.detection.clone(),
            });
        }
    }

    pub(super) fn detected(&mut self, uid: u64, result: Result<Detected, String>) {
        // Removed while it was being detected: nothing to update, and `forget` already
        // took it off the pending count.
        let Some(position) = self.position(uid) else {
            return;
        };
        self.pending -= 1;
        let is_current = self.current == position as i32;
        let entry = &mut self.entries[position];
        let name = file_name(entry.source.name());
        match result {
            Ok(detected) => {
                let found = detected.faces.len();
                entry.size = (detected.image.width(), detected.image.height());
                entry.selected = vec![true; found];
                entry.faces = detected.faces;
                entry.status = Status::Done;
                // Edited (copied to, say) while it was being detected: these pixels are old.
                let edit = entry.edit.get_or_insert_with(|| detected.edit.clone());
                let stale = *edit != detected.edit;
                images::put(&thumb_key(uid, entry.rev), Pixels::Rgb(detected.thumb));
                let keep = self.current_uid();
                self.canvases.put(uid, detected.canvas, keep);
                self.note(
                    if found == 0 { "warn" } else { "ok" },
                    format!(
                        "{name}: {}",
                        if found == 0 {
                            "no faces found".into()
                        } else {
                            faces(found)
                        }
                    ),
                );
                if is_current {
                    // New boxes: the old edits no longer apply to anything.
                    self.history.clear();
                    self.image = (!stale).then_some((uid, detected.image));
                    self.publish_image();
                    self.request_previews();
                }
                if stale {
                    self.redraw(vec![uid]);
                }
            }
            Err(err) => {
                warn!("{err}");
                self.note("error", format!("{name}: {err}"));
                self.entries[position].status = Status::Failed(err);
                if is_current {
                    self.publish_image();
                }
            }
        }
        // Its saved edit is known now, and copying another's over it must ask first.
        self.publish_develop();
        self.publish_row(position);
    }

    /// Drop everything held for a photo leaving the queue.
    pub(super) fn forget(&mut self, entry: &Entry) {
        if matches!(entry.status, Status::Queued) {
            self.pending -= 1;
        }
        images::remove(&thumb_key(entry.uid, entry.rev));
        self.canvases.forget(entry.uid);
        if self
            .image
            .as_ref()
            .is_some_and(|(held, _)| *held == entry.uid)
        {
            self.image = None;
        }
    }

    /// Another photo became current (or none did): start it fitted and fresh.
    pub(super) fn current_changed(&mut self) {
        self.history.clear();
        self.develop.close();
        self.previews.clear();
        self.previews_changed();
        self.publish_image();
        self.load_current_image();
    }

    /// Apply `edit` to the current photo's faces as one undo step. `edit` returns `None` when
    /// it changed nothing, so a no-op leaves no step behind.
    pub(super) fn edit_faces(&mut self, edit: impl FnOnce(&mut Entry) -> Option<()>) {
        let Some(entry) = self
            .current_entry_mut()
            .filter(|e| matches!(e.status, Status::Done))
        else {
            return;
        };
        let before = (
            entry.faces.clone(),
            entry.selected.clone(),
            entry.edit.clone().flatten(),
        );
        if edit(entry).is_none() {
            return;
        }
        self.history.record(before);
        self.selection_edited();
    }

    pub(super) fn step_history(&mut self, back: bool) {
        let Some(entry) = usize::try_from(self.current)
            .ok()
            .and_then(|i| self.entries.get_mut(i))
        else {
            return;
        };
        let before = entry.edit.clone().flatten();
        let mut edit = before.clone();
        if self
            .history
            .step(back, &mut entry.faces, &mut entry.selected, &mut edit)
        {
            let edited = edit != before;
            entry.edit = Some(edit);
            self.selection_edited();
            if edited {
                self.photo_edited();
            }
        }
    }

    /// Change how the current photo is turned and send it back through detection: the old
    /// boxes were found on differently turned pixels. Its edits and history go with them.
    pub(super) fn turn_current(&mut self, change: impl FnOnce(&mut Turn)) {
        let Some(entry) = self
            .current_entry_mut()
            .filter(|e| matches!(e.status, Status::Done))
        else {
            return;
        };
        let before = entry.turn;
        change(&mut entry.turn);
        if entry.turn != before {
            self.requeue(self.current as usize);
            self.publish_row(self.current as usize);
        }
    }

    /// Send every finished or failed photo back through detection. Returns how many.
    pub(super) fn redetect_all(&mut self) -> usize {
        let positions: Vec<usize> = (0..self.entries.len())
            .filter(|&i| !matches!(self.entries[i].status, Status::Queued))
            .collect();
        for &position in &positions {
            self.requeue(position);
        }
        self.publish_queue();
        positions.len()
    }

    /// Clear photo `position`'s faces and detect it again with the current settings.
    pub(super) fn requeue(&mut self, position: usize) {
        let entry = &mut self.entries[position];
        let uid = entry.uid;
        entry.status = Status::Queued;
        entry.faces.clear();
        entry.selected.clear();
        images::remove(&thumb_key(uid, entry.rev));
        entry.rev += 1;
        self.canvases.forget(uid);
        self.pending += 1;
        self.send_detection(&self.entries[position]);
        if self.current == position as i32 {
            self.image = None;
            self.history.clear();
            self.previews.clear();
            self.previews_changed();
            self.publish_image();
        }
    }

    pub(super) fn position(&self, uid: u64) -> Option<usize> {
        self.entries.iter().position(|e| e.uid == uid)
    }

    pub(super) fn current_entry(&self) -> Option<&Entry> {
        usize::try_from(self.current)
            .ok()
            .and_then(|i| self.entries.get(i))
    }

    pub(super) fn current_entry_mut(&mut self) -> Option<&mut Entry> {
        usize::try_from(self.current)
            .ok()
            .and_then(|i| self.entries.get_mut(i))
    }

    pub(super) fn current_uid(&self) -> Option<u64> {
        self.current_entry().map(|e| e.uid)
    }

    pub(super) fn selection_edited(&mut self) {
        self.publish_image();
        self.publish_row(self.current as usize);
        self.request_previews();
    }
}

/// A box given in fractions of a `size` photo, in pixels, kept inside the photo and at
/// least [`MIN_BOX`] on a side.
pub(super) fn clamped_box(size: (u32, u32), x: f64, y: f64, w: f64, h: f64) -> BoundingBox {
    let (iw, ih) = (size.0 as f32, size.1 as f32);
    let side = |v: f64, full: f32| (v as f32 * full).clamp(MIN_BOX.min(full), full);
    let (width, height) = (side(w, iw), side(h, ih));
    BoundingBox {
        x: (x as f32 * iw).clamp(0.0, iw - width),
        y: (y as f32 * ih).clamp(0.0, ih - height),
        width,
        height,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Snapshots told apart by their selection alone.
    fn snap(tag: usize) -> Snapshot {
        (Vec::new(), vec![true; tag], None)
    }

    #[test]
    fn history_keeps_the_newest_steps_and_an_edit_drops_redo() {
        let mut history = History::default();
        for tag in 0..UNDO_LIMIT + 3 {
            history.record(snap(tag));
        }
        assert_eq!(history.undo.len(), UNDO_LIMIT);
        assert_eq!(history.undo[0].1, snap(3).1, "the oldest steps go first");

        let (mut faces, mut selected, mut edit) = snap(100);
        assert!(history.step(true, &mut faces, &mut selected, &mut edit));
        assert!(history.can_redo());
        history.record(snap(7));
        assert!(
            !history.can_redo(),
            "a new edit makes the redo steps meaningless"
        );
    }

    #[test]
    fn a_dragged_slider_is_undone_in_one_step_and_another_setting_is_not() {
        let mut history = History::default();
        history.record_run(snap(1), "exposure");
        history.record_run(snap(2), "exposure");
        assert_eq!(history.undo.len(), 1);
        assert_eq!(history.undo[0].1, snap(1).1, "back to before the drag");
        history.record_run(snap(3), "tone.contrast");
        history.record(snap(4));
        history.record_run(snap(5), "tone.contrast");
        assert_eq!(history.undo.len(), 4, "a face edited in between parts them");
    }

    #[test]
    fn undo_then_redo_restores_the_edit_and_an_empty_side_changes_nothing() {
        let mut history = History::default();
        history.record(snap(1));
        let (mut faces, mut selected, mut edit) = snap(2);

        assert!(!history.step(false, &mut faces, &mut selected, &mut edit));
        assert_eq!(selected, snap(2).1, "nothing to redo yet");

        assert!(history.step(true, &mut faces, &mut selected, &mut edit));
        assert_eq!(selected, snap(1).1);
        assert!(!history.can_undo());
        assert!(history.step(false, &mut faces, &mut selected, &mut edit));
        assert_eq!(selected, snap(2).1);
        assert!(history.can_undo() && !history.can_redo());

        history.clear();
        assert!(!history.can_undo() && !history.can_redo());
    }

    #[test]
    fn edited_boxes_stay_inside_the_photo_and_above_the_minimum() {
        let size = (1000, 500);
        let inside = clamped_box(size, 0.1, 0.2, 0.3, 0.4);
        assert_eq!(
            (inside.x, inside.y, inside.width, inside.height),
            (100.0, 100.0, 300.0, 200.0)
        );
        // Dragged past the right and bottom edges: moved back in, size kept.
        let pushed = clamped_box(size, 0.9, 0.9, 0.3, 0.4);
        assert_eq!((pushed.x, pushed.y), (700.0, 300.0));
        // Shrunk to nothing, or dragged off the top-left: the minimum, at the edge.
        let tiny = clamped_box(size, -0.5, -0.5, 0.0, -1.0);
        assert_eq!(
            (tiny.x, tiny.y, tiny.width, tiny.height),
            (0.0, 0.0, MIN_BOX, MIN_BOX)
        );
    }
}
