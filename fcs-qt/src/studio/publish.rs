//! What QML shows of the queue: rows, the summary and the activity log.

use super::*;

impl Studio {
    /// Add a line to the activity log: `kind` is "info", "ok", "warn" or "error".
    pub(super) fn note(&mut self, kind: &str, text: String) {
        let secs = self.started.elapsed().as_secs();
        self.log.push(json!({
            "time": format!("{:02}:{:02}", secs / 60, secs % 60),
            "kind": kind,
            "text": text,
        }));
        if self.log.len() > LOG_LIMIT {
            self.log.remove(0);
        }
        self.log_changed();
    }

    /// Send the whole queue: for changes to which photos it holds, or to every row at once.
    /// One photo changing goes through `publish_row` instead. QML takes time in proportion to
    /// the queue's length to take in a whole one, so sending it per detection made a batch
    /// quadratic: 1,000 photos hung the window for over a quarter of an hour.
    pub(super) fn publish_queue(&mut self) {
        self.queue_published = Instant::now();
        self.queue = self.entries.iter().map(queue_row).collect();
        self.queue_changed();
        self.publish_summary();
    }

    /// Send photo `position`'s row alone.
    pub(super) fn publish_row(&mut self, position: usize) {
        if self.queue.len() != self.entries.len() {
            // Video frames join the queue QML holds in batches; the next one carries this row.
            if self.queue.len() < self.entries.len() && self.queue_published.elapsed() < QUEUE_BATCH
            {
                return;
            }
            return self.publish_queue();
        }
        let Some(entry) = self.entries.get(position) else {
            return;
        };
        let row = queue_row(entry);
        self.queue[position] = row.clone();
        self.queue_row_changed(position as i32, row);
        self.publish_summary();
    }

    /// Tell QML photo `position` left the queue.
    pub(super) fn publish_removed(&mut self, position: usize) {
        if self.queue.len() != self.entries.len() + 1 {
            return self.publish_queue();
        }
        self.queue.remove(position);
        self.queue_row_removed(position as i32);
        self.publish_summary();
    }

    /// What QML shows from the queue outside the list itself, so nothing else reads it whole.
    pub(super) fn publish_summary(&mut self) {
        let selected = |e: &Entry| e.selected.iter().filter(|s| **s).count() as i32;
        self.selected_total = self.entries.iter().map(selected).sum();
        self.selected_photos = self.entries.iter().filter(|e| selected(e) > 0).count() as i32;
        self.current_row = usize::try_from(self.current)
            .ok()
            .and_then(|i| self.queue.get(i))
            .cloned()
            .unwrap_or(Value::Null);
        self.summary_changed();
    }
}

/// A photo's row in the sidebar list.
fn queue_row(e: &Entry) -> Value {
    let (status, error) = match &e.status {
        Status::Queued => ("queued", ""),
        Status::Done => ("done", ""),
        Status::Failed(err) => ("failed", err.as_str()),
    };
    json!({
        "name": row_name(&e.source),
        "thumb": if matches!(e.status, Status::Done) { images::url(&thumb_key(e.uid, e.rev)) } else { String::new() },
        "status": status,
        "error": error,
        "faces": e.faces.len(),
        "selected": e.selected.iter().filter(|s| **s).count(),
        "mapped": e.mapped.clone().unwrap_or_default(),
    })
}

/// A video frame's stand-in name (`clip_t00-01-23.500_f002505.mp4`) puts the time mid-string,
/// where the list's middle elision hid it; the row shows `clip.mp4 · 1:23.500` instead.
fn row_name(source: &Source) -> String {
    match source {
        Source::Frame { video, time, .. } => format!("{} · {}", file_name(video), clock(*time)),
        other => file_name(other.name()),
    }
}

/// `m:ss.mmm`, as the video dialog's `clock()` shows it.
fn clock(seconds: f64) -> String {
    let ms = (seconds.max(0.0) * 1000.0).round() as u64;
    format!("{}:{:02}.{:03}", ms / 60_000, ms / 1000 % 60, ms % 1000)
}

pub(super) fn thumb_key(uid: u64, rev: u32) -> String {
    format!("thumb/{uid}.{rev}")
}

pub(super) fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

pub(super) fn faces(n: usize) -> String {
    if n == 1 {
        "1 face".into()
    } else {
        format!("{n} faces")
    }
}

pub(super) fn photos(n: usize) -> String {
    if n == 1 {
        "1 photo".into()
    } else {
        format!("{n} photos")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_video_frame_row_names_its_video_and_time_and_a_photo_its_file() {
        let frame = |time| Source::Frame {
            video: PathBuf::from("dir/clip.mp4"),
            time,
            name: PathBuf::from("dir/clip_t00-01-23.500_f002505.mp4"),
        };
        assert_eq!(row_name(&frame(83.5)), "clip.mp4 · 1:23.500");
        assert_eq!(row_name(&frame(3723.0004)), "clip.mp4 · 62:03.000");
        assert_eq!(row_name(&frame(-1.0)), "clip.mp4 · 0:00.000");
        assert_eq!(row_name(&Source::File(PathBuf::from("dir/a.jpg"))), "a.jpg");
    }
}
