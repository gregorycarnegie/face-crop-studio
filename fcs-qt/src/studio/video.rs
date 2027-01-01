//! Faces from videos: the frames the user picks become queue entries, each loading its frame
//! again from the video when it is shown or exported.

use super::*;

/// Videos waiting for frame selection and the stop flag shared by active video reader threads.
#[derive(Default)]
pub(super) struct Videos {
    pending: VecDeque<PathBuf>,
    stop: Arc<AtomicBool>,
    preview: Option<VideoPreview>,
    preview_serial: u64,
}

struct VideoPreview {
    requests: mpsc::SyncSender<f64>,
    token: Arc<()>,
    picture: Option<String>,
}

impl Drop for VideoPreview {
    fn drop(&mut self) {
        if let Some(picture) = self.picture.as_deref() {
            images::remove(picture);
        }
    }
}

impl Videos {
    pub(super) fn push(&mut self, videos: Vec<PathBuf>) -> Option<(usize, String)> {
        if videos.is_empty() {
            return None;
        }
        self.pending.extend(videos);
        Some((self.pending.len(), file_name(&self.pending[0])))
    }

    pub(super) fn take_next(&mut self) -> Option<PathBuf> {
        self.pending.pop_front()
    }

    pub(super) fn clear_pending(&mut self) {
        self.pending.clear();
        self.preview = None;
    }

    pub(super) fn preview_at(&self, time: f64) -> bool {
        time.is_finite()
            && time >= 0.0
            && self
                .preview
                .as_ref()
                .is_some_and(|preview| preview.requests.try_send(time).is_ok())
    }

    pub(super) fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    pub(super) fn stop_token(&self) -> Arc<AtomicBool> {
        self.stop.clone()
    }

    /// Signal every running video reader thread to stop, and issue a fresh flag for future reads.
    pub(super) fn stop_all(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.stop = Arc::new(AtomicBool::new(false));
    }
}

impl Studio {
    /// Hold videos from a drop or the open dialog until the user picks frames.
    pub(super) fn queue_videos(&mut self, videos: Vec<PathBuf>) {
        let showing = self.videos.has_pending();
        if let Some((count, first)) = self.videos.push(videos) {
            if showing {
                // The front video is unchanged: keep its preview and trim, update the count.
                self.videos_waiting(count as i32, first);
            } else {
                self.show_pending_video();
            }
        }
    }

    pub(super) fn show_pending_video(&mut self) {
        self.videos.preview = None;
        let Some(path) = self.videos.pending.front().cloned() else {
            self.videos_waiting(0, String::new());
            return;
        };
        let (requests, seek) = mpsc::sync_channel(1);
        let token = Arc::new(());
        self.videos.preview = Some(VideoPreview {
            requests,
            token: token.clone(),
            picture: None,
        });
        self.videos_waiting(self.videos.pending.len() as i32, file_name(&path));
        let handle = self.get_thread_handle();
        thread::spawn(move || {
            let mut video = match fcs_video::Video::open(&path) {
                Ok(video) => video,
                Err(err) => {
                    handle.invoke_mut(move |studio| {
                        studio.video_preview_ready(&token, 0.0, Err(err.to_string()));
                    });
                    return;
                }
            };
            let duration = video.duration().unwrap_or(0.0);
            let mut position = 0.0;
            loop {
                let frame = video.preview_at(position).map(|frame| {
                    let picture = if frame.image.width() > 640 || frame.image.height() > 360 {
                        DynamicImage::ImageRgba8(frame.image)
                            .thumbnail(640, 360)
                            .into_rgba8()
                    } else {
                        frame.image
                    };
                    (frame.time, picture)
                });
                let request = token.clone();
                handle.invoke_mut(move |studio| {
                    studio.video_preview_ready(
                        &request,
                        duration,
                        frame.map_err(|err| err.to_string()),
                    );
                });
                let Ok(next) = seek.recv() else { break };
                position = next;
            }
        });
    }

    fn video_preview_ready(
        &mut self,
        token: &Arc<()>,
        duration: f64,
        frame: Result<(f64, RgbaImage), String>,
    ) {
        let Some(preview) = self
            .videos
            .preview
            .as_mut()
            .filter(|p| Arc::ptr_eq(&p.token, token))
        else {
            return;
        };
        match frame {
            Ok((time, picture)) => {
                self.videos.preview_serial += 1;
                let key = format!("video-picker/{}", self.videos.preview_serial);
                let url = images::put(&key, Pixels::Rgba(picture));
                if let Some(previous) = preview.picture.replace(key) {
                    images::remove(&previous);
                }
                self.video_preview(time, duration, url, String::new());
            }
            Err(error) => self.video_preview(0.0, duration, String::new(), error),
        }
    }

    /// Decode the chosen range on its own thread, finding faces as each frame arrives.
    pub(super) fn read_video(&mut self, path: PathBuf, start: f64, end: f64, interval: f64) {
        let label = file_name(&path);
        self.note("info", format!("Reading frames from {label}"));
        self.reading += 1;
        self.summary_changed();
        let handle = self.get_thread_handle();
        let slot = self.engine_slot.clone();
        let detection = self.settings.detection.clone();
        let stop = self.videos.stop_token();
        thread::spawn(move || {
            let stem = path.file_stem().unwrap_or_default().to_string_lossy();
            let ext = path.extension().unwrap_or_default().to_string_lossy();
            let mut taken = 0;
            let read = (|| -> Result<(), String> {
                let video = fcs_video::Video::open(&path).map_err(|e| e.to_string())?;
                for frame in video.frames_in_range(start, end, interval) {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let frame = frame.map_err(|e| e.to_string())?;
                    let name = path.with_file_name(format!("{stem}_{}.{ext}", frame.label()));
                    let time = frame.time;
                    let image = Arc::new(DynamicImage::ImageRgba8(frame.image));
                    // Before the models are up, the entry waits like any photo and is
                    // detected (decoded again) once they are.
                    let engine = slot.read().unwrap_or_else(|e| e.into_inner()).clone();
                    let detected = engine.map(|engine| {
                        let source = Source::Memory {
                            name: name.clone(),
                            image,
                        };
                        pipeline::detect(&engine, &source, false, Turn::default(), None, &detection)
                            .map_err(|err| format!("{err:#}"))
                    });
                    let (video, stop) = (path.clone(), stop.clone());
                    handle.invoke_mut(move |studio| {
                        studio.add_frame(&stop, video, time, name, detected);
                    });
                    taken += 1;
                }
                Ok(())
            })();
            handle.invoke_mut(move |studio| studio.video_read(&stop, label, taken, read));
        });
    }

    fn add_frame(
        &mut self,
        stop: &AtomicBool,
        video: PathBuf,
        time: f64,
        name: PathBuf,
        detected: Option<Result<Detected, String>>,
    ) {
        // Sent before the queue was cleared.
        if stop.load(Ordering::Relaxed) {
            return;
        }
        let entry = Entry {
            uid: self.next_uid,
            source: Source::Frame { video, time, name },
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
        let uid = entry.uid;
        if detected.is_none() {
            self.send_detection(&entry);
        }
        self.entries.push(entry);
        self.pending += 1;
        if self.current < 0 {
            self.current = 0;
            self.publish_image();
        }
        if self.queue_published.elapsed() >= QUEUE_BATCH {
            self.publish_queue();
        }
        if let Some(result) = detected {
            // Publishes the row itself once the queue QML holds has it.
            self.detected(uid, result);
        }
    }

    fn video_read(
        &mut self,
        stop: &AtomicBool,
        label: String,
        taken: usize,
        read: Result<(), String>,
    ) {
        self.reading -= 1;
        self.summary_changed();
        if stop.load(Ordering::Relaxed) {
            return;
        }
        match read {
            Ok(()) if taken == 0 => self.note("warn", format!("{label}: no frames there")),
            Ok(()) => self.note("ok", format!("{label}: took {}", frames(taken))),
            Err(err) => {
                warn!("{label}: {err}");
                self.note("error", format!("{label}: {err} (after {})", frames(taken)));
            }
        }
        if self.mapping.is_some() {
            self.apply_mapping();
        }
        self.publish_queue();
    }
}

fn frames(n: usize) -> String {
    if n == 1 {
        "1 frame".into()
    } else {
        format!("{n} frames")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn videos_tracks_pending_files_and_replaces_the_stop_flag() {
        let mut videos = Videos::default();
        assert!(!videos.has_pending());
        assert_eq!(videos.push(Vec::new()), None);
        assert_eq!(
            videos.push(vec![PathBuf::from("a/first.mp4"), PathBuf::from("b.mkv")]),
            Some((2, "first.mp4".into()))
        );
        assert!(videos.has_pending());
        videos.clear_pending();
        assert!(!videos.has_pending());

        videos.push(vec![PathBuf::from("clip.mp4"), PathBuf::from("second.mkv")]);
        assert_eq!(videos.take_next(), Some(PathBuf::from("clip.mp4")));
        assert_eq!(videos.take_next(), Some(PathBuf::from("second.mkv")));
        assert!(!videos.has_pending());

        let old_stop = videos.stop_token();
        assert!(!old_stop.load(Ordering::Relaxed));
        videos.stop_all();
        assert!(old_stop.load(Ordering::Relaxed));
        assert!(!videos.stop_token().load(Ordering::Relaxed));
    }
}
