//! Faces from videos: the frames the user picks become queue entries, each loading its frame
//! again from the video when it is shown or exported.

use super::*;
use fcs_video::Selection;

/// Videos waiting for frame selection and the stop flag shared by active video reader threads.
#[derive(Default)]
pub(super) struct Videos {
    pending: Vec<PathBuf>,
    stop: Arc<AtomicBool>,
}

impl Videos {
    pub(super) fn push(&mut self, videos: Vec<PathBuf>) -> Option<(usize, String)> {
        if videos.is_empty() {
            return None;
        }
        self.pending.extend(videos);
        Some((self.pending.len(), file_name(&self.pending[0])))
    }

    pub(super) fn take_pending(&mut self) -> Vec<PathBuf> {
        std::mem::take(&mut self.pending)
    }

    pub(super) fn clear_pending(&mut self) {
        self.pending.clear();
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

/// The frames a `takeFrames` call asks for, or why its value will not do.
pub(super) fn selection(mode: &str, value: &str) -> Result<Selection, String> {
    let list = || value.split([',', ' ']).filter(|s| !s.is_empty());
    match mode {
        "all" => Ok(Selection::All),
        "every" => {
            let step = fcs_video::parse_time(value).map_err(|e| e.to_string())?;
            if step <= 0.0 {
                return Err("Use a step of more than 0 seconds".into());
            }
            Ok(Selection::Every(step))
        }
        "at" => {
            let times = list()
                .map(|t| fcs_video::parse_time(t).map_err(|e| e.to_string()))
                .collect::<Result<Vec<_>, _>>()?;
            if times.is_empty() {
                return Err("List at least one time, like 1:23.5 or 83.5".into());
            }
            Ok(Selection::Times(times))
        }
        "frames" => {
            let frames = list()
                .map(|n| n.parse().map_err(|_| format!("not a frame number: {n:?}")))
                .collect::<Result<Vec<u64>, _>>()?;
            if frames.is_empty() {
                return Err("List at least one frame number, like 120".into());
            }
            Ok(Selection::Frames(frames))
        }
        _ => Err(format!("unknown frame choice {mode:?}")),
    }
}

impl Studio {
    /// Hold videos from a drop or the open dialog until the user picks frames.
    pub(super) fn queue_videos(&mut self, videos: Vec<PathBuf>) {
        if let Some((count, first)) = self.videos.push(videos) {
            self.videos_waiting(count as i32, first);
        }
    }

    /// Decode `path` on its own thread, finding faces in each frame `selection` picks as it
    /// comes. Detecting there, one frame at a time, keeps decoding from running ahead: only
    /// frames already searched reach the queue, and they arrive in time order.
    pub(super) fn read_video(&mut self, path: PathBuf, selection: Selection) {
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
                for frame in video.frames(selection) {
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
                        pipeline::detect(&engine, &source, false, Turn::default(), &detection)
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
    fn each_mode_reads_its_value() {
        assert_eq!(selection("all", "ignored"), Ok(Selection::All));
        assert_eq!(selection("every", "2.5"), Ok(Selection::Every(2.5)));
        assert_eq!(
            selection("at", "1:23.5, 7"),
            Ok(Selection::Times(vec![83.5, 7.0]))
        );
        assert_eq!(
            selection("frames", "120 3600"),
            Ok(Selection::Frames(vec![120, 3600]))
        );
    }

    #[test]
    fn a_value_that_will_not_do_says_why() {
        for (mode, value) in [
            ("every", "0"),
            ("every", "soon"),
            ("at", ""),
            ("at", "1:xx"),
            ("frames", ""),
            ("frames", "-3"),
            ("sometimes", "1"),
        ] {
            assert!(selection(mode, value).is_err(), "{mode} {value}");
        }
    }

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

        videos.push(vec![PathBuf::from("clip.mp4")]);
        assert_eq!(videos.take_pending(), vec![PathBuf::from("clip.mp4")]);
        assert!(!videos.has_pending());

        let old_stop = videos.stop_token();
        assert!(!old_stop.load(Ordering::Relaxed));
        videos.stop_all();
        assert!(old_stop.load(Ordering::Relaxed));
        assert!(!videos.stop_token().load(Ordering::Relaxed));
    }
}
