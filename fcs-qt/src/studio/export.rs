//! Exporting crops and writing the report.

use super::*;
use std::collections::{BTreeMap, HashSet};

/// An export and what it has saved so far, so that one stopped early can go on with the rest.
#[derive(Default)]
pub(super) struct ExportRun {
    pub(super) folder_url: String,
    /// The report to write into the folder: "none", "csv" or "json".
    pub(super) report: String,
    /// Kept for the whole run: with new claims, a resumed photo could replace the crop of an
    /// earlier one with the same name.
    pub(super) claims: OutputClaims,
    /// One row for each finished photo, in queue order.
    pub(super) rows: Vec<ReportRow>,
    pub(super) totals: PhotoExport,
}

impl ExportRun {
    /// How many faces are finished, whether or not they were saved.
    pub(super) fn done(&self) -> usize {
        self.totals.exported + self.totals.skipped + self.totals.failed
    }

    /// The `jobs` whose photos are not finished yet.
    pub(super) fn left(&self, jobs: Vec<ExportJob>) -> Vec<ExportJob> {
        let done: HashSet<u64> = self.rows.iter().map(|row| row.uid).collect();
        jobs.into_iter()
            .filter(|job| !done.contains(&job.uid))
            .collect()
    }

    /// Add what became of `jobs`; returns how many faces a stop left unfinished.
    pub(super) fn add(
        &mut self,
        jobs: &[ExportJob],
        outcomes: Vec<Option<ExportOutcome>>,
    ) -> usize {
        let mut left = 0;
        for (job, outcome) in jobs.iter().zip(outcomes) {
            let Some((result, error)) = outcome else {
                left += job.faces.len();
                continue;
            };
            self.rows.push(ReportRow {
                uid: job.uid,
                image: job.source.name().display().to_string(),
                outcome: if result.failed > 0 {
                    "failed"
                } else {
                    "succeeded"
                },
                faces_detected: job.detected,
                faces_exported: result.exported,
                error: error.or_else(|| {
                    (result.failed > 0).then(|| format!("{} faces failed to save", result.failed))
                }),
            });
            self.totals.exported += result.exported;
            self.totals.skipped += result.skipped;
            self.totals.failed += result.failed;
        }
        // Photos get their uids in queue order.
        self.rows.sort_by_key(|row| row.uid);
        left
    }
}

/// What one photo's export did, and why it failed if it could not be read.
pub(super) type ExportOutcome = (PhotoExport, Option<String>);

/// Execute `jobs` across up to `workers` worker threads, returning one [`ExportOutcome`] per job
/// in the exact order of `jobs`.
///
/// Once `stop` is set no further photo is started, and those not started get `None`. Photos
/// under way are finished, so no crop is left out of a photo that counts as done.
///
/// Ordinary files and in-memory images are claimed directly via `fcs_utils::claim::claim`.
/// Video frames (`Source::Frame`) are grouped by video file, sorted in timestamp order, and
/// decoded sequentially through a single open [`fcs_video::Video`] at a time into a bounded
/// channel — avoiding `O(N * GOP)` redundant seeks/decodes and `workers * cores` FFmpeg decoder
/// thread contention.
#[allow(clippy::too_many_arguments)] // each is a separate input; a struct for one caller adds nothing
pub(super) fn run_export_batch(
    engine: &Engine,
    jobs: &[ExportJob],
    settings: &AppSettings,
    current: Option<&(u64, Arc<DynamicImage>)>,
    out_dir: &Path,
    claims: &OutputClaims,
    stop: &AtomicBool,
    on_progress: impl Fn(usize) + Send + Sync,
) -> Vec<Option<ExportOutcome>> {
    if jobs.is_empty() {
        return Vec::new();
    }
    let workers = settings.resolved_batch_parallelism();

    let mut direct_indices = Vec::new();
    let mut video_groups: BTreeMap<PathBuf, Vec<(f64, usize)>> = BTreeMap::new();
    for (idx, job) in jobs.iter().enumerate() {
        let is_cached_current = current.is_some_and(|(uid, _)| *uid == job.uid);
        match (&job.source, is_cached_current) {
            (Source::Frame { video, time, .. }, false) => {
                video_groups
                    .entry(video.clone())
                    .or_default()
                    .push((*time, idx));
            }
            _ => direct_indices.push(idx),
        }
    }

    let load_direct = |job: &ExportJob| -> Result<Arc<DynamicImage>, String> {
        if let Some((uid, image)) = current
            && *uid == job.uid
        {
            return Ok(image.clone());
        }
        if let Source::Memory { image, .. } = &job.source
            && job.turn == Turn::default()
        {
            return Ok(image.clone());
        }
        pipeline::load(
            &job.source,
            settings.crop.auto_orient_exif,
            job.turn,
            &job.edit,
        )
        .map(Arc::new)
        .map_err(|err| format!("{err:#}"))
    };

    let finish_loaded =
        |job: &ExportJob, loaded: Result<Arc<DynamicImage>, String>| -> ExportOutcome {
            match loaded {
                Ok(image) => (
                    pipeline::export_photo(
                        engine,
                        &image,
                        &job.source,
                        &job.faces,
                        job.mapped.as_deref(),
                        settings,
                        out_dir,
                        claims,
                    ),
                    None,
                ),
                Err(err) => {
                    warn!("{err}");
                    let failed = PhotoExport {
                        failed: job.faces.len(),
                        ..PhotoExport::default()
                    };
                    (failed, Some(err))
                }
            }
        };

    let worker_count = workers.max(1).min(jobs.len());
    let next_direct = AtomicUsize::new(0);
    let done_faces = AtomicUsize::new(0);
    let results: Vec<Mutex<Option<ExportOutcome>>> =
        jobs.iter().map(|_| Mutex::new(None)).collect();

    type DecodedFrameJob = (usize, Result<Arc<DynamicImage>, String>);
    let (tx, rx) = mpsc::sync_channel::<DecodedFrameJob>(worker_count * 2);
    let rx = Arc::new(Mutex::new(rx));

    let record_outcome = |idx: usize, outcome: ExportOutcome| {
        let face_count = jobs[idx].faces.len();
        *results[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(outcome);
        let finished = done_faces.fetch_add(face_count, Ordering::Relaxed) + face_count;
        on_progress(finished);
    };

    let worker = |rx: Arc<Mutex<mpsc::Receiver<DecodedFrameJob>>>| {
        // First, drain every non-video job via the lock-free claim counter.
        while !stop.load(Ordering::Relaxed) {
            let ticket = next_direct.fetch_add(1, Ordering::Relaxed);
            let Some(slot) = fcs_utils::claim::claim(ticket, direct_indices.len()) else {
                break;
            };
            let idx = direct_indices[slot];
            let job = &jobs[idx];
            record_outcome(idx, finish_loaded(job, load_direct(job)));
        }
        // Next, finish video frames streamed by the single-pass decoder below.
        while !stop.load(Ordering::Relaxed) {
            let next_frame = rx.lock().unwrap_or_else(|e| e.into_inner()).recv();
            let Ok((idx, loaded)) = next_frame else {
                break;
            };
            if stop.load(Ordering::Relaxed) {
                break;
            }
            record_outcome(idx, finish_loaded(&jobs[idx], loaded));
        }
    };

    thread::scope(|scope| {
        let mut workers = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            let rx = rx.clone();
            let worker = &worker;
            workers.push(scope.spawn(move || worker(rx)));
        }
        // Disconnect the sender if every worker unwinds while the channel is full.
        drop(rx);

        'videos: for (video_path, mut frame_jobs) in video_groups {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            frame_jobs.sort_by(|a, b| a.0.total_cmp(&b.0));
            match fcs_video::Video::open(&video_path) {
                Ok(mut video) => {
                    for (time, idx) in frame_jobs {
                        if stop.load(Ordering::Relaxed) {
                            break 'videos;
                        }
                        let job = &jobs[idx];
                        let loaded = video
                            .frame_at_timestamp(time)
                            .map(|frame| {
                                let img = DynamicImage::ImageRgba8(frame.image);
                                Arc::new(pipeline::apply_turn(img, job.turn))
                            })
                            .map_err(|err| {
                                format!("failed to load {}: {err}", job.source.name().display())
                            });
                        if tx.send((idx, loaded)).is_err() {
                            break 'videos;
                        }
                    }
                }
                Err(err) => {
                    for (_, idx) in frame_jobs {
                        let message = format!(
                            "failed to load {}: {err}",
                            jobs[idx].source.name().display()
                        );
                        if tx.send((idx, Err(message))).is_err() {
                            break 'videos;
                        }
                    }
                }
            }
        }
        drop(tx);
        for worker in workers {
            if worker.join().is_err() {
                warn!("an export worker stopped unexpectedly");
            }
        }
    });

    let stopped = stop.load(Ordering::Relaxed);
    results
        .into_iter()
        .zip(jobs)
        .map(|(slot, job)| {
            slot.into_inner()
                .unwrap_or_else(|e| e.into_inner())
                .or_else(|| {
                    (!stopped).then(|| {
                        finish_loaded(
                            job,
                            Err("Export worker stopped before finishing this photo".into()),
                        )
                    })
                })
        })
        .collect()
}

impl Studio {
    /// Every finished photo with a selected face, and those faces.
    pub(super) fn export_jobs(&self) -> Vec<ExportJob> {
        self.entries
            .iter()
            .filter(|e| matches!(e.status, Status::Done))
            .map(|e| ExportJob {
                uid: e.uid,
                source: e.source.clone(),
                turn: e.turn,
                edit: e.edit.clone().flatten(),
                detected: e.faces.len(),
                mapped: e.mapped.clone(),
                faces: e
                    .faces
                    .iter()
                    .zip(&e.selected)
                    .enumerate()
                    .filter(|(_, (_, on))| **on)
                    .map(|(i, (face, _))| (i, face.clone()))
                    .collect(),
            })
            .filter(|job| !job.faces.is_empty())
            .collect()
    }

    /// Log and toast the outcome of saving `what` to `path`.
    pub(super) fn saved(&mut self, written: anyhow::Result<()>, what: &str, path: &Path) {
        match written {
            Ok(()) => {
                self.note("ok", format!("{what} saved as {}", path.display()));
                self.toast(format!("{what} saved"), String::new());
            }
            Err(err) => {
                let message = format!("Couldn't save the {}: {err:#}", what.to_lowercase());
                self.note("error", message.clone());
                self.toast(message, String::new());
            }
        }
    }

    /// Export what is left of `run`, which is everything for a new one.
    pub(super) fn run_export(&mut self, engine: Arc<Engine>, mut run: ExportRun) {
        let jobs = run.left(self.export_jobs());
        let left: usize = jobs.iter().map(|job| job.faces.len()).sum();
        let done = run.done();
        let total = done + left;
        self.exporting = true;
        self.export_stopping = false;
        self.can_resume = false;
        self.export_progress = done as f64 / total.max(1) as f64;
        self.export_changed();
        self.note(
            "info",
            format!("Exporting {} from {}", faces(left), photos(jobs.len())),
        );

        let stop = Arc::new(AtomicBool::new(false));
        self.export_stop = stop.clone();
        let settings = self.settings.clone();
        let current = self.image.clone();
        let handle = self.get_thread_handle();
        thread::spawn(move || {
            let out_dir = pipeline::url_to_path(&run.folder_url);
            let outcomes = run_export_batch(
                &engine,
                &jobs,
                &settings,
                current.as_ref(),
                &out_dir,
                &run.claims,
                &stop,
                |finished| {
                    let progress = (done + finished) as f64 / total as f64;
                    handle.invoke_mut(move |studio| {
                        if progress > studio.export_progress {
                            studio.export_progress = progress;
                            studio.export_changed();
                        }
                    });
                },
            );
            let left = run.add(&jobs, outcomes);
            // Written after a stop as well; the same claim lets the rest of the run replace it.
            let report = write_report(&run.rows, &run.report, &out_dir, &run.claims);
            handle.invoke_mut(move |studio| studio.export_finished(run, left, report));
        });
    }

    fn export_finished(&mut self, run: ExportRun, left: usize, report: Option<String>) {
        self.exporting = false;
        self.export_stopping = false;
        self.can_resume = left > 0 && !self.entries.is_empty();
        self.has_report = !run.rows.is_empty();
        self.export_changed();
        let totals = &run.totals;
        let mut message = format!("Exported {}", faces(totals.exported));
        if left > 0 {
            message = format!("Export stopped. {message}, {left} left");
        }
        if totals.skipped > 0 {
            message += &format!(", {} left out by the quality rules", totals.skipped);
        }
        if totals.failed > 0 {
            message += &format!(", {} failed (see Activity)", totals.failed);
        }
        let kind = if totals.failed > 0 { "error" } else { "ok" };
        self.note(kind, message.clone());
        if let Some(report) = report {
            self.note("info", report);
        }
        self.toast(message, run.folder_url.clone());
        self.last_export = run;
    }
}

/// The report as "csv" or "json" (with success/failure totals); None for any other format.
pub(super) fn encode_report(rows: &[ReportRow], format: &str) -> Option<anyhow::Result<Vec<u8>>> {
    Some(match format {
        "csv" => (|| {
            let mut writer = csv::Writer::from_writer(Vec::new());
            for row in rows {
                writer.serialize(row)?;
            }
            Ok(writer.into_inner().map_err(|e| e.into_error())?)
        })(),
        "json" => {
            let count = |outcome| rows.iter().filter(|r| r.outcome == outcome).count();
            let json = json!({
                "succeeded": count("succeeded"),
                "failed": count("failed"),
                "images": rows,
            });
            serde_json::to_vec_pretty(&json).map_err(Into::into)
        }
        _ => return None,
    })
}

/// Write the export report into `out_dir`; returns a line for the activity log.
pub(super) fn write_report(
    rows: &[ReportRow],
    format: &str,
    out_dir: &Path,
    claims: &OutputClaims,
) -> Option<String> {
    let bytes = encode_report(rows, format)?;
    let name = format!("face-crop-report.{format}");
    let path = claims.claim(out_dir.join(&name), Path::new(&name));
    let written = bytes.and_then(|bytes| fcs_utils::write_atomically(&path, &bytes));
    Some(match written {
        Ok(()) => format!("Report saved as {}", path.display()),
        Err(err) => format!("Couldn't save the report: {err:#}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_carry_fcs_guis_columns_in_csv_and_json() {
        let out = std::env::temp_dir().join(format!("fcs-qt-report-{}", std::process::id()));
        fs::create_dir_all(&out).unwrap();
        let rows = [
            ReportRow {
                uid: 1,
                image: "a.jpg".into(),
                outcome: "succeeded",
                faces_detected: 2,
                faces_exported: 1,
                error: None,
            },
            ReportRow {
                uid: 2,
                image: "b.jpg".into(),
                outcome: "failed",
                faces_detected: 1,
                faces_exported: 0,
                error: Some("unreadable".into()),
            },
        ];
        let claims = OutputClaims::new(OverwritePolicy::Overwrite);
        assert!(write_report(&rows, "none", &out, &claims).is_none());
        write_report(&rows, "csv", &out, &claims).unwrap();
        write_report(&rows, "json", &out, &claims).unwrap();
        let csv = fs::read_to_string(out.join("face-crop-report.csv")).unwrap();
        assert_eq!(
            csv.lines().collect::<Vec<_>>(),
            [
                "image,outcome,faces_detected,faces_exported,error",
                "a.jpg,succeeded,2,1,",
                "b.jpg,failed,1,0,unreadable"
            ]
        );
        let json: Value =
            serde_json::from_str(&fs::read_to_string(out.join("face-crop-report.json")).unwrap())
                .unwrap();
        assert_eq!(
            (json["succeeded"].as_u64(), json["failed"].as_u64()),
            (Some(1), Some(1))
        );
        assert_eq!(json["images"][1]["error"], "unreadable");
        let _ = fs::remove_dir_all(&out);
    }

    fn export_test_engine() -> (AppSettings, Engine) {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let mut settings = AppSettings {
            model_path: Some(
                root.join("models/scrfd80k_500m_640.onnx")
                    .display()
                    .to_string(),
            ),
            ..AppSettings::default()
        };
        settings.gpu.enabled = false;
        let engine = Engine::load(&settings).expect("engine");
        (settings, engine)
    }

    /// Six grey frames of 32x32 at 10 a second, each lighter than the last.
    fn write_clip(path: &Path) {
        let mut y4m = b"YUV4MPEG2 W32 H32 F10:1 Ip A1:1 C444\n".to_vec();
        for n in 0..6u8 {
            y4m.extend_from_slice(b"FRAME\n");
            y4m.extend(vec![20 + n * 30; 32 * 32]);
            y4m.extend(vec![128; 32 * 32 * 2]);
        }
        fs::write(path, y4m).unwrap();
    }

    #[test]
    fn a_stopped_export_resumes_to_the_same_files_as_one_go() {
        let (mut settings, engine) = export_test_engine();
        // One worker, so that which of two photos with one name gets the plain one is fixed.
        settings.batch_parallelism = Some(1);
        let dir = std::env::temp_dir().join(format!("fcs-qt-resume-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        for sub in ["a", "b"] {
            fs::create_dir_all(dir.join(sub)).unwrap();
        }
        let grey = |level| image::GrayImage::from_pixel(32, 32, image::Luma([level]));
        grey(60).save(dir.join("a/same.png")).unwrap();
        grey(200).save(dir.join("b/same.png")).unwrap();
        fs::write(dir.join("damaged.png"), b"not a picture").unwrap();
        write_clip(&dir.join("clip.y4m"));
        let frame = |time, name: &str| Source::Frame {
            video: dir.join("clip.y4m"),
            time,
            name: dir.join(name),
        };
        let sources = [
            Source::File(dir.join("a/same.png")),
            frame(0.4, "clip_f04.y4m"),
            Source::File(dir.join("damaged.png")),
            frame(0.1, "clip_f01.y4m"),
            Source::File(dir.join("b/same.png")),
        ];
        let face = Face::manual(BoundingBox {
            x: 4.0,
            y: 4.0,
            width: 24.0,
            height: 24.0,
        });
        let jobs = || -> Vec<ExportJob> {
            sources
                .iter()
                .zip(1..)
                .map(|(source, uid)| ExportJob {
                    uid,
                    source: source.clone(),
                    turn: Turn::default(),
                    edit: None,
                    detected: 1,
                    faces: vec![(0, face.clone())],
                    mapped: None,
                })
                .collect()
        };
        // Runs until nothing is left, stopping after each photo if asked. Returns how many goes
        // that took and every file written.
        let export = |name: &str, stopping: bool| {
            let out = dir.join(name);
            fs::create_dir_all(&out).unwrap();
            // Left by an earlier export, and to be replaced.
            fs::write(out.join("same_face_01.png"), b"old").unwrap();
            let mut run = ExportRun {
                claims: OutputClaims::new(OverwritePolicy::Overwrite),
                ..ExportRun::default()
            };
            let mut goes = 0;
            loop {
                goes += 1;
                assert!(goes < 10, "no progress");
                let jobs = run.left(jobs());
                let stop = AtomicBool::new(false);
                let outcomes = run_export_batch(
                    &engine,
                    &jobs,
                    &settings,
                    None,
                    &out,
                    &run.claims,
                    &stop,
                    |_| stop.store(stopping, Ordering::Relaxed),
                );
                let left = run.add(&jobs, outcomes);
                write_report(&run.rows, "csv", &out, &run.claims).unwrap();
                assert_eq!(run.done() + left, 5);
                if left == 0 {
                    break;
                }
            }
            assert_eq!((run.totals.exported, run.totals.failed), (4, 1));
            let files: BTreeMap<_, _> = fs::read_dir(&out)
                .unwrap()
                .map(|file| file.unwrap())
                .map(|file| (file.file_name(), fs::read(file.path()).unwrap()))
                .collect();
            (goes, files)
        };
        let (goes, whole) = export("whole", false);
        assert_eq!((goes, whole.len()), (1, 5), "{:?}", whole.keys());
        let (goes, resumed) = export("resumed", true);
        assert_eq!(goes, 5);
        assert!(whole == resumed, "{:?}", resumed.keys());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn batch_export_streams_multiple_video_frames_in_report_order() {
        let (mut settings, engine) = export_test_engine();

        let dir = std::env::temp_dir().join(format!("fcs-qt-video-export-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let clip_path = dir.join("clip.y4m");
        write_clip(&clip_path);

        let manual = Face::manual(BoundingBox {
            x: 4.0,
            y: 4.0,
            width: 24.0,
            height: 24.0,
        });
        // Out-of-order timestamps plus a missing video, ensuring report indices stay aligned.
        let jobs = vec![
            ExportJob {
                uid: 10,
                source: Source::Frame {
                    video: clip_path.clone(),
                    time: 0.4,
                    name: dir.join("clip_f04.y4m"),
                },
                turn: Turn::default(),
                edit: None,
                detected: 1,
                faces: vec![(0, manual.clone())],
                mapped: None,
            },
            ExportJob {
                uid: 11,
                source: Source::Frame {
                    video: dir.join("missing.y4m"),
                    time: 0.0,
                    name: dir.join("missing_f00.y4m"),
                },
                turn: Turn::default(),
                edit: None,
                detected: 1,
                faces: vec![(0, manual.clone())],
                mapped: None,
            },
            ExportJob {
                uid: 12,
                source: Source::Frame {
                    video: clip_path.clone(),
                    time: 0.1,
                    name: dir.join("clip_f01.y4m"),
                },
                turn: Turn::default(),
                edit: None,
                detected: 1,
                faces: vec![(0, manual)],
                mapped: None,
            },
        ];

        let out_dir = dir.join("out");
        fs::create_dir_all(&out_dir).unwrap();
        let claims = OutputClaims::new(OverwritePolicy::KeepBoth);
        let progress = AtomicUsize::new(0);
        settings.batch_parallelism = Some(2);
        let go = AtomicBool::new(false);
        let outcomes: Vec<_> = run_export_batch(
            &engine,
            &jobs,
            &settings,
            None,
            &out_dir,
            &claims,
            &go,
            |done| {
                progress.fetch_max(done, Ordering::Relaxed);
            },
        )
        .into_iter()
        .flatten()
        .collect();
        assert_eq!(progress.load(Ordering::Relaxed), 3);
        assert_eq!(outcomes.len(), 3);
        assert_eq!((outcomes[0].0.exported, outcomes[0].1.is_none()), (1, true));
        assert_eq!((outcomes[1].0.failed, outcomes[1].1.is_some()), (1, true));
        assert_eq!((outcomes[2].0.exported, outcomes[2].1.is_none()), (1, true));
        assert!(out_dir.join("clip_f04_face_01.png").is_file());
        assert!(out_dir.join("clip_f01_face_01.png").is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_edited_raw_photo_exports_as_edited() {
        let (settings, engine) = export_test_engine();
        let dir = std::env::temp_dir().join(format!("fcs-qt-edit-export-{}", std::process::id()));
        let raw = Path::new(env!("CARGO_MANIFEST_DIR")).join("../fixtures/raw/linear.dng");
        let brightness = |name: &str, exposure: Option<f32>| {
            let job = ExportJob {
                uid: 1,
                source: Source::File(raw.clone()),
                turn: Turn::default(),
                edit: exposure.map(|stops| {
                    let mut edit = fcs_utils::raw_edit::unedited();
                    edit.exposure = stops;
                    edit
                }),
                detected: 1,
                faces: vec![(
                    0,
                    Face::manual(BoundingBox {
                        x: 8.0,
                        y: 8.0,
                        width: 24.0,
                        height: 24.0,
                    }),
                )],
                mapped: None,
            };
            let out = dir.join(name);
            fs::create_dir_all(&out).unwrap();
            let claims = OutputClaims::new(OverwritePolicy::KeepBoth);
            let go = AtomicBool::new(false);
            let done =
                run_export_batch(&engine, &[job], &settings, None, &out, &claims, &go, |_| {});
            let (result, error) = done[0].as_ref().unwrap();
            assert_eq!(result.exported, 1, "{error:?}");
            let crop = image::open(out.join("linear_face_01.png")).unwrap();
            crop.to_rgb8().iter().map(|&v| u64::from(v)).sum::<u64>()
        };
        assert!(brightness("lighter", Some(1.0)) > brightness("plain", None));
        let _ = fs::remove_dir_all(&dir);
    }

    /// The name lands on the face in the crop, and only with the setting on.
    #[test]
    fn a_named_face_is_named_in_its_crop_when_asked() {
        use fcs_utils::face_names::{Turned, face_names};
        let (mut settings, engine) = export_test_engine();
        settings.crop.positioning_mode = fcs_base::PositioningMode::RuleOfThirds;
        settings.crop.face_height_pct = 50.0;
        let dir = std::env::temp_dir().join(format!("fcs-qt-named-{}", std::process::id()));
        let image = Arc::new(DynamicImage::new_rgb8(400, 300));
        let mut face = Face::manual(BoundingBox {
            x: 150.0,
            y: 100.0,
            width: 60.0,
            height: 80.0,
        });
        face.name = Some("Ann".into());
        let mut name_at = |asked: bool, y: f32| {
            settings.crop.metadata.include_face_names = asked;
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            let claims = OutputClaims::new(OverwritePolicy::Overwrite);
            let source = Source::Memory {
                name: "shot.png".into(),
                image: image.clone(),
            };
            let faces = [(0, face.clone())];
            let done = pipeline::export_photo(
                &engine, &image, &source, &faces, None, &settings, &dir, &claims,
            );
            assert_eq!(done.exported, 1);
            // Half the crop's 400 pixels high, in the middle and two thirds of the way down.
            let there = BoundingBox {
                x: 125.0,
                y: y - 100.0,
                width: 150.0,
                height: 200.0,
            };
            let turned = Turned {
                upright: true,
                ..Turned::default()
            };
            let crop = dir.join("shot_face_01.png");
            face_names(&crop, (400, 400), turned, &[there]).remove(0)
        };
        assert_eq!(name_at(true, 800.0 / 3.0).as_deref(), Some("Ann"));
        assert_eq!(name_at(true, 100.0), None, "no face there");
        assert_eq!(name_at(false, 800.0 / 3.0), None);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_panicking_worker_disconnects_the_producer_and_reports_unfinished_jobs() {
        let (mut settings, engine) = export_test_engine();
        settings.batch_parallelism = Some(1);
        let out_dir = std::env::temp_dir();
        let missing = out_dir.join(format!("missing-export-{}.mp4", std::process::id()));
        let face = Face::manual(BoundingBox {
            x: 0.0,
            y: 0.0,
            width: 12.0,
            height: 12.0,
        });
        let jobs: Vec<_> = (0..6)
            .map(|uid| ExportJob {
                uid,
                source: Source::Frame {
                    video: missing.clone(),
                    time: uid as f64,
                    name: PathBuf::from(format!("frame-{uid}.mp4")),
                },
                turn: Turn::default(),
                edit: None,
                detected: 1,
                faces: vec![(0, face.clone())],
                mapped: None,
            })
            .collect();
        let (finished, outcome) = mpsc::channel();
        let export = thread::spawn(move || {
            let claims = OutputClaims::new(OverwritePolicy::KeepBoth);
            let go = AtomicBool::new(false);
            let results = run_export_batch(
                &engine,
                &jobs,
                &settings,
                None,
                &out_dir,
                &claims,
                &go,
                |_| panic!("interrupt the only export worker"),
            );
            finished
                .send(results.into_iter().flatten().collect::<Vec<_>>())
                .unwrap();
        });
        let results = outcome
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("the producer should stop waiting for a worker that exited");
        export.join().unwrap();
        assert_eq!(results.len(), 6);
        assert!(results.iter().all(|(result, _)| result.failed == 1));
        assert_eq!(
            results[1].1.as_deref(),
            Some("Export worker stopped before finishing this photo")
        );
    }
}
