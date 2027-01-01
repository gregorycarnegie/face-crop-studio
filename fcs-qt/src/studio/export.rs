//! Exporting crops and writing the report.

use super::*;
use std::collections::BTreeMap;

/// What one photo's export did, and why it failed if it could not be read.
pub(super) type ExportOutcome = (PhotoExport, Option<String>);

/// Execute `jobs` across up to `workers` worker threads, returning one [`ExportOutcome`] per job
/// in the exact order of `jobs`.
///
/// Ordinary files and in-memory images are claimed directly via `fcs_utils::claim::claim`.
/// Video frames (`Source::Frame`) are grouped by video file, sorted in timestamp order, and
/// decoded sequentially through a single open [`fcs_video::Video`] at a time into a bounded
/// channel — avoiding `O(N * GOP)` redundant seeks/decodes and `workers * cores` FFmpeg decoder
/// thread contention.
pub(super) fn run_export_batch(
    engine: &Engine,
    jobs: &[ExportJob],
    settings: &AppSettings,
    current: Option<&(u64, Arc<DynamicImage>)>,
    out_dir: &Path,
    claims: &OutputClaims,
    on_progress: impl Fn(usize) + Send + Sync,
) -> Vec<ExportOutcome> {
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
        loop {
            let ticket = next_direct.fetch_add(1, Ordering::Relaxed);
            let Some(slot) = fcs_utils::claim::claim(ticket, direct_indices.len()) else {
                break;
            };
            let idx = direct_indices[slot];
            let job = &jobs[idx];
            record_outcome(idx, finish_loaded(job, load_direct(job)));
        }
        // Next, finish video frames streamed by the single-pass decoder below.
        loop {
            let next_frame = rx.lock().unwrap_or_else(|e| e.into_inner()).recv();
            let Ok((idx, loaded)) = next_frame else {
                break;
            };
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
            frame_jobs.sort_by(|a, b| a.0.total_cmp(&b.0));
            match fcs_video::Video::open(&video_path) {
                Ok(mut video) => {
                    for (time, idx) in frame_jobs {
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

    results
        .into_iter()
        .zip(jobs)
        .map(|(slot, job)| {
            slot.into_inner()
                .unwrap_or_else(|e| e.into_inner())
                .unwrap_or_else(|| {
                    finish_loaded(
                        job,
                        Err("Export worker stopped before finishing this photo".into()),
                    )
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

    pub(super) fn export_finished(
        &mut self,
        totals: PhotoExport,
        report: Option<String>,
        folder_url: String,
    ) {
        self.exporting = false;
        self.has_report = !self.last_report.is_empty();
        self.export_changed();
        let mut message = format!("Exported {}", faces(totals.exported));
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
        self.toast(message, folder_url);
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
                image: "a.jpg".into(),
                outcome: "succeeded",
                faces_detected: 2,
                faces_exported: 1,
                error: None,
            },
            ReportRow {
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

    #[test]
    fn batch_export_streams_multiple_video_frames_in_report_order() {
        let (mut settings, engine) = export_test_engine();

        let dir = std::env::temp_dir().join(format!("fcs-qt-video-export-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let clip_path = dir.join("clip.y4m");
        let mut y4m = b"YUV4MPEG2 W32 H32 F10:1 Ip A1:1 C444\n".to_vec();
        for n in 0..6u8 {
            y4m.extend_from_slice(b"FRAME\n");
            y4m.extend(vec![20 + n * 30; 32 * 32]);
            y4m.extend(vec![128; 32 * 32 * 2]);
        }
        fs::write(&clip_path, y4m).unwrap();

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
        let outcomes =
            run_export_batch(&engine, &jobs, &settings, None, &out_dir, &claims, |done| {
                progress.fetch_max(done, Ordering::Relaxed);
            });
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
            let done = run_export_batch(&engine, &[job], &settings, None, &out, &claims, |_| {});
            assert_eq!(done[0].0.exported, 1, "{:?}", done[0].1);
            let crop = image::open(out.join("linear_face_01.png")).unwrap();
            crop.to_rgb8().iter().map(|&v| u64::from(v)).sum::<u64>()
        };
        assert!(brightness("lighter", Some(1.0)) > brightness("plain", None));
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
            let results =
                run_export_batch(&engine, &jobs, &settings, None, &out_dir, &claims, |_| {
                    panic!("interrupt the only export worker")
                });
            finished.send(results).unwrap();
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
