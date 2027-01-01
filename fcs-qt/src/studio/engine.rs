//! Loading the detector and switching its backend.

use super::*;

impl Studio {
    pub(super) fn engine_loaded(&mut self, engine: Result<Engine, String>) {
        match engine {
            Ok(engine) => {
                self.note("ok", format!("Models ready on {}", engine.label));
                self.install_engine(engine);
                // Photos added while the models loaded.
                for entry in &self.entries {
                    self.send_detection(entry);
                }
            }
            Err(err) => {
                self.note("error", format!("Models failed to load: {err}"));
                self.engine_error = err;
            }
        }
        self.engine_changed();
    }

    /// Make `engine` the one previews, exports and detection jobs use, starting the detection
    /// worker the first time.
    pub(super) fn install_engine(&mut self, engine: Engine) {
        let engine = Arc::new(engine);
        self.engine_label = engine.label.clone();
        self.engine_error.clear();
        self.ready = true;
        *self.engine_slot.write().unwrap_or_else(|e| e.into_inner()) = Some(engine.clone());
        self.engine = Some(engine);
        if self.jobs.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel::<DetectJob>();
        // As many photos at once as fcs-gui's batch export works on.
        let rx = Arc::new(Mutex::new(rx));
        for _ in 0..self.settings.resolved_batch_parallelism() {
            let rx = rx.clone();
            let slot = self.engine_slot.clone();
            let handle = self.get_thread_handle();
            thread::spawn(move || {
                loop {
                    // Held only until a job arrives; the detection runs unlocked.
                    let job = rx.lock().unwrap_or_else(|e| e.into_inner()).recv();
                    let Ok(job) = job else {
                        break;
                    };
                    let engine = slot.read().unwrap_or_else(|e| e.into_inner()).clone();
                    let result = match engine {
                        Some(engine) => pipeline::detect(
                            &engine,
                            &job.source,
                            job.orient,
                            job.turn,
                            job.edit,
                            &job.detection,
                        )
                        .map_err(|err| format!("{err:#}")),
                        None => Err("no detector".to_string()),
                    };
                    let uid = job.uid;
                    handle.invoke_mut(move |studio| studio.detected(uid, result));
                }
            });
        }
        self.jobs = Some(tx);
    }

    /// Load an engine for the new backend settings in the background. Until it is up, the old
    /// one keeps working; if it fails, the settings go back to `previous` and it stays.
    pub(super) fn rebuild_engine(&mut self, previous: GpuSettings) {
        if self.switching {
            return;
        }
        self.switching = true;
        self.ready = false;
        let target = backend_name(&self.settings.gpu);
        self.engine_label = format!("Switching to {target}…");
        self.note("info", format!("Switching to {target}"));
        self.engine_changed();
        let settings = self.settings.clone();
        let handle = self.get_thread_handle();
        let gpu_work = self.gpu_work.clone();
        thread::spawn(move || {
            let _busy = gpu_work.read().unwrap_or_else(|e| e.into_inner());
            let engine = Engine::load(&settings).map_err(|err| format!("{err:#}"));
            handle.invoke_mut(move |studio| studio.engine_rebuilt(engine, previous));
        });
    }

    pub(super) fn engine_rebuilt(&mut self, engine: Result<Engine, String>, previous: GpuSettings) {
        self.switching = false;
        match engine {
            Ok(engine) => {
                let label = engine.label.clone();
                self.install_engine(engine);
                self.note("ok", format!("Now running on {label}"));
                // Boxes found by the old backend can differ a little; find them all again so
                // every photo agrees with what export will use.
                let count = self.redetect_all();
                if count > 0 {
                    self.note("info", format!("Finding faces again in {}", photos(count)));
                }
            }
            Err(err) => {
                let message = format!(
                    "Couldn't switch to {}: {err}",
                    backend_name(&self.settings.gpu)
                );
                warn!("{message}");
                self.note("error", message.clone());
                self.toast(message, String::new());
                self.settings.gpu = previous;
                self.settings_edited();
                self.ready = self.engine.is_some();
                if let Some(engine) = &self.engine {
                    self.engine_label = engine.label.clone();
                }
            }
        }
        self.engine_changed();
    }
}

/// The backend fields of the GPU settings, for spotting a change (`GpuSettings` has no
/// `PartialEq`).
pub(super) fn gpu_key(gpu: &GpuSettings) -> (bool, bool, bool) {
    (gpu.enabled, gpu.experimental_cuda, gpu.respect_env)
}

fn backend_name(gpu: &GpuSettings) -> &'static str {
    match (gpu.enabled, gpu.experimental_cuda) {
        (false, _) => "the CPU",
        (true, true) => "CUDA Rust",
        (true, false) => "the GPU (WGSL)",
    }
}
