//! The one object QML talks to. It owns the queue, the selection and the settings; the work
//! itself runs on background threads and comes back through `QThreadHandle::invoke_mut`.
//!
//! Photos have two identities. QML knows a photo by its position in the queue (`current`,
//! `select(index)`); everything that outlives a moment (detection jobs, image keys, the held
//! decode) knows it by its `uid`, which survives other photos being removed.

use crate::{
    images::{self, Pixels},
    pipeline::{self, Detected, Edit, Engine, Face, PhotoExport, Source, Turn},
};
use fcs_base::settings::{DetectionSettings, GpuSettings};
use fcs_core::BoundingBox;
use fcs_mapping::{ColumnSelector, MappingFormat, MappingReadOptions};
use fcs_utils::{
    CropShape, OutputClaims, OverwritePolicy,
    config::{AppSettings, default_settings_path},
    is_supported_image_path, outline_points_for_rect,
};
use image::{DynamicImage, RgbImage, RgbaImage};
use log::warn;
use qtbridge::{QmlObject, qobject};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::Instant,
};

mod camera;
mod develop;
mod engine;
mod export;
mod mapping;
mod preview;
mod publish;
mod queue;
mod settings;
mod video;
mod zoom;

use camera::frame_faces;
use develop::Develop;
use engine::gpu_key;
use export::{encode_report, run_export_batch, write_report};
use mapping::is_mapping_file;
use preview::{Canvases, Renders, outline};
use publish::{faces, file_name, photos, thumb_key};
use queue::{History, clamped_box};
use settings::merge;
use video::Videos;
use zoom::Zoom;

enum Status {
    Queued,
    Done,
    Failed(String),
}

struct Entry {
    uid: u64,
    source: Source,
    turn: Turn,
    /// Not known until the first detection has read the photo's sidecar.
    edit: Option<Edit>,
    /// Bumped each time the photo is detected again or edited, so its thumbnail gets a new URL and QML's
    /// image cache cannot show the old one.
    rev: u32,
    status: Status,
    size: (u32, u32),
    faces: Vec<Face>,
    selected: Vec<bool>,
    /// The output name a mapping file gives this photo.
    mapped: Option<String>,
}

/// A loaded mapping file: which table, which columns, and what it matched.
struct MappingFile {
    path: PathBuf,
    format: MappingFormat,
    options: MappingReadOptions,
    sheets: Vec<String>,
    tables: Vec<String>,
    columns: Vec<String>,
    preview: Vec<Vec<String>>,
    total: usize,
    source: usize,
    output: usize,
}

/// A running camera stream.
struct Camera {
    stop: Arc<AtomicBool>,
    /// Find faces in every frame.
    live: Arc<AtomicBool>,
    /// A frame is on its way to the screen; the stream drops frames until it arrives, so a busy
    /// UI never builds a queue of them.
    busy: Arc<AtomicBool>,
}

/// What the camera is asked for; `WebcamCapture` picks the nearest format it offers.
const CAMERA_SIZE: (u32, u32) = (1280, 720);
const CAMERA_FPS: u32 = 30;

/// Rows of a mapping file shown in the sidebar.
const MAPPING_PREVIEW_ROWS: usize = 12;
/// Extensions read as mapping files rather than photos when dropped or opened.
const MAPPING_EXTENSIONS: &[&str] = &[
    "csv", "tsv", "xlsx", "xls", "xlsm", "ods", "parquet", "pq", "db", "sqlite", "sqlite3",
];

/// Whether the platform's file dialogs match a name filter's case exactly. Qt's GTK dialogs do
/// (Linux and the BSDs); Windows' and macOS' ignore case.
const DIALOGS_MATCH_CASE: bool = cfg!(all(unix, not(target_os = "macos")));

/// A file dialog name filter, `Label (*.a *.b)`. With `match_case`, each extension also gets an
/// upper-case pattern, as cameras and iPhones write `.JPG` and `.HEIC`. GTK shows only the label,
/// so the longer list doesn't show.
fn name_filter(label: &str, extensions: &[&str], match_case: bool) -> String {
    let mut patterns: Vec<String> = extensions.iter().map(|e| format!("*.{e}")).collect();
    if match_case {
        patterns.extend(
            extensions
                .iter()
                .map(|e| format!("*.{}", e.to_ascii_uppercase())),
        );
    }
    format!("{label} ({})", patterns.join(" "))
}

/// What the open dialog's "Photos and videos" filter lists.
fn media_extensions() -> Vec<&'static str> {
    [
        fcs_utils::SUPPORTED_IMAGE_EXTENSIONS,
        fcs_video::VIDEO_EXTENSIONS,
    ]
    .concat()
}

struct DetectJob {
    uid: u64,
    source: Source,
    orient: bool,
    turn: Turn,
    edit: Option<Edit>,
    detection: DetectionSettings,
}

struct ExportJob {
    uid: u64,
    source: Source,
    turn: Turn,
    edit: Edit,
    detected: usize,
    faces: Vec<(usize, Face)>,
    mapped: Option<String>,
}

/// One photo's line in the export report: fcs-gui's columns, so the reports compare.
#[derive(Serialize)]
struct ReportRow {
    image: String,
    outcome: &'static str,
    faces_detected: usize,
    faces_exported: usize,
    error: Option<String>,
}

/// The current photo's faces, their export selection and its edit, as undo restores them.
type Snapshot = (Vec<Face>, Vec<bool>, Edit);
/// Undo steps kept per photo, as in fcs-gui.
const UNDO_LIMIT: usize = 50;
/// The smallest box an edit leaves, in photo pixels.
const MIN_BOX: f32 = 8.0;
/// Canvas copies kept in memory: up to ~12 MB each at 2048 px, so a few photos back and forth
/// switch instantly without holding a whole batch.
const CANVAS_CACHE: usize = 8;
/// How often video frames, arriving by the thousand, refresh the queue QML shows.
const QUEUE_BATCH: std::time::Duration = std::time::Duration::from_millis(250);
/// Activity log lines kept.
const LOG_LIMIT: usize = 300;

pub struct Studio {
    settings: AppSettings,
    settings_path: PathBuf,
    engine: Option<Arc<Engine>>,
    /// The engine detection jobs run on, read as each job starts, so a backend switch takes
    /// effect for photos already queued.
    engine_slot: Arc<RwLock<Option<Arc<Engine>>>>,
    /// Read-held by each thread that opens or drops GPU driver state behind the Studio's back:
    /// engine loads and the CUDA probe. Drop takes it for writing, so the process never exits
    /// with one still running (see `Drop for Studio`).
    gpu_work: Arc<RwLock<()>>,
    jobs: Option<mpsc::Sender<DetectJob>>,
    entries: Vec<Entry>,
    next_uid: u64,
    /// The decoded current photo, kept for previews. Only one: a batch of camera files would
    /// not fit in memory.
    image: Option<(u64, Arc<DynamicImage>)>,
    renders: Renders,
    canvases: Canvases,
    zoom: Zoom,
    history: History,
    develop: Develop,
    started: Instant,

    ready: bool,
    engine_label: String,
    engine_error: String,
    /// A backend switch is loading the new engine.
    switching: bool,
    /// The CUDA probe's verdict: the device name, why CUDA is unusable, or empty while it runs.
    cuda_status: String,
    cuda_available: bool,
    cuda_warning: String,
    pending: i32,
    queue: Vec<Value>,
    selected_total: i32,
    /// How many photos have a face selected.
    selected_photos: i32,
    /// The current photo's queue row, or null.
    current_row: Value,
    current: i32,
    image_url: String,
    image_width: i32,
    image_height: i32,
    faces: Vec<Value>,
    can_undo: bool,
    can_redo: bool,
    quarter_turns: i32,
    tilt: f64,
    /// What the Develop tab shows: see `publish_develop`.
    develop_json: Value,
    /// The sharp part of a zoomed photo, or null: see `show_zoom`.
    zoomed: Value,
    previews: Vec<Value>,
    presets: Vec<Value>,
    image_filter: String,
    /// Photos and videos together, the open dialog's first choice.
    media_filter: String,
    mapping_filter: String,
    /// Videos dropped or opened, plus the stop flag for videos currently being read.
    videos: Videos,
    /// Videos whose frames are still arriving: the queue is not ready while any are.
    reading: i32,
    /// When frames last refreshed the whole queue: thousands arrive faster than QML can
    /// rebuild its list for each.
    queue_published: Instant,
    shapes: Vec<Value>,
    /// `settings`, serialized: QML binds to `Studio.settings.crop.face_height_pct` and the like.
    settings_json: Value,
    /// The crop shape's outline for the current output size, in fractions of the crop.
    shape_outline: Vec<Value>,
    /// The preset's canonical name ("LinkedIn"); settings may hold any case ("linkedin", as
    /// fcs-gui saves it). Empty for Custom.
    preset_name: String,
    exporting: bool,
    /// The last export's rows, for saving its report afterwards.
    last_report: Vec<ReportRow>,
    has_report: bool,
    export_progress: f64,
    log: Vec<Value>,
    mapping: Option<MappingFile>,
    /// `mapping`, as the sidebar shows it.
    mapping_json: Value,
    camera: Option<Camera>,
    /// The frame on screen, kept for a snapshot. It outlives a stream that fails, as the
    /// picture does, and goes when the camera is closed.
    camera_frame: Option<Arc<DynamicImage>>,
    camera_frames: u64,
    snapshots: u32,
    pastes: u32,
    camera_open: bool,
    camera_live: bool,
    camera_status: String,
    camera_url: String,
    camera_faces: Vec<Value>,
    cameras: Vec<Value>,
    /// For the About box: the app (workspace) version and the Qt it runs on.
    version: String,
    qt_version: String,
}

impl Default for Studio {
    fn default() -> Self {
        let settings_path = default_settings_path();
        // fcs-gui 2.x's file, so an upgrade keeps its settings.
        let settings = AppSettings::load_from_path(&settings_path).unwrap_or_else(|err| {
            warn!(
                "Failed to load settings from {}: {err}",
                settings_path.display()
            );
            AppSettings::default()
        });
        let presets = fcs_core::standard_presets()
            .iter()
            .filter(|p| p.width > 0)
            .map(|p| json!({ "name": p.name, "width": p.width, "height": p.height }))
            .collect();
        let mut studio = Self {
            settings,
            settings_path,
            engine: None,
            engine_slot: Arc::new(RwLock::new(None)),
            gpu_work: Arc::new(RwLock::new(())),
            jobs: None,
            entries: Vec::new(),
            next_uid: 0,
            image: None,
            renders: Renders::default(),
            canvases: Canvases::default(),
            zoom: Zoom::default(),
            history: History::default(),
            develop: Develop::default(),
            started: Instant::now(),
            ready: false,
            engine_label: String::new(),
            engine_error: String::new(),
            switching: false,
            cuda_status: String::new(),
            cuda_available: false,
            cuda_warning: fcs_base::cuda::WARNING.into(),
            pending: 0,
            queue: Vec::new(),
            selected_photos: 0,
            current_row: Value::Null,
            selected_total: 0,
            current: -1,
            image_url: String::new(),
            image_width: 0,
            image_height: 0,
            faces: Vec::new(),
            can_undo: false,
            can_redo: false,
            quarter_turns: 0,
            tilt: 0.0,
            develop_json: json!({ "available": false }),
            zoomed: Value::Null,
            previews: Vec::new(),
            presets,
            image_filter: name_filter(
                "Images",
                fcs_utils::SUPPORTED_IMAGE_EXTENSIONS,
                DIALOGS_MATCH_CASE,
            ),
            media_filter: name_filter(
                "Photos and videos",
                &media_extensions(),
                DIALOGS_MATCH_CASE,
            ),
            mapping_filter: name_filter("Mapping files", MAPPING_EXTENSIONS, DIALOGS_MATCH_CASE),
            videos: Videos::default(),
            reading: 0,
            queue_published: Instant::now(),
            shapes: fcs_utils::shape_catalogue()
                .into_iter()
                .map(|(label, shape)| {
                    json!({ "label": label, "outline": outline(&shape, 1.0, 1.0), "shape": shape })
                })
                .collect(),
            settings_json: Value::Null,
            shape_outline: Vec::new(),
            preset_name: String::new(),
            exporting: false,
            last_report: Vec::new(),
            has_report: false,
            export_progress: 0.0,
            log: Vec::new(),
            mapping: None,
            mapping_json: json!({ "loaded": false }),
            camera: None,
            camera_frame: None,
            camera_frames: 0,
            snapshots: 0,
            pastes: 0,
            camera_open: false,
            camera_live: false,
            camera_status: String::new(),
            camera_url: String::new(),
            camera_faces: Vec::new(),
            cameras: Vec::new(),
            version: fcs_core::version().to_string(),
            qt_version: images::qt_version(),
        };
        studio.sync_settings();
        studio
    }
}

impl Drop for Studio {
    /// No thread may touch GPU driver state while the main thread is in `exit`: with NVIDIA on
    /// Linux that races the driver's own teardown (`free(): invalid pointer`, a segfault in
    /// libnvidia-glcore, or a pure virtual call from a driver's static destructors).
    ///
    /// First, wait for engine loads and the CUDA probe. A load that finishes after Qt has gone
    /// has its result dropped, engine and all, on the loader thread, and one still running is
    /// mid `vkCreateInstance`. Closing during a load waits for it, about a second.
    ///
    /// Then the engine outlives the process. Dropping the Studio (main's `drop(app)`) closes the
    /// job channel, so the detection workers wake and drop their handles on the engine; the
    /// last one would destroy the GPU device on a worker thread during `exit`. Export, preview
    /// and camera threads hold the engine too, so joining the workers would not be enough (and
    /// would hang a close mid-export). The OS reclaims the device.
    fn drop(&mut self) {
        self.videos.stop_all();
        self.develop.finish_saving();
        drop(self.gpu_work.write().unwrap_or_else(|e| e.into_inner()));
        if let Some(engine) = self.engine.take() {
            std::mem::forget(engine);
        }
    }
}

#[qobject(Singleton)]
impl Studio {
    qproperty!("ready", Member = ready, Notify = engine_changed);
    qproperty!(
        "engineLabel",
        Member = engine_label,
        Notify = engine_changed
    );
    qproperty!(
        "engineError",
        Member = engine_error,
        Notify = engine_changed
    );
    qproperty!("switching", Member = switching, Notify = engine_changed);
    qproperty!("cudaStatus", Member = cuda_status, Notify = engine_changed);
    qproperty!(
        "cudaAvailable",
        Member = cuda_available,
        Notify = engine_changed
    );
    qproperty!("cudaWarning", Member = cuda_warning, Constant);
    qproperty!("version", Member = version, Constant);
    qproperty!("qtVersion", Member = qt_version, Constant);
    qproperty!("pending", Member = pending, Notify = summary_changed);
    qproperty!("reading", Member = reading, Notify = summary_changed);
    qproperty!("queue", Member = queue, Notify = queue_changed);
    qproperty!(
        "selectedTotal",
        Member = selected_total,
        Notify = summary_changed
    );
    qproperty!(
        "selectedPhotos",
        Member = selected_photos,
        Notify = summary_changed
    );
    qproperty!("currentRow", Member = current_row, Notify = summary_changed);
    qproperty!("current", Member = current, Notify = image_changed);
    qproperty!("imageUrl", Member = image_url, Notify = image_changed);
    qproperty!("imageWidth", Member = image_width, Notify = image_changed);
    qproperty!("imageHeight", Member = image_height, Notify = image_changed);
    qproperty!("faces", Member = faces, Notify = image_changed);
    qproperty!("canUndo", Member = can_undo, Notify = image_changed);
    qproperty!("canRedo", Member = can_redo, Notify = image_changed);
    qproperty!(
        "quarterTurns",
        Member = quarter_turns,
        Notify = image_changed
    );
    qproperty!("tilt", Member = tilt, Notify = image_changed);
    qproperty!("develop", Member = develop_json, Notify = develop_changed);
    qproperty!("zoomed", Member = zoomed, Notify = zoomed_changed);
    qproperty!("previews", Member = previews, Notify = previews_changed);
    qproperty!("presets", Member = presets, Constant);
    qproperty!("imageFilter", Member = image_filter, Constant);
    qproperty!("mediaFilter", Member = media_filter, Constant);
    qproperty!("mappingFilter", Member = mapping_filter, Constant);
    qproperty!("shapes", Member = shapes, Constant);
    qproperty!(
        "settings",
        Member = settings_json,
        Notify = settings_changed
    );
    qproperty!(
        "presetName",
        Member = preset_name,
        Notify = settings_changed
    );
    qproperty!(
        "shapeOutline",
        Member = shape_outline,
        Notify = settings_changed
    );
    qproperty!("exporting", Member = exporting, Notify = export_changed);
    qproperty!("hasReport", Member = has_report, Notify = export_changed);
    qproperty!(
        "exportProgress",
        Member = export_progress,
        Notify = export_changed
    );
    qproperty!("log", Member = log, Notify = log_changed);
    qproperty!("mapping", Member = mapping_json, Notify = mapping_changed);
    qproperty!("cameraOpen", Member = camera_open, Notify = camera_changed);
    qproperty!("cameraLive", Member = camera_live, Notify = camera_changed);
    qproperty!(
        "cameraStatus",
        Member = camera_status,
        Notify = camera_changed
    );
    qproperty!("cameras", Member = cameras, Notify = camera_changed);
    qproperty!(
        "cameraUrl",
        Member = camera_url,
        Notify = camera_frame_changed
    );
    qproperty!(
        "cameraFaces",
        Member = camera_faces,
        Notify = camera_frame_changed
    );

    #[qsignal(qml_name = "engineChanged")]
    fn engine_changed(&mut self);
    #[qsignal(qml_name = "queueChanged")]
    fn queue_changed(&mut self);
    #[qsignal(qml_name = "queueRowChanged")]
    fn queue_row_changed(&mut self, row: i32, item: Value);
    #[qsignal(qml_name = "queueRowRemoved")]
    fn queue_row_removed(&mut self, row: i32);
    #[qsignal(qml_name = "summaryChanged")]
    fn summary_changed(&mut self);
    #[qsignal(qml_name = "imageChanged")]
    fn image_changed(&mut self);
    #[qsignal(qml_name = "developChanged")]
    fn develop_changed(&mut self);
    #[qsignal(qml_name = "zoomedChanged")]
    fn zoomed_changed(&mut self);
    #[qsignal(qml_name = "previewsChanged")]
    fn previews_changed(&mut self);
    #[qsignal(qml_name = "settingsChanged")]
    fn settings_changed(&mut self);
    #[qsignal(qml_name = "exportChanged")]
    fn export_changed(&mut self);
    #[qsignal(qml_name = "logChanged")]
    fn log_changed(&mut self);
    #[qsignal(qml_name = "mappingChanged")]
    fn mapping_changed(&mut self);
    #[qsignal(qml_name = "cameraChanged")]
    fn camera_changed(&mut self);
    #[qsignal(qml_name = "cameraFrameChanged")]
    fn camera_frame_changed(&mut self);
    /// A transient message; `url` is a folder to offer opening, or empty.
    #[qsignal]
    fn toast(&mut self, message: String, url: String);
    /// The next video to trim, or zero when the picker is finished.
    #[qsignal(qml_name = "videosWaiting")]
    fn videos_waiting(&mut self, count: i32, name: String);
    #[qsignal(qml_name = "videoPreview")]
    fn video_preview(&mut self, time: f64, duration: f64, url: String, error: String);

    /// Load the models off the UI thread. Called once the window is up, so the user looks at
    /// the app rather than at nothing while shaders compile.
    #[qslot]
    fn start(&mut self) {
        // Photos named on the command line ("Open with", or dropped on the exe).
        let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
        if !args.is_empty() {
            self.add_paths(args);
        }
        let handle = self.get_thread_handle();
        let settings = self.settings.clone();
        let gpu_work = self.gpu_work.clone();
        thread::spawn(move || {
            // Held until the engine is handed over (or dropped, if Qt is gone): see Drop.
            let _busy = gpu_work.read().unwrap_or_else(|e| e.into_inner());
            let engine = Engine::load(&settings).map_err(|err| format!("{err:#}"));
            handle.invoke_mut(move |studio| studio.engine_loaded(engine));
        });
        // The probe compiles PTX and opens a driver context, so it runs once, off this thread,
        // and the backend picker learns the answer when it arrives.
        let handle = self.get_thread_handle();
        let gpu_work = self.gpu_work.clone();
        thread::spawn(move || {
            // The probe has dropped its context once it has a verdict.
            let _busy = gpu_work.read().unwrap_or_else(|e| e.into_inner());
            let verdict = loop {
                if let Some(verdict) = fcs_base::cuda::availability() {
                    break verdict.clone();
                }
                thread::sleep(std::time::Duration::from_millis(100));
            };
            handle.invoke_mut(move |studio| {
                studio.cuda_available = verdict.is_ok();
                studio.cuda_status = verdict.unwrap_or_else(|reason| reason);
                studio.engine_changed();
            });
        });
    }

    /// Queue photos, or every supported photo in a dropped folder.
    #[qslot(qml_name = "addFiles")]
    fn add_files(&mut self, urls: Vec<String>) {
        self.add_paths(urls.iter().map(|u| pipeline::url_to_path(u)).collect());
    }

    #[qslot]
    fn select(&mut self, index: i32) {
        if index == self.current || index < 0 || index as usize >= self.entries.len() {
            return;
        }
        self.current = index;
        self.current_changed();
    }

    /// Take photo `index` out of the queue (not off the disk).
    #[qslot]
    fn remove(&mut self, index: i32) {
        let Some(position) = usize::try_from(index)
            .ok()
            .filter(|&i| i < self.entries.len())
        else {
            return;
        };
        let entry = self.entries.remove(position);
        self.forget(&entry);
        self.note(
            "info",
            format!("Removed {}", file_name(entry.source.name())),
        );
        let current = self.current;
        if current > index {
            // The same photo stays current; its position moved up.
            self.current -= 1;
            self.publish_removed(position);
            self.publish_image();
        } else if current == index {
            self.current = index.min(self.entries.len() as i32 - 1);
            self.publish_removed(position);
            self.current_changed();
        } else {
            self.publish_removed(position);
            self.publish_develop();
        }
    }

    /// Import a time range from the video currently in the picker.
    #[qslot(qml_name = "takeFrames")]
    fn take_frames(&mut self, start: f64, end: f64, interval: f64) -> String {
        if !start.is_finite() || start < 0.0 || end.is_nan() || end < start {
            return "Choose a valid start and end on the timeline".into();
        }
        if !interval.is_finite() || interval < 0.0 {
            // Zero takes every frame in the range.
            return "Choose an interval of zero or more seconds".into();
        }
        if let Some(path) = self.videos.take_next() {
            self.read_video(path, start, end, interval);
            self.show_pending_video();
        }
        String::new()
    }

    #[qslot(qml_name = "previewVideoAt")]
    fn preview_video_at(&mut self, time: f64) -> bool {
        self.videos.preview_at(time)
    }

    #[qslot(qml_name = "skipVideo")]
    fn skip_video(&mut self) {
        let _ = self.videos.take_next();
        self.show_pending_video();
    }

    /// Forget the waiting videos.
    #[qslot(qml_name = "cancelVideos")]
    fn cancel_videos(&mut self) {
        self.videos.clear_pending();
    }

    /// Empty the queue.
    #[qslot(qml_name = "clearQueue")]
    fn clear_queue(&mut self) {
        // Frames still on their way would refill it.
        self.videos.stop_all();
        let removed = std::mem::take(&mut self.entries);
        for entry in &removed {
            self.forget(entry);
        }
        if !removed.is_empty() {
            self.note(
                "info",
                format!("Cleared {} from the queue", photos(removed.len())),
            );
        }
        self.current = -1;
        self.publish_queue();
        self.current_changed();
    }

    #[qslot(qml_name = "toggleFace")]
    fn toggle_face(&mut self, face: i32) {
        let Some(entry) = self.current_entry_mut() else {
            return;
        };
        if let Some(on) = entry.selected.get_mut(face as usize) {
            *on = !*on;
            self.selection_edited();
        }
    }

    #[qslot(qml_name = "selectAllFaces")]
    fn select_all_faces(&mut self, on: bool) {
        if let Some(entry) = self.current_entry_mut() {
            entry.selected.iter_mut().for_each(|s| *s = on);
            self.selection_edited();
        }
    }

    #[qslot(qml_name = "setPreset")]
    fn set_preset(&mut self, name: String) {
        fcs_utils::apply_preset(&mut self.settings.crop, &name);
        self.settings_edited();
    }

    /// Move or resize face `index` of the current photo; the box is in fractions of the photo.
    #[qslot(qml_name = "setFaceBox")]
    fn set_face_box(&mut self, index: i32, x: f64, y: f64, w: f64, h: f64) {
        self.edit_faces(|entry| {
            let bbox = clamped_box(entry.size, x, y, w, h);
            let face = entry.faces.get_mut(usize::try_from(index).ok()?)?;
            (face.detection.bbox != bbox).then(|| face.detection.bbox = bbox)
        });
    }

    /// Add a face the detector missed, selected for export.
    #[qslot(qml_name = "addFace")]
    fn add_face(&mut self, x: f64, y: f64, w: f64, h: f64) {
        self.edit_faces(|entry| {
            entry
                .faces
                .push(Face::manual(clamped_box(entry.size, x, y, w, h)));
            entry.selected.push(true);
            Some(())
        });
    }

    #[qslot(qml_name = "deleteFace")]
    fn delete_face(&mut self, index: i32) {
        self.edit_faces(|entry| {
            let index = usize::try_from(index)
                .ok()
                .filter(|&i| i < entry.faces.len())?;
            entry.faces.remove(index);
            entry.selected.remove(index);
            Some(())
        });
    }

    /// Put face `index` back where the detector found it.
    #[qslot(qml_name = "resetFace")]
    fn reset_face(&mut self, index: i32) {
        self.edit_faces(|entry| {
            let face = entry.faces.get_mut(usize::try_from(index).ok()?)?;
            (face.detection.bbox != face.original).then(|| face.detection.bbox = face.original)
        });
    }

    #[qslot]
    fn undo(&mut self) {
        self.step_history(true);
    }

    #[qslot]
    fn redo(&mut self) {
        self.step_history(false);
    }

    /// Turn the current photo by `quarters` clockwise quarter turns and find its faces again.
    #[qslot]
    fn rotate(&mut self, quarters: i32) {
        self.turn_current(|turn| {
            turn.quarters = (turn.quarters as i32 + quarters).rem_euclid(4) as u8
        });
    }

    /// Straighten the current photo by `degrees` and find its faces again.
    #[qslot(qml_name = "setTilt")]
    fn set_tilt(&mut self, degrees: f64) {
        self.turn_current(|turn| turn.tilt_deg = degrees.clamp(-45.0, 45.0) as f32);
    }

    /// The canvas shows this part of the photo, in fractions of it, `side` screen pixels long:
    /// larger than its own copy is sharp at. With a `side` of 0 that copy is enough.
    #[qslot(qml_name = "zoomTo")]
    fn zoom_to_part(&mut self, x: f64, y: f64, w: f64, h: f64, side: i32) {
        self.zoom_to([x, y, w, h], side);
    }

    /// Get the current photo ready for the Develop tab, which shows it.
    #[qslot(qml_name = "openDevelop")]
    fn open_develop(&mut self) {
        self.open_raw();
    }

    /// Change the current photo's edit: `patch` is merged into its serialized `DevelopParams`, as
    /// `update`'s is into the settings.
    #[qslot(qml_name = "updateDevelop")]
    fn update_develop(&mut self, patch: Value) {
        self.patch_edit(patch);
    }

    /// Put the current photo back as it came from the camera.
    #[qslot(qml_name = "resetDevelop")]
    fn reset_develop(&mut self) {
        self.edit_photo(None, "reset");
    }

    /// Give every other RAW photo the current one's edit.
    #[qslot(qml_name = "copyDevelop")]
    fn copy_develop(&mut self) {
        self.copy_edit();
    }

    /// Change any settings: `patch` is merged into the serialized `AppSettings`, so
    /// `{"crop": {"face_height_pct": 60}}` changes one field and keeps the rest.
    #[qslot]
    fn update(&mut self, patch: Value) {
        let mut value = match serde_json::to_value(&self.settings) {
            Ok(value) => value,
            Err(err) => return warn!("Failed to serialize settings: {err}"),
        };
        merge(&mut value, patch);
        match serde_json::from_value::<AppSettings>(value) {
            Ok(settings) => self.apply_settings(settings),
            Err(err) => {
                warn!("Rejected a settings change: {err}");
                self.toast(format!("Couldn't apply that setting: {err}"), String::new());
            }
        }
    }

    /// Every setting back to how the app ships (fcs-gui's Restore Defaults returns to the
    /// settings it launched with instead; fcs-qt saves every change, so that point is gone).
    #[qslot(qml_name = "restoreDefaults")]
    fn restore_defaults(&mut self) {
        self.apply_settings(AppSettings::default());
        self.note("info", "Settings restored to their defaults".into());
        self.toast("Settings restored to their defaults".into(), String::new());
    }

    #[qslot(qml_name = "restoreEnhance")]
    fn restore_enhance(&mut self) {
        self.settings.enhance = Default::default();
        self.settings_edited();
    }

    /// How many files an export into `folder_url` would find already there, so the user can
    /// choose to replace or keep them first. Counts every name a face could take, with each
    /// quality suffix when suffixes are on.
    #[qslot]
    fn conflicts(&mut self, folder_url: String) -> i32 {
        let out_dir = pipeline::url_to_path(&folder_url);
        let suffixes: &[&str] = if self.settings.crop.quality_rules.quality_suffix {
            &["_highq", "_medq", "_lowq"]
        } else {
            &[""]
        };
        // A set: a mapped name takes no suffix, so every suffix gives the same path.
        let mut paths = std::collections::BTreeSet::new();
        for job in self.export_jobs() {
            for (index, _) in &job.faces {
                for suffix in suffixes {
                    let naming = pipeline::Naming {
                        mapped: job.mapped.as_deref(),
                        multi_face: job.faces.len() > 1,
                        suffix,
                    };
                    paths.insert(pipeline::face_path(
                        job.source.name(),
                        *index,
                        &naming,
                        &self.settings,
                        &out_dir,
                    ));
                }
            }
        }
        paths.iter().filter(|path| path.exists()).count() as i32
    }

    /// Save every selected face of every finished photo into `folder_url`. `policy` is
    /// "replace" or "keep" (existing files stay, new ones get a `(2)` suffix); `report` is
    /// "none", "csv" or "json".
    #[qslot(qml_name = "exportTo")]
    fn export_to(&mut self, folder_url: String, policy: String, report: String) {
        let Some(engine) = self.engine.clone().filter(|_| !self.exporting) else {
            return;
        };
        let jobs = self.export_jobs();
        let total: usize = jobs.iter().map(|job| job.faces.len()).sum();
        if total == 0 {
            self.toast("Select at least one face to export".into(), String::new());
            return;
        }
        self.exporting = true;
        self.export_progress = 0.0;
        self.export_changed();
        self.note(
            "info",
            format!("Exporting {} from {}", faces(total), photos(jobs.len())),
        );

        let out_dir = pipeline::url_to_path(&folder_url);
        let overwrite = if policy == "replace" {
            OverwritePolicy::Overwrite
        } else {
            OverwritePolicy::KeepBoth
        };
        let settings = self.settings.clone();
        let current = self.image.clone();
        let handle = self.get_thread_handle();
        thread::spawn(move || {
            let claims = OutputClaims::new(overwrite);
            let outcomes = run_export_batch(
                &engine,
                &jobs,
                &settings,
                current.as_ref(),
                &out_dir,
                &claims,
                |finished| {
                    let progress = finished as f64 / total as f64;
                    handle.invoke_mut(move |studio| {
                        if progress > studio.export_progress {
                            studio.export_progress = progress;
                            studio.export_changed();
                        }
                    });
                },
            );
            let mut totals = PhotoExport::default();
            let mut rows = Vec::with_capacity(jobs.len());
            for (job, (result, error)) in jobs.iter().zip(outcomes) {
                rows.push(ReportRow {
                    image: job.source.name().display().to_string(),
                    outcome: if result.failed > 0 {
                        "failed"
                    } else {
                        "succeeded"
                    },
                    faces_detected: job.detected,
                    faces_exported: result.exported,
                    error: error.or_else(|| {
                        (result.failed > 0)
                            .then(|| format!("{} faces failed to save", result.failed))
                    }),
                });
                totals.exported += result.exported;
                totals.skipped += result.skipped;
                totals.failed += result.failed;
            }
            let report = write_report(&rows, &report, &out_dir, &claims);
            handle.invoke_mut(move |studio| {
                studio.last_report = rows;
                studio.export_finished(totals, report, folder_url)
            });
        });
    }

    /// `url` with `.suffix` added when its file name has no extension, as a save dialog's
    /// `defaultSuffix` would. The QML adds it here instead: Qt's GTK dialog adds that suffix only
    /// after GTK's overwrite check, so a bare name silently replaced the suffixed file.
    #[qslot(qml_name = "withSuffix")]
    fn with_suffix(&mut self, url: String, suffix: String) -> String {
        if suffix.is_empty() || pipeline::url_to_path(&url).extension().is_some() {
            url
        } else {
            format!("{url}.{suffix}")
        }
    }

    /// Whether `url` names an existing file or folder.
    #[qslot(qml_name = "fileExists")]
    fn file_exists(&mut self, url: String) -> bool {
        pipeline::url_to_path(&url).exists()
    }

    /// Save the last export's report to `url`: JSON for a `.json` name, CSV otherwise.
    #[qslot(qml_name = "saveReport")]
    fn save_report(&mut self, url: String) {
        let path = pipeline::url_to_path(&url);
        let json = path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"));
        let written = encode_report(&self.last_report, if json { "json" } else { "csv" })
            .expect("csv and json always encode")
            .and_then(|bytes| fcs_utils::write_atomically(&path, &bytes));
        self.saved(written, "Report", &path);
    }

    /// Save the queued photos' paths to `url`, one per line, as fcs-gui's queue list does.
    /// Snapshots and pastes have no file, so they are left out.
    #[qslot(qml_name = "saveQueueList")]
    fn save_queue_list(&mut self, url: String) {
        let path = pipeline::url_to_path(&url);
        let lines: Vec<String> = self
            .entries
            .iter()
            .filter_map(|e| e.source.file())
            .map(|p| p.display().to_string())
            .collect();
        let written = fcs_utils::write_atomically(&path, lines.join("\n").as_bytes());
        self.saved(written, "Queue list", &path);
    }

    /// Read a mapping file (CSV, Excel, Parquet or SQLite) whose rows name exported faces.
    #[qslot(qml_name = "loadMapping")]
    fn load_mapping(&mut self, url: String) {
        self.open_mapping(pipeline::url_to_path(&url));
    }

    /// Read another sheet of the open workbook.
    #[qslot(qml_name = "setMappingSheet")]
    fn set_mapping_sheet(&mut self, sheet: String) {
        if let Some(mapping) = &mut self.mapping {
            mapping.options.sheet_name = Some(sheet);
            self.refresh_mapping(true);
        }
    }

    /// Read another table of the open database.
    #[qslot(qml_name = "setMappingTable")]
    fn set_mapping_table(&mut self, table: String) {
        if let Some(mapping) = &mut self.mapping {
            mapping.options.sql_table = Some(table);
            self.refresh_mapping(true);
        }
    }

    /// Choose which columns hold the photo and its output name.
    #[qslot(qml_name = "setMappingColumns")]
    fn set_mapping_columns(&mut self, source: i32, output: i32) {
        if let Some(mapping) = &mut self.mapping {
            let last = mapping.columns.len().saturating_sub(1);
            mapping.source = (source.max(0) as usize).min(last);
            mapping.output = (output.max(0) as usize).min(last);
            self.apply_mapping();
        }
    }

    #[qslot(qml_name = "clearMapping")]
    fn clear_mapping(&mut self) {
        if self.mapping.take().is_some() {
            self.note(
                "info",
                "Mapping cleared: exports use their usual names".into(),
            );
        }
        self.entries.iter_mut().for_each(|e| e.mapped = None);
        self.publish_mapping(None);
        self.publish_queue();
    }

    /// Start streaming camera `device` (an index into `cameras`, which this refreshes).
    #[qslot(qml_name = "openCamera")]
    fn open_camera(&mut self, device: i32) {
        self.stop_camera();
        let devices = fcs_utils::list_webcam_devices().unwrap_or_else(|err| {
            warn!("Failed to list cameras: {err:#}");
            Vec::new()
        });
        self.cameras = devices
            .iter()
            .map(|(index, name)| json!({ "index": index, "name": name }))
            .collect();
        self.camera_open = true;
        self.camera_live = false;
        let Some(&(index, ref name)) = devices.get(device.max(0) as usize).or(devices.first())
        else {
            self.camera_status = "No camera found".into();
            return self.camera_changed();
        };
        self.camera_status = format!("Starting {name}…");
        self.camera_changed();

        let camera = Camera {
            stop: Arc::new(AtomicBool::new(false)),
            live: Arc::new(AtomicBool::new(false)),
            busy: Arc::new(AtomicBool::new(false)),
        };
        let (stop, live, busy) = (
            camera.stop.clone(),
            camera.live.clone(),
            camera.busy.clone(),
        );
        self.camera = Some(camera);
        let engine = self.engine.clone();
        let detection = self.settings.detection.clone();
        let handle = self.get_thread_handle();
        let name = name.clone();
        thread::spawn(move || {
            let (width, height) = CAMERA_SIZE;
            let mut cam =
                match fcs_utils::WebcamCapture::with_device_index(index, width, height, CAMERA_FPS)
                {
                    Ok(cam) => cam,
                    Err(err) => {
                        let message = format!("Couldn't open {name}: {err:#}");
                        return handle.invoke_mut(move |studio| studio.camera_failed(message));
                    }
                };
            let (w, h) = cam.resolution();
            handle.invoke_mut(move |studio| studio.camera_started(name, w, h));
            let detector = engine
                .as_ref()
                .map(|e| e.detector.with_settings(&detection));
            while !stop.load(Ordering::Relaxed) {
                let frame = match cam.capture_frame() {
                    Ok(frame) => frame,
                    Err(err) => {
                        let message = format!("The camera stopped: {err:#}");
                        handle.invoke_mut(move |studio| studio.camera_failed(message));
                        break;
                    }
                };
                if busy.swap(true, Ordering::AcqRel) {
                    // The last frame is not on screen yet: skip this one rather than queue it.
                    continue;
                }
                let faces = match (&detector, live.load(Ordering::Relaxed)) {
                    (Some(detector), true) => detector
                        .detect_image(&frame)
                        .map(|out| frame_faces(&out.detections, frame.width(), frame.height()))
                        .unwrap_or_default(),
                    _ => Vec::new(),
                };
                let rgb = frame.to_rgb8();
                let frame = Arc::new(frame);
                handle.invoke_mut(move |studio| studio.camera_frame_ready(frame, rgb, faces));
            }
            let _ = cam.stop();
        });
    }

    /// Find faces in every frame, or stop.
    #[qslot(qml_name = "setCameraLive")]
    fn set_camera_live(&mut self, on: bool) {
        if let Some(camera) = &self.camera {
            camera.live.store(on, Ordering::Relaxed);
            self.camera_live = on;
            if !on {
                // Boxes from a frame already gone would read as live ones.
                self.camera_faces.clear();
                self.camera_frame_changed();
            }
            self.camera_changed();
        }
    }

    /// Add the frame on screen to the photos, held in memory.
    #[qslot]
    fn snapshot(&mut self) {
        let Some(frame) = self.camera_frame.clone() else {
            return self.toast("No camera frame yet".into(), String::new());
        };
        self.snapshots += 1;
        let name = PathBuf::from(format!("Camera {}.png", self.snapshots));
        let label = file_name(&name);
        self.note("info", format!("Snapshot added as {label}"));
        self.add_memory(name, frame);
    }

    /// Add the clipboard's image to the photos, held in memory.
    #[qslot]
    fn paste(&mut self) {
        let Some(image) = images::clipboard() else {
            return self.toast("The clipboard holds no image".into(), String::new());
        };
        self.pastes += 1;
        let name = PathBuf::from(format!("Pasted {}.png", self.pastes));
        let label = file_name(&name);
        self.note("info", format!("Pasted image added as {label}"));
        self.add_memory(name, Arc::new(DynamicImage::ImageRgba8(image)));
    }

    #[qslot(qml_name = "closeCamera")]
    fn close_camera(&mut self) {
        self.stop_camera();
        self.camera_open = false;
        self.camera_changed();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conflicts_counts_each_existing_name_of_a_selected_finished_face_once() {
        let out = std::env::temp_dir().join(format!("fcs-qt-conflicts-{}", std::process::id()));
        let _ = fs::remove_dir_all(&out);
        fs::create_dir_all(&out).unwrap();
        let mut studio = Studio::default();
        studio.settings = AppSettings::default();
        studio.settings.crop.quality_rules.quality_suffix = false;
        let ext = studio.settings.crop.output_format.extension();
        let entry = |uid, name: &str, status, selected: Vec<bool>, mapped: Option<&str>| Entry {
            uid,
            source: Source::File(PathBuf::from(name)),
            turn: Turn::default(),
            edit: None,
            rev: 0,
            status,
            size: (100, 100),
            faces: selected
                .iter()
                .map(|_| Face::manual(clamped_box((100, 100), 0.1, 0.1, 0.5, 0.5)))
                .collect(),
            selected,
            mapped: mapped.map(String::from),
        };
        studio.entries = vec![
            entry(1, "a.jpg", Status::Done, vec![true, false, true], None),
            entry(2, "b.jpg", Status::Queued, vec![true], None),
            entry(3, "c.jpg", Status::Done, vec![true], Some("emp42")),
        ];
        let touch = |name: String| fs::write(out.join(name), b"").unwrap();
        touch(format!("a_face_01.{ext}")); // selected: counts
        touch(format!("a_face_02.{ext}")); // not selected
        touch(format!("b_face_01.{ext}")); // not detected yet
        touch(format!("emp42.{ext}")); // the mapped name: counts
        let url = out.to_string_lossy().into_owned();
        assert_eq!(studio.conflicts(url.clone()), 2);

        // With suffixes, a_face_01 no longer clashes but a_face_03_lowq does; a mapped name
        // takes no suffix, so it is one file, not one per suffix.
        studio.settings.crop.quality_rules.quality_suffix = true;
        touch(format!("a_face_03_lowq.{ext}"));
        assert_eq!(studio.conflicts(url), 2);
        let _ = fs::remove_dir_all(&out);
    }

    #[test]
    fn name_filters_add_upper_case_patterns_only_where_dialogs_match_case() {
        assert_eq!(
            name_filter("Images", &["jpg", "heic"], false),
            "Images (*.jpg *.heic)"
        );
        assert_eq!(
            name_filter("Images", &["jpg", "heic"], true),
            "Images (*.jpg *.heic *.JPG *.HEIC)"
        );
        let studio = Studio::default();
        assert_eq!(studio.image_filter.contains("*.HEIC"), DIALOGS_MATCH_CASE);
        assert_eq!(studio.mapping_filter.contains("*.CSV"), DIALOGS_MATCH_CASE);
    }

    #[test]
    fn a_bare_save_name_takes_the_suffix_and_a_named_extension_is_kept() {
        let mut studio = Studio::default();
        let mut suffixed = |url: &str, suffix: &str| studio.with_suffix(url.into(), suffix.into());
        assert_eq!(
            suffixed("file:///tmp/rapport%20%C3%A9", "csv"),
            "file:///tmp/rapport%20%C3%A9.csv"
        );
        assert_eq!(
            suffixed("file:///tmp/report.json", "csv"),
            "file:///tmp/report.json"
        );
        assert_eq!(
            suffixed("file:///tmp/a.b/report", "txt"),
            "file:///tmp/a.b/report.txt"
        );
        assert_eq!(suffixed("file:///tmp/report", ""), "file:///tmp/report");
    }

    /// tests/qml's mock Studio serves the real factory settings, presets and shapes, so the QML
    /// tests see the data the app does. Rewrite it with FCS_UPDATE_QML_FIXTURE=1.
    #[test]
    fn the_qml_test_fixture_matches_a_fresh_studio() {
        let mut studio = Studio::default();
        studio.settings = AppSettings::default();
        studio.sync_settings();
        let data = json!({
            "settings": studio.settings_json,
            "presets": studio.presets,
            "shapes": studio.shapes,
            // Case-matching filters are a platform detail: the fixture is the same everywhere.
            "imageFilter": name_filter("Images", fcs_utils::SUPPORTED_IMAGE_EXTENSIONS, false),
            "mediaFilter": name_filter("Photos and videos", &media_extensions(), false),
            "mappingFilter": name_filter("Mapping files", MAPPING_EXTENSIONS, false),
            "version": studio.version,
        });
        // Outlines come from sin and cos, whose last digits differ between platforms' libms.
        fn rounded(value: Value) -> Value {
            match value {
                Value::Number(n) if n.is_f64() => {
                    json!((n.as_f64().unwrap_or_default() * 1e4).round() / 1e4)
                }
                Value::Array(items) => Value::Array(items.into_iter().map(rounded).collect()),
                Value::Object(map) => {
                    Value::Object(map.into_iter().map(|(k, v)| (k, rounded(v))).collect())
                }
                other => other,
            }
        }
        let data = rounded(data);
        let text = format!(
            "// Generated by studio::tests::the_qml_test_fixture_matches_a_fresh_studio;\n\
             // FCS_UPDATE_QML_FIXTURE=1 rewrites it.\n\nvar data = {};\n",
            serde_json::to_string_pretty(&data).unwrap()
        );
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/qml/fixture.js");
        if std::env::var_os("FCS_UPDATE_QML_FIXTURE").is_some() {
            fs::write(&path, &text).unwrap();
        }
        let committed = fs::read_to_string(&path)
            .unwrap_or_default()
            .replace("\r\n", "\n");
        assert!(
            committed == text,
            "{} is stale; rerun with FCS_UPDATE_QML_FIXTURE=1",
            path.display()
        );
    }

    /// Studio.qmltypes is written by hand (qtbridge emits no type info) and qmllint only warns
    /// about members it does not know, so nothing else notices when the two drift apart.
    #[test]
    fn the_qmltypes_file_matches_the_qobject_impl() {
        use std::collections::{BTreeSet, HashMap};

        fn qml_type(rust: &str) -> &'static str {
            match rust {
                "bool" => "bool",
                "i32" => "int",
                "f64" => "double",
                "String" => "QString",
                "Value" => "QVariant",
                "Vec<Value>" => "QVariantList",
                "Vec<String>" => "QStringList",
                other => panic!("no QML type for {other}: add it here"),
            }
        }
        fn camel_case(snake: &str) -> String {
            let mut words = snake.split('_');
            let first = words.next().unwrap_or_default().to_owned();
            words.fold(first, |mut out, word| {
                let mut chars = word.chars();
                if let Some(head) = chars.next() {
                    out.extend(head.to_uppercase());
                    out.push_str(chars.as_str());
                }
                out
            })
        }

        // Both sides become lines like "method conflicts(folderUrl: QString): int".
        let src = include_str!("studio.rs");
        let src = src.split("#[cfg(test)]").next().unwrap();
        let fields: HashMap<&str, &str> = src
            .split_once("pub struct Studio {")
            .unwrap()
            .1
            .split_once("\n}")
            .unwrap()
            .0
            .lines()
            .filter_map(|line| line.trim().strip_suffix(',')?.split_once(": "))
            .collect();
        let flat = src.split_whitespace().collect::<Vec<_>>().join(" ");
        let mut signals = HashMap::new();
        let mut ours = BTreeSet::new();
        for (attr, kind) in [("#[qsignal", "signal"), ("#[qslot", "method")] {
            for chunk in flat.split(attr).skip(1) {
                let (args, rest) = chunk.split_once(']').unwrap();
                let (head, ret) = rest
                    .split(['{', ';'])
                    .next()
                    .unwrap()
                    .split_once(')')
                    .unwrap();
                let (name, params) = head
                    .trim()
                    .strip_prefix("fn ")
                    .unwrap()
                    .split_once('(')
                    .unwrap();
                let qml = args
                    .split_once("qml_name = \"")
                    .map_or(name, |(_, rest)| rest.split('"').next().unwrap());
                let params: Vec<String> = params
                    .split(',')
                    .map(str::trim)
                    .filter(|param| !param.is_empty() && !param.ends_with("self"))
                    .map(|param| {
                        let (name, ty) = param.split_once(": ").unwrap();
                        format!("{}: {}", camel_case(name), qml_type(ty))
                    })
                    .collect();
                let ret = ret
                    .trim()
                    .strip_prefix("-> ")
                    .map_or(String::new(), |ty| format!(": {}", qml_type(ty)));
                ours.insert(format!("{kind} {qml}({}){ret}", params.join(", ")));
                if kind == "signal" {
                    signals.insert(name, qml);
                }
            }
        }
        for chunk in flat.split("qproperty!(").skip(1) {
            let parts: Vec<&str> = chunk
                .split_once(");")
                .unwrap()
                .0
                .split(',')
                .map(str::trim)
                .collect();
            let member = parts
                .iter()
                .find_map(|p| p.strip_prefix("Member = "))
                .unwrap();
            let change = match parts.iter().find_map(|p| p.strip_prefix("Notify = ")) {
                Some(signal) => format!("notify {}", signals[signal]),
                None if parts.contains(&"Constant") => "constant".into(),
                None => String::new(),
            };
            let name = parts[0].trim_matches('"');
            ours.insert(format!(
                "property {name}: {} {change}",
                qml_type(fields[member])
            ));
        }

        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/fcs_qt/Studio.qmltypes");
        let text = fs::read_to_string(&path).unwrap();
        let quoted = |line: &str, key: &str| {
            let (_, rest) = line.split_once(&format!("{key}: \""))?;
            rest.split('"').next().map(str::to_owned)
        };
        let mut theirs = BTreeSet::new();
        let mut block: Option<(&str, String, String, Vec<String>)> = None;
        for line in text.lines().map(str::trim) {
            if line.starts_with("Property {") {
                let change = match quoted(line, "notify") {
                    Some(signal) => format!("notify {signal}"),
                    None if line.contains("isPropertyConstant: true") => "constant".into(),
                    None => String::new(),
                };
                let (name, ty) = (quoted(line, "name").unwrap(), quoted(line, "type").unwrap());
                theirs.insert(format!("property {name}: {ty} {change}"));
                continue;
            }
            for (open, kind) in [("Signal {", "signal"), ("Method {", "method")] {
                if line.starts_with(open) {
                    block = Some((kind, String::new(), String::new(), Vec::new()));
                }
            }
            let Some((kind, name, ret, params)) = block.as_mut() else {
                continue;
            };
            if line.starts_with("Parameter {") {
                let (name, ty) = (quoted(line, "name").unwrap(), quoted(line, "type").unwrap());
                params.push(format!("{name}: {ty}"));
                continue;
            }
            if let Some(found) = quoted(line, "name") {
                *name = found;
            }
            if let Some(ty) = quoted(line, "type") {
                *ret = format!(": {ty}");
            }
            if line.ends_with('}') {
                theirs.insert(format!("{kind} {name}({}){ret}", params.join(", ")));
                block = None;
            }
        }

        let only_rust: Vec<_> = ours.difference(&theirs).collect();
        let only_qmltypes: Vec<_> = theirs.difference(&ours).collect();
        assert!(
            only_rust.is_empty() && only_qmltypes.is_empty(),
            "{} is out of step with studio.rs\nonly in studio.rs: {only_rust:#?}\nonly in Studio.qmltypes: {only_qmltypes:#?}",
            path.display()
        );
        assert!(ours.len() > 50, "parsed only {} members", ours.len());
    }
}
