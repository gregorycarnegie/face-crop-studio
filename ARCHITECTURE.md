# Architecture Overview

The Face Crop Studio workspace has six application crates and one development-only inference oracle. The desktop app, `fcs-qt`, sits beside it as a standalone crate, since it needs Qt.

```text
Root Cargo.toml
├── fcs-base     # GPU device and buffer pool, CUDA runtime, telemetry, resizing, detector settings
├── fcs-core     # Detection, cropping, presets, ONNX integration
├── fcs-ort      # Development-only ONNX Runtime oracle
├── fcs-mapping  # Tabular input mappings
├── fcs-video    # Video frame decoding over a statically linked FFmpeg 9.1
├── fcs-utils    # Shared config, quality scoring, enhancement & export helpers
└── fcs-cli      # Command-line entry point and batch automation

fcs-qt/          # Qt Quick desktop application (own Cargo.toml; not a member)
```

## How the Crates Talk

Dependencies point downward: the two front-ends depend on `fcs-core`,
`fcs-utils`, `fcs-video`, `fcs-mapping` and `fcs-base`; `fcs-utils` depends on `fcs-core`, and both sit on `fcs-base`, the
foundation that decodes no image files. `fcs-core` depends on `fcs-base` alone;
its tests and examples also use `fcs-utils`, as a dev-dependency. Nothing depends back up toward the front-ends, so
the detection/crop/enhance logic stays UI-agnostic and is exercised by both
surfaces (and the test suite) identically.

```mermaid
graph TD
    cli["fcs-cli<br/><i>batch automation, CLI flags</i>"]
    gui["fcs-qt<br/><i>Qt Quick desktop app</i>"]
    core["fcs-core<br/><i>SCRFD detection, crop geometry,<br/>two inference engines</i>"]
    utils["fcs-utils<br/><i>image loading, config, quality scoring,<br/>enhancement, export</i>"]
    base["fcs-base<br/><i>GPU device, CUDA runtime,<br/>telemetry, resizing, settings</i>"]
    mapping["fcs-mapping<br/><i>CSV/XLSX/Parquet/SQLite ingestion</i>"]
    video["fcs-video<br/><i>static FFmpeg 9.1 frame decoder</i>"]

    cli --> core
    cli --> mapping
    cli --> video
    cli -->|features: webcam| utils
    gui --> core
    gui --> mapping
    gui --> video
    gui -->|features: webcam| utils
    cli --> base
    gui --> base
    utils --> core
    utils --> base
    core --> base
```

| Crate | Depends on | Role |
|-------|------------|------|
| `fcs-base` | — | Foundation: the `wgpu` device, buffer pool and profiler, the CUDA runtime, telemetry, colours, points, CPU resizing, data-file paths, and the detection and GPU settings. |
| `fcs-utils` | `fcs-core`, `fcs-base` | App layer: image loading, config structs, Laplacian quality scoring, CPU+GPU enhancement, and output encoders. |
| `fcs-mapping` | — | Tabular ingestion: reads CSV, Excel, Parquet, and SQLite tables into source/output path pairs. Depends on nothing else in the workspace. |
| `fcs-video` | — | Video decoding: decodes upright RGBA frames by timestamp, frame index, interval, or full stream over statically linked FFmpeg 9.1. |
| `fcs-core` | `fcs-base` | Detection and geometry: WGSL and built-in CPU inference, decoding, `calculate_crop_region`. |
| `fcs-ort` | — | Development-only ONNX Runtime bindings for parity tests and benchmarks. |
| `fcs-cli` | `fcs-core`, `fcs-utils`, `fcs-base`, `fcs-mapping`, `fcs-video` | Synchronous batch front-end with GPU auto-detection and a shared detection/enhancement/shape-mask context. |
| `fcs-qt` | `fcs-core`, `fcs-utils`, `fcs-base`, `fcs-mapping`, `fcs-video` | Desktop front-end on Qt Quick (Qt Bridge for Rust); shares one GPU context across detection and enhancement, and runs detection and export on worker threads. Standalone crate. |

This document focuses on the crop calculation pipeline introduced in Phase 4 and extended through Phase 9.

## Data Flow

1. **Detection** – `FaceDetector` (in `fcs-core`) runs SCRFD on whichever engine is available, returning a `DetectionOutput` holding bounding boxes, landmarks, and confidence scores in the source image's own pixels.
2. **Crop Derivation** – `calculate_crop_region` in `fcs-core/src/framing.rs` transforms a detection into a `CropRegion` that can extend beyond the source image. The algorithm:
   - clamps the configured face-height percentage to `[1, 100]`,
   - derives a source height that will yield the requested face coverage once resized,
   - mirrors the output aspect ratio to compute the source width,
   - applies positioning logic (center, rule of thirds, custom offsets),
   - and records padding where the rectangle extends beyond the original image.
3. **Crop Extraction** – `crop_face_from_image` copies source pixels onto a padded canvas, optionally rotates to level the eyes, then resizes with the Lanczos3 kernel to the final output dimensions. This abstraction is reused by both the CLI and GUI.
4. **Enhancement & Quality** – `fcs-utils` kicks in next:
   - `apply_enhancements` runs the optional enhancement pipeline (auto color, exposure, contrast, saturation, unsharp mask, skin smoothing, red-eye removal, and background blur).
   - `estimate_sharpness` computes Laplacian variance to classify the crop as Low/Medium/High quality. These scores inform automation like `QualityFilter::select_best_index` and filename suffixing.
5. **Export** – `save_dynamic_image` encodes the image (PNG/JPEG/WebP/TIFF/BMP/AVIF), optionally injects metadata (original EXIF, crop configuration, quality metrics), and writes to disk.

The CLI stitches these steps together in synchronous code paths. The desktop app runs detection and export on worker threads, so the Qt Quick window stays responsive.

## Engine Selection

`ScrfdDetector::load_from` loads the built-in CPU graph and, when there is a GPU, the WGSL
compute kernels too. It times both on one input and keeps the faster, unless the CPU is less
than 25% ahead, and reports the result in the startup log (`SCRFD timed at load: ...`, then
`Detector: SCRFD-80k on wgsl-gpu` or `cpu-graph`). A discrete GPU keeps the job; an integrated
one loses it to the CPU graph, about three times faster there.
Both run the same 66-step graph over the same weights, read **by name** from
the export: `fcs-core/src/scrfd/topology.rs` is generated by `tools/dataset/export/scrfd_topology.zig`
and holds the step table, `scrfd/plan.rs` executes it on the CPU, `scrfd/gpu_plan.rs` on WGSL.

Reading weights by name is why the SCRFD exporter (first `export_scrfd.py`, now `export_scrfd.zig`,
which writes the graph itself) folds BatchNorm itself instead of letting torch's constant folding do it: torch renames the folded initializers to things like
`onnx::Conv_533`, and the built-in engines would then fail to find them. It also deduplicates
the `Identity` aliases torch emits for tensors that happen to be equal, which otherwise leave
biases with no initializer of their own.

Both engines agree with ONNX Runtime to about 1e-05; `fcs-core/tests/scrfd_parity.rs`
uses it as a development-only oracle. `fcs-utils/tests/python_parity.rs` checks the shipping
built-in path against saved Python detections on real photographs.

Eye refinement uses the fixed Rust CPU graph in `eye_refiner/native.rs`. The application
never loads ONNX Runtime, even when `ORT_DYLIB_PATH` is set. The library is retained only
as a dev-dependency for tests and benchmarks.

Release packages contain the CLI and desktop app binaries (with Qt beside the app) and the two model files, with no
ONNX Runtime library. `tools/verify_package.zig` runs the packaged CLI from an empty
working directory, checks detection, verifies changed eye coordinates, and requires an
exported aligned crop. Windows, macOS, AppImage staging, and extracted .deb packages
all use this check.

## Crop History & Undo/Redo

The desktop app keeps up to 50 undo steps per photo, each a snapshot of the photo's faces and their export selection (`UNDO_LIMIT`, `Studio::undo` and `redo` in `fcs-qt/src/studio.rs`).

## Benchmarks

`fcs-utils/benches/crop_enhance.rs` provides a Criterion micro-benchmark for the combined crop + enhancement pipeline. It generates a synthetic high-frequency region, runs `crop_face_from_image`, and immediately applies the enhancement stack. Use `cargo bench -p fcs-utils crop_enhance` to track latency when tuning algorithms.

### GPU Pipeline Architecture

```mermaid
graph TD
    HostImage[Host Image in RAM] --> Preprocess[CPU resize and top-left letterbox to 640x640]
    Preprocess --> Tensor[Normalised RGB CHW tensor]
    Tensor --> Upload[Upload input tensor]
    Upload --> GPU[WGSL graph: convolution, activation, add, pool, upsample]
    GPU --> Readback[Read back nine raw head maps]
    Readback --> Decode[CPU decode and non-max suppression]
    Decode --> Refine[Optional eye refinement on built-in CPU graph]
    HostImage --> Crop[CPU padded crop, eye-line rotation, Lanczos3 resize]
    Refine --> Crop
    Crop --> Enhance[Enhancement and shape mask: GPU with CPU fallback]
    Enhance --> Result[Finished crop in RAM]
    Result --> GUI[GUI Preview]
    Result --> Disk[Encode and atomically write export]
```

### Historical GPU vs CPU Performance

| Operation                      | CPU (Ryzen 5950X) | GPU (GTX 1080 Ti) | Speedup |
|--------------------------------|-------------------|-------------------|---------|
| Preprocessing (Quality Resize) | ~162 ms           | ~51 ms            | ~3.2x   |
| Inference (640x640)            | ~20 ms            | ~15 ms            | ~1.3x   |
| Enhancement (Full Pipeline)    | ~180 ms           | ~12 ms            | ~15x    |

*Note: GPU preprocessing was removed in 1.9.0. The transfer grows with the source image while
the saving does not, so it only won below about 2 MP (experiment 10) — and since the detector
started letterboxing internally, nothing called it at all. `docs/ENGINE_SPEED.md` has the
later 1.9.0 measurements: preprocessing was 42% of an ONNX Runtime detection on a 36 MP RAW.
The current preprocessing path runs on the CPU; these timings are not current-release benchmarks.*

### GPU Inference Determinism

Each shader invocation evaluates its loops in a fixed order, so there is no run-to-run float
wobble to absorb, and the WGSL path should be deterministic on a given adapter and driver.

**Measured on YuNet, not since re-measured.** Two rayon batch runs over the 1239-image reference
folder (RTX 4090, DX12) produced bit-identical detections, every score and box. The same folder
also showed GPU and CPU (`tract`) inference are *not* bit-identical to each other: 791 of 1239
images differed in the low bits of a score or box, and one borderline detection appeared on only
one path (1130 vs 1129). Both numbers describe a graph that no longer ships. The reasoning
carries over — SCRFD runs on the same ops — but the batch run has not been repeated.

The race that caused the original 1% variation is a property of the shared infrastructure and
does still apply: buffers released while a command encoder was still being built went straight
back to `GpuBufferPool`, so another worker could encode into memory the first submission still
referenced. `GpuBufferPool::execution_scope` fixed it. The YuNet test that guarded it went with
YuNet; `concurrent_gpu_inference_matches_sequential` in `fcs-core/tests/scrfd_parity.rs` now runs
SCRFD's graph across rayon workers and compares every head tensor bit for bit.

#### Duplicate suppression

IoU NMS at 0.4 (upstream SCRFD's own `test_cfg.nms.iou_threshold`), and nothing after it.

There used to be a second pass, `nms::dedup_close_centers`, dropping detections whose centres
sat within 50% of the larger box's longest edge. It existed for YuNet, whose stride-8/16/32
anchors could place boxes around one face overlapping too little for NMS to merge, and it only
ever ran on YuNet's decode path. It went with YuNet.

SCRFD also predicts at three strides, so the same reasoning could apply to it — but it has
never run with the pass, and every measurement in `tools/dataset/SCRFD_80K.md`, the 1239-image
batch, and the shipped 1.8.0 were all made without it. Adding it now would change measured
behaviour on no evidence. **Open question, not a settled one**: whether SCRFD produces
centre-duplicated boxes at a lowered confidence floor has not been measured.

## Testing Matrix

| Area                 | Location                               | Purpose                                         |
|----------------------|----------------------------------------|-------------------------------------------------|
| Crop edge cases      | `fcs-core/src/framing.rs`              | Property + unit tests for clamping, aspect ratio, offsets |
| Golden crop regions  | `fcs-core/tests/golden_crop_regions.rs` | Locks exact `CropRegion` output for representative scenarios |
| Face extraction      | `fcs-core/src/face_cropper.rs`         | Ensures resize dimensions match configuration   |
| Quality scoring      | `fcs-utils/src/quality.rs`             | Threshold bucketing, filters, suffix logic      |
| Enhancement pipeline | `fcs-utils/src/enhance.rs`             | Unit + pipeline parity tests                    |
| Full crop workflow   | `fcs-utils/tests/full_crop_workflow.rs` | Integration test from detection to export       |
| CLI scenarios        | `fcs-cli/tests/*.rs`                   | Snapshot, batch, naming, enhancement workflows  |
| Desktop app          | `fcs-qt/tests/qml`, `fcs-qt/packaging/e2e.ps1` | Screens against a mock Studio; the packaged app driven through UI Automation |

These layers give confidence that the crop calculation flow remains stable across both user interfaces while providing hooks to measure and iterate on performance.
