<p align="center">
  <img src="assets/app_logo.svg" alt="Face Crop Studio logo" width="160">
</p>

<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/readme-title-dark.svg">
    <img src="docs/diagrams/readme-title-light.svg" alt="Face Crop Studio" height="44">
  </picture>
</h1>

<p align="center">
  GPU accelerated face detection and cropping software built in Rust.<br>
  🌐 <a href="https://facecropstudio.com">facecropstudio.com</a>
</p>

<div align="center">

![Rust](https://img.shields.io/badge/rust-2024-orange?logo=rust)
[![Qt](https://img.shields.io/badge/Qt-6.10%2B-41CD52?logo=qt&logoColor=white)](fcs-qt/README.md)
![WESL](https://img.shields.io/badge/WESL-GPU%20Compute-blue?logo=webgpu)
[![Lean](https://img.shields.io/github/actions/workflow/status/gregorycarnegie/face-crop-studio/lean.yml?branch=master&event=push&label=Lean%20%C2%B7%20Formal%20Proofs)](tools/verification/README.md)
[![Verus](https://img.shields.io/github/actions/workflow/status/gregorycarnegie/face-crop-studio/verus.yml?branch=master&event=push&label=Verus%20%C2%B7%20Verified%20Rust)](tools/verus/README.md)
[![CUDA](https://img.shields.io/badge/CUDA-Experimental-76B900?logo=nvidia)](docs/CUDA.md)
[![SCRFD-80k](https://img.shields.io/badge/SCRFD-80k-purple)](tools/dataset/docs/SCRFD_80K.md)
![License](https://img.shields.io/badge/code-MIT%20OR%20Apache--2.0-green)
[![Models](https://img.shields.io/badge/models-CC%20BY%204.0-green)](models/README.md#licence)
[![CI](https://github.com/gregorycarnegie/face-crop-studio/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/gregorycarnegie/face-crop-studio/actions/workflows/ci.yml)
[![Release](https://github.com/gregorycarnegie/face-crop-studio/actions/workflows/release.yml/badge.svg)](https://github.com/gregorycarnegie/face-crop-studio/actions/workflows/release.yml)

</div>

Face Crop Studio is a Rust workspace that wraps a face detector with deterministic cropping, quality analysis, enhancement, and export tooling. The project ships both a command-line workflow and a Qt Quick desktop application, backed by shared utilities for image processing, metadata handling, and configuration. Preprocessing runs on the CPU; inference and enhancement support both built-in CPU paths and GPU acceleration via wgpu/WGSL compute shaders.

The detector is **SCRFD-80k**, trained by this project on 80,000 CC BY 2.0 Open Images photographs, so the shipped weights carry no non-commercial restriction. It runs on WGSL compute shaders, falling back to a built-in Rust CPU graph. Neither detection nor eye refinement loads an ONNX Runtime library.

## Support this project

Face Crop Studio is free and open source. Prebuilt binaries are available at no cost from [GitHub Releases](https://github.com/gregorycarnegie/face-crop-studio/releases/latest).

If you find Face Crop Studio useful and would like to support its continued development, consider purchasing it through the [Microsoft Store](https://apps.microsoft.com/detail/9mv37q6frhwm). The Store version also offers convenient installation and automatic updates.

## Model comparison

A small detector, with a separate eye refiner for precise alignment. On **1,859 held-out
Open Images photographs** containing **4,597 annotated face boxes**, SCRFD-80k was
competitive with the RetinaFace ResNet-34 weights found in FaceCropJet, at a fraction
of the model size and CPU inference cost.

![Detection recall across annotation-mismatch budgets, and paired eye-line error for SCRFD-80k, public SCRFD-500M and RetinaFace R34](docs/benchmarks/model-comparison.png)

At an equal budget of 0.1 annotation-unmatched detections per image:

| Detector | Annotated face recall | Median CPU time / image | Detector weights |
|---|---:|---:|---:|
| **Face Crop Studio SCRFD-80k** | **76.9%** | **12.2 ms** | **2.55 MB** |
| RetinaFace R34 (FaceCropJet weights) | 73.9% | 115.6 ms | 88.50 MB |
| Public SCRFD-500M | 68.8% | 11.2 ms | 2.52 MB |

On the **same 1,318 faces** found by all three detectors, SCRFD-80k plus the eye refiner
achieved **1.18° median eye-line error**, versus **1.81°** for RetinaFace and **2.02°** for
public SCRFD-500M. **94.1%** of refined eye lines were within 5° of the hand-clicked
labels. Refinement added a median **1.49 ms per face** in this benchmark.

On **COCO 2017**, which none of the three models trained on (23,883 hand-labelled faces,
with the same thresholds), SCRFD-80k found the most faces with eyes at least 8 px apart:
84.8%, against 78.3% for RetinaFace. But it also fired about five times as often on photos
with no people in them, mostly on animals and round objects like clocks. At equal
false-positive rates, RetinaFace found the most faces and SCRFD-80k the fewest. With the
eye refiner, SCRFD-80k still had the lowest eye-line error, at 2.03° median.

> **Scope:** These are model benchmarks using ONNX Runtime on the same CPU at 640 × 640,
> not timings of either finished application or the built-in Rust/WGSL engines.
> Unmatched detections include real faces missing from the annotations, so the Open Images
> ranking is provisional. Those held-out images share the Open Images domain used for
> SCRFD-80k training, and on COCO the ranking at equal false-positive rates reverses.

[Full results, hardware, methodology and model hashes](docs/MODEL_COMPARISON.md).

## Crates

- **`fcs-base`** – The foundation the detector and the app share: the `wgpu` device, buffer pool and profiler, the experimental CUDA runtime, telemetry, colours, points, CPU resizing, data-file paths, and the detection and GPU settings. Decodes and encodes no image files.
- **`fcs-core`** – Loads the detector, decodes its outputs, and implements the crop calculation logic. Holds the WGSL and pure-Rust CPU inference engines (see `ARCHITECTURE.md` for details). Depends on `fcs-base` alone.
- **`fcs-ort`** – Development-only ONNX Runtime oracle for parity tests and benchmarks; excluded from application dependencies and release packages.
- **`fcs-utils`** – The app layer over `fcs-core` and `fcs-base`: image loading, configuration structs, Laplacian-variance quality scoring, enhancement pipeline (CPU and GPU paths with 6 WGSL compute shaders), and output encoders with metadata support.
- **`fcs-mapping`** – Tabular ingestion for the batch mapping workflow: reads CSV, Excel, Parquet, and SQLite tables into source-image/output-name pairs. Standalone — it depends on no other workspace crate.
- **`fcs-video`** – Video frames for cropping: a small decoder over a statically linked FFmpeg 9.1 (pinned in `fcs-video/vcpkg.json`, built by `tools/build-ffmpeg.zig`), picking frames by time, frame number, interval or all of them.
- **`fcs-cli`** – Command-line frontend aimed at batch processing and automation with optional GPU acceleration (auto-detected, with fallback to CPU). Shares one GPU context across enhancement and shape-mask work in a batch. Example invocations are documented in `docs/cli_recipes.md`.
- **`fcs-qt`** – Qt Quick desktop app (through Qt Bridge for Rust) with live preview, crop adjustments, enhancements, undo, and batch export. Not a workspace member, since it needs Qt 6.10+: building, testing and packaging are in `fcs-qt/README.md`. Replaced the egui app (`fcs-gui`) in 3.0.

## Architecture Diagrams

High-level views of how the workspace fits together. Each image links to its editable
[`.drawio`](docs/diagrams/) source for editing in [draw.io](https://www.drawio.com/).

<p align="center">
  <a href="docs/diagrams/workspace-architecture.drawio"><img src="docs/diagrams/workspace-architecture.drawio.svg" alt="Workspace architecture: CLI and GUI entry points, shared detection, mapping and image-processing crates, development-only ONNX Runtime oracle, and external dependencies" width="900"/></a><br/>
  <sub><strong>Workspace architecture</strong> - crate dependency layers and the key modules in each crate.</sub>
</p>

<p align="center">
  <a href="docs/diagrams/detection-pipeline.drawio"><img src="docs/diagrams/detection-pipeline.drawio.svg" alt="Per-image detection and crop pipeline: load and orient the image, letterbox it, run SCRFD on WESL, the built-in CPU graph or opt-in experimental CUDA, decode and suppress detections, optionally refine the eyes on the CPU, and crop faces" width="900"/></a><br/>
  <sub><strong>Detection pipeline</strong> - per-image flow from image load through preprocessing, inference, postprocessing, and per-face cropping.</sub>
</p>

## Crop Features Overview

- **Preset sizing** – LinkedIn, Passport, Instagram, ID Card, Avatar, Headshot, plus an explicit “Custom” mode.
- **Face height targeting** – Configure how large the face should appear in the final crop (10–100%). The cropper preserves the requested aspect ratio and records any padding needed so crops can extend beyond the source image without distortion.
- **Padding colour control** – Empty pixels introduced by out-of-bounds crops, and the area outside a crop shape, are filled with a configurable colour (zero alpha keeps them transparent) (CLI `--crop-fill-color`, the app's colour picker). Black remains the default.
- **Positioning modes** – Center, Rule of Thirds, or fully custom offsets with keyboard nudges and undo/redo support.
- **Eye-line alignment** – Optionally rotates each crop so the subject's eyes sit level (CLI `--eye-line-align`, GUI toggle). A bundled 1.5 M-parameter refiner runs on the built-in Rust CPU engine. In the [paired model comparison](docs/MODEL_COMPARISON.md#eye-alignment), SCRFD-80k plus the refiner achieved 1.18° median eye-line error, with 94.1% of faces within 5° of hand-clicked ground truth. No ONNX Runtime library is needed; if the model is missing or incompatible, the detector's own points are used.
- **Quality automation** – Laplacian-variance scoring categorises crops into Low/Medium/High. Filters can auto-select the sharpest face, skip soft captures, and append quality suffixes.
- **Enhancement pipeline** – Optional post-crop adjustments (auto colour, exposure, brightness, contrast, saturation, sharpening, skin smoothing, red-eye removal, and face-anchored elliptical background blur) with both CPU (pure Rust) and GPU (WGSL compute shaders) implementations.
- **Camera RAW input** – DNG, CR2, CR3, NEF, ARW, RW2, ORF, RAF, SRW, PEF and [24 more extensions](https://github.com/gregorycarnegie/fcs-raw) decode with [fcs-raw](https://github.com/gregorycarnegie/fcs-raw), the project's own pure-Rust decoder, in both CLI and GUI, alongside the standard formats (PNG, JPEG, WebP, TIFF, BMP, AVIF, HEIC). Nikon High Efficiency NEFs open from the full-size JPEG the camera stores in them ([why](https://github.com/gregorycarnegie/fcs-raw/blob/main/docs/NIKON_HE.md)). A file it cannot read is skipped rather than crashing a batch.
- **Metadata & export** – Preserve, strip, or customise metadata. Exports support PNG, JPEG (with quality controls), WebP, TIFF, BMP, and AVIF.
- **Batch processing** – Both CLI and GUI support multi-image workflows with status tracking, filenames derived from templates, and quality-aware selection.
- **Clipboard & drag-and-drop import** – Drop/paste a single image to preview instantly, drop a folder/clipboard path list to enqueue its supported images for batch export, or drop CSV/XLSX/Parquet/SQLite tables to seed the mapping workflow.

## GPU Acceleration

The project includes comprehensive GPU acceleration via wgpu and WGSL compute shaders:

- **Enhancement shaders** – 6 WGSL compute pipelines: pixel adjustments (exposure/brightness/contrast/saturation), histogram equalization, Gaussian blur, bilateral filter (skin smoothing), background blur, and shape masking. Red-eye removal runs on the CPU in both paths. Both front-ends call the same runtime (`fcs_utils::EnhancementRuntime`), which falls back to the identical CPU pipeline when no GPU is available.
- **Custom inference** – Full GPU implementation of the detector in WGSL (Conv2D, pooling, add, upsample, activations), measured within about 1e-05 of ONNX Runtime on one input; the parity tests gate at 2e-3 (CPU graph) and 5e-3 (GPU). It exists so detection works with no external runtime, **not** because it is faster: measured, the two are a tie (`docs/ENGINE_SPEED.md`).
- **GPU contexts** – The CLI and the desktop app each open a single `wgpu` context and share it across detection, enhancement, and shape masking.
- **Auto-detection** – Both CLI and GUI automatically detect GPU availability and fall back to CPU when necessary. `--no-gpu` (or **CPU** under the app's **Output → Processing**) keeps enhancement *and* detection on the CPU.

**Experimental CUDA Rust:** on compatible NVIDIA GPUs on Windows and Linux,
choose **CUDA** under the app's **Output → Processing** and confirm the warning, or pass
`--experimental-cuda` to the CLI. It is off by default, requires compute capability 8.0+
and a compatible NVIDIA driver, and accelerates detection, enhancement and crop masking. Unsupported hardware
cannot enable it; CUDA initialization errors are reported explicitly. macOS and other GPU
vendors continue using the standard WESL/CPU paths. See [the CUDA experiment notes](docs/CUDA.md)
for driver requirements, testing, and rebuilding the Rust kernels.

### Batch worker threads

The timings below are historical measurements. The SCRFD sweep used the ONNX Runtime
application backend in 1.9.0, before it became a development-only oracle; it does not
measure the current built-in CPU and WGSL batch paths.

Batch detection runs through Rayon, which defaults to one worker per *logical*
processor. On the GPU path that overshoots: only the GPU dispatches serialise,
but the work around them — JPEG decode, RGBA conversion, PNG encode — is
CPU-bound, and past a point the extra workers contend rather than help.

Measured on 968 images (Ryzen 9 7950X, 16 cores / 32 threads, RTX 4090):

| Rayon threads | 4 | 8 | 12 | 16 | 20 | 24 | 32 |
|---|---|---|---|---|---|---|---|
| Wall clock | 15.6 s | 11.5 s | 11.4 s | 11.6 s | 12.8 s | 13.0 s | 14.0 s |

Throughput was flat from 8 to 16 and fell away above the physical core count,
so Rayon's default of 32 cost about 17% on this machine.

That stopped being true once the batch path got about 2.4x faster, and
experiment 60 measured the default winning every alternated pair against 16 by
about 12% (32 threads at 7.85 s against 8.9 s).

**It has now inverted a second time.** Re-measured on 2026-09-21 with SCRFD in
place of YuNet, same 1239 images, warm, order alternated:

| Rayon threads | 1 | 4 | 8 | 16 | 32 (default) |
|---|---|---|---|---|---|
| Wall clock | 54.8 s | 17.0 s | 11.5 s | **10.14 / 10.55 s** | 10.87–11.05 s |

16 now wins both alternated pairs by 5–8%. It is not the atomic write added in
2.0: with nothing written at all, 16 threads take 8.79 s against 32 at 9.73 s,
so the change is in the detection path — which is precisely the part that was
replaced.

Two measurements in a row have reversed this ranking as soon as the work around
it changed, which is the real lesson: treat any number here as describing the
build it was taken on. The wider finding is that batch scaling is poor whichever
you pick — 5.4x on 16 physical cores, about 34% efficiency — and
`docs/ENGINE_SPEED.md` records what has been ruled out as the cause.

`RAYON_NUM_THREADS` still overrides the default if a particular machine wants
something else. No automatic cap is applied, and the case for one is weaker than
it was: the figure that looked stable across two measurements moved as soon as
the surrounding work changed, and "physical cores" is not a meaningful number on
hybrid CPUs, where performance and efficiency cores are not interchangeable.

For comparison, the same sweep on the CPU path: 40.4 s at 4 threads, 18.4 s at
8, 14.6 s at 16, 14.4 s at 32 — the GPU path is ahead at every thread count,
by the widest margin (2.5x) on the fewest cores.

### Requirements

- **Hardware**: Vulkan 1.2+, DirectX 12, or Metal-capable GPU.
- **Drivers**: Up-to-date graphics drivers (NVIDIA 530+, AMD 23.x+, Intel 31.x+).
- **Fallback**: System automatically falls back to CPU if no compatible adapter is found.

## Faces from Video

Give the CLI a video as `--input` and say which frames to take; each is detected and cropped
like a photo, and named with its time and frame number:

```powershell
fcs-cli --input clip.mp4 --crop --output-dir faces --at 1:23.5,95   # the frames showing then
fcs-cli --input clip.mp4 --crop --output-dir faces --every 2.5      # one each 2.5 s
fcs-cli --input clip.mp4 --crop --output-dir faces --frames 0,3600  # frame numbers
fcs-cli --input clip.mp4 --crop --output-dir faces --all-frames
# -> faces/clip_t00-01-23.500_f002505_face1.png ...
```

Without a frame flag it takes one frame a second. In the desktop app, drop or open a video and
pick the frames in the dialog that follows. Frame numbers count from 0 at the video's frame
rate. Phone videos are turned upright by their rotation metadata.

## Mapping-driven Workflows

- **Source->Output mappings** - Import CSV/TSV, Excel (XLS/XLSX), Parquet, or SQLite datasets via the CLI with --mapping-file, column selectors, and header/sheet/delimiter/query options.
- **Live preview in the GUI** - Use the **Mapping** tab to choose a file, pick the photo and name columns, and check the first rows and how many queued photos match.
- **Batch-aware overrides** - Batch exports respect mapping-provided output names (including nested folders) while still falling back to the existing naming template when no mapping is configured.

## Supported Architectures

Official release binaries are built for:

| Platform | Architecture | Artifacts |
|----------|--------------|-----------|
| Windows | x86_64 | MSI, EXE installer, portable ZIP, Microsoft Store |
| macOS | aarch64 (Apple Silicon) | DMG (`.app` bundle, GUI only) |
| Linux | x86_64 | AppImage, `.deb` |
| Linux | arm64 | AppImage, `.deb` |

Every architecture is built natively — there is no cross-compilation in the release pipeline.

**Windows on Arm** uses the x86_64 build under emulation; there is no native Windows arm64 binary yet. The former `tract-linalg` build blocker was removed with that dependency, but native Windows arm64 builds, dependencies, and installers still need validation. Linux arm64 is built natively.

All x86_64 binaries are compiled for the `x86-64-v3` microarchitecture level (AVX2/FMA — Intel Haswell 2013+ or AMD Excavator 2015+). Older CPUs need a local build with `-C target-cpu=x86-64` (edit `.cargo/config.toml`). arm64 binaries use the base AArch64 target, which already includes NEON and FMA. Intel Macs (x86_64) are not shipped as binaries but build from source.

The Windows MSI, NSIS installer, and Store package currently ship x86_64 binaries only.

## Prerequisites

- **Rust 1.100.0**: Matches the workspace minimum Rust version and the CI/release toolchain.
- **NASM**: You must have [NASM](https://www.nasm.us/) installed and added to your system `PATH` to build the project.

## Installation (Windows)

For convenient installation and automatic updates, use the [Microsoft Store](https://apps.microsoft.com/detail/9mv37q6frhwm). Free manual installation packages are also available from [GitHub Releases](https://github.com/gregorycarnegie/face-crop-studio/releases/latest):

1. Download either:
   - `face-crop-studio-windows-x86_64.msi` (enterprise installer), or
   - `face-crop-studio-windows-x86_64-setup.exe` (installer), or
   - `face-crop-studio-windows-x86_64.zip` (portable package),
   plus `SHA256SUMS-windows-x86_64.txt` from the GitHub Release page.

   Windows-on-Arm devices use these same x86_64 downloads and run them under emulation.
2. Verify checksum in PowerShell:

   ```powershell
   Get-FileHash .\face-crop-studio-windows-x86_64.msi -Algorithm SHA256
   Get-FileHash .\face-crop-studio-windows-x86_64.zip -Algorithm SHA256
   ```

3. Confirm it matches the hash in `SHA256SUMS-windows-x86_64.txt`.
4. If you downloaded the MSI, install with `msiexec /i face-crop-studio-windows-x86_64.msi`.
5. If you downloaded the EXE installer, run `face-crop-studio-windows-x86_64-setup.exe`.
6. If you downloaded the zip, extract it to a folder of your choice.
7. Run:
   - `fcs-qt.exe` for the desktop app
   - `fcs-cli.exe --help` for CLI usage

The release package includes `models/scrfd80k_500m_640.onnx` by default, so detection works out-of-the-box without manually selecting a model path.

### Microsoft Store

The Store listing ships an x86_64 `.msixbundle` (see the Windows-on-Arm note above). It carries the same two binaries as the other packages — the GUI plus `fcs-cli`, which the package registers as an execution alias so it works from any terminal without a PATH edit.

Store builds are packaged as full-trust desktop apps, so file access behaves exactly like the MSI and ZIP installs: batch mode can walk any directory you point it at, with no MSIX container restrictions.

## Screenshots

<p align="center">
  <a href="screenshots/gui-main.png"><img src="screenshots/gui-main.png" alt="Face Crop Studio desktop app: a queue of six photos, a portrait with its detected face and crop outline, the crop settings, a preview of the cropped face, and the export button" width="900"/></a><br/>
  <sub><strong>Desktop app</strong> - photo queue, detected face with its crop outline, crop settings, preview, and export.</sub>
</p>

<div align="center">

<table>
  <tr>
    <td width="33%" align="center" valign="top">
      <a href="screenshots/gui-crop-config.png"><img src="screenshots/gui-crop-config.png" alt="Crop tab showing the size presets, aspect ratio, width and height, and a preview of the cropped face" width="240"/></a><br/>
      <sub><strong>Crop setup</strong><br/>Size presets, aspect ratio, exact size, and a live preview.</sub>
    </td>
    <td width="33%" align="center" valign="top">
      <a href="screenshots/gui-enhancement.png"><img src="screenshots/gui-enhancement.png" alt="Enhance tab with background blur turned on, exposure, brightness, contrast and saturation sliders, and the preview showing the blurred background" width="240"/></a><br/>
      <sub><strong>Enhancement controls</strong><br/>Automatic fixes and colour sliders, previewed as you change them.</sub>
    </td>
    <td width="33%" align="center" valign="top">
      <a href="screenshots/gui-batch.png"><img src="screenshots/gui-batch.png" alt="Photo queue listing six photos with the number of faces found and selected in each" width="240"/></a><br/>
      <sub><strong>Photo queue</strong><br/>Faces are found as photos arrive; every selected face exports in one go.</sub>
    </td>
  </tr>
</table>

</div>

<details>
  <summary><strong>CLI automation example</strong></summary>
  <p align="center">
    <a href="screenshots/cli-example.png"><img src="screenshots/cli-example.png" alt="Terminal run of fcs-cli cropping one portrait: log lines, the detection JSON with face box, eye points and quality score, and the summary" width="900"/></a><br/>
    <sub>Batch-friendly CLI output with detection metadata, crop coordinates, quality scoring, and processing summary.</sub>
  </p>
</details>

### Workflow recordings

Animated walkthroughs of the main workflows. See
[screenshots/README.md](screenshots/README.md) for the recording checklist and
filenames; once the GIFs are added, uncomment the block below to publish them.

<!-- Uncomment once the workflow GIFs exist in screenshots/ (see screenshots/README.md):
<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="screenshots/workflow-detect-crop-export.gif"><img src="screenshots/workflow-detect-crop-export.gif" alt="Detect, crop, and export workflow" width="440"/></a><br/>
      <sub><strong>Detect → crop → export</strong></sub>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="screenshots/workflow-batch.gif"><img src="screenshots/workflow-batch.gif" alt="Batch queue and export workflow" width="440"/></a><br/>
      <sub><strong>Batch processing</strong></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="screenshots/workflow-enhance.gif"><img src="screenshots/workflow-enhance.gif" alt="Live enhancement adjustments" width="440"/></a><br/>
      <sub><strong>Enhancement (live preview)</strong></sub>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="screenshots/workflow-mapping.gif"><img src="screenshots/workflow-mapping.gif" alt="Mapping import workflow" width="440"/></a><br/>
      <sub><strong>Mapping import</strong></sub>
    </td>
  </tr>
</table>
-->

## Development Tasks

- `cargo check --workspace` – Fast type checking across all crates.
- `cargo test --workspace --all-features` – Run the full test suite (requires `models/scrfd80k_500m_640.onnx`; set `FCS_STRICT_TESTS=1` to fail rather than skip when it is missing).
- `cargo test -p fcs-core --test detection_accuracy -- --nocapture` – Score the shipped detector against human-drawn boxes on 60 held-out Open Images photographs (`fixtures/images/`). Fails if recall drops or unmatched detections rise, which the engine-parity tests cannot see.
- `cargo test -p fcs-utils --test python_parity` – Compare the Rust detector against the Python implementation it was ported from, on committed CC BY 2.0 fixtures. The only test here that checks this project against something it did not write; see `fixtures/oracle/ATTRIBUTION.md`.
- `cargo run -p fcs-cli -- --help` – View CLI options.
- `cargo run --release -p fcs-core --example engine_speed -- <image>` – What a detection costs, per engine (see `docs/ENGINE_SPEED.md`).
- `cargo run -p fcs-cli -- --input fixtures/ --gpu` – Run with explicit GPU acceleration.
- `cargo run -p fcs-cli -- --input fixtures/ --no-gpu` – Run with CPU-only mode.
- `cargo run -p fcs-cli -- --watch inbox/ --crop --output-dir out/` – Watch a folder and crop each image as it lands. Files already in `inbox/` are left alone; run the same command with `--input inbox/` to process those.
- `cargo run -p fcs-cli -- --input portraits/ --crop --eye-line-align --output-dir out/` – Crop with the eyes levelled in every output.
- `./fcs-qt/dev.ps1 run` (Windows) or `./fcs-qt/dev.sh run` – Launch the desktop app with default settings (auto-detects GPU); needs Qt, see `fcs-qt/README.md`.
- `cargo bench -p fcs-utils crop_enhance` – Measure the crop + enhancement micro-benchmark.
- `cargo fmt --all && cargo clippy --workspace -- -D warnings` – Formatting and linting hygiene. Note this only lints the platform you are on: code behind `#[cfg(target_os = ...)]` is invisible to the compiler everywhere else, which is why CI runs clippy on all three legs rather than just one. See [Cross-platform linting](#cross-platform-linting).

### Cross-platform linting

A local `cargo clippy` only sees the `cfg` blocks that your own platform
compiles. To lint another platform's branches without waiting for CI:

```sh
rustup target add x86_64-unknown-linux-gnu
cargo clippy --workspace --target x86_64-unknown-linux-gnu -- -D warnings
```

**Build scripts are the exception** — `build.rs` always compiles for the *host*,
so `--target` does not change which `cfg(windows)` branch it sees. A build script
can only be linted for another platform by invoking the driver on it directly:

```sh
clippy-driver --edition 2024 --target x86_64-unknown-linux-gnu \
    --crate-type bin --emit=metadata -o /tmp/probe.rmeta \
    -D warnings fcs-cli/build.rs
```

That will not resolve `winresource`, so it is only useful for the non-Windows
branches — which are exactly the ones a Windows developer cannot otherwise see.

### Test tooling

The extra runners are optional for day-to-day work but match what CI does:
`cargo install cargo-nextest cargo-llvm-cov cargo-mutants`.

- `cargo nextest run --workspace --all-features` – The suite as CI runs it. Add `--profile ci` for no fail-fast, one retry on flaky GPU adapter acquisition, and a five-minute hang timeout.
- `cargo nextest-fast` (or `cargo test-fast`) – The same suite without compiling fcs-core's examples, roughly halving the build after an fcs-core change. Aliases in `.cargo/config.toml`; CI still builds the examples, and doctests need `cargo test --workspace --doc`.
- `FCS_STRICT_TESTS=1 cargo nextest run --workspace --all-features` – Turn "model/fixture missing, skipping" into a hard failure. CI sets this so a broken asset path cannot masquerade as a green run; leave it unset on a fresh clone, where skipping is the correct behaviour.
- `cargo llvm-cov nextest --workspace --all-features --summary-only` – Line and region coverage. CI fails below 72% line coverage; pass `--fail-under-lines 72` to check the gate locally. Note that the nextest profile must travel via `NEXTEST_PROFILE`, because `--profile` on the command line belongs to `cargo-llvm-cov`.
- `cargo mutants -p fcs-core -j 4 --file postprocess.rs --file framing.rs` – Mutation testing: mutates the source and reports which changes no test caught, which is a sharper signal than coverage about where tests are missing. Results land in `mutants.out/missed.txt` (the gaps), `caught.txt`, and `unviable.txt` (mutants that did not compile). Feature selection and exclusions come from `.cargo/mutants.toml`. Don't use `--test-tool nextest` here: it runs each test in its own process, which defeats the shared GPU test context.

### Mutation testing

Most recent full run: 2026-10-14, all six crates, from commit `2a8c25e`.

| Crate | Mutants | Caught | Missed | Timed out | Score |
|---|---:|---:|---:|---:|---:|
| `fcs-utils` | 2,262 | 2,230 | 24 | 8 | 98.6% |
| `fcs-core` | 1,311 | 1,250 | 17 | 44 | 95.3% |
| `fcs-ort` | 47 | 45 | 2 | 0 | 95.7% |
| `fcs-cli` | 208 | 208 | 0 | 0 | 100% |
| `fcs-mapping` | 71 | 71 | 0 | 0 | 100% |
| `fcs-gui` | 48 | 48 | 0 | 0 | 100% |
| **Workspace** | **3,947** | **3,852** | **43** | **52** | **97.6%** |

Score is caught ÷ (caught + missed + timed out). A timed-out mutant made the suite hang, so a
test did notice it. Counting those as detected gives 98.9%. Mutants that did not compile are
left out.

The run's real gaps were fixed afterwards ([#7](https://github.com/gregorycarnegie/face-crop-studio/pull/7)). What is still missed is equivalent: a guard
that only skips a no-op, OR vs XOR on disjoint flag bits, a symmetric kernel, or a
performance-only code path that produces the same output. The rest is code that only compiles
on another platform: the two `fcs-ort` mutants are Unix-only and are caught in WSL, and three
`fcs-utils` mutants are macOS-only.

A full run is not in CI: every mutant is a fresh incremental rebuild, and the whole workspace
takes about 32 hours at `-j 4`, or 13 at `-j 8` on an idle 16-core machine. Instead, every pull
request that touches Rust runs `cargo mutants --in-diff` on just the lines it changed
(`.github/workflows/mutants.yml`), and a missed mutant fails it.
Above `-j 4`, check `unviable.txt` against the logs: a build that runs out of memory is
recorded as unviable, not missed. For day-to-day work, run it against a couple of files at a time.

## Configuration

- Settings persist to `config/gui_settings.json`. The GUI saves changes automatically, and the CLI now reads the same file by default when `--config` is omitted, keeping detection, crop, and enhancement settings in sync across surfaces.

## Diagnostics

- CLI: pass `--telemetry` (optionally `--telemetry-level trace`) to log scoped timings under the `fcs::lemetry` target. Use `--telemetry-level off` to disable timing logs for that run.
- GUI: turn on **Log stage timings** under **Output → Telemetry** to emit the same timing traces.

## Documentation

- [Architecture overview](ARCHITECTURE.md) – how the six workspace crates collaborate, including the GPU inference graph and development-only oracle.
- [Architecture diagrams](docs/diagrams/) – editable `.drawio` sources and SVG exports for the workspace and detection-pipeline diagrams shown above.
- [Contributing guide](CONTRIBUTING.md) – workspace layout and how to get from clone to a working build.
- [Changelog](CHANGELOG.md) – release history and notable changes.
- [CLI recipes](docs/cli_recipes.md) – common `fcs-cli` invocations for detection, cropping, filtering, and enhancement.
- [GUI crop guide](docs/gui_crop_guide.md) – walkthrough of the desktop crop workflow and keyboard shortcuts.
- [Nikon High Efficiency NEFs](https://github.com/gregorycarnegie/fcs-raw/blob/main/docs/NIKON_HE.md) – how HE and HE* files open without their patented sensor codec.
- [GPU research notes](docs/gpu_research.md) – design and implementation of the custom WGPU inference graph.
- [ONNX runtime options](docs/ONNX_RUNTIME_OPTIONS.md) – inference backend trade-offs and the chosen approach.
- [Model comparison](docs/MODEL_COMPARISON.md) – SCRFD-80k and the eye refiner against public SCRFD-500M and the RetinaFace R34 weights found in FaceCropJet.
- [Performance guide](docs/PERFORMANCE.md) – performance profile and optimization notes.
- [OpenCV parity snapshot](docs/parity_report.md) – detection/crop parity against the OpenCV reference.
- [Release runbook](docs/release_runbook.md) – the Windows-first release process.

## Licence

The code is dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your
option. The two trained models in [`models/`](models/README.md) are licensed separately under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): reuse them freely, including
commercially, as long as you credit Face Crop Studio. See [models/README.md](models/README.md#licence)
for the credit line.
