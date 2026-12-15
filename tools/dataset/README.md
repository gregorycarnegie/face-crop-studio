# Dataset tools and the native migration

The target is a Python-free toolkit, **including training**, not Zig launchers around Python.
The application and release packages already run without Python; this migration concerns the
offline tools used to prepare data, train, export and compare models.

## Layout and running a tool

| Folder | Holds |
| --- | --- |
| `data/` | Corpus fetching, eye labelling and label conversion |
| `train/` | The SCRFD and eye-refiner trainers, their CUDA regression tests and `run_curve.sh` |
| `export/` | ONNX exporters, the metadata stamper and the Rust step-table generator |
| `eval/` | Detector benchmarks, the release gate and diagnostics |
| `lib/` | Code the tools share: images, ONNX, ONNX Runtime, CUDA, checkpoints, SCRFD |
| `gpu/` | Training kernels and their committed PTX |
| `docs/` | Data card, training setup and experiment write-ups |
| `testdata/`, `vendor/` | Synthetic checkpoints and codec fixtures; the stb port |

Every tool is a step of `build.zig`, named after its file. Run them from the repository root;
paths in a tool's arguments are relative to the directory `zig build` starts in:

```sh
zig build --build-file tools/dataset/build.zig <tool> -Doptimize=ReleaseFast -- <args>
zig build --build-file tools/dataset/build.zig test                # CPU tests
zig build --build-file tools/dataset/build.zig test -Dtest-filter=lib.image   # one file's tests
zig build --build-file tools/dataset/build.zig test-cuda -Doptimize=ReleaseSafe   # NVIDIA GPU
zig build --build-file tools/dataset/build.zig -l                  # list the steps
```

`zig build` alone compiles every tool into `tools/dataset/zig-out/bin`. A new tool needs a
line in `build.zig`'s `tools` and one in `root.zig`.

## Completed ONNX tools

These use the same Zig **0.17.0** toolchain pinned in CI and have no third-party dependencies:

```sh
zig build --build-file tools/dataset/build.zig scrfd_topology -- models/scrfd80k_500m_640.onnx topology.rs
zig build --build-file tools/dataset/build.zig stamp_model_metadata -- scrfd model.onnx
zig build --build-file tools/dataset/build.zig stamp_model_metadata -- eye_refiner model.onnx

zig build --build-file tools/dataset/build.zig test -Dtest-filter=lib.onnx
zig build --build-file tools/dataset/build.zig test -Dtest-filter=export.scrfd_topology
zig build --build-file tools/dataset/build.zig test -Dtest-filter=export.stamp_model_metadata
```

The topology generator preserves the executor's one-based slots, named weights, fused ReLUs
and nine raw head outputs. Format its output with `rustfmt` before comparing with the
committed Rust table. It targets the existing folded SCRFD graph, not arbitrary ONNX networks.

The metadata stamper copies the graph and unknown fields byte for byte, keeps custom metadata,
replaces existing provenance keys, and writes through an atomic file replacement. It validates
protobuf framing, not ONNX operator semantics. The exporters still verify outputs against the
checkpoint after stamping; the standalone stamper expects an already valid ONNX model.
The `produced_by` metadata continues to name the exporters that actually produced the model.

Both exporters are Zig now and stamp the model in-process before verifying it, so the training
environment needs no Zig of its own: export from the host, pointing at the checkpoint.
Re-stamping retains the existing `produced_by` field; a new exporter sets its own provenance.

## Native checkpoint reader

`checkpoint.zig` now reads the existing refiner `.pt` and SCRFD `.pth` checkpoints directly,
including the optimizer state, without LibTorch or Python:

```sh
zig build --build-file tools/dataset/build.zig checkpoint -Doptimize=ReleaseFast -- checkpoint.pth > checkpoint.json
zig build --build-file tools/dataset/build.zig test -Dtest-filter=lib.checkpoint
```

The importable `load` function returns dictionaries, lists, tuples, scalar metadata, tensor
views and shared storages. `Tensor.floats` materialises a view in logical row-major order.
The CLI emits tagged JSON, including tensor hashes, source devices and dictionary attributes;
integer optimizer keys and tuples are retained rather than flattened into JSON strings/lists.
It reads the source file without modifying it or executing pickled objects.

Verified against PyTorch on the existing `eye_refiner_val.pt` (64 tensors) and SCRFD's
`epoch_100.pth` (446 tensors). Every logical tensor-byte hash, shape, stride, offset, storage
alias, source device, model attribute, optimizer field and scalar metadata matched. CI uses
the small synthetic archive in `testdata/`, including non-contiguous views and long memo IDs.

The supported format is the one those checkpoints use: protocol 2, stored PyTorch ZIP
members, float32/int64 storages and little-endian tensor data (also the legacy default when
the byte-order member is absent). Other protocols, storage types, compression methods and
Python globals fail explicitly. ZIP CRCs and tensor extents are checked; JSON reports have
depth and size limits to bound expansion through pickle aliases. This is a checkpoint data
reader, not a general Python pickle interpreter or a native training engine.

## Native eye-refiner export

`export_eye_refiner.zig` replaces the Python exporter. It loads the legacy checkpoint, exports
the graph itself, and checks ONNX Runtime against independent, unfused checkpoint inference
on a batch of three crops before atomically replacing the output. Missing runtimes, invalid
parameters, non-finite outputs and tolerance failures leave an existing output untouched.
It prints checkpoint selection statistics and retains the CC BY 4.0 attribution.

```sh
zig build --build-file tools/dataset/build.zig export_eye_refiner -Doptimize=ReleaseFast -- eye_refiner_val.pt out.onnx
zig build --build-file tools/dataset/build.zig test -Dtest-filter=lib.refiner
zig build --build-file tools/dataset/build.zig test -Dtest-filter=lib.ort
zig build --build-file tools/dataset/build.zig test -Dtest-filter=export.export_eye_refiner
```

Set `ORT_DYLIB_PATH` to an ONNX Runtime library, as for the Rust parity tests, or pass
`--ort <library>`. The native oracle requires API 24 or newer. Neither Python packages nor
LibTorch are needed. `--tolerance` retains the default `1e-5` maximum absolute error.
The supported model is the existing 112-pixel, width-32 architecture; incompatible checkpoints
fail explicitly. The exporter fixes the initializer names consumed by the Rust refiner,
retains the dynamic batch axis, and records `export_eye_refiner.zig` as the actual exporter.

The validation-selected real checkpoint passed the official ONNX checker and independent
PyTorch comparisons at batches 1, 3 and 5 (maximum error `1.79e-7`). CI exports the synthetic
`testdata/refiner.pt` on every native platform using the downloaded ONNX Runtime, without
Python. This does not regenerate or replace the shipped model or its published checksums.

## Images and the detector benchmark

`image.zig` imports the Zig port of stb's active codecs (`vendor/stb.zig`, MIT/public domain)
and reimplements OpenCV's fixed-point `resize` (INTER_LINEAR, INTER_AREA) and `warpAffine`.
JPEG, PNG and BMP decoding and JPEG/PNG encoding need no C source, headers or libc. build.zig
links libc on Unix, which the tools that load ONNX Runtime need for the dynamic loader:

```sh
zig build --build-file tools/dataset/build.zig detector_bench -Doptimize=ReleaseFast -- coco <data> <models> <cache>
zig build --build-file tools/dataset/build.zig test -Dtest-filter=lib.image
```

The port retains stb_image 2.30 / stb_image_write 1.16's scalar codec arithmetic from commit
`013ac3beddff3dbffafd5177e7972067cd2b5083`; `vendor/LICENSE` preserves the upstream licence.
Zig allocators own all codec storage. PNG compression uses `std.compress.flate`, so compressed
PNG bytes differ while decoded pixels stay exact. JPEG re-encoding can differ slightly from
the C build's floating-point contraction. The scalar port does not retain stb's SSE2/NEON
kernels; its throughput has not been benchmarked.

The original C decoder and the port produced identical RGB pixels on all 68 committed JPEG
photographs and 17 synthetic format fixtures. Native regression tests cover grayscale and
CMYK JPEG, progressive scans, packed/16-bit PNG, Adam7, transparency, BMP row orientation,
truncated input, invalid encoder dimensions and allocation-failure cleanup.

Against `cv2` 4.10 on Open Images photographs, given the same pixels: letterbox resizing,
halving, INTER_AREA and `warpAffine` are bit-identical; upscaling differs by one level on 0.02%
of values. Decoding is where the two differ: stb and libjpeg disagree on about 11% of values,
by up to 28 levels at sharp colour edges. EXIF orientation is applied as `cv2.imread` does.

`detector_bench.zig` replaces `detector_bench.py`. Re-scoring the existing COCO and Open Images
caches reproduces the Python tables character for character. Fresh detection on 150 COCO
images left every count above the frozen thresholds unchanged: no detection crossed a
threshold, scores moved by about 3e-4 and coordinates by about 0.1% of the box width.

`eval_refiner_vs_yunet.zig` and `refiner_contact_sheet.zig` replace their Python versions. They
run the checkpoint through the graph `export_eye_refiner.zig` builds, on ONNX Runtime, so torch
and a GPU are no longer needed. Against the Python versions on `eye_refiner_val.pt` and the
Open Images corpus: the paired comparison matches on all 1,382 faces in every share and count,
with the refiner's median angle error 1.17 against 1.18 degrees; the contact sheet picks the
same 10,880 faces and the same 40 worst pairs (one adjacent near-tie swapped), and its tiles
look identical.

`make_accuracy_fixtures.zig` replaces its Python version. Rebuilt into a scratch folder, it
chose the committed 60 images and wrote `ground_truth.json` and `ATTRIBUTION.md` identical to
the committed files (apart from the generator's own name), with the same image sizes and a
pixel-identical `test_pattern.png`; the JPEGs differ by 0.67 levels on average, the gap between
two encoders.

## Native SCRFD export, detection and evaluation

`export_scrfd.zig` replaces the Python exporter and needs neither torch nor mmdet. `scrfd.zig`
reads the architecture out of the checkpoint (channels, groups and block counts from the tensor
shapes; the wiring is mmdet's MobileNetV1 + PAFPN + SCRFDHead) and runs an independent forward
pass with BatchNorm unfolded. The exporter writes that program as an opset-11 graph, folds each
BatchNorm in float32 as numpy did, keeps every weight's checkpoint name, and refuses to write
unless ONNX Runtime matches the unfolded forward pass (default tolerance `1e-4`).

```sh
zig build --build-file tools/dataset/build.zig export_scrfd -Doptimize=ReleaseFast -- epoch_100.pth scrfd.onnx
zig build --build-file tools/dataset/build.zig scrfd_detect -Doptimize=ReleaseFast -- epoch_100.pth <images> out.json
zig build --build-file tools/dataset/build.zig eval_eye_error -Doptimize=ReleaseFast -- epoch_100.pth <openimages> --thresh 0.02
```

Exported from `work_dirs/oi80k/epoch_100.pth`, all 120 weights are bit-identical to the shipped
`scrfd80k_500m_640.onnx` and ONNX Runtime gives identical outputs; the official checker
passes. `scrfd_detect.zig` and `eval_eye_error.zig` run that in-memory export through
`Detector`; against the Python originals (torch on CUDA) they found the same 189 faces on 150
COCO images and matched the full eye-error sweep to within 0.1 points, three to eight times
faster without a GPU. The difference is stb decoding, as above.

CI exports the synthetic `testdata/scrfd.pt` and checks that `scrfd_topology.zig` regenerates
the committed `fcs-core/src/scrfd/topology.rs` from it, which pins the graph's wiring and weight
names to the plan the Rust engines run.

## Native eye-refiner training on the GPU

`train_eye_refiner.zig` replaces the PyTorch trainer. The network runs on an NVIDIA GPU through
the driver alone: `cuda.zig` loads `nvcuda.dll` / `libcuda.so.1` at run time, and the kernels
are Zig (`gpu/refiner_kernels.zig`), compiled by Zig's own NVPTX backend to the committed
`gpu/refiner_kernels.ptx`, which the driver JIT-compiles for the GPU present (compute
capability 8.0+). No CUDA toolkit, cuDNN, Python or torch. CI regenerates the PTX from the Zig
source and fails if the committed file differs.

```sh
zig build --build-file tools/dataset/build.zig train_eye_refiner -Doptimize=ReleaseFast -- --check
zig build --build-file tools/dataset/build.zig train_eye_refiner -Doptimize=ReleaseFast -- <openimages> --out eye_refiner.pt
```

The recipe is the PyTorch original's: the same image-level validation split (Python's
`random.Random(1234).shuffle` reproduced, giving the same 1,684 / 304 / 1,562 faces), the same
augmentation, smooth-L1 points plus 0.5 x (1 - cos) angle loss, training-mode BatchNorm with
PyTorch's momentum and unbiased running variance, PyTorch's default initialisation, AdamW under
OneCycleLR with its momentum cycling, selection on validation and one look at the test set.
Crops are cut on the CPU with OpenCV's warpAffine arithmetic (`image.zig`), in parallel.
It writes a PyTorch ZIP checkpoint (`checkpoint.save`) that `torch.load` reads with every key
matching, and that `export_eye_refiner.zig` exports and verifies; the checkpoint records
`trained_by`, which the export carries into its provenance.

`--check` verifies the GPU network without data: eval-mode output against `refiner.zig`'s CPU
reference (agreement 7e-8), training-mode gradients of every layer type against central finite
differences (36 of 36), and the loss gradient. A 300-epoch run takes 9.3 minutes on an RTX 4090.

Three native seeds against two PyTorch runs, on the test set with ground-truth boxes (the
checkpoint each run selected on validation):

| Run | Validation pick | Test angle median | Within 5 deg |
|---|---|---|---|
| PyTorch, shipped model | 1.20 deg, epoch 280 | 1.39 deg | -- |
| PyTorch, seed 1 | 1.22 deg, epoch 280 | 1.41 deg | 87.0% |
| Zig, seed 0 | 1.31 deg, epoch 290 | 1.51 deg | 87.6% |
| Zig, seed 1 | 1.34 deg, epoch 300 | 1.49 deg | 86.3% |
| Zig, seed 2 | 1.29 deg, epoch 270 | 1.40 deg | 88.5% |

On the paired YuNet-box comparison that the project reports, the Zig seed-0 checkpoint scores
1.24 deg median (92.1% within 5 deg, closer than YuNet on 78.8% of faces) against the shipped
model's 1.17 deg. So the native trainer lands about 0.07 deg behind PyTorch on the test set
(0.1 deg on validation), consistently across seeds. The cause is not identified: the recipe
matches line by line, and the remaining differences are stb rather than libjpeg decoding and
cuDNN's default TF32 convolutions. Training does not checkpoint optimiser or schedule state, so a run cannot be
resumed; it restarts. The shipped model is unchanged.

## Native SCRFD training

`train_scrfd.zig` replaces MMDetection's `tools/train.py` and the two configs it read
(`scrfd_fcs_500m.py`, `scrfd_fcs80k_500m.py`, retired; recover them from git history to rerun
the original pipeline). Their settings are its two recipes:

```sh
zig build --build-file tools/dataset/build.zig train_scrfd -Doptimize=ReleaseFast --     <openimages> <openimages>/labelv2_train_1988.txt --recipe curve --out work_dirs/curve_1988
zig build --build-file tools/dataset/build.zig train_scrfd -Doptimize=ReleaseFast --     <openimages> <openimages>/labelv2_train_all.txt --recipe 80k --out work_dirs/oi80k
```

`curve` is the label-count recipe (batch 8, 640 epochs, LR x0.1 at 440 and 544); `80k` is the
80,000-image run (batch 64, 100 epochs, steps at 69 and 85, ignore regions at IoF 0.5). Both
use SGD 0.01 with momentum 0.9 and weight decay 5e-4, 1,500 iterations of linear warm-up from
0.1%, and MMDetection's initialisation. `run_curve.sh` runs the four label-count sizes.
Checkpoints are MMDetection-shaped (`state_dict`, `meta`) plus the SGD momentum, so
`export_scrfd.zig` and `eval_eye_error.zig` read them and `--resume` continues a run.

### Checking SCRFD gradients

Run the following from the repository root with Zig and an NVIDIA driver. The test uses
the embedded training PTX and creates a temporary checkpoint from the trainer's seeded
initializer. It requires no dataset. For CPU-only checks see the [tools guide](../README.md#first-run).

```sh
zig build --build-file tools/dataset/build.zig test-cuda -Dtest-filter=train.check_scrfd_grads -Doptimize=ReleaseSafe
```

[The test](train/check_scrfd_grads.zig) runs two 128×128 inputs per batch, first with default
BatchNorm parameters and then with signed scales and nonzero offsets. It seeds all nine
output heads with random derivatives and compares every trainable tensor against a scalar
CPU backward pass with double-precision accumulation. The CPU uses saved forward values
and statistics so both passes see the same activations. This isolates backpropagation.
Use `train_scrfd --check CHECKPOINT` for forward and input parity. Loss construction and
optimizer updates are outside the gradient test. The loss gradients and the BatchNorm statistics
merge have CPU tests in [`gpu/scrfd_loss.zig`](gpu/scrfd_loss.zig) and
[`gpu/bn_stats.zig`](gpu/bn_stats.zig).

A non-finite value fails immediately. Both the L2 norm and the largest absolute component
of the difference must stay within `1e-5 + rtol * reference`, using the corresponding
CPU norm or peak. `rtol` is `1e-4`, except for BatchNorm scale gradients with zero offsets
(`3e-3`). In that case, a following depthwise convolution and normalization can nearly
cancel the scale change, making the residual sensitive to float32 summation order.
On failure, use the reported parameter name and index to locate the layer in
[`scrfd_net.zig`](lib/scrfd_net.zig). Check that the embedded PTX is current before
investigating a kernel.

### Reference comparisons

The following measurements come from comparisons with MMDetection and the CPU reference.

| Part | Check | Result |
|---|---|---|
| `scrfd_targets.zig` (anchors, ATSS) | 300 random cases, with and without ignore IoF | identical to mmdet on CUDA, all 5.04 M anchors |
| `scrfd_augment.zig` (crop, resize, flip, photometric) | mmdet's transforms fed the same draws and pixels | boxes and keypoints identical; images within float rounding |
| `scrfd_net.zig` forward | `scrfd.zig`'s CPU reference, real checkpoint, 640 | 4.8e-6 |
| `scrfd_net.zig` backward | torch autograd on mmdet's model (`--dump-grads`) | 161 gradients within 8e-6 |
| losses (QFL, DIoU, keypoints) | mmdet's `forward_train` on a real batch (`--dump-loss`) | losses within 1.4e-6, gradients median 1.7e-4 |

The acceptance run reproduced `curve_1988` (1,988 eye labels, the curve recipe) end to end in
4.9 hours on an RTX 4090, against about 6.5 hours for MMDetection. Its final losses matched
the Python run's (box 0.315 against 0.313, classification 0.476 against 0.464). Both final
checkpoints scored by `eval_eye_error.zig` on the held-out test set:

| Threshold | Native: recall / FP per image / angle | MMDetection: recall / FP per image / angle |
|---|---|---|
| 0.1 | 93.6% / 2.38 / 5.54 deg | 93.5% / 2.30 / 5.45 deg |
| 0.2 | 88.6% / 0.37 / 5.37 deg | 89.8% / 0.40 / 5.30 deg |
| 0.3 | 79.6% / 0.08 / 5.14 deg | 81.4% / 0.09 / 5.13 deg |

The native model's scores sit slightly lower at a given threshold, trading 1-2 points of recall
for proportionally fewer false positives, the same operating curve within what one seed per
side can resolve; median eye error is slightly better (0.066 against 0.068 of box width at
0.2). The 80k recipe runs and fits at batch 64, but a full 80k run has not been repeated
natively. The shipped model is unchanged.

With this, `tools/dataset/` contains no Python: every tool, exporter, evaluator and trainer is
Zig, and training runs on the NVIDIA driver alone.
