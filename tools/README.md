# Developer tools

Run commands from the repository root. Choose the checks for the component you changed. The CPU checks use synthetic inputs and work without a training dataset, NVIDIA driver or proof toolchain.

## Running the checks

From the repository root, use PowerShell 7.3 or newer, Zig 0.17.0 and Rust with Cargo. CI uses Rust 1.100.0. On Linux, install the libc development headers too.

```powershell
pwsh -NoProfile -File tools/check.ps1
pwsh -NoProfile -File tools/check.ps1 -Cuda
```

The first command checks the application CUDA fingerprint, rebuilds the training PTX in temporary files and compares it with the checked-in artifacts, then runs the dataset, gradient comparator and Rust safety tests. It also type-checks the GPU tests without an NVIDIA driver.

`-Cuda` also runs the SCRFD gradient comparisons and checks loss values and two SGD steps against independent calculations. It runs 11 single-batch epochs with the `80k` recipe, resumes from the epoch 10 checkpoint and compares the final weights and momentum with the uninterrupted run. The tests generate their own data. Use an NVIDIA GPU compatible with the embedded PTX and a driver that can load it.

The [CUDA workflow](../.github/workflows/cuda.yml) runs these and the application's CUDA tests on the maintainer's PC, for pull requests from this repository's own branches and pushes to `master` that change CUDA code, and by hand. Each run waits for approval. To run one:

1. On a Windows PC with an NVIDIA GPU, the tools above and `gh` signed in, run `pwsh -NoProfile -File tools/cuda/runner/start.ps1`.
2. Read the changes, then approve the run on its page in GitHub Actions. The job runs with your account's access to the PC.

The runner takes one job and exits, so the PC is reachable only while you wait for it. It refuses jobs from forks before any of their code runs. When you approve a fork's pull request for the hosted checks, stop the runner first all the same.

## First run

For the dataset tools, use Zig 0.17.0. The CPU tests cover image decoding, augmentation, anchor targets, checkpoint parsing, model initialization and iteration limits. They also run the training kernels' loss gradients and BatchNorm statistics merge on the CPU: those parts live in [`scrfd_loss.zig`](dataset/gpu/scrfd_loss.zig) and [`bn_stats.zig`](dataset/gpu/bn_stats.zig), which the kernels import.

```sh
zig version
zig build --build-file tools/dataset/build.zig test -Doptimize=ReleaseSafe
```

For Rust CPU kernels and buffer handling, use the workspace Rust toolchain. [The safety crate](safety/src/lib.rs) exercises production layout, indexing, convolution and allocation code.

```sh
cargo test --locked --manifest-path tools/safety/Cargo.toml --lib
```

## Choose a workflow

| Task | Start here | What to check |
| --- | --- | --- |
| Prepare data or label eyes | [Data card](dataset/docs/DATA_CARD.md) and [labeling tool](dataset/data/label_eyes.zig) | Dataset provenance, splits and annotation format |
| Train or export a model | [Dataset guide](dataset/README.md) and [SCRFD recipes](dataset/README.md#native-scrfd-training) | Checkpoint compatibility, recipe, seed and held-out metrics |
| Compare detectors | [Benchmarks](dataset/README.md#images-and-the-detector-benchmark) and [hard negatives](dataset/docs/HARD_NEGATIVES.md) | Recall, false positives and landmark error on the same inputs |
| Change training kernels | [SCRFD gradient check](#scrfd-training-on-cuda) | CPU and CUDA parameter gradients for the embedded training PTX |
| Change application CUDA kernels | [Rust kernel sources](cuda/kernels.rs) and [PTX builder](cuda/build_kernels.zig) | Embedded inference artifact matches the Rust source fingerprint |
| Check a release | [Package verifier](verify_package.zig) | Built-in detector, eye refinement and PNG export in the distributed package |
| Work on builds or code size | [FFmpeg builder](build-ffmpeg.zig) and [large-file report](find_god_files.zig) | Read the tool's usage and platform requirements before running it |

## SCRFD training on CUDA

With Zig and a compatible NVIDIA driver, run the [gradient test](dataset/train/check_scrfd_grads.zig). It creates a temporary checkpoint locally. No Python environment, pretrained weights or image downloads are needed.

```sh
zig build --build-file tools/dataset/build.zig test-cuda -Doptimize=ReleaseSafe -Dtest-filter=train.check_scrfd_grads
```

Expect two `Checked 161 parameter gradients` messages for the current architecture. The [test design and tolerances](dataset/README.md#checking-scrfd-gradients) explain what a mismatch means. On a CPU-only machine, run the first-run tests above and exercise the comparison logic separately.

```sh
zig build --build-file tools/dataset/build.zig test-cuda -Doptimize=ReleaseSafe "-Dtest-filter=gradient comparison"
```

### Changing a training kernel

1. Match the launch in [`scrfd_net.zig`](dataset/lib/scrfd_net.zig) to the exported function in [`gpu/scrfd_kernels.zig`](dataset/gpu/scrfd_kernels.zig). Check argument order, tile sizes and handling of partially filled tiles. During backpropagation the first writer stores the gradient and later consumers add to it. The test fills intermediate gradients with NaNs to catch missed writes.
2. Rebuild the embedded training PTX after changing a kernel or one of the files it imports: [photometric operations](dataset/gpu/photometric.zig), [loss terms](dataset/gpu/scrfd_loss.zig) or [BatchNorm statistics](dataset/gpu/bn_stats.zig). Put new arithmetic that needs no GPU intrinsics in such a file, with CPU tests beside it. The following command overwrites the generated file. To check reproducibility without changing it, direct `-femit-asm` to a temporary path and compare the two files.
3. Rerun the gradient test. For changes to input processing or the forward pass, also run the trainer's `--check` with a compatible checkpoint.

```sh
zig build-obj -target nvptx64-cuda "-mcpu=sm_80" -O ReleaseFast tools/dataset/gpu/scrfd_kernels.zig -fno-emit-bin "-femit-asm=tools/dataset/gpu/scrfd_kernels.ptx"
zig build --build-file tools/dataset/build.zig test-cuda -Doptimize=ReleaseSafe -Dtest-filter=train.check_scrfd_grads
zig build --build-file tools/dataset/build.zig train_scrfd -Doptimize=ReleaseSafe -- --check CHECKPOINT
```

## Application CUDA and packaging

Check the application’s embedded CUDA artifact from the repository root. This checks the source fingerprint without launching a GPU kernel.

```sh
zig run tools/cuda/build_kernels.zig -- --check
```

If the fingerprint is stale, `zig run tools/cuda/build_kernels.zig` uses `cargo oxide` and the [pinned Rust toolchain](cuda/oxide/rust-toolchain.toml) to rebuild the application PTX. The training PTX has a separate build path.

To smoke-test an extracted release, substitute real paths in the following command. Both the CLI and sample image must be inside the package. Choose an image with a detectable face. The verifier rejects bundled ONNX Runtime files and checks that eye refinement changes coordinates while preserving the detection count.

```sh
zig run tools/verify_package.zig -- PACKAGE_ROOT PACKAGED_CLI PACKAGED_SAMPLE_IMAGE
```

## Verification toolchains

Each guide lists setup, commands and the limits of the checks. Start with the one matching the property under review.

- [Kani](kani/README.md) checks floating-point code, including detection decoding and non-maximum suppression.
- [Lean](verification/README.md) covers integer and byte operations. See the [proof ledger](verification/PROOF_LEDGER.md) and [limits](verification/LIMITS.md).
- [Verus](verus/README.md) checks production buffer writes and includes Windows x64 setup instructions.
