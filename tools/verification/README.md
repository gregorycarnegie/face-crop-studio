# Lean proofs of production integer and byte operations

This verifies the production `CropRegion` implementation, rather than a separately
written Lean version. `lib.rs` imports `fcs-core/src/framing/region.rs` directly;
the app re-exports the same type through its existing public paths.
It also imports the production helpers in `fcs-core/src/tensor/size.rs` used by
the CPU tensor constructors and GPU buffer sizing.
It directly imports `tensor/layout.rs` for CPU inference planes,
`fcs-utils/src/image_utils/rows.rs` for padded RGB copying, and
`fcs-core/src/cpu/partition.rs` for parallel output ownership calculations.
`fcs-core/src/cpu/geometry.rs` supplies the convolution geometry and read addresses
used by the production dense/depthwise kernels.

Every check translates those Rust files through Charon and Aeneas, then checks
`Proofs.lean`, `TensorProofs.lean`, `LayoutProofs.lean`, `RowsProofs.lean`,
`PartitionProofs.lean`, `GeometryProofs.lean`, `TransformProofs.lean`,
`GpuProofs.lean`, `ShapeProofs.lean`, `ByteProofs.lean`, `CopyProofs.lean`,
`HeadProofs.lean`, `BufferProofs.lean`, `GraphProofs.lean`, `GreedyProofs.lean`, and `ClaimProofs.lean` against the freshly
generated model. Generated files and toolchains stay outside the tracked source tree.

The [proof ledger](PROOF_LEDGER.md) lists the remaining candidates found in the
source audit and records the theorem file for each completed property. Additional
proofs now cover blocked-channel extraction and partial lanes, 2x resize mapping,
Rust allocation limits, GPU host geometry/dispatch/narrowing, signed ONNX/ORT
dimensions and raw payload lengths, metadata byte ranges and length fields, crop
copy addresses and RGB bytes, hex decoding, merged-head ranges, graph last-reader
schedules, buffer-budget/minimum-selection arithmetic, the buffer budget under
any interleaving of atomic updates, and greedy NMS selection over any overlap oracle.

These are source-linked component proofs with explicit preconditions. The buffer
selection proof composes the extracted transition over a fold; it excludes locks
and device allocation. Floating-point IoU and grid properties are checked with Kani
in [`tools/kani`](../kani), not here. The graph proof operates on the numeric read-index table
used by the scheduler. [LIMITS.md](LIMITS.md) records actual translation probes and
the operations that remain unproved. No proof assumes the external axioms those
probes generated.

The [Verus pilot](../verus/README.md) additionally checks initialization of the
production CPU upsample, add and depthwise row writers' `MaybeUninit<T>` output,
with exact values for upsample and add.
Its proof boundary excludes Rayon, arena ownership, and the final vector conversion.

The check also changes the width clamp from `min` to `max` in a disposable Rust
copy, translates that copy, and requires Lean to reject its proof. Production
sources are never changed by this negative control; its log is in
`~/.cache/fcs-lean-pilot/project/mutation/proof.log` (or the configured cache).

## Properties

- `in_bounds_rect_safe`: for **every** representable region, padding, and image
  size, the query succeeds. Any returned rectangle has positive dimensions and
  lies entirely inside the image. Padding need not be consistent with the region.
- `new_spec`: construction succeeds for all `i32` coordinates and `u32` dimensions,
  and its fields match the Rust arithmetic, including narrowing-cast wraparound.
- `new_intersection_correct`: construction followed by intersection with the
  **same image dimensions** returns exactly the geometric overlap. It returns
  `None` exactly when either overlap length is zero, including zero-sized images
  and crops completely outside the image.
- `checked_elements_spec`: the dimension loop terminates without panicking and
  returns the exact unbounded mathematical product, or rejects a prefix whose
  product exceeds `usize::MAX`. Empty shapes have one element; zero dimensions
  produce zero unless an earlier prefix already overflowed.
- `checked_f32_bytes_spec`: the byte count is exactly four times the element
  count, or it exceeds `usize::MAX` and is rejected. It never silently wraps.

Both CPU tensor constructors now reject dimension-product overflow rather than
panicking in debug or accepting a wrapped product in release. GPU upload,
allocation, and readback reject byte-count overflow using the proved helper.
The existing GPU shape checks and their dimension-specific diagnostics remain.

The additional proofs establish:

- **CPU layout:** accepted plane/element counts equal the mathematical NCHW sizes,
  and representable layouts are accepted. Plane ranges stay inside the buffer;
  valid indices with representable offsets succeed; distinct valid planes do not
  overlap. Zero-size planes are allowed. CPU construction now rejects overflow,
  and an invalid channel cannot alias the next batch. The existing infallible
  `zeros` and `plane_slice` APIs panic on invalid inputs, as documented.
- **RGB packing:** the loop terminates and concatenates exactly the requested
  pixel slices, with the exact packed length and no stride padding. Valid nonempty
  buffers within the allocation-size bound are accepted. Rust checks reject
  overlapping strides, overflowing sizes and truncated buffers; an accepted output
  is never longer than its input slice.
- **Output ownership:** job decoding reconstructs the original index and produces
  valid group/row/chunk coordinates. The batch stays inside a bounded job grid.
  Chunks cover every column without overlap; valid NCHW output coordinates cannot
  alias. Row bases stay inside the checked allocation. The production
  dense/depthwise schedulers and write-address calculations use these helpers; the
  dense convolution's per-job row segments are disjoint because of them. Tiling
  within a segment is Verus's (`write_tiled_rows`, [`tools/verus`](../verus)).
- **Convolution reads:** output dimensions match the existing saturating formula;
  invalid kernels/strides and overflowing padded sizes are rejected. Horizontal
  interior columns are exactly the complete in-bounds windows, including every
  pixel/tap of an interior tile. Vertical tap ranges select exactly the valid rows
  and yield a bounded input slice, even for windows wholly inside padding.
  Padded tap coordinates fit in `usize` for valid output tiles. Composed row/lane
  and tap/filter calculations produce exact input and weight indices below their
  buffer lengths, including lanes in partial channel blocks.

Convolution read theorems assume valid loop coordinates, matching tensor/weight
layouts, and representable buffer lengths. Constructors now check weight counts,
kernel block sizes, and output products; convolution rejects empty spatial inputs.
The kernels use unsigned padding coordinates and the proved helpers. This fixes
an underflow before skipping fully padded windows; the regression test fails on
the previous implementation and passes on the new one.

Partition theorems assume positive divisors, valid coordinates, and representable
allocation/job sizes. They do not verify Rayon or unsafe pointer instructions.
`tools/safety` also runs production kernels under Miri with debug pre-initialization
disabled so missing writes remain observable. Crossbeam emits provenance warnings
under Miri; that scenario does not prove every unsafe execution path.

The independent Rust boundary test checks 117,649 combinations of coordinates,
crop sizes, and image sizes against an `i64` geometric oracle. Unlike that finite
test, the Lean theorems quantify over every value of their input types.

## Run

The prebuilt toolchain setup supports Linux x86_64, including Ubuntu under WSL.
Prerequisites: `rustup`, `curl`, `git`, `tar`, and `zstd` on the Linux side.
On Ubuntu, install missing system tools with `sudo apt-get install curl git zstd`.
Run from the repository root:

```powershell
# One-time setup (downloads several GB; allow roughly 13 GB of disk space).
wsl -d Ubuntu -- bash tools/verification/setup.sh
# Regenerates the model, runs the Rust boundary test, and checks the Lean proofs.
wsl -d Ubuntu -- bash tools/verification/check.sh
```

On Linux, omit `wsl -d Ubuntu --`. Tools default to
`~/.cache/fcs-lean-pilot`; set `FCS_LEAN_CACHE` to choose another directory for both
scripts. Keep this cache on the Linux filesystem under WSL for faster access.
The generated model is `$FCS_LEAN_CACHE/project/CropRegion.lean` (using that
default if the variable is unset).

Versions are pinned to Aeneas `nightly-2026.11.22-2e3d448` (including its matching
Charon), Lean `4.36.0`, and Rust `nightly-2026-09-17`. The verification Rust compiler
is isolated from the app's normal Rust toolchain. The Aeneas release supplies
precompiled Aeneas libraries; `lake update` fetches their pinned mathlib dependencies.

## Editing proofs

After setup and `check.sh` have generated `CropRegion.lean`, Lake can resolve that
module and the sibling proof imports from this directory. Use Lean 4.36.0 and
run `lake -d tools/verification build` from the repository root to check all proofs.

Open the checkout in VS Code with the Lean 4 extension. With a native Windows
editor, copy `aeneas/backends/lean` (including its `.lake` dependencies) and
`project/CropRegion.lean` from a prepared WSL cache into `target/lean-verification`,
keeping their relative paths. With a regular `tools/verification/.lake` directory,
run `lake -d tools/verification build` using Windows Lean. Set
`MATHLIB_NO_CACHE_ON_UPDATE=1` and `CI=true` for the first Windows build to reuse
the copied Mathlib cache and skip Aeneas native precompilation. After regenerating
the model in WSL, refresh the Windows copy of `project/CropRegion.lean` and rebuild.

In a WSL editor, set `FCS_LEAN_CACHE` to the same path used by the verification
scripts if you use a custom cache. After switching caches, run
`lake -R -d tools/verification update` in the editor environment.

For a WSL-only editor on a Windows-mounted checkout, if Lake reports a write
error under `.lake`, move the existing directory aside and run the commands below
from the repository root in WSL. A WSL-created link at `.lake` is usable only by
WSL; use a regular directory when running Windows Lake.

```bash
artifacts="$(mktemp -d "${FCS_LEAN_CACHE:-$HOME/.cache/fcs-lean-pilot}/editor.XXXXXXXX")"
ln -s "$artifacts" tools/verification/.lake
```

The Lean workflow checks changes to geometry, tensor sizing/layouts, CPU kernels,
image row packing, verification files, and the workflow.
Normal application builds do not require Lean or any new runtime dependencies.

## Scope and trust

The proofs cover integer geometry, sizing, layout, row copying, output partitions,
convolution read-index calculations, and the additional component properties in
the ledger. They do not cover floating-point crop
placement, crop pixel copying, inference arithmetic, GPU kernels, FFI, successful
GPU allocation, or the whole app. Row-copy proofs use Aeneas's allocation model
and do not establish that sufficient physical memory exists. Constructor
validation and GPU integration also have Rust tests.
They do not claim that padding magnitudes always equal unbounded mathematical
distances: existing narrowing casts can wrap for extreme off-image coordinates.
The intersection proofs account for that behavior.

Lean checks the translated model. We still trust Charon/Aeneas's translation and
Rust standard-library models, Lean's kernel, and the compiler/toolchain used to
run the app. Each main theorem prints its axiom dependencies; the checked proofs
use only `propext`, `Classical.choice`, and `Quot.sound`, with no `sorryAx` or added
axioms. Warnings, including admitted proofs, fail the check.

References: [Aeneas](https://github.com/AeneasVerif/aeneas),
[translation and proof workflow](https://github.com/AeneasVerif/aeneas/blob/main/documentation/aeneas-overview.md).
