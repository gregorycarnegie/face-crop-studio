# Verus: production buffer writes

This checks the real generic row writers in
[`fcs-core/src/cpu/output.rs`](../../fcs-core/src/cpu/output.rs). Their contracts
and loop invariants live directly in the production Rust source inside Verus's
`verus!` macro. They handle the actual `MaybeUninit<T>` writes, not a separately
implemented integer or Boolean model.

| Writer | Caller | Proved |
| --- | --- | --- |
| `write_upsampled_row` | `upsample2x` | Every slot initialized with input `i / 2` (details below) |
| `write_each` | `add` | Every slot `i` initialized with the closure's result for `i`, for any input lengths |
| `write_tiled_row` | depthwise convolution | Every slot initialized by the border/interior/tail schedule; the unchecked 4-pixel tile is only called with its whole tile inside `lo..hi` |
| `write_tiled_rows` | dense convolution (`Row::run`) | Every slot of all `F` row segments initialized; the unchecked `P`-pixel tiles and single pixels are only called inside `lo..hi` |

The `write_tiled_row` and `write_tiled_rows` call-domain guarantees discharge half
of the depthwise and dense kernels' `get_unchecked` arguments; that `lo..hi` is the
in-bounds interior is the Lean `interior` proof. Tap arithmetic stays outside both
proofs.

The dense kernel's jobs each write `F` output blocks' row segments, which lie in
different planes, so they are cut from one raw pointer with
`slice::from_raw_parts_mut` rather than handed out by Rayon. That they are inside
the allocation and disjoint between jobs is Lean's (`decode_job_spec`,
`chunks_disjoint`, `output_indices_unique`); that the job writes all of them is
Verus's. Miri runs the kernel over those segments under tree borrows.

[`fcs-utils/src/image_utils/unpack.rs`](../../fcs-utils/src/image_utils/unpack.rs)
holds `unpack_rows`, which copies tightly packed pixel rows into a buffer with
padded rows: fcs-qt's image provider uses it to fill each `QImage`. Verus proves
it copies exactly `height` rows, row `y` to offset `y * stride`, leaves the
padding between rows alone, and returns `false` without writing anything unless
the stride holds a row and both buffers are long enough. Two defects in the copy
it replaced are therefore excluded: an `image` buffer longer than its pixels no
longer writes extra rows past the `QImage`, and a zero-width image no longer
panics (and aborts) across the C boundary. The `QImage` bytes reach it through
`slice::from_raw_parts_mut`, argued in its SAFETY comment from the allocator's
contract; the C++ side zero-fills the image first, so the slice covers
initialized bytes.

[`fcs-raw/src/codecs/tiles.rs`](../../fcs-raw/src/codecs/tiles.rs)
holds the two writes of fcs-raw's DNG decoder, which reads untrusted files.
`copy_rows` places each decoded tile in the image: Verus proves every sample lands
at its image position, nothing beside a tile's rows or outside its rectangle
changes (so neighbouring tiles cannot overwrite each other), and a tile that does
not fit is refused without writing anything. `reconstruct_row` rebuilds a row of a
lossless JPEG from its decoded differences: each sample is the T.81 Annex H
prediction (`predicted`, written from the standard: initial value, left, above, and
the seven two-dimensional predictors with their round-down halving) plus its
difference, modulo 2^16, and no other row changes.

[`fcs-raw/src/bits/huffman.rs`](../../fcs-raw/src/bits/huffman.rs)
decodes those differences. Verus proves the bit reader delivers exactly the
de-stuffed scan (0xFF 0x00 read as 0xFF, zeros from a marker or the end of the
data on), bit for bit and without overflow, and that a canonical Huffman table
(T.81 Annex C, written from the standard as `first` and `before`) decodes the
code a window begins with, no shorter code matching, into its symbol, taking
exactly that code's bits; a table whose codes do not fit their lengths is
refused. [`fcs-raw/src/tiff/reads.rs`](../../fcs-raw/src/tiff/reads.rs)
holds the TIFF parser's integer reads: each is the little- or big-endian value of
its bytes, and a read past the file is `None`. What the tags mean, and their
conversion to floats, is outside the proof; the decoder's tests cover it.
[`fcs-raw/src/bits/packed.rs`](../../fcs-raw/src/bits/packed.rs) unpacks uncompressed rows of
1- to 16-bit samples: every read stays inside its own row and the buffer (bytes past
the row read as zero), each output is its row's sample by the TIFF bit order, and a
row too short for its samples is refused.

The rest of fcs-raw's checked files are listed in [its README](../../fcs-raw/README.md).
Its CI runs them alone with `check.ps1 -Only fcs-raw/`: `-Only` takes names from the list
in `check.ps1`, or a path ending in `/`.

[`fcs-utils/src/image_utils/avif_boxes.rs`](../../fcs-utils/src/image_utils/avif_boxes.rs)
rewrites an untrusted AVIF in place before the `image` crate decodes it, moving each
item's image size ahead of its rotation and mirror. For any bytes, Verus proves
nothing is read out of bounds or overflows, no byte outside the `ipma` box body
changes, and each association list becomes exactly its entries stably sorted by
rank (`by_rank`). Which transforms it reports, and how the loader applies them, is
outside the proof; unit tests cover both.

[`fcs-video/src/turn.rs`](../../fcs-video/src/turn.rs) turns every decoded video
frame upright. For any rows and size, Verus proves `orient_into` reads and writes
in bounds without overflow, and that each shown pixel is exactly the stored pixel
`stored_at` names for the frame's quarter turns and mirror; `lemma_each_pixel_once`
proves `stored_at` and `shown_at` undo each other, so every stored pixel is shown
once and none is lost. The row slices it reads come from FFmpeg's frame buffer,
whose layout is FFmpeg's contract.

[`fcs-utils/src/quality/laplacian.rs`](../../fcs-utils/src/quality/laplacian.rs)
holds `laplacian_variance_parts`, the integer core of the sharpness estimate.
Verus proves every neighbour read is in bounds, nothing overflows (images over
2^32 pixels are refused), and it returns the interior pixel count and the exact,
never negative, variance numerator `count * sum_sq - sum * sum` of the
4-neighbour Laplacian, as recursive specifications define the sums. Only the
final division, in `f64`, is outside the proof.

For any `T: Copy`, any input values, and an initially arbitrary output slice
whose length is exactly twice the input length, Verus proves:

- The loop terminates without indexing outside either slice or overflowing its counter.
- Every output slot is initialized, including when the output started uninitialized.
- Output slot `i` contains exactly input slot `i / 2`.
- The output length is preserved. Empty rows are supported.

The pinned `verus.exe` verifies the production source through a temporary Rust
module wrapper per file with `--no-cheating`. The check then applies thirty-eight
mutants to temporary copies (skipped slots, columns or rows in each writer, the
tiled rows running unchecked tiles or pixels outside `lo..hi`, the row and tile
copies dropping a stride check or ignoring the stride or offset, the lossless
prediction halving toward zero, reading the wrong sample or wrapping at the wrong
modulus, and the Laplacian reading the wrong neighbour, skipping pixels or
accepting images too large for exact sums, a TIFF read in the wrong byte order or
with overlapping values, the bit reader keeping a stuffed zero byte or the wrong
bits, a Huffman table whose codes overflow or a decoder that skips a code, and the
AVIF rewrite accepting a box smaller than its header, reading or writing past the
`ipma` box, dropping a rank or splitting two-byte entries, and the frame turn reading
the wrong pixel, ignoring the mirror, repeating a row, accepting a wrong-sized output
or skipping rows) and
requires Verus to reject each one. The
wrappers and mutation diagnostics stay in the ignored `cache/verus` directory.
Normal Cargo builds use the pinned `vstd` crate dependency to expand `verus!`;
the verifier uses the standard-library specifications bundled with its pinned
Verus release.

These negative controls confirm that writers which miss output slots, or
leave the interior, are rejected. Both runs use `--no-cheating`; there are no project axioms, assumed
postconditions, or external function bodies in this pilot.

## Run

Works on Windows, Linux and macOS, x64 or ARM64. Requires PowerShell (`pwsh` 7, or
Windows PowerShell 5.1), `rustup`, and network access for the first setup:

```powershell
pwsh tools/verus/setup.ps1
pwsh tools/verus/check.ps1
cargo test --locked --manifest-path fcs-core/Cargo.toml
cargo test --locked --manifest-path tools/safety/Cargo.toml --release miri_cpu_buffers
```

Setup downloads official Verus `0.2026.12.13.c2ee748` for the machine's platform,
checks its pinned SHA-256, and installs the Rust toolchain that build records in its
`version.json` (`1.100.1`) in `cache/verus/rustup`. It restores the
calling process's Rust environment and does not change the application's
toolchain or dependencies. CI runs these commands in
[`.github/workflows/verus.yml`](../../.github/workflows/verus.yml).
The existing Miri job also exercises the production writer with uninitialized
storage and the full production upsample kernel.

## Proof boundary

This is a component proof, not verification of the whole unsafe output path.
The caller must supply a correctly sized row. Existing Lean proofs cover doubled
dimensions and source-row indices; Rust tests and Miri exercise their integration.
Distinct mutable row slices are supplied by Rayon, whose implementation and
parallel completion are trusted library contracts. The proof relies on Rust's
exclusive mutable-borrow rules, rather than modeling the Rayon scheduler.

Arena allocation/reuse, `Vec::from_raw_parts`, SIMD layout and arithmetic, and
the final conversion to an initialized vector are unverified here. Dense
convolution's segments are cut from a raw `OutPtr` (see above): Verus checks what
is written through them, Lean the addresses, and the `from_raw_parts_mut` call that
joins the two is argued in its SAFETY comment. Verus permission tokens could check
that call too, but splitting them across Rayon tasks would need an external,
trusted function, which `--no-cheating` here rules out.

We trust Verus, its bundled standard-library specifications (including
`MaybeUninit::write`), Z3, and Rust/LLVM compilation. The contract is maintained
alongside the implementation; the script only points the verifier at the module
and constructs the negative-control copy.
The [official guide](https://verus-lang.github.io/verus/guide/) explains the
verification model; this pilot supplements the existing Lean, Kani, and Miri checks.
