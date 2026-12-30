# Remaining proof inventory

This inventory covers the application sources audited after the convolution-read
proofs. A completed entry means the stated property of the production helper is
checked by the listed verifier. It does not imply verification of its external dependencies or
the whole application. Pending entries stay visible until proved or a concrete
limitation is recorded. Existing geometry, tensor, RGB-row, partition, and
convolution proofs are described in README.md.

| ID | Production area | Property to establish | Status |
| --- | --- | --- | --- |
| C1 | CPU channel extraction | Channel ranges reject overflow and out-of-range requests | Proved: TransformProofs |
| C2 | CPU blocked layout | Channel/block/lane decomposition is a bijection; extraction addresses are bounded | Proved: TransformProofs |
| C3 | CPU upsampling | Doubled dimensions do not wrap; each output maps to the correct in-bounds source pixel | Proved: TransformProofs |
| C4 | CPU weights/global average | Partial blocks include exactly the real channels; padded lanes cannot become real channels | Proved: TransformProofs |
| C5 | CPU allocation | Element-to-byte sizing respects Rust allocation/slice limits | Proved: TransformProofs |
| C6 | CPU upsample, add, depthwise and dense output initialization | Every output slot is initialized (upsample: with input `i / 2`; add: with the closure's value for `i`); the depthwise and dense schedules call their unchecked tiles and pixels only inside `lo..hi`; writers terminate with bounded indices | Proved: Verus checks the production generic `MaybeUninit<T>` writers in `tools/verus`, the dense one over all `F` row segments of a job. The segments' disjointness is Lean's (PartitionProofs); the `from_raw_parts_mut` joining them, Rayon, arena ownership, tap arithmetic, and final vector conversion remain outside the proof |
| C7 | CPU arena buffers | A reused or new buffer becomes an initialized tensor only once every element is written | By construction plus C6: the `Vec::from_raw_parts` round trips are gone. Kernels write `spare_capacity_mut()[..len]` (slicing panics, not overruns, on a short buffer), and the one `set_len` left needs exactly what C6's verified writers prove; Rayon's row split stays trusted |
| G1 | GPU host geometry | Convolution/pooling dimensions reject overflow and invalid geometry | Proved: GpuProofs |
| G2 | GPU dispatch | Ceiling division covers each logical item, with a bounded final partial workgroup | Proved: GpuProofs |
| G3 | GPU upsampling/grouping | Doubled dimensions and channel groups retain exact indices without narrowing wrap | Proved: GpuProofs and TransformProofs |
| M1 | ONNX and ORT shape boundaries | Signed dimensions are representable; shape products and raw float payload lengths agree | Proved: ShapeProofs and TensorProofs |
| P1 | PNG/JPEG metadata | Segment/chunk ranges stay in bounds, advance, and reject overflow/truncation | Proved: ByteProofs |
| P2 | Metadata injection | Insertion offsets and encoded length fields are representable | Proved: ByteProofs |
| L1 | SCRFD graph liveness | Slots are released only after their final read; inputs/outputs are retained | Proved: GraphProofs, for valid numeric read-index tables |
| L2 | Merged heads | Channel partitions cover the concatenated heads without overlap | Proved: HeadProofs |
| B1 | GPU buffer pool | Snapshot budget admission cannot wrap; the selection transition/fold yields a smallest eligible buffer | Proved: BufferProofs; see LIMITS.md for iterator/usage integration |
| B2 | GPU buffer pool budget | Concurrent reservations and releases never take allocated bytes past the limit, under any interleaving | Proved: BufferProofs (`counter_within_budget`), over atomic `try_update` steps; see LIMITS.md |
| B3 | GPU buffer pool lifecycle | Idle bytes equal the buffers held; scope parking; buffers dropped without `recycle` | Idle accounting: by construction in `IdleBuffers`, property-tested over random operation sequences. Scope parking: Rust tests. Drops outside `recycle` overcount, which only refuses earlier; closing that needs a self-recycling buffer type (an API change). See LIMITS.md |
| D1 | Crop pixel copying | Clipped rectangles, row addresses, and RGB byte preservation | Proved: CopyProofs, composed with the existing intersection bounds |
| D2 | Hex color decoding | Accepted byte pairs decode exactly and invalid bytes are rejected, preserving the existing leading-plus behavior | Proved: ByteProofs |
| D3 | Qt image provider copy | Exactly `height` rows reach the `QImage`, each at `y * stride`, padding untouched; the copy is refused, writing nothing, unless the stride holds a row and both buffers are long enough | Proved: Verus checks `unpack_rows` in `tools/verus`. The `from_raw_parts_mut` over the `QImage` bytes rests on the C++ allocator's contract (which zero-fills them) |
| D4 | RAW decoding (fcs-raw) | Reads and writes driven by an untrusted file stay in bounds and match their specifications | Proved in [fcs-raw's own repository](https://github.com/gregorycarnegie/fcs-raw), whose releases need its proofs to pass |
| D5 | AVIF association reorder | For any bytes, no read is out of bounds and nothing overflows; only the `ipma` body changes, and each association list becomes its entries stably sorted by rank, so offsets elsewhere in the file stay valid | Proved: Verus checks `prepare` and `sort_entries` in `tools/verus`. Which `irot`/`imir` it reports and how the loader applies them are covered by unit tests, not proved |
| D6 | Video frame orientation | Every shown pixel of a turned or mirrored frame is exactly its stored pixel, read and written in bounds; the turn is a bijection, so each stored pixel is shown once and none is lost | Proved: Verus checks `orient_into` and `lemma_each_pixel_once` (fcs-video `turn.rs`) in `tools/verus`. The row slices over FFmpeg's scaled frame rest on `av_frame_get_buffer` allocating `height` rows of at least `width * 4` bytes, which `sws_scale_frame` fills; see X2 |
| K2 | Sharpness Laplacian | Every neighbour read is in bounds, nothing overflows, and the result is the interior count and the exact, non-negative variance numerator `count * sum_sq - sum * sum` of the 4-neighbour Laplacian | Proved: Verus checks `laplacian_variance_parts` in `tools/verus`; images over 2^32 pixels are refused. Only the final f64 division is not |
| Q1 | fcs-qt export work queue | However the workers' `fetch_add`s interleave, every photo is exported by exactly one claim | Proved: ClaimProofs, over `fcs_utils::claim::claim`. `fetch_add`'s atomicity is the standard-library contract, as for B2. The result rows' former silent default is now an assertion |
| N1 | NMS selection | For any overlap oracle: no two kept detections overlap, and each suppressed one overlaps an earlier kept one | Proved: GreedyProofs for the naive path (under 200 detections), which calls the proved function. The grid path keeps its own loop, checked against the naive one by Rust tests |
| N2 | IoU and NMS spatial grid | IoU is NaN-free, non-negative and positive only on overlap; grid offsets and cell lookup are monotone and in range | Checked by Kani (tools/kani), bit-precise f32; IoU within ±1e18, division monotonicity trusted from IEEE 754 |
| N3 | SCRFD row decoding and score activation | Decoded boxes and eye landmarks are finite, boxes non-negative for non-negative distances, untrained landmarks absent; sigmoid is a probability, above 0.5 only for positive logits | Checked by Kani (tools/kani) at detector ranges; sigmoid against a stated `exp` contract, its overflow arm by unit test |
| K1 | CPU colour conversions and tone | HSV/HSL/CMYK round trips within one step; tone LUTs monotone; equalization monotone and spanning 0..255 | Round trips: exhaustive over all 2^24 colours. Tone: exhaustive over the 256 levels on a parameter grid. Equalization: property test |
| X1 | GPU enhancement passes | Floating-point behavior of the WGSL/CUDA enhancement kernels | Blocked: device code; see X2 |
| X2 | GPU shaders/CUDA/FFI | Device execution, pointer ownership, and external-library contracts | Unproved: raw-pointer probe fails; external calls become axioms; see LIMITS.md. Audited 2026-11-15: every other `unsafe` in the application is a call into ONNX Runtime, CUDA, Win32/DXGI, Qt or the C runtime, or a kernel launch. fcs-ort's Rust-side sizes are M1; that its handles are released exactly once on every path would need trusted specifications of the C functions, which `--no-cheating` rules out. fcs-video, added 2026-12-05, audited 2026-12-19: its `unsafe` is FFmpeg calls and field reads on contexts its `Video` owns, null-checked after allocation; the display-matrix read checks its 36-byte size first; its row slices are D6's FFmpeg contract |
| X3 | Atomic export/mapping import | Filesystem replacement, SQL read-only policy, format decoder behavior | Out of scope: OS rename and SQLite/decoder behavior are library contracts; read-only SQL is enforced by a read-only open plus an authorizer, both tested; see LIMITS.md |

The completion pass also reviews callers, tests, workflow path filters, and this
ledger. No new runtime dependency is needed for integer/byte helper proofs.
