# fcs-raw

Camera RAW decoding in safe Rust, with the code that touches untrusted bytes
machine-checked. It reads DNG and the camera makers' own formats. Face Crop Studio opens
every RAW file with it.

```rust
let bytes = std::fs::read("photo.dng")?;    // or .CR3, .NEF, .ARW, .RAF, ...
let raw = fcs_raw::decode(&bytes)?;  // samples, levels, colour filter, colour matrices
let image = raw.develop()?;          // 8-bit sRGB; rotate by raw.orientation to display
let fine = raw.develop16()?;         // the same picture in 16-bit sRGB, for editing
```

## What it decodes

DNG, colour-filter (Bayer and X-Trans) and linear (demosaiced) images:

- uncompressed samples of 1 to 16 bits, lossless-JPEG tiles of 2 to 16 bits (8-bit
  included, which rawler 0.8 refuses; restart intervals of whole rows, as Samsung phones
  write them; DNG 1.0's own coding of the 32768 difference), lossy-JPEG tiles, and DNG
  1.7's JPEG XL tiles (through jxl-oxide), and GoPro's VC-5 wavelet tiles (GPR), in
  tiles or strips; deflate tiles, and floating-point samples (TIFF predictors 3, 34894 and
  34895);
- linearization tables, black-level patterns with row and column deltas, white levels,
  the active area and the default crop;
- colour as chapter 6 of the DNG specification maps it: the two calibrations blended by
  the shot's colour temperature, analog balance and camera calibration, forward matrices,
  the profile's hue/saturation maps, look table and tone curve, the as-shot neutral or
  white point, and the baseline exposure (highlights rolled off, not clipped, when it
  lifts; set `raw.exposure` before developing to cap or ignore it);
- Fujifilm's older sensors as Adobe's converter writes them: SuperCCD's staggered filter,
  turned upright, and the two photodiodes a site of SuperCCD SR and EXR, joined into one;
- opcodes: gain maps, map tables and polynomials, radial vignetting, bad-pixel fixes
  (list 1) and rectilinear warps (list 3).

Any other opcode marked required fails with an error that names it, never a wrong image;
opcodes marked optional are skipped, as the DNG specification allows. JPEG XL tiles of
floating-point samples are refused too.

Camera makers' formats, each read from its own container and coding: Canon CR2, CR3 and
CRW; Nikon NEF and NRW; Sony ARW (ARW6 "Compressed RAW 2" included), SR2, ARQ and the
F828's encrypted SRF; Fujifilm RAF, compressed or not, Bayer, X-Trans and SuperCCD (the
F700's second photodiodes extend its highlights, which LibRaw drops); Panasonic RW2 and
Leica RWL; Olympus and OM System ORF and ORI; Pentax PEF; Samsung SRW; Minolta MRW and MDC; Phase One
and Leaf IIQ (L, S, Sv2 and format 8) and MOS; Hasselblad 3FR and FFF; Kodak DCR and KDC
(the DC50's RADC included); Epson ERF; Mamiya MEF; Sinar STI; ARRI ARI; Sigma X3F; GoPro
GPR; Light's L16 (LRI, its first camera module in its own daylight calibration; worked out
from a sample file, its colour experimental); and headerless sensor
dumps (CHDK, Raspberry Pi and others). Four-colour filters
(CMYG, and Sony's red, green, blue and emerald) are developed to RGB before the colour fit.
Nikon High Efficiency NEFs (HE and HE*) open as the full-size JPEG the camera stores in
them (8256x5504 on a Z8 or Z9), a finished 8-bit picture; their sensor data is not decoded
(see the patent note below).

Other pictures open too, as finished images: a JPEG under any name (phones have saved them
as `.dng`), Casio's CAM files (the QV-10 series' own coding and the QV-5000SX's JPEG), and
any file compressed with bzip2. They come back as linear RGB with no colour matrix, which
develops back to the same picture.

Damaged files cost only what the damage touches, where a format's pieces decode on their
own (RW2 strips, compressed RAF stripes, CR3 tiles and planes; a compressed NEF up to its
damage): the image comes back with
`raw.partial` set and zeros, black once developed, where data was lost. A piece the end of
the file cuts short keeps the rows read before; damage inside the data is found where the
coding breaks its own rules, which can be some rows after it began. When none of the
picture survives, decoding fails.

When decoding fails, `fcs_raw::Error` says which way, each with a message for people:
`Unrecognized` (not a RAW file it knows), `Unsupported` (a known format, written in a way it
does not read), `TooLarge` (over the limit given to `decode_within`) or `Damaged`.
`Inconsistent` comes only from `develop`, for a `Raw` whose fields were changed to disagree.

## How it is laid out

| Folder in `src/` | Holds |
|---|---|
| `tiff/` | The TIFF directories most formats are built on, and their tags |
| `bits/` | Bit readers, Huffman tables, unpackers, and the parallel readers of serial streams |
| `codecs/` | Compressions that belong to no one maker: JPEG, VC-5, deflate, bzip2 |
| `dng/` | DNG: its layout, colour and opcodes |
| `camera/` | One module per maker; those with codecs of their own have a folder |
| `develop/` | Samples to sRGB: demosaic, colour, tone |

Loops driven by the file's bytes sit in `lines.rs` or `*_lines.rs` beside the format that
calls them, apart from the code around them, because Verus checks those files.

## How it is checked

- **Verus** proves the readers, inline in the source:
  - `tiff/reads.rs`: TIFF integer reads;
  - `bits/`: the JPEG bit reader and canonical Huffman decode (`huffman.rs`), the bit
    reader Nikon, Panasonic, Olympus, Sony and Pentax share (`msb.rs`), the one Sigma and
    VC-5 share (`cursor.rs`), the word reader Phase One, Hasselblad and Samsung share
    (`words.rs`), the bit unpacker (`packed.rs`) and the bulk decoder (`chain_runs.rs`);
  - `codecs/`: tile placement and lossless-JPEG reconstruction (`tiles.rs`), lossless
    JPEG's differences and line loops, subsampled scans included (`jpeg_lines.rs`), VC-5's
    codebook, bands and inverse wavelet (`vc5_lines.rs`, `vc5_wavelet.rs`), and bzip2's
    inverse Burrows-Wheeler transform (`bwt.rs`);
  - `camera/`: the line loops of Canon CR3 and CRW, Fujifilm, Kodak, Nikon, Olympus,
    Panasonic, Pentax, Phase One, Samsung, Sigma and Sony, and CR3's 5/3 synthesis.

  Every read stays in bounds, nothing overflows, and where a file states a specification
  (the readers, Huffman decode, tile placement), every output equals it. For each file,
  deliberately broken copies must fail verification.
- **Lean** proves the geometry (`geometry.rs`): an accepted active area or default crop
  lies inside the image, one is refused only when it doesn't fit, and a packed row's byte
  length is exact (`verification/`, translated by Charon and Aeneas).
- **Tests**: rstest cases, googletest matchers and proptest properties, including
  round trips of the lossless-JPEG and bit-packing paths against independent encoders,
  and every truncation of sample files decoding or erroring without a panic. That the
  CR3 and ARW6 inverse wavelets invert their forward transforms is tested by
  round trips, not proved (VC-5's only by a flat-band property and the sample files): the
  Verus proofs above cover bounds and overflow.
- **Reviewed, not proved**: ARW6's inverse wavelet (`camera/sony/llvc.rs`) indexes nothing directly
  (bounded `get`s and zipped iterators) and filters in 64-bit with saturating narrowing;
  a property test feeds it hostile bands (any sizes, any phase, `i32` extremes) under
  overflow checks.
- **Parity**: `FCS_RAW_SAMPLES=<dir> cargo test --release --test rawler_parity` decodes
  every DNG in a folder with fcs-raw and rawler. Colour-filter DNGs must match rawler
  sample for sample, before the opcodes rawler does not apply.
- **Corpus**: every file of the raw.pixls.us archive (1729 files, December 2026) was
  decoded in its own process, beside LibRaw 0.22.3, rawler 0.8 and FlashRaw as black-box
  oracles. fcs-raw opens 1726 with no crash or hang, 6 of them damaged and flagged
  `raw.partial`; LibRaw opens 1670 and rawler 1602. Of the 3 it refuses, two are damaged
  past use (an EOS R6 Mark III CR3 and a DC-S1RM2 RW2) and one holds no raw image (a DP2
  Merrill X3F). Vendor codecs worked out from an oracle's output match it sample for
  sample on every undamaged corpus file.
- **Fuzzing**: the repository's `fuzz/` crate fuzzes decode and develop together, from one
  small file per decoder. Fuzzing builds cut streams into pieces of 256 bytes, so small
  inputs reach the parallel readers too, and every input is also decoded in one pass: the
  two must give the same samples or the same error.
- `#![forbid(unsafe_code)]`.

## Speed

`cargo run --release --example compare -- <files>` times decode plus develop, best of
five, against rawler 0.8. Results on one Windows x86-64 machine, December 2026:

| File | fcs-raw | rawler, all threads | rawler, 1 thread |
|---|---|---|---|
| Fujifilm GFX 50R, 51 MP Bayer DNG | 90 ms | 635 ms | 2770 ms |
| Nikon D810, 36 MP NEF | 40 ms | 637 ms | 1915 ms |
| Canon EOS 7D, 19 MP Bayer DNG | 16 ms | 282 ms | 1028 ms |
| Lossy linear DNG, 13 MP | 17 ms | 68 ms | 142 ms |
| 8-bit lossless linear DNG, 11 MP | 19 ms | fails | fails |

fcs-raw spreads both steps over rayon's current pool, and vectorises the develop with
`wide`. Streams with no restart points are read in pieces at once: a piece starts at a
guessed place, and is kept only where the piece before it arrives at the same state.

## Licence and provenance

MIT OR Apache-2.0. fcs-raw is a clean-room implementation: written from the DNG, TIFF and
JPEG specifications and the published demosaicing literature (Malvar, He and Cutler,
2004). The VC-5 decoder is ported from GoPro's GPR SDK (<https://github.com/gopro/gpr>,
copyright 2018 GoPro Inc, Apache-2.0 OR MIT), its codebook included. The X3F (Sigma
Foveon) decoder is ported from the Kalpanika X3F tools (<https://github.com/Kalpanika/x3f>,
copyright 2015 Roland Karlsson, Erik Karlsson and Mark Roden, BSD-style licence, its
notice kept in `src/camera/sigma/mod.rs`). The CR3 (Canon CRX) decoder is written from the libcrx format
description (`SPEC.md` of <https://github.com/kamenlevi/libcrx>, Apache-2.0); its author
consulted LibRaw's source to understand behaviour, so we read only that description, never
libcrx's code. The compressed RAF (Fujifilm) decoder is ported from craft-libs
(<https://github.com/storytold/craft-libs>, copyright 2026 ArtCraft Team and the craft-libs
contributors, MIT OR Apache-2.0, its MIT notice kept in `src/camera/fuji/rafc.rs`), itself a clean-room
work from Fabian's prose description of the format and black-box comparisons; so is Sony's
ARW6 ("Compressed RAW 2", `arw6.rs`, `arw6_curve.rs` and `llvc.rs` in `src/camera/sony/`), written there
from SMPTE RDD 34 and black-box inspection. Kodak's RADC (the DC40 and DC50, `src/camera/kodak/radc.rs`)
and Sony's SRF decryption (`src/camera/sony/srf.rs`) are ported from FlashRaw
(<https://github.com/ybouane/flashraw>, copyright 2026 Yassine Bouanane and FlashRaw
contributors, MIT OR Apache-2.0, its MIT notice kept in both files). FlashRaw states no
provenance for them, and the same schemes appear in dcraw's lineage, so these two are the
exception to the clean-room rule; the SRF generator's recurrence was confirmed here
independently by black-box analysis.
Panasonic's RW2 format 8 and Phase One's IIQ Sv2 and
format 8 were worked out from LibRaw's decoded output alone. LibRaw, rawloader and rawler
(all LGPL) are consulted for facts about file formats, never copied, and no camera tables
are taken from them. rawler is a dev-dependency used
only as a test oracle; the library never links it.

**Patents.** The sensor data in Nikon's High Efficiency files is TicoRAW, a form of JPEG XS
(ISO/IEC 21122), and both are patented. fcs-raw holds no decoder for either: it recognises
the codestream by its first four bytes and opens the baseline JPEG stored beside it. See
[Nikon High Efficiency NEFs](https://github.com/gregorycarnegie/face-crop-studio/blob/master/docs/NIKON_HE.md)
for how and why.

## Its own workspace

fcs-raw has its own `Cargo.lock` and CI (`.github/workflows/raw.yml`). Pushing a tag
`fcs-raw-v<version>` publishes it to crates.io after the tests and both provers pass.
`git subtree split --prefix fcs-raw` lifts it into a repository of its own with its
history. Its Lean check reuses the parent repository's `tools/verification/setup.sh`, and
its Verus check reuses `tools/verus`.
