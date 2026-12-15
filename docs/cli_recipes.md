# CLI Recipes

The `fcs-cli` crate exposes a flexible command-line tool for running face detection, cropping, quality filtering, and enhancement workflows. This document captures a handful of common invocations you can adapt to your projects.

## Basic Detection

```bash
cargo run -p fcs-cli -- --input fixtures/images/006.jpg --model models/scrfd80k_500m_640.onnx
```

Prints a summary of detections to stdout. Add `--json detections.json` to capture structured output for downstream tooling.

## Crop a Single Portrait

```bash
cargo run -p fcs-cli -- \
  --input portraits/alex.png \
  --model models/scrfd80k_500m_640.onnx \
  --crop \
  --preset headshot \
  --output-dir crops/
```

The `--crop` flag enables the crop pipeline, respecting the selected preset. Results are saved to the `crops/` directory.

Crops already in the output directory from an earlier run are replaced. Add `--keep-existing` to keep them and save the new crops beside them as `alex_face1(2).png`, `(3)`…. Two images in the same run that would produce the same name never replace each other either way; the second gets a `(2)`.

## Enforce Minimum Quality

```bash
cargo run -p fcs-cli -- \
  --input portraits/*.jpg \
  --crop \
  --output-dir crops/ \
  --min-quality high \
  --quality-suffix true
```

Only exports faces classified as `High` quality and appends `_highq` to filenames. Faces below the threshold are reported and skipped.

## Apply Enhancements

```bash
cargo run -p fcs-cli -- \
  --input portraits/group_photo.jpg \
  --crop \
  --output-dir crops/ \
  --enhance true \
  --enhancement-preset vivid \
  --enhance-saturation 1.2 \
  --enhance-brightness 12
```

Starts with the `vivid` preset and overrides the saturation and brightness sliders for the current invocation.

## Pad Crops With Custom Colour

```bash
cargo run -p fcs-cli -- \
  --input portraits/outdoor.png \
  --crop \
  --output-dir crops/ \
  --crop-fill-color "hsv(210, 65%, 35%)"
```

`--crop-fill-color` accepts `#RRGGBB`/`#RRGGBBAA`, `rgb(r,g,b)`, `rgba(r,g,b,a)`, or `hsv(h,s,v)` tokens. Any portion of the crop that extends beyond the source image, and anything outside a non-rectangular crop shape (set with `--config`), is filled with the chosen colour (defaults to solid black). Give it zero alpha (`#00000000`) to keep shaped corners transparent in PNG/WebP output.

## Level the Eyes

```bash
cargo run -p fcs-cli -- \
  --input portraits/ \
  --crop \
  --output-dir crops/ \
  --eye-line-align
```

`--eye-line-align` rotates each crop so the subject's eyes sit horizontal, which is what makes a set of portraits look consistent rather than subtly tilted. There is no negative form: the setting is off unless asked for.

The rotation is only as good as the eye points behind it, so the crop uses `models/eye_refiner.onnx` in preference to the detector's own landmarks — 1.18° median eye-line error against YuNet's 4.05°, measured on 1,382 hand-clicked faces (`tools/dataset/docs/CURVE_RESULTS.md`). The refiner runs on the built-in Rust CPU graph; no ONNX Runtime library is required or bundled. A missing or incompatible refiner model logs the reason and leaves the detector's landmarks in place.

## Batch Pipeline with Metadata

```bash
cargo run -p fcs-cli -- \
  --input portraits/ \
  --model models/scrfd80k_500m_640.onnx \
  --crop \
  --output-dir exports/ \
  --metadata-mode custom \
  --metadata-include-crop true \
  --metadata-tag photographer=Alice \
  --metadata-tag campaign="Holiday 2025"
```

Processes every supported image in the directory tree, exporting crops with rich metadata embedded.

## Export Selected Face Index

```bash
cargo run -p fcs-cli -- \
  --input composites/family.png \
  --crop \
  --output-dir solo/ \
  --face-index 2
```

Saves only the second detected face (1-based indexing) from the source image—useful when you want a consistent subject from group photos.

Refer to `cargo run -p fcs-cli -- --help` for a full list of flags, and combine them with the recipes above to build repeatable pipelines.
