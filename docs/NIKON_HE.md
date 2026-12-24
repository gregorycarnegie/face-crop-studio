# Nikon High Efficiency NEFs, without the patented codec

Face Crop Studio opens Nikon's High Efficiency files (HE and HE*) at full size in every build.
It does so without decoding their sensor data, which is stored in a patented format. This page
says how, what that costs, and what to keep out of the project.

## What is in the file

An HE NEF is a TIFF with several images inside:

| Image | Format | What we do with it |
| --- | --- | --- |
| Sensor data | TicoRAW, a form of JPEG XS (ISO/IEC 21122) | Read its first four bytes to recognise it, nothing more |
| Full-size picture | Baseline JPEG, rendered by the camera | Open this |
| Smaller previews | JPEG and uncompressed RGB | Ignore |

The full-size JPEG was present in every file checked: HE files from the Z 8, Z 9, Z f, Z50 II,
Z5 II and Z6 III, and an HE* file from a Z 9. It is 8256x5504 on a Z 8 or Z 9, a few pixels a
side smaller than the sensor data, whose border it leaves out.

## How it works

1. `fcs-raw` finds an image with Nikon's compression number (34713) whose data starts with the
   bytes `FF 10 FF 50`.
2. It picks the stored JPEG that is at least nine tenths of the sensor image's width and height.
3. It decodes that JPEG with the same decoder as any other JPEG, and applies the NEF's
   orientation.

The code is `high_efficiency` in
[`fcs-raw/src/camera/nikon/mod.rs`](../fcs-raw/src/camera/nikon/mod.rs). A file with no full-size
JPEG is refused with an error, rather than opened as a small preview.

## Why not decode the sensor data

TicoRAW and JPEG XS are patented. Among the patents that concern them:

| Patent | Owner | Subject |
| --- | --- | --- |
| [EP4052216B1](https://patents.google.com/patent/EP4052216B1/en), [US12333673B2](https://patents.google.com/patent/US12333673B2/en) | intoPIX | Transforming a Bayer image before compression, and reversing it |
| [US12063391B2](https://patents.google.com/patent/US12063391B2/en) | Fraunhofer | Decorrelating a colour filter array image |
| [JPEG XS patent pool](https://www.jpegxspool.com/) | Several, licensed together | The JPEG XS codec |

A patent covers what the code does, not who wrote it. Writing a decoder from scratch, porting an
open-source one, or putting it behind a build option or in a plugin would not change that. So the
project leaves out the step the patents are about, and uses the JPEG instead.

## What it costs

- The picture is the camera's finished 8-bit JPEG, with its white balance, tone and sharpening
  applied. There is less room to recover highlights and shadows than in 14-bit sensor data.
- A photo taken with the camera set to Adobe RGB is shown as sRGB, so it may look a little muted.
  No sample file was available to test.

Nikon's other NEFs (lossless, lossy and uncompressed) are not affected: their sensor data is
decoded in full.

## Rules for contributors

- Do not add a TicoRAW or JPEG XS decoder, in source, as a dependency, behind a Cargo feature or
  as a plugin.
- Do not add test files or fuzz seeds that hold a real or generated TicoRAW stream. The tests use
  the four marker bytes followed by zeros.
- Improvements to HE support should work from the stored JPEG and the NEF's metadata.

This page records an engineering decision. It is not legal advice or a complete patent search.
