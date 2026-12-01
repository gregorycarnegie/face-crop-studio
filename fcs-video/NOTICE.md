# Native FFmpeg in Face Crop Studio

`src/lib.rs` and `src/geometry.rs` are adapted from Rudel's `rudel-ffmpeg`
crate (same author). Its packet send/receive, owned native resources and RGBA
scaling code is in turn adapted from these upstream implementations:

- [ffmpeg-next](https://github.com/zmwangx/rust-ffmpeg/tree/e2988eb8900f262a61545f0a8835b1cae2155c41),
  by meh. and Zhiming Wang: `src/codec/decoder/opened.rs`,
  `src/software/scaling/context.rs`, and `examples/dump-frames.rs`.
  Its WTFPL licence is in `LICENSE.ffmpeg-next`.
- [rsmpeg](https://github.com/larksuite/rsmpeg/tree/b21fcfde8bb1ffdc179504e370e330385baa9819),
  by the rsmpeg authors: `src/avcodec/codec.rs` and
  `src/avformat/avformat.rs`. Its MIT licence is in `LICENSE.rsmpeg`.

The FFI declarations are generated from the actual FFmpeg 9 headers at build
time. Neither wrapper crate is a dependency; there is no FFmpeg subprocess or
runtime download. The native libraries are statically linked, with dav1d for
AV1 and zlib.

`vcpkg.json` pins FFmpeg 9.1 and the complete native dependency baseline.
`tools/build-ffmpeg.zig` builds it; the pinned vcpkg ports contain the source
checksums, patches and configuration. GPL/nonfree FFmpeg components are not
enabled, so FFmpeg is used under the LGPL 2.1 or later. Release archives carry
the native licences in `licenses/` and the exact native sources beside them
(`target/ffmpeg-sources.tar.gz`).
