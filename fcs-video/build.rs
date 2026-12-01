//! Bindings to the pinned static FFmpeg that `zig run tools/build-ffmpeg.zig` builds.
//! Adapted from Rudel's rudel-ffmpeg build script.

use std::{env, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=vcpkg.json");
    println!("cargo:rerun-if-changed=../tools/build-ffmpeg.zig");
    let target = env::var("TARGET").unwrap();
    // fcs-cli links the static CRT (+crt-static) and fcs-qt Qt's dynamic one; FFmpeg must
    // match whichever this build uses, or the link fails on duplicate CRT symbols.
    let crt_static = env::var("CARGO_CFG_TARGET_FEATURE")
        .unwrap_or_default()
        .split(',')
        .any(|f| f == "crt-static");
    let triplet = match (target.as_str(), crt_static) {
        ("x86_64-pc-windows-msvc", true) => "x64-windows-static",
        ("x86_64-pc-windows-msvc", false) => "x64-windows-static-md",
        ("aarch64-pc-windows-msvc", true) => "arm64-windows-static",
        ("aarch64-pc-windows-msvc", false) => "arm64-windows-static-md",
        ("x86_64-unknown-linux-gnu", _) => "x64-linux",
        ("aarch64-unknown-linux-gnu", _) => "arm64-linux",
        ("aarch64-apple-darwin", _) => "arm64-osx",
        ("x86_64-apple-darwin", _) => "x64-osx",
        _ => panic!("unsupported FFmpeg target: {target}"),
    };
    // FCS_FFMPEG_DIR: a copied tree (cargo-mutants' scratch copy) has no target/.
    println!("cargo:rerun-if-env-changed=FCS_FFMPEG_DIR");
    let root = env::var_os("FCS_FFMPEG_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("../target/ffmpeg")
        })
        .join(triplet)
        .join(triplet);
    let include = root.join("include");
    assert!(
        include.join("libavformat/avformat.h").exists(),
        "Build the bundled FFmpeg first, from the repo root: zig run tools/build-ffmpeg.zig \
         (looked in {})",
        root.display()
    );
    let pkgconf = root.join("tools/pkgconf").join(if cfg!(windows) {
        "pkgconf.exe"
    } else {
        "pkgconf"
    });
    // This build script is single-threaded; set these before starting bindgen.
    unsafe {
        env::set_var("PKG_CONFIG", pkgconf);
        env::set_var("PKG_CONFIG_LIBDIR", root.join("lib/pkgconfig"));
        env::set_var("PKG_CONFIG_PATH", root.join("lib/pkgconfig"));
    }
    for (library, major) in [("libswscale", "10"), ("libavformat", "63")] {
        pkg_config::Config::new()
            .statik(true)
            .atleast_version(major)
            .probe(library)
            .unwrap_or_else(|e| panic!("bundled {library}: {e}"));
    }
    bindgen::Builder::default()
        .header_contents(
            "fcs.h",
            r#"
            #include <errno.h>
            #include <libavcodec/avcodec.h>
            #include <libavformat/avformat.h>
            #include <libswscale/swscale.h>
            #if LIBAVCODEC_VERSION_MAJOR != 63 || LIBAVFORMAT_VERSION_MAJOR != 63
            #error fcs-video requires the pinned FFmpeg 9 libraries
            #endif
            enum { FCS_EOF = AVERROR_EOF, FCS_AGAIN = AVERROR(EAGAIN),
                   FCS_BILINEAR = SWS_BILINEAR, FCS_FRAME_KEY = AV_FRAME_FLAG_KEY };
            static const int64_t FCS_NOPTS = AV_NOPTS_VALUE;
        "#,
        )
        .clang_arg(format!("-I{}", include.display()))
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .allowlist_function(
            "av(format_.*|codec_.*|_find_best_stream|_read_frame|_seek_frame|_packet_.*|_frame_.*|_dict_.*|_strerror|_guess_frame_rate)",
        )
        .allowlist_function("sws_(alloc_context|scale_frame|free_context)")
        .allowlist_var("AVSEEK_FLAG_BACKWARD|FCS_.*")
        .prepend_enum_name(false)
        .derive_debug(false)
        .layout_tests(false)
        .generate_comments(false)
        .formatter(bindgen::Formatter::None)
        .generate()
        .expect("generate FFmpeg bindings (libclang is required)")
        .write_to_file(PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("ffmpeg.rs"))
        .unwrap();
}
