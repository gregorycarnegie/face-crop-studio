type Entry = (u16, u16, u32, u32);

/// A little-endian TIFF whose IFD0 holds a `w`x`h` CFA raw of `bits`, coded `compression`,
/// in one strip. `tail(at)` gives more entries and the bytes to put at `at`, after the strip.
fn camera_file(
    make: &str,
    compression: u32,
    (w, h, bits): (u32, u32, u32),
    strip: &[u8],
    tail: impl Fn(u32) -> (Vec<Entry>, Vec<u8>),
) -> Vec<u8> {
    let make = format!("{make}\0");
    let make_at = 8 + 2 + 12 * (8 + tail(0).0.len() as u32) + 4;
    let strip_at = make_at + make.len() as u32;
    let (extra, bytes) = tail(strip_at + strip.len() as u32);
    let mut entries = vec![
        (IMAGE_WIDTH, 4, 1, w),
        (IMAGE_LENGTH, 4, 1, h),
        (BITS_PER_SAMPLE, 3, 1, bits),
        (COMPRESSION, 3, 1, compression),
        (PHOTOMETRIC, 3, 1, CFA),
        (MAKE, 2, make.len() as u32, make_at),
        (STRIP_OFFSETS, 4, 1, strip_at),
        (STRIP_BYTE_COUNTS, 4, 1, strip.len() as u32),
    ];
    entries.extend(extra);
    entries.sort_by_key(|e| e.0);
    let mut file = b"II*\0\x08\0\0\0".to_vec();
    file.extend(directory(&entries));
    file.extend(make.as_bytes());
    file.extend(strip);
    file.extend(bytes);
    file
}

/// A CR2: "CR" at byte 8, and its fourth directory's lossless JPEG of 8x4 two-component
/// samples, one slice 16 wide.
fn cr2_file() -> Vec<u8> {
    let samples: Vec<u16> = (0..64).map(|i| 1000 + i % 16 * 6).collect();
    let stream = crate::codecs::jpeg::tests::encode(&samples, 8, 2, 12, 1);
    let mut file = b"II*\0\x10\0\0\0CR\x02\0\0\0\0\0".to_vec();
    // Directories at 16, 34, 52 and 70, each pointing at the next; Make and data after.
    file.extend(directory(&[(MAKE, 2, 6, 112)]));
    file.extend(directory(&[(IMAGE_WIDTH, 4, 1, 1)]));
    file.extend(directory(&[(IMAGE_WIDTH, 4, 1, 1)]));
    file.extend(directory(&[
        (COMPRESSION, 3, 1, OLD_JPEG),
        (STRIP_OFFSETS, 4, 1, 118),
        (STRIP_BYTE_COUNTS, 4, 1, stream.len() as u32),
    ]));
    for (next_at, next) in [(30, 34u32), (48, 52), (66, 70)] {
        file[next_at..next_at + 4].copy_from_slice(&next.to_le_bytes());
    }
    file.extend(b"Canon\0");
    file.extend(stream);
    file
}

fn no_tail(_: u32) -> (Vec<Entry>, Vec<u8>) {
    (vec![], vec![])
}

/// An EXIF directory at `at` whose maker note is `note`.
fn exif_note(at: u32, note: &[u8]) -> (Vec<Entry>, Vec<u8>) {
    let mut bytes = directory(&[(MAKER_NOTE, 7, note.len() as u32, at + 18)]);
    bytes.extend(note);
    (vec![(EXIF_IFD, 4, 1, at)], bytes)
}

/// A High Efficiency NEF of a 64x32 raw, orientation 6, whose embedded JPEG is `jpeg`. Its raw
/// is only the codestream's first markers, then bytes no decoder would take.
fn high_efficiency_file(jpeg: &[u8]) -> Vec<u8> {
    let strip = [[0xFF, 0x10, 0xFF, 0x50].as_slice(), &[0; 64]].concat();
    camera_file("NIKON", NIKON, (64, 32, 14), &strip, |at| {
        let entries = vec![
            (ORIENTATION, 3, 1, 6),
            (JPEG_OFFSET, 4, 1, at),
            (JPEG_LENGTH, 4, 1, jpeg.len() as u32),
        ];
        (entries, jpeg.to_vec())
    })
}

/// One file per maker codec, for the fuzzer's seeds.
pub(crate) fn fuzz_seeds() -> Vec<(&'static str, Vec<u8>)> {
    let nikon_file = |(w, h): (u32, u32)| {
        let (strip, header) = crate::camera::nikon::tests::fuzz_strip((w * h) as i32);
        // Big-endian, as its compression header is: one entry, the header at 26.
        let mut note = b"Nikon\0\x02\x10\0\0MM\0*\0\0\0\x08\0\x01".to_vec();
        note.extend(NIKON_COMPRESSION_HEADER.to_be_bytes());
        note.extend(7u16.to_be_bytes());
        note.extend((header.len() as u32).to_be_bytes());
        note.extend(26u32.to_be_bytes());
        note.extend([0; 4]);
        note.extend(&header);
        camera_file("NIKON", NIKON, (w, h, 12), &strip, |at| {
            exif_note(at, &note)
        })
    };
    let pentax_file = |h: u32, step| {
        let (strip, table) = crate::camera::pentax::tests::fuzz_strip(h as usize, step);
        // Big-endian, as the K10D's table is: one entry, the table 28 bytes into the note.
        let mut note = b"PENTAX \0MM\0\x01".to_vec();
        note.extend(PENTAX_HUFFMAN.to_be_bytes());
        note.extend(7u16.to_be_bytes());
        note.extend((table.len() as u32).to_be_bytes());
        note.extend(28u32.to_be_bytes());
        note.extend([0; 4]);
        note.extend(&table);
        camera_file("PENTAX", PENTAX, (64, h, 12), &strip, |at| {
            exif_note(at, &note)
        })
    };
    let [(v1, starts), (v2, _), (v3, _)] = crate::camera::samsung::tests::fuzz_strips();
    // Each takes its maker's path only so: Olympus when shorter than packed 12-bit
    // samples, Hasselblad when its scan reads as pairs.
    let olympus_file = |h: u32, step| {
        let strip = crate::camera::olympus::tests::fuzz_strip(h as usize, step);
        assert!(strip.len() < 64 * h as usize * 3 / 2);
        camera_file("OLYMPUS", UNCOMPRESSED, (64, h, 12), &strip, no_tail)
    };
    let hasselblad_file = |w: u16, h: u16| {
        let strip = crate::camera::hasselblad::tests::fuzz_strip(w, h);
        assert!(hasselblad::pairs_scan(&strip).is_some());
        let size = (w.into(), h.into(), 16);
        camera_file("Hasselblad", LOSSLESS_JPEG, size, &strip, no_tail)
    };
    let lossless: Vec<u16> = (0..128).map(|i| 1500 + i % 16 * 4).collect();
    // Panasonic's tags in IFD0 of an "IIU" file: its size, depth, format and codec.
    let mut rw2 = b"IIU\0\x08\0\0\0".to_vec();
    let pana_at = 8 + 2 + 12 * 6 + 4;
    rw2.extend(directory(&[
        (PANA_WIDTH, 3, 1, 28),
        (PANA_HEIGHT, 3, 1, 4),
        (PANA_BITS, 3, 1, 12),
        (PANA_COMPRESSION, 3, 1, PANA_COMPRESSED),
        (STRIP_OFFSETS, 4, 1, pana_at),
        (PANA_FORMAT, 3, 1, 4),
    ]));
    rw2.extend([0; 2 * 4 * 16]);
    vec![
        ("sony_lossless.arw", arw6_file(14, None).0),
        ("nikon.nef", nikon_file((6, 4))),
        ("pentax.pef", pentax_file(16, 3)),
        ("olympus.orf", olympus_file(16, 3)),
        // Long enough to be read in pieces.
        ("nikon_long.nef", nikon_file((64, 64))),
        ("pentax_long.pef", pentax_file(48, 37)),
        ("olympus_long.orf", olympus_file(80, 37)),
        ("hasselblad_long.3fr", hasselblad_file(64, 32)),
        (
            "panasonic_v8.rw2",
            crate::camera::panasonic::tests::fuzz_file(),
        ),
        (
            "nikon_he.nef",
            high_efficiency_file(&jpeg(64, 32, true, 0, 1)),
        ),
        (
            "samsung_v1.srw",
            camera_file("SAMSUNG", SAMSUNG_PACKED, (16, 4, 12), &v1, |at| {
                let table = starts.iter().flat_map(|s| s.to_le_bytes()).collect();
                (vec![(SAMSUNG_ROWS, 4, 1, at)], table)
            }),
        ),
        (
            "samsung_v2.srw",
            camera_file("SAMSUNG", SAMSUNG_CODED, (20, 20, 12), &v2, no_tail),
        ),
        (
            "samsung_v3.srw",
            camera_file("SAMSUNG", PACKBITS, (64, 4, 12), &v3, no_tail),
        ),
        (
            "kodak.dcr",
            camera_file(
                "Kodak",
                KODAK,
                (32, 8, 12),
                &crate::camera::kodak::tests::fuzz_strip(),
                no_tail,
            ),
        ),
        ("hasselblad.3fr", hasselblad_file(8, 4)),
        (
            "leaf.mos",
            camera_file(
                "Leaf",
                LOSSLESS_JPEG,
                (16, 8, 12),
                &crate::codecs::jpeg::tests::encode(&lossless, 16, 1, 12, 1),
                no_tail,
            ),
        ),
        (
            "sony_blocks.arw",
            camera_file("SONY", SONY, (32, 8, 12), &[0x55; 256], no_tail),
        ),
        ("panasonic.rw2", rw2),
        ("canon.cr2", cr2_file()),
        (
            "kodak_dc50.kdc",
            camera_file(
                "Kodak",
                RADC,
                (756, 504, 8),
                &radc::flat_stream(768, 512),
                |at| {
                    let rate = [152u32, 100].iter().flat_map(|v| v.to_le_bytes()).collect();
                    (vec![(COMPRESSED_BITS_PER_PIXEL, 5, 1, at)], rate)
                },
            ),
        ),
    ]
}

use super::*;
use crate::camera::finish::filter_of;
use crate::camera::leaf::{LEAF_DATA, unfold_rows};
use crate::camera::nikon::{NIKON_COMPRESSION_HEADER, interleaved};
use crate::camera::olympus::{
    OLYMPUS_BLACK_LEVEL, OLYMPUS_BLACK_LEVEL2, OLYMPUS_CAMERA_SETTINGS, OLYMPUS_IMAGE_PROCESSING,
    OLYMPUS_PREVIEW_LENGTH, OLYMPUS_PREVIEW_START, OLYMPUS_VALID_BITS,
};
use crate::camera::panasonic::{
    PANA_BITS, PANA_COMPRESSED, PANA_COMPRESSION, PANA_FORMAT, PANA_HEIGHT, PANA_WIDTH,
};
use crate::camera::pentax::PENTAX_HUFFMAN;
use crate::camera::sony::DNG_PRIVATE_DATA;
use crate::camera::ycc::CHROMA_GAIN;
use crate::codecs::jpeg::lossless_frame;
use crate::codecs::jpeg_strips::tests::jpeg;
use googletest::prelude::*;
use rstest::rstest;

/// A directory of `(tag, kind, count, value)` entries, little-endian.
pub(super) fn directory(entries: &[(u16, u16, u32, u32)]) -> Vec<u8> {
    let mut out = (entries.len() as u16).to_le_bytes().to_vec();
    for &(tag, kind, count, value) in entries {
        out.extend(tag.to_le_bytes());
        out.extend(kind.to_le_bytes());
        out.extend(count.to_le_bytes());
        out.extend(value.to_le_bytes());
    }
    out.extend([0; 4]);
    out
}

/// A TIFF whose IFD0 points at an EXIF directory holding `note` (at byte 44) as its
/// maker note.
fn with_maker_note(note: &[u8]) -> Vec<u8> {
    let mut file = b"II*\0\x08\0\0\0".to_vec();
    file.extend(directory(&[(EXIF_IFD, 4, 1, 26)]));
    file.extend(directory(&[(MAKER_NOTE, 7, note.len() as u32, 44)]));
    file.extend(note);
    file
}

#[gtest]
fn olympus_notes_give_black_and_preview_either_way_they_are_written() {
    let jpeg = [0xFF, 0xD8, 0xFF, 0xD9];
    // Newer: offsets from the note's start, directories by offset, black at 12 bits
    // for samples of 14.
    let mut note = b"OLYMPUS\0II\x03\0".to_vec();
    note.extend(directory(&[
        (OLYMPUS_CAMERA_SETTINGS, 13, 1, 42),
        (OLYMPUS_IMAGE_PROCESSING, 13, 1, 72),
    ]));
    note.extend(directory(&[
        (OLYMPUS_PREVIEW_START, 4, 1, 110),
        (OLYMPUS_PREVIEW_LENGTH, 4, 1, 4),
    ]));
    note.extend(directory(&[
        (OLYMPUS_BLACK_LEVEL2, 3, 4, 102),
        (OLYMPUS_VALID_BITS, 3, 2, 14),
    ]));
    note.extend([255u16, 254, 253, 252].iter().flat_map(|v| v.to_le_bytes()));
    note.extend(jpeg);
    let file = with_maker_note(&note);
    let tiff = Tiff::new(&file).unwrap();
    let ifd0 = tiff.ifd(8).unwrap();
    expect_that!(
        olympus::black(&tiff, &ifd0),
        some(eq([1020.0, 1016.0, 1012.0, 1008.0]))
    );
    expect_that!(olympus::preview(&tiff, &ifd0), some(eq(&jpeg[..])));
    // Cut short, the note gives nothing.
    let file = with_maker_note(&note[..50]);
    let tiff = Tiff::new(&file).unwrap();
    expect_that!(olympus::black(&tiff, &ifd0), none());
    expect_that!(olympus::preview(&tiff, &ifd0), none());

    // Older: offsets from the file's start, directories written in place, black as the
    // samples hold it. The note starts at 44, its directory at 52.
    let mut note = b"OLYMP\0\x02\0".to_vec();
    note.extend(directory(&[
        (OLYMPUS_BLACK_LEVEL, 3, 4, 112),
        (OLYMPUS_CAMERA_SETTINGS, 7, 30, 82),
    ]));
    note.extend(directory(&[
        (OLYMPUS_PREVIEW_START, 4, 1, 120),
        (OLYMPUS_PREVIEW_LENGTH, 4, 1, 4),
    ]));
    note.extend([63u16, 64, 65, 66].iter().flat_map(|v| v.to_le_bytes()));
    note.extend(jpeg);
    let file = with_maker_note(&note);
    let tiff = Tiff::new(&file).unwrap();
    let ifd0 = tiff.ifd(8).unwrap();
    expect_that!(
        olympus::black(&tiff, &ifd0),
        some(eq([63.0, 64.0, 65.0, 66.0]))
    );
    expect_that!(olympus::preview(&tiff, &ifd0), some(eq(&jpeg[..])));
}

#[gtest]
fn two_fields_are_put_back_in_row_order() {
    // Rows 0, 2, 4, then 1, 3, of two samples each.
    let stored = [0, 0, 2, 2, 4, 4, 1, 1, 3, 3];
    expect_that!(
        interleaved(&stored, 2, 5),
        eq(&vec![0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    );
}

proptest::proptest! {
    #[test]
    fn lsb_first_rows_round_trip(
        bits in 10u32..=16,
        raw in proptest::collection::vec(proptest::num::u16::ANY, 1..40),
    ) {
        let samples: Vec<u16> = raw.iter().map(|&s| s & ((1 << bits) - 1) as u16).collect();
        let mut bytes = Vec::new();
        let (mut acc, mut have) = (0u64, 0);
        for &s in &samples {
            acc |= u64::from(s) << have;
            have += bits;
            while have >= 8 {
                bytes.push(acc as u8);
                acc >>= 8;
                have -= 8;
            }
        }
        if have > 0 {
            bytes.push(acc as u8);
        }
        let got = Packing::Lsb.unpack_row(&bytes, samples.len(), bits);
        proptest::prop_assert_eq!(got, Some(samples.clone()));
        if bits == 12 {
            // The same bytes with a pad after every 15.
            let mut padded: Vec<u8> = bytes.chunks(15).flat_map(|c| {
                let mut c = c.to_vec();
                c.resize(16, 0xEE);
                c
            }).collect();
            padded.resize(Packing::LsbPadded.row_bytes(samples.len(), 12).unwrap(), 0xEE);
            let got = Packing::LsbPadded.unpack_row(&padded, samples.len(), 12);
            proptest::prop_assert_eq!(got, Some(samples.clone()));
            // Most significant first, padded the same way.
            let msb: Vec<u8> = samples
                .chunks(2)
                .flat_map(|p| {
                    let (a, b) = (p[0], p.get(1).copied().unwrap_or(0));
                    [(a >> 4) as u8, ((a & 15) << 4 | b >> 8) as u8, b as u8]
                })
                .collect::<Vec<u8>>()
                .chunks(15)
                .flat_map(|c| {
                    let mut c = c.to_vec();
                    c.resize(16, 0xEE);
                    c
                })
                .collect();
            let got = Packing::MsbPadded.unpack_row(&msb, samples.len(), 12);
            proptest::prop_assert_eq!(got, Some(samples));
        }
    }
}

/// A one-directory Sony TIFF around an ARW6 strip of one 64 x 48 tile, and the strip.
fn arw6_file(bits: u32, white: Option<u32>) -> (Vec<u8>, Vec<u8>) {
    use crate::camera::sony::arw6_testenc::{Qis, arw6_strip, one_tile_quantised};
    let (tile, _) = one_tile_quantised(64, 48, 0, Qis::REAL);
    let strip = arw6_strip(&[(0, 0, 64, 48, tile)]);
    let n = 9 + u32::from(white.is_some());
    let black_at = 8 + 2 + 12 * n + 4;
    let (make_at, data_at) = (black_at + 8, black_at + 14);
    let mut entries = vec![
        (IMAGE_WIDTH, 4, 1, 64),
        (IMAGE_LENGTH, 4, 1, 48),
        (BITS_PER_SAMPLE, 3, 1, bits),
        (COMPRESSION, 3, 1, ARW6),
        (PHOTOMETRIC, 3, 1, CFA),
        (MAKE, 2, 6, make_at),
        (STRIP_OFFSETS, 4, 1, data_at),
        (STRIP_BYTE_COUNTS, 4, 1, strip.len() as u32),
        (SONY_BLACK_LEVEL, 3, 4, black_at),
    ];
    entries.extend(white.map(|w| (WHITE_LEVEL, 4, 1, w)));
    entries.sort_by_key(|e| e.0);
    let mut file = b"II*\0\x08\0\0\0".to_vec();
    file.extend(directory(&entries));
    file.extend([512u16; 4].iter().flat_map(|v| v.to_le_bytes()));
    file.extend(b"SONY\0\0");
    file.extend(&strip);
    (file, strip)
}

#[gtest]
fn a_dc50_decodes_its_whole_sensor_through_the_radc_coder() {
    // The tags say 756x504; the coder fills the 768x512 sensor.
    let stream = radc::flat_stream(768, 512);
    let entries = 11;
    let make_at = 8 + 2 + 12 * entries + 4;
    let (rate_at, data_at) = (make_at + 6, make_at + 14);
    let mut file = b"II*\0\x08\0\0\0".to_vec();
    file.extend(directory(&[
        (IMAGE_WIDTH, 4, 1, 756),
        (IMAGE_LENGTH, 4, 1, 504),
        (BITS_PER_SAMPLE, 3, 1, 8),
        (COMPRESSION, 3, 1, RADC),
        (PHOTOMETRIC, 3, 1, CFA),
        (MAKE, 2, 6, make_at),
        (STRIP_OFFSETS, 4, 1, data_at),
        (STRIP_BYTE_COUNTS, 4, 1, stream.len() as u32),
        (CFA_REPEAT_PATTERN_DIM, 3, 2, 2 | 2 << 16),
        (CFA_PATTERN, 1, 4, u32::from_le_bytes([1, 0, 2, 1])),
        (COMPRESSED_BITS_PER_PIXEL, 5, 1, rate_at),
    ]));
    file.extend(b"Kodak\0");
    file.extend([152u32, 100].iter().flat_map(|v| v.to_le_bytes()));
    file.extend(&stream);
    let raw = decode_within(&file, 1 << 20).unwrap();
    expect_that!((raw.width, raw.height), eq((768, 512)));
    expect_that!(raw.white, eq([radc::WHITE; 3]));
    expect_that!(
        raw.data,
        eq(&radc::decode(&stream, 768, 512, 1.52).unwrap())
    );
    // Cut short, the stream is refused rather than read as zeros.
    let cut = file.len() - stream.len() / 2;
    file.truncate(cut);
    expect_true!(decode_within(&file, 1 << 20).is_err());
}

#[gtest]
fn a_panasonic_guess_that_reads_nothing_is_refused() {
    // Found by the fuzzer: format 3, uncompressed, too short for any reading; the empty
    // guess scored best and its image indexed past the end.
    let mut file = b"IIU\0\x08\0\0\0".to_vec();
    file.extend(directory(&[
        (PANA_WIDTH, 3, 1, 28),
        (PANA_HEIGHT, 3, 1, 4),
        (PANA_BITS, 3, 1, 12),
        (STRIP_OFFSETS, 4, 1, 8 + 2 + 12 * 5 + 4),
        (PANA_FORMAT, 3, 1, 3),
    ]));
    file.extend([0x55; 16]);
    let error = decode_within(&file, 1 << 20).err().map(|e| e.to_string());
    expect_that!(error, some(contains_substring("ends early")));
}

#[gtest]
fn cr2_slice_widths_that_wrap_around_are_refused() {
    let stream = crate::codecs::jpeg::tests::encode(&[100; 16], 4, 1, 12, 1);
    let file = b"II*\0\x08\0\0\0"
        .iter()
        .copied()
        .chain(directory(&[]))
        .collect::<Vec<_>>();
    let tiff = Tiff::new(&file).unwrap();
    let ifd0 = tiff.ifd(8).unwrap();
    // 1e20 saturates to usize::MAX; adding 5 wraps to 4, the frame's own width.
    let error = cr2::lossless(&tiff, &ifd0, &stream, &[1.0, 1e20, 5.0], 1 << 20);
    expect_that!(
        error.err().map(|e| e.to_string()),
        some(contains_substring("too wide"))
    );
    // The frame's own 16 samples, over a limit of 15.
    let error = cr2::lossless(&tiff, &ifd0, &stream, &[], 15).err();
    expect_true!(matches!(error, Some(Error::TooLarge(_))));
}

#[rstest]
#[case::within_the_eight_rows_kept_over(8, 32 * 8, Error::TooLarge)]
#[case::just_over(8, 32 * 16 - 1, Error::TooLarge)]
#[case::no_rows(0, 32 * 16, Error::Damaged)]
fn a_size_is_refused_as_too_large_by_the_limit_it_broke(
    #[case] h: u32,
    #[case] max_pixels: usize,
    #[case] kind: fn(String) -> Error,
) {
    let file = camera_file("SONY", 32767, (32, h, 12), &[0x55; 256], |_| {
        (vec![], vec![])
    });
    let error = decode_within(&file, max_pixels).unwrap_err();
    assert_that!(
        error,
        eq(&kind(format!("SONY RAW has unsupported size 32x{h}")))
    );
}

#[gtest]
fn a_high_efficiency_nef_opens_as_its_full_size_jpeg() -> crate::Result<()> {
    // The camera's JPEG lacks the raw's border.
    let picture = jpeg(60, 30, true, 0, 7);
    let raw = decode_within(&high_efficiency_file(&picture), 1 << 20)?;
    expect_that!((raw.width, raw.height), eq((60, 30)));
    expect_that!(raw.orientation, eq(6));
    let want = crate::rendered::jpeg(&picture, 1 << 20)?.develop()?;
    expect_that!(raw.develop()?.pixels, eq(&want.pixels));
    Ok(())
}

#[rstest]
#[case::a_thumbnail(jpeg(16, 8, true, 0, 7), 1 << 20, Error::Unsupported, "no full-size JPEG")]
#[case::too_short(jpeg(64, 16, true, 0, 7), 1 << 20, Error::Unsupported, "no full-size JPEG")]
#[case::over_the_limit(jpeg(64, 32, true, 0, 7), 100, Error::TooLarge, "unsupported size")]
fn a_high_efficiency_nef_without_a_usable_jpeg_is_refused(
    #[case] jpeg: Vec<u8>,
    #[case] max_pixels: usize,
    #[case] kind: fn(String) -> Error,
    #[case] why: &str,
) {
    let error = decode_within(&high_efficiency_file(&jpeg), max_pixels).unwrap_err();
    assert_that!(error, eq(&kind(error.to_string())));
    assert_that!(error.to_string(), contains_substring(why));
}

#[gtest]
fn an_f828_srf_decrypts_and_develops_its_four_colours() {
    let (w, h) = (3400, 4);
    // Emerald, red / blue, green, over a black of 500 in the masked columns.
    let level = [800u16, 2500, 1200, 3000];
    let samples: Vec<u16> = (0..w * h)
        .map(|i| match i % w {
            x if (3293..3343).contains(&x) => 500,
            x => level[i / w % 2 * 2 + x % 2],
        })
        .collect();
    let mut file = srf::test_file(w, h, &samples, 0x2468_ace0);
    let make_at = 8 + 2 + 12 * 4 + 4;
    let mut head = b"II*\0\x08\0\0\0".to_vec();
    head.extend(directory(&[
        (IMAGE_WIDTH, 4, 1, w as u32),
        (IMAGE_LENGTH, 4, 1, h as u32),
        (MAKE, 2, 5, make_at),
        (MODEL, 2, 9, make_at + 5),
    ]));
    head.extend(b"SONY\0DSC-F828\0");
    file[..head.len()].copy_from_slice(&head);
    let raw = decode_within(&file, 1 << 24).unwrap();
    expect_that!((raw.width, raw.height, raw.cpp), eq((w, h, 3)));
    expect_that!(raw.crop, eq((6, 0, 3287, 4)));
    // Red 2000, green (2500 + 300) / 2, blue 700, over the pedestal of 256.
    expect_that!(raw.data[(w + 10) * 3..][..3], eq([2256, 1656, 956]));
    // Another camera's SRF-shaped file is not taken for one.
    file[make_at as usize + 5..][..8].copy_from_slice(b"DSC-F717");
    expect_true!(decode_within(&file, 1 << 24).is_err());
}

#[gtest]
fn an_srf_too_large_to_address_is_refused_under_any_cap() {
    let mut file = srf::test_file(3400, 4, &vec![1000; 3400 * 4], 7);
    let make_at = 8 + 2 + 12 * 4 + 4;
    let mut head = b"II*\0\x08\0\0\0".to_vec();
    // Twice this many pixels overflows a 64-bit usize.
    head.extend(directory(&[
        (IMAGE_WIDTH, 4, 1, 0xFFFF_FFFE),
        (IMAGE_LENGTH, 4, 1, 0xFFFF_FFFF),
        (MAKE, 2, 5, make_at),
        (MODEL, 2, 9, make_at + 5),
    ]));
    head.extend(b"SONY\0DSC-F828\0");
    file[..head.len()].copy_from_slice(&head);
    expect_true!(crate::decode_within(&file, usize::MAX).is_err());
}

#[rstest]
#[case::white_from_its_tag(Some(15360), 30720.0)]
#[case::white_at_the_top_of_fourteen_bits(None, 32766.0)]
fn arw6_levels_are_doubled_to_its_samples_units(#[case] white: Option<u32>, #[case] want: f32) {
    let (file, strip) = arw6_file(14, white);
    let tiff = Tiff::new(&file).unwrap();
    let (image, _) = tiff_image(&tiff, &chain(&tiff).unwrap(), "SONY", 1 << 20).unwrap();
    assert_that!(image.black, some(eq([1024.0; 4])));
    assert_that!(image.white, some(eq(want)));
    assert_that!(image.data, eq(&arw6::decode(&strip, 64, 48).unwrap()));
}

#[gtest]
fn arw6_at_twelve_bits_is_refused() {
    let (file, _) = arw6_file(12, None);
    let tiff = Tiff::new(&file).unwrap();
    let ifds = chain(&tiff).unwrap();
    expect_that!(tiff_image(&tiff, &ifds, "SONY", 1 << 20).is_err(), eq(true));
}

#[rstest]
fn a_film_scan_is_taken_as_rgb(#[values(8, 16)] bits: u16) {
    let (w, h) = (4u32, 2u32);
    let samples: Vec<u16> = (0..w * h * 3).map(|i| (i * 7 + 3) as u16).collect();
    let pixels: Vec<u8> = if bits == 8 {
        samples.iter().map(|&s| s as u8).collect()
    } else {
        samples
            .iter()
            .flat_map(|&s| (s * 300).to_le_bytes())
            .collect()
    };
    let (bps_at, make_at, data_at) = (122u32, 128u32, 134u32);
    let entries: [(u16, u16, u32, u32); 9] = [
        (IMAGE_WIDTH, 4, 1, w),
        (IMAGE_LENGTH, 4, 1, h),
        (BITS_PER_SAMPLE, 3, 3, bps_at),
        (COMPRESSION, 3, 1, 1),
        (PHOTOMETRIC, 3, 1, 2),
        (MAKE, 2, 6, make_at),
        (STRIP_OFFSETS, 4, 1, data_at),
        (SAMPLES_PER_PIXEL, 3, 1, 3),
        (STRIP_BYTE_COUNTS, 4, 1, pixels.len() as u32),
    ];
    let mut file = b"II*\0\x08\0\0\0\x09\0".to_vec();
    for (tag, kind, count, value) in entries {
        file.extend(tag.to_le_bytes());
        file.extend(kind.to_le_bytes());
        file.extend(count.to_le_bytes());
        file.extend(value.to_le_bytes());
    }
    file.extend([0; 4]);
    file.extend([bits, bits, bits].iter().flat_map(|b| b.to_le_bytes()));
    file.extend(b"Nikon\0");
    file.extend(&pixels);
    let tiff = Tiff::new(&file).unwrap();
    let ifds = chain(&tiff).unwrap();
    let image = nikon::scan(&tiff, &ifds, 1 << 20).unwrap();
    let scale = if bits == 8 { 257 } else { 300 };
    let want: Vec<u16> = samples.iter().map(|&s| s * scale).collect();
    assert_that!(image.data, eq(&want));
    assert_that!((image.width, image.height), eq((4, 2)));
    assert_that!(nikon::scan(&tiff, &ifds, 7).is_err(), eq(true));
    let short = Tiff::new(&file[..file.len() - 1]).unwrap();
    assert_that!(nikon::scan(&short, &ifds, 1 << 20).is_err(), eq(true));
}

#[rstest]
fn words_are_read_in_whichever_order_keeps_them_smooth(#[values(true, false)] le: bool) {
    let (w, h) = (16, 8);
    // Levels past 12 bits, as Sony's 12-bit files have.
    let samples: Vec<u16> = (0..w * h)
        .map(|i| (3000 + (i % w) * 37 + (i / w) * 11) as u16)
        .collect();
    let bytes: Vec<u8> = samples
        .iter()
        .flat_map(|&s| if le { s.to_le_bytes() } else { s.to_be_bytes() })
        .collect();
    assert_that!(
        unpack_guess(&bytes, w, h, 12, "Test").unwrap(),
        eq(&samples)
    );
}

#[gtest]
fn rows_packed_in_little_endian_words_are_unpacked() {
    let (w, h) = (16usize, 8usize);
    let samples: Vec<u16> = (0..w * h)
        .map(|i| (300 + (i % w) * 53 + (i / w) * 7) as u16 & 0xFFF)
        .collect();
    let msb: Vec<u8> = samples
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|&[a, b]| [(a >> 4) as u8, ((a & 15) << 4 | b >> 8) as u8, b as u8])
        .collect();
    let swapped: Vec<u8> = msb
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|&[a, b, c, d]| [d, c, b, a])
        .collect();
    expect_that!(
        unpack_guess(&swapped, w, h, 12, "Test").unwrap(),
        eq(&samples)
    );
}

#[gtest]
fn noise_is_refused_as_compressed() {
    // splitmix64: no structure between samples two apart, unlike a linear generator.
    let bytes: Vec<u8> = (0..16 * 8 * 2u64)
        .map(|i| {
            let mut x = i.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (x ^ (x >> 31)) as u8
        })
        .collect();
    expect_that!(
        unpack_guess(&bytes, 16, 8, 16, "Test"),
        err(displays_as(contains_substring("compressed")))
    );
}

#[gtest]
fn twelve_bit_rows_packed_either_way_are_unpacked() {
    let (w, h) = (16usize, 8usize);
    let samples: Vec<u16> = (0..w * h)
        .map(|i| (300 + (i % w) * 53 + (i / w) * 7) as u16 & 0xFFF)
        .collect();
    let msb: Vec<u8> = samples
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|&[a, b]| [(a >> 4) as u8, ((a & 15) << 4 | b >> 8) as u8, b as u8])
        .collect();
    let lsb: Vec<u8> = samples
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|&[a, b]| [a as u8, ((a >> 8) | (b & 15) << 4) as u8, (b >> 4) as u8])
        .collect();
    expect_that!(unpack_guess(&msb, w, h, 12, "Test").unwrap(), eq(&samples));
    expect_that!(unpack_guess(&lsb, w, h, 12, "Test").unwrap(), eq(&samples));
}

#[gtest]
fn the_greens_are_found_on_their_diagonal() {
    // Greens of 500 on one diagonal, following the scene together; red and blue far
    // apart on the other, each with noise of its own.
    for (cfa, hint, want) in [
        ([500u16, 100, 900, 500], None, [1, 0, 2, 1]),
        ([100, 500, 500, 900], None, [0, 1, 1, 2]),
        // A hint with the same greens decides red and blue; one without is ignored.
        ([500, 100, 900, 500], Some([1, 2, 0, 1]), [1, 2, 0, 1]),
        ([100, 500, 500, 900], Some([2, 1, 1, 0]), [2, 1, 1, 0]),
        ([100, 500, 500, 900], Some([1, 2, 0, 1]), [0, 1, 1, 2]),
    ] {
        let (w, h) = (8, 8);
        let data = (0..w * h)
            .map(|i| {
                let (y, x) = (i / w, i % w);
                let level = cfa[(y & 1) * 2 + (x & 1)];
                let scene = ((y / 2 * 3 + x / 2 * 5) % 17) as u16;
                level
                    + if level == 500 {
                        scene
                    } else {
                        (i * 7 % 11) as u16
                    }
            })
            .collect();
        let image = Image {
            width: w,
            height: h,
            data,
            cfa: None,
            hint,
            area: (0, 0, 8, 8),
            crop: (0, 0, 8, 8),
            black: None,
            white: None,
        };
        expect_that!(filter_of(&image), eq(want));
    }
}

#[gtest]
fn the_a100s_size_comes_from_minoltas_prd_block() {
    let block = |name: &[u8; 4], data: &[u8]| {
        let mut b = name.to_vec();
        b.extend((data.len() as u32).to_le_bytes());
        b.extend(data);
        b
    };
    let mut prd = b"21870002".to_vec();
    for v in [6u16, 10, 4, 8] {
        prd.extend(v.to_le_bytes());
    }
    let inner = [block(b"\0TTW", &[7; 5]), block(b"\0PRD", &prd)].concat();
    let blocks = block(b"\0MRI", &inner);
    // IFD0: SubIFDs pointing at the samples, DNGPrivateData pointing at the blocks.
    let (blocks_at, data_at) = (8 + 2 + 2 * 12 + 4, 8 + 2 + 2 * 12 + 4 + blocks.len());
    let mut file = b"II*\0\x08\0\0\0\x02\0".to_vec();
    for (tag, kind, value) in [
        (SUB_IFDS, 4u16, data_at as u32),
        (DNG_PRIVATE_DATA, 1, blocks_at as u32),
    ] {
        file.extend(tag.to_le_bytes());
        file.extend(kind.to_le_bytes());
        file.extend(if kind == 1 { 4u32 } else { 1 }.to_le_bytes());
        file.extend(value.to_le_bytes());
    }
    file.extend([0; 4]);
    file.extend(&blocks);
    // All-zero codes read as no change: a flat frame.
    file.extend([0xff; 64]);
    let tiff = Tiff::new(&file).unwrap();
    let ifd0 = tiff.ifd(8).unwrap();
    let image = sony::a100(&tiff, &ifd0, 1 << 20).unwrap();
    expect_that!(
        (image.width, image.height, image.data.len()),
        eq((10, 6, 60))
    );
    expect_that!(sony::a100(&tiff, &ifd0, 59).is_err(), eq(true));
}

#[gtest]
fn leaf_entries_give_filter_rotation_and_folding() {
    let entry = |name: &str, value: &[u8]| {
        let mut e = b"PKTS\0\0\0\x01".to_vec();
        let mut n = name.as_bytes().to_vec();
        n.resize(40, 0);
        e.extend(n);
        e.extend((value.len() as u32).to_be_bytes());
        e.extend(value);
        e
    };
    let mut blob = entry("CaptProf_mosaic_pattern", b"2\n0\n1\n3\0");
    blob.extend(entry("ImgProf_rotation_angle", b"90\0"));
    blob.extend(entry("Rows_data", &[0, 0, 0, 1]));
    // One directory holding the blob as an ASCII tag.
    let mut file = b"II*\0\x08\0\0\0\x01\0".to_vec();
    file.extend(LEAF_DATA.to_le_bytes());
    file.extend(2u16.to_le_bytes());
    file.extend((blob.len() as u32).to_le_bytes());
    file.extend(26u32.to_le_bytes());
    file.extend([0; 4]);
    file.extend(&blob);
    let tiff = Tiff::new(&file).unwrap();
    let ifd0 = tiff.ifd(8).unwrap();
    expect_that!(leaf::filter(&tiff, &ifd0), some(eq([1, 2, 0, 1])));
    expect_that!(leaf::rotation(&tiff, &ifd0), some(eq(6)));
    expect_that!(leaf::folded(&tiff, &ifd0), eq(true));
    expect_that!(leaf::entry(&tiff, &ifd0, b"Rows"), none());
}

#[rstest]
fn folded_rows_are_put_in_order(#[values(5, 6)] h: usize) {
    let w = 3;
    let stored: Vec<u16> = (0..w * h).map(|i| (i / w) as u16).collect();
    let out = unfold_rows(&stored, w, h);
    let rows: Vec<u16> = out.iter().step_by(w).copied().collect();
    let want: Vec<u16> = if h == 5 {
        vec![0, 2, 4, 3, 1]
    } else {
        vec![0, 2, 4, 5, 3, 1]
    };
    assert_that!(rows, eq(&want));
}

#[rstest]
fn greens_are_told_by_their_shared_level(#[values(false, true)] transposed: bool) {
    // Red and blue follow the scene exactly, each green has noise of its own: the
    // correlations point at red and blue, the levels at the greens.
    let (w, h) = (16, 16);
    let data = (0..w * h)
        .map(|i| {
            let (y, x) = (i / w, i % w);
            let scene = ((y / 2 * 3 + x / 2 * 5) % 17) as u16 * 10;
            let site = (y & 1) * 2 + ((x + usize::from(transposed)) & 1);
            match site {
                0 | 3 => 700 + (i * 7 % 13) as u16,
                1 => 200 + scene,
                _ => 450 + scene * 2,
            }
        })
        .collect();
    let image = Image {
        width: w,
        height: h,
        data,
        cfa: None,
        hint: None,
        area: (0, 0, w as u32, h as u32),
        crop: (0, 0, w as u32, h as u32),
        black: None,
        white: None,
    };
    let want = if transposed {
        [0, 1, 1, 2]
    } else {
        [1, 0, 2, 1]
    };
    assert_that!(filter_of(&image), eq(want));
}

#[gtest]
fn masked_columns_give_black_per_filter_position() {
    let (w, h) = (40usize, 6usize);
    // Masked columns 0..10 read 60 + position; exposed ones from 10 read 1000, though
    // the area is said to start at column 16, row 1.
    let mut data = vec![1000u16; w * h];
    for y in 0..h {
        for x in 0..10 {
            data[y * w + x] = 60 + (((y + 1) & 1) * 2 + (x & 1)) as u16;
        }
    }
    expect_that!(
        masked_black(&data, w, (16, 1, 24, 5)),
        some(eq([60.0, 61.0, 62.0, 63.0]))
    );
}

#[gtest]
fn masked_rows_serve_when_no_columns_are() {
    let (w, h) = (12usize, 20usize);
    let mut data = vec![900u16; w * h];
    data[..8 * w].fill(50);
    expect_that!(masked_black(&data, w, (0, 10, 12, 10)), some(eq([50.0; 4])));
    // No margin, nothing masked to measure.
    expect_that!(masked_black(&data, w, (0, 0, 12, 20)), none());
}

#[gtest]
fn a_filter_is_seen_from_an_offset_corner() {
    let rggb = [0, 1, 1, 2];
    expect_that!(shifted(rggb, 0, 0), eq(rggb));
    expect_that!(shifted(rggb, 1, 0), eq([1, 0, 2, 1]));
    expect_that!(shifted(rggb, 0, 1), eq([1, 2, 0, 1]));
    expect_that!(shifted(rggb, 3, 5), eq([2, 1, 1, 0]));
}

#[gtest]
fn a_lossless_frame_header_is_read() {
    let stream = crate::codecs::jpeg::tests::encode(&[1, 2, 3, 4, 5, 6, 7, 8], 2, 2, 12, 1);
    expect_that!(lossless_frame(&stream), some(eq((2, 2, 2, 1))));
    // Canon's mRAW: 2x2 luma per MCU, so 3 rows x 1 column of MCUs of 6 samples.
    let mraw = crate::codecs::jpeg::tests::encode_sampled(
        &[9; 18],
        1,
        4,
        15,
        crate::codecs::jpeg::Luma::Canon,
    );
    expect_that!(lossless_frame(&mraw), some(eq((3, 1, 6, 4))));
}

#[gtest]
fn sraw_luma_lands_in_raster_order_with_chroma_shared() {
    // Two 2x2 MCUs side by side: grey, then one with Cr above neutral by 100.
    let mcus = [10, 20, 30, 40, 16384, 16384, 50, 60, 70, 80, 16384, 16484];
    let (rgb, w, h) = ycc_rgb(&mcus, 2, 1, 4);
    expect_that!((w, h), eq((4, 2)));
    let red: Vec<u16> = rgb.iter().step_by(3).copied().collect();
    let green: Vec<u16> = rgb.iter().skip(1).step_by(3).copied().collect();
    let lift = (1.402 * 100.0 * CHROMA_GAIN) as u16;
    expect_that!(green[..2], eq([10, 20]));
    expect_that!(
        red,
        eq(&[10, 20, 50 + lift, 60 + lift, 30, 40, 70 + lift, 80 + lift])
    );
}

#[gtest]
fn ycc_tiles_are_placed_and_cut_at_the_image_edge() {
    use crate::codecs::jpeg::{Luma, tests::encode_sampled};
    // Tiles of 4x4 luma (2x2 MCUs of 2x2) for an image 6 wide: the second tile's right
    // column of MCUs lies past the edge.
    let first: Vec<u16> = (0..24).map(|v| 100 + v).collect();
    let second: Vec<u16> = (0..24).map(|v| 200 + v).collect();
    let mut bytes = encode_sampled(&first, 2, 4, 15, Luma::Sony);
    let at = bytes.len();
    bytes.extend(encode_sampled(&second, 2, 4, 15, Luma::Sony));
    let tiff = Tiff {
        bytes: &bytes,
        little: true,
        first_ifd: 0,
    };
    let layout = Layout {
        tile_w: 4,
        tile_h: 4,
        across: 2,
        height: 4,
        offsets: vec![0.0, at as f64],
        counts: vec![at as f64, (bytes.len() - at) as f64],
    };
    let (mcus, luma) = ycc_tiles(&tiff, &layout, 6, 4).unwrap();
    expect_that!(luma, eq(4));
    // MCU rows of three: two from the first tile, one from the second.
    expect_that!(
        mcus[..18],
        eq(&[first[..12].to_vec(), second[..6].to_vec()].concat()[..])
    );
    expect_that!(
        mcus[18..],
        eq(&[first[12..].to_vec(), second[12..18].to_vec()].concat()[..])
    );
}

#[gtest]
fn full_colour_samples_develop_without_a_filter() {
    let (w, h) = (4, 2);
    let image = Image {
        width: w,
        height: h,
        data: (0..w * h * 3).map(|v| v as u16 * 100).collect(),
        cfa: None,
        hint: Some([0, 1, 1, 2]),
        area: (0, 0, w as u32, h as u32),
        crop: (0, 0, w as u32, h as u32),
        black: None,
        white: None,
    };
    let raw = finish_with(image, &[], &[], 1);
    expect_that!((raw.cpp, raw.cfa.is_none()), eq((3, true)));
    expect_that!(raw.white[0], eq(2300.0));
    expect_that!(raw.black.at(1, 3, 2, 3), eq(0.0));
}
