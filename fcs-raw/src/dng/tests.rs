use super::*;
use crate::codecs::jpeg::tests::{encode, encode_restarting};
use crate::codecs::vc5::{self, tests as vc5_tests};
use crate::decode;
use crate::develop::{DEFAULT_TONE_CURVE, color};
use crate::dng::colour::{
    ANALOG_BALANCE, AS_SHOT_NEUTRAL, AS_SHOT_WHITE_XY, CALIBRATION_ILLUMINANT, COLOR_MATRIX,
    FORWARD_MATRIX, Matrix, PROFILE_HUE_SAT_MAP_DATA, PROFILE_HUE_SAT_MAP_DIMS,
    PROFILE_HUE_SAT_MAP_ENCODING, PROFILE_LOOK_TABLE_DATA, PROFILE_LOOK_TABLE_DIMS,
    PROFILE_LOOK_TABLE_ENCODING, PROFILE_TONE_CURVE,
};
use crate::dng::layout::{
    DEFLATE, FloatTile, JPEG_XL, LOSSY_JPEG, ROWS_PER_STRIP, TILE_LENGTH, jpeg_xl,
};
use crate::raw::MAX_PIXELS;
use googletest::prelude::*;
use rstest::rstest;

#[gtest]
fn black_row_matches_at() {
    let black = Black {
        repeat: (2, 3),
        levels: (0..12).map(|v| v as f32 * 10.0).collect(),
        rows: vec![0.5, 1.5, 2.5],
        cols: vec![0.25, 0.75, 1.25, 1.75],
    };
    for row in 0..4 {
        for s in 0..2 {
            for from in 0..5 {
                let mut out = [0.0; 7];
                black.row(row, from, s, 2, &mut out);
                let columns = from..from + 7;
                let want: Vec<f32> = columns.map(|col| black.at(row, col, s, 2)).collect();
                expect_that!(out.to_vec(), eq(&want), "row {row} from {from} sample {s}");
            }
        }
    }
}

/// One directory entry to write: tag, TIFF type and values (bytes for BYTE/UNDEFINED,
/// numerator-denominator pairs for RATIONAL).
#[derive(Clone)]
struct Field(u16, u16, Vec<u32>);

/// A one-directory DNG in either byte order with `tiles` appended and pointed at by
/// tile (or strip) offsets and byte counts. The caller supplies every other tag.
fn build(mut fields: Vec<Field>, tiles: &[Vec<u8>], tiled: bool, little: bool) -> Vec<u8> {
    let (offsets, counts) = if tiled {
        (TILE_OFFSETS, TILE_BYTE_COUNTS)
    } else {
        (STRIP_OFFSETS, STRIP_BYTE_COUNTS)
    };
    if !fields.iter().any(|f| f.0 == DNG_VERSION) {
        fields.push(Field(DNG_VERSION, 1, vec![1, 4, 0, 0]));
    }
    fields.push(Field(offsets, 4, vec![0; tiles.len()]));
    fields.push(Field(
        counts,
        4,
        tiles.iter().map(|t| t.len() as u32).collect(),
    ));
    fields.sort_by_key(|f| f.0);
    let word = |v: u32, width: usize| -> Vec<u8> {
        let b = if little {
            v.to_le_bytes()
        } else {
            v.to_be_bytes()
        };
        if little {
            b[..width].to_vec()
        } else {
            b[4 - width..].to_vec()
        }
    };
    let encode = |f: &Field| -> Vec<u8> {
        let width = match f.1 {
            1 | 2 | 7 => 1,
            3 => 2,
            _ => 4,
        };
        f.2.iter().flat_map(|&v| word(v, width)).collect()
    };
    let mut at = 8 + 2 + 12 * fields.len() + 4;
    let mut extra: Vec<u8> = Vec::new();
    let places: Vec<Option<usize>> = fields
        .iter()
        .map(|f| {
            let bytes = encode(f);
            (bytes.len() > 4).then(|| {
                let place = at + extra.len();
                extra.extend(&bytes);
                place
            })
        })
        .collect();
    at += extra.len();
    let mut tile_at = Vec::new();
    for t in tiles {
        tile_at.push(at as u32);
        at += t.len();
    }
    let index = fields.iter().position(|f| f.0 == offsets).unwrap();
    fields[index].2 = tile_at;
    // Re-encode the offsets now that they are known; their place is unchanged.
    let mut extra = Vec::new();
    for f in &fields {
        let bytes = encode(f);
        if bytes.len() > 4 {
            extra.extend(bytes);
        }
    }

    let mut out = if little {
        b"II".to_vec()
    } else {
        b"MM".to_vec()
    };
    out.extend(word(42, 2));
    out.extend(word(8, 4));
    out.extend(word(fields.len() as u32, 2));
    for (f, place) in fields.iter().zip(&places) {
        let count = if matches!(f.1, 5 | 10) {
            f.2.len() / 2
        } else {
            f.2.len()
        };
        out.extend(word(u32::from(f.0), 2));
        out.extend(word(u32::from(f.1), 2));
        out.extend(word(count as u32, 4));
        match place {
            Some(p) => out.extend(word(*p as u32, 4)),
            None => {
                let mut inline = encode(f);
                inline.resize(4, 0);
                out.extend(inline);
            }
        }
    }
    out.extend([0; 4]);
    out.extend(extra);
    tiles.iter().for_each(|t| out.extend(t));
    out
}

fn image_fields(
    width: u32,
    height: u32,
    bits: u32,
    compression: u32,
    photometric: u32,
    cpp: u32,
) -> Vec<Field> {
    vec![
        Field(NEW_SUBFILE_TYPE, 4, vec![0]),
        Field(IMAGE_WIDTH, 4, vec![width]),
        Field(IMAGE_LENGTH, 4, vec![height]),
        Field(BITS_PER_SAMPLE, 3, vec![bits; cpp as usize]),
        Field(COMPRESSION, 3, vec![compression]),
        Field(PHOTOMETRIC, 3, vec![photometric]),
        Field(SAMPLES_PER_PIXEL, 3, vec![cpp]),
    ]
}

/// Bit-pack `samples` into rows of `row_len`, most significant bit first; 16-bit samples
/// in the file's byte order.
fn pack(samples: &[u16], row_len: usize, bits: u32, little: bool) -> Vec<u8> {
    let mut out = Vec::new();
    for row in samples.chunks(row_len) {
        if bits == 16 {
            row.iter().for_each(|&s| {
                out.extend(if little {
                    s.to_le_bytes()
                } else {
                    s.to_be_bytes()
                })
            });
            continue;
        }
        let mut bytes = vec![0u8; (row_len * bits as usize).div_ceil(8)];
        for (k, &s) in row.iter().enumerate() {
            for b in 0..bits as usize {
                if s >> (bits as usize - 1 - b) & 1 == 1 {
                    let at = k * bits as usize + b;
                    bytes[at / 8] |= 0x80 >> (at % 8);
                }
            }
        }
        out.extend(bytes);
    }
    out
}

/// A 6x4 colour-filter DNG of `bits`-bit samples, uncompressed in two strips of two rows.
fn cfa_dng(bits: u32, little: bool, extra: Vec<Field>) -> (Vec<u8>, Vec<u16>) {
    let (w, h) = (6usize, 4usize);
    let max = (1u32 << bits) - 1;
    let samples: Vec<u16> = (0..w * h)
        .map(|i| ((i as u32 * 37) % (max + 1)) as u16)
        .collect();
    let strips: Vec<Vec<u8>> = samples
        .chunks(w * 2)
        .map(|s| pack(s, w, bits, little))
        .collect();
    let mut fields = image_fields(w as u32, h as u32, bits, UNCOMPRESSED, CFA, 1);
    // `extra` replaces these defaults where it has the same tag.
    let defaults = [
        Field(ROWS_PER_STRIP, 4, vec![2]),
        Field(CFA_REPEAT_PATTERN_DIM, 3, vec![2, 2]),
        Field(CFA_PATTERN, 1, vec![0, 1, 1, 2]),
    ];
    fields.extend(
        defaults
            .into_iter()
            .filter(|d| extra.iter().all(|e| e.0 != d.0)),
    );
    fields.extend(extra);
    (build(fields, &strips, false, little), samples)
}

#[rstest]
fn uncompressed_cfa_reads_every_depth_in_both_byte_orders(
    #[values(8, 10, 12, 14, 16)] bits: u32,
    #[values(true, false)] little: bool,
) {
    let (bytes, samples) = cfa_dng(bits, little, vec![]);
    let raw = decode(&bytes).unwrap();
    assert_that!((raw.width, raw.height, raw.cpp), eq((6, 4, 1)));
    assert_that!(raw.data, eq(&samples));
    assert_that!(raw.cfa, some(eq(Cfa::bayer([0, 1, 1, 2]))));
    assert_that!(raw.white, each(eq(((1u32 << bits) - 1) as f32)));
}

#[gtest]
fn a_miscounted_strip_is_read_to_its_rows_if_the_file_holds_them() {
    let (w, h) = (6u32, 4u32);
    let samples: Vec<u16> = (0..w * h).map(|i| (i * 37) as u16).collect();
    let strip = pack(&samples, w as usize, 16, true);
    let mut fields = image_fields(w, h, 16, UNCOMPRESSED, CFA, 1);
    fields.push(Field(ROWS_PER_STRIP, 4, vec![h]));
    fields.push(Field(CFA_REPEAT_PATTERN_DIM, 3, vec![2, 2]));
    fields.push(Field(CFA_PATTERN, 1, vec![0, 1, 1, 2]));
    // The count stops 8 bytes short; the bytes follow it at the end of the file.
    let (counted, rest) = strip.split_at(strip.len() - 8);
    let mut bytes = build(fields, &[counted.to_vec()], false, true);
    expect_that!(decode(&bytes), err(anything()));
    bytes.extend(rest);
    expect_that!(decode(&bytes).map(|r| r.data), ok(eq(&samples)));
}

#[gtest]
fn areas_levels_colour_and_orientation_are_read() {
    let (bytes, _) = cfa_dng(
        12,
        true,
        vec![
            Field(ORIENTATION, 3, vec![6]),
            Field(ACTIVE_AREA, 4, vec![0, 2, 4, 6]), // top, left, bottom, right: 4x4
            Field(DEFAULT_CROP_ORIGIN, 5, vec![1, 1, 1, 1]),
            Field(DEFAULT_CROP_SIZE, 5, vec![2, 1, 3, 1]),
            Field(BLACK_LEVEL_REPEAT_DIM, 3, vec![2, 2]),
            Field(BLACK_LEVEL, 3, vec![10, 20, 30, 40]),
            Field(BLACK_LEVEL_DELTA_V, 5, vec![0, 1, 1, 1, 2, 1, 3, 1]),
            Field(WHITE_LEVEL, 3, vec![4000]),
            Field(CALIBRATION_ILLUMINANT[0], 3, vec![17]),
            Field(CALIBRATION_ILLUMINANT[1], 3, vec![21]),
            Field(
                COLOR_MATRIX[0],
                10,
                [1, 0, 0, 0, 1, 0, 0, 0, 1]
                    .iter()
                    .flat_map(|&v| [v, 1])
                    .collect(),
            ),
            Field(
                COLOR_MATRIX[1],
                10,
                [2, 0, 0, 0, 2, 0, 0, 0, 2]
                    .iter()
                    .flat_map(|&v| [v, 1])
                    .collect(),
            ),
            Field(AS_SHOT_NEUTRAL, 5, vec![1, 2, 1, 1, 1, 4]),
        ],
    );
    let raw = decode(&bytes).unwrap();
    expect_that!(raw.orientation, eq(6));
    expect_that!(raw.active_area, eq((2, 0, 4, 4)));
    expect_that!(raw.crop, eq((1, 1, 2, 3)));
    expect_that!(raw.white, each(eq(4000.0)));
    // Pattern (row 1, column 0) is 30; row 3 adds a delta of 3.
    expect_that!(raw.black.at(3, 0, 0, 1), eq(33.0));
    expect_that!(raw.black.at(0, 1, 0, 1), eq(20.0));
    // The neutral's white is near D65's temperature, so the blend is mostly D65's
    // matrix, 2: adapted, it takes D65 to that white (Y = 1) scaled by the blend.
    let seen = color::apply(&raw.xyz_to_cam.unwrap(), color::D65);
    expect_that!(seen[1], all!(gt(1.9), lt(2.0)));
    expect_that!(raw.neutral, eq([0.5, 1.0, 0.25]));
    let image = raw.develop().unwrap();
    expect_that!((image.width, image.height), eq((2, 3)));
}

/// A `width` x `height` linear DNG in `tile` x `tile` 8-bit lossless-JPEG tiles (or
/// full-width strips of `tile` rows), sample (x, y, c) holding `(y * width + x) * 3 + c`.
fn linear_dng(
    width: usize,
    height: usize,
    tile: usize,
    strips: bool,
    extra: Vec<Field>,
) -> Vec<u8> {
    let tile_w = if strips { width } else { tile };
    let mut tiles = Vec::new();
    for ty in 0..height.div_ceil(tile) {
        for tx in 0..width.div_ceil(tile_w) {
            let mut samples = vec![0u16; tile_w * tile * 3];
            for (i, s) in samples.iter_mut().enumerate() {
                let (x, y, c) = (
                    tx * tile_w + i / 3 % tile_w,
                    ty * tile + i / 3 / tile_w,
                    i % 3,
                );
                if x < width && y < height {
                    *s = ((y * width + x) * 3 + c) as u16;
                }
            }
            tiles.push(encode(&samples, tile_w, 3, 8, 1));
        }
    }
    let mut fields = image_fields(width as u32, height as u32, 8, LOSSLESS_JPEG, LINEAR_RAW, 3);
    if strips {
        fields.push(Field(ROWS_PER_STRIP, 4, vec![tile as u32]));
    } else {
        fields.extend([
            Field(TILE_WIDTH, 4, vec![tile as u32]),
            Field(TILE_LENGTH, 4, vec![tile as u32]),
        ]);
    }
    fields.extend(extra);
    build(fields, &tiles, !strips, true)
}

#[rstest]
fn lossless_linear_tiles_and_strips_are_stitched_and_clipped(
    #[values(false, true)] strips: bool,
    #[values(false, true)] with_table: bool,
) {
    // 5x3 in 2x2 tiles: a 3x2 grid whose last column and row are clipped. As strips,
    // two of two rows, the second cut short by the image's last row.
    let table = if with_table {
        vec![Field(
            LINEARIZATION_TABLE,
            3,
            (0..256).map(|v| v * 2).collect(),
        )]
    } else {
        vec![]
    };
    let mut bytes = linear_dng(5, 3, 2, strips, table);
    let raw = decode(&bytes).unwrap();
    let scale = if with_table { 2 } else { 1 };
    let expected: Vec<u16> = (0..45).map(|v| v * scale).collect();
    assert_that!(
        (raw.width, raw.height, raw.cpp, raw.cfa),
        eq((5, 3, 3, None))
    );
    assert_that!(raw.data, eq(&expected));
    // White is the table's top without a WhiteLevel tag, else 8 bits' maximum.
    assert_that!(raw.white[0], eq(if with_table { 510.0 } else { 255.0 }));
    // A tile cut short of its declared length is an error, not a panic.
    bytes.truncate(bytes.len() - 20);
    assert!(decode(&bytes).is_err());
}

#[gtest]
fn a_lossy_linear_tile_decodes() {
    let jpeg = include_bytes!("../../testdata/grey16.jpg").to_vec();
    let mut fields = image_fields(16, 16, 8, LOSSY_JPEG, LINEAR_RAW, 3);
    fields.extend([
        Field(TILE_WIDTH, 4, vec![16]),
        Field(TILE_LENGTH, 4, vec![16]),
    ]);
    let raw = decode(&build(fields, &[jpeg], true, true)).unwrap();
    expect_that!(raw.data.len(), eq(16 * 16 * 3));
    expect_that!(raw.data.iter().all(|&v| v.abs_diff(128) <= 4), eq(true));
}

#[rstest]
#[case::not_a_dng(vec![], Error::Unrecognized, "DNGVersion")]
#[case::zero_tile(vec![(TILE_WIDTH, 0)], Error::Damaged, "zero tile size")]
#[case::deflate(vec![(COMPRESSION, 8)], Error::Unsupported, "compression 8")]
#[case::signed(vec![(SAMPLE_FORMAT, 2)], Error::Unsupported, "sample format 2")]
#[case::float_predictor(vec![(SAMPLE_FORMAT, 3), (BITS_PER_SAMPLE, 16), (PREDICTOR, 2)], Error::Unsupported, "predictor 2")]
#[case::cmyk(vec![(PHOTOMETRIC, 5)], Error::Unsupported, "photometric 5")]
#[case::planar(vec![(PLANAR_CONFIGURATION, 2)], Error::Unsupported, "planar")]
#[case::no_width(vec![(IMAGE_WIDTH, 0)], Error::Damaged, "unsupported size")]
#[case::no_height(vec![(IMAGE_LENGTH, 0)], Error::Damaged, "unsupported size")]
#[case::preview_only(vec![(NEW_SUBFILE_TYPE, 1)], Error::Damaged, "full-resolution")]
fn unsupported_and_malformed_files_are_refused(
    #[case] changes: Vec<(u16, u32)>,
    #[case] kind: fn(String) -> Error,
    #[case] message: &str,
) {
    let mut fields = image_fields(4, 4, 8, UNCOMPRESSED, LINEAR_RAW, 3);
    fields.extend([
        Field(TILE_WIDTH, 4, vec![4]),
        Field(TILE_LENGTH, 4, vec![4]),
    ]);
    for (tag, value) in &changes {
        match fields.iter_mut().find(|f| f.0 == *tag) {
            Some(f) => f.2 = vec![*value],
            None => fields.push(Field(*tag, 3, vec![*value])),
        }
    }
    let mut bytes = build(fields, &[vec![0; 48]], true, true);
    if message == "DNGVersion" {
        // Turn the DNGVersion entry into an unknown private tag.
        let at = bytes
            .windows(4)
            .position(|w| w == [0x12, 0xC6, 1, 0])
            .unwrap();
        bytes[at..at + 2].copy_from_slice(&0xC6FFu16.to_le_bytes());
    }
    // The DNG reader itself: without DNGVersion the crate hands a TIFF to `camera`.
    let err = decode_within(&bytes, MAX_PIXELS).unwrap_err();
    assert_that!(err, eq(&kind(err.to_string())));
    assert_that!(err.to_string(), contains_substring(message));
}

#[gtest]
fn limits_hold_before_allocating() {
    // 5x3 is 15 pixels: taken at a limit of 15, refused at 14.
    let bytes = linear_dng(5, 3, 3, true, vec![]);
    expect_that!(decode_within(&bytes, 15), ok(anything()));
    expect_that!(
        decode_within(&bytes, 14),
        err(displays_as(contains_substring("unsupported size")))
    );
    // A 3x3 tile (9 pixels) over a limit of 8, the image itself (5x1) under it.
    let bytes = linear_dng(5, 1, 3, false, vec![]);
    expect_that!(
        decode_within(&bytes, 8),
        err(displays_as(contains_substring("tile is too large")))
    );
}

/// Rationals for `values`, as numerator-denominator pairs over `denominator`.
fn ratios(values: &[u32], denominator: u32) -> Vec<u32> {
    values.iter().flat_map(|&v| [v, denominator]).collect()
}

/// The identity colour matrix, calibrated under D65.
fn d65_identity() -> Vec<Field> {
    vec![
        Field(CALIBRATION_ILLUMINANT[0], 3, vec![21]),
        Field(COLOR_MATRIX[0], 10, ratios(&[1, 0, 0, 0, 1, 0, 0, 0, 1], 1)),
    ]
}

/// Set the count of a little-endian file's `tag` entry, leaving its values where they are.
fn set_count(bytes: &mut [u8], tag: u16, count: u32) {
    let entries = usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
    let at = (0..entries)
        .map(|i| 10 + 12 * i)
        .find(|&at| bytes[at..at + 2] == tag.to_le_bytes())
        .unwrap();
    bytes[at + 4..at + 8].copy_from_slice(&count.to_le_bytes());
}

#[gtest]
fn linear_levels_and_colour_are_read_per_sample() {
    let bytes = linear_dng(
        5,
        3,
        2,
        false,
        [
            Field(BLACK_LEVEL_REPEAT_DIM, 3, vec![1, 2]),
            Field(BLACK_LEVEL, 3, vec![1, 2, 3, 4, 5, 6]),
            Field(BLACK_LEVEL_DELTA_H, 5, ratios(&[0, 10, 20, 30, 40], 1)),
            // Two deltas for three rows: ignored.
            Field(BLACK_LEVEL_DELTA_V, 5, ratios(&[7, 7], 1)),
            Field(WHITE_LEVEL, 3, vec![200, 210, 220]),
            Field(ANALOG_BALANCE, 5, ratios(&[2, 1, 1], 1)),
        ]
        .into_iter()
        .chain(d65_identity())
        .collect(),
    );
    let raw = decode(&bytes).unwrap();
    // Column 1, sample 2: pattern entry (0, 1)'s third level, 6, plus column 1's delta.
    expect_that!(raw.black.at(0, 1, 2, 3), eq(16.0));
    expect_that!(raw.black.at(2, 0, 1, 3), eq(2.0));
    expect_that!(raw.black.rows.is_empty(), eq(true));
    expect_that!(raw.white, eq([200.0, 210.0, 220.0]));
    // AnalogBalance times the colour matrix, the shot read as lit by D65.
    assert_close(raw.xyz_to_cam, color::diag([2.0, 1.0, 1.0]));
    let neutral = [2.0 * color::D65[0], 1.0, color::D65[2]];
    for (got, want) in raw.neutral.iter().zip(neutral) {
        expect_that!(*got, near(want, 1e-5));
    }
}

fn assert_close(got: Option<Matrix>, want: Matrix) {
    let got = got.expect("a colour matrix");
    for (g, w) in got.iter().flatten().zip(want.iter().flatten()) {
        assert_that!(*g, near(*w, 1e-4), "{got:?} against {want:?}");
    }
}

/// `m` as an SRATIONAL matrix tag, to five places.
fn matrix_field(tag: u16, m: Matrix) -> Field {
    let values: Vec<u32> = m
        .iter()
        .flatten()
        .map(|&v| (v * 100_000.0).round() as i32 as u32)
        .collect();
    Field(tag, 10, ratios(&values, 100_000))
}

const UNDER_A: Matrix = [[3.0, 0.2, 0.0], [0.1, 2.0, 0.1], [0.0, 0.3, 1.0]];
const UNDER_D65: Matrix = [[1.0, 0.0, 0.1], [0.2, 2.0, 0.0], [0.0, 0.1, 3.0]];

/// A camera calibrated under illuminant A and under D65.
fn two_calibrations() -> Vec<Field> {
    vec![
        Field(CALIBRATION_ILLUMINANT[0], 3, vec![17]),
        Field(CALIBRATION_ILLUMINANT[1], 3, vec![21]),
        matrix_field(COLOR_MATRIX[0], UNDER_A),
        matrix_field(COLOR_MATRIX[1], UNDER_D65),
    ]
}

/// The two calibrations' blend at a shot of white `xyz`.
fn blend_at(xyz: [f32; 3]) -> Matrix {
    let (a, d65) = (color::white_of(17).unwrap(), color::D65);
    let g = color::weight(
        color::temperature(xyz),
        color::temperature(a),
        color::temperature(d65),
    );
    color::lerp(&UNDER_A, &UNDER_D65, g)
}

#[rstest]
#[case::under_a(color::white_of(17).unwrap(), UNDER_A)]
#[case::under_d65(color::D65, UNDER_D65)]
// D50 is a quarter of the way from D65 to A in inverse temperature.
#[case::under_d50(color::D50, blend_at(color::D50))]
fn calibrations_are_blended_at_the_shot_temperature(
    #[case] white: [f32; 3],
    #[case] blended: Matrix,
) {
    let [x, y] = color::xyz_to_xy(white).unwrap();
    let mut extra = two_calibrations();
    extra.push(Field(
        AS_SHOT_WHITE_XY,
        5,
        ratios(
            &[(x * 1e6).round() as u32, (y * 1e6).round() as u32],
            1_000_000,
        ),
    ));
    let raw = decode(&cfa_dng(12, true, extra).0).unwrap();
    assert_close(
        raw.xyz_to_cam,
        color::mul(&blended, &color::adapt(color::D65, white)),
    );
    let neutral = color::apply(&blended, white);
    for (got, want) in raw.neutral.iter().zip(neutral) {
        assert_that!(*got, near(want, 1e-3 * want));
    }
}

#[test]
fn d50_blends_a_quarter_of_illuminant_a() {
    let m = blend_at(color::D50);
    // UNDER_A[0][0] is 3 and UNDER_D65[0][0] 1: 1 + 2 * 0.235.
    assert_that!(m[0][0], near(1.47, 0.01));
}

#[test]
fn an_as_shot_neutral_settles_on_its_white() {
    // The neutral a D50-lit shot gives: iterating from it must find D50 again.
    let blended = blend_at(color::D50);
    let neutral = color::apply(&blended, color::D50);
    let mut extra = two_calibrations();
    extra.push(Field(
        AS_SHOT_NEUTRAL,
        5,
        ratios(&neutral.map(|v| (v * 1e6).round() as u32), 1_000_000),
    ));
    let raw = decode(&cfa_dng(12, true, extra).0).unwrap();
    assert_close(
        raw.xyz_to_cam,
        color::mul(&blended, &color::adapt(color::D65, color::D50)),
    );
}

/// A ForwardMatrix, taking the unit reference neutral to D50 as the specification needs.
const FORWARD: Matrix = [
    [0.6, 0.3, 0.064_22],
    [0.25, 0.7, 0.05],
    [0.0, 0.1, 0.725_21],
];

#[gtest]
fn a_forward_matrix_maps_camera_colour_to_d50() {
    let neutral = [0.5, 1.0, 0.8];
    let raw = decode(
        &cfa_dng(
            12,
            true,
            vec![
                Field(CALIBRATION_ILLUMINANT[0], 3, vec![21]),
                matrix_field(COLOR_MATRIX[0], UNDER_D65),
                matrix_field(FORWARD_MATRIX[0], FORWARD),
                Field(ANALOG_BALANCE, 5, ratios(&[2, 1, 1], 1)),
                Field(AS_SHOT_NEUTRAL, 5, ratios(&[5, 10, 8], 10)),
            ],
        )
        .0,
    )
    .unwrap();
    // Camera to D50 XYZ is FM * inverse(diag(reference)) * inverse(AB), the reference
    // neutral being inverse(AB) * neutral.
    let back = color::diag([0.5, 1.0, 1.0]);
    let reference = color::apply(&back, neutral);
    let to_d50 = color::mul(
        &color::mul(&FORWARD, &color::diag(reference.map(|r| 1.0 / r))),
        &back,
    );
    let want = color::mul(
        &color::inverse(&to_d50).unwrap(),
        &color::adapt(color::D65, color::D50),
    );
    assert_close(raw.xyz_to_cam, want);
    // So D65 white reaches the camera as its neutral.
    let seen = color::apply(&raw.xyz_to_cam.unwrap(), color::D65);
    for k in 0..3 {
        expect_that!(seen[k] / seen[1], near(neutral[k], 1e-4));
    }
}

#[test]
fn a_forward_matrix_for_one_calibration_of_two_is_unused() {
    let decode_with = |extra: Vec<Field>| {
        let mut fields = two_calibrations();
        fields.push(Field(AS_SHOT_NEUTRAL, 5, ratios(&[5, 10, 8], 10)));
        fields.extend(extra);
        decode(&cfa_dng(12, true, fields).0).unwrap().xyz_to_cam
    };
    let without = decode_with(vec![]).unwrap();
    assert_close(
        decode_with(vec![matrix_field(FORWARD_MATRIX[0], FORWARD)]),
        without,
    );
    // With both, it is used.
    let both = [
        matrix_field(FORWARD_MATRIX[0], FORWARD),
        matrix_field(FORWARD_MATRIX[1], FORWARD),
    ];
    let with_both = decode_with(both.to_vec()).unwrap();
    assert_that!((with_both[0][0] - without[0][0]).abs(), gt(1e-2));
    // A hue/saturation map after them does not stop them being used.
    let mut fields = both.to_vec();
    fields.extend(hue_sat_map([6, 2], &[[10.0, 1.0, 1.0]; 12], &[]));
    assert_close(decode_with(fields), with_both);
}

/// FLOAT values.
fn floats(tag: u16, values: &[f32]) -> Field {
    Field(tag, 11, values.iter().map(|v| v.to_bits()).collect())
}

/// Hue/saturation map tags: `dims`, and the two tables, either left out when empty.
fn hue_sat_map(dims: [u32; 2], one: &[[f32; 3]], two: &[[f32; 3]]) -> Vec<Field> {
    let mut fields = vec![Field(PROFILE_HUE_SAT_MAP_DIMS, 4, dims.to_vec())];
    for (tag, table) in PROFILE_HUE_SAT_MAP_DATA.into_iter().zip([one, two]) {
        if !table.is_empty() {
            fields.push(floats(tag, table.as_flattened()));
        }
    }
    fields
}

/// Decode a camera calibrated under A and D65 with `extra`, shot under D50.
fn under_d50(extra: Vec<Field>) -> Raw {
    let [x, y] = color::D50_XY;
    let mut fields = two_calibrations();
    fields.push(Field(
        AS_SHOT_WHITE_XY,
        5,
        ratios(
            &[(x * 1e6).round() as u32, (y * 1e6).round() as u32],
            1_000_000,
        ),
    ));
    fields.extend(extra);
    decode(&cfa_dng(12, true, fields).0).unwrap()
}

#[gtest]
fn hue_sat_maps_are_blended_like_the_matrices() {
    let raw = under_d50(hue_sat_map(
        [6, 2],
        &[[10.0, 1.0, 1.0]; 12],
        &[[30.0, 2.0, 0.5]; 12],
    ));
    let map = raw.hue_sat_map.unwrap();
    expect_that!(map.divisions, eq([6, 2, 1]));
    expect_that!(map.srgb_value, eq(false));
    // D50 takes about a quarter of the A calibration, the first.
    let g = blend_at(color::D50)[0][0] / 2.0 - 0.5;
    let want = [
        10.0 * g + 30.0 * (1.0 - g),
        g + 2.0 * (1.0 - g),
        g + 0.5 * (1.0 - g),
    ];
    for e in &map.entries {
        for k in 0..3 {
            expect_that!(e[k], near(want[k], 1e-4));
        }
    }
}

#[rstest]
#[case::only_the_first(&[[10.0, 1.0, 1.0]; 12], &[], 10.0)]
#[case::only_the_second(&[], &[[30.0, 1.0, 1.0]; 12], 30.0)]
fn a_lone_hue_sat_map_is_taken_as_it_is(
    #[case] one: &[[f32; 3]],
    #[case] two: &[[f32; 3]],
    #[case] shift: f32,
) {
    let map = under_d50(hue_sat_map([6, 2], one, two))
        .hue_sat_map
        .unwrap();
    assert_that!(map.entries, each(eq(&[shift, 1.0, 1.0])));
}

#[gtest]
fn a_hue_sat_map_reads_its_value_divisions_and_encoding() {
    let mut fields = hue_sat_map([2, 2], &[[0.0, 1.0, 1.0]; 12], &[]);
    fields[0] = Field(PROFILE_HUE_SAT_MAP_DIMS, 4, vec![2, 2, 3]);
    fields.push(Field(PROFILE_HUE_SAT_MAP_ENCODING, 4, vec![1]));
    let map = under_d50(fields).hue_sat_map.unwrap();
    expect_that!(map.divisions, eq([2, 2, 3]));
    expect_that!(map.srgb_value, eq(true));
}

#[rstest]
#[case::no_hue_divisions(vec![0, 2], 0)]
#[case::one_saturation_division(vec![12, 1], 12)]
#[case::no_value_divisions(vec![6, 2, 0], 12)]
#[case::one_dimension(vec![12], 12)]
#[case::too_many_divisions(vec![1 << 11, 1 << 10], 12)]
#[case::too_few_entries(vec![6, 2], 11)]
#[case::too_many_entries(vec![6, 2], 13)]
fn malformed_hue_sat_maps_are_ignored(#[case] dims: Vec<u32>, #[case] entries: usize) {
    let mut fields = hue_sat_map([0, 0], &vec![[0.0, 1.0, 1.0]; entries], &[]);
    fields[0] = Field(PROFILE_HUE_SAT_MAP_DIMS, 4, dims);
    assert_that!(under_d50(fields).hue_sat_map, none());
}

#[gtest]
fn the_look_table_and_tone_curve_are_read() {
    let raw = under_d50(vec![
        Field(PROFILE_LOOK_TABLE_DIMS, 4, vec![2, 2, 2]),
        floats(PROFILE_LOOK_TABLE_DATA, [[5.0, 1.0, 1.0]; 8].as_flattened()),
        Field(PROFILE_LOOK_TABLE_ENCODING, 4, vec![1]),
        floats(PROFILE_TONE_CURVE, &[0.0, 0.0, 0.25, 0.5, 1.0, 1.0]),
    ]);
    let look = raw.look_table.unwrap();
    expect_that!(look.divisions, eq([2, 2, 2]));
    expect_that!(look.srgb_value, eq(true));
    expect_that!(look.entries, each(eq(&[5.0, 1.0, 1.0])));
    expect_that!(
        raw.tone_curve,
        some(eq(&vec![[0.0, 0.0], [0.25, 0.5], [1.0, 1.0]]))
    );
    // A hue/saturation map's tags are not the look table's.
    expect_that!(raw.hue_sat_map, none());
}

/// An SRATIONAL tag of one value, `n / d`.
fn signed(tag: u16, n: i32, d: i32) -> Field {
    Field(tag, 10, vec![n as u32, d as u32])
}

#[rstest]
#[case::none(vec![], 0.0)]
#[case::baseline(vec![signed(BASELINE_EXPOSURE, -3, 4)], -0.75)]
#[case::offset(vec![signed(BASELINE_EXPOSURE_OFFSET, 1, 2)], 0.5)]
#[case::both_add(vec![signed(BASELINE_EXPOSURE, 3, 2), signed(BASELINE_EXPOSURE_OFFSET, -1, 4)], 1.25)]
#[case::held_to_16_ev(vec![signed(BASELINE_EXPOSURE, 100, 1)], 16.0)]
#[case::the_sum_too(vec![signed(BASELINE_EXPOSURE, -12, 1), signed(BASELINE_EXPOSURE_OFFSET, -12, 1)], -16.0)]
#[case::no_value(vec![Field(BASELINE_EXPOSURE, 10, vec![])], 0.0)]
#[case::a_zero_denominator(vec![signed(BASELINE_EXPOSURE, 1, 0)], 0.0)]
fn baseline_exposure_is_read_with_its_offset(#[case] extra: Vec<Field>, #[case] ev: f32) {
    assert_that!(
        decode(&cfa_dng(12, true, extra).0).unwrap().exposure,
        eq(ev)
    );
}

#[rstest]
#[case::held("Blackmagic URSA 4K\0", 4, 1.0)]
#[case::already_low("Blackmagic URSA 4K\0", -1, -1.0)]
#[case::another_maker("Sigma fp\0", 4, 4.0)]
fn a_blackmagic_cameras_exposure_is_held_to_1_ev(
    #[case] model: &str,
    #[case] asked: i32,
    #[case] ev: f32,
) {
    let model = model.bytes().map(u32::from).collect();
    let extra = vec![
        Field(UNIQUE_CAMERA_MODEL, 2, model),
        signed(BASELINE_EXPOSURE, asked, 1),
    ];
    assert_that!(
        decode(&cfa_dng(12, true, extra).0).unwrap().exposure,
        eq(ev)
    );
}

/// Floats of 0..1, the usual range, whose white may be left out; and ones in a sensor's own
/// units, which are kept as they are.
#[rstest]
#[case::no_white_level(None, 1.0, 65535.0)]
#[case::white_of_one(Some(1), 1.0, 65535.0)]
#[case::white_of_1024(Some(1024), 1024.0, 65535.0)]
#[case::sensor_units(Some(8192), 8192.0, 8192.0)]
fn low_float_samples_keep_their_detail(
    #[case] tag: Option<u32>,
    #[case] top: f32,
    #[case] white: f32,
) {
    let stored = [0.0, 0.125, 0.25, 0.5, 0.75, 1.0].map(|v| v * top);
    let tile = stored.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut fields = image_fields(3, 2, 32, UNCOMPRESSED, LINEAR_RAW, 1);
    fields.push(Field(SAMPLE_FORMAT, 3, vec![3]));
    // Black at an eighth of white.
    fields.push(Field(BLACK_LEVEL, 5, vec![top as u32, 8]));
    fields.extend(tag.map(|v| Field(WHITE_LEVEL, 4, vec![v])));
    let raw = decode(&build(fields, &[tile], false, true)).unwrap();
    assert_that!(raw.white, eq([white; 3]));
    assert_that!(raw.black.levels, elements_are![eq(white / 8.0)]);
    let want = [0.0, 0.125, 0.25, 0.5, 0.75, 1.0].map(|v| (v * white).round() as u16);
    assert_that!(raw.data, eq(&want.to_vec()));
}

#[test]
fn monochrome_images_take_baseline_exposure_too() {
    let mut fields = image_fields(2, 2, 8, UNCOMPRESSED, LINEAR_RAW, 1);
    fields.push(signed(BASELINE_EXPOSURE, 1, 1));
    let raw = decode(&build(fields, &[vec![1, 2, 3, 4]], false, true)).unwrap();
    assert_that!(raw.exposure, eq(1.0));
}

#[rstest]
#[case::an_odd_count(&[0.0, 0.0, 1.0, 1.0, 0.5])]
#[case::one_point(&[0.0, 0.0])]
#[case::not_from_zero(&[0.1, 0.0, 1.0, 1.0])]
#[case::not_to_one(&[0.0, 0.0, 0.9, 1.0])]
#[case::not_rising(&[0.0, 0.0, 0.5, 0.2, 0.5, 0.4, 1.0, 1.0])]
#[case::not_finite(&[0.0, 0.0, 0.5, f32::NAN, 1.0, 1.0])]
fn malformed_tone_curves_give_way_to_the_default(#[case] values: &[f32]) {
    let raw = under_d50(vec![floats(PROFILE_TONE_CURVE, values)]);
    assert_that!(raw.tone_curve, some(eq(&DNG_TONE_CURVE.to_vec())));
}

#[test]
fn a_camera_profile_without_a_tone_curve_takes_the_default() {
    assert_that!(
        under_d50(vec![]).tone_curve,
        some(eq(&DNG_TONE_CURVE.to_vec()))
    );
}

#[test]
fn linear_images_take_no_default_tone_curve() {
    let raw = decode(&linear_dng(4, 4, 4, false, d65_identity())).unwrap();
    assert_that!(raw.tone_curve, none());
}

// Where each takes a mid-grey card, 0.18: a DNG as Adobe renders it, a camera file brighter.
#[rstest]
#[case::dng(&DNG_TONE_CURVE, 0.387)]
#[case::camera(&DEFAULT_TONE_CURVE, 0.44)]
fn the_default_tone_curves_rise_from_black_to_white(
    #[case] points: &[[f32; 2]],
    #[case] grey: f32,
) {
    assert_that!(points[0], eq([0.0, 0.0]));
    assert_that!(points[points.len() - 1], eq([1.0, 1.0]));
    assert!(
        points
            .windows(2)
            .all(|w| w[0][0] < w[1][0] && w[0][1] <= w[1][1])
    );
    // The spline through them rises too, and only reaches white at white.
    let curve = color::spline(points);
    let samples: Vec<f32> = (0..=1000).map(|i| curve(i as f32 / 1000.0)).collect();
    assert!(samples.windows(2).all(|w| w[1] >= w[0]));
    assert!(samples[..990].iter().all(|&v| v < 1.0));
    assert_that!(curve(0.18), near(grey, 0.01));
}

#[test]
fn a_look_table_without_its_divisions_is_ignored() {
    let raw = under_d50(vec![
        Field(PROFILE_LOOK_TABLE_DIMS, 4, vec![2, 1, 2]),
        floats(PROFILE_LOOK_TABLE_DATA, [[5.0, 1.0, 1.0]; 4].as_flattened()),
    ]);
    assert_that!(raw.look_table, none());
}

#[test]
fn monochrome_images_have_no_profile_rendering() {
    let mut fields = image_fields(2, 2, 8, UNCOMPRESSED, LINEAR_RAW, 1);
    fields.push(floats(PROFILE_TONE_CURVE, &[0.0, 0.0, 1.0, 1.0]));
    let raw = decode(&build(fields, &[vec![1, 2, 3, 4]], false, true)).unwrap();
    assert_that!(raw.tone_curve, none());
}

#[rstest]
#[case::not_finite([f32::NAN, 1.0, 1.0])]
#[case::negative_saturation([0.0, -1.0, 1.0])]
#[case::negative_value([0.0, 1.0, -1.0])]
fn hue_sat_maps_with_bad_entries_are_ignored(#[case] bad: [f32; 3]) {
    let mut table = [[0.0, 1.0, 1.0]; 12];
    table[7] = bad;
    assert_that!(
        under_d50(hue_sat_map([6, 2], &table, &[])).hue_sat_map,
        none()
    );
}

#[rstest]
#[case::one_level_for_the_whole_pattern(vec![64], Some(64.0))]
#[case::two_levels_for_four(vec![64, 65], None)]
#[case::none_at_all(vec![], None)]
fn black_level_lists_must_match_their_pattern(
    #[case] levels: Vec<u32>,
    #[case] expected: Option<f32>,
    #[values(vec![2, 2], vec![0, 2])] dim: Vec<u32>,
) {
    let (bytes, _) = cfa_dng(
        12,
        true,
        vec![
            Field(BLACK_LEVEL_REPEAT_DIM, 3, dim),
            Field(BLACK_LEVEL, 3, levels),
        ],
    );
    match expected {
        Some(level) => assert_that!(decode(&bytes).unwrap().black.at(1, 1, 0, 1), eq(level)),
        None => assert_that!(
            decode(&bytes).unwrap_err().to_string(),
            contains_substring("black levels")
        ),
    }
}

#[test]
fn white_levels_must_be_one_or_one_per_sample() {
    let bytes = linear_dng(5, 3, 2, false, vec![Field(WHITE_LEVEL, 3, vec![200, 210])]);
    let err = decode(&bytes).unwrap_err();
    assert_that!(err.to_string(), contains_substring("level lists"));
}

#[gtest]
fn malformed_areas_and_crops_fall_back_to_the_whole_image() {
    let (bytes, _) = cfa_dng(
        12,
        true,
        vec![
            Field(ACTIVE_AREA, 4, vec![0, 2]),
            Field(DEFAULT_CROP_ORIGIN, 5, ratios(&[1, 1], 1)),
            Field(DEFAULT_CROP_SIZE, 5, ratios(&[2], 1)),
        ],
    );
    let raw = decode(&bytes).unwrap();
    expect_that!(raw.active_area, eq((0, 0, 6, 4)));
    expect_that!(raw.crop, eq((0, 0, 6, 4)));
}

#[test]
fn a_crop_size_without_an_origin_starts_at_the_corner() {
    let (bytes, _) = cfa_dng(
        12,
        true,
        vec![Field(DEFAULT_CROP_SIZE, 5, ratios(&[4, 3], 1))],
    );
    assert_that!(decode(&bytes).unwrap().crop, eq((0, 0, 4, 3)));
}

/// An opcode list's bytes: a 4-byte WarpFisheye (opcode 2, not read) per flag,
/// big-endian.
fn opcode_list(flags: &[u32]) -> Vec<u32> {
    let mut words = vec![flags.len() as u32];
    for &f in flags {
        words.extend([2, 0x0103_0000, f, 4, 0]);
    }
    words
        .iter()
        .flat_map(|w| w.to_be_bytes())
        .map(u32::from)
        .collect()
}

#[rstest]
#[case::all_optional(opcode_list(&[1, 3]), None)]
#[case::one_required(opcode_list(&[1, 2]), Some("required opcode 2"))]
#[case::cut_short(opcode_list(&[1])[..20].to_vec(), Some("truncated"))]
#[case::empty(vec![], None)]
#[case::count_cut_short(vec![0, 0], Some("truncated"))]
fn required_opcodes_are_refused_and_optional_ones_skipped(
    #[values(0, 1, 2)] list: usize,
    #[case] bytes: Vec<u32>,
    #[case] refusal: Option<&str>,
) {
    let (dng, _) = cfa_dng(12, true, vec![Field(OPCODE_LISTS[list], 7, bytes)]);
    match refusal {
        None => assert!(decode(&dng).is_ok()),
        Some(message) => {
            let err = decode(&dng).unwrap_err().to_string();
            assert_that!(err, contains_substring(message));
            assert_that!(err, contains_substring(format!("OpcodeList{}", list + 1)));
        }
    }
}

#[test]
fn planar_configuration_is_moot_for_one_sample() {
    let (bytes, _) = cfa_dng(12, true, vec![Field(PLANAR_CONFIGURATION, 3, vec![2])]);
    assert!(decode(&bytes).is_ok());
}

#[rstest]
#[case::rggb([0, 1, 1, 2], true)]
#[case::bggr([2, 1, 1, 0], true)]
#[case::grbg([1, 0, 2, 1], true)]
#[case::gbrg([1, 2, 0, 1], true)]
#[case::greens_in_a_row([1, 1, 0, 2], false)]
#[case::greens_in_a_column([1, 0, 1, 2], false)]
#[case::two_reds([1, 0, 0, 1], false)]
fn only_bayer_filters_are_taken(#[case] pattern: [u8; 4], #[case] bayer: bool) {
    let (bytes, _) = cfa_dng(
        12,
        true,
        vec![Field(CFA_PATTERN, 1, pattern.map(u32::from).to_vec())],
    );
    match decode(&bytes) {
        Ok(raw) => assert_that!((bayer, raw.cfa), eq((true, Some(Cfa::bayer(pattern))))),
        Err(e) => {
            assert!(!bayer, "{pattern:?}: {e}");
            assert_that!(e.to_string(), contains_substring("not a Bayer"));
        }
    }
}

#[rstest]
#[case::rggb([0, 1, 1, 2], Some(true))]
#[case::gbrg([1, 2, 0, 1], Some(false))]
#[case::bggr([2, 1, 1, 0], None)]
fn gopro_vc5_strips_decode_under_the_two_filters_gopro_writes(
    #[case] pattern: [u8; 4],
    #[case] red_first: Option<bool>,
) {
    use vc5_tests::{SIDE, flat, zeros};
    let stream = flat(zeros);
    let side = SIDE as u32;
    let mut fields = image_fields(side, side, 16, vc5::COMPRESSION, CFA, 1);
    fields.extend([
        Field(ROWS_PER_STRIP, 4, vec![side]),
        Field(CFA_REPEAT_PATTERN_DIM, 3, vec![2, 2]),
        Field(CFA_PATTERN, 1, pattern.map(u32::from).to_vec()),
    ]);
    let got =
        decode(&build(fields, std::slice::from_ref(&stream), false, true)).map(|raw| raw.data);
    match red_first {
        Some(red_first) => {
            let want = vc5::decode(&stream, SIDE, SIDE, red_first).unwrap();
            assert_that!(got.unwrap(), eq(&want));
        }
        None => assert_that!(
            got.err().unwrap().to_string(),
            contains_substring("neither RGGB nor GBRG")
        ),
    }
}

/// A 4x3 RGB image of 16-bit samples `(i * 997 + 123) % 65536`, lossless JPEG XL
/// (made by ffmpeg's libjxl).
const SMALL_JXL: [u8; 112] = [
    0x00, 0x00, 0x00, 0x0c, 0x4a, 0x58, 0x4c, 0x20, 0x0d, 0x0a, 0x87, 0x0a, 0x00, 0x00, 0x00, 0x14,
    0x66, 0x74, 0x79, 0x70, 0x6a, 0x78, 0x6c, 0x20, 0x00, 0x00, 0x00, 0x00, 0x6a, 0x78, 0x6c, 0x20,
    0x00, 0x00, 0x00, 0x09, 0x6a, 0x78, 0x6c, 0x6c, 0x0a, 0x00, 0x00, 0x00, 0x47, 0x6a, 0x78, 0x6c,
    0x63, 0xff, 0x0a, 0x10, 0x30, 0xfc, 0x40, 0x02, 0x08, 0x00, 0x01, 0x00, 0xc8, 0x00, 0x4b, 0x38,
    0x69, 0x98, 0xca, 0x83, 0xf7, 0x4b, 0x28, 0x04, 0x48, 0x78, 0x64, 0x50, 0xdd, 0xb6, 0x1e, 0x41,
    0xd2, 0xa0, 0x8c, 0x01, 0x2e, 0x10, 0x0c, 0xc0, 0xb6, 0x1f, 0xaf, 0x7b, 0x57, 0xe5, 0x3f, 0x2a,
    0x86, 0x2a, 0xaf, 0xf2, 0x2a, 0x9f, 0xab, 0x2a, 0xaf, 0xf2, 0x01, 0xb0, 0x00, 0x60, 0x0c, 0x00,
];

#[gtest]
fn a_jpeg_xl_tile_gives_back_its_integers() {
    let want: Vec<u16> = (0..36u32)
        .map(|i| ((i * 997 + 123) % 65536) as u16)
        .collect();
    expect_that!(jpeg_xl(&SMALL_JXL, 4, 3, 3), ok(eq(&want)));
    // Taller places take it; another width, channel count, or damage is refused.
    expect_that!(jpeg_xl(&SMALL_JXL, 4, 8, 3), ok(eq(&want)));
    expect_that!(jpeg_xl(&SMALL_JXL, 5, 3, 3), err(anything()));
    expect_that!(jpeg_xl(&SMALL_JXL, 4, 2, 3), err(anything()));
    expect_that!(jpeg_xl(&SMALL_JXL, 4, 3, 1), err(anything()));
    expect_that!(jpeg_xl(&SMALL_JXL[..60], 4, 3, 3), err(anything()));
}

const RED_FIRST: [u32; 8] = [0, 1, 2, 1, 2, 1, 0, 1];
const BLUE_FIRST: [u32; 8] = [2, 1, 0, 1, 0, 1, 2, 1];

pub(crate) fn fuzz_seeds() -> Vec<(&'static str, Vec<u8>)> {
    vec![(
        "superccd-sr.dng",
        superccd_dng(&RED_FIRST, 2, [2, 1, 13, 10], vec![]),
    )]
}

/// A 16-bit SuperCCD DNG, 20x14 with an active area from (2, 1): red 300, green 200 and blue
/// 100 over black 20 in the default crop (`x`, `y`, width, height in that area), 60000 around
/// it. A second photodiode reads the same. `extra` replaces fields of the same tag.
fn superccd_dng(pattern: &[u32; 8], cpp: u32, crop: [u32; 4], extra: Vec<Field>) -> Vec<u8> {
    let (w, h) = (20u32, 14u32);
    let [x, y, cw, ch] = crop;
    let mut samples = Vec::new();
    for (row, col) in (0..h).flat_map(|row| (0..w).map(move |col| (row, col))) {
        // From the active area's corner; left of it and above it wraps round, outside the crop.
        let (r, c) = (row.wrapping_sub(1), col.wrapping_sub(2));
        let inside = (x..x + cw).contains(&c) && (y..y + ch).contains(&r);
        let colour = pattern[(r % 2 * 4 + c % 4) as usize];
        let v = if inside { 320 - 100 * colour } else { 60000 };
        samples.extend(vec![v as u16; cpp as usize]);
    }
    let strip = pack(&samples, (w * cpp) as usize, 16, true);
    let mut fields = image_fields(w, h, 16, UNCOMPRESSED, CFA, cpp);
    fields.extend([
        Field(ROWS_PER_STRIP, 4, vec![h]),
        Field(CFA_REPEAT_PATTERN_DIM, 3, vec![2, 4]),
        Field(CFA_PATTERN, 1, pattern.to_vec()),
        Field(CFA_LAYOUT, 3, vec![2]),
        Field(BLACK_LEVEL, 3, vec![20; cpp as usize]),
        Field(WHITE_LEVEL, 3, vec![60000; cpp as usize]),
        Field(ACTIVE_AREA, 4, vec![1, 2, h, w]),
        Field(DEFAULT_CROP_ORIGIN, 4, vec![x, y]),
        Field(DEFAULT_CROP_SIZE, 4, vec![cw, ch]),
    ]);
    fields.retain(|f| extra.iter().all(|e| e.0 != f.0));
    fields.extend(extra);
    build(fields, &[strip], false, true)
}

#[rstest]
#[case::red_first(&RED_FIRST, 1, [2, 1, 12, 10])]
#[case::blue_first(&BLUE_FIRST, 1, [2, 1, 12, 10])]
#[case::from_the_other_row(&RED_FIRST, 1, [2, 2, 12, 10])]
#[case::from_the_corner(&RED_FIRST, 1, [0, 0, 12, 10])]
// An odd corner moves in a column, and the width to whole repeats of the filter.
#[case::from_a_green_column(&RED_FIRST, 1, [1, 1, 15, 10])]
#[case::two_photodiodes(&RED_FIRST, 2, [2, 1, 12, 10])]
fn a_superccd_filter_is_turned_upright(
    #[case] pattern: &[u32; 8],
    #[case] cpp: u32,
    #[case] crop: [u32; 4],
) {
    let raw = decode(&superccd_dng(pattern, cpp, crop, vec![])).unwrap();
    // 12 columns by 10 rows, their pitch the diagonal of a site: 5 and 9 steps of 1.41.
    assert_that!((raw.width, raw.height, raw.cpp), eq((7, 12, 3)));
    assert_that!(
        (raw.active_area, raw.crop),
        eq(((0, 0, 7, 12), (0, 0, 7, 12)))
    );
    assert_that!(raw.cfa, none());
    assert_that!(raw.white, each(eq(59980.0)));
    assert_that!(raw.black.levels, each(eq(0.0)));
    // Still a camera image: toned as one.
    assert_that!(raw.tone_curve, some(eq(&DNG_TONE_CURVE.to_vec())));
    let pixels = raw.data.as_chunks::<3>().0;
    assert_that!(pixels[6 * 7 + 3], eq([300, 200, 100]));
    // Nothing from outside the crop.
    for (k, most) in [300, 200, 100].into_iter().enumerate() {
        assert_that!(pixels.iter().map(|p| p[k]).max(), some(eq(most)));
    }
    raw.develop().unwrap();
}

#[test]
fn two_staggered_rows_are_enough() {
    let raw = decode(&superccd_dng(&RED_FIRST, 1, [2, 1, 12, 2], vec![])).unwrap();
    assert_that!((raw.width, raw.height), eq((7, 1)));
}

/// One plane's identity warp: 1, then six coefficients and a centre as doubles.
const WARP: [u32; 17] = [
    1,
    0x3FF0_0000,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0x3FE0_0000,
    0,
    0x3FE0_0000,
    0,
];

/// An opcode list's bytes, of one opcode and its parameters.
fn one_opcode(id: u32, words: &[u32]) -> Vec<u32> {
    let head = [1, id, 0x0103_0000, 0, 4 * words.len() as u32];
    let bytes = head.iter().chain(words).flat_map(|w| w.to_be_bytes());
    bytes.map(u32::from).collect()
}

#[rstest]
#[case::other_layout(vec![Field(CFA_LAYOUT, 3, vec![3])], "SuperCCD")]
#[case::other_pattern(vec![Field(CFA_PATTERN, 1, vec![1, 0, 1, 2, 1, 2, 1, 0])], "SuperCCD")]
#[case::other_size(vec![Field(CFA_REPEAT_PATTERN_DIM, 3, vec![4, 2])], "SuperCCD")]
#[case::vignetting(vec![Field(OPCODE_LISTS[1], 7, one_opcode(3, &[0; 14]))], "staggered")]
#[case::warp(vec![Field(OPCODE_LISTS[2], 7, one_opcode(1, &WARP))], "staggered")]
#[case::narrow(vec![Field(DEFAULT_CROP_SIZE, 4, vec![3, 10])], "too small")]
#[case::low(vec![Field(DEFAULT_CROP_SIZE, 4, vec![12, 1])], "too small")]
fn other_staggered_images_are_refused(#[case] changes: Vec<Field>, #[case] message: &str) {
    let bytes = superccd_dng(&RED_FIRST, 1, [2, 1, 12, 10], changes);
    let err = decode(&bytes).unwrap_err();
    assert_that!(err.to_string(), contains_substring(message));
}

#[gtest]
fn a_less_sensitive_photodiode_sets_the_exposure() {
    let (w, h) = (4u32, 2u32);
    let strip = pack(&[16000, 1000].repeat(8), 8, 16, true);
    let mut fields = image_fields(w, h, 16, UNCOMPRESSED, CFA, 2);
    fields.extend([
        Field(ROWS_PER_STRIP, 4, vec![h]),
        Field(CFA_REPEAT_PATTERN_DIM, 3, vec![2, 2]),
        Field(CFA_PATTERN, 1, vec![0, 1, 1, 2]),
        Field(BASELINE_EXPOSURE, 10, vec![3, 1]),
    ]);
    let raw = decode(&build(fields, &[strip], false, true)).unwrap();
    expect_that!((raw.cpp, raw.cfa), eq((1, Some(Cfa::bayer([0, 1, 1, 2])))));
    expect_that!(raw.data, each(eq(16000)));
    // No room above 16 bits' white, and four stops between the two.
    expect_that!(raw.exposure, near(3.0 - 4.0, 1e-3));
}

#[gtest]
fn two_samples_take_a_level_each() {
    let two = || Some(vec![10.0, 20.0]);
    expect_that!(per_sample(two(), 2, 1.0), ok(eq(&[10.0, 20.0, 20.0])));
    expect_that!(per_sample(two(), 3, 1.0), err(anything()));
}

#[rstest]
#[case::x_trans(6, b"GGRGGBGGBGGRBRGRBGGGBGGRGGRGGBRBGBRG".to_vec(), true)]
#[case::cmyg(2, vec![3, 4, 5, 6], false)]
#[case::too_big(7, vec![1; 49], false)]
fn filters_up_to_6x6_of_red_green_and_blue_are_taken(
    #[case] n: u32,
    #[case] pattern: Vec<u8>,
    #[case] taken: bool,
) {
    let colours: Vec<u32> = pattern
        .iter()
        .map(|&c| match c {
            b'R' => 0,
            b'G' => 1,
            b'B' => 2,
            c => u32::from(c),
        })
        .collect();
    let (bytes, _) = cfa_dng(
        12,
        true,
        vec![
            Field(CFA_REPEAT_PATTERN_DIM, 3, vec![n, n]),
            Field(CFA_PATTERN, 1, colours.clone()),
        ],
    );
    match decode(&bytes) {
        Ok(raw) => {
            assert!(taken);
            let cfa = raw.cfa.unwrap();
            assert_that!(cfa.size(), eq((6, 6)));
            assert_that!(u32::from(cfa.at(1, 2)), eq(colours[8]));
        }
        Err(e) => assert!(!taken, "{e}"),
    }
}

#[rstest]
#[case::as_shot_neutral(Field(AS_SHOT_NEUTRAL, 5, ratios(&[1, 2, 4], 4)), [0.25, 0.5, 1.0])]
// Unusable as-shot tags leave the shot lit by D65.
#[case::a_zero_neutral(Field(AS_SHOT_NEUTRAL, 5, ratios(&[0, 1, 1], 1)), color::D65)]
#[case::d65_white(Field(AS_SHOT_WHITE_XY, 5, ratios(&[3127, 3290], 10_000)), [0.950_456, 1.0, 1.089_058])]
#[case::white_without_blue(Field(AS_SHOT_WHITE_XY, 5, ratios(&[1, 1], 2)), color::D65)]
fn the_neutral_comes_from_the_shot(#[case] field: Field, #[case] expected: [f32; 3]) {
    let mut extra = d65_identity();
    extra.push(field);
    let raw = decode(&cfa_dng(12, true, extra).0).unwrap();
    for (got, want) in raw.neutral.iter().zip(expected) {
        assert_that!(*got, near(want, 1e-4));
    }
}

#[test]
fn a_white_of_no_luminance_is_ignored() {
    // With every matrix entry positive, x / 0 would reach the camera as an infinite but
    // positive neutral. D65's is taken instead: its XYZ summed by every row.
    let raw = decode(
        &cfa_dng(
            12,
            true,
            vec![
                Field(CALIBRATION_ILLUMINANT[0], 3, vec![21]),
                Field(COLOR_MATRIX[0], 10, ratios(&[1; 9], 1)),
                Field(AS_SHOT_WHITE_XY, 5, vec![3, 10, 0, 1]),
            ],
        )
        .0,
    )
    .unwrap();
    assert_that!(raw.neutral, each(near(color::D65.iter().sum(), 1e-4)));
}

#[test]
fn without_a_colour_matrix_the_neutral_is_still_read() {
    let raw = decode(
        &cfa_dng(
            12,
            true,
            vec![Field(AS_SHOT_NEUTRAL, 5, ratios(&[1, 2, 4], 4))],
        )
        .0,
    )
    .unwrap();
    assert_that!(raw.xyz_to_cam, none());
    assert_that!(raw.neutral, eq([0.25, 0.5, 1.0]));
}

#[rstest]
#[case::offsets(TILE_OFFSETS)]
#[case::byte_counts(TILE_BYTE_COUNTS)]
fn every_tile_must_be_listed(#[case] tag: u16) {
    // 5x3 in 2x2 tiles needs six.
    let mut bytes = linear_dng(5, 3, 2, false, vec![]);
    set_count(&mut bytes, tag, 5);
    let err = decode(&bytes).unwrap_err();
    assert_that!(err.to_string(), contains_substring("fewer tiles"));
}

/// A 5x7 linear DNG in lossless strips of four rows, the last encoding `last_rows`.
fn short_last_strip(last_rows: usize) -> (Vec<u8>, Vec<u16>) {
    let samples: Vec<u16> = (0..105).collect();
    let strips = [
        encode(&samples[..60], 5, 3, 8, 1),
        encode(&samples[60..60 + 15 * last_rows], 5, 3, 8, 1),
    ];
    let mut fields = image_fields(5, 7, 8, LOSSLESS_JPEG, LINEAR_RAW, 3);
    fields.push(Field(ROWS_PER_STRIP, 4, vec![4]));
    (build(fields, &strips, false, true), samples)
}

#[rstest]
#[case::dng_1_0(vec![1, 0, 0, 0], true)]
#[case::dng_1_1(vec![1, 1, 0, 0], false)]
#[case::dng_1_4(vec![1, 4, 0, 0], false)]
fn dng_1_0_codes_the_32768_difference_its_own_way(
    #[case] version: Vec<u32>,
    #[case] extra_bits: bool,
) {
    // 16-bit samples whose differences include 32768, coded the way `version` writes them.
    let samples: Vec<u16> = [0, 32768, 0, 5, 32773, 5].repeat(4);
    let strip = crate::codecs::jpeg::tests::encode_restarting(&samples, 2, 3, 16, 1, 0, extra_bits);
    let mut fields = image_fields(2, 4, 16, LOSSLESS_JPEG, LINEAR_RAW, 3);
    fields.push(Field(DNG_VERSION, 1, version));
    let bytes = build(fields, &[strip], false, true);
    assert_that!(decode(&bytes).map(|r| r.data), ok(eq(&samples)));
}

#[gtest]
fn a_last_strip_may_hold_only_the_rows_left() {
    let (bytes, samples) = short_last_strip(3);
    expect_that!(decode(&bytes).map(|r| r.data), ok(eq(&samples)));
    // A row short of the three left: refused by the stream's sample count.
    let (bytes, _) = short_last_strip(2);
    expect_that!(
        decode(&bytes),
        err(displays_as(contains_substring("lossless JPEG holds")))
    );
}

#[rstest]
#[case::colour_filter(CFA, 1)]
#[case::monochrome(LINEAR_RAW, 1)]
fn lossy_tiles_are_only_taken_for_linear_rgb(#[case] photometric: u32, #[case] cpp: u32) {
    let jpeg = include_bytes!("../../testdata/grey16.jpg").to_vec();
    let mut fields = image_fields(16, 16, 8, LOSSY_JPEG, photometric, cpp);
    fields.extend([
        Field(TILE_WIDTH, 4, vec![16]),
        Field(TILE_LENGTH, 4, vec![16]),
    ]);
    let err = decode(&build(fields, &[jpeg], true, true)).unwrap_err();
    assert_that!(err.to_string(), contains_substring("compression 34892"));
}

/// One small DNG per decoder path, for the fuzzer to start from.
pub(crate) fn seed_files() -> Vec<(&'static str, Vec<u8>)> {
    let jpeg = include_bytes!("../../testdata/grey16.jpg").to_vec();
    let mut lossy = image_fields(16, 16, 8, LOSSY_JPEG, LINEAR_RAW, 3);
    lossy.extend([
        Field(TILE_WIDTH, 4, vec![16]),
        Field(TILE_LENGTH, 4, vec![16]),
    ]);
    let table = vec![Field(
        LINEARIZATION_TABLE,
        3,
        (0..256).map(|v| v * 2).collect(),
    )];
    // One whole-image tile for each other coding, long enough to be read in pieces.
    let tile = |(w, h, bits, compression, photometric, cpp), extra: Vec<Field>, data: Vec<u8>| {
        let mut fields = image_fields(w, h, bits, compression, photometric, cpp);
        fields.extend([
            Field(TILE_WIDTH, 4, vec![w]),
            Field(TILE_LENGTH, 4, vec![h]),
        ]);
        fields.extend(extra);
        build(fields, &[data], true, true)
    };
    let filter = |pattern: [u32; 4]| {
        vec![
            Field(CFA_REPEAT_PATTERN_DIM, 3, vec![2, 2]),
            Field(CFA_PATTERN, 1, pattern.to_vec()),
        ]
    };
    let rough: Vec<u16> = (0..64 * 48).map(|i| (900 + i * 37 % 211) as u16).collect();
    let lossless = |predictor, rows| {
        let comps = 2;
        encode_restarting(&rough, 64 / comps, comps, 12, predictor, rows, false)
    };
    let long = |predictor, rows| {
        let size = (64, 48, 12, LOSSLESS_JPEG, CFA, 1);
        tile(size, filter([0, 1, 1, 2]), lossless(predictor, rows))
    };
    let strips = |halved, interval| {
        let size = (96, 64, 8, LOSSY_JPEG, LINEAR_RAW, 3);
        let jpeg = crate::codecs::jpeg_strips::tests::jpeg(96, 64, halved, interval, 7);
        tile(size, vec![], jpeg)
    };
    let floats: Vec<u8> = (0..16 * 16).flat_map(|i| [i as u8, 0x40]).collect();
    let floats = miniz_oxide::deflate::compress_to_vec_zlib(&floats, 6);
    let mut float = filter([0, 1, 1, 2]);
    float.extend([
        Field(SAMPLE_FORMAT, 3, vec![3]),
        Field(PREDICTOR, 3, vec![34894]),
    ]);
    let side = vc5_tests::SIDE as u32;
    let gopro = (side, side, 16, vc5::COMPRESSION, CFA, 1);
    vec![
        ("cfa_lossless_long.dng", long(1, 0)),
        ("cfa_lossless_predictor_6.dng", long(6, 0)),
        ("cfa_lossless_restarts.dng", long(1, 16)),
        ("linear_lossy_long.dng", strips(false, 0)),
        ("linear_lossy_halved.dng", strips(true, 0)),
        ("linear_lossy_restarts.dng", strips(true, 6)),
        (
            "gopro.gpr",
            tile(
                gopro,
                filter([0, 1, 1, 2]),
                vc5_tests::flat(vc5_tests::detail),
            ),
        ),
        (
            "cfa_float_deflate.dng",
            tile((16, 16, 16, DEFLATE, CFA, 1), float, floats),
        ),
        (
            "linear_jpeg_xl.dng",
            tile(
                (4, 3, 16, JPEG_XL, LINEAR_RAW, 3),
                vec![],
                SMALL_JXL.to_vec(),
            ),
        ),
        ("cfa_12bit_be_strips.dng", cfa_dng(12, false, vec![]).0),
        (
            "cfa_16bit_le_strips.dng",
            cfa_dng(16, true, vec![Field(ACTIVE_AREA, 4, vec![0, 2, 4, 6])]).0,
        ),
        (
            "linear_lossless_tiles.dng",
            linear_dng(5, 3, 2, false, vec![]),
        ),
        (
            "linear_lossless_strips_table.dng",
            linear_dng(5, 3, 2, true, table),
        ),
        ("linear_lossy_tile.dng", build(lossy, &[jpeg], true, true)),
    ]
}

#[test]
fn every_truncation_errors_or_decodes_without_panicking() {
    for bytes in [
        cfa_dng(12, false, vec![]).0,
        linear_dng(5, 3, 2, false, vec![]),
    ] {
        for cut in 0..bytes.len() {
            if let Ok(raw) = decode(&bytes[..cut]) {
                let _ = raw.develop();
            }
        }
    }
}

#[rstest]
#[case::half_ones(2, 0x3c00, 1)]
#[case::half_black(2, 0x67ff, 2047)]
#[case::half_negative(2, 0xc000, 0)]
#[case::half_nan(2, 0x7e00, 0)]
#[case::half_subnormal(2, 0x0001, 0)]
#[case::dng24_black(3, 73 << 16 | 65472, 2047)]
#[case::dng24_negative(3, 1 << 23 | 63 << 16, 0)]
#[case::single_rounds(4, 2047.4f32.to_bits(), 2047)]
#[case::single_saturates(4, 1e9f32.to_bits(), 65535)]
fn stored_floats_become_samples(#[case] bytes: usize, #[case] v: u32, #[case] want: u16) {
    let tile = FloatTile {
        deflated: false,
        predictor: 1,
        scale: 1.0,
        bytes,
        cpp: 1,
        little: true,
    };
    assert_that!(tile.to_u16(v), eq(want));
}

#[rstest]
#[case::half_one_sample(2, 1, 3)]
#[case::dng24_pairs(3, 2, 34894)]
#[case::single_rgb_fours(4, 3, 34895)]
#[case::half_no_predictor(2, 2, 1)]
fn deflated_float_rows_decode(#[case] bytes: usize, #[case] cpp: usize, #[case] predictor: u32) {
    let (row_len, rows) = (7 * cpp, 3);
    let samples: Vec<u16> = (0..row_len * rows)
        .map(|i| (i * 37 % 2000) as u16)
        .collect();
    // Small integers are exact in every format: write each as its float's bits.
    let bits_of = |v: u16| -> u32 {
        let f = f32::from(v).to_bits();
        let (e, m) = ((f >> 23 & 0xff) as i32 - 127, f & 0x7f_ffff);
        match (v, bytes) {
            (0, _) => 0,
            (_, 4) => f,
            (_, 2) => ((e + 15) as u32) << 10 | m >> 13,
            _ => ((e + 63) as u32) << 16 | m >> 7,
        }
    };
    let mut stored = Vec::new();
    for row in samples.chunks(row_len) {
        let words: Vec<u32> = row.iter().map(|&v| bits_of(v)).collect();
        let mut bytes_out: Vec<u8> = if predictor == 1 {
            words
                .iter()
                .flat_map(|w| w.to_le_bytes()[..bytes].to_vec())
                .collect()
        } else {
            (0..bytes)
                .flat_map(|b| {
                    words
                        .iter()
                        .map(move |w| (w >> (8 * (bytes - 1 - b))) as u8)
                })
                .collect()
        };
        if let Some(k) = FLOAT_PREDICTORS.iter().position(|&p| p == predictor) {
            let stride = cpp << k;
            for i in (stride..bytes_out.len()).rev() {
                bytes_out[i] = bytes_out[i].wrapping_sub(bytes_out[i - stride]);
            }
        }
        stored.extend(bytes_out);
    }
    let packed = miniz_oxide::deflate::compress_to_vec_zlib(&stored, 6);
    let tile = FloatTile {
        deflated: true,
        predictor,
        scale: 1.0,
        bytes,
        cpp,
        little: true,
    };
    assert_that!(tile.decode(&packed, row_len, rows).unwrap(), eq(&samples));
    assert_that!(
        tile.decode(&packed, row_len, rows + 1)
            .unwrap_err()
            .to_string(),
        contains_substring("shorter")
    );
}
