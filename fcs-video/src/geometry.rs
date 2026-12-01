//! The arithmetic around a decoded frame — display rotation, turning its
//! pixels and timing it — kept free of FFmpeg so it can be tested
//! exhaustively without a decoder. Adapted from Rudel's rudel-ffmpeg.

/// The largest frame, in pixels, either side of scaling may allocate.
pub(crate) const MAX_PIXELS: i64 = 64 * 1024 * 1024;

/// How a frame is shown upright: turned `turns` quarter turns clockwise, then
/// mirrored left to right if `mirror`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Orientation {
    pub turns: u32,
    pub mirror: bool,
}

impl Orientation {
    /// Read a 16.16 fixed-point display matrix, as MOV/MP4 store it.
    ///
    /// Cameras write the eight orientations a picture can have: quarter turns,
    /// and for some front cameras the same mirrored. `av_display_rotation_get`
    /// reads only an angle, so it takes a mirror for a half turn and shows the
    /// picture upside down. A mirror is a negative determinant; undoing it on
    /// the first column — the one `av_display_matrix_flip` negates — leaves the
    /// rotation, measured the way `av_display_rotation_get` measures it. Angles
    /// between quarter turns round to the nearest (an arbitrary affine
    /// transform would need libavfilter); a singular matrix shows the
    /// picture as stored.
    pub(crate) fn from_display_matrix(m: &[i32; 9]) -> Self {
        let [a, b, _, c, d, ..] = m.map(f64::from);
        // A matrix that collapses the picture to a line or a point is no
        // orientation at all.
        let determinant = a * d - b * c;
        if determinant == 0.0 {
            return Self::default();
        }
        let mirror = determinant < 0.0;
        let (a, c) = if mirror { (-a, -c) } else { (a, c) };
        let (across, down) = (a.hypot(c), b.hypot(d));
        let counter_clockwise = -(b / down).atan2(a / across).to_degrees();
        Self {
            turns: ((-counter_clockwise / 90.0).round() as i64).rem_euclid(4) as u32,
            mirror,
        }
    }

    /// Whether the shown picture is the stored one on its side.
    pub(crate) fn sideways(self) -> bool {
        self.turns % 2 == 1
    }
}

/// The packed RGBA of a `width`×`height` picture shown as `orientation` says.
/// `row(y)` yields at least row `y`'s `width * 4` bytes, wherever its stride
/// puts it.
pub(crate) fn orient<'a>(
    width: usize,
    height: usize,
    orientation: Orientation,
    row: impl Fn(usize) -> &'a [u8],
) -> Vec<u8> {
    let out_width = if orientation.sideways() {
        height
    } else {
        width
    };
    let mut rgba = vec![0; width * height * 4];
    for y in 0..height {
        let row = &row(y)[..width * 4];
        if orientation == Orientation::default() {
            rgba[y * row.len()..(y + 1) * row.len()].copy_from_slice(row);
            continue;
        }
        for (x, pixel) in row.as_chunks::<4>().0.iter().enumerate() {
            let (ox, oy) = match orientation.turns % 4 {
                0 => (x, y),
                1 => (height - 1 - y, x),
                2 => (width - 1 - x, height - 1 - y),
                _ => (y, width - 1 - x),
            };
            let ox = if orientation.mirror {
                out_width - 1 - ox
            } else {
                ox
            };
            let offset = (oy * out_width + ox) * 4;
            rgba[offset..offset + 4].copy_from_slice(pixel);
        }
    }
    rgba
}

/// `ticks` of a `num/den` second time base in seconds; None for a time base
/// that cannot be one.
pub(crate) fn seconds(ticks: i64, num: i32, den: i32) -> Option<f64> {
    (num > 0 && den > 0).then(|| ticks as f64 * f64::from(num) / f64::from(den))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::{fixture, rstest};

    /// `av_display_rotation_set(degrees)` then `av_display_matrix_flip`, as
    /// libavutil builds them, in 16.16 fixed point.
    fn matrix(counter_clockwise: f64, hflip: bool, vflip: bool) -> [i32; 9] {
        let (sin, cos) = counter_clockwise.to_radians().sin_cos();
        let fixed = |v: f64| (v * 65536.0).round() as i32;
        let mut m = [
            fixed(cos),
            fixed(-sin),
            0,
            fixed(sin),
            fixed(cos),
            0,
            0,
            0,
            1 << 30,
        ];
        for (i, value) in m.iter_mut().enumerate() {
            if (i % 3 == 0 && hflip) || (i % 3 == 1 && vflip) {
                *value = -*value;
            }
        }
        m
    }

    fn shown(turns: u32, mirror: bool) -> Orientation {
        Orientation { turns, mirror }
    }

    // libavutil's angles are counter-clockwise; showing the picture upright
    // turns it back the other way.
    #[rstest]
    #[case::upright(0.0, 0)]
    #[case::quarter_counter_clockwise(90.0, 3)]
    #[case::quarter_clockwise(-90.0, 1)]
    #[case::half(180.0, 2)]
    #[case::half_other_way(-180.0, 2)]
    #[case::three_quarters(270.0, 1)]
    #[case::three_quarters_other_way(-270.0, 3)]
    #[case::full(360.0, 0)]
    #[case::nearly_quarter(-89.0, 1)]
    #[case::rounds_down_below_45(44.0, 0)]
    #[case::rounds_up_above_45(46.0, 3)]
    fn a_rotation_matrix_is_undone_in_clockwise_quarter_turns(
        #[case] degrees: f64,
        #[case] turns: u32,
    ) {
        assert_eq!(
            Orientation::from_display_matrix(&matrix(degrees, false, false)),
            shown(turns, false)
        );
    }

    #[test]
    fn a_phone_held_upright_is_turned_a_quarter_clockwise() {
        // What a phone held upright writes into its MOV.
        let portrait = [0, 65536, 0, -65536, 0, 0, 0, 0, 1 << 30];
        assert_eq!(Orientation::from_display_matrix(&portrait), shown(1, false));
    }

    #[rstest]
    #[case::hflip(0.0, true, false, shown(0, true))]
    // Upside down and mirrored is the same picture flipped vertically.
    #[case::vflip(0.0, false, true, shown(2, true))]
    #[case::both_flips_are_a_half_turn(0.0, true, true, shown(2, false))]
    #[case::quarter_counter_clockwise(90.0, true, false, shown(3, true))]
    #[case::quarter_clockwise(-90.0, true, false, shown(1, true))]
    #[case::half(180.0, true, false, shown(2, true))]
    fn a_mirrored_matrix_is_a_mirror_not_a_half_turn(
        #[case] degrees: f64,
        #[case] hflip: bool,
        #[case] vflip: bool,
        #[case] expected: Orientation,
    ) {
        assert_eq!(
            Orientation::from_display_matrix(&matrix(degrees, hflip, vflip)),
            expected
        );
    }

    #[rstest]
    #[case::zero([0; 9])]
    #[case::flattened_to_a_line([65536, 0, 0, 0, 0, 0, 0, 0, 1 << 30])]
    #[case::all_min([i32::MIN; 9])]
    fn a_singular_matrix_shows_the_picture_as_stored(#[case] m: [i32; 9]) {
        assert_eq!(Orientation::from_display_matrix(&m), Orientation::default());
    }

    /// A 3×2 picture whose pixel at (x, y) is `[x, y, 9, 255]`, stored with
    /// two bytes of row padding as FFmpeg's aligned frames have.
    #[fixture]
    fn picture() -> (Vec<u8>, usize) {
        let stride = 3 * 4 + 2;
        let mut data = vec![0xEE; stride * 2];
        for y in 0..2 {
            for x in 0..3 {
                let at = y * stride + x * 4;
                data[at..at + 4].copy_from_slice(&[x as u8, y as u8, 9, 255]);
            }
        }
        (data, stride)
    }

    fn pixels(rgba: &[u8]) -> Vec<(u8, u8)> {
        rgba.chunks(4).map(|p| (p[0], p[1])).collect()
    }

    // Where each output pixel came from, as its (x, y) in the source:
    //   (0,0) (1,0) (2,0)
    //   (0,1) (1,1) (2,1)
    #[rstest]
    #[case::stored(shown(0, false), [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)])]
    // 2 wide, 3 tall, the bottom row now on the left.
    #[case::quarter(shown(1, false), [(0, 1), (0, 0), (1, 1), (1, 0), (2, 1), (2, 0)])]
    #[case::half(shown(2, false), [(2, 1), (1, 1), (0, 1), (2, 0), (1, 0), (0, 0)])]
    #[case::three_quarters(shown(3, false), [(2, 0), (2, 1), (1, 0), (1, 1), (0, 0), (0, 1)])]
    #[case::mirrored(shown(0, true), [(2, 0), (1, 0), (0, 0), (2, 1), (1, 1), (0, 1)])]
    // Turned on its side, then each 2-wide row read right to left.
    #[case::quarter_mirrored(shown(1, true), [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)])]
    // A half turn mirrored is a vertical flip.
    #[case::half_mirrored(shown(2, true), [(0, 1), (1, 1), (2, 1), (0, 0), (1, 0), (2, 0)])]
    fn orient_places_each_pixel_and_skips_row_padding(
        picture: (Vec<u8>, usize),
        #[case] orientation: Orientation,
        #[case] expected: [(u8, u8); 6],
    ) {
        let (data, stride) = picture;
        let rgba = orient(3, 2, orientation, |y| &data[y * stride..]);
        assert_eq!(pixels(&rgba), expected);
        assert!(rgba.chunks(4).all(|p| p[2..] == [9, 255]), "padding leaked");
    }

    #[rstest]
    fn four_quarter_turns_are_the_identity_and_two_mirrors_cancel(picture: (Vec<u8>, usize)) {
        let (data, stride) = picture;
        let stored = orient(3, 2, Orientation::default(), |y| &data[y * stride..]);
        let mut rgba = stored.clone();
        let (mut width, mut height) = (3, 2);
        for _ in 0..4 {
            rgba = orient(width, height, shown(1, false), |y| &rgba[y * width * 4..]);
            (width, height) = (height, width);
        }
        assert_eq!(rgba, stored);
        let once = orient(3, 2, shown(0, true), |y| &stored[y * 12..]);
        assert_eq!(orient(3, 2, shown(0, true), |y| &once[y * 12..]), stored);
    }

    #[rstest]
    #[case::start(0, 1, 25, 0.0)]
    #[case::one_frame_at_25(1, 1, 25, 0.04)]
    #[case::ntsc(3003, 1001, 30_000, 3003.0 * 1001.0 / 30_000.0)]
    #[case::before_the_start(-50, 1, 100, -0.5)]
    fn seconds_divides_by_the_time_base(
        #[case] ticks: i64,
        #[case] num: i32,
        #[case] den: i32,
        #[case] expected: f64,
    ) {
        assert_eq!(seconds(ticks, num, den), Some(expected));
    }

    #[rstest]
    fn seconds_refuses_a_time_base_that_cannot_be_one(
        #[values((1, 0), (0, 1), (-1, 25), (1, -25))] base: (i32, i32),
    ) {
        assert_eq!(seconds(1, base.0, base.1), None);
    }

    // --- properties ----------------------------------------------------------
    //
    // The tables above pin the cases that are easy to reason about; these hold
    // the same functions to the laws they obey for every size and orientation.

    use proptest::prelude::*;

    /// A `width`×`height` picture whose every pixel is distinct, packed.
    fn numbered(width: usize, height: usize) -> Vec<u8> {
        (0..width * height)
            .flat_map(|i| [i as u8, (i >> 8) as u8, 7, 255])
            .collect()
    }

    /// `orient` over packed rows of a `width`-wide picture.
    fn oriented(rgba: &[u8], width: usize, height: usize, orientation: Orientation) -> Vec<u8> {
        orient(width, height, orientation, |y| &rgba[y * width * 4..])
    }

    /// The size `orientation` shows a `width`×`height` picture at.
    fn shown_size(width: usize, height: usize, orientation: Orientation) -> (usize, usize) {
        if orientation.sideways() {
            (height, width)
        } else {
            (width, height)
        }
    }

    fn any_orientation() -> impl Strategy<Value = Orientation> {
        (0..4u32, any::<bool>()).prop_map(|(turns, mirror)| Orientation { turns, mirror })
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn orient_moves_every_pixel_and_loses_none(
            width in 1..24usize,
            height in 1..24usize,
            orientation in any_orientation(),
        ) {
            let picture = numbered(width, height);
            let out = oriented(&picture, width, height, orientation);
            prop_assert_eq!(out.len(), picture.len());
            let mut before: Vec<_> = picture.chunks(4).collect();
            let mut after: Vec<_> = out.chunks(4).collect();
            before.sort();
            after.sort();
            prop_assert_eq!(before, after);
        }

        #[test]
        fn quarter_turns_add_up(
            width in 1..16usize,
            height in 1..16usize,
            first in 0..4u32,
            second in 0..4u32,
        ) {
            let picture = numbered(width, height);
            let once = |turns| Orientation { turns, mirror: false };
            let turned = oriented(&picture, width, height, once(first));
            let (w, h) = shown_size(width, height, once(first));
            prop_assert_eq!(
                oriented(&turned, w, h, once(second)),
                oriented(&picture, width, height, once((first + second) % 4))
            );
        }

        #[test]
        fn a_mirror_comes_after_the_turn_and_undoes_itself(
            width in 1..16usize,
            height in 1..16usize,
            turns in 0..4u32,
        ) {
            let picture = numbered(width, height);
            let mirror = Orientation { turns: 0, mirror: true };
            let turn = Orientation { turns, mirror: false };
            let turned = oriented(&picture, width, height, turn);
            let (w, h) = shown_size(width, height, turn);
            let mirrored = oriented(&turned, w, h, mirror);
            prop_assert_eq!(
                &mirrored,
                &oriented(&picture, width, height, Orientation { turns, mirror: true })
            );
            prop_assert_eq!(oriented(&mirrored, w, h, mirror), turned);
        }

        #[test]
        fn a_camera_matrix_reads_as_its_turn_and_mirror(
            quarter in -8..8i32,
            // Off a quarter turn by less than half of one.
            wobble in -44.0..44.0f64,
            hflip: bool,
            vflip: bool,
            // A matrix scaled up is the same orientation.
            scale in 1..8i32,
        ) {
            let degrees = f64::from(quarter) * 90.0;
            let upright = Orientation::from_display_matrix(&matrix(degrees, false, false));
            // A vertical flip is a horizontal one turned upside down.
            let expected = match (hflip, vflip) {
                (false, false) => upright,
                (true, false) => shown(upright.turns, true),
                (false, true) => shown((upright.turns + 2) % 4, true),
                (true, true) => shown((upright.turns + 2) % 4, false),
            };
            let mut m = matrix(degrees + wobble, hflip, vflip);
            for value in &mut m[..8] {
                *value *= scale;
            }
            prop_assert_eq!(Orientation::from_display_matrix(&m), expected);
        }

        #[test]
        fn any_matrix_reads_as_some_orientation(m in any::<[i32; 9]>()) {
            prop_assert!(Orientation::from_display_matrix(&m).turns < 4);
        }

        #[test]
        fn seconds_needs_a_positive_time_base(ticks: i64, num: i32, den: i32) {
            let got = seconds(ticks, num, den);
            prop_assert_eq!(got.is_some(), num > 0 && den > 0);
            if let Some(got) = got {
                prop_assert!(got.is_finite());
                prop_assert_eq!(got.signum(), if ticks < 0 { -1.0 } else { 1.0 });
            }
        }

    }
}
