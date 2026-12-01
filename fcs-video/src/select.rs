//! Which frames of a video to take, kept free of FFmpeg so it can be tested without a decoder.

/// Which frames [`crate::Video::frames`] yields.
#[derive(Clone, Debug, PartialEq)]
pub enum Selection {
    /// Every decoded frame.
    All,
    /// One frame each this many seconds, from the start. Not finite or not positive means
    /// every frame; a step under one frame is one frame.
    Every(f64),
    /// The frames showing at these times, in seconds. Negative or not finite ones are dropped.
    Times(Vec<f64>),
    /// These frame numbers, counted at the stream's frame rate from 0.
    Frames(Vec<u64>),
}

/// The times a selection asks for, in order.
#[derive(Debug, PartialEq)]
pub(crate) enum Targets {
    All,
    Every(f64),
    List(Vec<f64>),
}

impl Selection {
    pub(crate) fn targets(&self, rate: f64) -> Targets {
        let sorted = |mut times: Vec<f64>| {
            times.retain(|t| t.is_finite() && *t >= 0.0);
            times.sort_by(f64::total_cmp);
            times.dedup();
            Targets::List(times)
        };
        match self {
            Self::All => Targets::All,
            Self::Every(step) if step.is_finite() && *step > 0.0 => {
                Targets::Every(step.max(1.0 / rate))
            }
            Self::Every(_) => Targets::All,
            Self::Times(times) => sorted(times.clone()),
            Self::Frames(frames) => sorted(frames.iter().map(|&n| n as f64 / rate).collect()),
        }
    }
}

impl Targets {
    /// The `i`th time asked for; None past the last, and always for `All`.
    pub(crate) fn get(&self, i: usize) -> Option<f64> {
        match self {
            Self::All => None,
            Self::Every(step) => Some(i as f64 * step),
            Self::List(times) => times.get(i).copied(),
        }
    }

    pub(crate) fn is_all(&self) -> bool {
        matches!(self, Self::All)
    }
}

/// A time in seconds from `83.5`, `83.5s`, `1:23.5` or `01:01:23.500`.
pub fn parse_time(text: &str) -> Result<f64, crate::VideoError> {
    let trimmed = text.trim();
    let bad = || crate::VideoError::InvalidTime(trimmed.to_string());
    let mut parts = trimmed
        .strip_suffix('s')
        .unwrap_or(trimmed)
        .split(':')
        .rev();
    let seconds: f64 = parts.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
    let mut total = seconds;
    for (unit, part) in [60.0, 3600.0].into_iter().zip(&mut parts) {
        let whole: u32 = part.parse().map_err(|_| bad())?;
        total += f64::from(whole) * unit;
    }
    if parts.next().is_some() || !total.is_finite() || total < 0.0 {
        return Err(bad());
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    #[rstest]
    #[case("83.5", 83.5)]
    #[case("83.5s", 83.5)]
    #[case(" 7 ", 7.0)]
    #[case("1:23.5", 83.5)]
    #[case("01:01:23.500", 3683.5)]
    #[case("0:00", 0.0)]
    fn parses_seconds_and_clock_times(#[case] text: &str, #[case] expected: f64) {
        assert_eq!(parse_time(text), Ok(expected));
    }

    #[rstest]
    #[case("")]
    #[case("-1")]
    #[case("1:2:3:4")]
    #[case("a:10")]
    #[case("-1:10")]
    #[case("inf")]
    #[case("NaN")]
    fn refuses_what_is_not_a_time(#[case] text: &str) {
        assert!(parse_time(text).is_err(), "{text}");
    }

    #[test]
    fn times_and_frames_become_sorted_unique_times() {
        let times = Selection::Times(vec![3.0, -1.0, 1.0, f64::NAN, 3.0]).targets(25.0);
        assert_eq!(times, Targets::List(vec![1.0, 3.0]));
        let frames = Selection::Frames(vec![50, 0, 25]).targets(25.0);
        assert_eq!(frames, Targets::List(vec![0.0, 1.0, 2.0]));
    }

    #[rstest]
    #[case(2.0, Targets::Every(2.0))]
    // Below a frame at 10 fps: one frame.
    #[case(0.01, Targets::Every(0.1))]
    #[case(0.0, Targets::All)]
    #[case(-1.0, Targets::All)]
    #[case(f64::INFINITY, Targets::All)]
    fn every_never_steps_below_one_frame(#[case] step: f64, #[case] expected: Targets) {
        assert_eq!(Selection::Every(step).targets(10.0), expected);
    }

    #[test]
    fn every_counts_up_from_zero_without_end() {
        let every = Selection::Every(1.5).targets(30.0);
        assert_eq!(
            [0, 1, 2, 1000].map(|i| every.get(i)),
            [Some(0.0), Some(1.5), Some(3.0), Some(1500.0)]
        );
        assert!(Selection::All.targets(30.0).get(0).is_none());
    }
}
