//! Frames from a video file, for face cropping, over the FFmpeg libraries linked into
//! fcs-video. The decode/scaling calls are adapted from Rudel's rudel-ffmpeg, itself adapted
//! from ffmpeg-next and rsmpeg; see NOTICE.md.

#![warn(missing_docs)]

use std::{
    ffi::{CStr, CString, c_int},
    path::Path,
    ptr,
};

use image::RgbaImage;
use thiserror::Error;

#[allow(warnings, clippy::all, clippy::pedantic, unsafe_op_in_unsafe_fn)]
mod ffi {
    include!(concat!(env!("OUT_DIR"), "/ffmpeg.rs"));
}
mod geometry;
mod select;
mod turn;

use ffi::*;
use geometry::{MAX_PIXELS, Orientation, orient, seconds};
pub use select::{Selection, parse_time};

/// Errors produced while opening, seeking, decoding, or parsing times for a video.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum VideoError {
    /// An FFmpeg call failed; holds FFmpeg's message.
    #[error("FFmpeg: {0}")]
    Ffmpeg(String),
    /// FFmpeg could not allocate a context, packet, frame or scaler.
    #[error("FFmpeg allocation failed")]
    AllocationFailed,
    /// FFmpeg could not allocate the decoder context.
    #[error("FFmpeg decoder allocation failed")]
    DecoderAllocationFailed,
    /// The path has a NUL byte, so it cannot be passed to FFmpeg.
    #[error("video path contains a NUL")]
    InteriorNul,
    /// Off Unix, the path is not valid UTF-8, which FFmpeg's file names need there.
    #[error("video path is not valid UTF-8")]
    InvalidPath,
    /// The decoder asked for more input after it had been flushed.
    #[error("FFmpeg requested input after end of stream")]
    UnexpectedAgainAfterEof,
    /// A decoded frame has a zero or negative width or height.
    #[error("invalid video dimensions")]
    InvalidDimensions,
    /// The frame has more pixels than the crate will decode.
    #[error("video frame is too large")]
    FrameTooLarge,
    /// A converted frame's buffer does not match its dimensions.
    #[error("video frame size mismatch")]
    FrameSizeMismatch,
    /// No frame at this time, in seconds: negative, not finite, past the end or never decoded.
    #[error("no frame at {0:.3} s")]
    NoFrameAt(f64),
    /// A time argument could not be parsed; holds the text given.
    #[error("not a time: {0:?} (use seconds like 83.5, or a time like 1:23.5)")]
    InvalidTime(String),
}

/// Alias for results returned by `fcs-video`.
pub type Result<T> = std::result::Result<T, VideoError>;

/// File extensions offered as videos. FFmpeg probes the content, so this only decides
/// which inputs are treated as video rather than as images.
pub const VIDEO_EXTENSIONS: &[&str] = &[
    "mp4", "m4v", "mov", "mkv", "webm", "avi", "wmv", "flv", "mpg", "mpeg", "ts", "mts", "m2ts",
    "3gp", "ogv", "y4m",
];

/// Whether `path` names a video by its extension.
pub fn is_video_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| VIDEO_EXTENSIONS.iter().any(|v| e.eq_ignore_ascii_case(v)))
}

/// One decoded picture, upright as the video is shown.
pub struct Frame {
    /// The picture, rotated by the stream's display matrix.
    pub image: RgbaImage,
    /// Seconds from the start of the video.
    pub time: f64,
    /// `time` times the frame rate, rounded: exact for constant-rate video.
    pub index: u64,
}

impl Frame {
    /// `t00-01-23.456_f002075`: where this frame is, for a file name. Sorts by time.
    pub fn label(&self) -> String {
        let ms = (self.time.max(0.0) * 1000.0).round() as u64;
        format!(
            "t{:02}-{:02}-{:02}.{:03}_f{:06}",
            ms / 3_600_000,
            ms / 60_000 % 60,
            ms / 1000 % 60,
            ms % 1000,
            self.index
        )
    }
}

/// Owns every native allocation; never exposes FFmpeg pointers to its caller.
pub struct Video {
    format: *mut AVFormatContext,
    codec: *mut AVCodecContext,
    packet: *mut AVPacket,
    frame: *mut AVFrame,
    next_frame: *mut AVFrame,
    scaled: *mut AVFrame,
    scaler: *mut SwsContext,
    stream: c_int,
    draining: bool,
    /// The stream's start, in its time base; times are measured from here.
    start: i64,
    rate: f64,
    /// Time of the frame now held in `frame`, if one is.
    current: Option<f64>,
    last_key: Option<f64>,
    /// Longest keyframe interval seen: seeking closer than this redecodes what was decoded.
    key_gap: f64,
    /// The last seek landed past the start, so a frame without a timestamp has nothing to count from.
    mid_stream: bool,
    /// Frames without timestamps were seen: their times count from the start, so seeks rewind there.
    untimed: bool,
}

// SAFETY: the contexts belong to this value alone and FFmpeg allows them to be used from any
// one thread at a time; `&mut self` on every call keeps it to one.
unsafe impl Send for Video {}

fn check(code: c_int) -> Result<c_int> {
    if code >= 0 {
        return Ok(code);
    }
    let mut message = [0; 256];
    unsafe {
        av_strerror(code, message.as_mut_ptr(), message.len());
        Err(VideoError::Ffmpeg(
            CStr::from_ptr(message.as_ptr())
                .to_string_lossy()
                .into_owned(),
        ))
    }
}

/// Encode `path` as an explicit `file:` URL for FFmpeg so colons in file names are never
/// mistaken for a protocol scheme.
///
/// On Unix, raw `OsStr` bytes are preserved without requiring valid UTF-8. On Windows,
/// FFmpeg's `win32_open` converts UTF-8 to UTF-16 internally, and extended-length `\\?\`
/// prefixes from `std::path::absolute` are stripped so `file:` opens local and UNC paths.
fn encode_file_url(path: &Path) -> Result<CString> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let raw = path.as_os_str().as_bytes();
        let mut url = Vec::with_capacity(b"file:".len() + raw.len());
        url.extend_from_slice(b"file:");
        url.extend_from_slice(raw);
        CString::new(url).map_err(|_| VideoError::InteriorNul)
    }
    #[cfg(not(unix))]
    {
        let text = path.to_str().ok_or(VideoError::InvalidPath)?;
        let normalized = strip_windows_verbatim(text);
        CString::new(format!("file:{normalized}")).map_err(|_| VideoError::InteriorNul)
    }
}

#[cfg(any(not(unix), test))]
fn strip_windows_verbatim(path: &str) -> std::borrow::Cow<'_, str> {
    if let Some(unc) = path.strip_prefix(r"\\?\UNC\") {
        std::borrow::Cow::Owned(format!(r"\\{unc}"))
    } else if let Some(local) = path.strip_prefix(r"\\?\") {
        std::borrow::Cow::Borrowed(local)
    } else {
        std::borrow::Cow::Borrowed(path)
    }
}

/// The options `avformat_open_input` is given, freed however `open` returns.
struct Options(*mut AVDictionary);

impl Drop for Options {
    fn drop(&mut self) {
        unsafe { av_dict_free(&mut self.0) }
    }
}

/// Frames per second when the stream does not say: frame numbers need some rate.
const FALLBACK_RATE: f64 = 30.0;
/// Seek rather than decode forward only past this many seconds, or one keyframe interval.
const MIN_SEEK_GAP: f64 = 2.0;

impl Video {
    /// Open the video file at `path`. Only the local file is read: no other protocol, and
    /// no playlist inside it reaching for the network.
    pub fn open(path: &Path) -> Result<Self> {
        let input = encode_file_url(path)?;
        // All pointers are either null or owned, including on partial failure.
        let mut video = Self {
            format: unsafe { avformat_alloc_context() },
            codec: ptr::null_mut(),
            packet: unsafe { av_packet_alloc() },
            frame: unsafe { av_frame_alloc() },
            next_frame: unsafe { av_frame_alloc() },
            scaled: unsafe { av_frame_alloc() },
            scaler: unsafe { sws_alloc_context() },
            stream: 0,
            draining: false,
            start: 0,
            rate: FALLBACK_RATE,
            current: None,
            last_key: None,
            key_gap: 0.0,
            mid_stream: false,
            untimed: false,
        };
        if video.format.is_null()
            || video.packet.is_null()
            || video.frame.is_null()
            || video.next_frame.is_null()
            || video.scaled.is_null()
            || video.scaler.is_null()
        {
            return Err(VideoError::AllocationFailed);
        }
        let mut options = Options(ptr::null_mut());
        // Inherited by every nested open, so a playlist cannot point FFmpeg at the network.
        check(unsafe {
            av_dict_set(
                &mut options.0,
                c"protocol_whitelist".as_ptr(),
                c"file".as_ptr(),
                0,
            )
        })?;
        unsafe {
            (*video.scaler).flags = FCS_BILINEAR as _;
            // On failure this frees the context and nulls the pointer.
            check(avformat_open_input(
                &mut video.format,
                input.as_ptr(),
                ptr::null(),
                &mut options.0,
            ))?;
            check(avformat_find_stream_info(video.format, ptr::null_mut()))?;
            let mut decoder = ptr::null();
            video.stream = check(av_find_best_stream(
                video.format,
                AVMEDIA_TYPE_VIDEO,
                -1,
                -1,
                &mut decoder,
                0,
            ))?;
            let stream = *(*video.format).streams.add(video.stream as usize);
            video.codec = avcodec_alloc_context3(decoder);
            if video.codec.is_null() {
                return Err(VideoError::DecoderAllocationFailed);
            }
            check(avcodec_parameters_to_context(
                video.codec,
                (*stream).codecpar,
            ))?;
            (*video.codec).pkt_timebase = (*stream).time_base;
            // Bound allocation on untrusted video dimensions.
            (*video.codec).max_pixels = MAX_PIXELS;
            // 0 = one decoding thread per core: detection waits on decoding otherwise.
            (*video.codec).thread_count = 0;
            check(avcodec_open2(video.codec, decoder, ptr::null_mut()))?;
            if (*stream).start_time != FCS_NOPTS {
                video.start = (*stream).start_time;
            }
            let rate = av_guess_frame_rate(video.format, stream, ptr::null_mut());
            if rate.num > 0 && rate.den > 0 {
                video.rate = f64::from(rate.num) / f64::from(rate.den);
            }
        }
        Ok(video)
    }

    /// Frames per second, as FFmpeg guesses it; frame numbers are counted at this rate.
    pub fn frame_rate(&self) -> f64 {
        self.rate
    }

    /// Length in seconds, when the container says.
    pub fn duration(&self) -> Option<f64> {
        let duration = unsafe { (*self.format).duration };
        // In AV_TIME_BASE units (microseconds).
        (duration != FCS_NOPTS && duration > 0).then_some(duration as f64 / 1e6)
    }

    fn time_base(&self) -> AVRational {
        unsafe { (**(*self.format).streams.add(self.stream as usize)).time_base }
    }

    /// The frame number of a time in seconds.
    fn index_at(&self, time: f64) -> u64 {
        (time.max(0.0) * self.rate).round() as u64
    }

    /// Decode the next presentation frame into `self.frame` and return its time, or None
    /// once the decoder is fully drained, including delayed B-frames.
    fn decode(&mut self) -> Result<Option<f64>> {
        unsafe {
            loop {
                // FFmpeg clears the destination even when it returns EOF or an error.
                // Keep the last decoded frame and its timestamp together until a new one arrives.
                let received = avcodec_receive_frame(self.codec, self.next_frame);
                if received == 0 {
                    std::mem::swap(&mut self.frame, &mut self.next_frame);
                    av_frame_unref(self.next_frame);
                    let frame = &*self.frame;
                    let base = self.time_base();
                    let time = if frame.best_effort_timestamp == FCS_NOPTS {
                        // Counting from a keyframe mid-stream would give times a linear read
                        // never gave; rewind so exact lookups find the frames they named.
                        if self.current.is_none() && self.mid_stream {
                            self.untimed = true;
                            self.seek(0.0)?;
                            continue;
                        }
                        None
                    } else {
                        seconds(frame.best_effort_timestamp - self.start, base.num, base.den)
                    };
                    // A frame without a timestamp follows the one before it.
                    let time = time
                        .or(self.current.map(|t| t + 1.0 / self.rate))
                        .unwrap_or(0.0);
                    if frame.flags & FCS_FRAME_KEY as c_int != 0 {
                        if let Some(last) = self.last_key.filter(|&last| time > last) {
                            self.key_gap = self.key_gap.max(time - last);
                        }
                        self.last_key = Some(time);
                    }
                    self.current = Some(time);
                    return Ok(Some(time));
                }
                if received == FCS_EOF {
                    return Ok(None);
                }
                if received != FCS_AGAIN {
                    check(received)?;
                }
                if self.draining {
                    return Err(VideoError::UnexpectedAgainAfterEof);
                }
                loop {
                    let read = av_read_frame(self.format, self.packet);
                    if read == FCS_EOF {
                        check(avcodec_send_packet(self.codec, ptr::null()))?;
                        self.draining = true;
                        break;
                    }
                    check(read)?;
                    if (*self.packet).stream_index == self.stream {
                        let sent = avcodec_send_packet(self.codec, self.packet);
                        av_packet_unref(self.packet);
                        check(sent)?;
                        break;
                    }
                    av_packet_unref(self.packet);
                }
            }
        }
    }

    /// Move to the keyframe at or before `time` seconds; the next decode starts there.
    fn seek(&mut self, time: f64) -> Result<()> {
        let time = if self.untimed {
            // Estimated times only hold when counted from the start: decode forward, or rewind.
            if self.current.is_some_and(|current| time >= current) {
                return Ok(());
            }
            0.0
        } else {
            time
        };
        let base = self.time_base();
        let offset = (time * f64::from(base.den) / f64::from(base.num.max(1))) as i64;
        let ticks = self.start.saturating_add(offset);
        unsafe {
            check(av_seek_frame(
                self.format,
                self.stream,
                ticks,
                AVSEEK_FLAG_BACKWARD as c_int,
            ))?;
            avcodec_flush_buffers(self.codec);
            av_packet_unref(self.packet);
            av_frame_unref(self.frame);
        }
        self.draining = false;
        self.mid_stream = ticks > self.start;
        self.current = None;
        // The next keyframe follows a jump, not the last one decoded.
        self.last_key = None;
        Ok(())
    }

    /// The frame `decode` last returned, as upright RGBA at full resolution.
    fn picture(&mut self) -> Result<RgbaImage> {
        // Frame planes/strides come from FFmpeg, and remain alive throughout
        // scaling/copying. Output is an FFmpeg allocation too: its SIMD paths
        // require alignment/padding that a tightly packed Vec does not promise.
        unsafe {
            let frame = &*self.frame;
            if frame.width <= 0 || frame.height <= 0 {
                return Err(VideoError::InvalidDimensions);
            }
            let stream = *(*self.format).streams.add(self.stream as usize);
            // A phone's MOV/MP4 carries its display matrix as stream side
            // data; a frame may carry its own.
            let side = av_frame_get_side_data(self.frame, AV_FRAME_DATA_DISPLAYMATRIX);
            let matrix = if !side.is_null() && (*side).size >= 36 {
                (*side).data
            } else {
                let params = &*(*stream).codecpar;
                let side = av_packet_side_data_get(
                    params.coded_side_data,
                    params.nb_coded_side_data,
                    AV_PKT_DATA_DISPLAYMATRIX,
                );
                if !side.is_null() && (*side).size >= 36 {
                    (*side).data
                } else {
                    ptr::null_mut()
                }
            };
            let orientation = if matrix.is_null() {
                Orientation::default()
            } else {
                Orientation::from_display_matrix(&ptr::read_unaligned(matrix.cast::<[i32; 9]>()))
            };
            let (width, height) = (frame.width, frame.height);
            if i64::from(width) * i64::from(height) > MAX_PIXELS {
                return Err(VideoError::FrameTooLarge);
            }
            if (*self.scaled).width != width || (*self.scaled).height != height {
                av_frame_unref(self.scaled);
                (*self.scaled).format = AV_PIX_FMT_RGBA;
                (*self.scaled).width = width;
                (*self.scaled).height = height;
                check(av_frame_get_buffer(self.scaled, 32))?;
            }
            (*self.scaled).color_range = AVCOL_RANGE_JPEG;
            (*self.scaled).colorspace = AVCOL_SPC_RGB;
            (*self.scaled).color_primaries = frame.color_primaries;
            (*self.scaled).color_trc = frame.color_trc;
            // FFmpeg's frame API handles changing formats and colour metadata.
            check(sws_scale_frame(self.scaler, self.scaled, self.frame))?;
            let scaled = &*self.scaled;
            let rgba = orient(width as usize, height as usize, orientation, |y| {
                std::slice::from_raw_parts(
                    scaled.data[0].offset(y as isize * scaled.linesize[0] as isize),
                    width as usize * 4,
                )
            })
            .ok_or(VideoError::FrameSizeMismatch)?;
            let (out_width, out_height) = if orientation.sideways() {
                (height, width)
            } else {
                (width, height)
            };
            RgbaImage::from_raw(out_width as u32, out_height as u32, rgba)
                .ok_or(VideoError::FrameSizeMismatch)
        }
    }

    /// Decode and return the upright RGBA frame showing at `time` seconds, reusing this open
    /// decoder. Calling this in ascending `time` order decodes forward without reopening the
    /// container or seeking within a keyframe interval.
    pub fn frame_at(&mut self, time: f64) -> Result<Frame> {
        if !time.is_finite() || time < 0.0 {
            return Err(VideoError::NoFrameAt(time));
        }
        if self.duration().is_some_and(|d| time > d) {
            return Err(VideoError::NoFrameAt(time));
        }
        self.lookup_frame(time, 0.5 / self.rate)
    }

    /// Read a frame by its decoded presentation time, as returned by [`Video::frames`].
    /// A nearby frame is never substituted when the original time is missing.
    pub fn frame_at_timestamp(&mut self, time: f64) -> Result<Frame> {
        if !time.is_finite() {
            return Err(VideoError::NoFrameAt(time));
        }
        self.lookup_frame(time, 0.0)
    }

    /// Read a preview, holding the last picture at the end of the video.
    pub fn preview_at(&mut self, time: f64) -> Result<Frame> {
        match self.frame_at(time) {
            Err(VideoError::NoFrameAt(_))
                if time.is_finite() && time >= 0.0 && self.draining && self.current.is_some() =>
            {
                self.current_picture(time)
            }
            result => result,
        }
    }

    fn lookup_frame(&mut self, time: f64, half: f64) -> Result<Frame> {
        match self.current {
            Some(from) if time < from - half => {
                self.seek(time)?;
            }
            _ => {
                let from = self.current.unwrap_or(0.0);
                if time - from > MIN_SEEK_GAP.max(self.key_gap) {
                    let _ = self.seek(time);
                }
            }
        }
        while self.current.is_none_or(|t| t < time - half) {
            if self.decode()?.is_none() {
                return Err(VideoError::NoFrameAt(time));
            }
        }
        if half == 0.0 && self.current != Some(time) {
            return Err(VideoError::NoFrameAt(time));
        }
        self.current_picture(time)
    }

    fn current_picture(&mut self, time: f64) -> Result<Frame> {
        let actual = self.current.ok_or(VideoError::NoFrameAt(time))?;
        Ok(Frame {
            image: self.picture()?,
            time: actual,
            index: self.index_at(actual),
        })
    }

    /// The frames `selection` picks, in time order. Decoding stops at the first error.
    pub fn frames(self, selection: Selection) -> Frames {
        Frames {
            targets: selection.targets(self.rate),
            video: self,
            next: 0,
            last_time: None,
            range: None,
            done: false,
        }
    }

    /// Decode frames within an inclusive playback range. Sampling starts at the first frame
    /// in the range, then picks the first frame at or after each interval from `start`.
    /// Use an interval of zero for every frame, and an infinite `end` for the rest of the video.
    pub fn frames_in_range(mut self, start: f64, end: f64, interval: f64) -> Frames {
        let valid = start.is_finite()
            && start >= 0.0
            && end >= start
            && interval.is_finite()
            && interval >= 0.0;
        if valid && start > MIN_SEEK_GAP {
            let _ = self.seek(start);
        }
        let mut frames = self.frames(Selection::Every(interval));
        frames.range = Some(start..=end);
        frames.done = !valid;
        frames
    }
}

/// The frame showing at `time` seconds into the video at `path`: one frame decoded again
/// later, from a seek to the keyframe before it.
pub fn frame_at(path: &Path, time: f64) -> Result<Frame> {
    Video::open(path)?.frame_at(time)
}

impl Drop for Video {
    fn drop(&mut self) {
        unsafe {
            sws_free_context(&mut self.scaler);
            av_frame_free(&mut self.scaled);
            av_frame_free(&mut self.next_frame);
            av_frame_free(&mut self.frame);
            av_packet_free(&mut self.packet);
            avcodec_free_context(&mut self.codec);
            avformat_close_input(&mut self.format);
        }
    }
}

/// Iterator over the frames a [`Selection`] picks; see [`Video::frames`].
pub struct Frames {
    video: Video,
    targets: select::Targets,
    /// Which target comes next.
    next: usize,
    last_time: Option<f64>,
    range: Option<std::ops::RangeInclusive<f64>>,
    done: bool,
}

impl Frames {
    fn advance(&mut self) -> Result<Option<Frame>> {
        let video = &mut self.video;
        let (start, end) = self
            .range
            .as_ref()
            .map_or((f64::NEG_INFINITY, f64::INFINITY), |range| {
                (*range.start(), *range.end())
            });
        loop {
            let Some(target) = self.targets.get(self.next) else {
                if !self.targets.is_all() {
                    return Ok(None);
                }
                let Some(time) = video.decode()? else {
                    return Ok(None);
                };
                if time < start {
                    continue;
                }
                return if time <= end {
                    video.current_picture(time).map(Some)
                } else {
                    Ok(None)
                };
            };
            let target = target + start.max(0.0);
            self.next += 1;
            if target > end + 1e-9 || video.duration().is_some_and(|d| target > d) {
                return Ok(None);
            }
            // Jump only when decoding forward would cost more than seeking: past a
            // keyframe interval, so the seek cannot land behind where decoding already is.
            // A seek that fails leaves the position alone, and decoding forward still gets there.
            let from = video.current.unwrap_or(0.0);
            if target - from > MIN_SEEK_GAP.max(video.key_gap) {
                let _ = video.seek(target);
            }
            let tolerance = if self.range.is_some() {
                1e-9
            } else {
                0.5 / video.rate
            };
            let earliest = (target - tolerance).max(start);
            while video.current.is_none_or(|t| t < earliest) {
                if video.decode()?.is_none() {
                    return Ok(None);
                }
            }
            let time = video.current.unwrap_or(target);
            if time > end {
                return Ok(None);
            }
            // Two targets can land on the same frame. In a range, use its actual timestamp.
            if self.last_time.is_some_and(|last| {
                if self.range.is_some() {
                    last == time
                } else {
                    video.index_at(last) == video.index_at(time)
                }
            }) {
                continue;
            }
            self.last_time = Some(time);
            return video.current_picture(time).map(Some);
        }
    }
}

impl Iterator for Frames {
    type Item = Result<Frame>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let item = self.advance().transpose();
        self.done = !matches!(item, Some(Ok(_)));
        item
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// A `frames`-frame 4:4:4 Y4M clip at `fps`, whose frame n has luma `luma(n, x)` in
    /// column x. Y4M needs no encoder, so these tests need none either.
    fn clip(
        width: usize,
        height: usize,
        frames: usize,
        fps: u32,
        luma: impl Fn(usize, usize) -> u8,
    ) -> Vec<u8> {
        let mut data = format!("YUV4MPEG2 W{width} H{height} F{fps}:1 Ip A1:1 C444\n").into_bytes();
        for frame in 0..frames {
            data.extend_from_slice(b"FRAME\n");
            for _ in 0..height {
                data.extend((0..width).map(|x| luma(frame, x)));
            }
            data.extend(vec![128; width * height * 2]);
        }
        data
    }

    fn write(dir: &tempfile::TempDir, name: &str, data: &[u8]) -> PathBuf {
        let path = dir.path().join(name);
        std::fs::write(&path, data).unwrap();
        path
    }

    /// `frames` frames at `fps`, frame n flat at luma 16 + 2n so each can be told apart.
    fn numbered(dir: &tempfile::TempDir, frames: usize, fps: u32) -> Video {
        let path = write(
            dir,
            "numbered.y4m",
            &clip(16, 8, frames, fps, |n, _| 16 + 2 * n as u8),
        );
        Video::open(&path).unwrap()
    }

    /// Which frame of `numbered` this is, by its brightness.
    fn which(frame: &Frame) -> u64 {
        // Limited-range luma 16 + 2n expands to about 2.33n full-range grey.
        (f64::from(frame.image.get_pixel(0, 0)[0]) / (255.0 / 219.0) / 2.0).round() as u64
    }

    fn taken(video: Video, selection: Selection) -> Vec<(u64, u64, f64)> {
        video
            .frames(selection)
            .map(|f| f.map(|f| (f.index, which(&f), f.time)).unwrap())
            .collect()
    }

    #[test]
    fn all_yields_every_frame_with_its_number_and_time() {
        let dir = tempfile::tempdir().unwrap();
        let video = numbered(&dir, 10, 10);
        assert_eq!(video.frame_rate(), 10.0);
        let frames = taken(video, Selection::All);
        assert_eq!(frames.len(), 10);
        for (n, &(index, content, time)) in frames.iter().enumerate() {
            assert_eq!((index, content), (n as u64, n as u64));
            assert!((time - n as f64 / 10.0).abs() < 1e-9, "{time}");
        }
    }

    #[test]
    fn duration_is_in_seconds_and_none_when_the_container_does_not_say() {
        let dir = tempfile::tempdir().unwrap();
        let video = numbered(&dir, 25, 10);
        assert_eq!(video.duration(), Some(2.5));
        for unknown in [0, FCS_NOPTS] {
            unsafe { (*video.format).duration = unknown };
            assert_eq!(video.duration(), None);
        }
    }

    #[test]
    fn times_take_the_frame_showing_then_in_order() {
        let dir = tempfile::tempdir().unwrap();
        // 0.35 s falls inside frame 3 (0.3-0.4 s); past the end is nothing.
        let frames = taken(
            numbered(&dir, 10, 10),
            Selection::Times(vec![0.9, 0.35, 0.0, 5.0]),
        );
        let indices: Vec<_> = frames.iter().map(|f| (f.0, f.1)).collect();
        assert_eq!(indices, [(0, 0), (3, 3), (9, 9)]);
    }

    #[test]
    fn frame_numbers_and_steps_pick_those_frames() {
        let dir = tempfile::tempdir().unwrap();
        let frames = taken(numbered(&dir, 10, 10), Selection::Frames(vec![7, 2, 7]));
        assert_eq!(frames.iter().map(|f| f.1).collect::<Vec<_>>(), [2, 7]);
        let frames = taken(numbered(&dir, 10, 10), Selection::Every(0.3));
        assert_eq!(frames.iter().map(|f| f.1).collect::<Vec<_>>(), [0, 3, 6, 9]);
    }

    #[test]
    fn long_steps_seek_and_still_land_on_the_right_frames() {
        let dir = tempfile::tempdir().unwrap();
        // 12 s at 10 fps: every 3 s is past the seek threshold each time.
        let frames = taken(numbered(&dir, 120, 10), Selection::Every(3.0));
        let got: Vec<_> = frames.iter().map(|f| (f.0, f.1)).collect();
        assert_eq!(got, [(0, 0), (30, 30), (60, 60), (90, 90)]);
    }

    #[test]
    fn frame_at_decodes_the_frame_taken_at_that_time_again() {
        let dir = tempfile::tempdir().unwrap();
        drop(numbered(&dir, 120, 10));
        let path = dir.path().join("numbered.y4m");
        let first = Video::open(&path)
            .unwrap()
            .frames(Selection::Times(vec![7.0]))
            .next()
            .unwrap()
            .unwrap();
        let again = frame_at(&path, first.time).unwrap();
        assert_eq!((again.index, which(&again)), (70, 70));
        assert_eq!(again.image, first.image);
        assert!(frame_at(&path, 60.0).is_err());
    }

    #[test]
    fn steps_under_a_frame_yield_each_frame_once() {
        let dir = tempfile::tempdir().unwrap();
        let frames = taken(numbered(&dir, 5, 10), Selection::Every(0.01));
        assert_eq!(
            frames.iter().map(|f| f.1).collect::<Vec<_>>(),
            [0, 1, 2, 3, 4]
        );
    }

    #[test]
    fn a_display_matrix_turns_the_picture_upright() {
        // Left half dark, right half bright.
        let dir = tempfile::tempdir().unwrap();
        let path = write(
            &dir,
            "halves.y4m",
            &clip(64, 16, 1, 25, |_, x| if x < 32 { 32 } else { 200 }),
        );
        let video = Video::open(&path).unwrap();
        // 90° counter-clockwise, as a phone's MOV/MP4 carries it: the left half ends up at
        // the bottom.
        unsafe {
            let stream = *(*video.format).streams.add(video.stream as usize);
            let params = &mut *(*stream).codecpar;
            let side = av_packet_side_data_new(
                &mut params.coded_side_data,
                &mut params.nb_coded_side_data,
                AV_PKT_DATA_DISPLAYMATRIX,
                36,
                0,
            );
            assert!(!side.is_null());
            let matrix: [i32; 9] = [0, -65536, 0, 65536, 0, 0, 0, 0, 1 << 30];
            ptr::copy_nonoverlapping(matrix.as_ptr(), (*side).data.cast(), 9);
        }
        let turned = video.frames(Selection::All).next().unwrap().unwrap().image;
        assert_eq!(turned.dimensions(), (16, 64));
        assert!(
            turned.get_pixel(8, 0)[0] > 150,
            "top is the bright right half"
        );
        assert!(
            turned.get_pixel(8, 63)[0] < 80,
            "bottom is the dark left half"
        );
    }

    #[test]
    fn what_is_not_a_video_is_an_ffmpeg_error() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing.mp4");
        let junk = write(&dir, "junk.mp4", b"not a video at all");
        for path in [missing, junk] {
            let error = Video::open(&path).map(drop).unwrap_err();
            assert!(matches!(error, VideoError::Ffmpeg(_)), "{error:?}");
            assert!(error.to_string().starts_with("FFmpeg: "), "{error}");
        }
    }

    #[test]
    fn decoder_frame_at_steps_forward_repeats_and_seeks_backward() {
        let dir = tempfile::tempdir().unwrap();
        let mut video = numbered(&dir, 40, 10);
        let f3 = video.frame_at(0.3).unwrap();
        assert_eq!((f3.index, which(&f3)), (3, 3));
        // Asking for the same timestamp again reuses the current frame without advancing.
        let f3_again = video.frame_at(0.3).unwrap();
        assert_eq!((f3_again.index, which(&f3_again)), (3, 3));
        // Advancing forward within a GOP decodes forward without reopening.
        let f7 = video.frame_at(0.7).unwrap();
        assert_eq!((f7.index, which(&f7)), (7, 7));
        // Stepping backward seeks and still lands on the right frame.
        let f1 = video.frame_at(0.1).unwrap();
        assert_eq!((f1.index, which(&f1)), (1, 1));
        assert_eq!(
            video.frame_at(-0.5).err(),
            Some(VideoError::NoFrameAt(-0.5))
        );
        assert!(matches!(
            video.frame_at(f64::NAN),
            Err(VideoError::NoFrameAt(_))
        ));
        assert_eq!(
            video.frame_at(99.0).err(),
            Some(VideoError::NoFrameAt(99.0))
        );
    }

    #[test]
    fn untimed_videos_rewind_instead_of_seeking_so_exact_lookups_still_match() {
        let dir = tempfile::tempdir().unwrap();
        let mut video = numbered(&dir, 120, 10);
        video.untimed = true;
        let late = video.frame_at_timestamp(9.0).unwrap();
        assert_eq!(which(&late), 90);
        // Backward: rewinds to the start rather than to a keyframe mid-stream.
        let early = video.frame_at_timestamp(0.2).unwrap();
        assert_eq!((early.time, which(&early)), (0.2, 2));
        assert!(!video.mid_stream);
        let again = video.frame_at_timestamp(9.0).unwrap();
        assert_eq!(which(&again), 90);
    }

    #[test]
    fn exact_lookups_keep_frames_closer_than_half_the_guessed_period_distinct() {
        let dir = tempfile::tempdir().unwrap();
        let mut video = numbered(&dir, 10, 10);
        // A nominal rate can be much lower than the actual spacing of neighboring frames.
        video.rate = 2.0;
        let first = video.frame_at_timestamp(0.4).unwrap();
        let second = video.frame_at_timestamp(0.5).unwrap();
        assert_eq!((first.time, which(&first)), (0.4, 4));
        assert_eq!((second.time, which(&second)), (0.5, 5));
        assert_eq!(
            video.frame_at_timestamp(0.45).err(),
            Some(VideoError::NoFrameAt(0.45))
        );
    }

    #[test]
    fn reaching_eof_keeps_the_last_picture_available() {
        let dir = tempfile::tempdir().unwrap();
        let mut video = numbered(&dir, 5, 10);
        let last = video.frame_at(0.4).unwrap().image;
        assert_eq!(
            video.frame_at(0.49).err(),
            Some(VideoError::NoFrameAt(0.49))
        );
        assert_eq!(video.frame_at(0.4).unwrap().image, last);
        assert_eq!(video.preview_at(0.5).unwrap().image, last);
    }

    #[test]
    fn ranges_include_only_the_selected_frames_and_start_sampling_at_the_in_point() {
        let dir = tempfile::tempdir().unwrap();
        let read = |start, end, interval| {
            numbered(&dir, 10, 10)
                .frames_in_range(start, end, interval)
                .map(|frame| which(&frame.unwrap()))
                .collect::<Vec<_>>()
        };
        assert_eq!(read(0.23, 0.7, 0.0), [3, 4, 5, 6, 7]);
        assert_eq!(read(0.23, 0.7, 0.2), [3, 5, 7]);
        assert_eq!(read(0.4, 0.4, 0.0), [4]);
        assert!(read(0.7, 0.2, 0.0).is_empty());
    }

    #[test]
    fn file_urls_strip_windows_verbatim_prefixes_and_reject_interior_nuls() {
        assert_eq!(
            strip_windows_verbatim(r"\\?\C:\Videos\clip.mp4").as_ref(),
            r"C:\Videos\clip.mp4"
        );
        assert_eq!(
            strip_windows_verbatim(r"\\?\UNC\nas\share\clip.mp4").as_ref(),
            r"\\nas\share\clip.mp4"
        );
        assert_eq!(
            strip_windows_verbatim(r"\\nas\share\clip.mp4").as_ref(),
            r"\\nas\share\clip.mp4"
        );
        assert_eq!(
            encode_file_url(Path::new("a\0b.mp4")),
            Err(VideoError::InteriorNul)
        );
        #[cfg(unix)]
        {
            use std::ffi::OsStr;
            use std::os::unix::ffi::OsStrExt;
            let raw = Path::new(OsStr::from_bytes(b"/tmp/clip-\xff.mp4"));
            assert_eq!(
                encode_file_url(raw).unwrap().as_bytes(),
                b"file:/tmp/clip-\xff.mp4"
            );
        }
    }

    #[test]
    fn a_colon_in_a_file_name_is_not_a_protocol() {
        let dir = tempfile::tempdir().unwrap();
        let path = write(&dir, "take:2.y4m", &clip(16, 8, 1, 25, |_, _| 100));
        // Windows forbids ':' in names; elsewhere this must open the file itself.
        if path.exists() {
            assert!(Video::open(&path).is_ok());
        }
    }

    #[test]
    fn labels_sort_by_time_and_carry_the_frame_number() {
        let frame = |time, index| Frame {
            image: RgbaImage::new(1, 1),
            time,
            index,
        };
        assert_eq!(frame(83.456, 2075).label(), "t00-01-23.456_f002075");
        assert_eq!(frame(3723.0, 7).label(), "t01-02-03.000_f000007");
        assert_eq!(frame(-1.0, 0).label(), "t00-00-00.000_f000000");
    }

    #[test]
    fn video_extensions_are_recognised_in_any_case() {
        assert!(is_video_path(Path::new("a/clip.MP4")));
        assert!(is_video_path(Path::new("clip.mkv")));
        assert!(!is_video_path(Path::new("photo.jpg")));
        assert!(!is_video_path(Path::new("mp4")));
    }
}
