//! The part of the current photo on screen, sharp when the canvas is zoomed past its copy.

use super::*;

/// What the canvas last asked for, and the picture of it in the image store.
#[derive(Default)]
pub(super) struct Zoom {
    /// The part on screen as x, y, width and height in fractions of the photo, and the longest
    /// side it is shown at, in screen pixels. None while the canvas copy is sharp enough.
    part: Option<([f64; 4], u32)>,
    running: bool,
    again: bool,
    /// Names each picture, so QML never shows a cached older one.
    seq: u64,
    key: Option<String>,
}

/// The pixels of `image` under `part`, no larger than `side`, and the part they cover in truth:
/// whole pixels.
fn cut(image: &DynamicImage, part: [f64; 4], side: u32) -> (RgbImage, [f64; 4]) {
    let span = |from: f64, len: f64, size: u32| {
        let size = f64::from(size);
        let start = (from * size).floor().clamp(0.0, size - 1.0);
        let end = ((from + len) * size).ceil().clamp(start + 1.0, size);
        (start, end - start)
    };
    let (w, h) = (image.width(), image.height());
    let ((x, across), (y, down)) = (span(part[0], part[2], w), span(part[1], part[3], h));
    let cut = image.crop_imm(x as u32, y as u32, across as u32, down as u32);
    let (w, h) = (f64::from(w), f64::from(h));
    (
        pipeline::scaled(&cut, side),
        [x / w, y / h, across / w, down / h],
    )
}

impl Studio {
    /// Hold the current photo's full-size pixels: the previews and the zoomed canvas follow.
    pub(super) fn hold_image(&mut self, uid: u64, image: Arc<DynamicImage>) {
        self.image = Some((uid, image));
        self.draw_zoom();
    }

    pub(super) fn zoom_to(&mut self, part: [f64; 4], side: i32) {
        let wanted = part.iter().all(|v| v.is_finite()) && part[2] > 0.0 && part[3] > 0.0;
        self.zoom.part = u32::try_from(side)
            .ok()
            .filter(|&side| wanted && side > 0)
            .map(|side| (part, side));
        self.draw_zoom();
    }

    /// Cut out the part on screen: now, or after the one being cut.
    fn draw_zoom(&mut self) {
        let Some((part, side)) = self.zoom.part else {
            return self.show_zoom(None);
        };
        // While the photo is being read or drawn again, `hold_image` comes back here.
        let Some((uid, image)) = self.image.clone() else {
            return;
        };
        if std::mem::replace(&mut self.zoom.running, true) {
            self.zoom.again = true;
            return;
        }
        let handle = self.get_thread_handle();
        thread::spawn(move || {
            let (pixels, part) = cut(&image, part, side);
            handle.invoke_mut(move |studio| studio.zoom_drawn(uid, &image, pixels, part));
        });
    }

    pub(super) fn zoom_drawn(
        &mut self,
        uid: u64,
        image: &Arc<DynamicImage>,
        pixels: RgbImage,
        part: [f64; 4],
    ) {
        self.zoom.running = false;
        // Of a photo left or edited meanwhile, it would show the wrong picture.
        let held = self
            .image
            .as_ref()
            .filter(|held| Arc::ptr_eq(&held.1, image));
        if held.is_some() && self.current_uid() == Some(uid) && self.zoom.part.is_some() {
            self.show_zoom(self.canvases.url(uid).map(|over| (pixels, part, over)));
        }
        if std::mem::take(&mut self.zoom.again) {
            self.draw_zoom();
        }
    }

    /// Show `picture`, which lies over the canvas copy of that URL, or none.
    fn show_zoom(&mut self, picture: Option<(RgbImage, [f64; 4], String)>) {
        if picture.is_none() && self.zoom.key.is_none() {
            return;
        }
        if let Some(key) = self.zoom.key.take() {
            images::remove(&key);
        }
        self.zoomed = picture.map_or(Value::Null, |(pixels, [x, y, w, h], over)| {
            self.zoom.seq += 1;
            let key = format!("zoom/{}", self.zoom.seq);
            let url = images::put(&key, Pixels::Rgb(pixels));
            self.zoom.key = Some(key);
            json!({ "url": url, "over": over, "x": x, "y": y, "w": w, "h": h })
        });
        self.zoomed_changed();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn photo() -> DynamicImage {
        DynamicImage::ImageRgb8(RgbImage::from_fn(100, 50, |x, y| {
            image::Rgb([x as u8, y as u8, 0])
        }))
    }

    #[test]
    fn a_part_is_cut_to_whole_pixels_and_only_ever_shrunk() {
        let (pixels, part) = cut(&photo(), [0.205, 0.5, 0.3, 0.2], 1000);
        assert_eq!(pixels.dimensions(), (31, 10));
        assert_eq!(pixels.get_pixel(0, 0).0, [20, 25, 0]);
        assert_eq!(part, [0.2, 0.5, 0.31, 0.2]);

        let (pixels, part) = cut(&photo(), [0.0, 0.0, 1.0, 1.0], 20);
        assert_eq!(
            (pixels.dimensions(), part),
            ((20, 10), [0.0, 0.0, 1.0, 1.0])
        );

        // Past the photo's edge, as rounding in QML can ask for.
        let (pixels, _) = cut(&photo(), [1.0, 0.9, 0.5, 0.5], 1000);
        assert_eq!(pixels.dimensions(), (1, 5));
    }

    /// The canvas copy changes with an edit, and the sharp part must not lie over the new one.
    #[test]
    fn a_zoomed_part_is_dropped_once_the_photo_changes() {
        let mut studio = Studio::default();
        studio.entries = vec![Entry {
            uid: 7001,
            source: Source::File("a.jpg".into()),
            turn: Turn::default(),
            edit: Some(None),
            rev: 0,
            status: Status::Done,
            size: (100, 50),
            faces: Vec::new(),
            selected: Vec::new(),
            mapped: None,
        }];
        studio.current = 0;
        studio.canvases.put(7001, RgbImage::new(4, 2), None);
        let image = Arc::new(photo());
        studio.image = Some((7001, image.clone()));
        let part = [0.0, 0.0, 0.5, 0.5];
        studio.zoom.part = Some((part, 100));

        studio.zoom_drawn(7001, &image, RgbImage::new(50, 25), part);
        assert_eq!(studio.zoomed["over"], studio.canvases.url(7001).unwrap());
        let key = studio.zoom.key.clone().unwrap();
        assert!(images::holds(&key));

        // Edited while the next was being cut.
        studio.image = None;
        studio.zoom_drawn(7001, &image, RgbImage::new(50, 25), part);
        assert_eq!(
            studio.zoom.key.as_ref(),
            Some(&key),
            "the late one is not shown"
        );

        // Zoomed back out.
        studio.zoom_to([0.0; 4], 0);
        assert!(studio.zoomed.is_null() && !images::holds(&key));
    }
}
