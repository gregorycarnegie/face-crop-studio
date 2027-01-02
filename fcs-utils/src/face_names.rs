//! The names that other programs gave the faces in a photo, as Lightroom, digiKam and Apple's
//! Photos save them: a rectangle and a name in the photo's XMP or its sidecar's.

use crate::{image_utils::guarded, output::NamedFace};
use anyhow::Result;
use fcs_core::BoundingBox;
use fcs_raw::metadata::{self, Region, RegionKind, Regions, Sidecar, xmp::Xmp};
use log::warn;
use std::{fs::File, path::Path};

/// How a photo was turned between its decoding and the search for its faces.
#[derive(Debug, Clone, Copy, Default)]
pub struct Turned {
    /// Whether decoding turned it upright by its orientation tag.
    pub upright: bool,
    /// Whole clockwise quarter turns after that.
    pub quarters: u8,
    /// Then the angle given to [`fcs_core::rotate_photo`], in degrees.
    pub tilt_deg: f32,
}

/// The name saved in `photo` for each of `boxes`, faces found in it once it was `turned` and
/// `size` pixels large.
pub fn face_names(
    photo: &Path,
    size: (u32, u32),
    turned: Turned,
    boxes: &[BoundingBox],
) -> Vec<Option<String>> {
    let mut names = vec![None; boxes.len()];
    if boxes.is_empty() {
        return names;
    }
    let placed = guarded(|| placed_regions(photo, size, turned)).unwrap_or_else(|err| {
        warn!("couldn't read the names in {}: {err:#}", photo.display());
        Vec::new()
    });
    let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
    for (i, (region, _)) in placed.iter().enumerate() {
        for (j, face) in boxes.iter().enumerate() {
            // Programs draw the rectangle more or less tightly, but always about the face.
            if holds_centre(region, face) && holds_centre(face, region) {
                pairs.push((region.iou(face), i, j));
            }
        }
    }
    // The best pair first; a name is of one face, and a face has one name.
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut used = vec![false; placed.len()];
    for (_, i, j) in pairs {
        if !used[i] && names[j].is_none() {
            used[i] = true;
            names[j] = Some(placed[i].1.clone());
        }
    }
    names
}

fn holds_centre(outer: &BoundingBox, inner: &BoundingBox) -> bool {
    let c = inner.center();
    (outer.x..=outer.x + outer.width).contains(&c.x)
        && (outer.y..=outer.y + outer.height).contains(&c.y)
}

/// Every named face saved for `photo`, in pixels of the picture once `turned`.
fn placed_regions(photo: &Path, size: (u32, u32), turned: Turned) -> Vec<(BoundingBox, String)> {
    let Some(regions) = saved_regions(photo) else {
        return Vec::new();
    };
    let decoded = match turned.quarters % 2 {
        0 => size,
        _ => (size.1, size.0),
    };
    let Some(regions) = on_decoded(photo, regions, decoded, turned.upright) else {
        return Vec::new();
    };
    // The orientations that whole quarter turns clockwise undo.
    let regions = regions.upright([1, 6, 3, 8][usize::from(turned.quarters % 4)]);
    let (w, h) = (size.0 as f32, size.1 as f32);
    let (sin, cos) = turned.tilt_deg.to_radians().sin_cos();
    regions
        .list
        .into_iter()
        .filter_map(|region| {
            let (width, height) = (region.width as f32 * w, region.height as f32 * h);
            let (dx, dy) = ((region.x as f32 - 0.5) * w, (region.y as f32 - 0.5) * h);
            let (x, y) = (cos * dx - sin * dy + w / 2.0, sin * dx + cos * dy + h / 2.0);
            let place = BoundingBox {
                x: x - width / 2.0,
                y: y - height / 2.0,
                width,
                height,
            };
            Some((place, region.name?))
        })
        .collect()
}

/// `regions` on the picture of `decoded` pixels; `None` if they are of one with another shape,
/// as when a program cropped the photo and left them behind.
fn on_decoded(
    photo: &Path,
    regions: Regions,
    decoded: (u32, u32),
    upright: bool,
) -> Option<Regions> {
    let (w, h) = decoded;
    if !upright {
        return regions.fit(w, h).then_some(regions);
    }
    let orientation = File::open(photo)
        .ok()
        .and_then(|file| fcs_raw::inspect_from(file).ok())
        .map_or(1, |found| found.orientation);
    let stored = if orientation >= 5 { (h, w) } else { (w, h) };
    if regions.fit(stored.0, stored.1) {
        return Some(regions.upright(orientation));
    }
    // Against the standard, but some programs place them on the upright picture.
    regions.fit(w, h).then_some(regions)
}

/// The named faces in the photo's sidecars, or else in the photo itself.
fn saved_regions(photo: &Path) -> Option<Regions> {
    let sidecars = Sidecar::paths(photo).into_iter().filter_map(|path| {
        let sidecar = Sidecar::open(&path);
        sidecar
            .map_err(|err| warn!("couldn't read {}: {err}", path.display()))
            .ok()
            .map(|sidecar| sidecar.xmp)
    });
    let own = || metadata::read_from(File::open(photo).ok()?).ok()?.xmp;
    sidecars
        .chain(std::iter::once_with(own).flatten())
        .map(|xmp| named(&xmp))
        .find(|regions| !regions.list.is_empty())
}

fn named(xmp: &Xmp) -> Regions {
    let mut regions = Regions::from_xmp(xmp);
    regions
        .list
        .retain(|r| r.name.is_some() && r.kind.is_none_or(|kind| kind == RegionKind::Face));
    regions
}

/// The XMP `packet`, or a new one, with `face` in a picture of `size` pixels.
pub(crate) fn xmp_with_face(
    packet: Option<&str>,
    face: &NamedFace<'_>,
    (width, height): (u32, u32),
) -> Result<String> {
    let mut xmp = packet.map_or_else(|| Ok(Xmp::default()), |p| Xmp::parse(p.as_bytes()))?;
    let [left, top, right, bottom] = face.place.map(|v| f64::from(v.clamp(0.0, 1.0)));
    let mut regions = Regions::new(width, height);
    regions.list.push(Region::face(
        (left + right) / 2.0,
        (top + bottom) / 2.0,
        right - left,
        bottom - top,
        Some(face.name),
    ));
    regions.write_to(&mut xmp);
    Ok(xmp.to_packet()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{DynamicImage, GrayImage, ImageEncoder, Luma, codecs::jpeg::JpegEncoder};
    use rstest::rstest;
    use std::{fs, path::PathBuf};

    /// Where the face is in the stored picture of 240x160: its middle and size, in fractions.
    const FACE: [f64; 4] = [0.3, 0.35, 0.1, 0.15];

    /// A black JPEG, white where the face is, with an orientation tag.
    fn photo(dir: &Path, orientation: u8) -> PathBuf {
        let (w, h) = (240.0, 160.0);
        let [x, y, fw, fh] = FACE;
        let picture = GrayImage::from_fn(240, 160, |px, py| {
            let inside = (f64::from(px) + 0.5 - x * w).abs() < fw * w / 2.0
                && (f64::from(py) + 0.5 - y * h).abs() < fh * h / 2.0;
            Luma([if inside { 255 } else { 0 }])
        });
        // A TIFF of one tag, the orientation.
        let mut exif = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0".to_vec();
        exif.extend([orientation, 0, 0, 0, 0, 0, 0, 0]);
        let path = dir.join("photo.jpg");
        let mut encoder = JpegEncoder::new_with_quality(File::create(&path).unwrap(), 95);
        encoder.set_exif_metadata(exif).unwrap();
        encoder.encode_image(&picture).unwrap();
        path
    }

    fn sidecar(path: PathBuf, size: (u32, u32), place: [f64; 4], name: Option<&str>) {
        let [x, y, w, h] = place;
        let mut regions = Regions::new(size.0, size.1);
        regions.list.push(Region::face(x, y, w, h, name));
        let mut xmp = Xmp::default();
        regions.write_to(&mut xmp);
        fs::write(path, xmp.to_sidecar().unwrap()).unwrap();
    }

    /// The box of what is white in `image`, as a detector would find the face.
    fn white(image: &DynamicImage) -> BoundingBox {
        let grey = image.to_luma8();
        let lit = grey.enumerate_pixels().filter(|(_, _, p)| p[0] > 128);
        let (mut l, mut t, mut r, mut b) = (u32::MAX, u32::MAX, 0, 0);
        for (x, y, _) in lit {
            (l, t, r, b) = (l.min(x), t.min(y), r.max(x + 1), b.max(y + 1));
        }
        BoundingBox {
            x: l as f32,
            y: t as f32,
            width: (r - l) as f32,
            height: (b - t) as f32,
        }
    }

    /// The pixels themselves say where the face went, by the same calls the app turns a photo with.
    #[rstest]
    fn a_name_follows_its_face_however_the_photo_is_turned(
        #[values(1, 2, 3, 4, 5, 6, 7, 8)] orientation: u8,
        #[values(0, 1, 2, 3)] quarters: u8,
        #[values(0.0, 15.0)] tilt_deg: f32,
        #[values(true, false)] upright: bool,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let path = photo(dir.path(), orientation);
        sidecar(dir.path().join("photo.xmp"), (240, 160), FACE, Some("Ann"));
        let mut image = match upright {
            true => crate::load_image(&path).unwrap(),
            false => crate::load_image_raw(&path).unwrap(),
        };
        for _ in 0..quarters {
            image = image.rotate90();
        }
        let image = fcs_core::rotate_photo(&image, tilt_deg).unwrap_or(image);
        let size = (image.width(), image.height());
        let face = white(&image);
        let other = BoundingBox {
            x: size.0 as f32 - face.x - face.width,
            y: size.1 as f32 - face.y - face.height,
            ..face
        };
        let turned = Turned {
            upright,
            quarters,
            tilt_deg,
        };
        let names = face_names(&path, size, turned, &[other, face]);
        assert_eq!(names, [None, Some("Ann".to_owned())]);
        let near = |a: f32, b: f32| assert!((a - b).abs() < 1.5, "{a} is not {b}");
        let (place, _) = placed_regions(&path, size, turned).remove(0);
        near(place.center().x, face.center().x);
        near(place.center().y, face.center().y);
        // The box about a tilted face is larger than the face.
        if tilt_deg == 0.0 {
            near(place.width, face.width);
            near(place.height, face.height);
        }
    }

    /// The saved rectangle is from 60 to 84 across and from 44 to 68 down.
    #[rstest]
    #[case::tighter([66.0, 50.0, 12.0, 12.0], true)]
    #[case::beside_it([90.0, 44.0, 24.0, 24.0], false)]
    #[case::below_it([60.0, 74.0, 24.0, 24.0], false)]
    #[case::reaching_far_across([66.0, 50.0, 100.0, 14.0], false)]
    #[case::reaching_far_down([66.0, 50.0, 14.0, 100.0], false)]
    #[case::in_a_corner_of_it([61.0, 45.0, 8.0, 8.0], false)]
    fn a_name_is_for_a_face_about_the_same_middle(#[case] face: [f32; 4], #[case] named: bool) {
        let dir = tempfile::tempdir().unwrap();
        sidecar(dir.path().join("photo.xmp"), (240, 160), FACE, Some("Ann"));
        let [x, y, width, height] = face;
        let face = BoundingBox {
            x,
            y,
            width,
            height,
        };
        let photo = dir.path().join("photo.jpg");
        let names = face_names(&photo, (240, 160), Turned::default(), &[face]);
        assert_eq!(names[0].is_some(), named);
    }

    #[test]
    fn a_name_goes_to_the_face_it_fits_best_and_to_no_other() {
        let dir = tempfile::tempdir().unwrap();
        let path = photo(dir.path(), 1);
        sidecar(dir.path().join("photo.xmp"), (240, 160), FACE, Some("Ann"));
        let face = white(&crate::load_image(&path).unwrap());
        let wide = BoundingBox {
            x: face.x - 10.0,
            width: face.width + 20.0,
            ..face
        };
        let turned = Turned {
            upright: true,
            ..Turned::default()
        };
        let names = face_names(&path, (240, 160), turned, &[wide, face]);
        assert_eq!(names, [None, Some("Ann".to_owned())]);
        assert!(face_names(&path, (240, 160), turned, &[]).is_empty());
    }

    #[test]
    fn regions_of_another_picture_are_passed_over_and_both_sidecars_are_read() {
        let dir = tempfile::tempdir().unwrap();
        let path = photo(dir.path(), 6);
        let image = crate::load_image(&path).unwrap();
        let (size, face) = ((image.width(), image.height()), white(&image));
        let names = || {
            let turned = Turned {
                upright: true,
                ..Turned::default()
            };
            face_names(&path, size, turned, &[face]).remove(0)
        };
        assert_eq!(size, (160, 240));
        assert_eq!(names(), None, "nothing saved");
        // The first sidecar, as the Develop tab may leave it, names nobody; digiKam's does.
        sidecar(dir.path().join("photo.xmp"), (240, 160), FACE, None);
        let second = || dir.path().join("photo.jpg.xmp");
        sidecar(second(), (240, 160), FACE, Some("Bo"));
        assert_eq!(names().as_deref(), Some("Bo"));
        // Placed on the upright picture, as its size tells.
        let c = face.center();
        let upright = [
            f64::from(c.x) / 160.0,
            f64::from(c.y) / 240.0,
            f64::from(face.width) / 160.0,
            f64::from(face.height) / 240.0,
        ];
        sidecar(second(), (160, 240), upright, Some("Cy"));
        assert_eq!(names().as_deref(), Some("Cy"));
        sidecar(second(), (200, 200), FACE, Some("Di"));
        assert_eq!(names(), None, "of a square picture");
        fs::write(second(), "not XMP").unwrap();
        assert_eq!(names(), None, "a damaged sidecar");
    }
}
