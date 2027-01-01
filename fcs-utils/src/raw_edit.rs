//! Editing camera RAW photos: the app's Develop tab. An edit is [`fcs_raw`]'s own recipe, kept in
//! the photo's XMP sidecar, where other programs' data stays as it was.

use crate::image_utils::{decode_raw, guarded};
use anyhow::{Context, Result};
pub use fcs_raw::edit::{DevelopParams, WhiteBalance};
use fcs_raw::{
    Error, Raw,
    edit::{Control, Editor, FrameParams, View},
    metadata::{Sidecar, xmp::ns},
};
use image::RgbImage;
use std::{path::Path, sync::atomic::AtomicBool};

/// Where an edit starts: what [`crate::load_image`] gives, so that the first step of a slider
/// changes only what it says. That leaves most lens corrections off.
pub fn unedited() -> DevelopParams {
    let mut params = DevelopParams::default();
    params.optics.distortion = false;
    params.optics.vignetting = false;
    params
}

/// A RAW photo held open, to render one edit after another.
pub struct RawEditor {
    editor: Editor<Raw>,
}

impl RawEditor {
    /// Decode the photo at `path`.
    pub fn open(path: &Path) -> Result<Self> {
        let mut raw = decode_raw(path)?;
        // Some phones store how much lighter to make each part of the picture. `load_image`
        // leaves that out, so an edit must too, or its first step would change much else.
        if let Some(profile) = &raw.profile
            && profile.gain_table_map().is_some()
        {
            raw.profile = None;
        }
        Ok(Self {
            editor: Editor::new(raw),
        })
    }

    /// The colour temperature and tint the camera chose, if its colours are known.
    pub fn as_shot(&self) -> Option<(f32, f32)> {
        fcs_raw::edit::as_shot(self.editor.raw())
    }

    /// The photo with `params`, upright, at most `longest` pixels on a side or else at its full
    /// size. `None` if `stop` was set meanwhile.
    ///
    /// Every edit of a photo has the same outline, whatever the recipe says of crops and lenses:
    /// face boxes found on one must fit the others.
    pub fn render(
        &self,
        params: &DevelopParams,
        longest: Option<u32>,
        stop: &AtomicBool,
    ) -> Result<Option<RgbImage>> {
        let mut params = params.clone();
        params.frame = FrameParams::default();
        // The one lens correction that `load_image` makes is a DNG's own.
        params.optics.distortion = self.editor.raw().warp.is_some();
        params.optics.barrel = 0.0;
        let view = longest.map_or_else(View::full, |side| View::fit(side as usize));
        let rendered = guarded(|| {
            self.editor
                .render_rgb8(&params, &view, &Control::default().cancel(stop))
        })?;
        match rendered {
            Ok(picture) => {
                RgbImage::from_raw(picture.width as u32, picture.height as u32, picture.pixels)
                    .context("edited RAW image has a mismatched buffer")
                    .map(Some)
            }
            Err(Error::Cancelled(_)) => Ok(None),
            Err(err) => Err(err).context("failed to edit RAW image"),
        }
    }
}

/// The edit saved beside `photo`, if there is one. An error for a sidecar that does not read, or
/// an edit of a later version.
pub fn read_edit(photo: &Path) -> Result<Option<DevelopParams>> {
    let path = Sidecar::find(photo);
    Sidecar::open(&path)
        .and_then(|sidecar| sidecar.xmp.recipe())
        .with_context(|| format!("couldn't read the edit in {}", path.display()))
}

/// Save `edit` beside `photo`, or take the saved one out. Whatever [`read_edit`] refuses is left
/// alone, and so is everything other programs wrote.
pub fn save_edit(photo: &Path, edit: Option<&DevelopParams>) -> Result<()> {
    let path = Sidecar::find(photo);
    until_unchanged(|| {
        let mut sidecar = Sidecar::open(&path)?;
        let saved = sidecar.xmp.recipe()?;
        if saved.as_ref() == edit {
            return Ok(());
        }
        match edit {
            Some(edit) => sidecar.xmp.set_recipe(edit),
            None => {
                // Where `set_recipe` keeps it.
                sidecar.xmp.remove(ns::FCS_RAW, "Develop");
            }
        }
        sidecar.save()
    })
    .with_context(|| format!("couldn't save the edit in {}", path.display()))
}

/// `save`, up to three times more if another program saved the file in between: each makes the
/// change to what that wrote.
fn until_unchanged(mut save: impl FnMut() -> fcs_raw::Result<()>) -> fcs_raw::Result<()> {
    for _ in 0..3 {
        match save() {
            Err(Error::Changed(_)) => {}
            saved => return saved,
        }
    }
    save()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// fixtures/raw/linear.dng in a folder of its own, for a sidecar beside it.
    fn photo() -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("photo.dng");
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../fixtures/raw/linear.dng");
        std::fs::copy(fixture, &path).expect("copy the fixture");
        (dir, path)
    }

    fn mean(image: &RgbImage) -> f64 {
        image.iter().map(|&v| f64::from(v)).sum::<f64>() / image.len() as f64
    }

    #[test]
    fn an_unedited_render_is_what_load_image_gives_and_edits_keep_its_outline() {
        let (_dir, path) = photo();
        let plain = crate::load_image(&path).expect("decodes").to_rgb8();
        assert_eq!(plain.dimensions(), (40, 60), "turned upright");
        let editor = RawEditor::open(&path).expect("opens");
        let go = AtomicBool::new(false);
        let render = |params: &DevelopParams, longest| {
            let image = editor.render(params, longest, &go).expect("renders");
            image.expect("was not stopped")
        };

        let same = render(&unedited(), None);
        assert_eq!(same.dimensions(), plain.dimensions());
        let off = same.iter().zip(plain.iter()).map(|(a, b)| a.abs_diff(*b));
        assert!(off.max() <= Some(2), "the first slider step must not jump");

        let mut edit = unedited();
        edit.exposure = 1.0;
        // What a recipe of another program may hold, and face boxes cannot follow.
        edit.frame.crop = Some([0.25, 0.25, 0.75, 0.75]);
        edit.optics.barrel = 0.5;
        let lighter = render(&edit, None);
        assert_eq!(lighter.dimensions(), plain.dimensions());
        assert!(mean(&lighter) > mean(&plain) + 10.0);
        assert_eq!(render(&edit, Some(30)).dimensions(), (20, 30));
    }

    #[test]
    fn lens_corrections_start_off() {
        let optics = unedited().optics;
        assert!(!optics.distortion && !optics.vignetting);
    }

    #[test]
    fn the_light_the_camera_chose_is_known() {
        let (_dir, path) = photo();
        let light = RawEditor::open(&path).expect("opens").as_shot();
        let (kelvin, tint) = light.expect("the fixture has a colour matrix");
        assert!((kelvin - 5713.0).abs() < 50.0, "{kelvin} K");
        assert!((tint - 79.0).abs() < 2.0, "tint {tint}");
    }

    #[test]
    fn a_save_is_tried_again_only_if_another_program_came_between() {
        // `changed` saves that find the file changed, then `last`: how many were made, and the end.
        let run = |changed: usize, last: fn() -> fcs_raw::Result<()>| {
            let mut saves = 0;
            let saved = until_unchanged(|| {
                saves += 1;
                if saves <= changed {
                    Err(Error::Changed("photo.xmp".into()))
                } else {
                    last()
                }
            });
            (saves, saved)
        };
        let refused = || Err(Error::Inconsistent("no".into()));
        assert!(matches!(run(0, || Ok(())), (1, Ok(()))));
        assert!(matches!(run(2, || Ok(())), (3, Ok(()))));
        assert!(matches!(run(0, refused), (1, Err(Error::Inconsistent(_)))));
        assert!(matches!(run(9, || Ok(())), (4, Err(Error::Changed(_)))));
    }

    #[test]
    fn a_stopped_render_gives_nothing() {
        let (_dir, path) = photo();
        let editor = RawEditor::open(&path).expect("opens");
        let stopped = editor.render(&unedited(), None, &AtomicBool::new(true));
        assert!(stopped.expect("is no error").is_none());
    }

    #[test]
    fn an_edit_is_saved_beside_the_photo_and_taken_out_again() {
        let (dir, path) = photo();
        assert_eq!(read_edit(&path).unwrap(), None);
        save_edit(&path, None).unwrap();
        let sidecar = dir.path().join("photo.xmp");
        assert!(!sidecar.exists(), "no edit, no file");

        // Another program's rating is kept throughout.
        std::fs::write(
            &sidecar,
            r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="4"/></rdf:RDF></x:xmpmeta>"#,
        )
        .unwrap();
        let rated = || {
            std::fs::read_to_string(&sidecar)
                .unwrap()
                .contains("Rating")
        };

        let mut edit = unedited();
        edit.exposure = 0.5;
        save_edit(&path, Some(&edit)).unwrap();
        assert_eq!(read_edit(&path).unwrap(), Some(edit));
        assert!(rated());
        save_edit(&path, None).unwrap();
        assert_eq!(read_edit(&path).unwrap(), None);
        assert!(rated());
    }

    #[test]
    fn a_sidecar_that_does_not_read_is_an_error_and_is_left_alone() {
        let (dir, path) = photo();
        let sidecar = dir.path().join("photo.xmp");
        std::fs::write(&sidecar, "not XMP <").unwrap();
        assert!(read_edit(&path).is_err());
        assert!(save_edit(&path, Some(&unedited())).is_err());
        assert_eq!(std::fs::read_to_string(&sidecar).unwrap(), "not XMP <");
    }

    /// Opt-in, as `load_image_decodes_real_raw_when_sample_provided` is: a real photo's first
    /// slider step must not jump either.
    #[test]
    fn a_real_raw_starts_from_what_load_image_gives() {
        let Ok(sample) = std::env::var("FCS_RAW_SAMPLE") else {
            eprintln!("skipping: FCS_RAW_SAMPLE not set");
            return;
        };
        let plain = crate::load_image(&sample).expect("decodes").to_rgb8();
        let editor = RawEditor::open(Path::new(&sample)).expect("opens");
        let same = editor
            .render(&unedited(), None, &AtomicBool::new(false))
            .expect("renders")
            .expect("was not stopped");
        assert_eq!(same.dimensions(), plain.dimensions());
        let off: f64 = same
            .iter()
            .zip(plain.iter())
            .map(|(a, b)| f64::from(a.abs_diff(*b)))
            .sum::<f64>()
            / plain.len() as f64;
        eprintln!("{sample}: {off:.3} levels apart on average");
        assert!(off < 1.0);
    }
}
