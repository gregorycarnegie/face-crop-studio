//! Settings: applying, saving, and patching them from QML.

use super::*;

impl Studio {
    /// Make `settings` current, save them, and find faces again if the backend or the
    /// confidence floor moved.
    pub(super) fn apply_settings(&mut self, mut settings: AppSettings) {
        settings.detection.sanitize();
        let floor = settings.detection.confidence;
        let floor_moved = floor != self.settings.detection.confidence;
        let previous_gpu = self.settings.gpu.clone();
        let backend_moved = gpu_key(&settings.gpu) != gpu_key(&previous_gpu);
        self.settings = settings;
        self.settings_edited();
        if backend_moved {
            // Re-detects everything once the new engine is up.
            return self.rebuild_engine(previous_gpu);
        }
        // The boxes on screen were found under the old floor.
        if floor_moved {
            let count = self.redetect_all();
            if count > 0 {
                self.note(
                    "info",
                    format!(
                        "Confidence floor {floor:.2}: finding faces again in {}",
                        photos(count)
                    ),
                );
            }
        }
    }

    pub(super) fn settings_edited(&mut self) {
        self.settings.crop.sanitize();
        let saved = self
            .settings_path
            .parent()
            .map_or(Ok(()), fs::create_dir_all)
            .map_err(anyhow::Error::from)
            .and_then(|()| self.settings.save_to_path(&self.settings_path));
        if let Err(err) = saved {
            self.toast(format!("Couldn't save settings: {err}"), String::new());
        }
        self.sync_settings();
        self.settings_changed();
        // The crop overlays on the photo follow the framing.
        self.publish_image();
        self.request_previews();
    }

    pub(super) fn sync_settings(&mut self) {
        // Cheap atomics; covers start-up and every edit, as fcs-gui does.
        fcs_base::configure_telemetry(
            self.settings.telemetry.enabled,
            self.settings.telemetry.level_filter(),
        );
        self.settings_json = serde_json::to_value(&self.settings).unwrap_or_default();
        let crop = &self.settings.crop;
        self.preset_name = fcs_core::preset_by_name(&crop.preset)
            .filter(|p| p.width > 0)
            .map_or_else(String::new, |p| p.name.to_string());
        self.shape_outline = outline(
            &crop.shape,
            crop.output_width as f32,
            crop.output_height as f32,
        );
    }
}

/// Merge `patch` into `base`: objects key by key, anything else replaced. Whole-number floats
/// become integers on the way, since QML sends every number as a double and serde will not
/// read `400.0` into the `u32` an output width is.
pub(super) fn merge(base: &mut Value, patch: Value) {
    match (base, patch) {
        (Value::Object(base), Value::Object(patch)) => {
            for (key, value) in patch {
                merge(base.entry(key).or_insert(Value::Null), value);
            }
        }
        (base, Value::Number(n)) => {
            *base = match n.as_f64() {
                Some(f) if f.fract() == 0.0 && f.abs() < 2f64.powi(53) => json!(f as i64),
                _ => Value::Number(n),
            };
        }
        (base, patch) => *base = patch,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_patches_one_field_and_turns_whole_doubles_into_integers() {
        let mut settings = serde_json::to_value(AppSettings::default()).unwrap();
        merge(
            &mut settings,
            json!({ "crop": { "output_width": 640.0, "vertical_offset": 0.25 } }),
        );
        let settings: AppSettings = serde_json::from_value(settings).expect("still valid");
        assert_eq!(settings.crop.output_width, 640);
        assert_eq!(settings.crop.vertical_offset, 0.25);
        assert_eq!(
            settings.crop.output_height,
            AppSettings::default().crop.output_height
        );
    }
}
