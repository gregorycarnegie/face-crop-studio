//! Exporting crops and writing the report.

use super::*;

impl Studio {
    /// Every finished photo with a selected face, and those faces.
    pub(super) fn export_jobs(&self) -> Vec<ExportJob> {
        self.entries
            .iter()
            .filter(|e| matches!(e.status, Status::Done))
            .map(|e| ExportJob {
                uid: e.uid,
                source: e.source.clone(),
                turn: e.turn,
                detected: e.faces.len(),
                mapped: e.mapped.clone(),
                faces: e
                    .faces
                    .iter()
                    .zip(&e.selected)
                    .enumerate()
                    .filter(|(_, (_, on))| **on)
                    .map(|(i, (face, _))| (i, face.clone()))
                    .collect(),
            })
            .filter(|job| !job.faces.is_empty())
            .collect()
    }

    /// Log and toast the outcome of saving `what` to `path`.
    pub(super) fn saved(&mut self, written: anyhow::Result<()>, what: &str, path: &Path) {
        match written {
            Ok(()) => {
                self.note("ok", format!("{what} saved as {}", path.display()));
                self.toast(format!("{what} saved"), String::new());
            }
            Err(err) => {
                let message = format!("Couldn't save the {}: {err:#}", what.to_lowercase());
                self.note("error", message.clone());
                self.toast(message, String::new());
            }
        }
    }

    pub(super) fn export_finished(
        &mut self,
        totals: PhotoExport,
        report: Option<String>,
        folder_url: String,
    ) {
        self.exporting = false;
        self.has_report = !self.last_report.is_empty();
        self.export_changed();
        let mut message = format!("Exported {}", faces(totals.exported));
        if totals.skipped > 0 {
            message += &format!(", {} left out by the quality rules", totals.skipped);
        }
        if totals.failed > 0 {
            message += &format!(", {} failed (see Activity)", totals.failed);
        }
        let kind = if totals.failed > 0 { "error" } else { "ok" };
        self.note(kind, message.clone());
        if let Some(report) = report {
            self.note("info", report);
        }
        self.toast(message, folder_url);
    }
}

/// The report as "csv" or "json" (with success/failure totals); None for any other format.
pub(super) fn encode_report(rows: &[ReportRow], format: &str) -> Option<anyhow::Result<Vec<u8>>> {
    Some(match format {
        "csv" => (|| {
            let mut writer = csv::Writer::from_writer(Vec::new());
            for row in rows {
                writer.serialize(row)?;
            }
            Ok(writer.into_inner().map_err(|e| e.into_error())?)
        })(),
        "json" => {
            let count = |outcome| rows.iter().filter(|r| r.outcome == outcome).count();
            let json = json!({
                "succeeded": count("succeeded"),
                "failed": count("failed"),
                "images": rows,
            });
            serde_json::to_vec_pretty(&json).map_err(Into::into)
        }
        _ => return None,
    })
}

/// Write the export report into `out_dir`; returns a line for the activity log.
pub(super) fn write_report(
    rows: &[ReportRow],
    format: &str,
    out_dir: &Path,
    claims: &OutputClaims,
) -> Option<String> {
    let bytes = encode_report(rows, format)?;
    let name = format!("face-crop-report.{format}");
    let path = claims.claim(out_dir.join(&name), Path::new(&name));
    let written = bytes.and_then(|bytes| fcs_utils::write_atomically(&path, &bytes));
    Some(match written {
        Ok(()) => format!("Report saved as {}", path.display()),
        Err(err) => format!("Couldn't save the report: {err:#}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_carry_fcs_guis_columns_in_csv_and_json() {
        let out = std::env::temp_dir().join(format!("fcs-qt-report-{}", std::process::id()));
        fs::create_dir_all(&out).unwrap();
        let rows = [
            ReportRow {
                image: "a.jpg".into(),
                outcome: "succeeded",
                faces_detected: 2,
                faces_exported: 1,
                error: None,
            },
            ReportRow {
                image: "b.jpg".into(),
                outcome: "failed",
                faces_detected: 1,
                faces_exported: 0,
                error: Some("unreadable".into()),
            },
        ];
        let claims = OutputClaims::new(OverwritePolicy::Overwrite);
        assert!(write_report(&rows, "none", &out, &claims).is_none());
        write_report(&rows, "csv", &out, &claims).unwrap();
        write_report(&rows, "json", &out, &claims).unwrap();
        let csv = fs::read_to_string(out.join("face-crop-report.csv")).unwrap();
        assert_eq!(
            csv.lines().collect::<Vec<_>>(),
            [
                "image,outcome,faces_detected,faces_exported,error",
                "a.jpg,succeeded,2,1,",
                "b.jpg,failed,1,0,unreadable"
            ]
        );
        let json: Value =
            serde_json::from_str(&fs::read_to_string(out.join("face-crop-report.json")).unwrap())
                .unwrap();
        assert_eq!(
            (json["succeeded"].as_u64(), json["failed"].as_u64()),
            (Some(1), Some(1))
        );
        assert_eq!(json["images"][1]["error"], "unreadable");
        let _ = fs::remove_dir_all(&out);
    }
}
