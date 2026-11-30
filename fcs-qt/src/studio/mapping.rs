//! Mapping files: which rows name which photos' crops.

use super::*;

impl Studio {
    pub(super) fn open_mapping(&mut self, path: PathBuf) {
        let format = fcs_mapping::detect_format(&path);
        let options = MappingReadOptions {
            preview_rows: MAPPING_PREVIEW_ROWS,
            ..MappingReadOptions::default()
        };
        let catalog = match fcs_mapping::inspect_mapping_sources(&path, &options) {
            Ok(catalog) => catalog,
            Err(err) => return self.mapping_failed(&path, err),
        };
        let options = MappingReadOptions {
            sheet_name: catalog.sheets.first().cloned(),
            sql_table: catalog.sql_tables.first().cloned(),
            ..options
        };
        self.mapping = Some(MappingFile {
            path,
            format,
            options,
            sheets: catalog.sheets,
            tables: catalog.sql_tables,
            columns: Vec::new(),
            preview: Vec::new(),
            total: 0,
            source: 0,
            output: 0,
        });
        self.refresh_mapping(true);
    }

    /// Re-read the preview (another sheet or table, or a new file), guess the columns when
    /// `guess` is set, then apply.
    pub(super) fn refresh_mapping(&mut self, guess: bool) {
        let Some(mapping) = &mut self.mapping else {
            return;
        };
        let preview = match fcs_mapping::load_mapping_preview(&mapping.path, &mapping.options) {
            Ok(preview) => preview,
            Err(err) => {
                let path = mapping.path.clone();
                return self.mapping_failed(&path, err);
            }
        };
        mapping.columns = preview.columns;
        mapping.preview = preview.rows;
        mapping.total = preview.total_rows;
        if guess {
            let (source, output) = guess_mapping_columns(&mapping.columns);
            mapping.source = source;
            mapping.output = output;
        }
        self.apply_mapping();
    }

    /// Give every queued photo the output name its mapping row holds, or none.
    pub(super) fn apply_mapping(&mut self) {
        let Some(mapping) = &self.mapping else {
            return;
        };
        let entries = fcs_mapping::load_mapping_entries(
            &mapping.path,
            &mapping.options,
            &ColumnSelector::Index(mapping.source),
            &ColumnSelector::Index(mapping.output),
        );
        let entries = match entries {
            Ok(entries) => entries,
            Err(err) => {
                let path = mapping.path.clone();
                return self.mapping_failed(&path, err);
            }
        };
        let names: Vec<Option<String>> =
            fcs_mapping::match_entries(&entries, self.entries.iter().map(|e| e.source.name()))
                .into_iter()
                .map(|name| name.map(str::to_owned))
                .collect();
        for (entry, name) in self.entries.iter_mut().zip(names) {
            entry.mapped = name;
        }
        let matched = self.entries.iter().filter(|e| e.mapped.is_some()).count();
        let file = file_name(&mapping.path);
        let summary = format!(
            "{file}: {matched} of {} matched",
            photos(self.entries.len())
        );
        self.note("info", summary);
        self.publish_mapping(Some(matched));
        self.publish_queue();
    }

    pub(super) fn mapping_failed(&mut self, path: &Path, err: anyhow::Error) {
        let message = format!("Couldn't read {}: {err:#}", file_name(path));
        warn!("{message}");
        self.note("error", message.clone());
        self.toast(message, String::new());
    }

    pub(super) fn publish_mapping(&mut self, matched: Option<usize>) {
        self.mapping_json = match &self.mapping {
            None => json!({ "loaded": false }),
            Some(m) => json!({
                "loaded": true,
                "file": file_name(&m.path),
                "format": m.format.display_name(),
                "sheets": m.sheets,
                "sheet": m.options.sheet_name,
                "tables": m.tables,
                "table": m.options.sql_table,
                "columns": m.columns,
                "preview": m.preview,
                "rows": m.total,
                "source": m.source,
                "output": m.output,
                "matched": matched.unwrap_or(0),
                "photos": self.entries.len(),
            }),
        };
        self.mapping_changed();
    }
}

pub(super) fn is_mapping_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| MAPPING_EXTENSIONS.iter().any(|m| e.eq_ignore_ascii_case(m)))
}

/// Which columns probably hold the photo and its output name, by their headers; else the
/// first two.
fn guess_mapping_columns(columns: &[String]) -> (usize, usize) {
    let find = |words: &[&str], skip: Option<usize>| {
        columns.iter().enumerate().position(|(i, name)| {
            let name = name.to_lowercase();
            Some(i) != skip && words.iter().any(|w| name.contains(w))
        })
    };
    let source = find(
        &["file", "path", "image", "photo", "picture", "source"],
        None,
    )
    .unwrap_or(0);
    let output = find(&["output", "name", "target", "rename", "id"], Some(source))
        .unwrap_or(if source == 0 { 1 } else { 0 })
        .min(columns.len().saturating_sub(1));
    (source, output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapping_columns_are_guessed_from_their_headers() {
        let cols = |names: &[&str]| names.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        assert_eq!(
            guess_mapping_columns(&cols(&["Employee ID", "Photo file"])),
            (1, 0)
        );
        assert_eq!(
            guess_mapping_columns(&cols(&["filename", "output name"])),
            (0, 1)
        );
        // Nothing recognisable: the first two columns, in order.
        assert_eq!(guess_mapping_columns(&cols(&["a", "b", "c"])), (0, 1));
        // One column only: both point at it rather than past the end.
        assert_eq!(guess_mapping_columns(&cols(&["only"])), (0, 0));
    }
}
