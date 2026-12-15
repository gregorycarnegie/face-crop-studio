//! Public mapping data types.

use anyhow::Result;

/// Rows a preview shows when [`MappingReadOptions::preview_rows`] is left at its default.
pub const DEFAULT_PREVIEW_ROWS: usize = 32;

/// Supported mapping formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MappingFormat {
    /// Comma- or otherwise-delimited text.
    Csv,
    /// An Excel or OpenDocument workbook.
    Excel,
    /// An Apache Parquet file.
    Parquet,
    /// A SQLite database.
    Sqlite,
}

impl MappingFormat {
    /// The name shown for this format in the user interface.
    pub fn display_name(self) -> &'static str {
        match self {
            Self::Csv => "CSV / Delimited",
            Self::Excel => "Excel",
            Self::Parquet => "Parquet",
            Self::Sqlite => "SQLite",
        }
    }
}

/// Column selector used to resolve user selections to a zero-based index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ColumnSelector {
    /// A zero-based column position.
    Index(usize),
    /// A column header name.
    Name(String),
}

impl ColumnSelector {
    /// Selects the column at zero-based `index`.
    pub fn by_index(index: usize) -> Self {
        Self::Index(index)
    }

    /// Selects the column whose header is `name`.
    pub fn by_name(name: impl Into<String>) -> Self {
        Self::Name(name.into())
    }

    /// A short description for error messages, such as `column #2` or `column "photo"`.
    pub fn describe(&self) -> String {
        match self {
            Self::Index(idx) => format!("column #{idx}"),
            Self::Name(name) => format!("column \"{name}\""),
        }
    }

    /// Parses a CLI-style token (`#3` or `3` for indices, any other value for names).
    pub fn parse_token(token: &str) -> Result<Self> {
        let trimmed = token.trim();
        if trimmed.is_empty() {
            anyhow::bail!("column selector cannot be empty");
        }
        let digits = trimmed.strip_prefix('#').unwrap_or(trimmed);
        if digits.chars().all(|c| c.is_ascii_digit()) {
            let idx: usize = digits.parse()?;
            return Ok(Self::Index(idx));
        }
        Ok(Self::Name(trimmed.to_string()))
    }
}

/// Options that influence how a mapping file is read.
#[derive(Clone, Debug)]
pub struct MappingReadOptions {
    /// The file's format; `None` detects it from the extension.
    pub format: Option<MappingFormat>,
    /// Whether the first row holds column names (CSV and Excel); `None` means yes.
    pub has_headers: Option<bool>,
    /// The CSV field separator; `None` means a comma.
    pub delimiter: Option<u8>,
    /// The Excel sheet to read; `None` or blank reads the first sheet.
    pub sheet_name: Option<String>,
    /// The SQLite table to read; `None` or blank reads the first table.
    pub sql_table: Option<String>,
    /// A SQLite `SELECT` to run instead of reading `sql_table`.
    pub sql_query: Option<String>,
    /// How many rows a preview keeps (at least one).
    pub preview_rows: usize,
}

impl Default for MappingReadOptions {
    fn default() -> Self {
        Self {
            format: None,
            has_headers: None,
            delimiter: None,
            sheet_name: None,
            sql_table: None,
            sql_query: None,
            preview_rows: DEFAULT_PREVIEW_ROWS,
        }
    }
}

/// Preview payload shared with the GUI.
#[derive(Clone, Debug)]
pub struct MappingPreview {
    /// The format the file was read as.
    pub format: MappingFormat,
    /// Column names, from the header row or generated when there is none.
    pub columns: Vec<String>,
    /// The first rows, as text, one `Vec` per row.
    pub rows: Vec<Vec<String>>,
    /// Every data row in the file, not only those in `rows`.
    pub total_rows: usize,
    /// Whether the file has more rows than `rows` holds.
    pub truncated: bool,
}

/// Fully materialised mapping entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MappingEntry {
    /// Path of the image to crop.
    pub source_path: String,
    /// Name to give the cropped output.
    pub output_name: String,
}

/// Additional metadata exposed to the UI (e.g. sheet or table names).
#[derive(Clone, Debug, Default)]
pub struct MappingCatalog {
    /// Sheet names in an Excel workbook.
    pub sheets: Vec<String>,
    /// Table names in a SQLite database.
    pub sql_tables: Vec<String>,
}
