//! The active regulation: the one reviewed record that names the live format.
//!
//! `config/regulation/active.json` holds the format id the observation gates, the corpora and the tables follow; the
//! TypeScript bridge, the Python package and the loop crate read the same file, so a regulation switch changes one record
//! and no source file. The record is embedded at build time; one without a well-formed `format_id` is a typed refusal.

use std::sync::OnceLock;

use serde_json::Value;

const RECORD: &str = include_str!("../../../config/regulation/active.json");

/// The record's repository path, named in every error.
const RECORD_PATH: &str = "config/regulation/active.json";

fn is_format_id(text: &str) -> bool {
    (1..=64).contains(&text.len())
        && text
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
}

/// The `format_id` of a record text.
///
/// # Errors
/// The text is not JSON, or has no well-formed `format_id`; the message names the record's path.
pub fn parse_format_id(text: &str) -> Result<String, String> {
    let value: Value = serde_json::from_str(text)
        .map_err(|_| format!("{RECORD_PATH}: the active regulation record is not JSON"))?;
    value
        .get("format_id")
        .and_then(Value::as_str)
        .filter(|id| is_format_id(id))
        .map(str::to_owned)
        .ok_or_else(|| {
            format!("{RECORD_PATH}: the active regulation record has a malformed format_id")
        })
}

/// The active format id, from the embedded record.
///
/// # Errors
/// The embedded record is malformed.
pub fn format_id() -> Result<&'static str, String> {
    static ID: OnceLock<Result<String, String>> = OnceLock::new();
    ID.get_or_init(|| parse_format_id(RECORD))
        .as_ref()
        .map(String::as_str)
        .map_err(Clone::clone)
}

/// A file of the active format's golden directory, relative to the repository root.
///
/// # Errors
/// The embedded record is malformed.
pub fn fixture_file(name: &str) -> Result<String, String> {
    Ok(format!("fixtures/showdown/{}/{name}", format_id()?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_embedded_record_is_the_one_on_disk_and_names_the_format() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../config/regulation/active.json");
        assert_eq!(std::fs::read_to_string(path).unwrap(), RECORD);
        let id = format_id().unwrap();
        assert!(id.starts_with("gen9"));
        assert_eq!(parse_format_id(RECORD).unwrap(), id);
        assert_eq!(
            fixture_file("a.json").unwrap(),
            format!("fixtures/showdown/{id}/a.json")
        );
    }

    #[test]
    fn a_record_without_a_well_formed_format_id_is_refused_naming_the_record() {
        for text in [
            "{",
            "[]",
            "{}",
            "{\"format_id\": 7}",
            "{\"format_id\": \"../x\"}",
            "{\"format_id\": \"\"}",
        ] {
            let error = parse_format_id(text).unwrap_err();
            assert!(error.contains("config/regulation/active.json"), "{error}");
        }
    }
}
