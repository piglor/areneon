//! The active regulation: the one reviewed record that names the live format.
//!
//! `config/regulation/active.json` holds the format id, its open-sheet variant and the regulation label. The
//! TypeScript bridge (`active-regulation.ts`) and the Python package (`areneon_ml.regulation`) read the same file,
//! so a regulation switch changes one record and no source file. The record is embedded at build time; one that is
//! not exactly the expected shape is a typed refusal, never a guess.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use serde_json::Value;

const RECORD: &str = include_str!("../../../config/regulation/active.json");

/// The schema version of the record this reader accepts.
const SCHEMA_VERSION: i64 = 1;

/// The record's fields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveRegulation {
    /// The Showdown format id the closed-sheet runs play.
    pub format_id: String,
    /// The engine's open-sheet variant of that format.
    pub open_format_id: String,
    /// The regulation label of both formats.
    pub regulation: String,
}

fn is_format_id(text: &str) -> bool {
    (1..=64).contains(&text.len())
        && text
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
}

fn is_regulation(text: &str) -> bool {
    let mut bytes = text.bytes();
    bytes.next().is_some_and(|b| b.is_ascii_alphanumeric())
        && text.len() <= 16
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

/// The record's repository path, named in every error.
const RECORD_PATH: &str = "config/regulation/active.json";

/// Parse and check a record text.
///
/// # Errors
/// The text is not JSON, not an object of exactly the record's fields, or a field is malformed. The message names
/// the record's repository path.
pub fn parse(text: &str) -> Result<ActiveRegulation, String> {
    parse_record(text).map_err(|rule| format!("{RECORD_PATH}: {rule}"))
}

fn parse_record(text: &str) -> Result<ActiveRegulation, String> {
    let value: Value = serde_json::from_str(text)
        .map_err(|_| "the active regulation record is not JSON".to_owned())?;
    let object = value
        .as_object()
        .ok_or("the active regulation record is not an object")?;
    let mut keys: Vec<&str> = object.keys().map(String::as_str).collect();
    keys.sort_unstable();
    if keys
        != [
            "format_id",
            "open_format_id",
            "regulation",
            "schema_version",
        ]
    {
        return Err("the active regulation record does not have exactly its fields".to_owned());
    }
    if object.get("schema_version").and_then(Value::as_i64) != Some(SCHEMA_VERSION) {
        return Err("the active regulation record has an unknown schema_version".to_owned());
    }
    let field = |name: &str, valid: fn(&str) -> bool| -> Result<String, String> {
        object
            .get(name)
            .and_then(Value::as_str)
            .filter(|text| valid(text))
            .map(str::to_owned)
            .ok_or_else(|| format!("the active regulation record has a malformed {name}"))
    };
    let format_id = field("format_id", is_format_id)?;
    let open_format_id = field("open_format_id", is_format_id)?;
    let regulation = field("regulation", is_regulation)?;
    if format_id == open_format_id {
        return Err("the active regulation record names one format for both sheets".to_owned());
    }
    Ok(ActiveRegulation {
        format_id,
        open_format_id,
        regulation,
    })
}

/// The embedded record, parsed once.
///
/// # Errors
/// The embedded record is malformed.
pub fn active() -> Result<&'static ActiveRegulation, String> {
    static ACTIVE: OnceLock<Result<ActiveRegulation, String>> = OnceLock::new();
    ACTIVE
        .get_or_init(|| parse(RECORD))
        .as_ref()
        .map_err(Clone::clone)
}

/// The active format id.
///
/// # Errors
/// The embedded record is malformed.
pub fn format_id() -> Result<&'static str, String> {
    Ok(active()?.format_id.as_str())
}

/// A file of the active format's golden directory, relative to the repository root.
///
/// # Errors
/// The embedded record is malformed.
pub fn fixture_file(name: &str) -> Result<String, String> {
    Ok(format!("fixtures/showdown/{}/{name}", format_id()?))
}

const ENGINE_DATA_RECORD: &str = include_str!("../../../config/regulation/engine-data.json");
/// The record's repository path, named in every error.
const ENGINE_DATA_RECORD_PATH: &str = "config/regulation/engine-data.json";

/// The version of each format, from the text of the record the TypeScript bridge and the Python package read too.
///
/// # Errors
/// The text is not the record's shape, or any of its formats or versions is malformed.
fn parse_engine_data_versions(text: &str) -> Result<BTreeMap<String, u64>, String> {
    let refuse = |rule: &str| format!("{ENGINE_DATA_RECORD_PATH}: {rule}");
    let value: Value =
        serde_json::from_str(text).map_err(|_| refuse("the engine-data versions are not JSON"))?;
    value
        .as_object()
        .filter(|o| o.len() == 2 && o.get("schema_version").and_then(Value::as_i64) == Some(1))
        .and_then(|o| o.get("versions"))
        .and_then(Value::as_object)
        .ok_or_else(|| refuse("the engine-data versions are not the record's shape"))?
        .iter()
        .map(|(format, version)| {
            version
                .as_u64()
                .filter(|version| is_format_id(format) && (1..=2).contains(version))
                .map(|version| (format.clone(), version))
                .ok_or_else(|| {
                    refuse("the engine-data versions name a format or a version wrongly")
                })
        })
        .collect()
}

/// The version of the engine-data table a format plays with.
///
/// # Errors
/// The text is not the record's shape, or it does not name the format.
fn engine_data_version(text: &str, format: &str) -> Result<u64, String> {
    parse_engine_data_versions(text)?
        .get(format)
        .copied()
        .ok_or_else(|| {
            format!(
                "{ENGINE_DATA_RECORD_PATH}: the record names no engine-data version for this format"
            )
        })
}

/// The active format's engine-data table, relative to the repository root: the one place that decides the file.
///
/// # Errors
/// An embedded record is malformed, or the versions do not name the format.
pub fn engine_data_file() -> Result<String, String> {
    fixture_file(
        match engine_data_version(ENGINE_DATA_RECORD, format_id()?)? {
            1 => "engine-data.json",
            _ => "engine-data-2.json",
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record() -> Value {
        serde_json::from_str(RECORD).unwrap()
    }

    fn doctored(change: impl FnOnce(&mut Value)) -> String {
        let mut value = record();
        change(&mut value);
        value.to_string()
    }

    #[test]
    fn the_embedded_record_is_the_one_on_disk() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../config/regulation/active.json");
        let on_disk = std::fs::read_to_string(path).unwrap();
        assert_eq!(on_disk, RECORD);
        let read = active().unwrap();
        assert_eq!(read, &parse(&on_disk).unwrap());
        assert_eq!(read.format_id, record()["format_id"].as_str().unwrap());
        assert_eq!(
            read.open_format_id,
            record()["open_format_id"].as_str().unwrap()
        );
        assert_eq!(read.regulation, record()["regulation"].as_str().unwrap());
        assert_eq!(format_id().unwrap(), read.format_id);
        assert_eq!(
            fixture_file("a.json").unwrap(),
            format!("fixtures/showdown/{}/a.json", read.format_id)
        );
    }

    #[test]
    fn the_engine_data_table_is_the_records_and_exists() {
        let file = engine_data_file().unwrap();
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let table: Value =
            serde_json::from_str(&std::fs::read_to_string(root.join(&file)).unwrap()).unwrap();
        let version = engine_data_version(ENGINE_DATA_RECORD, format_id().unwrap()).unwrap();
        assert_eq!(table["schema_version"].as_u64(), Some(version));
        assert_eq!(table["format_id"].as_str(), Some(format_id().unwrap()));
        let on_disk = std::fs::read_to_string(root.join(ENGINE_DATA_RECORD_PATH)).unwrap();
        assert_eq!(on_disk, ENGINE_DATA_RECORD);
    }

    /// The cases the TypeScript and Python readers are held to: a wrong entry of any format refuses the whole record.
    #[test]
    fn the_shared_cases_of_versions_are_read_and_refused() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/regulation/engine-data-version-cases.json");
        let cases: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let texts = |name: &str| -> Vec<String> {
            let list = cases[name].as_array().unwrap();
            assert!(!list.is_empty());
            list.iter()
                .map(|text| text.as_str().unwrap().to_owned())
                .collect()
        };
        for text in texts("accepted") {
            let versions: Value = serde_json::from_str(&text).unwrap();
            let read = parse_engine_data_versions(&text).unwrap();
            assert_eq!(serde_json::to_value(read).unwrap(), versions["versions"]);
        }
        for text in texts("refused") {
            let refused = parse_engine_data_versions(&text).unwrap_err();
            assert!(refused.starts_with(ENGINE_DATA_RECORD_PATH), "{refused}");
        }
    }

    #[test]
    fn a_doctored_engine_data_record_is_refused() {
        let good = r#"{"schema_version":1,"versions":{"a":1,"b":2}}"#;
        assert_eq!(engine_data_version(good, "a"), Ok(1));
        assert_eq!(engine_data_version(good, "b"), Ok(2));
        for (text, format) in [
            ("{", "a"),
            ("[]", "a"),
            (r#"{"schema_version":2,"versions":{"a":1}}"#, "a"),
            (r#"{"schema_version":1,"versions":[]}"#, "a"),
            (r#"{"schema_version":1,"versions":{"a":1},"x":1}"#, "a"),
            (r#"{"schema_version":1,"versions":{"a":3}}"#, "a"),
            (r#"{"schema_version":1,"versions":{"a":"2"}}"#, "a"),
            (r#"{"schema_version":1,"versions":{"a":1,"b":3}}"#, "a"),
            (good, "c"),
        ] {
            let refused = engine_data_version(text, format).unwrap_err();
            assert!(refused.starts_with(ENGINE_DATA_RECORD_PATH), "{refused}");
        }
    }

    #[test]
    fn a_doctored_record_is_refused() {
        let bad = [
            "{".to_owned(),
            "[]".to_owned(),
            doctored(|v| v["schema_version"] = 2.into()),
            RECORD.replace("\"schema_version\": 1", "\"schema_version\": 1.0"),
            doctored(|v| v["format_id"] = "abc\n".into()),
            doctored(|v| v["regulation"] = "M-C\n".into()),
            doctored(|v| v["extra"] = "x".into()),
            doctored(|v| {
                v.as_object_mut().unwrap().remove("open_format_id");
            }),
            doctored(|v| v["format_id"] = 7.into()),
            doctored(|v| v["format_id"] = "../x".into()),
            doctored(|v| v["regulation"] = "".into()),
            doctored(|v| v["regulation"] = "-x".into()),
            doctored(|v| v["regulation"] = "a".repeat(17).into()),
            doctored(|v| v["format_id"] = "a".repeat(65).into()),
            doctored(|v| v["open_format_id"] = v["format_id"].clone()),
        ];
        for text in bad {
            assert!(parse(&text).is_err(), "{text}");
        }
        assert!(parse(RECORD).is_ok());
    }

    #[test]
    fn an_error_names_the_record_path() {
        for text in ["{", "[]", "{\"schema_version\": 2}"] {
            let error = parse(text).unwrap_err();
            assert!(error.contains("config/regulation/active.json"), "{error}");
        }
    }
}
