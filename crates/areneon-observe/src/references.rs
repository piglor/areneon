//! The reference drivers: Python (`scripts/native_observation_ref.py`) for the reducer view and the encoder, TypeScript
//! (`packages/showdown-bridge/scripts/native-observation-ref.ts`) for the public view, the facts, the assumed sets and
//! the rows. Each reads one job line on stdin and writes the records of [`crate::harness`]'s contract.

use std::path::Path;

use areneon_observe_core::View;
use serde_json::Value;

use crate::harness::{Driver, HarnessError, Job, SubprocessDriver};

/// The Python reference (the reducer view and the encoder), run in the locked environment.
#[must_use]
pub fn python(root: &Path) -> SubprocessDriver {
    SubprocessDriver::serving(
        "python-reference",
        "uv",
        &[
            "run",
            "--locked",
            "python",
            "-m",
            "scripts.native_observation_ref",
            "--serve",
        ],
        root.to_path_buf(),
    )
}

/// The TypeScript reference (the public view, the facts, the assumed sets and the rows).
#[must_use]
pub fn node(root: &Path) -> SubprocessDriver {
    SubprocessDriver::serving(
        "ts-reference",
        "node",
        &[
            "packages/showdown-bridge/scripts/native-observation-ref.ts",
            "--serve",
        ],
        root.to_path_buf(),
    )
}

/// Which reference answers `view`.
#[must_use]
pub fn uses_python(view: View) -> bool {
    matches!(view, View::Reducer | View::Encoder)
}

/// The reference of `view`.
#[must_use]
pub fn reference(root: &Path, view: View) -> SubprocessDriver {
    if uses_python(view) {
        python(root)
    } else {
        node(root)
    }
}

/// The `encoder_version` of each harness option set, asked of the Python reference.
///
/// # Errors
/// [`HarnessError`] when the reference fails or answers something else than one record holding an object.
pub fn encoder_versions(root: &Path) -> Result<Value, HarnessError> {
    let job = Job {
        view: View::Encoder,
        corpus: "encoder-version".to_owned(),
        file: "-".to_owned(),
        seat: "-".to_owned(),
    };
    let text = python(root).run(&job)?;
    let record: Value = serde_json::from_str(text.trim())
        .map_err(|e| HarnessError::Driver(format!("encoder-version: {e}")))?;
    match record.get("value") {
        Some(value) if value.is_object() => Ok(value.clone()),
        _ => Err(HarnessError::Driver(
            "encoder-version: no object value".to_owned(),
        )),
    }
}

/// Parse a comma separated list of view names.
///
/// # Errors
/// The unknown name.
pub fn parse_views(list: &str) -> Result<Vec<View>, String> {
    list.split(',')
        .map(|name| View::parse(name.trim()).ok_or_else(|| format!("unknown view {name}")))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn each_view_has_one_reference() {
        let root = PathBuf::from("/repo");
        for view in View::ALL {
            let driver = reference(&root, view);
            let want = if matches!(view, View::Reducer | View::Encoder) {
                "python-reference"
            } else {
                "ts-reference"
            };
            assert_eq!(driver.name(), want);
        }
        assert!(uses_python(View::Encoder) && !uses_python(View::Rows));
    }

    #[test]
    fn view_lists_parse_or_name_the_culprit() {
        assert_eq!(
            parse_views("reducer, rows").unwrap(),
            vec![View::Reducer, View::Rows]
        );
        assert_eq!(
            parse_views("reducer,nope").unwrap_err(),
            "unknown view nope"
        );
        assert!(parse_views("").is_err());
    }

    #[test]
    fn encoder_versions_need_an_object() {
        // `sh` stands in for the reference: a root with a fake `uv` on the PATH is not needed, the driver is run directly.
        let cwd = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let job = Job {
            view: View::Encoder,
            corpus: "encoder-version".to_owned(),
            file: "-".to_owned(),
            seat: "-".to_owned(),
        };
        let object = SubprocessDriver::new(
            "fake",
            "sh",
            &[
                "-c",
                "cat >/dev/null; echo '{\"index\":0,\"value\":{\"a\":\"enc1\"}}'",
            ],
            cwd,
        );
        let text = object.run(&job).unwrap();
        assert!(text.contains("enc1"));
    }
}
