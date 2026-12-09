//! The encoder options of a run configuration read from JSON (`read_options("encoder", source)` of
//! `ml/areneon_ml/model/options.py`), with the reference's own messages, and the native refusal of the option sets this
//! encoder does not take (`areneon_observe_core::encoder::options`).
//!
//! A refusal is `{"class", "message"}`: `OptionError` for a value that does not parse (the reference's message),
//! `BadConfig` for an option set the native encoder refuses, and `Unsupported` where the reference's message prints a
//! Python `repr` of a JSON value this module does not reproduce (anything but null, a boolean, an integer of 64 bits or
//! a string). `scripts/native_encoder_options.py` states the same and `option-sets.json` holds them equal.

use areneon_observe_core::encoder::options::{
    FeatureSet, FeatureSetId, Hash, Options, SHEET_SET, hash_of,
};
use areneon_observe_core::encoder::{BadConfig, Config};
use areneon_observe_core::reducer::text::Repr;
use serde_json::{Value, json};

/// The message of a value outside the subset.
pub const OUTSIDE: &str = "an option value outside the native subset";

/// Why an option set is not taken.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub class: &'static str,
    pub message: String,
}

impl Refusal {
    fn option(message: String) -> Self {
        Refusal {
            class: "OptionError",
            message,
        }
    }

    /// The record `{"class", "message"}`.
    #[must_use]
    pub fn record(&self) -> Value {
        json!({"class": self.class, "message": self.message})
    }
}

/// Whether `text` is printable ASCII (0x20 to 0x7E), the only text whose Python `repr` this module reproduces.
fn plain(text: &str) -> bool {
    text.bytes().all(|b| (0x20..=0x7E).contains(&b))
}

/// `repr` of a JSON value, for the values the reference prints.
fn python_repr(value: &Value) -> Option<String> {
    match value {
        Value::Null => Some("None".to_owned()),
        Value::Bool(true) => Some("True".to_owned()),
        Value::Bool(false) => Some("False".to_owned()),
        Value::Number(n) => n.as_i64().map(|i| i.to_string()),
        Value::String(text) => plain(text).then(|| Repr(text).to_string()),
        Value::Array(_) | Value::Object(_) => None,
    }
}

/// A boolean option: only `true` is a value.
fn flag(name: &str, value: &Value) -> Result<bool, Refusal> {
    if *value == Value::Bool(true) {
        Ok(true)
    } else {
        Err(Refusal::option(format!(
            "encoder option {} has an invalid value",
            Repr(name)
        )))
    }
}

/// An option whose value is `{"feature_set", "feature_set_hash"}`: the set `parse` reads from its id, and the hash.
fn feature_object<T>(
    name: &str,
    value: &Value,
    parse: impl Fn(&str) -> Option<T>,
) -> Result<(T, Hash), Refusal> {
    let Value::Object(source) = value else {
        return Err(Refusal::option(format!(
            "encoder option {} must be an object",
            Repr(name)
        )));
    };
    let (Some(set), Some(digest), 2) = (
        source.get("feature_set"),
        source.get("feature_set_hash"),
        source.len(),
    ) else {
        return Err(Refusal::option(format!(
            "{name} must be exactly feature_set and feature_set_hash"
        )));
    };
    let Some(found) = set.as_str().and_then(parse) else {
        return match python_repr(set) {
            Some(shown) => Err(Refusal::option(format!(
                "{name} names a feature set the encoder cannot read: {shown}"
            ))),
            None => Err(Refusal {
                class: "Unsupported",
                message: OUTSIDE.to_owned(),
            }),
        };
    };
    match digest.as_str().and_then(hash_of) {
        Some(hash) => Ok((found, hash)),
        None => Err(Refusal::option(format!(
            "{name}.feature_set_hash must be 64 lowercase hex digits"
        ))),
    }
}

fn apply(options: &mut Options, name: &str, value: &Value) -> Result<(), Refusal> {
    match name {
        "candidate_matchup" => options.candidate_matchup = flag(name, value)?,
        "candidate_target" => options.candidate_target = flag(name, value)?,
        "recent_history" => options.recent_history = flag(name, value)?,
        "history_facts" => options.history_facts = flag(name, value)?,
        "exact_volatiles" => options.exact_volatiles = flag(name, value)?,
        "candidate_features" => {
            let (id, hash) = feature_object(name, value, FeatureSetId::parse)?;
            options.candidate_features = Some(FeatureSet { id, hash });
        }
        "opponent_sheet" => {
            let ((), hash) = feature_object(name, value, |id| (id == SHEET_SET).then_some(()))?;
            options.opponent_sheet = Some(hash);
        }
        _ => {
            return Err(Refusal::option(format!(
                "unknown encoder option {}",
                Repr(name)
            )));
        }
    }
    Ok(())
}

/// `read_options("encoder", source)`: the options of a JSON value, refusing the first fault in name order.
///
/// # Errors
/// [`Refusal`] with class `OptionError` (the reference's message) or `Unsupported`.
pub fn read_options(source: &Value) -> Result<Options, Refusal> {
    let Value::Object(map) = source else {
        return Err(Refusal::option(
            "encoder options must be an object".to_owned(),
        ));
    };
    if map.keys().any(|name| !plain(name)) {
        return Err(Refusal {
            class: "Unsupported",
            message: OUTSIDE.to_owned(),
        });
    }
    let mut entries: Vec<(&String, &Value)> = map.iter().collect();
    entries.sort_by_key(|(name, _)| *name);
    let mut options = Options::default();
    for (name, value) in entries {
        apply(&mut options, name, value)?;
    }
    Ok(options)
}

/// `base` with the options of `source`, or why the native encoder does not take them.
///
/// # Errors
/// [`Refusal`]: `OptionError` or `Unsupported` for a value that does not parse, `BadConfig` for an option set the
/// native encoder refuses.
pub fn config_with(base: Config, source: &Value) -> Result<Config, Refusal> {
    let options = read_options(source)?;
    base.with_options(options)
        .map_err(|BadConfig(why)| Refusal {
            class: "BadConfig",
            message: why.to_owned(),
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    const HASH: &str = "c0ba696100000000000000000000000000000000000000000000000000000000";

    fn message(source: &Value) -> (&'static str, String) {
        let refusal = read_options(source).unwrap_err();
        (refusal.class, refusal.message)
    }

    #[test]
    fn a_repr_is_the_references_for_the_values_it_prints() {
        for (value, shown) in [
            (json!(null), Some("None")),
            (json!(true), Some("True")),
            (json!(false), Some("False")),
            (json!(-5), Some("-5")),
            (json!("it's"), Some("\"it's\"")),
            (json!("a\nb"), None),
            (json!("\u{a0}"), None),
            (json!("\u{200b}"), None),
            (json!("\u{1F600}"), None),
            (json!(1.5), None),
            (json!(u64::MAX), None),
            (json!([1]), None),
            (json!({"a": 1}), None),
        ] {
            assert_eq!(python_repr(&value).as_deref(), shown, "{value}");
        }
    }

    #[test]
    fn the_options_read_and_the_first_fault_by_name_decides() {
        let source = json!({
            "candidate_matchup": true,
            "candidate_target": true,
            "recent_history": true,
            "history_facts": true,
            "exact_volatiles": true,
            "candidate_features": {"feature_set": "probe-outcome/1", "feature_set_hash": HASH},
            "opponent_sheet": {"feature_set": "opponent-sheet/1", "feature_set_hash": HASH},
        });
        let options = read_options(&source).unwrap();
        assert!(options.candidate_matchup && options.candidate_target && options.recent_history);
        assert!(options.history_facts && options.exact_volatiles);
        assert_eq!(
            options.candidate_features.map(|f| f.id),
            Some(FeatureSetId::Outcome1)
        );
        assert_eq!(options.opponent_sheet, hash_of(HASH));
        assert_eq!(read_options(&json!({})).unwrap(), Options::default());
        assert_eq!(
            message(&json!({"recent_history": false, "candidate_matchup": "x"})),
            (
                "OptionError",
                "encoder option 'candidate_matchup' has an invalid value".to_owned()
            )
        );
    }

    #[test]
    fn a_set_name_that_prints_nothing_the_reference_does_is_outside_the_subset() {
        let source = json!({"candidate_features": {"feature_set": [1], "feature_set_hash": HASH}});
        assert_eq!(message(&source), ("Unsupported", OUTSIDE.to_owned()));
    }

    #[test]
    fn a_refused_option_set_is_a_bad_config_and_a_taken_one_is_the_config() {
        let base = Config::new(4, 4, 4, 6, 4, 500.0, 100.0).unwrap();
        assert_eq!(config_with(base, &json!({})).unwrap(), base);
        let ported = config_with(
            base,
            &json!({
                "recent_history": true,
                "candidate_matchup": true,
                "candidate_target": true,
                "history_facts": true,
            }),
        )
        .unwrap();
        assert!(
            ported.options.recent_history
                && ported.options.candidate_matchup
                && ported.options.candidate_target
                && ported.options.history_facts
        );
        let refused = config_with(base, &json!({"exact_volatiles": true})).unwrap_err();
        assert_eq!(refused.class, "BadConfig");
        assert_eq!(
            refused.record(),
            json!({"class": "BadConfig", "message": refused.message})
        );
        let unread = config_with(base, &json!([])).unwrap_err();
        assert_eq!(unread.class, "OptionError");
    }
}
