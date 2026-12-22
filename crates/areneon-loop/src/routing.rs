//! The native battle routing ledger (`config/backends/<format>.native-battle.routing.<suffix>.jsonl`): which engine entities the
//! native engine is admitted for, as the run's routing reads them (`routeEntities` of the bridge's `standing.ts`).
//!
//! The file is JSON lines: a `header` row (the form `routing/1`), one `entity` row per entity (`{"entity": {"id", "admitted",
//! "exercised"}}`, ids as `kind:name`: `species:garchomp`, `ability:intimidate`, `item:leftovers`, `move:protect`) and `pairs`
//! rows that a run under `routing_format` 1 also reads. This reader serves `routing_format` 2: entities only, exactly the
//! rule [`RoutingLedger::first_unadmitted`] states. An entity the ledger does not list is not admitted. Nothing here names a
//! game rule; the ids are the ledger's own.

use std::collections::BTreeSet;
use std::fmt;
use std::path::{Path, PathBuf};

use serde_json::Value;

/// The form a ledger's header names.
pub const ROUTING_FORM: &str = "routing/1";

/// The suffix of the live native-battle routing ledger: the pins' suffix, then the ledger's own hash prefix. The files of earlier
/// pins and ledgers stay beside it as history, so a reader names this one and never picks a file by its name's order. A new
/// ledger moves this one line (a TypeScript test holds it to the live one).
pub const BATTLE_LEDGER_SUFFIX: &str = "a2eddd7d-44618a3a-c661b677a5db";

/// Why a ledger could not be read. A message names a rule, never a value of the file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoutingError(pub &'static str);

impl fmt::Display for RoutingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "routing ledger: {}", self.0)
    }
}

impl std::error::Error for RoutingError {}

/// The id of a name (`toId`): lower-case letters and digits only.
#[must_use]
pub fn to_id(name: &str) -> String {
    name.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// The path of a format's routing ledger under `root`: `suffix` is what follows `native-battle.routing.` (the engine pin and
/// the ledger's own tags, e.g. `27c735b6`), or empty for the ledger without one.
#[must_use]
pub fn ledger_path(root: &Path, format: &str, suffix: &str) -> PathBuf {
    let tail = if suffix.is_empty() {
        String::new()
    } else {
        format!(".{suffix}")
    };
    root.join("config/backends")
        .join(format!("{format}.native-battle.routing{tail}.jsonl"))
}

/// The entities the native battle backend is admitted for.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RoutingLedger {
    admitted: BTreeSet<String>,
    listed: usize,
}

impl RoutingLedger {
    /// Read a ledger from its JSON lines.
    ///
    /// # Errors
    /// A line that is not JSON, a first row that is not the `routing/1` header, a row of another kind, or an entity row of
    /// another shape.
    pub fn read(text: &str) -> Result<Self, RoutingError> {
        let mut lines = text.lines().filter(|l| !l.trim().is_empty());
        let header: Value =
            serde_json::from_str(lines.next().ok_or(RoutingError("the file is empty"))?)
                .map_err(|_| RoutingError("a line is not JSON"))?;
        let header = header
            .get("header")
            .ok_or(RoutingError("the first row is not the header"))?;
        if header.get("form").and_then(Value::as_str) != Some(ROUTING_FORM)
            || header.get("schema_version").and_then(Value::as_i64) != Some(1)
        {
            return Err(RoutingError("the header is not of the form routing/1"));
        }
        let mut ledger = Self::default();
        for line in lines {
            let row: Value =
                serde_json::from_str(line).map_err(|_| RoutingError("a line is not JSON"))?;
            if row.get("pairs").is_some() {
                // Read by `routing_format` 1 only.
                continue;
            }
            let entity = row
                .get("entity")
                .ok_or(RoutingError("a row is neither an entity nor pairs"))?;
            let id = entity
                .get("id")
                .and_then(Value::as_str)
                .ok_or(RoutingError("an entity row has no id"))?;
            let admitted = entity
                .get("admitted")
                .and_then(Value::as_bool)
                .ok_or(RoutingError("an entity row has no admitted flag"))?;
            ledger.listed += 1;
            if admitted {
                ledger.admitted.insert(id.to_owned());
            }
        }
        if ledger.listed == 0 {
            return Err(RoutingError("the ledger lists no entity"));
        }
        Ok(ledger)
    }

    /// Read the ledger at `path`.
    ///
    /// # Errors
    /// The file cannot be read, or [`RoutingLedger::read`].
    pub fn read_file(path: &Path) -> Result<Self, RoutingError> {
        let text =
            std::fs::read_to_string(path).map_err(|_| RoutingError("the file cannot be read"))?;
        Self::read(&text)
    }

    /// The number of entities the ledger lists.
    #[must_use]
    pub const fn listed(&self) -> usize {
        self.listed
    }

    /// Whether the native backend is admitted for `id`.
    #[must_use]
    pub fn admitted(&self, id: &str) -> bool {
        self.admitted.contains(id)
    }

    /// `routeEntities`: the first entity, in sorted order, that is not admitted (an entity the ledger does not list included),
    /// or `None` when the native backend serves them all.
    pub fn first_unadmitted<'a>(
        &self,
        entities: impl IntoIterator<Item = &'a str>,
    ) -> Option<String> {
        let wanted: BTreeSet<&str> = entities.into_iter().collect();
        wanted
            .into_iter()
            .find(|id| !self.admitted.contains(*id))
            .map(str::to_owned)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADER: &str = r#"{"header":{"form":"routing/1","schema_version":1}}"#;

    fn ledger() -> RoutingLedger {
        RoutingLedger::read(&format!(
            "{HEADER}\n{}\n{}\n{}\n{}\n",
            r#"{"entity":{"admitted":true,"exercised":3,"id":"ability:a"}}"#,
            r#"{"entity":{"admitted":false,"exercised":0,"id":"item:x"}}"#,
            r#"{"pairs":[0,[1]]}"#,
            r#"{"entity":{"admitted":true,"exercised":9,"id":"species:s"}}"#,
        ))
        .unwrap()
    }

    #[test]
    fn a_ledger_admits_what_it_lists_as_admitted() {
        let ledger = ledger();
        assert_eq!(ledger.listed(), 3);
        assert!(ledger.admitted("ability:a"));
        assert!(!ledger.admitted("item:x"));
        assert!(!ledger.admitted("item:unlisted"));
    }

    #[test]
    fn the_first_unadmitted_entity_is_named_in_sorted_order() {
        let ledger = ledger();
        assert_eq!(ledger.first_unadmitted(["species:s", "ability:a"]), None);
        assert_eq!(ledger.first_unadmitted([]), None);
        assert_eq!(
            ledger.first_unadmitted(["species:s", "item:x", "item:unlisted"]),
            Some("item:unlisted".to_owned())
        );
        assert_eq!(
            ledger.first_unadmitted(["item:x", "ability:a"]),
            Some("item:x".to_owned())
        );
    }

    #[test]
    fn a_ledger_of_another_shape_is_refused_by_rule() {
        let bad = |text: &str| RoutingLedger::read(text).unwrap_err().0;
        assert_eq!(bad(""), "the file is empty");
        assert_eq!(bad("x"), "a line is not JSON");
        assert_eq!(bad("{}"), "the first row is not the header");
        assert_eq!(
            bad(r#"{"header":{"form":"routing/2","schema_version":1}}"#),
            "the header is not of the form routing/1"
        );
        assert_eq!(bad(HEADER), "the ledger lists no entity");
        assert_eq!(
            bad(&format!("{HEADER}\n{{}}")),
            "a row is neither an entity nor pairs"
        );
        assert_eq!(
            bad(&format!("{HEADER}\n{{\"entity\":{{\"admitted\":true}}}}")),
            "an entity row has no id"
        );
        assert_eq!(
            bad(&format!("{HEADER}\n{{\"entity\":{{\"id\":\"a:b\"}}}}")),
            "an entity row has no admitted flag"
        );
        assert_eq!(bad(&format!("{HEADER}\nx")), "a line is not JSON");
        assert_eq!(
            RoutingLedger::read_file(Path::new("/no/such/ledger.jsonl"))
                .unwrap_err()
                .0,
            "the file cannot be read"
        );
    }

    #[test]
    fn a_name_becomes_its_id() {
        assert_eq!(to_id("Mr. Mime-Galar"), "mrmimegalar");
        assert_eq!(to_id(""), "");
    }

    #[test]
    fn the_path_follows_the_ledger_naming() {
        let root = Path::new("/r");
        assert_eq!(
            ledger_path(root, "fmt", "27c735b6"),
            Path::new("/r/config/backends/fmt.native-battle.routing.27c735b6.jsonl")
        );
        assert_eq!(
            ledger_path(root, "fmt", ""),
            Path::new("/r/config/backends/fmt.native-battle.routing.jsonl")
        );
    }
}
