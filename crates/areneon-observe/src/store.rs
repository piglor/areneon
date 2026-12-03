//! The persistence of the `LegalityCache` (ADR-033 section 5): one append-only file per run root, keyed by pin, format and
//! vocabulary hash, checked by hash on load.
//!
//! Layout: line 0 is the header (`{format_id, kind, schema_version, showdown_commit, vocabulary_hash}`), each later line one
//! entry `{h, key, outcome, set}`, every line in JCS bytes. `h` chains the file: it is the SHA-256 of the previous line's hash
//! (the header's own SHA-256 for the first entry) followed by the JCS bytes of `{key, outcome, set}`. A load recomputes every
//! chain hash, every key from its stored set, and refuses a changed, dropped, reordered or duplicated line, a non-canonical
//! line, a header for another pin, format or vocabulary, and a file that does not end in a newline (a torn write).

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::cache::{Key, LegalityError, Limits, Outcome};
use crate::corpus::hex;
use crate::jcs;

const KIND: &str = "areneon-legality-cache";

/// The file of a run root for this pin, format and vocabulary hash.
///
/// # Errors
/// [`LegalityError::Store`] when the vocabulary hash is not 64 lower-case hex digits (it names a file).
pub fn path_for(
    root: &Path,
    format_id: &str,
    commit: &str,
    vocabulary_hash: &str,
) -> Result<PathBuf, LegalityError> {
    if vocabulary_hash.len() != 64
        || !vocabulary_hash
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(LegalityError::Store(
            "the vocabulary hash is 64 lower-case hex digits",
        ));
    }
    let pin: String = commit.chars().take(12).collect();
    let vocab: String = vocabulary_hash.chars().take(16).collect();
    Ok(root.join(format!("legality-{pin}-{format_id}-{vocab}.jsonl")))
}

fn header(format_id: &str, commit: &str, vocabulary_hash: &str) -> Value {
    json!({
        "format_id": format_id,
        "kind": KIND,
        "schema_version": 1,
        "showdown_commit": commit,
        "vocabulary_hash": vocabulary_hash,
    })
}

fn sha(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn chain(previous: &[u8; 32], body: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(previous);
    hasher.update(body.as_bytes());
    hasher.finalize().into()
}

fn io(error: &std::io::Error) -> LegalityError {
    LegalityError::Io(error.kind().to_string())
}

/// The open file and the head of its chain.
pub struct AppendLog {
    file: File,
    head: [u8; 32],
    poisoned: bool,
}

impl AppendLog {
    /// Create the file with its header, or load and verify it. Returns the log and the entries it holds.
    ///
    /// # Errors
    /// [`LegalityError::Store`] for any refusal of the file, [`LegalityError::Capacity`] past `limits`, [`LegalityError::Io`].
    pub fn open(
        root: &Path,
        format_id: &str,
        commit: &str,
        vocabulary_hash: &str,
        limits: &Limits,
    ) -> Result<(Self, BTreeMap<Key, Outcome>), LegalityError> {
        let path = path_for(root, format_id, commit, vocabulary_hash)?;
        let want = jcs::canonicalize(&header(format_id, commit, vocabulary_hash))
            .map_err(|e| LegalityError::Key(e.to_string()))?;
        if !path.exists() {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
                .map_err(|e| io(&e))?;
            file.write_all(format!("{want}\n").as_bytes())
                .map_err(|e| io(&e))?;
            file.sync_all().map_err(|e| io(&e))?;
            let log = Self {
                file: OpenOptions::new()
                    .append(true)
                    .open(&path)
                    .map_err(|e| io(&e))?,
                head: sha(want.as_bytes()),
                poisoned: false,
            };
            return Ok((log, BTreeMap::new()));
        }
        let bytes = fs::read(&path).map_err(|e| io(&e))?;
        let (head, entries) = load(&bytes, &want, format_id, commit, limits)?;
        let file = OpenOptions::new()
            .append(true)
            .open(&path)
            .map_err(|e| io(&e))?;
        Ok((
            Self {
                file,
                head,
                poisoned: false,
            },
            entries,
        ))
    }

    /// Append entries (the key, the set it is the key of, the outcome) in order and flush them to disk before returning.
    ///
    /// # Errors
    /// [`LegalityError::Poisoned`] after an earlier failed write, [`LegalityError::Io`] on this one (and the log is poisoned).
    pub fn append(
        &mut self,
        format_id: &str,
        commit: &str,
        records: &[(Key, &Value, &Outcome)],
    ) -> Result<(), LegalityError> {
        if self.poisoned {
            return Err(LegalityError::Poisoned);
        }
        let mut buffer = String::new();
        let mut head = self.head;
        for (key, set, outcome) in records {
            if Key::of(format_id, commit, set)? != *key {
                return Err(LegalityError::Store("a key is not its set's key"));
            }
            let body = jcs::canonicalize(
                &json!({"key": key.hex(), "outcome": outcome.to_value(), "set": set}),
            )
            .map_err(|e| LegalityError::Key(e.to_string()))?;
            head = chain(&head, &body);
            let line = jcs::canonicalize(
                &json!({"h": hex(&head), "key": key.hex(), "outcome": outcome.to_value(), "set": set}),
            )
            .map_err(|e| LegalityError::Key(e.to_string()))?;
            buffer.push_str(&line);
            buffer.push('\n');
        }
        let written = self
            .file
            .write_all(buffer.as_bytes())
            .and_then(|()| self.file.sync_data());
        if let Err(error) = written {
            self.poisoned = true;
            return Err(io(&error));
        }
        self.head = head;
        Ok(())
    }
}

fn load(
    bytes: &[u8],
    want_header: &str,
    format_id: &str,
    commit: &str,
    limits: &Limits,
) -> Result<([u8; 32], BTreeMap<Key, Outcome>), LegalityError> {
    let text =
        std::str::from_utf8(bytes).map_err(|_| LegalityError::Store("the file is not UTF-8"))?;
    if text.contains('\r') {
        return Err(LegalityError::Store("the file holds a carriage return"));
    }
    if !text.ends_with('\n') {
        return Err(LegalityError::Store("the file does not end in a newline"));
    }
    let mut lines = text.lines();
    let first = lines.next().unwrap_or("");
    if first != want_header {
        return Err(LegalityError::Store(
            "the header is not this pin, format and vocabulary",
        ));
    }
    let mut head = sha(first.as_bytes());
    let mut entries = BTreeMap::new();
    for line in lines {
        let value: Value =
            serde_json::from_str(line).map_err(|_| LegalityError::Store("a line is not JSON"))?;
        let canonical = jcs::canonicalize(&value)
            .map_err(|_| LegalityError::Store("a line is not canonical"))?;
        if canonical != line {
            return Err(LegalityError::Store("a line is not canonical"));
        }
        let object = value
            .as_object()
            .filter(|o| o.len() == 4)
            .ok_or(LegalityError::Store(
                "an entry is exactly h, key, outcome and set",
            ))?;
        let part = |name: &str| {
            object.get(name).ok_or(LegalityError::Store(
                "an entry is exactly h, key, outcome and set",
            ))
        };
        let key_text = part("key")?
            .as_str()
            .ok_or(LegalityError::Store("a key is text"))?;
        let key = Key::from_hex(key_text)
            .map_err(|_| LegalityError::Store("a key is not 64 hex digits"))?;
        let set = part("set")?;
        if Key::of(format_id, commit, set)? != key {
            return Err(LegalityError::Store("a key is not its set's key"));
        }
        let outcome = Outcome::from_value(part("outcome")?, limits)?;
        let body =
            jcs::canonicalize(&json!({"key": key_text, "outcome": part("outcome")?, "set": set}))
                .map_err(|e| LegalityError::Key(e.to_string()))?;
        head = chain(&head, &body);
        if part("h")?.as_str() != Some(hex(&head).as_str()) {
            return Err(LegalityError::Store("the hash chain is broken"));
        }
        if entries.len() >= limits.max_entries {
            return Err(LegalityError::Capacity("entries"));
        }
        if entries.insert(key, outcome).is_some() {
            return Err(LegalityError::Store("a key is repeated"));
        }
    }
    Ok((head, entries))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::Verdict;

    const COMMIT: &str = "7244fe8e28fa8bc4d0809ae30d183c608b62bb2b";

    fn outcome() -> Outcome {
        Outcome {
            verdict: Verdict::Legal,
            problems: vec![],
            paste: Some("p".to_owned()),
            round_trip_ok: true,
        }
    }

    #[test]
    fn an_append_of_a_key_that_is_not_its_sets_is_refused_and_a_failed_write_poisons_the_log() {
        let root = std::env::temp_dir().join(format!("legality-store-unit-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let vocab = "ab".repeat(32);
        let (mut log, entries) =
            AppendLog::open(&root, "gen9ou", COMMIT, &vocab, &Limits::default()).unwrap();
        assert!(entries.is_empty());
        let set = json!({"a": 1});
        let key = Key::of("gen9ou", COMMIT, &set).unwrap();
        let other = Key::of("gen9ou", COMMIT, &json!({"a": 2})).unwrap();
        let out = outcome();
        assert_eq!(
            log.append("gen9ou", COMMIT, &[(other, &set, &out)]),
            Err(LegalityError::Store("a key is not its set's key"))
        );
        // A handle that cannot write: the append fails with an I/O error and nothing more is appended after it.
        let path = path_for(&root, "gen9ou", COMMIT, &vocab).unwrap();
        log.file = File::open(&path).unwrap();
        assert!(matches!(
            log.append("gen9ou", COMMIT, &[(key, &set, &out)]),
            Err(LegalityError::Io(_))
        ));
        assert_eq!(
            log.append("gen9ou", COMMIT, &[(key, &set, &out)]),
            Err(LegalityError::Poisoned)
        );
    }
}
