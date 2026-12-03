//! The persistence of the `LegalityCache` (ADR-033 section 5): one append-only file per run root, keyed by pin, format and
//! vocabulary hash, checked by hash on load.
//!
//! Layout: line 0 is the header (`{format_id, kind, schema_version, showdown_commit, vocabulary_hash}`), each later line one
//! entry `{h, key, outcome, set}`, every line in JCS bytes. `h` chains the file: it is the SHA-256 of the previous line's hash
//! (the header's own SHA-256 for the first entry) followed by the JCS bytes of `{key, outcome, set}`. A load recomputes every
//! chain hash, every key from its stored set, and refuses a changed, dropped, reordered or duplicated line, a non-canonical
//! line, a header for another pin, format or vocabulary, and a file that does not end in a newline (a torn write).
//!
//! Writers: the open log holds an exclusive advisory lock (`flock`) on the file for its lifetime; a second writer fails at once
//! with [`LegalityError::Locked`].
//!
//! Rollback: beside the file, `<file>.head` holds `{count, head}`, the number of entries and the chain hash after them, rewritten
//! (temporary file, fsync, rename, directory fsync) after every append. A load refuses a file with fewer entries than the
//! sidecar's count, or whose chain hash at that count differs, and a missing sidecar. A file with more entries than the sidecar
//! counts is fine (a crash between the data and the sidecar write). **Residual risk:** an attacker or a restore that loses the
//! file AND its sidecar together (restoring both from an older backup) is not seen; the chain only proves the file is a prefix
//! of what some writer wrote.
//!
//! Torn tail: a normal load refuses a file that does not end in a newline. [`repair`] is the explicit, separate operation that
//! drops the bytes after the last newline, only when everything before them verifies, and reports how many it dropped.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions, TryLockError};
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

/// The head sidecar of a store file.
#[must_use]
pub fn sidecar_path(file: &Path) -> PathBuf {
    let mut name = file.as_os_str().to_owned();
    name.push(".head");
    PathBuf::from(name)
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

fn lock(file: &File) -> Result<(), LegalityError> {
    match file.try_lock() {
        Ok(()) => Ok(()),
        Err(TryLockError::WouldBlock) => Err(LegalityError::Locked),
        Err(TryLockError::Error(error)) => Err(io(&error)),
    }
}

/// Make a file creation, rename or truncation durable: fsync the directory that holds it.
fn sync_dir(path: &Path) -> Result<(), LegalityError> {
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    File::open(dir)
        .and_then(|d| d.sync_all())
        .map_err(|e| io(&e))
}

fn write_sidecar(file: &Path, count: u64, head: &[u8; 32]) -> Result<(), LegalityError> {
    let sidecar = sidecar_path(file);
    let mut temporary = sidecar.as_os_str().to_owned();
    temporary.push(".tmp");
    let temporary = PathBuf::from(temporary);
    let text = jcs::canonicalize(&json!({"count": count, "head": hex(head)}))
        .map_err(|e| LegalityError::Key(e.to_string()))?;
    let mut handle = File::create(&temporary).map_err(|e| io(&e))?;
    handle
        .write_all(format!("{text}\n").as_bytes())
        .and_then(|()| handle.sync_all())
        .map_err(|e| io(&e))?;
    fs::rename(&temporary, &sidecar).map_err(|e| io(&e))?;
    sync_dir(&sidecar)
}

fn check_sidecar(file: &Path, heads: &[[u8; 32]]) -> Result<(), LegalityError> {
    let text = fs::read_to_string(sidecar_path(file))
        .map_err(|_| LegalityError::Store("the head sidecar is missing or unreadable"))?;
    let value: Value = serde_json::from_str(text.trim_end())
        .map_err(|_| LegalityError::Store("the head sidecar is not JSON"))?;
    let object = value
        .as_object()
        .filter(|o| o.len() == 2)
        .ok_or(LegalityError::Store(
            "the head sidecar is exactly count and head",
        ))?;
    let count = object
        .get("count")
        .and_then(Value::as_u64)
        .and_then(|c| usize::try_from(c).ok())
        .ok_or(LegalityError::Store(
            "the head sidecar count is not a count",
        ))?;
    let stated = object
        .get("head")
        .and_then(Value::as_str)
        .ok_or(LegalityError::Store("the head sidecar head is not text"))?;
    let actual = heads.get(count).ok_or(LegalityError::Store(
        "the file has fewer entries than its head sidecar",
    ))?;
    if hex(actual) != stated {
        return Err(LegalityError::Store(
            "the head sidecar does not match the chain",
        ));
    }
    Ok(())
}

/// The open file, the head of its chain and the entries it holds.
pub struct AppendLog {
    file: File,
    path: PathBuf,
    head: [u8; 32],
    count: u64,
    poisoned: bool,
}

impl AppendLog {
    /// Create the file with its header, or load and verify it. Takes the exclusive lock first. Returns the log and the entries.
    ///
    /// # Errors
    /// [`LegalityError::Locked`] when another writer holds the file, [`LegalityError::Store`] for any refusal of the file,
    /// [`LegalityError::Capacity`] past `limits`, [`LegalityError::Io`].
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
        let mut file = OpenOptions::new()
            .append(true)
            .create(true)
            .open(&path)
            .map_err(|e| io(&e))?;
        lock(&file)?;
        let empty = file.metadata().map_err(|e| io(&e))?.len() == 0;
        if empty {
            // A new file (or one a crash left empty before its header): header, then the sidecar, each made durable.
            file.write_all(format!("{want}\n").as_bytes())
                .and_then(|()| file.sync_all())
                .map_err(|e| io(&e))?;
            sync_dir(&path)?;
            let head = sha(want.as_bytes());
            write_sidecar(&path, 0, &head)?;
            let log = Self {
                file,
                path,
                head,
                count: 0,
                poisoned: false,
            };
            return Ok((log, BTreeMap::new()));
        }
        let bytes = fs::read(&path).map_err(|e| io(&e))?;
        let loaded = load(&bytes, &want, format_id, commit, limits)?;
        check_sidecar(&path, &loaded.heads)?;
        let log = Self {
            file,
            path,
            head: loaded.head,
            count: u64::try_from(loaded.entries.len()).unwrap_or(u64::MAX),
            poisoned: false,
        };
        Ok((log, loaded.entries))
    }

    /// Append entries (the key, the set it is the key of, the outcome) in order, flush them to disk, then rewrite the head
    /// sidecar, before returning.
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
        let count = self
            .count
            .saturating_add(u64::try_from(records.len()).unwrap_or(u64::MAX));
        let written = self
            .file
            .write_all(buffer.as_bytes())
            .and_then(|()| self.file.sync_data());
        if let Err(error) = written {
            self.poisoned = true;
            return Err(io(&error));
        }
        if let Err(error) = write_sidecar(&self.path, count, &head) {
            self.poisoned = true;
            return Err(error);
        }
        self.head = head;
        self.count = count;
        Ok(())
    }
}

struct Loaded {
    head: [u8; 32],
    entries: BTreeMap<Key, Outcome>,
    /// The chain hash after 0, 1, 2, ... entries.
    heads: Vec<[u8; 32]>,
}

fn load(
    bytes: &[u8],
    want_header: &str,
    format_id: &str,
    commit: &str,
    limits: &Limits,
) -> Result<Loaded, LegalityError> {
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
    let mut heads = vec![head];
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
        heads.push(head);
    }
    Ok(Loaded {
        head,
        entries,
        heads,
    })
}

/// Drop a torn tail: the bytes after the file's last newline (a write that stopped part way). Only when every complete line
/// verifies (the same checks as a load, the head sidecar included), so it never hides tampering. Takes the exclusive lock.
/// Returns how many bytes it dropped (0 when the file was whole).
///
/// # Errors
/// [`LegalityError::Locked`], [`LegalityError::Io`] (a missing file included), or the [`LegalityError::Store`] and other
/// refusals of a load for the part that stays.
pub fn repair(
    root: &Path,
    format_id: &str,
    commit: &str,
    vocabulary_hash: &str,
    limits: &Limits,
) -> Result<u64, LegalityError> {
    let path = path_for(root, format_id, commit, vocabulary_hash)?;
    let want = jcs::canonicalize(&header(format_id, commit, vocabulary_hash))
        .map_err(|e| LegalityError::Key(e.to_string()))?;
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .map_err(|e| io(&e))?;
    lock(&file)?;
    let bytes = fs::read(&path).map_err(|e| io(&e))?;
    let keep = bytes
        .iter()
        .rposition(|b| *b == b'\n')
        .map_or(0, |at| at + 1);
    let prefix = bytes
        .get(..keep)
        .ok_or(LegalityError::Store("the file holds no complete line"))?;
    let loaded = load(prefix, &want, format_id, commit, limits)?;
    check_sidecar(&path, &loaded.heads)?;
    let dropped = bytes.len() - keep;
    if dropped > 0 {
        file.set_len(u64::try_from(keep).unwrap_or(u64::MAX))
            .and_then(|()| file.sync_all())
            .map_err(|e| io(&e))?;
        sync_dir(&path)?;
    }
    Ok(u64::try_from(dropped).unwrap_or(u64::MAX))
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

    #[test]
    fn a_sidecar_that_cannot_be_written_poisons_the_log() {
        let root = std::env::temp_dir().join(format!("legality-store-side-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let vocab = "ab".repeat(32);
        let (mut log, _) =
            AppendLog::open(&root, "gen9ou", COMMIT, &vocab, &Limits::default()).unwrap();
        let set = json!({"a": 1});
        let key = Key::of("gen9ou", COMMIT, &set).unwrap();
        // A directory where the temporary sidecar file goes: creating it fails.
        let mut temporary =
            sidecar_path(&path_for(&root, "gen9ou", COMMIT, &vocab).unwrap()).into_os_string();
        temporary.push(".tmp");
        fs::create_dir(PathBuf::from(temporary)).unwrap();
        assert!(matches!(
            log.append("gen9ou", COMMIT, &[(key, &set, &outcome())]),
            Err(LegalityError::Io(_))
        ));
        assert_eq!(
            log.append("gen9ou", COMMIT, &[(key, &set, &outcome())]),
            Err(LegalityError::Poisoned)
        );
    }
}
