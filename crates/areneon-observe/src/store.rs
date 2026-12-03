//! The persistence of the `LegalityCache` (ADR-033 section 5): one append-only file per run root, keyed by pin, format and
//! vocabulary hash, checked by hash on load.
//!
//! Layout: line 0 is the header (`{format_id, kind, schema_version, showdown_commit, vocabulary_hash}`), each later line one
//! entry `{h, key, outcome, set}`, every line in JCS bytes. `h` chains the file: it is the SHA-256 of the previous line's hash
//! (the header's own SHA-256 for the first entry) followed by the JCS bytes of `{key, outcome, set}`. A load recomputes every
//! chain hash, every key from its stored set, and refuses a changed, dropped, reordered or duplicated line, a non-canonical
//! line, a header for another pin, format or vocabulary, and a file that does not end in a newline (a torn write).
//!
//! Writers: the open log holds an exclusive advisory lock (`flock`) on the file for its lifetime; a second writer fails with
//! [`LegalityError::Locked`]. An `flock` belongs to the open file description, which a child forked by ANOTHER thread of the
//! same process shares until it execs (std opens files `O_CLOEXEC`), so an open can see a transient `Locked` while the process
//! spawns children. [`AppendLog::open`] and [`repair`] therefore retry, on `Locked` only, for [`LOCK_WAIT`] (about 1 s, backoff
//! from 5 ms doubling) before they return it; [`AppendLog::open_with_wait`] and [`repair_with_wait`] take the bound (zero: the
//! answer at once).
//!
//! Rollback: beside the file, `<file>.head` holds `{base, base_head, count, head}`: `count` entries and the chain hash after
//! them, and the batch boundary the same write started from (`base` entries, chain hash `base_head`). The sidecar is written
//! AHEAD of the data: an append first makes the sidecar (temporary file, fsync, rename, directory fsync) state the intended
//! count and head with the previous boundary as the base, then appends and fsyncs the data. So a valid store is in exactly one
//! of two states: the file holds exactly `count` entries and its chain hash there is `head` (complete), or it holds between
//! `base` and `count - 1` entries, the chain hash at `base` is `base_head` and the file is the prefix of a batch that was in
//! progress (torn). A load refuses a file with MORE entries than `count` (an older sidecar), with fewer than `base` (it lost
//! at least the whole last completed batch beside its sidecar), a chain hash that differs at `base` or, when complete, at
//! `count`, and a missing sidecar (an empty file beside a sidecar is a file that lost its data, not a new store). A load (and [`repair`]) that finds a torn batch brings the sidecar up to date (`base` =
//! `count` = the entries held) before it returns. **Residual risk:** losing the file AND its sidecar together to a consistent
//! older pair (restoring both from an older backup) is not seen; so is losing exactly the last batch of the file while the
//! sidecar stays (it looks like a crash during that batch). The chain only proves the file is a prefix of what some writer
//! wrote. In the torn branch only the chain at `base` is checked against the sidecar: the entries between `base` and
//! `count - 1` are never compared with `head`, so a torn batch's tail is accepted on chain validity alone (a valid replacement
//! of the in-progress batch's entries, or a cut anywhere between `base` and `count - 1`, is not detected) and the sidecar is
//! then rewritten to what the file holds. A file that holds only its header (or a torn header) and has no sidecar is a crash before the first sidecar write:
//! it is an empty new store, and the header and sidecar are made again; any entry without a sidecar is refused.
//!
//! Torn tail: a normal load refuses a file that does not end in a newline. [`repair`] is the explicit, separate operation that
//! drops the bytes after the last newline, only when everything before them verifies, and reports how many it dropped. Its
//! sidecar refresh (when a torn batch is found) happens BEFORE the truncation, deliberately: a crash between the two leaves a
//! partial line under a sidecar that is already consistent with the complete lines, which the next repair truncates; the other
//! order could leave a truncated file under a sidecar that still claims more.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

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

/// How long an open or a repair waits for a lock that another holder (or a forked child's copy of it) releases.
pub const LOCK_WAIT: Duration = Duration::from_secs(1);

/// Take the lock, retrying on [`LegalityError::Locked`] only, with exponential backoff from 5 ms, for at most `wait`.
fn lock_within(file: &File, wait: Duration) -> Result<(), LegalityError> {
    let start = Instant::now();
    let mut delay = Duration::from_millis(5);
    loop {
        match lock(file) {
            Err(LegalityError::Locked) => {
                let left = wait.saturating_sub(start.elapsed());
                if left.is_zero() {
                    return Err(LegalityError::Locked);
                }
                std::thread::sleep(delay.min(left));
                delay = delay.saturating_mul(2);
            }
            other => return other,
        }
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

struct Side {
    count: usize,
    head: String,
    base: usize,
    base_head: String,
}

fn write_sidecar(
    file: &Path,
    count: u64,
    head: &[u8; 32],
    base: u64,
    base_head: &[u8; 32],
) -> Result<(), LegalityError> {
    let sidecar = sidecar_path(file);
    let mut temporary = sidecar.as_os_str().to_owned();
    temporary.push(".tmp");
    let temporary = PathBuf::from(temporary);
    let text = jcs::canonicalize(
        &json!({"base": base, "base_head": hex(base_head), "count": count, "head": hex(head)}),
    )
    .map_err(|e| LegalityError::Key(e.to_string()))?;
    let mut handle = File::create(&temporary).map_err(|e| io(&e))?;
    handle
        .write_all(format!("{text}\n").as_bytes())
        .and_then(|()| handle.sync_all())
        .map_err(|e| io(&e))?;
    fs::rename(&temporary, &sidecar).map_err(|e| io(&e))?;
    sync_dir(&sidecar)
}

fn read_sidecar(file: &Path) -> Result<Side, LegalityError> {
    const SHAPE: &str = "the head sidecar is exactly base, base_head, count and head";
    let text = fs::read_to_string(sidecar_path(file))
        .map_err(|_| LegalityError::Store("the head sidecar is missing or unreadable"))?;
    let value: Value = serde_json::from_str(text.trim_end())
        .map_err(|_| LegalityError::Store("the head sidecar is not JSON"))?;
    let object = value
        .as_object()
        .filter(|o| o.len() == 4)
        .ok_or(LegalityError::Store(SHAPE))?;
    let number = |name: &str| {
        object
            .get(name)
            .ok_or(LegalityError::Store(SHAPE))?
            .as_u64()
            .and_then(|c| usize::try_from(c).ok())
            .ok_or(LegalityError::Store("a head sidecar count is not a count"))
    };
    let word = |name: &str| {
        object
            .get(name)
            .ok_or(LegalityError::Store(SHAPE))?
            .as_str()
            .map(str::to_owned)
            .ok_or(LegalityError::Store("a head sidecar head is not text"))
    };
    Ok(Side {
        count: number("count")?,
        head: word("head")?,
        base: number("base")?,
        base_head: word("base_head")?,
    })
}

/// Check the sidecar against the chain; on a torn batch (fewer entries than `count`) bring it up to date.
fn check_sidecar(file: &Path, loaded: &Loaded) -> Result<(), LegalityError> {
    let side = read_sidecar(file)?;
    let entries = loaded.heads.len().saturating_sub(1);
    if side.base > side.count {
        return Err(LegalityError::Store(
            "the head sidecar batch starts after its count",
        ));
    }
    if entries > side.count {
        return Err(LegalityError::Store(
            "the file has more entries than its head sidecar",
        ));
    }
    if entries < side.base {
        return Err(LegalityError::Store(
            "the file has fewer entries than its head sidecar's batch start",
        ));
    }
    let at = |n: usize| loaded.heads.get(n).map(|h| hex(h));
    if at(side.base).as_deref() != Some(side.base_head.as_str()) {
        return Err(LegalityError::Store(
            "the head sidecar does not match the chain",
        ));
    }
    if entries == side.count {
        if at(entries).as_deref() != Some(side.head.as_str()) {
            return Err(LegalityError::Store(
                "the head sidecar does not match the chain",
            ));
        }
        return Ok(());
    }
    // A batch that stopped part way: the sidecar says what was intended, the file holds a prefix of it.
    let n = u64::try_from(entries).unwrap_or(u64::MAX);
    write_sidecar(file, n, &loaded.head, n, &loaded.head)
}

/// A file with nothing past a (possibly torn) header and no sidecar: a crash before the first sidecar write.
fn is_bare_header(bytes: &[u8], want: &str, file: &Path) -> bool {
    !sidecar_path(file).exists() && format!("{want}\n").as_bytes().starts_with(bytes)
}

/// Make the store a new empty one: the file is just the header, then the sidecar, each made durable.
fn start_store(file: &mut File, path: &Path, want: &str) -> Result<[u8; 32], LegalityError> {
    file.set_len(0).map_err(|e| io(&e))?;
    file.write_all(format!("{want}\n").as_bytes())
        .and_then(|()| file.sync_all())
        .map_err(|e| io(&e))?;
    sync_dir(path)?;
    let head = sha(want.as_bytes());
    write_sidecar(path, 0, &head, 0, &head)?;
    Ok(head)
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
        Self::open_with_wait(root, format_id, commit, vocabulary_hash, limits, LOCK_WAIT)
    }

    /// [`AppendLog::open`] waiting at most `lock_wait` for the lock (zero: no wait).
    ///
    /// # Errors
    /// As [`AppendLog::open`].
    pub fn open_with_wait(
        root: &Path,
        format_id: &str,
        commit: &str,
        vocabulary_hash: &str,
        limits: &Limits,
        lock_wait: Duration,
    ) -> Result<(Self, BTreeMap<Key, Outcome>), LegalityError> {
        let path = path_for(root, format_id, commit, vocabulary_hash)?;
        let want = jcs::canonicalize(&header(format_id, commit, vocabulary_hash))
            .map_err(|e| LegalityError::Key(e.to_string()))?;
        let mut file = OpenOptions::new()
            .append(true)
            .create(true)
            .open(&path)
            .map_err(|e| io(&e))?;
        lock_within(&file, lock_wait)?;
        let bytes = fs::read(&path).map_err(|e| io(&e))?;
        // `is_bare_header` covers an empty file, and only when no sidecar exists: an empty file beside a sidecar lost its data.
        if is_bare_header(&bytes, &want, &path) {
            // A new file (or one a crash left empty or with only a header, before its sidecar).
            let head = start_store(&mut file, &path, &want)?;
            let log = Self {
                file,
                path,
                head,
                count: 0,
                poisoned: false,
            };
            return Ok((log, BTreeMap::new()));
        }
        let loaded = load(&bytes, &want, format_id, commit, limits)?;
        check_sidecar(&path, &loaded)?;
        let log = Self {
            file,
            path,
            head: loaded.head,
            count: u64::try_from(loaded.entries.len()).unwrap_or(u64::MAX),
            poisoned: false,
        };
        Ok((log, loaded.entries))
    }

    /// Append entries (the key, the set it is the key of, the outcome) in order: first the head sidecar (ahead), then the data
    /// flushed to disk, before returning.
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
        // The sidecar first, so it is never behind the data.
        if let Err(error) = write_sidecar(&self.path, count, &head, self.count, &self.head) {
            self.poisoned = true;
            return Err(error);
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
    repair_with_wait(root, format_id, commit, vocabulary_hash, limits, LOCK_WAIT)
}

/// [`repair`] waiting at most `lock_wait` for the lock (zero: no wait).
///
/// # Errors
/// As [`repair`].
pub fn repair_with_wait(
    root: &Path,
    format_id: &str,
    commit: &str,
    vocabulary_hash: &str,
    limits: &Limits,
    lock_wait: Duration,
) -> Result<u64, LegalityError> {
    let path = path_for(root, format_id, commit, vocabulary_hash)?;
    let want = jcs::canonicalize(&header(format_id, commit, vocabulary_hash))
        .map_err(|e| LegalityError::Key(e.to_string()))?;
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .map_err(|e| io(&e))?;
    lock_within(&file, lock_wait)?;
    let bytes = fs::read(&path).map_err(|e| io(&e))?;
    if is_bare_header(&bytes, &want, &path) {
        // Nothing but a (torn) header and no sidecar: an empty store, made again.
        let dropped = if bytes.len() == want.len() + 1 {
            0
        } else {
            bytes.len()
        };
        start_store(&mut file, &path, &want)?;
        return Ok(u64::try_from(dropped).unwrap_or(u64::MAX));
    }
    let keep = bytes
        .iter()
        .rposition(|b| *b == b'\n')
        .map_or(0, |at| at + 1);
    let prefix = bytes
        .get(..keep)
        .ok_or(LegalityError::Store("the file holds no complete line"))?;
    let loaded = load(prefix, &want, format_id, commit, limits)?;
    check_sidecar(&path, &loaded)?;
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
