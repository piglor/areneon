//! The `LegalityCache` of ADR-033 section 5 (option 2(a)), step A4.
//!
//! An assumed set is only legal if the pinned `TeamValidator` says so, and the core never asks the engine. The cache holds the
//! engine's answers: key = SHA-256 of the JCS of `{format_id, showdown_commit, set}` (the complete pre-validation `PokemonSet`),
//! value = [`Outcome`] (`{verdict, problems, paste, round_trip_ok}`). An outcome is a pure function of its key, so a cold and a
//! warm cache give the same answers, and the order and timing of the lookups never change one. A miss is answered by a
//! [`Source`] (the Node legality service, [`crate::service`]) in one batch, in order; a cache opened on a run root
//! ([`LegalityCache::open`]) appends every new entry to an append-only, hash-chained file ([`crate::store`]) and checks that
//! file by hash on load. All entries are held in memory.
//!
//! Nothing here decides legality: the verdicts, the problems and the paste are the engine's words, carried as data. Every bound
//! refuses with [`LegalityError::Capacity`] and never truncates.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::corpus::hex;
use crate::jcs;
use crate::store::AppendLog;

/// Entries a cache holds (a larger run root is refused on load and a larger batch on fill).
pub const MAX_ENTRIES: usize = 1 << 20;
/// Validator problems one outcome may carry.
pub const MAX_PROBLEMS: usize = 64;
/// Bytes of one problem text or one paste.
pub const MAX_TEXT: usize = 1 << 16;

/// The bounds of one cache; a value over any of them is refused, never cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub max_entries: usize,
    pub max_problems: usize,
    pub max_text: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_entries: MAX_ENTRIES,
            max_problems: MAX_PROBLEMS,
            max_text: MAX_TEXT,
        }
    }
}

/// Why the cache, its store or its service refused.
#[derive(Debug, PartialEq, Eq)]
pub enum LegalityError {
    /// The key preimage cannot be canonicalised, or a key is not 64 lower-case hex digits.
    Key(String),
    /// A value is not the outcome shape; fixed words, no value.
    Outcome(&'static str),
    /// A bound was exceeded: the name of the bound.
    Capacity(&'static str),
    /// The service refused the batch or answered something else than the contract.
    Service(String),
    /// The persisted file is not what the cache wrote (fixed words, no value).
    Store(&'static str),
    /// An operating-system failure.
    Io(String),
    /// An earlier write failed: the file may hold a torn line, so nothing more is appended.
    Poisoned,
    /// Another writer holds the run root's file.
    Locked,
    /// An earlier read, write or parse failure ended this service client; every later call fails.
    ClientPoisoned,
}

impl fmt::Display for LegalityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LegalityError::Key(why) => write!(f, "legality: bad key: {why}"),
            LegalityError::Outcome(why) => write!(f, "legality: bad outcome: {why}"),
            LegalityError::Capacity(what) => write!(f, "legality: capacity overflow: {what}"),
            LegalityError::Service(why) => write!(f, "legality: service: {why}"),
            LegalityError::Store(why) => write!(f, "legality: store: {why}"),
            LegalityError::Io(why) => write!(f, "legality: io: {why}"),
            LegalityError::Poisoned => f.write_str("legality: store: an earlier write failed"),
            LegalityError::Locked => {
                f.write_str("legality: store: another writer holds this run root")
            }
            LegalityError::ClientPoisoned => {
                f.write_str("legality: service: an earlier failure ended this client")
            }
        }
    }
}

impl std::error::Error for LegalityError {}

/// A cache key: SHA-256 of the JCS of `{format_id, showdown_commit, set}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Key([u8; 32]);

impl Key {
    /// The key of `set` for a format and a pin. `set` is the complete pre-validation `PokemonSet` as JSON.
    ///
    /// # Errors
    /// [`LegalityError::Key`] when the preimage cannot be canonicalised (a number JCS cannot print).
    pub fn of(format_id: &str, commit: &str, set: &Value) -> Result<Self, LegalityError> {
        let preimage = json!({"format_id": format_id, "showdown_commit": commit, "set": set});
        let text = jcs::canonicalize(&preimage).map_err(|e| LegalityError::Key(e.to_string()))?;
        Ok(Self(Sha256::digest(text.as_bytes()).into()))
    }

    /// The key from its 64 lower-case hex digits.
    ///
    /// # Errors
    /// [`LegalityError::Key`] for any other text.
    pub fn from_hex(text: &str) -> Result<Self, LegalityError> {
        let bad = || LegalityError::Key("a key is 64 lower-case hex digits".to_owned());
        if text.len() != 64
            || !text
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err(bad());
        }
        let mut out = [0_u8; 32];
        for (byte, pair) in out.iter_mut().zip(text.as_bytes().chunks(2)) {
            let digits = std::str::from_utf8(pair).map_err(|_| bad())?;
            *byte = u8::from_str_radix(digits, 16).map_err(|_| bad())?;
        }
        Ok(Self(out))
    }

    /// Lower-case hex.
    #[must_use]
    pub fn hex(&self) -> String {
        hex(&self.0)
    }
}

/// The validator's verdict on a set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Legal,
    Refused,
}

/// The value of a cache entry: what one service call answers for one set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outcome {
    pub verdict: Verdict,
    /// The validator's words, kept for the refusal count. Empty exactly when legal.
    pub problems: Vec<String>,
    /// The engine's canonical paste; present exactly when legal.
    pub paste: Option<String>,
    /// The paste imports back to one Pokemon that exports to the same paste. False when refused.
    pub round_trip_ok: bool,
}

const OUTCOME_SHAPE: &str = "an outcome is exactly verdict, problems, paste and round_trip_ok";

impl Outcome {
    /// Read an outcome from its JSON value, strictly: the four keys and no other, the verdict's rules (a legal outcome has a
    /// paste and no problems, a refused one problems, no paste and no round trip), every text within `limits`.
    ///
    /// # Errors
    /// [`LegalityError::Outcome`] for a shape or consistency refusal, [`LegalityError::Capacity`] for a bound.
    pub fn from_value(value: &Value, limits: &Limits) -> Result<Self, LegalityError> {
        let object = value
            .as_object()
            .ok_or(LegalityError::Outcome("an outcome is an object"))?;
        let field = |name: &str| {
            object
                .get(name)
                .ok_or(LegalityError::Outcome(OUTCOME_SHAPE))
        };
        let verdict = match field("verdict")?.as_str() {
            Some("legal") => Verdict::Legal,
            Some("refused") => Verdict::Refused,
            _ => return Err(LegalityError::Outcome("the verdict is legal or refused")),
        };
        let list = field("problems")?
            .as_array()
            .ok_or(LegalityError::Outcome("problems is a list"))?;
        if list.len() > limits.max_problems {
            return Err(LegalityError::Capacity("problems"));
        }
        let mut problems = Vec::with_capacity(list.len());
        for item in list {
            problems.push(string_of(item, limits)?);
        }
        let paste = match field("paste")? {
            Value::Null => None,
            other => Some(string_of(other, limits)?),
        };
        let round_trip_ok = field("round_trip_ok")?
            .as_bool()
            .ok_or(LegalityError::Outcome("round_trip_ok is a boolean"))?;
        if object.len() != 4 {
            return Err(LegalityError::Outcome(OUTCOME_SHAPE));
        }
        let consistent = match verdict {
            Verdict::Legal => problems.is_empty() && paste.is_some(),
            Verdict::Refused => !problems.is_empty() && paste.is_none() && !round_trip_ok,
        };
        if !consistent {
            return Err(LegalityError::Outcome(
                "the verdict contradicts the other fields",
            ));
        }
        Ok(Self {
            verdict,
            problems,
            paste,
            round_trip_ok,
        })
    }

    /// The outcome `buildAssumedSet` and `createSetLegality` accept: the validator took the set and its canonical paste imports
    /// back unchanged. A legal verdict alone is not enough (a legal set whose round trip fails is refused there).
    #[must_use]
    pub fn usable(&self) -> bool {
        self.verdict == Verdict::Legal && self.round_trip_ok
    }

    /// The JSON value (keys in any order: callers canonicalise).
    #[must_use]
    pub fn to_value(&self) -> Value {
        json!({
            "verdict": match self.verdict { Verdict::Legal => "legal", Verdict::Refused => "refused" },
            "problems": self.problems,
            "paste": self.paste,
            "round_trip_ok": self.round_trip_ok,
        })
    }
}

fn string_of(value: &Value, limits: &Limits) -> Result<String, LegalityError> {
    let s = value
        .as_str()
        .ok_or(LegalityError::Outcome("a text field is a string"))?;
    if s.len() > limits.max_text {
        return Err(LegalityError::Capacity("text"));
    }
    Ok(s.to_owned())
}

/// What answers a miss: one call answers a batch of sets, in order. The Node service is the real one.
pub trait Source {
    /// The outcome of each set, in the order given, for the format and pin.
    ///
    /// # Errors
    /// [`LegalityError::Service`] and the others when the batch cannot be answered; nothing is guessed.
    fn resolve(
        &mut self,
        format_id: &str,
        commit: &str,
        sets: &[Value],
    ) -> Result<Vec<Outcome>, LegalityError>;
}

/// What a lookup found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Probe {
    Hit(Outcome),
    Miss(Key),
}

/// Lookup counts: the numbers the ADR's section 5 and gate O-d report. A lookup of a key not yet held is a miss; a later
/// lookup of the same key (in the same batch too) is a hit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub lookups: u64,
    pub hits: u64,
    pub misses: u64,
    /// Calls made to the source and sets they carried.
    pub service_calls: u64,
    pub service_sets: u64,
}

/// The cache.
pub struct LegalityCache {
    format_id: String,
    commit: String,
    limits: Limits,
    entries: BTreeMap<Key, Outcome>,
    counts: Counts,
    log: Option<AppendLog>,
}

/// A format id is lower-case letters and digits; a pin is 40 lower-case hex digits (a path and a key part are built from them).
fn check_identity(format_id: &str, commit: &str) -> Result<(), LegalityError> {
    let format_ok = !format_id.is_empty()
        && format_id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit());
    let commit_ok = commit.len() == 40
        && commit
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    if format_ok && commit_ok {
        Ok(())
    } else {
        Err(LegalityError::Key(
            "a format id is lower-case letters and digits and a pin 40 lower-case hex digits"
                .to_owned(),
        ))
    }
}

impl LegalityCache {
    /// An empty cache that keeps nothing on disk.
    ///
    /// # Errors
    /// [`LegalityError::Key`] for a malformed format id or pin.
    pub fn in_memory(format_id: &str, commit: &str, limits: Limits) -> Result<Self, LegalityError> {
        check_identity(format_id, commit)?;
        Ok(Self {
            format_id: format_id.to_owned(),
            commit: commit.to_owned(),
            limits,
            entries: BTreeMap::new(),
            counts: Counts::default(),
            log: None,
        })
    }

    /// The cache of a run root: its file for this pin, format and vocabulary hash is created, or loaded and verified (every
    /// key recomputed from its stored set, the hash chain, no duplicate, no torn line).
    ///
    /// # Errors
    /// Any [`LegalityError`] of the file: a different pin, format or vocabulary hash in its header, a broken chain, a key that
    /// is not its set's, a duplicate, an outcome that is not the shape, a bound.
    pub fn open(
        root: &Path,
        format_id: &str,
        commit: &str,
        vocabulary_hash: &str,
        limits: Limits,
    ) -> Result<Self, LegalityError> {
        Self::open_with_wait(
            root,
            format_id,
            commit,
            vocabulary_hash,
            limits,
            crate::store::LOCK_WAIT,
        )
    }

    /// [`LegalityCache::open`] waiting at most `wait` for the run root's lock (zero: answer at once).
    ///
    /// # Errors
    /// As [`LegalityCache::open`].
    pub fn open_with_wait(
        root: &Path,
        format_id: &str,
        commit: &str,
        vocabulary_hash: &str,
        limits: Limits,
        wait: std::time::Duration,
    ) -> Result<Self, LegalityError> {
        let mut cache = Self::in_memory(format_id, commit, limits)?;
        let (log, loaded) =
            AppendLog::open_with_wait(root, format_id, commit, vocabulary_hash, &limits, wait)?;
        cache.entries = loaded;
        cache.log = Some(log);
        Ok(cache)
    }

    /// Entries held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when nothing is held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The counts so far.
    #[must_use]
    pub fn counts(&self) -> Counts {
        self.counts
    }

    /// The entry of a key, without counting a lookup.
    #[must_use]
    pub fn get(&self, key: &Key) -> Option<&Outcome> {
        self.entries.get(key)
    }

    /// Whether the cache holds a [`Outcome::usable`] outcome for the key (false for a refused set and for one it does not hold).
    #[must_use]
    pub fn is_usable(&self, key: &Key) -> bool {
        self.entries.get(key).is_some_and(Outcome::usable)
    }

    /// The key of a set under this cache's format and pin.
    ///
    /// # Errors
    /// [`LegalityError::Key`] when the set cannot be canonicalised.
    pub fn key_of(&self, set: &Value) -> Result<Key, LegalityError> {
        Key::of(&self.format_id, &self.commit, set)
    }

    /// One lookup: a hit gives the outcome, a miss the key to ask the service about (the loop parks the slot, then calls
    /// [`LegalityCache::fill`]).
    ///
    /// # Errors
    /// [`LegalityError::Key`] when the set cannot be canonicalised.
    pub fn probe(&mut self, set: &Value) -> Result<Probe, LegalityError> {
        let key = self.key_of(set)?;
        self.counts.lookups += 1;
        if let Some(outcome) = self.entries.get(&key) {
            self.counts.hits += 1;
            Ok(Probe::Hit(outcome.clone()))
        } else {
            self.counts.misses += 1;
            Ok(Probe::Miss(key))
        }
    }

    /// Ask the source about every set the cache does not hold (each distinct key once, in first-seen order), in one call, and
    /// keep the answers. Counts no lookup. A source that answers the wrong number of outcomes is refused and keeps nothing.
    ///
    /// # Errors
    /// [`LegalityError::Capacity`] when the entries would pass the bound, the source's and the store's errors.
    pub fn fill(&mut self, sets: &[Value], source: &mut dyn Source) -> Result<(), LegalityError> {
        let mut seen = BTreeSet::new();
        let mut todo: Vec<(Key, &Value)> = Vec::new();
        for set in sets {
            let key = self.key_of(set)?;
            if !self.entries.contains_key(&key) && seen.insert(key) {
                todo.push((key, set));
            }
        }
        self.fill_pairs(&todo, source)
    }

    fn fill_pairs(
        &mut self,
        todo: &[(Key, &Value)],
        source: &mut dyn Source,
    ) -> Result<(), LegalityError> {
        if todo.is_empty() {
            return Ok(());
        }
        if self.entries.len().saturating_add(todo.len()) > self.limits.max_entries {
            return Err(LegalityError::Capacity("entries"));
        }
        let sets: Vec<Value> = todo.iter().map(|(_, set)| (*set).clone()).collect();
        let outcomes = source.resolve(&self.format_id, &self.commit, &sets)?;
        self.counts.service_calls += 1;
        self.counts.service_sets += u64::try_from(sets.len()).unwrap_or(u64::MAX);
        if outcomes.len() != sets.len() {
            return Err(LegalityError::Service(
                "the service answered another number of outcomes than sets".to_owned(),
            ));
        }
        if let Some(log) = self.log.as_mut() {
            let records: Vec<(Key, &Value, &Outcome)> = todo
                .iter()
                .zip(outcomes.iter())
                .map(|((key, set), outcome)| (*key, *set, outcome))
                .collect();
            log.append(&self.format_id, &self.commit, &records)?;
        }
        for ((key, _), outcome) in todo.iter().zip(outcomes) {
            self.entries.insert(*key, outcome);
        }
        Ok(())
    }

    /// The outcome of every set, in order: lookups first (a key not yet held is one miss however often the batch repeats it),
    /// then one source call for the misses.
    ///
    /// # Errors
    /// The errors of [`LegalityCache::fill`]; and [`LegalityError::Service`] if a key is still absent afterwards (a defect).
    pub fn resolve_batch(
        &mut self,
        sets: &[Value],
        source: &mut dyn Source,
    ) -> Result<Vec<Outcome>, LegalityError> {
        let mut keys = Vec::with_capacity(sets.len());
        let mut seen = BTreeSet::new();
        let mut todo: Vec<(Key, &Value)> = Vec::new();
        for set in sets {
            let key = self.key_of(set)?;
            self.counts.lookups += 1;
            if self.entries.contains_key(&key) || !seen.insert(key) {
                self.counts.hits += 1;
            } else {
                self.counts.misses += 1;
                todo.push((key, set));
            }
            keys.push(key);
        }
        self.fill_pairs(&todo, source)?;
        keys.iter()
            .map(|key| {
                self.entries.get(key).cloned().ok_or_else(|| {
                    LegalityError::Service("a key is absent after the service answered".to_owned())
                })
            })
            .collect()
    }
}
