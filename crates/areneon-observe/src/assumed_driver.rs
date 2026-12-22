//! The Rust twin of the assumed-set reference (ADR-033 step A4, core half): the records the TypeScript gate writes
//! (`native-assumed-gate.ts`), made by the core's [`Machine`] over the real [`LegalityCache`] and a declared-status oracle.
//!
//! The machine never decides legality or whether a status is blocked: every such question goes to the cache (a batch per cycle,
//! the machines of every opposing active together) or to the oracle, and the machine holds its state between the answers.
//! A reference refusal is a record; a capacity, a missing name or a source that cannot answer is an [`AssumedError`], the
//! caller's fallback to the references, never a guess.

// `Value["key"]` of serde_json never panics (a missing key is `Null`), which is what the indexing lint cannot see.
#![allow(
    clippy::pedantic,
    clippy::result_large_err,
    clippy::too_many_arguments,
    clippy::indexing_slicing
)]

use crate::cache::{LegalityCache, LegalityError, Source, Verdict};
use crate::history_driver::Record;
use crate::public_driver::{OwnedPublicData, SHAPE_MESSAGE, refused_before_reading, with_request};
use areneon_observe_core::CoreError;
use areneon_observe_core::assumed::{
    Answer, Ask, Data, Entry, Fail, Machine, MonFacts, Named, Reason, Rule,
};
use areneon_observe_core::json::{JsonWriter, WriteError};
use areneon_observe_core::line::Line;
use areneon_observe_core::public::{POSITIONS, PublicData, PublicReader};
use serde_json::Value;
use std::fmt::Write as _;
use std::path::Path;

/// Why a channel could not be answered.
#[derive(Debug)]
pub enum AssumedError {
    /// The input data is not of the shape the reference has.
    Data(String),
    /// The reader refused a line (the references' own words).
    Reader(String),
    /// A machine refused: a capacity, a missing name, an answer out of turn.
    Machine(Fail),
    /// The legality cache or its source failed.
    Legality(LegalityError),
    /// The declared oracle could not answer.
    Oracle(String),
    /// A writer refused.
    Write(WriteError),
}

impl std::fmt::Display for AssumedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AssumedError::Data(why) => write!(f, "assumed data: {why}"),
            AssumedError::Reader(why) => write!(f, "assumed reader: {why}"),
            AssumedError::Machine(fail) => write!(f, "assumed machine: {fail}"),
            AssumedError::Legality(error) => write!(f, "assumed legality: {error:?}"),
            AssumedError::Oracle(why) => write!(f, "assumed oracle: {why}"),
            AssumedError::Write(error) => write!(f, "assumed writer: {error:?}"),
        }
    }
}

impl std::error::Error for AssumedError {}

impl From<Fail> for AssumedError {
    fn from(fail: Fail) -> Self {
        AssumedError::Machine(fail)
    }
}
impl From<LegalityError> for AssumedError {
    fn from(error: LegalityError) -> Self {
        AssumedError::Legality(error)
    }
}
impl From<WriteError> for AssumedError {
    fn from(error: WriteError) -> Self {
        AssumedError::Write(error)
    }
}

#[derive(Debug, Clone)]
struct OwnedEntry {
    id: String,
    abilities: Vec<String>,
    moves: Vec<String>,
}

type Table = Vec<(String, String)>;

/// Everything the machine reads, owned: the vocabulary's roster and natures, the exported names, the record.
#[derive(Debug, Clone)]
pub struct AssumedTables {
    pub format_id: String,
    pub commit: String,
    pub vocabulary_hash: String,
    roster: Vec<OwnedEntry>,
    species: Table,
    abilities: Table,
    moves: Table,
    items: Table,
    natures: Table,
    ivs: [i64; 6],
    adjust_level: i64,
    nature: String,
    ability_last: bool,
    filler_last: bool,
    item: Option<String>,
    stat_points: [i64; 6],
}

fn named(t: &Table) -> Vec<Named<'_>> {
    t.iter().map(|(id, name)| Named { id, name }).collect()
}

fn text(value: &Value, what: &str) -> Result<String, AssumedError> {
    value
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| AssumedError::Data(format!("{what} is not a string")))
}

fn strings(value: &Value, what: &str) -> Result<Vec<String>, AssumedError> {
    value
        .as_array()
        .ok_or_else(|| AssumedError::Data(format!("{what} is not a list")))?
        .iter()
        .map(|v| text(v, what))
        .collect()
}

fn table(value: &Value, what: &str) -> Result<Table, AssumedError> {
    value
        .as_array()
        .ok_or_else(|| AssumedError::Data(format!("{what} is not a list")))?
        .iter()
        .map(|e| Ok((text(&e["id"], what)?, text(&e["name"], what)?)))
        .collect()
}

fn six(value: &Value, what: &str) -> Result<[i64; 6], AssumedError> {
    let list = value
        .as_array()
        .filter(|l| l.len() == 6)
        .ok_or_else(|| AssumedError::Data(format!("{what} is not six numbers")))?;
    let mut out = [0; 6];
    for (slot, v) in out.iter_mut().zip(list) {
        *slot = v
            .as_i64()
            .ok_or_else(|| AssumedError::Data(format!("{what} holds a non-integer")))?;
    }
    Ok(out)
}

fn first_or_last(rule: &Value, what: &str) -> Result<bool, AssumedError> {
    match rule.as_str() {
        Some("first_in_vocabulary_order") => Ok(false),
        Some("last_in_vocabulary_order") => Ok(true),
        _ => Err(AssumedError::Data(format!("{what} is not a known rule"))),
    }
}

/// The three files of one format's assumed-set tables, relative to the repository root.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssumedFiles {
    /// The golden team vocabulary.
    pub vocabulary: String,
    /// The exported id and name tables.
    pub names: String,
    /// The reviewed assumption record.
    pub config: String,
}

impl AssumedFiles {
    /// The files of the active format: its golden vocabulary and names under `fixtures/showdown/<format>/`, and the reviewed
    /// assumption record named for the Showdown pin that vocabulary names (`config/baselines/damage-aware.v1.<first 8 digits>.json`).
    ///
    /// # Errors
    /// The active regulation record is malformed, or the vocabulary is unreadable or does not name a Showdown commit.
    pub fn active(root: &Path) -> Result<Self, AssumedError> {
        let vocabulary =
            crate::active::fixture_file("team-vocabulary.json").map_err(AssumedError::Data)?;
        let body = std::fs::read_to_string(root.join(&vocabulary))
            .map_err(|e| AssumedError::Data(format!("{vocabulary}: {e}")))?;
        let value: Value = serde_json::from_str(&body)
            .map_err(|e| AssumedError::Data(format!("{vocabulary}: {e}")))?;
        let commit = text(&value["showdown_commit"], "showdown_commit")?;
        let short = commit
            .get(..8)
            .ok_or_else(|| AssumedError::Data("showdown_commit is too short".to_owned()))?;
        Ok(Self {
            names: crate::active::fixture_file("assumed-set-names.json")
                .map_err(AssumedError::Data)?,
            config: format!("config/baselines/damage-aware.v1.{short}.json"),
            vocabulary,
        })
    }
}

impl AssumedTables {
    /// Read the three files of the active format under `root` (see [`AssumedFiles::active`]).
    ///
    /// # Errors
    /// A file is unreadable, or a field is not of the expected shape, or the files do not agree on the format or pin.
    pub fn load(root: &Path) -> Result<Self, AssumedError> {
        Self::load_files(root, &AssumedFiles::active(root)?)
    }

    /// Read the given three files under `root`.
    ///
    /// # Errors
    /// As [`AssumedTables::load`].
    pub fn load_files(root: &Path, files: &AssumedFiles) -> Result<Self, AssumedError> {
        let read = |file: &str| -> Result<Value, AssumedError> {
            let text = std::fs::read_to_string(root.join(file))
                .map_err(|e| AssumedError::Data(format!("{file}: {e}")))?;
            serde_json::from_str(&text).map_err(|e| AssumedError::Data(format!("{file}: {e}")))
        };
        let vocabulary = read(&files.vocabulary)?;
        let names = read(&files.names)?;
        let config = read(&files.config)?;
        let format_id = text(&vocabulary["format_id"], "format_id")?;
        let commit = text(&vocabulary["showdown_commit"], "showdown_commit")?;
        if names["format_id"] != vocabulary["format_id"]
            || names["showdown_commit"] != vocabulary["showdown_commit"]
            || config["format_id"] != vocabulary["format_id"]
        {
            return Err(AssumedError::Data(
                "the files name different formats or pins".to_owned(),
            ));
        }
        let rule = &config["assumed_set"];
        let item = match rule["item"]["kind"].as_str() {
            Some("none") => None,
            Some("fixed") => Some(text(&rule["item"]["item"], "item")?),
            _ => return Err(AssumedError::Data("the item rule is unknown".to_owned())),
        };
        let points = &rule["stat_points"];
        let mut stat_points = [0; 6];
        for (slot, key) in stat_points
            .iter_mut()
            .zip(["hp", "atk", "def", "spa", "spd", "spe"])
        {
            *slot = points[key]
                .as_i64()
                .ok_or_else(|| AssumedError::Data(format!("stat point {key} is missing")))?;
        }
        let roster = vocabulary["roster"]
            .as_array()
            .ok_or_else(|| AssumedError::Data("roster is not a list".to_owned()))?
            .iter()
            .map(|e| {
                Ok(OwnedEntry {
                    id: text(&e["id"], "roster id")?,
                    abilities: strings(&e["abilities"], "abilities")?,
                    moves: strings(&e["moves"], "moves")?,
                })
            })
            .collect::<Result<Vec<_>, AssumedError>>()?;
        Ok(Self {
            vocabulary_hash: text(&names["vocabulary_hash"], "vocabulary_hash")?,
            format_id,
            commit,
            roster,
            species: table(&names["species"], "species")?,
            abilities: table(&names["abilities"], "abilities")?,
            moves: table(&names["moves"], "moves")?,
            items: table(&names["items"], "items")?,
            natures: table(&vocabulary["natures"], "natures")?,
            ivs: six(&names["ivs"], "ivs")?,
            adjust_level: vocabulary["rules"]["adjust_level"]
                .as_i64()
                .ok_or_else(|| AssumedError::Data("adjust_level is missing".to_owned()))?,
            nature: text(&rule["nature"], "nature")?,
            ability_last: first_or_last(&rule["ability"], "the ability rule")?,
            filler_last: first_or_last(&rule["filler_move"], "the filler rule")?,
            item,
            stat_points,
        })
    }

    /// Run `f` with the borrowed form the machine reads.
    pub fn with<R>(&self, f: impl FnOnce(&Data<'_>) -> R) -> R {
        let lists: Vec<(Vec<&str>, Vec<&str>)> = self
            .roster
            .iter()
            .map(|e| {
                (
                    e.abilities.iter().map(String::as_str).collect(),
                    e.moves.iter().map(String::as_str).collect(),
                )
            })
            .collect();
        let roster: Vec<Entry<'_>> = self
            .roster
            .iter()
            .zip(&lists)
            .map(|(e, (abilities, moves))| Entry {
                id: &e.id,
                abilities,
                moves,
            })
            .collect();
        let (species, abilities, moves, items, natures) = (
            named(&self.species),
            named(&self.abilities),
            named(&self.moves),
            named(&self.items),
            named(&self.natures),
        );
        f(&Data {
            roster: &roster,
            species: &species,
            abilities: &abilities,
            moves: &moves,
            items: &items,
            natures: &natures,
            ivs: self.ivs,
            adjust_level: self.adjust_level,
            rule: Rule {
                nature: &self.nature,
                ability_last: self.ability_last,
                filler_last: self.filler_last,
                item: self.item.as_deref(),
                stat_points: self.stat_points,
            },
        })
    }
}

impl AssumedTables {
    /// The borrowed form for the life of the process: building it walks every move list of the roster, which a decision in play should
    /// not pay for. Made once per run.
    #[must_use]
    pub fn leaked(&self) -> &'static Data<'static> {
        fn list(of: &'static [String]) -> &'static [&'static str] {
            Box::leak(
                of.iter()
                    .map(String::as_str)
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            )
        }
        fn names(of: &'static Table) -> &'static [Named<'static>] {
            Box::leak(named(of).into_boxed_slice())
        }
        let own: &'static Self = Box::leak(Box::new(self.clone()));
        let roster: Vec<Entry<'static>> = own
            .roster
            .iter()
            .map(|e| Entry {
                id: &e.id,
                abilities: list(&e.abilities),
                moves: list(&e.moves),
            })
            .collect();
        Box::leak(Box::new(Data {
            roster: Box::leak(roster.into_boxed_slice()),
            species: names(&own.species),
            abilities: names(&own.abilities),
            moves: names(&own.moves),
            items: names(&own.items),
            natures: names(&own.natures),
            ivs: own.ivs,
            adjust_level: own.adjust_level,
            rule: Rule {
                nature: &own.nature,
                ability_last: own.ability_last,
                filler_last: own.filler_last,
                item: own.item.as_deref(),
                stat_points: own.stat_points,
            },
        }))
    }
}

/// One declared-status question as the oracle sees it: where it is asked and the question's JCS bytes.
#[derive(Debug, Clone, Copy)]
pub struct Declared<'a> {
    pub index: usize,
    pub slot: char,
    pub round: usize,
    pub query: &'a str,
}

/// The declared-status oracle: whether the engine refuses the Pokemon's public status on the asked set. The real one is the
/// mechanics probe; the gate's is the reference's recorded verdicts.
pub trait Oracle {
    /// # Errors
    /// The oracle cannot answer: a fallback, never a guess.
    fn blocked(&mut self, question: &Declared<'_>) -> Result<bool, String>;
}

impl<F: FnMut(&Declared<'_>) -> Result<bool, String>> Oracle for F {
    fn blocked(&mut self, question: &Declared<'_>) -> Result<bool, String> {
        self(question)
    }
}

fn render<F>(f: F) -> Result<String, AssumedError>
where
    F: FnOnce(&mut JsonWriter<'_, String>) -> Result<(), WriteError>,
{
    let mut out = String::new();
    let mut writer = JsonWriter::new(&mut out);
    f(&mut writer)?;
    writer.finish()?;
    Ok(out)
}

fn quote(text: &str) -> Result<String, AssumedError> {
    render(|w| w.string(text))
}

struct Job<'d> {
    slot: char,
    name: Option<String>,
    machine: Machine<'d>,
    rounds: Vec<String>,
    problems: Vec<String>,
    declared: usize,
    ask: Ask,
}

/// The entries of one `|request|` line: one per opposing active (slot order, fainted skipped), each with the rounds the machine
/// took and its result. The machines of the actives run in the same cycles: all legality questions of a cycle go to the cache
/// as one batch, then each declared question to the oracle.
///
/// # Errors
/// See [`AssumedError`].
pub fn entries(
    data: &Data<'_>,
    actives: &[(char, MonFacts)],
    index: usize,
    cache: &mut LegalityCache,
    source: &mut dyn Source,
    oracle: &mut dyn Oracle,
) -> Result<String, AssumedError> {
    let mut jobs: Vec<Job<'_>> = Vec::new();
    for (slot, mon) in actives {
        let mut machine = Machine::new(data, mon);
        let ask = machine.resume(Answer::Start)?;
        let name = mon.name.as_ref().map(|n| n.as_str().to_owned());
        jobs.push(Job {
            slot: *slot,
            name,
            machine,
            rounds: Vec::new(),
            problems: Vec::new(),
            declared: 0,
            ask,
        });
    }
    loop {
        let waiting: Vec<usize> = (0..jobs.len())
            .filter(|&n| jobs.get(n).is_some_and(|j| j.ask == Ask::Legality))
            .collect();
        if !waiting.is_empty() {
            let mut sets = Vec::with_capacity(waiting.len());
            let mut rendered = Vec::with_capacity(waiting.len());
            for &n in &waiting {
                let job = jobs.get(n).ok_or(Fail::Sequence)?;
                let set = render(|w| job.machine.write_pre(w))?;
                sets.push(
                    serde_json::from_str::<Value>(&set)
                        .map_err(|e| AssumedError::Data(e.to_string()))?,
                );
                rendered.push(set);
            }
            let outcomes = cache.resolve_batch(&sets, source)?;
            for ((&n, set), outcome) in waiting.iter().zip(rendered).zip(outcomes) {
                let job = jobs.get_mut(n).ok_or(Fail::Sequence)?;
                job.rounds
                    .push(format!("{{\"kind\":\"legality\",\"set\":{set}}}"));
                let legal = outcome.verdict == Verdict::Legal;
                if !legal {
                    job.problems = outcome.problems.clone();
                }
                job.ask = job.machine.resume(Answer::Legality {
                    legal,
                    round_trip_ok: outcome.round_trip_ok,
                    paste: outcome.paste.as_deref().unwrap_or(""),
                })?;
            }
        }
        let mut asked = false;
        for job in &mut jobs {
            if job.ask != Ask::Declared {
                continue;
            }
            asked = true;
            let query = render(|w| job.machine.write_declared(w))?;
            let blocked = oracle
                .blocked(&Declared {
                    index,
                    slot: job.slot,
                    round: job.declared,
                    query: &query,
                })
                .map_err(AssumedError::Oracle)?;
            job.declared += 1;
            job.rounds.push(format!(
                "{{\"blocked\":{blocked},\"kind\":\"declared\",\"query\":{query}}}"
            ));
            job.ask = job.machine.resume(Answer::Declared(blocked))?;
        }
        if waiting.is_empty() && !asked {
            break;
        }
    }
    let mut out = String::from("[");
    for (n, job) in jobs.iter().enumerate() {
        if n > 0 {
            out.push(',');
        }
        let legal_message = format!(
            "{}{}",
            Reason::NoLegalSet.message(),
            job.problems.join("; ")
        );
        let result = render(|w| job.machine.write_result(&legal_message, w))?;
        let name = match &job.name {
            Some(name) => quote(name)?,
            None => "null".to_owned(),
        };
        let _ = write!(
            out,
            "{{\"name\":{name},\"result\":{result},\"rounds\":[{}],\"slot\":{}}}",
            job.rounds.join(","),
            quote(&job.slot.to_string())?,
        );
    }
    out.push(']');
    Ok(out)
}

/// The records of one channel for `seat`: at each `|request|` line the entries of the opposing actives.
///
/// # Errors
/// See [`AssumedError`]; a line the public reader refuses is an error here, the references' fallback.
pub fn records(
    seat: &str,
    lines: &[String],
    public: &OwnedPublicData,
    proto_names: &[String],
    tables: &AssumedTables,
    cache: &mut LegalityCache,
    source: &mut dyn Source,
    oracle: &mut dyn Oracle,
) -> Result<Vec<Record>, AssumedError> {
    let player = match seat {
        "p1" => 0,
        "p2" => 1,
        _ => return Err(AssumedError::Reader("unsupported player".to_owned())),
    };
    // The reader is large (fixed capacities): it lives in one frame of its own, created in place as the public driver does, never
    // moved through closures or a `Result` adapter, which would put several copies on the stack.
    public.with(|pd| {
        tables.with(|data| {
            channel(
                seat,
                player,
                lines,
                pd,
                data,
                proto_names,
                cache,
                source,
                oracle,
            )
        })
    })
}

#[inline(never)]
fn channel(
    seat: &str,
    player: usize,
    lines: &[String],
    pd: &PublicData<'_>,
    data: &Data<'_>,
    proto_names: &[String],
    cache: &mut LegalityCache,
    source: &mut dyn Source,
    oracle: &mut dyn Oracle,
) -> Result<Vec<Record>, AssumedError> {
    let Ok(mut reader) = PublicReader::new(player, pd) else {
        return Err(AssumedError::Reader("unsupported player".to_owned()));
    };
    let mut out = Vec::new();
    for (index, line) in lines.iter().enumerate() {
        if let Some(why) = refused_before_reading(line, proto_names) {
            return Err(AssumedError::Reader(why.to_owned()));
        }
        let fed = if Line::new(line).kind() == Some("request") {
            let body = Line::new(line).rest().unwrap_or("");
            with_request(seat, body, |input| reader.feed(line, Some(&input)))
                .map_err(|_| AssumedError::Reader(SHAPE_MESSAGE.to_owned()))?
        } else {
            reader.feed(line, None)
        };
        if let Err(CoreError::Overflow(field)) = fed {
            return Err(AssumedError::Reader(format!(
                "capacity {} at line {index}",
                field.name()
            )));
        }
        if !line.starts_with("|request|") {
            continue;
        }
        let mut actives = Vec::new();
        for (n, letter) in ('a'..='c').enumerate().take(POSITIONS) {
            if let Some(mon) = reader.opponent_active(n).filter(|m| !m.fainted) {
                actives.push((letter, mon));
            }
        }
        let value = entries(data, &actives, index, cache, source, oracle)?;
        out.push(Record {
            index,
            jcs: format!("{{\"index\":{index},\"value\":{value}}}"),
        });
    }
    Ok(out)
}
