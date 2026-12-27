//! The damage feature rows of the policy seats in play: one [`FeatureServing`] per run, one [`SeatFeatures`] per game and seat.
//!
//! The rows are those of `areneon_observe::rows_driver`, held equal to the TypeScript builder; this module gives that builder what it
//! needs in a run: the exported tables (once per process), the routed probe ([`RowProbe`]), the engine's validator behind the run's
//! shared legality source, and what a seat keeps between its decisions.
//!
//! * **Player perspective only.** The inputs are the seat's own channel, its own team and the candidates of its own request.
//! * **An error is of the game, never of the run.** [`FeatureError`] says that this game can't have its rows here: the caller sends
//!   the game to Showdown. No row is ever guessed or left out.
//! * The opposing sets are the assumed ones, but for `probe-damage-sheet/1` in an open-sheet game: there they are the opponent's sheet,
//!   read from the seat's own channel.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use areneon_observe::cache::{LegalityCache, Limits, Source, Verdict};
use areneon_observe::rows_driver::{
    AssumedSets, Built, Exporter, Game, Kept, ReaderTables, RowsEnv, SET_1, SET_4, SET_SHEET,
    SeatRows, Sets,
};
use areneon_observe::sheet_sets::SheetSets;
use areneon_observe_core::assumed::Data;
use serde_json::{Value, json};

use crate::damage_seat::{SharedSource, SharedTransport};
use crate::native_port::{Admission, RouteCounts};
use crate::observed::on_big_stack;
use crate::row_probe::{NativePool, RowProbe, add_counts};

/// Why a request has no feature rows here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FeatureError {
    /// The builder refuses the request, as the reference does: the code of its refusal. The seat forfeits the game.
    Refused(&'static str),
    /// A table, a service or the reader could not serve the request (a rule, never a value of the game).
    Failed(String),
}

impl fmt::Display for FeatureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused(why) => write!(f, "features: the request is refused: {why}"),
            Self::Failed(why) => write!(f, "features: {why}"),
        }
    }
}

impl std::error::Error for FeatureError {}

/// The exported tables as the builder reads them, for the life of the process.
struct Tables {
    env: RowsEnv,
    /// The readers' tables of the sets that take each Pokemon as it is on the field now, and of the others.
    corrected: ReaderTables<'static>,
    plain: ReaderTables<'static>,
    assumed: &'static Data<'static>,
}

static TABLES: OnceLock<Tables> = OnceLock::new();

/// The tables of this process, read under `root` on the first call (a process has one repository).
fn tables(root: &Path) -> Result<&'static Tables, FeatureError> {
    if let Some(tables) = TABLES.get() {
        return Ok(tables);
    }
    let env = RowsEnv::load(root).map_err(|e| FeatureError::Failed(e.to_string()))?;
    let assumed = env.tables.leaked();
    Ok(TABLES.get_or_init(|| Tables {
        corrected: env.leaked_readers(Sets::Four),
        plain: env.leaked_readers(Sets::One),
        env,
        assumed,
    }))
}

/// Who answers a run's probe queries.
pub struct RowServices {
    /// The native layers.
    pub native: Arc<NativePool>,
    /// The ledger in force for the damage features.
    pub admission: Arc<dyn Admission + Send + Sync>,
    /// The pinned probe's service with whole replies.
    pub pinned: SharedTransport,
    /// The engine's validator.
    pub legality: SharedSource,
}

/// What the feature rows of a run share.
pub struct FeatureServing {
    tables: &'static Tables,
    services: RowServices,
    /// The feature set served, and what the builder makes for it.
    set: String,
    sets: Sets,
    /// `feature_set_hash` by feature set id: the set to build, with the hash the run's configuration states.
    hashes: BTreeMap<String, String>,
    counts: Mutex<RouteCounts>,
}

impl FeatureServing {
    /// The serving of the run's `feature_set` with its `feature_set_hash`.
    ///
    /// # Errors
    /// No builder here makes the set, or the exported tables cannot be read under `root`.
    pub fn new(
        root: &Path,
        feature_set: &str,
        feature_set_hash: String,
        services: RowServices,
    ) -> Result<Self, FeatureError> {
        let sets = match feature_set {
            SET_1 => Sets::One,
            SET_4 => Sets::Four,
            SET_SHEET => Sets::Sheet,
            _ => {
                return Err(FeatureError::Failed(
                    "no native builder makes this feature set".to_owned(),
                ));
            }
        };
        Ok(Self {
            tables: tables(root)?,
            services,
            set: feature_set.to_owned(),
            sets,
            hashes: BTreeMap::from([(feature_set.to_owned(), feature_set_hash)]),
            counts: Mutex::new(RouteCounts::default()),
        })
    }

    /// Who answered the run's queries so far.
    #[must_use]
    pub fn counts(&self) -> RouteCounts {
        self.counts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The set's object for a request without a move to feature.
    fn no_rows(&self) -> Value {
        json!({
            "feature_set": self.set,
            "feature_set_hash": self.hashes.get(&self.set),
            "rows": [],
        })
    }

    /// The feature set served and its hash, as the encoder's option must name them.
    #[must_use]
    pub fn names(&self) -> (&str, Option<&str>) {
        (&self.set, self.hashes.get(&self.set).map(String::as_str))
    }

    /// Whether the set reads the state on the field, so its seats count their rows ([`SeatFeatures::state_rows`]).
    #[must_use]
    pub const fn counts_state(&self) -> bool {
        self.sets.corrected()
    }

    fn cache(&self) -> Result<LegalityCache, FeatureError> {
        let tables = &self.tables.env.tables;
        LegalityCache::in_memory(&tables.format_id, &tables.commit, Limits::default())
            .map_err(|e| FeatureError::Failed(e.to_string()))
    }
}

/// The own sets' exports: the canonical paste the engine's validator gives with its verdict.
struct Pastes<'s> {
    cache: &'s mut LegalityCache,
    source: &'s mut dyn Source,
}

impl Exporter for Pastes<'_> {
    fn paste(&mut self, set: &Value) -> Result<String, String> {
        let outcome = self
            .cache
            .resolve_batch(std::slice::from_ref(set), &mut *self.source)
            .map_err(|e| e.to_string())?
            .into_iter()
            .next()
            .ok_or("the validator gave no outcome for a set")?;
        match (outcome.verdict, outcome.paste) {
            (Verdict::Legal, Some(paste)) => Ok(paste),
            _ => Err("an own set has no canonical paste".to_owned()),
        }
    }
}

/// One seat's rows through a game.
pub struct SeatFeatures {
    rows: SeatRows<'static>,
    kept: Kept,
    /// The last request built, by its line, and its features: a wave may encode a row a second time.
    built: Option<(usize, Value)>,
    /// The opposing sets' outcomes, and the own sets' pastes.
    assumed: LegalityCache,
    own: LegalityCache,
}

impl SeatFeatures {
    /// The rows of `seat` (`p1` or `p2`) at the start of a game.
    ///
    /// # Errors
    /// The seat is not one the reader takes.
    pub fn open(serving: &FeatureServing, seat: &str) -> Result<Self, FeatureError> {
        // the public reader is a large value before it is boxed, and a worker of the loop has a small stack
        let tables = if serving.sets.corrected() {
            serving.tables.corrected
        } else {
            serving.tables.plain
        };
        let rows = on_big_stack(|| SeatRows::new(seat, tables))
            .map_err(FeatureError::Failed)?
            .map_err(|e| FeatureError::Failed(e.to_string()))?;
        Ok(Self {
            rows,
            kept: Kept::default(),
            built: None,
            assumed: serving.cache()?,
            own: serving.cache()?,
        })
    }

    /// The rows the seat was given so far under a set of the state on the field, and how many of them have no number, by cause: a game's
    /// `feature_state`. Nothing is counted under another set.
    #[must_use]
    pub fn state_rows(&self) -> (usize, &BTreeMap<&'static str, usize>) {
        (self.kept.state_rows, &self.kept.unpriced)
    }

    /// The features of the request `lines` (the seat's whole channel so far) end in. A request that does not ask for a move has
    /// an object without rows, as in the reference. `candidates` are the request's choices in the engine's order, the pending ones too.
    ///
    /// # Errors
    /// [`FeatureError`]: this game has no rows here, now or later.
    pub fn next(
        &mut self,
        serving: &FeatureServing,
        lines: &[String],
        team: &[Value],
        candidates: Vec<String>,
    ) -> Result<Value, FeatureError> {
        let last = lines
            .len()
            .checked_sub(1)
            .ok_or_else(|| FeatureError::Failed("the channel is empty".to_owned()))?;
        if let Some((_, features)) = self.built.as_ref().filter(|(at, _)| *at == last) {
            return Ok(features.clone());
        }
        let features = self.build(serving, last, lines, team, candidates)?;
        self.built = Some((last, features.clone()));
        Ok(features)
    }

    fn build(
        &mut self,
        serving: &FeatureServing,
        last: usize,
        lines: &[String],
        team: &[Value],
        candidates: Vec<String>,
    ) -> Result<Value, FeatureError> {
        let services = &serving.services;
        let (mut foes, mut own) = (services.legality.clone(), services.legality.clone());
        let mut probe = RowProbe::new(
            Arc::clone(&services.native),
            Arc::clone(&services.admission),
            services.pinned.clone(),
        );
        let built = self.rows.next_request(
            &mut Game {
                env: &serving.tables.env,
                sets: serving.sets,
                foe_sets: &mut SheetSets {
                    assumed: AssumedSets {
                        data: serving.tables.assumed,
                        cache: &mut self.assumed,
                        source: &mut foes,
                    },
                    env: &serving.tables.env,
                },
                probe: &mut probe,
                exporter: &mut Pastes {
                    cache: &mut self.own,
                    source: &mut own,
                },
                hashes: &serving.hashes,
                candidates: &BTreeMap::from([(last, candidates)]),
                kept: &mut self.kept,
            },
            lines,
            team,
        );
        add_counts(
            &mut serving
                .counts
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
            probe.counts(),
        );
        let Some(Built { index, features }) =
            built.map_err(|e| FeatureError::Failed(e.to_string()))?
        else {
            return Ok(serving.no_rows());
        };
        // a move request the caller did not ask about would shift every later row onto another request
        if index != last {
            return Err(FeatureError::Failed(
                "a move request was passed over".to_owned(),
            ));
        }
        match features {
            Ok(mut sets) => Ok(sets[serving.set.as_str()].take()),
            Err(refusal) => Err(refusal.build_code().map_or_else(
                || FeatureError::Failed(refusal.message),
                FeatureError::Refused,
            )),
        }
    }
}
