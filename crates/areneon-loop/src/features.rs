//! The damage feature rows of the policy seats in play: one [`FeatureServing`] per run, one [`SeatFeatures`] per game and seat.
//!
//! The rows are those of `areneon_observe::rows_driver`, held equal to the TypeScript builder; this module gives that builder what it
//! needs in a run: the exported tables (once per process), the routed probe ([`RowProbe`]), the engine's validator behind the run's
//! shared legality source, and what a seat keeps between its decisions.
//!
//! * **Player perspective only.** The inputs are the seat's own channel, its own team and the candidates of its own request.
//! * **An error is of the game, never of the run.** [`FeatureError`] says that this game can't have its rows here: the caller sends
//!   the game to Showdown. No row is ever guessed or left out.
//! * The opposing sets are the assumed ones, in every game. Another source is another feature set.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use areneon_observe::cache::{LegalityCache, Limits, Source, Verdict};
use areneon_observe::rows_driver::{
    AssumedSets, Built, Exporter, Game, Kept, RowsEnv, SET_1, SeatRows, Sets,
};
use areneon_observe_core::assumed::Data;
use areneon_observe_core::public::PublicData;
use serde_json::Value;

use crate::damage_seat::{SharedSource, SharedTransport};
use crate::native_port::{Admission, RouteCounts};
use crate::observed::on_big_stack;
use crate::row_probe::{NativePool, RowProbe, add_counts};

/// Why a request has no feature rows here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FeatureError {
    /// The builder refuses the request, as the reference does (its words). In the reference the seat forfeits.
    Refused(String),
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
    public: &'static PublicData<'static>,
    assumed: &'static Data<'static>,
}

static TABLES: OnceLock<Tables> = OnceLock::new();

/// The tables of this process, read under `root` on the first call (a process has one repository).
fn tables(root: &Path) -> Result<&'static Tables, FeatureError> {
    if let Some(tables) = TABLES.get() {
        return Ok(tables);
    }
    let env = RowsEnv::load(root).map_err(|e| FeatureError::Failed(e.to_string()))?;
    let (public, assumed) = (env.public.leaked(), env.tables.leaked());
    Ok(TABLES.get_or_init(|| Tables {
        env,
        public,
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
        let public = serving.tables.public;
        let rows = on_big_stack(|| SeatRows::new(seat, public))
            .map_err(FeatureError::Failed)?
            .map_err(|e| FeatureError::Failed(e.to_string()))?;
        Ok(Self {
            rows,
            kept: Kept::default(),
            assumed: serving.cache()?,
            own: serving.cache()?,
        })
    }

    /// The features of the request `lines` (the seat's whole channel so far) end in, `None` when that request does not ask for a
    /// move. `candidates` are the request's choices in the engine's order, the pending ones too.
    ///
    /// # Errors
    /// [`FeatureError`]: this game has no rows here, now or later.
    pub fn next(
        &mut self,
        serving: &FeatureServing,
        lines: &[String],
        team: &[Value],
        candidates: Vec<String>,
    ) -> Result<Option<Value>, FeatureError> {
        let last = lines
            .len()
            .checked_sub(1)
            .ok_or_else(|| FeatureError::Failed("the channel is empty".to_owned()))?;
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
                foe_sets: &mut AssumedSets {
                    data: serving.tables.assumed,
                    cache: &mut self.assumed,
                    source: &mut foes,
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
            return Ok(None);
        };
        // a move request the caller did not ask about would shift every later row onto another request
        if index != last {
            return Err(FeatureError::Failed(
                "a move request was passed over".to_owned(),
            ));
        }
        match features {
            Ok(mut sets) => Ok(Some(sets[serving.set.as_str()].take())),
            Err(refusal) => Err(FeatureError::Refused(refusal.message)),
        }
    }
}
