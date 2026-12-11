//! The native feature rows `probe-damage/1` and `/2` as query rounds (ADR-033 step A5a, #1598): the interface the row gate
//! (`tests/damage_rows.rs`) holds to the TypeScript builders. Not built yet: `records` refuses every channel, so the gate is red.

use std::collections::{BTreeMap, HashMap};

use areneon_observe_core::assumed::Data;
use serde_json::Value;

use crate::assumed_driver::AssumedTables;
use crate::cache::{LegalityCache, Source};
use crate::history_driver::Record;

/// The tables the builders read.
#[derive(Debug, Clone)]
pub struct RowsEnv {
    pub tables: AssumedTables,
}

/// Why a channel has no rows.
#[derive(Debug, PartialEq, Eq)]
pub struct RowsError(pub String);

impl std::fmt::Display for RowsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "rows: {}", self.0)
    }
}

impl RowsEnv {
    /// # Errors
    /// Not built yet.
    pub fn load(root: &std::path::Path) -> Result<Self, RowsError> {
        Ok(Self {
            tables: AssumedTables::load(root).map_err(|e| RowsError(e.to_string()))?,
        })
    }
}

/// One mechanics query and its identity.
#[derive(Clone, Debug)]
pub struct Query {
    pub hash: String,
    pub value: Value,
}

/// What the probe answered.
#[derive(Clone, Debug)]
pub enum Reply {
    Result(Value),
    Refused { message: String },
}

/// The mechanics probe behind the builders.
pub trait Probe {
    /// # Errors
    /// The probe cannot answer.
    fn answer(&mut self, queries: &[Query]) -> Result<Vec<Reply>, String>;
}

/// The engine's PokePaste export of one own set.
pub trait Exporter {
    /// # Errors
    /// The exporter cannot answer.
    fn paste(&mut self, set: &Value) -> Result<String, String>;
}

/// Everything one game's builds share.
pub struct Game<'g> {
    pub env: &'g RowsEnv,
    pub data: &'g Data<'g>,
    pub cache: &'g mut LegalityCache,
    pub source: &'g mut dyn Source,
    pub probe: &'g mut dyn Probe,
    pub exporter: &'g mut dyn Exporter,
    pub hashes: &'g BTreeMap<String, String>,
    pub candidates: &'g BTreeMap<usize, Vec<String>>,
    pub memo: HashMap<String, Reply>,
    pub pastes: HashMap<String, String>,
    pub rounds: usize,
    pub asked: usize,
}

/// # Errors
/// Always: not built yet.
pub fn records(
    _game: &mut Game<'_>,
    _seat: &str,
    _lines: &[String],
    _team: &[Value],
) -> Result<Vec<Record>, RowsError> {
    Err(RowsError("not built yet".to_owned()))
}
