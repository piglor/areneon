//! The native encoder (ADR-033 section 4, step A3): a port of the option-less `Encoder` (`ml/areneon_ml/model/
//! encoder.py`). The reduced state of one player's own channel, the player's last request and the candidate list go
//! in; the tensors of `EncodedQuery` come out, written into buffers the caller owns (the pinned rows of ADR-032), with
//! no allocation and no panic path. Every failure is a typed [`Fail`] that carries the reference's class and message.
//!
//! **Bit equality.** Every float of the reference is a Python float (an IEEE binary64) written into a `float32`
//! tensor, which rounds to nearest even. Each value here is computed as the same binary64 operation on the same
//! operands in the same order and then cast with `as f32`, which is that rounding. The only sums are the bucket
//! counts of volatiles and conditions, small integers that add exactly in either width. A value that is not finite
//! is a refusal ([`NOT_FINITE`]).
//!
//! **Options (steps A3b to A3d).** [`Config`] carries the encoder [`Options`] and [`Layout`] derives the width of each
//! column table from them. The columns of `candidate_matchup`, `candidate_target`, `recent_history` and
//! `history_facts` are written here, and those of `opponent_sheet` ([`sheet`]) and the `candidate_features` rows; the
//! other options' (`exact_volatiles`) are not yet:
//! an option set that needs them is refused when the encoder is built ([`BadConfig`], [`Options::refusal`]). The
//! value-only encoding ([`Input::value_only`], ADR-026 erratum E2 decision 7) is here.
//!
//! `candidate_matchup` reads the type chart, the species' types and the moves' types and categories from the engine
//! data as a [`Chart`] (hashed with the engine-data table, never a constant of this crate). The bucket sums of
//! `recent_history`'s condition turns are binary64 sums in the reference's name order, rounded once.
//!
//! `history_facts` reads the history facts of the reducer's [`HistoryReader`] (`Input::history`) as values
//! ([`Facts`]): the stall counter's maximum and the pending slot conditions' ids come from the reviewed history data
//! of the [`Vocab`] (never a constant), and the slot columns are in the reference's sorted-id order (ids are ASCII,
//! checked when the encoder is built, so the byte order is the reference's). A reader that refused a line leaves
//! every fact unknown.

#![allow(
    clippy::too_many_lines,
    clippy::result_large_err,
    clippy::large_enum_variant,
    clippy::needless_pass_by_value,
    clippy::similar_names,
    clippy::struct_excessive_bools,
    clippy::type_complexity
)]

pub mod choice;
pub mod features;
pub mod options;
mod probe;
pub mod sha256;
pub mod sheet;

use core::cmp::Ordering;
use core::fmt;

use crate::error::Field;
use crate::fixed::FixedVec;
use crate::history::{ActiveFact, Facts, HistoryData, HistoryReader, LastItem, RosterFact};
use crate::reducer::Vocab;
use crate::reducer::state::{Mon, Side, State};
use crate::reducer::text::{Id, Msg, Repr};

use choice::{Parsed, Slot};
use features::Features;
pub use options::{FeatureSet, FeatureSetId, Options};
use probe::Probe;
use sheet::{SHEET_CAT, SHEET_NUM, Sheet, SheetColumns};

/// The reserved vocabulary indices (`gamedata.py`): none, unknown, then the engine's ids.
pub const NONE: i64 = 0;
pub const UNKNOWN: i64 = 1;
pub const RESERVED: i64 = 2;
/// Active slots a candidate describes.
pub const SLOTS: usize = choice::SLOTS;
/// The widest config a [`Config`] takes (`EncoderConfig.__post_init__`).
pub const MAX_BUCKETS: usize = 4096;
pub const MAX_MOVES: usize = 16;
pub const MAX_TEAM: usize = 16;
/// Rows of `mon_*`: both rosters at their capacity.
pub const MAX_ROWS: usize = 2 * crate::capacity::ROSTER;
/// Candidates one query may carry, Pokemon and active entries one request may list, moves one active may list. The
/// reference bounds none of them; the Python wrapper refuses past each identically (`CapacityOverflow`).
pub const MAX_CANDIDATES: usize = 1024;
pub const MAX_REQUEST_POKEMON: usize = 16;
pub const MAX_REQUEST_ACTIVES: usize = 4;
pub const MAX_REQUEST_MOVES: usize = 16;
/// The request kinds the encoder reads, in the order of its `request` category (`REQUEST_KINDS`).
pub const REQUEST_KINDS: [&str; 3] = ["preview", "move", "forceSwitch"];
/// The genders after `None` (`GENDERS`).
pub const GENDERS: [&str; 3] = ["M", "F", "N"];
/// The category of a target location (`TARGET_OFFSET`).
pub const TARGET_OFFSET: i64 = 10;
pub const TARGET_CODES: usize = 20;
/// The widest game type the reducer reads (`MAX_SLOT_LETTERS`).
pub const MAX_SLOT_LETTERS: usize = 3;
/// Columns of a Pokemon token before its moves, and numbers before its move PPs, without options.
pub const MON_CAT_BASE: usize = 9;
pub const MON_NUM_BASE: usize = 27;
/// Columns of a field token's categories, of a candidate slot's categories and tokens, without options.
pub const FIELD_CAT: usize = 3;
pub const CAND_CAT: usize = 5;
pub const CAND_TOK: usize = 2;
/// Types a position shows to `candidate_matchup` (`MATCHUP_TYPES`): a Pokemon has at most two.
pub const MATCHUP_TYPES: usize = 2;
/// The `candidate_matchup` columns of a move slot: per place (the opposing slots, then the ally) the move's chart cell
/// for each shown type, and the same-type flag.
pub const MATCHUP_COLUMNS: usize = MATCHUP_TYPES * (SLOTS + 1) + 1;
/// The `same_type` categories: none, unknown, then these two (`SAME_TYPE_NOT`, `SAME_TYPE_YES`).
pub const SAME_TYPE_NOT: i64 = RESERVED;
pub const SAME_TYPE_YES: i64 = RESERVED + 1;
/// The `recent_history` numbers of a Pokemon token: ten, then one flag per side and position letter.
pub const RECENT_MON_NUM: usize = 10 + 2 * MAX_SLOT_LETTERS;
/// The divisors of `recent_history` that are not config fields (`PERCENT_SCALE`, `ACTION_ORDER_SCALE`,
/// `STREAK_SCALE`).
pub const PERCENT_SCALE: f64 = 100.0;
pub const ACTION_ORDER_SCALE: f64 = 8.0;
pub const STREAK_SCALE: f64 = 4.0;
/// The sides a `recent_history` target names (`SIDES`).
pub const SIDES: [&str; 2] = ["own", "opponent"];
/// The `history_state` category of a position or roster entry the facts settle (`KNOWN` of `history.py`).
pub const KNOWN: i64 = RESERVED;
/// The `history_facts` columns of a Pokemon token: three categories, and `HISTORY_MON_NUM` numbers besides one flag
/// per move (`max_moves`).
pub const HISTORY_MON_CAT: usize = 3;
pub const HISTORY_MON_NUM: usize = 20;
/// The `history_facts` categories of the field token.
pub const HISTORY_FIELD_CAT: usize = 2;
/// The divisor of hits taken and volatiles held (`COUNT_SCALE`).
pub const COUNT_SCALE: f64 = 8.0;
/// The stat names of the `stats` object, in the order of `stat_*` (`STAT_NAMES`).
pub const STAT_NAMES: [&str; 5] = ["atk", "def", "spa", "spd", "spe"];

/// The categories a feature set adds to a candidate slot: the row kind per foe location (`probe-damage/1`), with the
/// four arrays (`/2`) the own priority kind and the Mega variant's speed relation per foe location, with the outcomes
/// (`probe-outcome/1`) the outcome columns.
#[must_use]
pub fn probe_cand_cat(arrays: bool, outcomes: bool) -> usize {
    SLOTS + usize::from(arrays) * (1 + SLOTS) + usize::from(outcomes) * features::OUTCOME_CATS
}

/// The numbers a feature set gives a candidate slot: the five damage numbers per foe location, with the arrays the
/// own priority, with the outcomes the outcome numbers.
#[must_use]
pub fn probe_cand_num(arrays: bool, outcomes: bool) -> usize {
    features::NUMBERS * SLOTS + usize::from(arrays) + usize::from(outcomes) * features::OUTCOME_NUMS
}

/// The categories of a threat row: its move and its kind and its foe move's priority kind.
pub const THREAT_CAT: usize = 3;
/// The categories of a foe priority row: its move and its kind.
pub const FOE_CAT: usize = 2;
/// The numbers of a foe priority row.
pub const FOE_NUM: usize = 1;

/// The reference's exception classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Encoding,
    UnsupportedCandidate,
    GameData,
}

impl Class {
    /// The Python class name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Class::Encoding => "EncodingError",
            Class::UnsupportedCandidate => "UnsupportedCandidate",
            Class::GameData => "GameDataError",
        }
    }
}

/// Why a query was not encoded.
#[derive(Clone, Copy, Debug)]
pub enum Fail {
    /// The reference's own refusal: its class and message.
    Refuse(Class, Msg),
    /// A fixed capacity the reference does not have was exceeded (a fallback, never a truncation).
    Cap(Field),
    /// A query the reference cannot take either (an exception that is no refusal of its own).
    Crash,
}

pub type Res<T = ()> = Result<T, Fail>;

/// The message of [`Fail::Crash`].
pub const CRASH: &str = "encoder: a query the reference cannot take";
/// The message of a tensor value that is not finite.
pub const NOT_FINITE: &str = "a feature value is not finite";

/// The moves the player knows of a Pokemon: all of its own, those an opponent's has shown.
fn shown_moves(mon: &Mon) -> &[Id] {
    match &mon.moves_own {
        Some(list) if mon.own => list.as_slice(),
        _ => mon.moves_revealed.as_slice(),
    }
}

fn refuse<T>(class: Class, args: fmt::Arguments<'_>) -> Res<T> {
    let mut message = Msg::new();
    if fmt::write(&mut message, args).is_err() {
        return Err(Fail::Cap(Field::Text));
    }
    Err(Fail::Refuse(class, message))
}

/// A configuration the encoder cannot take (`EncoderConfig.__post_init__`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadConfig(pub &'static str);

/// `EncoderConfig`: feature widths and scales, and the options.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub volatile_buckets: usize,
    pub condition_buckets: usize,
    pub max_moves: usize,
    pub max_team: usize,
    pub max_picks: usize,
    pub stat_scale: f64,
    pub turn_scale: f64,
    pub options: Options,
    /// The pending slot conditions of the history data (`history_facts` has two columns per side, position and
    /// condition); the driver reads it from the data, the encoder checks it against the [`Vocab`].
    pub history_slots: Option<usize>,
}

fn within(value: usize, limit: usize) -> bool {
    (1..=limit).contains(&value)
}

fn positive(value: f64) -> bool {
    matches!(value.partial_cmp(&0.0), Some(Ordering::Greater))
}

impl Config {
    /// A configuration within the reference's limits.
    ///
    /// # Errors
    /// [`BadConfig`] naming the field.
    pub fn new(
        volatile_buckets: usize,
        condition_buckets: usize,
        max_moves: usize,
        max_team: usize,
        max_picks: usize,
        stat_scale: f64,
        turn_scale: f64,
    ) -> Result<Self, BadConfig> {
        if !within(volatile_buckets, MAX_BUCKETS) {
            return Err(BadConfig("volatile_buckets"));
        }
        if !within(condition_buckets, MAX_BUCKETS) {
            return Err(BadConfig("condition_buckets"));
        }
        if !within(max_moves, MAX_MOVES) {
            return Err(BadConfig("max_moves"));
        }
        if !within(max_team, MAX_TEAM) {
            return Err(BadConfig("max_team"));
        }
        if !within(max_picks, MAX_TEAM) {
            return Err(BadConfig("max_picks"));
        }
        if !positive(stat_scale) || !positive(turn_scale) {
            return Err(BadConfig("scales"));
        }
        if max_picks > max_team {
            return Err(BadConfig("max_picks"));
        }
        Ok(Config {
            volatile_buckets,
            condition_buckets,
            max_moves,
            max_team,
            max_picks,
            stat_scale,
            turn_scale,
            options: Options::default(),
            history_slots: None,
        })
    }

    /// This configuration with the number of pending slot conditions of the history data.
    #[must_use]
    pub fn with_history_slots(self, slots: usize) -> Self {
        Config {
            history_slots: Some(slots),
            ..self
        }
    }

    /// This configuration with `options`.
    ///
    /// # Errors
    /// [`BadConfig`] with the reason when the native encoder does not take the option set ([`Options::refusal`]).
    pub fn with_options(self, options: Options) -> Result<Self, BadConfig> {
        match options.refusal() {
            Some(why) => Err(BadConfig(why)),
            None => Ok(Config { options, ..self }),
        }
    }
}

/// The engine data `candidate_matchup` reads (`GameData.type_chart`, `species_types`, `move_type`, `move_status`), as
/// the std driver built it from the hashed engine-data export. Every list is aligned with the sorted id list of the
/// [`Vocab`] it belongs to (species and moves), so an index here is the vocabulary index less [`RESERVED`].
#[derive(Clone, Copy, Debug)]
pub struct Chart<'a> {
    /// `damage_taken[defender][attacker]`: the code of a defending type position against an attacking one.
    pub damage_taken: &'a [&'a [i64]],
    /// Per species, the positions of its types.
    pub species_types: &'a [&'a [usize]],
    /// Per move, the position of its type.
    pub move_type: &'a [usize],
    /// Per move, whether the export's category is Status.
    pub move_status: &'a [bool],
}

/// The width of each column table of an encoding (`Layout.of(config)` of the reference, as counts): the tables the
/// buffers and the shapes of [`Out`] follow. Every width comes from the [`Config`]: the bucket counts and
/// `max_moves` set the token tables, and an option adds its own columns to the table it writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub mon_cat: usize,
    pub mon_num: usize,
    pub field_cat: usize,
    pub field_num: usize,
    pub cand_cat: usize,
    pub cand_num: usize,
    pub cand_tok: usize,
    /// The rows of the threats (the sets with the four arrays only): their categories and numbers.
    pub thr_cat: usize,
    pub thr_num: usize,
    /// The rows of the foe priorities (the sets with the four arrays only).
    pub foe_cat: usize,
    pub foe_num: usize,
}

impl Layout {
    /// The layout of `config`.
    ///
    /// # Errors
    /// [`BadConfig`] when an option set needs columns this encoder does not write ([`Options::refusal`]).
    pub fn of(config: &Config) -> Result<Self, BadConfig> {
        if let Some(why) = config.options.refusal() {
            return Err(BadConfig(why));
        }
        let recent = config.options.recent_history;
        let history = config.options.history_facts;
        let slots = match (history, config.history_slots) {
            (true, None) => {
                return Err(BadConfig(
                    "history_facts needs the slot condition count of the history data",
                ));
            }
            (_, found) => found.unwrap_or(0),
        };
        let probe = config.options.candidate_features.is_some();
        let sheet = config.options.opponent_sheet.is_some();
        let set = config.options.candidate_features.map(|set| set.id);
        let arrays = set.is_some_and(FeatureSetId::reads_arrays);
        let outcomes = set.is_some_and(FeatureSetId::reads_outcomes);
        Ok(Layout {
            mon_cat: MON_CAT_BASE
                + config.max_moves
                + usize::from(recent)
                + if history { HISTORY_MON_CAT } else { 0 }
                + if sheet { SHEET_CAT } else { 0 }
                + if arrays { SLOTS } else { 0 },
            mon_num: MON_NUM_BASE
                + config.max_moves
                + config.volatile_buckets
                + if recent { RECENT_MON_NUM } else { 0 }
                + if history {
                    HISTORY_MON_NUM + config.max_moves
                } else {
                    0
                }
                + if sheet { SHEET_NUM } else { 0 },
            field_cat: FIELD_CAT + if history { HISTORY_FIELD_CAT } else { 0 },
            field_num: 2
                + 3 * config.condition_buckets
                + if recent {
                    2 + 3 * config.condition_buckets
                } else {
                    0
                }
                + if history {
                    2 + 2 * MAX_SLOT_LETTERS * slots
                } else {
                    0
                },
            cand_cat: CAND_CAT
                + if config.options.candidate_matchup {
                    MATCHUP_COLUMNS
                } else {
                    0
                }
                + if probe {
                    probe_cand_cat(arrays, outcomes)
                } else {
                    0
                },
            cand_num: if probe {
                probe_cand_num(arrays, outcomes)
            } else {
                0
            },
            cand_tok: CAND_TOK + usize::from(config.options.candidate_target),
            thr_cat: if arrays { THREAT_CAT } else { 0 },
            thr_num: if arrays { features::THREAT_NUMBERS } else { 0 },
            foe_cat: if arrays { FOE_CAT } else { 0 },
            foe_num: if arrays { FOE_NUM } else { 0 },
        })
    }
}

/// The buffers an encoding is written into (the tensors of `EncodedQuery`, flat and row major). Each must hold the
/// query's rows at the widths of the [`Layout`]: `mon_*` up to [`MAX_ROWS`] rows, `cand_*`, `team_tok` and
/// `pending` the candidates.
pub struct Out<'o> {
    pub mon_cat: &'o mut [i64],
    pub mon_num: &'o mut [f32],
    pub field_cat: &'o mut [i64],
    pub field_num: &'o mut [f32],
    pub cand_cat: &'o mut [i64],
    pub cand_tok: &'o mut [i64],
    pub team_tok: &'o mut [i64],
    pub pending: &'o mut [f32],
    /// `candidate_features` only: the numbers of the candidate slots, `[candidates, SLOTS, cand_num]`.
    pub cand_num: &'o mut [f32],
    /// `candidate_features` only: the threat rows: own token, foe token and Mega flag; categories; numbers.
    pub thr_idx: &'o mut [i64],
    pub thr_cat: &'o mut [i64],
    pub thr_num: &'o mut [f32],
    /// `candidate_features` only: the foe priority rows: foe token; categories; number.
    pub foe_idx: &'o mut [i64],
    pub foe_cat: &'o mut [i64],
    pub foe_num: &'o mut [f32],
}

/// The shape of an encoding: the rows and candidates written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    /// The observation kind is a Team Preview.
    pub preview: bool,
    /// Rows of `mon_*` that are the player's own, first.
    pub n_own: usize,
    /// Rows of `mon_*`.
    pub rows: usize,
    pub candidates: usize,
    /// Threat rows written (`candidate_features` only).
    pub threats: usize,
    /// Foe priority rows written (`candidate_features` only).
    pub foes: usize,
}

/// The parts of the player's last `|request|` the encoder reads, as the driver parsed them (the core has no JSON
/// parser): the `ident` of each `side.pokemon` entry and, per `active` entry, the id of each move.
#[derive(Clone, Copy, Debug)]
pub struct Request<'a> {
    pub idents: &'a [&'a str],
    pub moves: &'a [&'a [&'a str]],
    /// Per `active` entry, the `target` type of each move (`None` when it has none).
    pub targets: &'a [&'a [Option<&'a str>]],
}

/// One candidate (`candidates[i]`).
#[derive(Clone, Copy, Debug)]
pub struct Candidate<'a> {
    pub choice: &'a str,
    pub pending: bool,
}

/// One query as the reducer left it.
#[derive(Clone, Copy, Debug)]
pub struct Input<'a> {
    pub state: &'a State,
    /// Own side first, as the reducer holds them.
    pub sides: &'a [Side; 2],
    /// The last `|request|` fed, `None` before one.
    pub request: Option<&'a Request<'a>>,
    /// `observation["kind"]`.
    pub kind: &'a str,
    pub candidates: &'a [Candidate<'a>],
    /// The query carries a non-null `candidate_features`: an encoder without the option refuses it.
    pub features_sent: bool,
    /// The query's `candidate_features` as the driver read them (`None` when it carries none).
    pub features: Option<&'a Features<'a>>,
    /// The query carries a non-null `opponent_sheet`: an encoder without the option refuses it.
    pub sheet_sent: bool,
    /// The query's `opponent_sheet` as the driver read it (`None` when it carries none).
    pub sheet: Option<&'a Sheet<'a>>,
    /// `encode(query, value_only=True)`: the state alone, no candidates and no rows (a query that carries any is
    /// refused).
    pub value_only: bool,
    /// The reducer's history facts reader (`state.history`); `None` when the vocabulary has no history data.
    pub history: Option<&'a HistoryReader<'a>>,
}

/// A writer into a row of a flat buffer.
struct Cursor<'r, T> {
    row: &'r mut [T],
    at: usize,
}

impl<'r, T: Copy> Cursor<'r, T> {
    fn new(row: &'r mut [T]) -> Self {
        Cursor { row, at: 0 }
    }

    fn put(&mut self, value: T) -> Res {
        let slot = self.row.get_mut(self.at).ok_or(Fail::Crash)?;
        *slot = value;
        self.at += 1;
        Ok(())
    }
}

/// An integer as the reference's `float`.
#[allow(clippy::cast_precision_loss)] // the reference's int / float is the same binary64 conversion
fn flt(n: i64) -> f64 {
    n as f64
}

/// A binary64 stored in a `float32` tensor.
#[allow(clippy::cast_possible_truncation)] // rounds to nearest even, which is what the tensor does
fn single(x: f64) -> f32 {
    x as f32
}

fn bit(flag: bool) -> f32 {
    if flag { 1.0 } else { 0.0 }
}

/// Whether every value is finite.
#[must_use]
pub fn finite(values: &[f32]) -> bool {
    values.iter().all(|v| v.is_finite())
}

/// `lookup` of an id vocabulary: the index of `id` among `ids` (sorted), after the two reserved rows.
fn index_of(ids: &[&str], id: &str) -> Option<i64> {
    let at = ids.binary_search(&id).ok()?;
    i64::try_from(at).ok()?.checked_add(RESERVED)
}

fn lookup(kind: &str, ids: &[&str], id: &str) -> Res<i64> {
    match index_of(ids, id) {
        Some(found) => Ok(found),
        None => refuse(
            Class::GameData,
            format_args!("{} is not a {kind} of the engine data", Repr(id)),
        ),
    }
}

fn lookup_or_unknown(ids: &[&str], id: &str) -> i64 {
    index_of(ids, id).unwrap_or(UNKNOWN)
}

/// `re.sub(r"^p[1-4]: ", "", ident, count=1)`.
fn strip_side(ident: &str) -> &str {
    let mut chars = ident.chars();
    if chars.next() == Some('p')
        && matches!(chars.next(), Some('1'..='4'))
        && ident.get(2..4) == Some(": ")
    {
        return ident.get(4..).unwrap_or(ident);
    }
    ident
}

/// The history facts as `history_facts` reads them (`HistoryView`).
#[derive(Clone, Copy, Debug)]
enum Hist<'r> {
    /// The option is not set.
    Off,
    /// The tracker refused a line: every fact is unknown.
    Refused,
    Held(Facts<'r, 'r>),
}

/// The columns of one candidate: its categories, token columns and numbers, every slot.
struct Cols<'c> {
    cat: &'c mut [i64],
    tok: &'c mut [i64],
    num: &'c mut [f32],
}

/// The move part of a candidate slot: what the rows of `candidate_features` are looked up by.
#[derive(Clone, Copy, Debug)]
struct MovePart {
    slot: usize,
    /// The move's position in the request, 1-based.
    index: i64,
    target: Option<i8>,
    mega: bool,
    /// The move's vocabulary index.
    chosen: i64,
}

/// What a candidate refers to in the player's last request.
struct Asked {
    /// The token of `side.pokemon[i]`.
    order: FixedVec<usize, MAX_REQUEST_POKEMON>,
    /// Per active slot, the engine move indices.
    moves: FixedVec<FixedVec<i64, MAX_REQUEST_MOVES>, MAX_REQUEST_ACTIVES>,
    /// Per active slot, whether each move's target type hits every foe or a random one.
    spread: FixedVec<FixedVec<bool, MAX_REQUEST_MOVES>, MAX_REQUEST_ACTIVES>,
}

/// The encoder: the vocabularies, the configuration and the id buckets.
#[derive(Clone, Copy, Debug)]
pub struct Encoder<'a> {
    vocab: &'a Vocab<'a>,
    config: Config,
    layout: Layout,
    /// `move_base_pp`, aligned with `vocab.moves`.
    base_pp: &'a [i64],
    /// `(id, first four bytes of its SHA-256)`, sorted by id, hashed once at load; an id outside it is hashed when read.
    buckets: &'a [(&'a str, u32)],
    /// The type chart and the types of the species and moves; read by `candidate_matchup` only.
    chart: Option<&'a Chart<'a>>,
}

impl<'a> Encoder<'a> {
    /// An encoder over `vocab`.
    ///
    /// # Errors
    /// [`BadConfig`] when `base_pp` is not aligned with the moves, the options are not taken ([`Layout::of`]), or
    /// `candidate_matchup` is set and `chart` is missing or not aligned with the species and moves.
    pub fn new(
        vocab: &'a Vocab<'a>,
        config: Config,
        base_pp: &'a [i64],
        buckets: &'a [(&'a str, u32)],
        chart: Option<&'a Chart<'a>>,
    ) -> Result<Self, BadConfig> {
        if base_pp.len() != vocab.moves.len() {
            return Err(BadConfig("move_base_pp"));
        }
        let layout = Layout::of(&config)?;
        if config.options.history_facts {
            let data = vocab.history.ok_or(BadConfig(
                "history_facts needs the history facts data of this pin",
            ))?;
            Self::history_checked(&config, data)?;
        }
        if config.options.candidate_matchup || config.options.candidate_features.is_some() {
            let aligned = chart.is_some_and(|c| {
                c.species_types.len() == vocab.species.len()
                    && c.move_type.len() == vocab.moves.len()
                    && c.move_status.len() == vocab.moves.len()
                    && c.damage_taken.len() == vocab.types.len()
            });
            if !aligned {
                return Err(BadConfig(
                    "the type chart is not aligned with the engine data",
                ));
            }
        }
        Ok(Encoder {
            vocab,
            config,
            layout,
            base_pp,
            buckets,
            chart,
        })
    }

    /// `history_facts` reads the history data's stall maximum and slot condition ids: the count the layout was built
    /// with must be the data's, the ids unique ASCII (so a byte sort is the reference's) and the maximum a divisor.
    fn history_checked(config: &Config, data: &HistoryData<'_>) -> Result<(), BadConfig> {
        let conditions = data.slot_conditions;
        if config.history_slots != Some(conditions.len()) {
            return Err(BadConfig(
                "the slot condition count is not the history data's",
            ));
        }
        if data.stall_counter.max < 1 {
            return Err(BadConfig("the stall counter's maximum is not positive"));
        }
        let plain = conditions.iter().enumerate().all(|(at, c)| {
            c.id.is_ascii() && !conditions.iter().take(at).any(|earlier| earlier.id == c.id)
        });
        if !plain {
            return Err(BadConfig("a slot condition id is not unique ASCII"));
        }
        Ok(())
    }

    /// The vocabularies the encoder reads.
    #[must_use]
    pub const fn vocab(&self) -> &'a Vocab<'a> {
        self.vocab
    }

    /// The configuration.
    #[must_use]
    pub const fn config(&self) -> &Config {
        &self.config
    }

    /// Whether the configuration has a place for every Pokemon and every shown move of `sides` (`max_team`, `max_moves`).
    /// A state it has none for is an unusual game, not a broken query, though the encoder refuses both in one class.
    #[must_use]
    pub fn holds(&self, sides: &[Side; 2]) -> bool {
        sides.iter().all(|side| {
            let team = side.roster.as_slice();
            team.iter().filter(|m| !m.phantom).count() <= self.config.max_team
                && team
                    .iter()
                    .all(|m| shown_moves(m).len() <= self.config.max_moves)
        })
    }

    /// The widths of the column tables.
    #[must_use]
    pub const fn layout(&self) -> &Layout {
        &self.layout
    }

    /// `bucket(text, buckets)`: the id's hash taken once at load, else hashed now.
    fn bucket(&self, name: &str, buckets: usize) -> Res<usize> {
        let hash = match self.buckets.binary_search_by(|(id, _)| (*id).cmp(name)) {
            Ok(at) => self.buckets.get(at).map(|entry| entry.1),
            Err(_) => sha256::first4(name),
        }
        .ok_or(Fail::Cap(Field::Id))?;
        let hash = usize::try_from(hash).map_err(|_| Fail::Crash)?;
        hash.checked_rem(buckets).ok_or(Fail::Crash)
    }

    /// `Encoder._encode_state` for the option-less configuration.
    ///
    /// # Errors
    /// The reference's refusal in its order, or a capacity.
    pub fn encode(&self, input: &Input<'_>, out: &mut Out<'_>) -> Res<Shape> {
        precheck(input)?;
        // `Layout.value_reads_candidates`: the sets with the four arrays put their rows on the tokens, so a value-only
        // query is refused; `probe-damage/1` has the rows on the candidates alone, which a value-only query lacks.
        if input.value_only
            && (self.config.options.opponent_sheet.is_some()
                || self
                    .config
                    .options
                    .candidate_features
                    .is_some_and(|set| set.id.reads_arrays()))
        {
            return refuse(
                Class::Encoding,
                format_args!(
                    "this encoder fills token or field columns from candidate_features or opponent_sheet, so a value-only query is not supported"
                ),
            );
        }
        if input.value_only
            && (!input.candidates.is_empty() || input.features_sent || input.sheet_sent)
        {
            return refuse(
                Class::Encoding,
                format_args!(
                    "a value-only query carries no candidates, candidate_features or opponent_sheet"
                ),
            );
        }
        let hist = Self::hist(&self.config, input)?;
        self.field(input, out, &hist)?;
        let state = input.state;
        let preview = state.request_kind == Some("preview");
        let wanted = if preview { "preview" } else { "battle" };
        if input.kind != wanted {
            return refuse(
                Class::Encoding,
                format_args!(
                    "a {} observation at a {} request",
                    input.kind,
                    state.request_kind.unwrap_or("")
                ),
            );
        }
        let own = input.sides.first().ok_or(Fail::Crash)?;
        let asked = self.request(own, input.request)?;
        // A value-only query reads no rows (`probe-damage/1`, the one set that takes it).
        let rows = if input.value_only {
            None
        } else {
            self.feature_rows(input)?
        };
        let sheet = self.sheet_columns(input)?;
        let candidates = input.candidates.len();
        let (cand_cat, cand_tok) = (self.layout.cand_cat, self.layout.cand_tok);
        if out.cand_cat.len() < candidates * SLOTS * cand_cat
            || out.cand_tok.len() < candidates * SLOTS * cand_tok
            || out.cand_num.len() < candidates * SLOTS * self.layout.cand_num
            || out.team_tok.len() < candidates * self.config.max_picks
            || out.pending.len() < candidates
        {
            return Err(Fail::Cap(Field::Buffer));
        }
        let mut probe = match rows {
            Some(features) => Some(self.probe(input, &asked, features, out)?),
            None => None,
        };
        for (i, candidate) in input.candidates.iter().enumerate() {
            self.candidate(candidate, &asked, wanted, i, input, out, probe.as_mut())?;
        }
        if probe.as_ref().is_some_and(|p| !p.all_used()) {
            return refuse(
                Class::Encoding,
                format_args!("the outcomes name a move part no candidate has"),
            );
        }
        self.assemble(
            input,
            out,
            (preview, candidates),
            (&hist, probe.as_ref(), sheet.as_ref()),
        )
    }

    /// The facts `history_facts` reads (`Encoder._history_view`).
    fn hist<'i>(config: &Config, input: &Input<'i>) -> Res<Hist<'i>> {
        if !config.options.history_facts {
            return Ok(Hist::Off);
        }
        let Some(reader) = input.history else {
            return refuse(
                Class::Encoding,
                format_args!("history_facts needs the history facts of the reduced state"),
            );
        };
        match reader.facts() {
            Err(field) => Err(Fail::Cap(field)),
            Ok(None) => Ok(Hist::Refused),
            Ok(Some(facts)) => Ok(Hist::Held(facts)),
        }
    }

    // ---- the field ----

    fn field(&self, input: &Input<'_>, out: &mut Out<'_>, hist: &Hist<'_>) -> Res {
        let state = input.state;
        let kind = state.request_kind;
        let Some(place) = kind.and_then(|k| REQUEST_KINDS.iter().position(|r| *r == k)) else {
            return match kind {
                None => refuse(
                    Class::Encoding,
                    format_args!("no decision to encode at a None request"),
                ),
                Some(other) => refuse(
                    Class::Encoding,
                    format_args!("no decision to encode at a {} request", Repr(other)),
                ),
            };
        };
        let weather = match state.weather.as_ref().filter(|w| !w.as_str().is_empty()) {
            Some(id) => lookup("weather", self.vocab.weathers, id.as_str())?,
            None => NONE,
        };
        let terrain = match state.terrain.as_ref().filter(|t| !t.as_str().is_empty()) {
            Some(id) => lookup("terrain", self.vocab.terrains, id.as_str())?,
            None => NONE,
        };
        let request = i64::try_from(place).map_err(|_| Fail::Crash)? + 1;
        let mut cat = Cursor::new(
            out.field_cat
                .get_mut(..self.layout.field_cat)
                .ok_or(Fail::Cap(Field::Buffer))?,
        );
        cat.put(weather)?;
        cat.put(terrain)?;
        cat.put(request)?;
        match hist {
            Hist::Off => {}
            Hist::Refused => {
                cat.put(UNKNOWN)?;
                cat.put(NONE)?;
            }
            Hist::Held(facts) => {
                cat.put(KNOWN)?;
                cat.put(match facts.field_last_move() {
                    None => NONE,
                    Some(id) => lookup_or_unknown(self.vocab.moves, id),
                })?;
            }
        }
        let width = self.layout.field_num;
        let row = out
            .field_num
            .get_mut(..width)
            .ok_or(Fail::Cap(Field::Buffer))?;
        row.fill(0.0);
        let buckets = self.config.condition_buckets;
        {
            let mut num = Cursor::new(&mut *row);
            num.put(single(flt(state.turn) / self.config.turn_scale))?;
            num.put(bit(state.started))?;
        }
        let own = input.sides.first().ok_or(Fail::Crash)?;
        let opponent = input.sides.get(1).ok_or(Fail::Crash)?;
        for id in state.field_conditions.as_slice() {
            self.add_condition(row, 2, buckets, id.as_str(), 1)?;
        }
        for (id, count) in own.conditions.as_slice() {
            self.add_condition(row, 2 + buckets, buckets, id.as_str(), *count)?;
        }
        for (id, count) in opponent.conditions.as_slice() {
            self.add_condition(row, 2 + 2 * buckets, buckets, id.as_str(), *count)?;
        }
        if self.config.options.recent_history {
            let after = row.get_mut(2 + 3 * buckets..).ok_or(Fail::Crash)?;
            self.recent_field(input, after)?;
        }
        if let Hist::Held(facts) = hist {
            let recent = if self.config.options.recent_history {
                2 + 3 * buckets
            } else {
                0
            };
            let after = row.get_mut(2 + 3 * buckets + recent..).ok_or(Fail::Crash)?;
            self.history_field(*facts, after)?;
        }
        Ok(())
    }

    /// The numbers of the field token (`HistoryView.field`): each side's faints over `max_team`, then per side,
    /// position and slot condition (in sorted id order) the turns remaining over `turn_scale`.
    fn history_field(&self, facts: Facts<'_, '_>, row: &mut [f32]) -> Res {
        let data = self.vocab.history.ok_or(Fail::Crash)?;
        let team = i64::try_from(self.config.max_team).map_err(|_| Fail::Crash)?;
        for (at, own) in [true, false].into_iter().enumerate() {
            let cell = row.get_mut(at).ok_or(Fail::Crash)?;
            *cell = single(flt(facts.total_fainted(own)) / flt(team));
        }
        let slots = data.slot_conditions;
        for (condition, entry) in slots.iter().enumerate() {
            let rank = slots.iter().filter(|other| other.id < entry.id).count();
            for (side, own) in [true, false].into_iter().enumerate() {
                for letter in 0..MAX_SLOT_LETTERS {
                    if let Some(left) = facts.pending_remaining(own, letter, condition) {
                        let column = 2 + (side * MAX_SLOT_LETTERS + letter) * slots.len() + rank;
                        *row.get_mut(column).ok_or(Fail::Crash)? =
                            single(flt(left) / self.config.turn_scale);
                    }
                }
            }
        }
        Ok(())
    }

    fn add_condition(
        &self,
        row: &mut [f32],
        start: usize,
        buckets: usize,
        name: &str,
        count: i64,
    ) -> Res {
        let column = start + self.bucket(name, buckets)?;
        let slot = row.get_mut(column).ok_or(Fail::Crash)?;
        *slot += single(flt(count));
        Ok(())
    }

    // ---- the request ----

    /// `_request`: the player's own last `|request|`: its Pokemon order and its moves.
    fn request(&self, own: &Side, request: Option<&Request<'_>>) -> Res<Asked> {
        let request = request.ok_or(Fail::Crash)?;
        let mut order = FixedVec::new();
        for ident in request.idents {
            let name = strip_side(ident);
            let found = own
                .roster
                .as_slice()
                .iter()
                .rposition(|mon| mon.name.as_ref().is_some_and(|n| n.as_str() == name))
                .ok_or(Fail::Crash)?;
            order
                .push(Field::Roster, found)
                .map_err(|_| Fail::Cap(Field::Roster))?;
        }
        let mut moves = FixedVec::new();
        for active in request.moves {
            let mut list = FixedVec::new();
            for id in *active {
                list.push(Field::Moves, lookup_or_unknown(self.vocab.moves, id))
                    .map_err(|_| Fail::Cap(Field::Moves))?;
            }
            moves
                .push(Field::Actives, list)
                .map_err(|_| Fail::Cap(Field::Actives))?;
        }
        let mut spread = FixedVec::new();
        for active in request.targets {
            let mut list = FixedVec::new();
            for target in *active {
                let hits =
                    target.is_some_and(|kind| features::FOE_SPREAD_TARGET_TYPES.contains(&kind));
                list.push(Field::Moves, hits)
                    .map_err(|_| Fail::Cap(Field::Moves))?;
            }
            spread
                .push(Field::Actives, list)
                .map_err(|_| Fail::Cap(Field::Actives))?;
        }
        Ok(Asked {
            order,
            moves,
            spread,
        })
    }

    /// `_token`: the token of the own Pokemon at the 1-based `position` of the request.
    fn token(asked: &Asked, position: usize) -> Res<i64> {
        let found = position
            .checked_sub(1)
            .and_then(|at| asked.order.get(at))
            .ok_or(())
            .or_else(|()| {
                refuse(
                    Class::UnsupportedCandidate,
                    format_args!("a candidate names a team position the request lacks"),
                )
            })?;
        i64::try_from(*found).map_err(|_| Fail::Crash)
    }

    // ---- the candidates ----

    #[allow(clippy::too_many_arguments)]
    fn candidate(
        &self,
        candidate: &Candidate<'_>,
        asked: &Asked,
        wanted: &str,
        index: usize,
        input: &Input<'_>,
        out: &mut Out<'_>,
        probe: Option<&mut Probe<'_>>,
    ) -> Res {
        let Some(parsed) = choice::parse(candidate.choice) else {
            return refuse(
                Class::UnsupportedCandidate,
                format_args!("a candidate has a shape the worker does not know"),
            );
        };
        let team = matches!(parsed, Parsed::Team { .. });
        if team != (wanted == "preview") {
            return refuse(
                Class::Encoding,
                format_args!(
                    "a {} candidate in a {wanted} query",
                    if team { "team" } else { "joint" }
                ),
            );
        }
        let max_picks = self.config.max_picks;
        let (cand_cat, cand_tok) = (self.layout.cand_cat, self.layout.cand_tok);
        let cat_at = index * SLOTS * cand_cat;
        let cat = out
            .cand_cat
            .get_mut(cat_at..cat_at + SLOTS * cand_cat)
            .ok_or(Fail::Cap(Field::Buffer))?;
        cat.fill(0);
        let tok_at = index * SLOTS * cand_tok;
        let tok = out
            .cand_tok
            .get_mut(tok_at..tok_at + SLOTS * cand_tok)
            .ok_or(Fail::Cap(Field::Buffer))?;
        tok.fill(-1);
        let num_width = self.layout.cand_num;
        let num_at = index * SLOTS * num_width;
        let num = out
            .cand_num
            .get_mut(num_at..num_at + SLOTS * num_width)
            .ok_or(Fail::Cap(Field::Buffer))?;
        num.fill(0.0);
        let picks = out
            .team_tok
            .get_mut(index * max_picks..(index + 1) * max_picks)
            .ok_or(Fail::Cap(Field::Buffer))?;
        picks.fill(-1);
        *out.pending.get_mut(index).ok_or(Fail::Cap(Field::Buffer))? = bit(candidate.pending);
        match parsed {
            Parsed::Team { order, len } => {
                if len > max_picks {
                    return refuse(
                        Class::UnsupportedCandidate,
                        format_args!("a team order picks more Pokémon than max_picks"),
                    );
                }
                for (place, position) in order.iter().take(len).enumerate() {
                    let token = Self::token(asked, usize::from(*position))?;
                    *picks.get_mut(place).ok_or(Fail::Crash)? = token;
                }
            }
            Parsed::Joint(slots) => {
                let mut probe = probe;
                let mut cols = Cols { cat, tok, num };
                for (slot, action) in slots.iter().enumerate() {
                    self.slot_action(slot, action, asked, input, &mut cols, probe.as_deref_mut())?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn slot_action(
        &self,
        slot: usize,
        action: &Slot,
        asked: &Asked,
        input: &Input<'_>,
        cols: &mut Cols<'_>,
        probe: Option<&mut Probe<'_>>,
    ) -> Res {
        let cat = cols
            .cat
            .get_mut(slot * self.layout.cand_cat..(slot + 1) * self.layout.cand_cat)
            .ok_or(Fail::Crash)?;
        let tok = cols
            .tok
            .get_mut(slot * self.layout.cand_tok..(slot + 1) * self.layout.cand_tok)
            .ok_or(Fail::Crash)?;
        let num = cols
            .num
            .get_mut(slot * self.layout.cand_num..(slot + 1) * self.layout.cand_num)
            .ok_or(Fail::Crash)?;
        match *action {
            Slot::Pass => Ok(()),
            Slot::Switch(to) => {
                *cat.get_mut(0).ok_or(Fail::Crash)? = 2;
                *tok.get_mut(0).ok_or(Fail::Crash)? = Self::token(asked, slot + 1)?;
                *tok.get_mut(1).ok_or(Fail::Crash)? = Self::token(asked, usize::from(to))?;
                if let Some(probe) = probe {
                    // The switch-in's token holds its threats and speeds.
                    probe.need_speeds(i64::from(to) - 1, false)?;
                }
                Ok(())
            }
            Slot::Move {
                index,
                target,
                event,
            } => {
                *cat.get_mut(0).ok_or(Fail::Crash)? = 1;
                *tok.get_mut(0).ok_or(Fail::Crash)? = Self::token(asked, slot + 1)?;
                let moves = asked.moves.get(slot).map_or(&[][..], FixedVec::as_slice);
                let wanted = usize::from(index);
                if wanted > moves.len().min(self.config.max_moves) {
                    return refuse(
                        Class::UnsupportedCandidate,
                        format_args!("a candidate names a move the request lacks"),
                    );
                }
                let chosen = wanted
                    .checked_sub(1)
                    .and_then(|at| moves.get(at))
                    .ok_or(Fail::Crash)?;
                *cat.get_mut(1).ok_or(Fail::Crash)? = *chosen;
                *cat.get_mut(2).ok_or(Fail::Crash)? = i64::from(index);
                *cat.get_mut(3).ok_or(Fail::Crash)? =
                    target.map_or(0, |t| TARGET_OFFSET + i64::from(t));
                *cat.get_mut(4).ok_or(Fail::Crash)? = match event {
                    None => 0,
                    Some(e) => 1 + i64::try_from(e).map_err(|_| Fail::Crash)?,
                };
                if self.config.options.candidate_target {
                    *tok.get_mut(CAND_TOK).ok_or(Fail::Crash)? =
                        Self::target_token(target, asked, slot, input)?;
                }
                if self.config.options.candidate_matchup {
                    let actor = usize::try_from(*tok.first().ok_or(Fail::Crash)?)
                        .map_err(|_| Fail::Crash)?;
                    let cells = cat
                        .get_mut(CAND_CAT..CAND_CAT + MATCHUP_COLUMNS)
                        .ok_or(Fail::Crash)?;
                    self.matchup(*chosen, actor, asked, slot, input, cells)?;
                }
                if let Some(probe) = probe {
                    let part = MovePart {
                        slot,
                        index: i64::from(index),
                        target,
                        mega: event.is_some_and(|e| choice::EVENTS.get(e) == Some(&"mega")),
                        chosen: *chosen,
                    };
                    let actor = usize::try_from(*tok.first().ok_or(Fail::Crash)?)
                        .map_err(|_| Fail::Crash)?;
                    self.probe_part(probe, &part, (asked, input, actor), cat, num)?;
                }
                Ok(())
            }
        }
    }

    // ---- candidate_target and candidate_matchup ----

    /// `_target_token`: the token of the Pokemon a move's target location names, or -1 for none. The engine's
    /// `getAtLoc`: a positive location L is the foe in active slot L - 1, a negative one the own active slot -L - 1
    /// (the user itself, an empty or a fainted slot is none). Untargeted and spread moves carry no location.
    fn target_token(target: Option<i8>, asked: &Asked, slot: usize, input: &Input<'_>) -> Res<i64> {
        let Some(target) = target else {
            return Ok(-1);
        };
        let own = input.sides.first().ok_or(Fail::Crash)?;
        let reach = usize::from(target.unsigned_abs());
        if target > 0 {
            let opponent = input.sides.get(1).ok_or(Fail::Crash)?;
            let Some(index) = reach.checked_sub(1).and_then(|at| opponent.slot(at)) else {
                return Ok(-1);
            };
            if opponent.roster.get(index).ok_or(Fail::Crash)?.fainted {
                return Ok(-1);
            }
            return i64::try_from(own.roster.len() + index).map_err(|_| Fail::Crash);
        }
        let ally = reach.checked_sub(1).ok_or(Fail::Crash)?;
        if ally == slot {
            return Ok(-1);
        }
        let Some(token) = asked.order.get(ally) else {
            return Ok(-1);
        };
        if own.roster.get(*token).ok_or(Fail::Crash)?.fainted {
            return Ok(-1);
        }
        i64::try_from(*token).map_err(|_| Fail::Crash)
    }

    /// `_shown_species`: the species index a position shows, NONE for an empty or fainted position. A Pokemon in play
    /// has been shown by its switch-in (or its Transform copy), so its species is public; the roster's base species
    /// is the public fallback.
    fn shown_species(&self, mon: Option<&Mon>) -> Res<i64> {
        let Some(mon) = mon.filter(|m| !m.fainted) else {
            return Ok(NONE);
        };
        let id = named(mon.temp_species.as_ref())
            .or(named(mon.species.as_ref()))
            .map_or(mon.base_species.as_str(), Id::as_str);
        species(self.vocab, id)
    }

    /// `_matchup`: the `candidate_matchup` columns of one move slot action, written to `cells`
    /// ([`MATCHUP_COLUMNS`] of them). Only the species a position shows is read (ADR-022 tier B): never an unrevealed
    /// item, ability or move, and a type change by a volatile is not tracked. A status move, an unknown move and an
    /// empty position carry NONE.
    fn matchup(
        &self,
        chosen: i64,
        actor: usize,
        asked: &Asked,
        slot: usize,
        input: &Input<'_>,
        cells: &mut [i64],
    ) -> Res {
        let chart = self.chart.ok_or(Fail::Crash)?;
        let own = input.sides.first().ok_or(Fail::Crash)?;
        let opponent = input.sides.get(1).ok_or(Fail::Crash)?;
        let mut places = [NONE; SLOTS + 1];
        for (place, shown) in places.iter_mut().take(SLOTS).enumerate() {
            let foe = match opponent.slot(place) {
                Some(index) => Some(opponent.roster.get(index).ok_or(Fail::Crash)?),
                None => None,
            };
            *shown = self.shown_species(foe)?;
        }
        let ally = match asked.order.get((slot + 1) % SLOTS) {
            Some(token) => Some(own.roster.get(*token).ok_or(Fail::Crash)?),
            None => None,
        };
        places[SLOTS] = self.shown_species(ally)?;
        let mut cur = Cursor::new(cells);
        let first = usize::try_from(chosen - RESERVED).ok();
        let status = match first {
            Some(at) => *chart.move_status.get(at).ok_or(Fail::Crash)?,
            None => true,
        };
        let Some(at) = first.filter(|_| !status) else {
            for _ in 0..MATCHUP_COLUMNS {
                cur.put(NONE)?;
            }
            return Ok(());
        };
        let attacker = *chart.move_type.get(at).ok_or(Fail::Crash)?;
        for shown in places {
            let types = Self::types_of(chart, shown)?;
            if types.len() > MATCHUP_TYPES {
                let at = usize::try_from(shown - RESERVED).map_err(|_| Fail::Crash)?;
                let id = self.vocab.species.get(at).map_or("", |(id, _)| *id);
                return refuse(
                    Class::GameData,
                    format_args!("{} shows more than {MATCHUP_TYPES} types", Repr(id)),
                );
            }
            for defender in types {
                let code = chart
                    .damage_taken
                    .get(*defender)
                    .and_then(|row| row.get(attacker))
                    .ok_or(Fail::Crash)?;
                cur.put(RESERVED + *code)?;
            }
            for _ in types.len()..MATCHUP_TYPES {
                cur.put(NONE)?;
            }
        }
        let user = own.roster.get(actor).ok_or(Fail::Crash)?;
        let user = self.shown_species(Some(user))?;
        cur.put(if Self::types_of(chart, user)?.contains(&attacker) {
            SAME_TYPE_YES
        } else {
            SAME_TYPE_NOT
        })
    }

    /// `GameData.species_types[species]`; the reserved rows hold none.
    fn types_of(chart: &Chart<'a>, shown: i64) -> Res<&'a [usize]> {
        match usize::try_from(shown - RESERVED) {
            Ok(at) => chart.species_types.get(at).copied().ok_or(Fail::Crash),
            Err(_) => Ok(&[]),
        }
    }

    // ---- the tokens ----

    fn assemble(
        &self,
        input: &Input<'_>,
        out: &mut Out<'_>,
        (preview, candidates): (bool, usize),
        (hist, probe, sheet): (&Hist<'_>, Option<&Probe<'_>>, Option<&SheetColumns>),
    ) -> Res<Shape> {
        let own = input.sides.first().ok_or(Fail::Crash)?;
        let opponent = input.sides.get(1).ok_or(Fail::Crash)?;
        for side in [own, opponent] {
            let real = side.roster.as_slice().iter().filter(|m| !m.phantom).count();
            if real > self.config.max_team {
                return refuse(
                    Class::Encoding,
                    format_args!("a side has more Pokémon than max_team"),
                );
            }
        }
        let rows = own.roster.len() + opponent.roster.len();
        let cat_width = self.layout.mon_cat;
        let num_width = self.layout.mon_num;
        if out.mon_cat.len() < rows * cat_width || out.mon_num.len() < rows * num_width {
            return Err(Fail::Cap(Field::Buffer));
        }
        let mut at = 0;
        for side in [own, opponent] {
            for (r, mon) in side.roster.as_slice().iter().enumerate() {
                let row = out
                    .mon_cat
                    .get_mut(at * cat_width..(at + 1) * cat_width)
                    .ok_or(Fail::Crash)?;
                self.mon_cat(side, r, mon, row)?;
                at += 1;
            }
        }
        let mut at = 0;
        for side in [own, opponent] {
            for mon in side.roster.as_slice() {
                let row = out
                    .mon_num
                    .get_mut(at * num_width..(at + 1) * num_width)
                    .ok_or(Fail::Crash)?;
                self.mon_num(mon, input.state.turn, row)?;
                at += 1;
            }
        }
        if !matches!(hist, Hist::Off) {
            let mut at = 0;
            for (index, side) in [own, opponent].into_iter().enumerate() {
                for (r, mon) in side.roster.as_slice().iter().enumerate() {
                    self.history_mon(hist, index == 0, (side, r, mon), out, at)?;
                    at += 1;
                }
            }
        }
        if let Some(found) = sheet {
            // The sheet's columns of each token, before the speed columns (when there are any): a token of the own
            // side, and an opponent entry with no slot, read nothing of the sheet.
            let speed = if self
                .config
                .options
                .candidate_features
                .is_some_and(|set| set.id.reads_arrays())
            {
                SLOTS
            } else {
                0
            };
            let cat_first = cat_width - speed - SHEET_CAT;
            let num_first = num_width - SHEET_NUM;
            for row in 0..rows {
                let columns = match row.checked_sub(own.roster.len()) {
                    Some(position) => found.of(position),
                    None => sheet::Columns::NOTHING,
                };
                let cat = out
                    .mon_cat
                    .get_mut(row * cat_width + cat_first..row * cat_width + cat_first + SHEET_CAT)
                    .ok_or(Fail::Crash)?;
                for (place, value) in cat.iter_mut().zip(columns.cat) {
                    *place = value;
                }
                let num = out
                    .mon_num
                    .get_mut(row * num_width + num_first..(row + 1) * num_width)
                    .ok_or(Fail::Crash)?;
                for (place, value) in num.iter_mut().zip(columns.num) {
                    *place = value;
                }
            }
        }
        if self
            .config
            .options
            .candidate_features
            .is_some_and(|set| set.id.reads_arrays())
        {
            // The speed relation of each own token to each foe location; a foe token and a location with no row hold
            // NONE.
            let first = cat_width - SLOTS;
            for row in 0..rows {
                let columns = match probe {
                    Some(found) if row < own.roster.len() => found.speed_columns(row),
                    _ => [NONE; SLOTS],
                };
                let target = out
                    .mon_cat
                    .get_mut(row * cat_width + first..(row + 1) * cat_width)
                    .ok_or(Fail::Crash)?;
                for (slot, value) in target.iter_mut().zip(columns) {
                    *slot = value;
                }
            }
        }
        let (threats, foes) = probe.map_or((0, 0), Probe::counts);
        let ok = finite(out.mon_num.get(..rows * num_width).unwrap_or(&[]))
            && finite(out.field_num.get(..self.layout.field_num).unwrap_or(&[]))
            && finite(out.pending.get(..candidates).unwrap_or(&[]))
            && finite(
                out.cand_num
                    .get(..candidates * SLOTS * self.layout.cand_num)
                    .unwrap_or(&[]),
            )
            && finite(
                out.thr_num
                    .get(..threats * self.layout.thr_num)
                    .unwrap_or(&[]),
            )
            && finite(out.foe_num.get(..foes * self.layout.foe_num).unwrap_or(&[]));
        if !ok {
            return refuse(Class::Encoding, format_args!("{NOT_FINITE}"));
        }
        Ok(Shape {
            preview,
            n_own: own.roster.len(),
            rows,
            candidates,
            threats,
            foes,
        })
    }

    /// `_slot_index`: the 1-based position of roster entry `r` among the side's active slots, 0 when it holds none.
    fn slot_index(side: &Side, r: usize) -> i64 {
        (0..side.slot_count)
            .position(|letter| side.slot(letter) == Some(r))
            .map_or(0, |p| i64::try_from(p).map_or(0, |n| n + 1))
    }

    fn mon_cat(&self, side: &Side, r: usize, mon: &Mon, row: &mut [i64]) -> Res {
        let vocab = self.vocab;
        let item = match &mon.item {
            Some(id) => lookup("item", vocab.items, id.as_str())?,
            None if mon.item_known => NONE,
            None => UNKNOWN,
        };
        let ability = match &mon.ability {
            Some(id) => lookup("ability", vocab.abilities, id.as_str())?,
            None if mon.own => NONE,
            None => UNKNOWN,
        };
        let shown = shown_moves(mon);
        if shown.len() > self.config.max_moves {
            return refuse(
                Class::Encoding,
                format_args!("a Pokémon shows {} moves, more than max_moves", shown.len()),
            );
        }
        let pad = if mon.own { NONE } else { UNKNOWN };
        let mut moves = [pad; MAX_MOVES];
        for (slot, id) in moves.iter_mut().zip(shown) {
            *slot = lookup("move", vocab.moves, id.as_str())?;
        }
        let gender = match &mon.gender {
            None => 0,
            Some(g) => match GENDERS.iter().position(|known| *known == g.as_str()) {
                Some(p) => i64::try_from(p).map_err(|_| Fail::Crash)? + 1,
                None => {
                    return refuse(
                        Class::Encoding,
                        format_args!("unsupported gender {}", Repr(g.as_str())),
                    );
                }
            },
        };
        let base = species(vocab, mon.base_species.as_str())?;
        let species_now = match named(mon.species.as_ref()) {
            Some(id) => species(vocab, id.as_str())?,
            None => UNKNOWN,
        };
        let temp = match named(mon.temp_species.as_ref()) {
            Some(id) => species(vocab, id.as_str())?,
            None => NONE,
        };
        let stone = match named(mon.mega_stone.as_ref()) {
            Some(id) => lookup("item", vocab.items, id.as_str())?,
            None => NONE,
        };
        let status = match named(mon.status.as_ref()) {
            Some(id) => lookup("status", vocab.statuses, id.as_str())?,
            None => NONE,
        };
        let mut cur = Cursor::new(row);
        for value in [
            base,
            species_now,
            temp,
            item,
            stone,
            ability,
            status,
            gender,
        ] {
            cur.put(value)?;
        }
        cur.put(Self::slot_index(side, r))?;
        for value in moves.iter().take(self.config.max_moves) {
            cur.put(*value)?;
        }
        if self.config.options.recent_history {
            cur.put(match &mon.recent.last_move {
                None => NONE,
                Some(id) => lookup_or_unknown(vocab.moves, id.as_str()),
            })?;
        }
        Ok(())
    }

    /// `HistoryView.mon`: the categories and numbers of row `at`, written after the columns of the options before it.
    fn history_mon(
        &self,
        hist: &Hist<'_>,
        own: bool,
        (side, r, mon): (&Side, usize, &Mon),
        out: &mut Out<'_>,
        at: usize,
    ) -> Res {
        let config = &self.config;
        let recent = config.options.recent_history;
        let cat_start =
            at * self.layout.mon_cat + MON_CAT_BASE + config.max_moves + usize::from(recent);
        let num_start = at * self.layout.mon_num
            + MON_NUM_BASE
            + config.max_moves
            + config.volatile_buckets
            + if recent { RECENT_MON_NUM } else { 0 };
        let cat = out
            .mon_cat
            .get_mut(cat_start..cat_start + HISTORY_MON_CAT)
            .ok_or(Fail::Crash)?;
        let num = out
            .mon_num
            .get_mut(num_start..num_start + HISTORY_MON_NUM + config.max_moves)
            .ok_or(Fail::Crash)?;
        num.fill(0.0);
        let facts = match hist {
            Hist::Held(facts) => facts,
            Hist::Refused => {
                cat.fill(UNKNOWN);
                return Ok(());
            }
            Hist::Off => return Ok(()),
        };
        let name = mon.name.as_ref().map(crate::fixed::FixedStr::as_str);
        let entry = name.and_then(|shown| facts.roster(own, shown));
        let ate = entry.and_then(|found| found.ate_berry);
        let roster_state = match entry {
            None => NONE,
            Some(_) if ate.is_none() => UNKNOWN,
            Some(_) => KNOWN,
        };
        let last_item = match entry {
            None => NONE,
            Some(RosterFact {
                ate_berry: None, ..
            }) => UNKNOWN,
            Some(RosterFact { last_item, .. }) => match last_item {
                LastItem::Nothing => NONE,
                LastItem::Unsettled => UNKNOWN,
                LastItem::Named(id) => lookup_or_unknown(self.vocab.items, id),
            },
        };
        let letter = (0..side.slot_count).find(|place| side.slot(*place) == Some(r));
        let occupant = match letter.map(|place| facts.active(own, place)) {
            Some(ActiveFact::Held(held)) if Some(held.name) == name => Some(held),
            _ => None,
        };
        let state = match (letter, &occupant) {
            (None, _) => NONE,
            (Some(_), Some(_)) => KNOWN,
            (Some(_), None) => UNKNOWN,
        };
        let mut categories = Cursor::new(cat);
        for value in [state, roster_state, last_item] {
            categories.put(value)?;
        }
        if let Some(held) = occupant {
            let shown = shown_moves(mon);
            let data = self.vocab.history.ok_or(Fail::Crash)?;
            let scale = config.turn_scale;
            let count =
                |n: usize| -> Res<f64> { Ok(flt(i64::try_from(n).map_err(|_| Fail::Crash)?)) };
            let mut cur = Cursor::new(&mut *num);
            cur.put(single(flt(i64::from(held.move_actions)) / scale))?;
            cur.put(bit(held.stall_counter.is_some()))?;
            cur.put(match held.stall_counter {
                None => 0.0,
                Some(counter) => single(flt(counter) / flt(data.stall_counter.max)),
            })?;
            cur.put(single(flt(i64::from(held.times_attacked)) / COUNT_SCALE))?;
            cur.put(bit(held.hurt_this_turn))?;
            for flag in held.attackers.unwrap_or([false; 2 * MAX_SLOT_LETTERS]) {
                cur.put(bit(flag))?;
            }
            cur.put(bit(held.attackers.is_none()))?;
            cur.put(bit(held.last_move_failed == Some(true)))?;
            cur.put(bit(held.last_move_failed.is_none()))?;
            cur.put(bit(held.stats_raised_this_turn))?;
            cur.put(bit(held.stats_lowered_this_turn))?;
            cur.put(bit(held.used_known()))?;
            for i in 0..config.max_moves {
                cur.put(bit(shown
                    .get(i)
                    .is_some_and(|used| held.used(used.as_str()))))?;
            }
            cur.put(single(count(held.volatile_count)? / COUNT_SCALE))?;
            cur.put(single(flt(held.volatile_oldest_age) / scale))?;
        }
        *num.last_mut().ok_or(Fail::Crash)? = bit(ate == Some(true));
        Ok(())
    }

    fn mon_num(&self, mon: &Mon, turn: i64, row: &mut [f32]) -> Res {
        let config = &self.config;
        row.fill(0.0);
        let fraction = match (mon.hp_num, mon.hp_den) {
            (Some(num), Some(den)) if den != 0 => Some(flt(num) / flt(den)),
            _ => None,
        };
        let hp_stat = match mon.hp_den {
            Some(den) if mon.own && den != 0 => flt(den),
            _ => 0.0,
        };
        let stats = mon.stats.as_ref().filter(|s| !s.is_empty());
        let stat = |name: &str| -> f64 {
            mon.stats
                .as_ref()
                .and_then(|s| s.as_slice().iter().find(|(k, _)| k.as_str() == name))
                .map_or(0.0, |(_, v)| flt(*v))
        };
        let mut cur = Cursor::new(&mut *row);
        cur.put(bit(mon.own))?;
        cur.put(bit(fraction.is_some()))?;
        cur.put(single(fraction.unwrap_or(0.0)))?;
        cur.put(bit(mon.fainted))?;
        cur.put(bit(mon.brought.is_some()))?;
        cur.put(bit(mon.brought == Some(true)))?;
        cur.put(bit(mon.shiny))?;
        cur.put(bit(mon.mega))?;
        cur.put(bit(mon.item_known))?;
        cur.put(bit(mon.item_lost))?;
        cur.put(bit(mon.ability_suppressed))?;
        cur.put(bit(mon.can_mega_evo))?;
        cur.put(match mon.level {
            Some(level) => single(flt(level) / 100.0),
            None => 0.0,
        })?;
        cur.put(bit(stats.is_some()))?;
        cur.put(single(hp_stat / config.stat_scale))?;
        for name in STAT_NAMES {
            cur.put(single(stat(name) / config.stat_scale))?;
        }
        for boost in mon.boosts {
            cur.put(single(flt(boost) / 6.0))?;
        }
        let known: &[Id] = mon.moves_own.as_ref().map_or(&[][..], FixedVec::as_slice);
        for i in 0..config.max_moves {
            let value = match known.get(i).filter(|m| !m.as_str().is_empty()) {
                Some(id) => {
                    let at = lookup("move", self.vocab.moves, id.as_str())?;
                    let base = usize::try_from(at - RESERVED)
                        .ok()
                        .and_then(|k| self.base_pp.get(k))
                        .copied()
                        .unwrap_or(0);
                    let used = crate::reducer::state::counter_get(mon.pp.as_slice(), id.as_str())
                        .unwrap_or(0);
                    if base == 0 {
                        0.0
                    } else {
                        single(flt(used) / flt(base))
                    }
                }
                None => 0.0,
            };
            cur.put(value)?;
        }
        let volatiles_at = MON_NUM_BASE + config.max_moves;
        for id in mon.volatiles.as_slice() {
            let column = volatiles_at + self.bucket(id.as_str(), config.volatile_buckets)?;
            *row.get_mut(column).ok_or(Fail::Crash)? += 1.0;
        }
        if config.options.recent_history {
            let at = volatiles_at + config.volatile_buckets;
            self.recent_num(mon, turn, row.get_mut(at..).ok_or(Fail::Crash)?)?;
        }
        Ok(())
    }

    /// `_recent_num`: the `recent_history` numbers of a Pokemon. Ages are turns before the current one (0: this turn).
    /// An amount is in the units the Pokemon's side shows (the reducer's `Recent`): damage taken is in its own units,
    /// damage dealt in its target's. A sum cannot say whom it hit, so dealt is read in the units of the usual target, a
    /// foe (points of 100) for an own Pokemon and an own Pokemon (exact hit points) for an opponent's.
    fn recent_num(&self, mon: &Mon, turn: i64, row: &mut [f32]) -> Res {
        let (config, recent) = (&self.config, &mon.recent);
        let exact = config.stat_scale;
        let (taken, dealt) = if mon.own {
            (exact, PERCENT_SCALE)
        } else {
            (PERCENT_SCALE, exact)
        };
        let mut target = [0.0f32; SIDES.len() * MAX_SLOT_LETTERS];
        if let Some(last) = &recent.last_target {
            let (side, letter) = last.as_str().split_once(':').unwrap_or((last.as_str(), ""));
            let place = match letter.as_bytes() {
                [b @ b'a'..=b'c'] => Some(usize::from(b - b'a')),
                _ => None,
            };
            let found = SIDES.iter().position(|known| *known == side);
            let (Some(side), Some(place)) = (found, place) else {
                return refuse(
                    Class::Encoding,
                    format_args!("a recent last_target names no position"),
                );
            };
            *target
                .get_mut(side * MAX_SLOT_LETTERS + place)
                .ok_or(Fail::Crash)? = 1.0;
        }
        let age = |began: Option<i64>| -> Res<f64> {
            match began {
                None => Ok(0.0),
                Some(at) => Ok(flt(turn.checked_sub(at).ok_or(Fail::Crash)?)),
            }
        };
        let mut cur = Cursor::new(row);
        cur.put(single(flt(recent.active_turns) / config.turn_scale))?;
        cur.put(single(age(recent.last_move_turn)? / config.turn_scale))?;
        cur.put(bit(recent.last_action_turn.is_some()))?;
        cur.put(single(age(recent.last_action_turn)? / config.turn_scale))?;
        cur.put(single(
            flt(recent.last_action_order.unwrap_or(0)) / ACTION_ORDER_SCALE,
        ))?;
        cur.put(single(flt(recent.hp_taken) / taken))?;
        cur.put(single(flt(recent.hp_taken_last_turn) / taken))?;
        cur.put(single(flt(recent.hp_dealt) / dealt))?;
        cur.put(single(flt(recent.hp_dealt_last_turn) / dealt))?;
        cur.put(single(flt(recent.protect_streak) / STREAK_SCALE))?;
        for flag in target {
            cur.put(flag)?;
        }
        Ok(())
    }

    /// `_recent_field`: the turns since the weather and the terrain began, and since each condition began (the field's,
    /// then each side's), over `turn_scale`. Conditions that share a bucket add in the reference's name order as
    /// binary64 and round once.
    fn recent_field(&self, input: &Input<'_>, row: &mut [f32]) -> Res {
        let state = input.state;
        let buckets = self.config.condition_buckets;
        let scale = self.config.turn_scale;
        let since = |began: Option<i64>| -> Res<f64> {
            match began {
                None => Ok(0.0),
                Some(at) => Ok(flt(state.turn.checked_sub(at).ok_or(Fail::Crash)?) / scale),
            }
        };
        let own = input.sides.first().ok_or(Fail::Crash)?;
        let opponent = input.sides.get(1).ok_or(Fail::Crash)?;
        {
            let mut cur = Cursor::new(&mut *row);
            cur.put(single(since(state.weather_started)?))?;
            cur.put(single(since(state.terrain_started)?))?;
        }
        let groups = [
            state.field_started.as_slice(),
            own.condition_started.as_slice(),
            opponent.condition_started.as_slice(),
        ];
        for (group, began) in groups.iter().enumerate() {
            let start = 2 + group * buckets;
            let part = row.get_mut(start..start + buckets).ok_or(Fail::Crash)?;
            self.began_spread(began, &since, part)?;
        }
        Ok(())
    }

    /// `spread` of `_recent_field`: each condition's turns since it began added into its bucket, names in sorted order.
    fn began_spread(
        &self,
        began: &[(Id, i64)],
        since: &impl Fn(Option<i64>) -> Res<f64>,
        part: &mut [f32],
    ) -> Res {
        let mut order = [0usize; crate::reducer::state::SIDE_CONDITIONS];
        let mut columns = [0usize; crate::reducer::state::SIDE_CONDITIONS];
        let count = began.len();
        let named_at = |at: usize| began.get(at).map_or("", |(id, _)| id.as_str());
        for (place, slot) in order.iter_mut().take(count).enumerate() {
            *slot = place;
        }
        order
            .get_mut(..count)
            .ok_or(Fail::Crash)?
            .sort_unstable_by(|a, b| named_at(*a).cmp(named_at(*b)));
        for (rank, held) in order.iter().take(count).enumerate() {
            let column = columns.get_mut(rank).ok_or(Fail::Crash)?;
            *column = self.bucket(named_at(*held), part.len())?;
        }
        for rank in 0..count {
            let column = *columns.get(rank).ok_or(Fail::Crash)?;
            if columns.iter().take(rank).any(|earlier| *earlier == column) {
                continue;
            }
            let mut sum = 0.0;
            for later in rank..count {
                if columns.get(later) == Some(&column) {
                    let at = *order.get(later).ok_or(Fail::Crash)?;
                    sum += since(Some(began.get(at).ok_or(Fail::Crash)?.1))?;
                }
            }
            *part.get_mut(column).ok_or(Fail::Crash)? = single(sum);
        }
        Ok(())
    }
}

/// An id that is present and not empty (Python truthiness of `mon.species` and the like).
fn named(id: Option<&Id>) -> Option<&Id> {
    id.filter(|s| !s.as_str().is_empty())
}

fn species(vocab: &Vocab<'_>, id: &str) -> Res<i64> {
    let found = vocab
        .species
        .binary_search_by(|(key, _)| (*key).cmp(id))
        .ok()
        .and_then(|at| i64::try_from(at).ok())
        .and_then(|at| at.checked_add(RESERVED));
    match found {
        Some(at) => Ok(at),
        None => refuse(
            Class::GameData,
            format_args!("{} is not a species of the engine data", Repr(id)),
        ),
    }
}

/// The capacities the reference does not have, checked before the query is read (the Python wrapper checks the same
/// four in the same order): candidates, the last request's Pokemon, its actives and the moves of each.
fn precheck(input: &Input<'_>) -> Res {
    if input.candidates.len() > MAX_CANDIDATES {
        return Err(Fail::Cap(Field::Candidates));
    }
    let Some(request) = input.request else {
        return Ok(());
    };
    if request.idents.len() > MAX_REQUEST_POKEMON {
        return Err(Fail::Cap(Field::Roster));
    }
    if request.moves.len() > MAX_REQUEST_ACTIVES {
        return Err(Fail::Cap(Field::Actives));
    }
    if request.moves.iter().any(|m| m.len() > MAX_REQUEST_MOVES) {
        return Err(Fail::Cap(Field::Moves));
    }
    Ok(())
}

// A name is at most `ID_BYTES` bytes and the bucket hash takes one block, so `Fail::Cap(Field::Id)` cannot occur.
const _: () = assert!(crate::reducer::text::ID_BYTES <= sha256::MAX_BYTES);

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use crate::history::{SlotCondition, StallCounter};

    #[test]
    fn configs_are_bounded_like_the_reference() {
        assert!(Config::new(4, 4, 4, 6, 4, 500.0, 100.0).is_ok());
        for (config, field) in [
            (Config::new(0, 4, 4, 6, 4, 500.0, 100.0), "volatile_buckets"),
            (
                Config::new(4097, 4, 4, 6, 4, 500.0, 100.0),
                "volatile_buckets",
            ),
            (
                Config::new(4, 0, 4, 6, 4, 500.0, 100.0),
                "condition_buckets",
            ),
            (Config::new(4, 4, 17, 6, 4, 500.0, 100.0), "max_moves"),
            (Config::new(4, 4, 4, 0, 4, 500.0, 100.0), "max_team"),
            (Config::new(4, 4, 4, 6, 0, 500.0, 100.0), "max_picks"),
            (Config::new(4, 4, 4, 6, 4, 0.0, 100.0), "scales"),
            (Config::new(4, 4, 4, 6, 4, 500.0, f64::NAN), "scales"),
            (Config::new(4, 4, 4, 3, 4, 500.0, 100.0), "max_picks"),
        ] {
            assert_eq!(config.unwrap_err(), BadConfig(field));
        }
    }

    #[test]
    fn the_layout_widths_come_from_the_config() {
        let config = Config::new(4, 5, 4, 6, 4, 500.0, 100.0).unwrap();
        let layout = Layout::of(&config).unwrap();
        assert_eq!(
            layout,
            Layout {
                mon_cat: 13,
                mon_num: 27 + 4 + 4,
                field_cat: 3,
                field_num: 17,
                cand_cat: 5,
                cand_num: 0,
                cand_tok: 2,
                thr_cat: 0,
                thr_num: 0,
                foe_cat: 0,
                foe_num: 0,
            }
        );
        let wider = Config::new(7, 9, 3, 6, 4, 500.0, 100.0).unwrap();
        let layout = Layout::of(&wider).unwrap();
        assert_eq!(
            (layout.mon_cat, layout.mon_num, layout.field_num),
            (12, 37, 29)
        );
    }

    #[test]
    fn an_option_set_the_encoder_does_not_write_is_refused_when_it_is_built() {
        let config = Config::new(4, 4, 4, 6, 4, 500.0, 100.0).unwrap();
        let options = Options {
            exact_volatiles: true,
            ..Options::default()
        };
        let refused = config.with_options(options).unwrap_err();
        assert_eq!(
            refused,
            BadConfig("encoder option exact_volatiles is not ported by the native encoder yet")
        );
        // A configuration holding the options anyway cannot lay out or build an encoder.
        let forced = Config { options, ..config };
        assert_eq!(Layout::of(&forced).unwrap_err(), refused);
        let vocab = Vocab {
            species: &[],
            moves: &[],
            items: &[],
            abilities: &[],
            statuses: &[],
            weathers: &[],
            terrains: &[],
            types: &[],
            conditions: None,
            not_copied: None,
            shed_tail_copies: None,
            stall_moves: None,
            ally_side_moves: &[],
            form_abilities: &[],
            history: None,
        };
        let built = Encoder::new(&vocab, forced, &[], &[], None);
        assert_eq!(built.unwrap_err(), refused);
        assert_eq!(config.with_options(Options::default()), Ok(config));
    }

    #[test]
    fn a_value_only_query_that_carries_candidates_or_rows_is_refused() {
        let vocab = Vocab {
            species: &[],
            moves: &[],
            items: &[],
            abilities: &[],
            statuses: &[],
            weathers: &[],
            terrains: &[],
            types: &[],
            conditions: None,
            not_copied: None,
            shed_tail_copies: None,
            stall_moves: None,
            ally_side_moves: &[],
            form_abilities: &[],
            history: None,
        };
        let config = Config::new(4, 4, 4, 6, 4, 500.0, 100.0).unwrap();
        let encoder = Encoder::new(&vocab, config, &[], &[], None).unwrap();
        let state = State::new("p1");
        let held = std::vec![Side::new("p1"), Side::new("p2")];
        let sides: &[Side; 2] = held.as_slice().try_into().unwrap();
        let candidate = Candidate {
            choice: "move 1",
            pending: false,
        };
        let wanted =
            "a value-only query carries no candidates, candidate_features or opponent_sheet";
        for (candidates, features_sent, sheet_sent) in [
            (&[candidate][..], false, false),
            (&[][..], true, false),
            (&[][..], false, true),
        ] {
            let input = Input {
                state: &state,
                sides,
                request: None,
                kind: "battle",
                candidates,
                features_sent,
                features: None,
                sheet_sent,
                sheet: None,
                value_only: true,
                history: None,
            };
            let mut out = Out {
                mon_cat: &mut [],
                mon_num: &mut [],
                field_cat: &mut [],
                field_num: &mut [],
                cand_cat: &mut [],
                cand_tok: &mut [],
                team_tok: &mut [],
                pending: &mut [],
                cand_num: &mut [],
                thr_idx: &mut [],
                thr_cat: &mut [],
                thr_num: &mut [],
                foe_idx: &mut [],
                foe_cat: &mut [],
                foe_num: &mut [],
            };
            match encoder.encode(&input, &mut out) {
                Err(Fail::Refuse(Class::Encoding, m)) => assert_eq!(m.as_str(), wanted),
                other => panic!("{other:?}"),
            }
            // Read as an ordinary query it is not this refusal (this state has no request at all).
            let ordinary = Input {
                value_only: false,
                ..input
            };
            match encoder.encode(&ordinary, &mut out) {
                Err(Fail::Refuse(_, m)) => assert_ne!(m.as_str(), wanted),
                other => panic!("{other:?}"),
            }
        }
    }

    #[test]
    fn ids_are_looked_up_after_the_reserved_rows() {
        let ids = ["a", "b", "c"];
        assert_eq!(index_of(&ids, "a"), Some(2));
        assert_eq!(index_of(&ids, "c"), Some(4));
        assert_eq!(index_of(&ids, "z"), None);
        assert_eq!(lookup_or_unknown(&ids, "z"), UNKNOWN);
        match lookup("move", &ids, "it's") {
            Err(Fail::Refuse(Class::GameData, m)) => {
                assert_eq!(m.as_str(), "\"it's\" is not a move of the engine data");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn the_side_prefix_is_removed_once() {
        assert_eq!(strip_side("p1: Name"), "Name");
        assert_eq!(strip_side("p4: p2: x"), "p2: x");
        for same in ["p5: Name", "p1:Name", "Name", "p1", "", "p1: ", "é1: x"] {
            let want = if same == "p1: " { "" } else { same };
            assert_eq!(strip_side(same), want);
        }
    }

    #[test]
    fn a_value_that_is_not_finite_is_found() {
        assert!(finite(&[0.0, 1.5, -2.0]));
        assert!(!finite(&[0.0, f32::NAN]));
        assert!(!finite(&[f32::INFINITY]));
        assert!(finite(&[]));
    }

    #[test]
    fn floats_round_like_a_float32_tensor() {
        // 0.1 as a binary64, stored in a binary32: the nearest even.
        assert_eq!(single(0.1).to_bits(), 0x3dcc_cccd);
        assert_eq!(single(flt(1) / flt(3)).to_bits(), 0x3eaa_aaab);
        assert_eq!(bit(true).to_bits(), 1.0f32.to_bits());
    }

    #[test]
    fn the_class_names_are_the_references() {
        assert_eq!(Class::Encoding.name(), "EncodingError");
        assert_eq!(Class::UnsupportedCandidate.name(), "UnsupportedCandidate");
        assert_eq!(Class::GameData.name(), "GameDataError");
    }

    // ---- the options of step A3c ----

    fn id(text: &str) -> Id {
        crate::reducer::text::to_id(text).unwrap()
    }

    fn mon(species: &str) -> Mon {
        Mon {
            base_species: id(species),
            ..Mon::default()
        }
    }

    fn side(player: &str, mons: &[Mon], slots: [Option<usize>; 3], count: usize) -> Side {
        let mut out = Side::new(player);
        for held in mons {
            out.roster.push(Field::Roster, *held).unwrap();
        }
        out.slots = slots;
        out.slot_count = count;
        out
    }

    fn asked(order: &[usize]) -> Asked {
        let mut found = Asked {
            order: FixedVec::new(),
            moves: FixedVec::new(),
            spread: FixedVec::new(),
        };
        for at in order {
            found.order.push(Field::Roster, *at).unwrap();
        }
        found
    }

    /// The two sides as the reducer holds them (a pair of `Side` is too large for the stack lint).
    fn pair(own: &Side, foes: &Side) -> std::vec::Vec<Side> {
        std::vec![own.clone(), foes.clone()]
    }

    fn view(held: &[Side]) -> &[Side; 2] {
        held.try_into().unwrap()
    }

    fn input<'a>(state: &'a State, sides: &'a [Side; 2]) -> Input<'a> {
        Input {
            state,
            sides,
            request: None,
            kind: "battle",
            candidates: &[],
            features_sent: false,
            features: None,
            sheet_sent: false,
            sheet: None,
            value_only: false,
            history: None,
        }
    }

    fn chosen(matchup: bool, target: bool, recent: bool) -> Options {
        Options {
            candidate_matchup: matchup,
            candidate_target: target,
            recent_history: recent,
            ..Options::default()
        }
    }

    fn ported(matchup: bool, target: bool, recent: bool, buckets: usize) -> Config {
        Config::new(4, buckets, 4, 6, 4, 500.0, 100.0)
            .unwrap()
            .with_options(chosen(matchup, target, recent))
            .unwrap()
    }

    #[test]
    fn each_ported_option_adds_its_own_columns_to_the_layout() {
        let base = Layout::of(&ported(false, false, false, 5)).unwrap();
        let matchup = Layout::of(&ported(true, false, false, 5)).unwrap();
        assert_eq!(matchup.cand_cat, base.cand_cat + MATCHUP_COLUMNS);
        assert_eq!(MATCHUP_COLUMNS, 7);
        assert_eq!(
            Layout {
                cand_cat: base.cand_cat,
                ..matchup
            },
            base
        );
        let target = Layout::of(&ported(false, true, false, 5)).unwrap();
        assert_eq!(target.cand_tok, base.cand_tok + 1);
        assert_eq!(target.cand_cat, base.cand_cat);
        let recent = Layout::of(&ported(false, false, true, 5)).unwrap();
        assert_eq!(recent.mon_cat, base.mon_cat + 1);
        assert_eq!(recent.mon_num, base.mon_num + RECENT_MON_NUM);
        assert_eq!(RECENT_MON_NUM, 16);
        assert_eq!(recent.field_num, base.field_num + 2 + 3 * 5);
        let all = Layout::of(&ported(true, true, true, 5)).unwrap();
        assert_eq!(
            (
                all.mon_cat,
                all.mon_num,
                all.field_num,
                all.cand_cat,
                all.cand_tok
            ),
            (
                recent.mon_cat,
                recent.mon_num,
                recent.field_num,
                matchup.cand_cat,
                target.cand_tok
            )
        );
    }

    fn empty_vocab() -> Vocab<'static> {
        Vocab {
            species: &[],
            moves: &[],
            items: &[],
            abilities: &[],
            statuses: &[],
            weathers: &[],
            terrains: &[],
            types: &[],
            conditions: None,
            not_copied: None,
            shed_tail_copies: None,
            stall_moves: None,
            ally_side_moves: &[],
            form_abilities: &[],
            history: None,
        }
    }

    #[test]
    fn a_matchup_encoder_needs_a_chart_aligned_with_the_vocabularies() {
        let vocab = Vocab {
            species: &[("aaa", "aaa")],
            moves: &["hit"],
            types: &["t0"],
            ..empty_vocab()
        };
        let config = ported(true, false, false, 4);
        let wanted = BadConfig("the type chart is not aligned with the engine data");
        assert_eq!(
            Encoder::new(&vocab, config, &[0], &[], None).unwrap_err(),
            wanted
        );
        let row: &[i64] = &[0];
        let one: &[usize] = &[0];
        let chart = Chart {
            damage_taken: &[row],
            species_types: &[one],
            move_type: &[0],
            move_status: &[false],
        };
        assert!(Encoder::new(&vocab, config, &[0], &[], Some(&chart)).is_ok());
        for broken in [
            Chart {
                damage_taken: &[],
                ..chart
            },
            Chart {
                species_types: &[],
                ..chart
            },
            Chart {
                move_type: &[],
                ..chart
            },
            Chart {
                move_status: &[],
                ..chart
            },
        ] {
            assert_eq!(
                Encoder::new(&vocab, config, &[0], &[], Some(&broken)).unwrap_err(),
                wanted
            );
        }
        // Without the option the chart is not read: none is needed.
        let plain = ported(false, true, true, 4);
        assert!(Encoder::new(&vocab, plain, &[0], &[], None).is_ok());
    }

    fn target_of(target: Option<i8>, slot: usize, order: &[usize], foes: &Side, own: &Side) -> i64 {
        let state = State::new("p1");
        let held = pair(own, foes);
        let input = input(&state, view(&held));
        Encoder::target_token(target, &asked(order), slot, &input).unwrap()
    }

    #[test]
    fn a_target_location_names_a_foe_or_an_own_position_or_none() {
        let mut fainted = mon("bbb");
        fainted.fainted = true;
        let own = side(
            "p1",
            &std::vec![mon("aaa"), mon("bbb"), fainted],
            [Some(0), Some(1), None],
            2,
        );
        let foes = side(
            "p2",
            &std::vec![mon("aaa"), fainted, mon("ccc")],
            [Some(0), Some(1), None],
            2,
        );
        let order = [2, 0, 1];
        // Untargeted, past the slots, a fainted foe and an empty slot: none.
        assert_eq!(target_of(None, 0, &order, &foes, &own), -1);
        assert_eq!(target_of(Some(3), 0, &order, &foes, &own), -1);
        assert_eq!(target_of(Some(2), 0, &order, &foes, &own), -1);
        let empty = side("p2", &[mon("aaa")], [Some(0), None, None], 2);
        assert_eq!(target_of(Some(2), 0, &order, &empty, &own), -1);
        // A live foe is the token after the own rows.
        assert_eq!(target_of(Some(1), 0, &order, &foes, &own), 3);
        // An own position is read through the request's order, not the active slots: the user itself, a position
        // the request lacks and a fainted Pokemon are none.
        assert_eq!(target_of(Some(-1), 0, &order, &foes, &own), -1);
        assert_eq!(target_of(Some(-2), 0, &order, &foes, &own), 0);
        assert_eq!(target_of(Some(-3), 0, &order, &foes, &own), 1);
        assert_eq!(target_of(Some(-4), 0, &order, &foes, &own), -1);
        assert_eq!(target_of(Some(-2), 1, &order, &foes, &own), -1);
        assert_eq!(target_of(Some(-1), 1, &order, &foes, &own), -1);
    }

    #[test]
    fn an_unknown_roster_entry_of_a_target_is_a_crash_like_the_reference() {
        let state = State::new("p1");
        let own = side("p1", &[mon("aaa")], [Some(0), None, None], 2);
        // A slot that holds an index the roster lacks (the reference's IndexError).
        let foes = side("p2", &[], [Some(0), None, None], 2);
        let held = pair(&own, &foes);
        let found = Encoder::target_token(Some(1), &asked(&[0]), 0, &input(&state, view(&held)));
        assert!(matches!(found, Err(Fail::Crash)));
        // An own position of the request that names no roster entry.
        let held = pair(&own, &side("p2", &[], [None; 3], 2));
        let found =
            Encoder::target_token(Some(-2), &asked(&[0, 5]), 0, &input(&state, view(&held)));
        assert!(matches!(found, Err(Fail::Crash)));
        assert!(matches!(
            Encoder::target_token(Some(0), &asked(&[0]), 0, &input(&state, view(&held))),
            Err(Fail::Crash)
        ));
    }

    fn matchup_vocab() -> Vocab<'static> {
        Vocab {
            species: &[("aaa", "aaa"), ("bbb", "bbb"), ("ccc", "ccc")],
            moves: &["hit", "shield"],
            types: &["t0", "t1", "t2"],
            ..empty_vocab()
        }
    }

    /// Cells of `move_`, an actor `actor` at slot 0 and the sides, or the failure.
    fn matchup_of(
        move_: i64,
        actor: usize,
        own: &Side,
        foes: &Side,
        order: &[usize],
    ) -> Result<[i64; MATCHUP_COLUMNS], Fail> {
        let rows: [&[i64]; 3] = [&[0, 1, 2], &[3, 4, 5], &[6, 7, 8]];
        let species: [&[usize]; 3] = [&[0], &[0, 1], &[0, 1, 2]];
        let chart = Chart {
            damage_taken: &rows,
            species_types: &species,
            move_type: &[1, 0],
            move_status: &[false, true],
        };
        let vocab = matchup_vocab();
        let encoder = Encoder::new(
            &vocab,
            ported(true, false, false, 4),
            &[0, 0],
            &[],
            Some(&chart),
        )
        .unwrap();
        let state = State::new("p1");
        let held = pair(own, foes);
        let mut cells = [-9; MATCHUP_COLUMNS];
        let seen = input(&state, view(&held));
        encoder.matchup(move_, actor, &asked(order), 0, &seen, &mut cells)?;
        Ok(cells)
    }

    #[test]
    fn matchup_cells_are_chart_codes_per_shown_type_then_the_same_type_flag() {
        let slots = [Some(0), Some(1), None];
        let own = side("p1", &[mon("aaa"), mon("bbb")], slots, 2);
        let foes = side("p2", &[mon("bbb"), mon("aaa")], [Some(0), None, None], 2);
        // hit has type position 1: foe slot a is bbb (types 0 and 1), slot b is empty, the ally is bbb.
        let hit = RESERVED;
        let shield = RESERVED + 1;
        let cells = matchup_of(hit, 0, &own, &foes, &[0, 1]).unwrap();
        assert_eq!(cells, [3, 6, 0, 0, 3, 6, SAME_TYPE_NOT]);
        // aaa is Type 0: hit (type 1) is not its type; as bbb (types 0 and 1) it is.
        let own_bbb = side("p1", &[mon("bbb"), mon("bbb")], slots, 2);
        assert_eq!(
            matchup_of(hit, 0, &own_bbb, &foes, &[0, 1]).unwrap()[MATCHUP_COLUMNS - 1],
            SAME_TYPE_YES
        );
        // A status move, an unknown move (below the reserved rows) and none carry NONE throughout.
        assert_eq!(
            matchup_of(shield, 0, &own, &foes, &[0, 1]).unwrap(),
            [NONE; MATCHUP_COLUMNS]
        );
        assert_eq!(
            matchup_of(UNKNOWN, 0, &own, &foes, &[0, 1]).unwrap(),
            [NONE; MATCHUP_COLUMNS]
        );
        assert_eq!(
            matchup_of(NONE, 0, &own, &foes, &[0, 1]).unwrap(),
            [NONE; MATCHUP_COLUMNS]
        );
        // A request that lists one Pokemon has no ally; a fainted foe shows nothing.
        let alone = matchup_of(hit, 0, &own, &foes, &[0]).unwrap();
        assert_eq!(alone, [3, 6, 0, 0, 0, 0, SAME_TYPE_NOT]);
        let mut gone = mon("bbb");
        gone.fainted = true;
        let down = side("p2", &[gone, mon("aaa")], [Some(0), Some(1), None], 2);
        assert_eq!(
            matchup_of(hit, 0, &own, &down, &[0, 1]).unwrap(),
            [0, 0, 3, 0, 3, 6, SAME_TYPE_NOT]
        );
    }

    #[test]
    fn a_species_that_shows_three_types_an_unknown_species_and_a_missing_row_are_refusals() {
        let slots = [Some(0), Some(1), None];
        let own = side("p1", &[mon("aaa"), mon("bbb")], slots, 2);
        let three = side("p2", &[mon("ccc")], [Some(0), None, None], 2);
        match matchup_of(RESERVED, 0, &own, &three, &[0, 1]) {
            Err(Fail::Refuse(Class::GameData, m)) => {
                assert_eq!(m.as_str(), "'ccc' shows more than 2 types");
            }
            other => panic!("{other:?}"),
        }
        let strange = side("p2", &[mon("zzz")], [Some(0), None, None], 2);
        match matchup_of(RESERVED, 0, &own, &strange, &[0, 1]) {
            Err(Fail::Refuse(Class::GameData, m)) => {
                assert_eq!(m.as_str(), "'zzz' is not a species of the engine data");
            }
            other => panic!("{other:?}"),
        }
        let foes = side("p2", &[mon("bbb")], [Some(0), None, None], 2);
        // An actor outside the roster, a move outside the chart and a slot that holds no roster entry.
        assert!(matches!(
            matchup_of(RESERVED, 9, &own, &foes, &[0, 1]),
            Err(Fail::Crash)
        ));
        assert!(matches!(
            matchup_of(RESERVED + 40, 0, &own, &foes, &[0, 1]),
            Err(Fail::Crash)
        ));
        let hollow = side("p2", &[], [Some(0), None, None], 2);
        assert!(matches!(
            matchup_of(RESERVED, 0, &own, &hollow, &[0, 1]),
            Err(Fail::Crash)
        ));
        assert!(matches!(
            matchup_of(RESERVED, 0, &own, &foes, &[0, 7]),
            Err(Fail::Crash)
        ));
    }

    fn recent_row(mon: &Mon, turn: i64, config: Config) -> Res<std::vec::Vec<f32>> {
        let vocab = empty_vocab();
        let encoder = Encoder::new(&vocab, config, &[], &[], None).unwrap();
        let mut row = std::vec![9.0; RECENT_MON_NUM];
        encoder.recent_num(mon, turn, &mut row)?;
        Ok(row)
    }

    fn raw(words: &str) -> Id {
        crate::reducer::text::put::<{ crate::reducer::text::ID_BYTES }>(words, Field::Id).unwrap()
    }

    #[test]
    fn recent_numbers_are_in_the_units_a_pokemons_side_shows() {
        let recent = crate::reducer::state::Recent {
            active_turns: 2,
            last_move: None,
            last_target: Some(raw("own:b")),
            last_move_turn: Some(3),
            last_action_turn: Some(4),
            last_action_order: Some(3),
            hp_taken: 50,
            hp_dealt: 10,
            hp_taken_last_turn: 100,
            hp_dealt_last_turn: 20,
            protect_streak: 2,
            stall_turn: None,
        };
        let config = ported(false, false, true, 4);
        let (exact, percent) = (500.0, 100.0);
        let want = |taken: f64, dealt: f64, target: usize| {
            let mut row = std::vec![
                single(2.0 / 100.0),
                single(2.0 / 100.0),
                1.0,
                single(1.0 / 100.0),
                single(3.0 / 8.0),
                single(50.0 / taken),
                single(100.0 / taken),
                single(10.0 / dealt),
                single(20.0 / dealt),
                single(2.0 / 4.0),
            ];
            let mut flags = std::vec![0.0; 6];
            flags[target] = 1.0;
            row.extend(flags);
            row
        };
        let own = Mon {
            own: true,
            recent,
            ..mon("aaa")
        };
        assert_eq!(
            recent_row(&own, 5, config).unwrap(),
            want(exact, percent, 1)
        );
        let foe = Mon {
            own: false,
            recent: crate::reducer::state::Recent {
                last_target: Some(raw("opponent:c")),
                ..recent
            },
            ..mon("aaa")
        };
        assert_eq!(
            recent_row(&foe, 5, config).unwrap(),
            want(percent, exact, 5)
        );
        // Nothing has happened: every number is zero.
        let idle = recent_row(&mon("aaa"), 5, config).unwrap();
        assert_eq!(idle, std::vec![0.0; RECENT_MON_NUM]);
    }

    #[test]
    fn a_recent_target_that_names_no_position_is_a_refusal() {
        let config = ported(false, false, true, 4);
        for bad in [
            "own:d",
            "own:",
            "own:ab",
            "owner:a",
            "own",
            "opponent:A",
            "",
        ] {
            let recent = crate::reducer::state::Recent {
                last_target: Some(raw(bad)),
                ..Default::default()
            };
            let held = Mon {
                recent,
                ..mon("aaa")
            };
            match recent_row(&held, 1, config) {
                Err(Fail::Refuse(Class::Encoding, m)) => {
                    assert_eq!(
                        m.as_str(),
                        "a recent last_target names no position",
                        "{bad}"
                    );
                }
                other => panic!("{bad}: {other:?}"),
            }
        }
        // An age that overflows is no number: the reference's own arithmetic has no such bound, so it is a crash here.
        let recent = crate::reducer::state::Recent {
            last_move_turn: Some(i64::MIN),
            ..Default::default()
        };
        let held = Mon {
            recent,
            ..mon("aaa")
        };
        assert!(matches!(recent_row(&held, 5, config), Err(Fail::Crash)));
    }

    #[test]
    fn conditions_that_share_a_bucket_add_in_name_order_as_binary64() {
        let vocab = empty_vocab();
        let buckets: [(&str, u32); 3] = [("a", 0), ("b", 1), ("c", 0)];
        let config = ported(false, false, true, 2);
        let encoder = Encoder::new(&vocab, config, &[], &buckets, None).unwrap();
        let since = |began: Option<i64>| -> Res<f64> { Ok(flt(5 - began.unwrap_or(5)) / 100.0) };
        let began = [(id("c"), 1), (id("a"), 3), (id("b"), 2)];
        let mut part = [9.0; 2];
        encoder.began_spread(&began, &since, &mut part).unwrap();
        assert_eq!(
            part.map(f32::to_bits),
            [single(2.0 / 100.0 + 4.0 / 100.0), single(3.0 / 100.0)].map(f32::to_bits)
        );
        // No condition: the part is left as the field row had it.
        let mut part = [0.5; 2];
        encoder.began_spread(&[], &since, &mut part).unwrap();
        assert_eq!(part.map(f32::to_bits), [0.5f32; 2].map(f32::to_bits));
        // A part with no bucket is a crash, not a division by zero.
        let mut narrow: [f32; 0] = [];
        assert!(matches!(
            encoder.began_spread(&began, &since, &mut narrow),
            Err(Fail::Crash)
        ));
    }

    // ---- the option of step A3d ----

    const SLOT_MOVES: &[&str] = &["wish"];
    const FUTURE_MOVES: &[&str] = &["futuresight"];
    const SLOT_IDS: &[SlotCondition<'static>] = &[
        SlotCondition {
            id: "wish",
            moves: SLOT_MOVES,
            residual_turns: 2,
        },
        SlotCondition {
            id: "futuremove",
            moves: FUTURE_MOVES,
            residual_turns: 3,
        },
    ];
    const TWICE: &[SlotCondition<'static>] = &[
        SlotCondition {
            id: "wish",
            moves: SLOT_MOVES,
            residual_turns: 2,
        },
        SlotCondition {
            id: "wish",
            moves: FUTURE_MOVES,
            residual_turns: 3,
        },
    ];
    const NOT_ASCII: &[SlotCondition<'static>] = &[SlotCondition {
        id: "w\u{ed}sh",
        moves: SLOT_MOVES,
        residual_turns: 2,
    }];

    fn history_data(slots: &'static [SlotCondition<'static>], max: i64) -> HistoryData<'static> {
        const NO_IDS: &[&str] = &[];
        HistoryData {
            stall_moves: &["protect"],
            ally_side_moves: NO_IDS,
            stall_counter: StallCounter {
                start: 3,
                factor: 3,
                max,
            },
            action_source_ids: NO_IDS,
            external_action_source_ids: NO_IDS,
            eat_tags: &["eat"],
            steal_eat_tags: NO_IDS,
            gem_tags: NO_IDS,
            direct_end_items: NO_IDS,
            eaten_berries: NO_IDS,
            last_item_restorer_ids: NO_IDS,
            last_item_taker_ids: NO_IDS,
            item_use_source_ids: NO_IDS,
            slot_conditions: slots,
            null_cant_reasons: &["recharge"],
            protect_breaker_moves: NO_IDS,
            volatile_not_copied: NO_IDS,
            shed_tail_copies: NO_IDS,
            smart_target_moves: NO_IDS,
            multiaccuracy_moves: &[],
            field_activations: &[],
            protocol_starts: &[],
            volatile_overwrites: &[],
            field_removals: &[],
        }
    }

    fn history_config(slots: usize) -> Config {
        Config::new(4, 5, 4, 6, 4, 500.0, 100.0)
            .unwrap()
            .with_options(Options {
                history_facts: true,
                ..Options::default()
            })
            .unwrap()
            .with_history_slots(slots)
    }

    fn name_of(text: &str) -> crate::reducer::text::Name {
        let mut name = crate::reducer::text::Name::new();
        core::fmt::Write::write_str(&mut name, text).unwrap();
        name
    }

    fn named_mon(name: &str) -> Mon {
        Mon {
            name: Some(name_of(name)),
            ..mon("aaa")
        }
    }

    #[test]
    fn history_facts_adds_its_columns_to_the_layout_and_needs_the_slot_count() {
        let base = Layout::of(&ported(false, false, false, 5)).unwrap();
        let with = Layout::of(&history_config(2)).unwrap();
        assert_eq!(with.mon_cat, base.mon_cat + HISTORY_MON_CAT);
        assert_eq!(with.mon_num, base.mon_num + HISTORY_MON_NUM + 4);
        assert_eq!(with.field_cat, base.field_cat + HISTORY_FIELD_CAT);
        assert_eq!(with.field_num, base.field_num + 2 + 2 * 3 * 2);
        assert_eq!(
            (with.cand_cat, with.cand_num, with.cand_tok),
            (base.cand_cat, base.cand_num, base.cand_tok)
        );
        assert_eq!((HISTORY_MON_CAT, HISTORY_MON_NUM), (3, 20));
        let none = Config {
            history_slots: None,
            ..history_config(2)
        };
        assert_eq!(
            Layout::of(&none).unwrap_err(),
            BadConfig("history_facts needs the slot condition count of the history data")
        );
        // The slot count means nothing to an encoder without the option.
        let unused = ported(false, false, false, 5).with_history_slots(9);
        assert_eq!(Layout::of(&unused).unwrap(), base);
        // The history columns follow those of recent_history.
        let both = Config {
            options: Options {
                recent_history: true,
                ..history_config(2).options
            },
            ..history_config(2)
        };
        let recent = Layout::of(&ported(false, false, true, 5)).unwrap();
        let combined = Layout::of(&both).unwrap();
        assert_eq!(combined.mon_cat, recent.mon_cat + HISTORY_MON_CAT);
        assert_eq!(combined.mon_num, recent.mon_num + HISTORY_MON_NUM + 4);
        assert_eq!(combined.field_num, recent.field_num + 2 + 2 * 3 * 2);
    }

    #[test]
    fn a_history_encoder_checks_the_data_it_reads() {
        let data = history_data(SLOT_IDS, 729);
        let vocab = Vocab {
            history: Some(&data),
            ..empty_vocab()
        };
        assert!(Encoder::new(&vocab, history_config(2), &[], &[], None).is_ok());
        assert_eq!(
            Encoder::new(&empty_vocab(), history_config(2), &[], &[], None).unwrap_err(),
            BadConfig("history_facts needs the history facts data of this pin")
        );
        assert_eq!(
            Encoder::new(&vocab, history_config(3), &[], &[], None).unwrap_err(),
            BadConfig("the slot condition count is not the history data's")
        );
        let zero = history_data(SLOT_IDS, 0);
        let vocab = Vocab {
            history: Some(&zero),
            ..empty_vocab()
        };
        assert_eq!(
            Encoder::new(&vocab, history_config(2), &[], &[], None).unwrap_err(),
            BadConfig("the stall counter's maximum is not positive")
        );
        for (slots, count) in [(TWICE, 2), (NOT_ASCII, 1)] {
            let data = history_data(slots, 729);
            let vocab = Vocab {
                history: Some(&data),
                ..empty_vocab()
            };
            assert_eq!(
                Encoder::new(&vocab, history_config(count), &[], &[], None).unwrap_err(),
                BadConfig("a slot condition id is not unique ASCII")
            );
        }
    }

    #[test]
    fn the_facts_are_the_reducers_or_every_fact_is_unknown() {
        let data = history_data(SLOT_IDS, 729);
        let state = State::new("p1");
        let held = pair(&Side::new("p1"), &Side::new("p2"));
        let sides = view(&held);
        let config = history_config(2);
        let plain = input(&state, sides);
        assert!(matches!(
            Encoder::hist(&ported(false, false, false, 4), &plain),
            Ok(Hist::Off)
        ));
        match Encoder::hist(&config, &plain) {
            Err(Fail::Refuse(Class::Encoding, m)) => {
                assert_eq!(
                    m.as_str(),
                    "history_facts needs the history facts of the reduced state"
                );
            }
            other => panic!("{other:?}"),
        }
        let fresh = HistoryReader::new(0, &data).unwrap();
        let with = Input {
            history: Some(&fresh),
            ..plain
        };
        assert!(matches!(Encoder::hist(&config, &with), Ok(Hist::Held(_))));
        let mut refused = HistoryReader::new(0, &data).unwrap();
        refused.feed("|turn|x");
        let with = Input {
            history: Some(&refused),
            ..plain
        };
        assert!(matches!(Encoder::hist(&config, &with), Ok(Hist::Refused)));
        let mut full = HistoryReader::new(0, &data).unwrap();
        full.feed(&std::format!("|switch|p1a: {}|x", "n".repeat(100)));
        let with = Input {
            history: Some(&full),
            ..plain
        };
        assert!(matches!(Encoder::hist(&config, &with), Err(Fail::Cap(_))));
    }

    /// The history columns of one Pokemon token (categories, numbers) as `history_mon` writes them.
    fn history_tail(
        encoder: &Encoder<'_>,
        hist: &Hist<'_>,
        own: bool,
        (side, r, mon): (&Side, usize, &Mon),
    ) -> (std::vec::Vec<i64>, std::vec::Vec<f32>) {
        let layout = encoder.layout();
        let mut cat = std::vec![7_i64; layout.mon_cat];
        let mut num = std::vec![7.0_f32; layout.mon_num];
        let mut out = Out {
            mon_cat: &mut cat,
            mon_num: &mut num,
            field_cat: &mut [],
            field_num: &mut [],
            cand_cat: &mut [],
            cand_tok: &mut [],
            team_tok: &mut [],
            pending: &mut [],
            cand_num: &mut [],
            thr_idx: &mut [],
            thr_cat: &mut [],
            thr_num: &mut [],
            foe_idx: &mut [],
            foe_cat: &mut [],
            foe_num: &mut [],
        };
        encoder
            .history_mon(hist, own, (side, r, mon), &mut out, 0)
            .unwrap();
        (
            cat[layout.mon_cat - HISTORY_MON_CAT..].to_vec(),
            num[layout.mon_num - HISTORY_MON_NUM - 4..].to_vec(),
        )
    }

    #[test]
    fn a_pokemon_reads_the_facts_of_its_position_and_its_roster_entry() {
        let data = history_data(SLOT_IDS, 729);
        let mut reader = HistoryReader::new(0, &data).unwrap();
        for line in [
            "|switch|p1a: A|x",
            "|switch|p2a: B|y",
            "|turn|1",
            "|move|p1a: A|Wish|p1a: A",
            "|-fail|p1a: A",
            "|move|p1a: A|Wish|p1a: A",
            "|move|p2a: B|Wish|p2a: B",
            "|cant|p2a: B|recharge",
            "|upkeep",
            "|turn|2",
        ] {
            reader.feed(line);
        }
        let facts = reader.facts().unwrap().unwrap();
        let vocab = Vocab {
            items: &["leftovers"],
            moves: &["tackle", "wish"],
            history: Some(&data),
            ..empty_vocab()
        };
        let encoder = Encoder::new(&vocab, history_config(2), &[0, 0], &[], None).unwrap();
        let hist = Hist::Held(facts);
        let in_play = side("p1", &[named_mon("A")], [Some(0), None, None], 1);
        let mon_a = *in_play.roster.get(0).unwrap();
        let (cat, num) = history_tail(&encoder, &hist, true, (&in_play, 0, &mon_a));
        assert_eq!(cat, [KNOWN, KNOWN, NONE]);
        // two move actions over turn_scale, the wish flags and the known-moves flag follow
        assert_eq!(num[0].to_bits(), single(2.0 / 100.0).to_bits());
        assert_eq!(num[1].to_bits(), 0.0_f32.to_bits());
        assert_eq!(num[3].to_bits(), 0.0_f32.to_bits());
        assert_eq!(num[16].to_bits(), 1.0_f32.to_bits());
        assert_eq!(num[num.len() - 1].to_bits(), 0.0_f32.to_bits());
        // a Pokemon on the bench has its roster entry and no position
        let bench = side("p1", &[named_mon("A")], [None, None, None], 1);
        let on_bench = *bench.roster.get(0).unwrap();
        let (cat, num) = history_tail(&encoder, &hist, true, (&bench, 0, &on_bench));
        assert_eq!(cat, [NONE, KNOWN, NONE]);
        assert!(num.iter().all(|v| v.to_bits() == 0.0_f32.to_bits()));
        // a name the facts do not know, in a position the facts do
        let stranger = side("p1", &[named_mon("Z")], [Some(0), None, None], 1);
        let unlisted = *stranger.roster.get(0).unwrap();
        let (cat, num) = history_tail(&encoder, &hist, true, (&stranger, 0, &unlisted));
        assert_eq!(cat, [UNKNOWN, NONE, NONE]);
        assert!(num.iter().all(|v| v.to_bits() == 0.0_f32.to_bits()));
        // a Pokemon with no name at all
        let nameless = side("p1", &[mon("aaa")], [Some(0), None, None], 1);
        let unnamed = *nameless.roster.get(0).unwrap();
        let (cat, _) = history_tail(&encoder, &hist, true, (&nameless, 0, &unnamed));
        assert_eq!(cat, [UNKNOWN, NONE, NONE]);
        // a position the facts have not seen occupied
        let other = side("p1", &[named_mon("A")], [None, Some(0), None], 2);
        let moved = *other.roster.get(0).unwrap();
        let (cat, _) = history_tail(&encoder, &hist, true, (&other, 0, &moved));
        assert_eq!(cat, [UNKNOWN, KNOWN, NONE]);
        // the opponent's Pokemon: no moves used are known
        let foe_side = side("p2", &[named_mon("B")], [Some(0), None, None], 1);
        let foe = *foe_side.roster.get(0).unwrap();
        let (cat, num) = history_tail(&encoder, &hist, false, (&foe_side, 0, &foe));
        assert_eq!(cat, [KNOWN, KNOWN, NONE]);
        assert_eq!(num[16].to_bits(), 0.0_f32.to_bits());
        // a reader that refused a line: every fact unknown, every number zero
        let (cat, num) = history_tail(&encoder, &Hist::Refused, true, (&in_play, 0, &mon_a));
        assert_eq!(cat, [UNKNOWN; 3]);
        assert!(num.iter().all(|v| v.to_bits() == 0.0_f32.to_bits()));
        // no option, no columns
        let (_, num) = history_tail(&encoder, &Hist::Off, true, (&in_play, 0, &mon_a));
        assert!(num.iter().all(|v| v.to_bits() == 0.0_f32.to_bits()));
        // the field token: faints over max_team, then the pending wish by sorted id
        let mut field = std::vec![7.0_f32; 2 + 12];
        encoder.history_field(facts, &mut field).unwrap();
        assert_eq!(field[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(field[1].to_bits(), 0.0_f32.to_bits());
        // futuremove sorts before wish: the own position a holds wish in the second column
        assert_eq!(field[2 + 1].to_bits(), single(1.0 / 100.0).to_bits());
        assert_eq!(field[2].to_bits(), 7.0_f32.to_bits());
        let mut narrow = std::vec![0.0_f32; 3];
        assert!(matches!(
            encoder.history_field(facts, &mut narrow),
            Err(Fail::Crash)
        ));
    }
}
