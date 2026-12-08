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
//! **Options (step A3b).** [`Config`] carries the encoder [`Options`] and [`Layout`] derives the width of each column
//! table from them. The options' own columns (`candidate_matchup`, `candidate_target`, `recent_history`,
//! `exact_volatiles`, `history_facts`, `candidate_features`, `opponent_sheet`) are not here yet: an option set that
//! needs them is refused when the encoder is built ([`BadConfig`], [`Options::refusal`]), so the encoder reads the
//! option-less layout only. The value-only encoding ([`Input::value_only`], ADR-026 erratum E2 decision 7) is here.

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
pub mod options;
pub mod sha256;

use core::cmp::Ordering;
use core::fmt;

use crate::error::Field;
use crate::fixed::FixedVec;
use crate::reducer::Vocab;
use crate::reducer::state::{Mon, Side, State};
use crate::reducer::text::{Id, Msg, Repr};

use choice::{Parsed, Slot};
pub use options::{FeatureSet, FeatureSetId, Options};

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
/// The stat names of the `stats` object, in the order of `stat_*` (`STAT_NAMES`).
pub const STAT_NAMES: [&str; 5] = ["atk", "def", "spa", "spd", "spe"];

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
        })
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
        Ok(Layout {
            mon_cat: MON_CAT_BASE + config.max_moves,
            mon_num: MON_NUM_BASE + config.max_moves + config.volatile_buckets,
            field_cat: FIELD_CAT,
            field_num: 2 + 3 * config.condition_buckets,
            cand_cat: CAND_CAT,
            cand_num: 0,
            cand_tok: CAND_TOK,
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
}

/// The parts of the player's last `|request|` the encoder reads, as the driver parsed them (the core has no JSON
/// parser): the `ident` of each `side.pokemon` entry and, per `active` entry, the id of each move.
#[derive(Clone, Copy, Debug)]
pub struct Request<'a> {
    pub idents: &'a [&'a str],
    pub moves: &'a [&'a [&'a str]],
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
    /// The query carries a non-null `candidate_features`: this encoder reads none, so it refuses.
    pub features_sent: bool,
    /// The query carries a non-null `opponent_sheet`: this encoder reads none, so it refuses.
    pub sheet_sent: bool,
    /// `encode(query, value_only=True)`: the state alone, no candidates and no rows (a query that carries any is
    /// refused).
    pub value_only: bool,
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

/// What a candidate refers to in the player's last request.
struct Asked {
    /// The token of `side.pokemon[i]`.
    order: FixedVec<usize, MAX_REQUEST_POKEMON>,
    /// Per active slot, the engine move indices.
    moves: FixedVec<FixedVec<i64, MAX_REQUEST_MOVES>, MAX_REQUEST_ACTIVES>,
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
}

impl<'a> Encoder<'a> {
    /// An encoder over `vocab`.
    ///
    /// # Errors
    /// [`BadConfig`] when `base_pp` is not aligned with the moves or the options are not taken ([`Layout::of`]).
    pub fn new(
        vocab: &'a Vocab<'a>,
        config: Config,
        base_pp: &'a [i64],
        buckets: &'a [(&'a str, u32)],
    ) -> Result<Self, BadConfig> {
        if base_pp.len() != vocab.moves.len() {
            return Err(BadConfig("move_base_pp"));
        }
        Ok(Encoder {
            vocab,
            config,
            layout: Layout::of(&config)?,
            base_pp,
            buckets,
        })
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
        self.field(input, out)?;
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
        if input.features_sent {
            return refuse(
                Class::Encoding,
                format_args!("the query carries candidate_features this encoder does not read"),
            );
        }
        if input.sheet_sent {
            return refuse(
                Class::Encoding,
                format_args!("the query carries opponent_sheet this encoder does not read"),
            );
        }
        let candidates = input.candidates.len();
        let (cand_cat, cand_tok) = (self.layout.cand_cat, self.layout.cand_tok);
        if out.cand_cat.len() < candidates * SLOTS * cand_cat
            || out.cand_tok.len() < candidates * SLOTS * cand_tok
            || out.team_tok.len() < candidates * self.config.max_picks
            || out.pending.len() < candidates
        {
            return Err(Fail::Cap(Field::Buffer));
        }
        for (i, candidate) in input.candidates.iter().enumerate() {
            self.candidate(candidate, &asked, wanted, i, out)?;
        }
        self.assemble(input, out, preview, candidates)
    }

    // ---- the field ----

    fn field(&self, input: &Input<'_>, out: &mut Out<'_>) -> Res {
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
        Ok(Asked { order, moves })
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

    fn candidate(
        &self,
        candidate: &Candidate<'_>,
        asked: &Asked,
        wanted: &str,
        index: usize,
        out: &mut Out<'_>,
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
                for (slot, action) in slots.iter().enumerate() {
                    self.slot_action(slot, action, asked, cat, tok)?;
                }
            }
        }
        Ok(())
    }

    fn slot_action(
        &self,
        slot: usize,
        action: &Slot,
        asked: &Asked,
        cat: &mut [i64],
        tok: &mut [i64],
    ) -> Res {
        let cat = cat
            .get_mut(slot * self.layout.cand_cat..(slot + 1) * self.layout.cand_cat)
            .ok_or(Fail::Crash)?;
        let tok = tok
            .get_mut(slot * self.layout.cand_tok..(slot + 1) * self.layout.cand_tok)
            .ok_or(Fail::Crash)?;
        match *action {
            Slot::Pass => Ok(()),
            Slot::Switch(to) => {
                *cat.get_mut(0).ok_or(Fail::Crash)? = 2;
                *tok.get_mut(0).ok_or(Fail::Crash)? = Self::token(asked, slot + 1)?;
                *tok.get_mut(1).ok_or(Fail::Crash)? = Self::token(asked, usize::from(to))?;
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
                Ok(())
            }
        }
    }

    // ---- the tokens ----

    fn assemble(
        &self,
        input: &Input<'_>,
        out: &mut Out<'_>,
        preview: bool,
        candidates: usize,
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
        let ok = finite(out.mon_num.get(..rows * num_width).unwrap_or(&[]))
            && finite(out.field_num.get(..self.layout.field_num).unwrap_or(&[]))
            && finite(out.pending.get(..candidates).unwrap_or(&[]));
        if !ok {
            return refuse(Class::Encoding, format_args!("{NOT_FINITE}"));
        }
        Ok(Shape {
            preview,
            n_own: own.roster.len(),
            rows,
            candidates,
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
        let shown: &[Id] = match &mon.moves_own {
            Some(list) if mon.own => list.as_slice(),
            _ => mon.moves_revealed.as_slice(),
        };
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
        Ok(())
    }

    fn mon_num(&self, mon: &Mon, _turn: i64, row: &mut [f32]) -> Res {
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
            recent_history: true,
            ..Options::default()
        };
        let refused = config.with_options(options).unwrap_err();
        assert_eq!(
            refused,
            BadConfig("encoder option recent_history is not ported by the native encoder yet")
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
            history: None,
        };
        let built = Encoder::new(&vocab, forced, &[], &[]);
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
            history: None,
        };
        let config = Config::new(4, 4, 4, 6, 4, 500.0, 100.0).unwrap();
        let encoder = Encoder::new(&vocab, config, &[], &[]).unwrap();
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
                sheet_sent,
                value_only: true,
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
}
