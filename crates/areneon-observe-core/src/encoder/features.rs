//! The `candidate_features` rows of `probe-damage/1`, `/2` and `probe-outcome/1` as the encoder reads them
//! (`ml/areneon_ml/model/features.py`, ADR-033 steps A5b and A6). The rows are values the TS probe service computed on the assumed opponent sets; this module
//! only turns them into the columns the reference writes, with the reference's refusals in its order. A row that the
//! probe could not answer carries its closed reason, never a guess; no game rule is written here: which move parts
//! need a row is decided by the engine data's move categories and the request's target types.
//!
//! Every value is the reference's binary64 operation on the same operands (an integer share in parts per million over
//! `10^6`, a priority over 8, a count of rolls over 16), rounded once into a `float32` by the caller's write.

use super::{Class, Fail, NONE, RESERVED, Res, SLOTS, refuse};
use crate::error::Field;
use crate::fixed::FixedVec;

/// The contract's bound on `rows` (`maxItems`).
pub const MAX_FEATURE_ROWS: usize = 128;
/// The contract's bound on `threats`.
pub const MAX_THREATS: usize = 512;
/// The contract's bound on `speeds`.
pub const MAX_SPEEDS: usize = 128;
/// The contract's bound on `own_priorities`.
pub const MAX_OWN_PRIORITIES: usize = 128;
/// The contract's bound on `foe_priorities`.
pub const MAX_FOE_PRIORITIES: usize = 128;
/// The contract's bound on `outcomes`.
pub const MAX_OUTCOMES: usize = 1024;

/// Branches of one move part: the switch branch and up to four move branches (the reviewed record's ceiling).
pub const MAX_BRANCHES: usize = 5;
/// Numbers of a damage row per foe location: mean, max, min, the known flag and the rolls.
pub const NUMBERS: usize = 5;
/// Numbers of a threat row: a damage row's, then its foe move's priority.
pub const THREAT_NUMBERS: usize = NUMBERS + 1;
/// Pooled outcome numbers per foe location: mean, minimum and the known flag.
pub const POOLED: usize = 3;
/// Categories per foe location of a part's pooled outcome: its kind and its precondition.
pub const POOLED_CATS: usize = 2;
/// Parts per million: `mean_ppm`, `max_ppm` and `min_ppm` are shares of this.
pub const PPM: f64 = 1_000_000.0;
/// The probe's rolls per damage vector.
pub const OHKO_ROLLS: f64 = 16.0;
/// A priority is read as its key over this.
pub const PRIORITY_SCALE: f64 = 8.0;
/// The request target types that hit every foe or a random one (`FOE_SPREAD_TARGET_TYPES`).
pub const FOE_SPREAD_TARGET_TYPES: [&str; 3] = ["allAdjacent", "allAdjacentFoes", "randomNormal"];

/// The columns a move part's `outcomes` block adds to the categories of a candidate slot.
pub const OUTCOME_CATS: usize = POOLED_CATS * SLOTS + 2 * MAX_BRANCHES;
/// The numbers a move part's `outcomes` block adds to a candidate slot.
pub const OUTCOME_NUMS: usize = POOLED * SLOTS + 2 * MAX_BRANCHES;

/// The closed reasons of an unsupported row (the contract's enums in their order; `history_unknown` last).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    QueryKind,
    RandomEffect,
    ScenarioRuleTable,
    Unqueueable,
    FractionalPriority,
    HistoryUnknown,
}

impl Reason {
    /// The reasons' names, in the reference's `ALL_REASONS_OUTCOME` order.
    pub const NAMES: [&'static str; 6] = [
        "query_kind",
        "random_effect",
        "scenario_rule_table",
        "unqueueable",
        "fractional_priority",
        "history_unknown",
    ];

    /// The reason named `name`.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "query_kind" => Some(Reason::QueryKind),
            "random_effect" => Some(Reason::RandomEffect),
            "scenario_rule_table" => Some(Reason::ScenarioRuleTable),
            "unqueueable" => Some(Reason::Unqueueable),
            "fractional_priority" => Some(Reason::FractionalPriority),
            "history_unknown" => Some(Reason::HistoryUnknown),
            _ => None,
        }
    }

    /// The position among all six reasons (`ALL_REASONS_OUTCOME.index`), or among the five of the damage sets
    /// (`ALL_REASONS.index`, `outcome` false): `history_unknown` is `probe-outcome/1`'s alone, and the reference
    /// raises a `RowError` for it under another set (a crash).
    fn all_index(self, outcome: bool) -> Res<i64> {
        match self {
            Reason::QueryKind => Ok(0),
            Reason::RandomEffect => Ok(1),
            Reason::ScenarioRuleTable => Ok(2),
            Reason::Unqueueable => Ok(3),
            Reason::FractionalPriority => Ok(4),
            Reason::HistoryUnknown if outcome => Ok(5),
            Reason::HistoryUnknown => Err(Fail::Crash),
        }
    }

    /// The position among the four reasons of a damage row and an outcome (`REASONS_OUTCOME.index`), or among the
    /// three of the damage sets (`REASONS.index`, `outcome` false): the reference raises a `RowError` for another
    /// (a crash), which the contract's enums rule out.
    fn damage_index(self, outcome: bool) -> Res<i64> {
        match self {
            Reason::QueryKind => Ok(0),
            Reason::RandomEffect => Ok(1),
            Reason::ScenarioRuleTable => Ok(2),
            Reason::HistoryUnknown if outcome => Ok(3),
            Reason::HistoryUnknown | Reason::Unqueueable | Reason::FractionalPriority => {
                Err(Fail::Crash)
            }
        }
    }
}

/// A row's answer: its values, or the closed reason the probe gave none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Answer<T> {
    Computed(T),
    Unsupported(Reason),
}

/// The probe's exact rolls of one damage row, as integers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Damage {
    pub mean_ppm: i64,
    pub max_ppm: i64,
    pub min_ppm: i64,
    /// The probe's count of the 16 rolls that reach the target's hit points, `None` when it gives none.
    pub ohko_rolls: Option<i64>,
}

/// One `rows` entry: an own move part against one opposing target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DamageRow {
    pub slot: i64,
    /// The move's position in the request, 1-based.
    pub index: i64,
    pub target: i64,
    pub mega: bool,
    pub answer: Answer<Damage>,
}

/// The order of two actions as the engine speeds them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Relation {
    OwnFirst,
    Tie,
    FoeFirst,
}

impl Relation {
    /// The relation named `name`.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "own_first" => Some(Relation::OwnFirst),
            "tie" => Some(Relation::Tie),
            "foe_first" => Some(Relation::FoeFirst),
            _ => None,
        }
    }

    const fn index(self) -> i64 {
        match self {
            Relation::OwnFirst => 0,
            Relation::Tie => 1,
            Relation::FoeFirst => 2,
        }
    }
}

/// One `threats` entry: what a foe's revealed damaging move does to an own Pokemon.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThreatRow<'a> {
    pub own: i64,
    pub mega: bool,
    pub foe: i64,
    pub name: &'a str,
    pub answer: Answer<Damage>,
}

/// One `speeds` entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeedRow {
    pub own: i64,
    pub mega: bool,
    pub foe: i64,
    pub answer: Answer<Relation>,
}

/// One `own_priorities` entry: the engine's priority key of an own move part.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OwnPriorityRow {
    pub slot: i64,
    pub index: i64,
    pub mega: bool,
    pub answer: Answer<i64>,
}

/// One `foe_priorities` entry: the engine's priority key of a revealed move of a foe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FoePriorityRow<'a> {
    pub foe: i64,
    pub name: &'a str,
    pub answer: Answer<i64>,
}

/// Whether a move's precondition passes, fails or holds with a chance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Precondition {
    #[default]
    Passes,
    Fails,
    Chance,
}

impl Precondition {
    /// The precondition named `name`.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "passes" => Some(Precondition::Passes),
            "fails" => Some(Precondition::Fails),
            "chance" => Some(Precondition::Chance),
            _ => None,
        }
    }

    const fn index(self) -> i64 {
        match self {
            Precondition::Passes => 0,
            Precondition::Fails => 1,
            Precondition::Chance => 2,
        }
    }
}

/// The opposing action of an outcome branch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Switch,
    Move,
}

/// The values of a computed outcome row the encoder reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Success {
    pub precondition: Precondition,
    pub success_ppm: i64,
}

/// One `outcomes` entry: an own move part against one opposing-action branch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutcomeRow<'a> {
    pub slot: i64,
    pub index: i64,
    pub target: i64,
    pub mega: bool,
    pub action: Action,
    pub foe_move: Option<&'a str>,
    pub assumed: bool,
    pub answer: Answer<Success>,
}

/// The key of an own move part: slot, move position, target and the Mega flag.
pub type PartKey = (i64, i64, i64, bool);

impl OutcomeRow<'_> {
    /// The part this branch belongs to.
    #[must_use]
    pub const fn part(&self) -> PartKey {
        (self.slot, self.index, self.target, self.mega)
    }

    fn same_branch(&self, other: &Self) -> bool {
        self.part() == other.part()
            && self.action == other.action
            && self.foe_move.unwrap_or("") == other.foe_move.unwrap_or("")
    }
}

/// The `candidate_features` of one query as the driver read them. The five arrays are `None` when the query lacks
/// them (a `probe-outcome/1` query must carry all five).
#[derive(Clone, Copy, Debug)]
pub struct Features<'a> {
    pub feature_set: &'a str,
    pub hash: &'a str,
    pub rows: &'a [DamageRow],
    pub threats: Option<&'a [ThreatRow<'a>]>,
    pub speeds: Option<&'a [SpeedRow]>,
    pub own_priorities: Option<&'a [OwnPriorityRow]>,
    pub foe_priorities: Option<&'a [FoePriorityRow<'a>]>,
    pub outcomes: Option<&'a [OutcomeRow<'a>]>,
}

/// An integer share or count as the reference's `float` division by `scale`.
#[allow(clippy::cast_precision_loss)] // the reference's int / float is this binary64 conversion
fn over(value: i64, scale: f64) -> f64 {
    value as f64 / scale
}

/// `rows_of.numbers`: the five numbers of a row, zeros for no row and for an unsupported one.
#[must_use]
pub fn numbers(row: Option<&DamageRow>) -> [f64; NUMBERS] {
    match row.map(|r| r.answer) {
        Some(Answer::Computed(damage)) => damage_numbers(damage),
        _ => [0.0; NUMBERS],
    }
}

/// The five numbers of a computed damage answer.
#[must_use]
pub fn damage_numbers(damage: Damage) -> [f64; NUMBERS] {
    let (known, rolls) = match damage.ohko_rolls {
        None => (0.0, 0.0),
        Some(count) => (1.0, over(count, OHKO_ROLLS)),
    };
    [
        over(damage.mean_ppm, PPM),
        over(damage.max_ppm, PPM),
        over(damage.min_ppm, PPM),
        known,
        rolls,
    ]
}

/// `rows_of.category(row, outcome)`: NONE for no row, computed, or the reason's learned category. `outcome` is
/// whether the set is `probe-outcome/1`, the only one with the reason `history_unknown`.
///
/// # Errors
/// [`Fail::Crash`] for a reason the set's damage row cannot have (the reference's `RowError`).
pub fn category(row: Option<&DamageRow>, outcome: bool) -> Res<i64> {
    match row.map(|r| r.answer) {
        None => Ok(NONE),
        Some(Answer::Computed(_)) => Ok(RESERVED),
        Some(Answer::Unsupported(reason)) => Ok(RESERVED + 1 + reason.damage_index(outcome)?),
    }
}

/// `rows_of.probe_category(row, outcome)` of a threat or priority answer.
fn probe_category<T>(answer: Answer<T>, outcome: bool) -> Res<i64> {
    match answer {
        Answer::Computed(_) => Ok(RESERVED),
        Answer::Unsupported(reason) => Ok(RESERVED + 1 + reason.all_index(outcome)?),
    }
}

/// The learned category of a threat row.
///
/// # Errors
/// [`Fail::Crash`] for the reason `history_unknown` outside `probe-outcome/1` (the reference's `RowError`).
pub fn threat_category(row: &ThreatRow<'_>, outcome: bool) -> Res<i64> {
    probe_category(row.answer, outcome)
}

/// The learned category of an own or foe priority row.
///
/// # Errors
/// [`Fail::Crash`] as [`threat_category`].
pub fn priority_category(answer: Answer<i64>, outcome: bool) -> Res<i64> {
    probe_category(answer, outcome)
}

/// `rows_of.speed_category(row, outcome)`: one of the relations or the reason's category.
///
/// # Errors
/// [`Fail::Crash`] as [`threat_category`].
pub fn speed_category(row: &SpeedRow, outcome: bool) -> Res<i64> {
    match row.answer {
        Answer::Computed(relation) => Ok(RESERVED + relation.index()),
        Answer::Unsupported(reason) => Ok(RESERVED + 3 + reason.all_index(outcome)?),
    }
}

/// `rows_of.priority_number`: the key over [`PRIORITY_SCALE`], zero when unsupported.
#[must_use]
pub fn priority_number(answer: Answer<i64>) -> f64 {
    match answer {
        Answer::Computed(key) => over(key, PRIORITY_SCALE),
        Answer::Unsupported(_) => 0.0,
    }
}

/// A foe location as a bit of a mask (the locations are 1 to 9).
fn location_bit(location: i64) -> u16 {
    u32::try_from(location)
        .ok()
        .and_then(|shift| 1_u16.checked_shl(shift))
        .unwrap_or(0)
}

/// Whether no row of `rows` repeats `same` of an earlier one.
fn unique<T>(rows: &[T], same: impl Fn(&T, &T) -> bool) -> Res {
    for (at, row) in rows.iter().enumerate() {
        if rows.iter().take(at).any(|earlier| same(earlier, row)) {
            return refuse(
                Class::Encoding,
                format_args!("a candidate_features array lists a row twice"),
            );
        }
    }
    Ok(())
}

/// The rows of one move part's branches, as indices into the outcomes (the switch branch first).
pub type Block = FixedVec<usize, MAX_BRANCHES>;

/// The arrays of a `probe-damage/2` or `probe-outcome/1` query (the four, and the outcomes of the latter), checked as
/// `Arrays.of` checks them.
#[derive(Clone, Copy, Debug)]
pub struct Arrays<'a> {
    pub threats: &'a [ThreatRow<'a>],
    pub speeds: &'a [SpeedRow],
    pub own_priorities: &'a [OwnPriorityRow],
    pub foe_priorities: &'a [FoePriorityRow<'a>],
    pub outcomes: &'a [OutcomeRow<'a>],
    /// The foe locations any row or array names, as a mask of bits 1 to 9.
    pub locations: u16,
}

impl<'a> Arrays<'a> {
    /// `Arrays.of(features)`: every array the set carries present (`outcomes` only for `probe-outcome/1`, where
    /// `with_outcomes` is true), no row twice.
    ///
    /// # Errors
    /// `EncodingError` with the reference's message for a missing array or a row listed twice.
    pub fn of(features: &Features<'a>, with_outcomes: bool) -> Res<Self> {
        let lacks = |name: &str| -> Fail {
            refuse::<()>(
                Class::Encoding,
                format_args!("a {} query lacks the array {name}", features.feature_set),
            )
            .err()
            .unwrap_or(Fail::Crash)
        };
        let threats = features.threats.ok_or_else(|| lacks("threats"))?;
        let speeds = features.speeds.ok_or_else(|| lacks("speeds"))?;
        let own_priorities = features
            .own_priorities
            .ok_or_else(|| lacks("own_priorities"))?;
        let foe_priorities = features
            .foe_priorities
            .ok_or_else(|| lacks("foe_priorities"))?;
        let outcomes = if with_outcomes {
            features.outcomes.ok_or_else(|| lacks("outcomes"))?
        } else {
            &[]
        };
        unique(speeds, |a, b| {
            (a.own, a.mega, a.foe) == (b.own, b.mega, b.foe)
        })?;
        unique(own_priorities, |a, b| {
            (a.slot, a.index, a.mega) == (b.slot, b.index, b.mega)
        })?;
        unique(foe_priorities, |a, b| (a.foe, a.name) == (b.foe, b.name))?;
        unique(threats, |a, b| {
            (a.own, a.mega, a.foe, a.name) == (b.own, b.mega, b.foe, b.name)
        })?;
        unique(outcomes, OutcomeRow::same_branch)?;
        let mut locations = 0_u16;
        for row in features.rows {
            locations |= location_bit(row.target);
        }
        for row in threats {
            locations |= location_bit(row.foe);
        }
        for row in speeds {
            locations |= location_bit(row.foe);
        }
        for row in foe_priorities {
            locations |= location_bit(row.foe);
        }
        Ok(Arrays {
            threats,
            speeds,
            own_priorities,
            foe_priorities,
            outcomes,
            locations,
        })
    }

    /// Whether foe location `loc` is named by a row or an array.
    #[must_use]
    pub fn names(&self, loc: i64) -> bool {
        self.locations & location_bit(loc) != 0
    }

    /// The speed row of (own position, Mega flag, foe location).
    #[must_use]
    pub fn speed(&self, own: i64, mega: bool, foe: i64) -> Option<&'a SpeedRow> {
        self.speeds
            .iter()
            .find(|row| (row.own, row.mega, row.foe) == (own, mega, foe))
    }

    /// The own priority row of (slot, move position, Mega flag).
    #[must_use]
    pub fn own_priority(&self, slot: i64, index: i64, mega: bool) -> Option<&'a OwnPriorityRow> {
        self.own_priorities
            .iter()
            .find(|row| (row.slot, row.index, row.mega) == (slot, index, mega))
    }

    /// The foe priority row of (foe location, move id).
    #[must_use]
    pub fn foe_priority(&self, foe: i64, name: &str) -> Option<&'a FoePriorityRow<'a>> {
        self.foe_priorities
            .iter()
            .find(|row| row.foe == foe && row.name == name)
    }

    /// `outcome_blocks`' check of every part: it starts with its switch branch and holds one to four move branches.
    ///
    /// # Errors
    /// `RowError` as an `EncodingError` with the reference's message for the first part that fails.
    pub fn check_blocks(&self) -> Res {
        for (at, row) in self.outcomes.iter().enumerate() {
            let part = row.part();
            if self.outcomes.iter().take(at).any(|e| e.part() == part) {
                continue;
            }
            let rest = self
                .outcomes
                .iter()
                .skip(at + 1)
                .filter(|e| e.part() == part);
            if row.action != Action::Switch || rest.clone().any(|e| e.action != Action::Move) {
                return refuse(
                    Class::Encoding,
                    format_args!("an outcomes block must start with its switch branch"),
                );
            }
            let moves = rest.count();
            if !(1..MAX_BRANCHES).contains(&moves) {
                return refuse(
                    Class::Encoding,
                    format_args!(
                        "an outcomes block has a switch branch and one to four move branches"
                    ),
                );
            }
        }
        Ok(())
    }

    /// The branches of the part `key`, in the wire's order, or `None` when it has no rows.
    ///
    /// # Errors
    /// [`Fail::Crash`] when a block is longer than [`MAX_BRANCHES`] ([`Arrays::check_blocks`] rules it out).
    pub fn block(&self, key: PartKey) -> Res<Option<Block>> {
        let mut found = Block::new();
        for (at, row) in self.outcomes.iter().enumerate() {
            if row.part() == key {
                found.push(Field::Buffer, at).map_err(|_| Fail::Crash)?;
            }
        }
        Ok((!found.is_empty()).then_some(found))
    }

    /// Whether every part with outcome rows was read by a candidate; `used` holds a flag per outcome row, set at
    /// the first row of each part that was read.
    #[must_use]
    pub fn all_used(&self, used: &[bool]) -> bool {
        self.outcomes.iter().enumerate().all(|(at, row)| {
            let part = row.part();
            self.outcomes.iter().take(at).any(|e| e.part() == part)
                || used.get(at).copied().unwrap_or(false)
        })
    }
}

/// A threat row's numbers: its damage numbers, then its foe move's priority (zero when it has none).
#[must_use]
pub fn threat_numbers(
    row: &ThreatRow<'_>,
    foe: Option<&FoePriorityRow<'_>>,
) -> [f64; THREAT_NUMBERS] {
    let [mean, max, min, known, rolls] = match row.answer {
        Answer::Computed(damage) => damage_numbers(damage),
        Answer::Unsupported(_) => [0.0; NUMBERS],
    };
    let priority = foe.map_or(0.0, |f| priority_number(f.answer));
    [mean, max, min, known, rolls, priority]
}

/// The branches of a block as rows.
fn rows_of<'o, 'a>(
    outcomes: &'o [OutcomeRow<'a>],
    block: &'o Block,
) -> impl Iterator<Item = &'o OutcomeRow<'a>> {
    block.as_slice().iter().filter_map(|at| outcomes.get(*at))
}

/// The kind of a part's pooled summary: computed when every branch is, else the first unsupported branch's reason.
fn pooled_kind<'o, 'a: 'o>(mut group: impl Iterator<Item = &'o OutcomeRow<'a>>) -> Res<i64> {
    let unsupported = group.find_map(|row| match row.answer {
        Answer::Unsupported(reason) => Some(reason),
        Answer::Computed(_) => None,
    });
    match unsupported {
        None => Ok(RESERVED),
        Some(reason) => Ok(RESERVED + 1 + reason.damage_index(true)?),
    }
}

/// The pooled precondition: none without a computed branch, passes when all pass, fails when all fail, else chance.
fn pooled_precondition(computed: &[Success]) -> i64 {
    if computed.is_empty() {
        return NONE;
    }
    let all = |wanted: Precondition| computed.iter().all(|s| s.precondition == wanted);
    if all(Precondition::Passes) {
        RESERVED + Precondition::Passes.index()
    } else if all(Precondition::Fails) {
        RESERVED + Precondition::Fails.index()
    } else {
        RESERVED + Precondition::Chance.index()
    }
}

/// The kind of one branch: its precondition when computed, else the reason after the three preconditions.
fn branch_kind(row: &OutcomeRow<'_>) -> Res<i64> {
    match row.answer {
        Answer::Computed(success) => Ok(RESERVED + success.precondition.index()),
        Answer::Unsupported(reason) => Ok(RESERVED + 3 + reason.damage_index(true)?),
    }
}

/// The mean, the minimum and the known flag of the computed branches' shares, zeros when there is none. The mean is
/// the reference's `sum(shares) / len(shares)`: a left to right binary64 sum from the first share.
fn pool(computed: &[Success]) -> (f64, f64, f64) {
    let mut shares = computed.iter().map(|s| over(s.success_ppm, PPM));
    let Some(first) = shares.next() else {
        return (0.0, 0.0, 0.0);
    };
    let (mut sum, mut least, mut count) = (first, first, 1_u32);
    for share in shares {
        sum += share;
        least = least.min(share);
        count += 1;
    }
    (sum / f64::from(count), least, 1.0)
}

fn put(row: &mut [i64], at: usize, value: i64) -> Res {
    *row.get_mut(at).ok_or(Fail::Crash)? = value;
    Ok(())
}

#[allow(clippy::cast_possible_truncation)] // rounds to nearest even, which is what the tensor does
fn put_num(row: &mut [f32], at: usize, value: f64) -> Res {
    *row.get_mut(at).ok_or(Fail::Crash)? = value as f32;
    Ok(())
}

/// The columns of a move part's block, written into the part's outcome categories (`cats`, [`OUTCOME_CATS`] of
/// them) and numbers (`nums`, [`OUTCOME_NUMS`] of them): the pooled summary of the part's foe at `location`, then
/// each branch. `move_index` is the vocabulary index of a foe move (unknown for an id the engine data lacks).
///
/// # Errors
/// `RowError` as an `EncodingError` for a location the format lacks; [`Fail::Crash`] for a reason an outcome row
/// cannot have.
pub fn outcome_columns(
    outcomes: &[OutcomeRow<'_>],
    block: &Block,
    location: i64,
    move_index: impl Fn(&str) -> i64,
    cats: &mut [i64],
    nums: &mut [f32],
) -> Res {
    let Some(place) = usize::try_from(location)
        .ok()
        .filter(|l| (1..=SLOTS).contains(l))
        .map(|l| l - 1)
    else {
        return refuse(
            Class::Encoding,
            format_args!("an outcomes block is about a foe location the format lacks"),
        );
    };
    let mut computed: FixedVec<Success, MAX_BRANCHES> = FixedVec::new();
    for row in rows_of(outcomes, block) {
        if let Answer::Computed(success) = row.answer {
            computed
                .push(Field::Buffer, success)
                .map_err(|_| Fail::Crash)?;
        }
    }
    let shares = computed.as_slice();
    let (mean, least, known) = pool(shares);
    put(
        cats,
        place * POOLED_CATS,
        pooled_kind(rows_of(outcomes, block))?,
    )?;
    put(cats, place * POOLED_CATS + 1, pooled_precondition(shares))?;
    put_num(nums, place * POOLED, mean)?;
    put_num(nums, place * POOLED + 1, least)?;
    put_num(nums, place * POOLED + 2, known)?;
    let mut rows = rows_of(outcomes, block);
    for branch in 0..MAX_BRANCHES {
        let cat_at = SLOTS * POOLED_CATS + branch * 2;
        let num_at = SLOTS * POOLED + branch * 2;
        let Some(row) = rows.next() else {
            put(cats, cat_at, NONE)?;
            put(cats, cat_at + 1, NONE)?;
            continue;
        };
        put(cats, cat_at, branch_kind(row)?)?;
        put(cats, cat_at + 1, row.foe_move.map_or(NONE, &move_index))?;
        let success = match row.answer {
            Answer::Computed(s) => over(s.success_ppm, PPM),
            Answer::Unsupported(_) => 0.0,
        };
        put_num(nums, num_at, success)?;
        put_num(nums, num_at + 1, if row.assumed { 1.0 } else { 0.0 })?;
    }
    Ok(())
}
