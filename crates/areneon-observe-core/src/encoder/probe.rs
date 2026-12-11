//! The encoder's reading of `candidate_features` for `probe-damage/1`, `/2` and `probe-outcome/1` (`Encoder._rows`,
//! `_probe`, `_feature_part`, `_probe_part` and `_outcome_part` of `ml/areneon_ml/model/encoder.py`): each row goes on
//! the token or the move part it belongs to, a row the state or the request cannot place is refused, and nothing is
//! filled in with a guess. `probe-damage/1` reads the damage rows alone, `/2` adds the four arrays (threats, speeds and
//! the two priorities) and `probe-outcome/1` the outcomes. The rows are values the driver read; their closed reasons
//! and ranges are the contract's, and a reason a set lacks (`history_unknown` outside `probe-outcome/1`) is the
//! reference's `RowError`, a crash, where the row is read.

use super::features::{
    self, Arrays, DamageRow, Features, MAX_OUTCOMES, NUMBERS, OUTCOME_CATS, OUTCOME_NUMS,
    THREAT_NUMBERS,
};
use super::{
    Asked, CAND_CAT, Class, Encoder, Fail, Input, MATCHUP_COLUMNS, MovePart, NONE, Out, RESERVED,
    Res, SLOTS, lookup, lookup_or_unknown, refuse, single,
};
use crate::capacity::ROSTER;
use crate::error::Field;

/// What one query's rows are checked and placed against: the arrays, the speed relations of the own tokens and which
/// outcome parts a candidate read.
pub(super) struct Probe<'a> {
    features: Features<'a>,
    /// The four arrays and the outcomes; `None` under `probe-damage/1`, which reads the rows alone.
    arrays: Option<Arrays<'a>>,
    /// The category of each own token's speed relation to each foe location (NONE for no row).
    speed_cols: [[i64; SLOTS]; ROSTER],
    /// Per outcome row, set at the first row of a part a candidate read.
    used: [bool; MAX_OUTCOMES],
}

impl Probe<'_> {
    /// The speed relation categories of own token `token`.
    pub(super) fn speed_columns(&self, token: usize) -> [i64; SLOTS] {
        self.speed_cols.get(token).copied().unwrap_or([NONE; SLOTS])
    }

    /// The rows written: threats and foe priorities.
    pub(super) fn counts(&self) -> (usize, usize) {
        self.arrays
            .map_or((0, 0), |a| (a.threats.len(), a.foe_priorities.len()))
    }

    /// Whether every part with outcome rows was read by a candidate.
    pub(super) fn all_used(&self) -> bool {
        self.arrays.is_none_or(|a| a.all_used(&self.used))
    }

    /// `_need_speeds`: every foe location the arrays name has a speed row for the own variant.
    pub(super) fn need_speeds(&self, own: i64, mega: bool) -> Res {
        let Some(arrays) = &self.arrays else {
            return Ok(());
        };
        for loc in 1..=9 {
            if arrays.names(loc) && arrays.speed(own, mega, loc).is_none() {
                return refuse(
                    Class::Encoding,
                    format_args!("a candidate has no candidate_features speed row"),
                );
            }
        }
        Ok(())
    }
}

/// `row_index`'s key of a row.
fn key_of(row: &DamageRow) -> (i64, i64, i64, bool) {
    (row.slot, row.index, row.target, row.mega)
}

/// The foe at choice location `loc` (the engine's numbering: the foe in active slot `loc - 1`) holds a living
/// Pokemon the rows cover (`_foe_alive`).
fn foe_alive(input: &Input<'_>, loc: usize) -> Res<bool> {
    let opponent = input.sides.get(1).ok_or(Fail::Crash)?;
    let Some(index) = loc.checked_sub(1).and_then(|place| opponent.slot(place)) else {
        return Ok(false);
    };
    let mon = opponent.roster.get(index).ok_or(Fail::Crash)?;
    let shown = matches!((mon.hp_num, mon.hp_den), (Some(num), Some(den)) if num != 0 && den != 0);
    Ok(!mon.fainted && shown)
}

/// `_foe_token`: the token of the foe at choice location `loc`.
fn foe_token(input: &Input<'_>, loc: i64) -> Res<i64> {
    let own = input.sides.first().ok_or(Fail::Crash)?;
    let opponent = input.sides.get(1).ok_or(Fail::Crash)?;
    let place = usize::try_from(loc)
        .ok()
        .and_then(|l| l.checked_sub(1))
        .filter(|place| *place < opponent.slot_count);
    let Some(place) = place else {
        return refuse(
            Class::Encoding,
            format_args!("a candidate_features row names a foe location the state lacks"),
        );
    };
    let Some(index) = opponent.slot(place) else {
        return refuse(
            Class::Encoding,
            format_args!("a candidate_features row names a foe location with no Pokémon"),
        );
    };
    i64::try_from(own.roster.len() + index).map_err(|_| Fail::Crash)
}

/// `_own_token`: the token of the own Pokemon at `position` of the request's `side.pokemon`.
fn own_token(asked: &Asked, position: i64) -> Res<i64> {
    let found = usize::try_from(position)
        .ok()
        .and_then(|at| asked.order.get(at));
    match found {
        Some(token) => i64::try_from(*token).map_err(|_| Fail::Crash),
        None => refuse(
            Class::Encoding,
            format_args!("a candidate_features row names an own Pokémon the request lacks"),
        ),
    }
}

/// `_lowest_foe`: the lowest choice location that holds a living foe.
fn lowest_foe(input: &Input<'_>) -> Res<Option<i64>> {
    for loc in 1..=SLOTS {
        if foe_alive(input, loc)? {
            return Ok(i64::try_from(loc).ok());
        }
    }
    Ok(None)
}

/// `row[i] = values[i]`: the two have the same length by construction.
fn fill<T: Copy, const N: usize>(row: &mut [T], values: [T; N]) {
    for (slot, value) in row.iter_mut().zip(values) {
        *slot = value;
    }
}

/// A row's own part (slot and move position) as the integers the rows carry.
fn int(value: usize) -> Res<i64> {
    i64::try_from(value).map_err(|_| Fail::Crash)
}

impl Encoder<'_> {
    /// `Encoder._rows`: the query's `candidate_features` when the configuration reads a feature set, else `None`.
    /// The query must carry exactly the set the configuration names (the set and its hash); rows under a
    /// configuration without the option, or none under one with it, are refused: nothing is read of rows the
    /// checkpoint was not trained with, and nothing is filled in for rows it needs.
    pub(super) fn feature_rows<'i>(&self, input: &Input<'i>) -> Res<Option<&'i Features<'i>>> {
        let Some(wanted) = self.config.options.candidate_features else {
            if input.features_sent {
                return refuse(
                    Class::Encoding,
                    format_args!("the query carries candidate_features this encoder does not read"),
                );
            }
            return Ok(None);
        };
        let Some(sent) = input.features else {
            return refuse(
                Class::Encoding,
                format_args!("the query has no candidate_features, which this encoder needs"),
            );
        };
        if sent.feature_set != wanted.id.name() || sent.hash.as_bytes() != wanted.hash.as_slice() {
            return refuse(
                Class::Encoding,
                format_args!("the query's candidate_features are of another feature set"),
            );
        }
        let id = wanted.id;
        if !id.reads_arrays()
            && (sent.threats.is_some()
                || sent.speeds.is_some()
                || sent.own_priorities.is_some()
                || sent.foe_priorities.is_some())
        {
            return refuse(
                Class::Encoding,
                format_args!("the query carries arrays this feature set does not read"),
            );
        }
        if !id.reads_outcomes() && sent.outcomes.is_some() {
            return refuse(
                Class::Encoding,
                format_args!("the query carries outcomes this feature set does not read"),
            );
        }
        for (at, row) in sent.rows.iter().enumerate() {
            if !usize::try_from(row.target).is_ok_and(|target| target <= SLOTS) {
                return refuse(
                    Class::Encoding,
                    format_args!(
                        "a candidate_features row aims at a foe location the format lacks"
                    ),
                );
            }
            if sent.rows.iter().take(at).any(|e| key_of(e) == key_of(row)) {
                return refuse(
                    Class::Encoding,
                    format_args!("a candidate_features row is listed twice"),
                );
            }
        }
        Ok(Some(sent))
    }

    /// Whether the configured feature set is `probe-outcome/1` (`Layout.outcome`): the only set with the reason
    /// `history_unknown` and the `outcomes` array.
    fn outcome_set(&self) -> bool {
        self.config
            .options
            .candidate_features
            .is_some_and(|set| set.id.reads_outcomes())
    }

    /// `Encoder._probe`: the arrays of the query, each row on the token it belongs to. The threat and foe priority
    /// rows are written to `out`; a Mega variant's threats and speeds go to the Mega candidate's slot part. A threat
    /// whose move has no foe priority row, a row for a Pokemon or foe the state lacks, or a location past the
    /// format's foes is refused. Under `probe-damage/1`, which has no arrays, the probe holds the rows alone.
    pub(super) fn probe<'f>(
        &self,
        input: &Input<'_>,
        asked: &Asked,
        features: &Features<'f>,
        out: &mut Out<'_>,
    ) -> Res<Probe<'f>> {
        let outcome = self.outcome_set();
        let reads_arrays = self
            .config
            .options
            .candidate_features
            .is_some_and(|set| set.id.reads_arrays());
        let mut probe = Probe {
            features: *features,
            arrays: None,
            speed_cols: [[NONE; SLOTS]; ROSTER],
            used: [false; MAX_OUTCOMES],
        };
        if !reads_arrays {
            return Ok(probe);
        }
        let arrays = Arrays::of(features, outcome)?;
        arrays.check_blocks()?;
        probe.arrays = Some(arrays);
        for row in arrays.speeds {
            let token = own_token(asked, row.own)?;
            let place = usize::try_from(row.foe)
                .ok()
                .filter(|foe| (1..=SLOTS).contains(foe))
                .and_then(|foe| foe.checked_sub(1));
            let Some(place) = place else {
                return refuse(
                    Class::Encoding,
                    format_args!(
                        "a candidate_features row aims at a foe location the format lacks"
                    ),
                );
            };
            if !row.mega {
                let columns = usize::try_from(token)
                    .ok()
                    .and_then(|at| probe.speed_cols.get_mut(at))
                    .and_then(|cols| cols.get_mut(place))
                    .ok_or(Fail::Crash)?;
                *columns = features::speed_category(row, outcome)?;
            }
        }
        if out.thr_idx.len() < arrays.threats.len() * 3
            || out.thr_cat.len() < arrays.threats.len() * self.layout.thr_cat
            || out.thr_num.len() < arrays.threats.len() * self.layout.thr_num
            || out.foe_idx.len() < arrays.foe_priorities.len()
            || out.foe_cat.len() < arrays.foe_priorities.len() * self.layout.foe_cat
            || out.foe_num.len() < arrays.foe_priorities.len() * self.layout.foe_num
        {
            return Err(Fail::Cap(Field::Buffer));
        }
        for (at, row) in arrays.threats.iter().enumerate() {
            let foe_row = arrays.foe_priority(row.foe, row.name);
            if foe_row.is_none() && !asked.moves.is_empty() {
                // A move request prices every threat's foe move; a forced switch asks no move, so its threats carry
                // the NONE priority kind and a zero number.
                return refuse(
                    Class::Encoding,
                    format_args!("a threat row has no foe priority row for its move"),
                );
            }
            let own = own_token(asked, row.own)?;
            let foe = foe_token(input, row.foe)?;
            let name = lookup("move", self.vocab.moves, row.name)?;
            let idx = out.thr_idx.get_mut(at * 3..at * 3 + 3).ok_or(Fail::Crash)?;
            fill(idx, [own, foe, i64::from(row.mega)]);
            let cat = out
                .thr_cat
                .get_mut(at * self.layout.thr_cat..(at + 1) * self.layout.thr_cat)
                .ok_or(Fail::Crash)?;
            fill(
                cat,
                [
                    name,
                    features::threat_category(row, outcome)?,
                    match foe_row {
                        None => NONE,
                        Some(f) => features::priority_category(f.answer, outcome)?,
                    },
                ],
            );
            let num = out
                .thr_num
                .get_mut(at * THREAT_NUMBERS..(at + 1) * THREAT_NUMBERS)
                .ok_or(Fail::Crash)?;
            fill(num, features::threat_numbers(row, foe_row).map(single));
        }
        for (at, row) in arrays.foe_priorities.iter().enumerate() {
            let foe = foe_token(input, row.foe)?;
            let name = lookup("move", self.vocab.moves, row.name)?;
            *out.foe_idx.get_mut(at).ok_or(Fail::Crash)? = foe;
            let cat = out
                .foe_cat
                .get_mut(at * self.layout.foe_cat..(at + 1) * self.layout.foe_cat)
                .ok_or(Fail::Crash)?;
            fill(
                cat,
                [name, features::priority_category(row.answer, outcome)?],
            );
            *out.foe_num.get_mut(at).ok_or(Fail::Crash)? =
                single(features::priority_number(row.answer));
        }
        Ok(probe)
    }

    /// Whether the engine data's category of move `chosen` is Status (a move that needs no damage row).
    fn status_move(&self, chosen: i64) -> Res<bool> {
        let chart = self.chart.ok_or(Fail::Crash)?;
        let at = usize::try_from(chosen - RESERVED).map_err(|_| Fail::Crash)?;
        chart.move_status.get(at).copied().ok_or(Fail::Crash)
    }

    /// `_feature_part`: the rows of one move part per foe location (a missing row of a live foe is refused), written
    /// as the part's row kinds and damage numbers.
    fn feature_part(
        &self,
        probe: &Probe<'_>,
        part: &MovePart,
        (asked, input): (&Asked, &Input<'_>),
        kinds: &mut [i64],
        nums: &mut [f32],
    ) -> Res {
        // An unknown move counts as damaging (the rows are then asked for, never skipped).
        if part.chosen >= RESERVED && self.status_move(part.chosen)? {
            return Ok(());
        }
        let mut wanted = [false; SLOTS];
        if let Some(target) = part.target {
            // A location past the format's foes names none, so it has no row to find.
            let place = usize::try_from(target)
                .ok()
                .filter(|l| (1..=SLOTS).contains(l))
                .and_then(|l| l.checked_sub(1));
            if let Some(flag) = place.and_then(|p| wanted.get_mut(p)) {
                *flag = true;
            }
        } else {
            let spread = usize::try_from(part.index)
                .ok()
                .and_then(|index| index.checked_sub(1))
                .zip(asked.spread.get(part.slot))
                .and_then(|(at, row)| row.get(at))
                .copied()
                .unwrap_or(false);
            wanted = [spread; SLOTS];
        }
        let slot = int(part.slot)?;
        let mut found: [Option<&DamageRow>; SLOTS] = [None; SLOTS];
        for (place, flag) in wanted.iter().enumerate() {
            if *flag {
                let key = (slot, part.index, int(place + 1)?, part.mega);
                let row = probe.features.rows.iter().find(|r| key_of(r) == key);
                *found.get_mut(place).ok_or(Fail::Crash)? = row;
            }
        }
        let missing = if part.target.is_some() {
            let mut any = false;
            for (place, flag) in wanted.iter().enumerate() {
                let row = found.get(place).copied().flatten();
                any |= *flag && row.is_none() && foe_alive(input, place + 1)?;
            }
            any
        } else {
            wanted.contains(&true) && found.iter().all(Option::is_none)
        };
        if missing {
            return refuse(
                Class::Encoding,
                format_args!("a damaging move part of a candidate has no candidate_features row"),
            );
        }
        let outcome = self.outcome_set();
        for (place, row) in found.iter().enumerate() {
            *kinds.get_mut(place).ok_or(Fail::Crash)? = features::category(*row, outcome)?;
            let at = place * NUMBERS;
            let target = nums.get_mut(at..at + NUMBERS).ok_or(Fail::Crash)?;
            fill(target, features::numbers(*row).map(single));
        }
        Ok(())
    }

    /// `_candidate`'s rows of a move part: the damage rows, then its own priority and, for a Mega part, its Mega
    /// variant's speed relations, then its outcomes block. `cat` and `num` are the part's slot columns.
    pub(super) fn probe_part(
        &self,
        probe: &mut Probe<'_>,
        part: &MovePart,
        (asked, input, actor): (&Asked, &Input<'_>, usize),
        cat: &mut [i64],
        num: &mut [f32],
    ) -> Res {
        let matchup = if self.config.options.candidate_matchup {
            MATCHUP_COLUMNS
        } else {
            0
        };
        let start = CAND_CAT + matchup;
        let kinds = cat.get_mut(start..start + SLOTS).ok_or(Fail::Crash)?;
        self.feature_part(probe, part, (asked, input), kinds, num)?;
        // `probe-damage/1` has the rows alone: nothing of the arrays follows.
        let Some(arrays) = probe.arrays else {
            return Ok(());
        };
        let outcome = self.outcome_set();
        let at = start + SLOTS;
        let slot = int(part.slot)?;
        let Some(row) = arrays.own_priority(slot, part.index, part.mega) else {
            return refuse(
                Class::Encoding,
                format_args!("a move part of a candidate has no candidate_features priority row"),
            );
        };
        probe.need_speeds(slot, part.mega)?;
        *cat.get_mut(at).ok_or(Fail::Crash)? = features::priority_category(row.answer, outcome)?;
        *num.get_mut(NUMBERS * SLOTS).ok_or(Fail::Crash)? =
            single(features::priority_number(row.answer));
        if part.mega {
            // `need_speeds` found a row for each location the arrays name.
            for loc in 1..=9 {
                if let Some(speed) = arrays
                    .names(loc)
                    .then(|| arrays.speed(slot, true, loc))
                    .flatten()
                {
                    let column = usize::try_from(loc).map_err(|_| Fail::Crash)?;
                    *cat.get_mut(at + column).ok_or(Fail::Crash)? =
                        features::speed_category(speed, outcome)?;
                }
            }
        }
        if !outcome {
            return Ok(());
        }
        self.outcome_part(probe, part, (input, actor), cat, num, at + 1 + SLOTS)
    }

    /// `_outcome_part`: a move part's `outcomes` columns, its block's pooled summary in the group of its foe and each
    /// branch. A part with a living actor and a foe to ask about must have its block (the worker's coverage rule); a
    /// part with none has none. `at` is the first outcome category column of the part.
    fn outcome_part(
        &self,
        probe: &mut Probe<'_>,
        part: &MovePart,
        (input, actor): (&Input<'_>, usize),
        cat: &mut [i64],
        num: &mut [f32],
        at: usize,
    ) -> Res {
        let target = part.target.map_or(0, i64::from);
        let key = (int(part.slot)?, part.index, target, part.mega);
        let arrays = probe.arrays.ok_or(Fail::Crash)?;
        let block = arrays.block(key)?;
        let own = input.sides.first().ok_or(Fail::Crash)?;
        let alive = !own.roster.get(actor).ok_or(Fail::Crash)?.fainted;
        let wanted = alive && arrays.locations != 0 && (target <= 0 || arrays.names(target));
        let Some(block) = block else {
            if wanted {
                return refuse(
                    Class::Encoding,
                    format_args!("a move part of a candidate has no candidate_features outcomes"),
                );
            }
            return Ok(());
        };
        let location = if target > 0 {
            Some(target)
        } else {
            lowest_foe(input)?
        };
        let Some(location) = location else {
            return refuse(
                Class::Encoding,
                format_args!("the outcomes of a move part name a foe the state lacks"),
            );
        };
        let cats = cat.get_mut(at..at + OUTCOME_CATS).ok_or(Fail::Crash)?;
        let first = NUMBERS * SLOTS + 1;
        let nums = num
            .get_mut(first..first + OUTCOME_NUMS)
            .ok_or(Fail::Crash)?;
        features::outcome_columns(
            arrays.outcomes,
            &block,
            location,
            |name| lookup_or_unknown(self.vocab.moves, name),
            cats,
            nums,
        )?;
        let first_row = block.get(0).copied().ok_or(Fail::Crash)?;
        *probe.used.get_mut(first_row).ok_or(Fail::Crash)? = true;
        Ok(())
    }
}
