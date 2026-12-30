//! The reducer (`reducer.py`): one player's own channel, line by line, into a [`State`]. The Illusion machinery
//! (`|replace|`, the settle of a disguise, the phantom entries of a Pokemon shown twice) and the engine-sent team
//! sheet (`|showteam|`) are ported with the reference's rules, entries by roster index in place of its object
//! identity (a reference the reference holds to a replaced or dropped entry is kept detached, see [`Held`]).

use core::fmt::Write;

use crate::capacity::{DERIVED, MOVES, MOVES_REVEALED, ROSTER, VOLATILES};
use crate::error::Field;
use crate::fixed::{FixedStr, FixedVec};
use crate::held_facts::HeldFacts;
use crate::history::{FactsError, HistoryReader};
use crate::json::{JsonWriter, WriteError};

use super::request::{ReqActive, ReqKind, ReqMon, RequestInput};
use super::sheet::parse_sheet;
use super::state::{
    Counter, FIELD_CONDITIONS, Mon, Recent, SHEET, SIDE_CONDITIONS, STAT_KEYS, STATS, SheetMon,
    Side, State, TYPES, counter_get,
};
use super::text::{
    Class, Fail, Id, Name, Parsed, Repr, ReprList, Res, cap, error_text, hp_number, integer,
    level_of, name_of, parse_ref, prefixed, put, refuse, side_prefix, to_id, volatile_shape,
};
use super::vocab::{Vocab, has, strip_derived};

/// An inconsistency of the reducer's own indices (never reached by a channel).
pub const INTERNAL: &str = "reducer: an internal index is out of range";
/// A `|request|` line given to the line entry point.
pub const REQUEST_PATH: &str = "reducer: a request line is fed with its parsed body";
/// A line the reference crashes on (a `|swap|` position `chr` cannot take).
pub const CRASH: &str = "reducer: a line the reference cannot take";

/// The longest opaque volatile id.
const MAX_VOLATILE_LENGTH: usize = 64;
/// The largest stat stage.
const MAX_BOOST: i64 = 6;
/// The opponent's HP denominator.
const HP_PERCENT: i64 = 100;
/// `TYPELESS`.
const TYPELESS: &str = "???";
/// The `[from]` tag of a Fling that ends no item.
const FLING_SOURCE: &str = "move: Fling";
/// What the engine has a Pokemon with no usable move do.
const STRUGGLE: &str = "struggle";
/// Roster indices a request may list.
const LISTED: usize = 16;
/// Move ids of one position a request may list (the history reader keeps 16 of them).
const REQUEST_MOVES: usize = 32;
/// Pokemon shown in a second position at once (each holds an added roster entry, six at most per side).
const PAIRS: usize = 6;
/// Roster indices a replace may have to skip (the shown entry and both entries of each pair).
const SKIPPED: usize = 16;

/// The own team's set as the driver read it: a key the document lacks is `None`.
#[derive(Clone, Copy, Debug, Default)]
pub struct TeamSet<'a> {
    pub species: Option<&'a str>,
    pub name: Option<&'a str>,
    pub item: Option<&'a str>,
    pub ability: Option<&'a str>,
    pub moves: Option<&'a [&'a str]>,
    pub level: Option<i64>,
    pub gender: Option<&'a str>,
    /// `given.get("nature")`: `None` when the set has none (the team-sheet check reads it).
    pub nature: Option<&'a str>,
}

/// What the team-sheet check reads of an own set: ids and the raw gender, as the reference compares them.
#[derive(Clone, Copy, Debug, Default)]
struct TeamRef {
    species: Id,
    item: Option<Id>,
    ability: Id,
    moves: FixedVec<Id, MOVES>,
    level: i64,
    gender: FixedStr<4>,
    nature: Option<Id>,
}

/// A reference the reference reducer holds to a Pokemon object (`_actor`, `_stalling`). The reference replaces roster
/// objects (a restored disguise) and drops them (an ended pair); what it held then stays with the old object, which
/// is no longer in the roster. Entries here are by index, so such a reference is kept as its own copy.
#[derive(Clone, Copy, Debug)]
enum Held {
    Live(MonRef),
    Gone(Mon),
}

/// `_Disguise`: a switch-in bound to the Pokemon it is shown as, until a replace or an own request says who it was.
#[derive(Clone, Copy, Debug)]
struct Disguise {
    /// The roster entry the position is bound to.
    index: usize,
    /// That entry before the switch-in (`None`: created by it).
    before: Option<Mon>,
    /// The own moves used since the switch-in, in the order of use (corrected held facts only).
    used: FixedVec<Id, MOVES_REVEALED>,
}

/// `_Pair`: the same Pokemon shown in two positions (one of the two is an Illusion user).
#[derive(Clone, Copy, Debug, Default)]
struct Pair {
    /// An identity that outlives the renumbering of roster indices.
    id: u32,
    side: usize,
    /// The roster entry shown first.
    owner: usize,
    /// The added roster entry.
    phantom: usize,
    owner_before: Option<Mon>,
    phantom_before: Mon,
}

/// A Pokemon: its side (0 own, 1 opponent) and its roster index.
type MonRef = (usize, usize);

/// Why a state was not written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateError {
    /// The writer refused.
    Write(WriteError),
    /// A fixed capacity was exceeded.
    Cap(Field),
}

impl From<WriteError> for StateError {
    fn from(error: WriteError) -> Self {
        StateError::Write(error)
    }
}

/// The active positions the disguise bookkeeping tracks (`_SLOTS` of the reference: `abc` for triples).
const POSITIONS: usize = 3;

/// What `_details` reads.
struct Details {
    species: Id,
    base_species: Id,
    hidden: bool,
    level: i64,
    gender: &'static str,
    shiny: bool,
}

/// The reducer.
#[derive(Debug)]
pub struct Reducer<'a> {
    vocab: &'a Vocab<'a>,
    state: State,
    sides: [Side; 2],
    history: Option<HistoryReader<'a>>,
    /// What each opposing Pokemon holds and which ability is in force on it.
    held: HeldFacts<'a>,
    preview_own: u32,
    shown: [[Option<Name>; POSITIONS]; 2],
    disguise: [[Option<Disguise>; POSITIONS]; 2],
    pairs: FixedVec<Pair, PAIRS>,
    next_pair: u32,
    team: FixedVec<TeamRef, ROSTER>,
    actions: i64,
    actor: Option<Held>,
    stalling: Option<Held>,
    stalling_move: Id,
    stalling_side: usize,
    guards: FixedVec<(u8, Id), 8>,
}

/// The move ids a position's request listed, `None` when it listed none.
fn pick<'s, 'x>(
    present: [bool; 3],
    lists: &'s [FixedVec<&'x str, REQUEST_MOVES>; 3],
    index: usize,
) -> Option<&'s [&'x str]> {
    if present.get(index).copied().unwrap_or(false) {
        lists.get(index).map(FixedVec::as_slice)
    } else {
        None
    }
}

fn push<T: Copy + Default, const N: usize>(
    list: &mut FixedVec<T, N>,
    field: Field,
    item: T,
) -> Res {
    list.push(field, item).map_err(|_| Fail::Cap(field))
}

/// Add `id` to a set held as a list.
fn add_id<const N: usize>(list: &mut FixedVec<Id, N>, field: Field, id: Id) -> Res {
    if list.as_slice().contains(&id) {
        return Ok(());
    }
    push(list, field, id)
}

/// A dict entry set (insertion order is kept, as the reference's dict does).
fn put_counter<const N: usize>(
    list: &mut FixedVec<Counter, N>,
    field: Field,
    key: Id,
    value: i64,
) -> Res {
    if let Some(entry) = list.as_mut_slice().iter_mut().find(|(k, _)| *k == key) {
        entry.1 = value;
        return Ok(());
    }
    push(list, field, (key, value))
}

fn remove_counter<const N: usize>(list: &mut FixedVec<Counter, N>, key: &str) {
    list.remove_where(|(k, _)| k.as_str() == key);
}

const fn index_error<T>() -> Res<T> {
    Err(Fail::Unsupported(INTERNAL))
}

/// `_NO_STATE`: the positional-field counts of the lines that change no state.
fn no_state(kind: &str) -> Option<(usize, Option<usize>)> {
    Some(match kind {
        "" | "upkeep" | "-center" | "-combine" | "-nothing" | "-ohko" => (0, Some(0)),
        "gen" | "rule" | "-crit" | "-mustrecharge" | "-zbroken" => (1, Some(1)),
        "rated" => (0, Some(1)),
        "uhtml" | "uhtmlchange" | "-hint" | "-message" => (1, None),
        "cant" | "-prepare" => (2, Some(3)),
        "-supereffective" | "-resisted" | "-miss" => (1, Some(2)),
        "-immune" => (1, Some(3)),
        "-fail" | "-anim" => (1, Some(4)),
        "-block" => (2, Some(4)),
        "-notarget" => (0, Some(1)),
        "-waiting" | "-hitcount" | "-singlemove" | "-singleturn" => (2, Some(2)),
        _ => return None,
    })
}

fn side_letters(gametype: &str) -> Option<usize> {
    match gametype {
        "singles" => Some(1),
        "doubles" => Some(2),
        "triples" => Some(3),
        _ => None,
    }
}

fn static_gametype(gametype: &str) -> Option<&'static str> {
    match gametype {
        "singles" => Some("singles"),
        "doubles" => Some("doubles"),
        "triples" => Some("triples"),
        _ => None,
    }
}

fn stat_index(text: &str) -> Option<usize> {
    STAT_KEYS.iter().position(|k| *k == text)
}

impl<'a> Reducer<'a> {
    /// `_Reducer.__init__`: a reducer for `player` (`p1` or `p2`) and the own team.
    ///
    /// # Errors
    /// The reference's refusals of a construction (class and message, with no line), a capacity overflow.
    pub fn new(player: &str, team: &[TeamSet<'_>], vocab: &'a Vocab<'a>) -> Res<Self> {
        if player != "p1" && player != "p2" {
            return refuse(
                Class::Malformed,
                format_args!("unsupported player {}", Repr(player)),
            );
        }
        let seat = usize::from(player == "p2");
        let history = match vocab.history {
            Some(data) => {
                Some(HistoryReader::new(seat, data).map_err(|_| Fail::Unsupported(INTERNAL))?)
            }
            None => None,
        };
        let mut reducer = Reducer {
            vocab,
            state: State::new(player),
            sides: [
                Side::new(player),
                Side::new(if seat == 0 { "p2" } else { "p1" }),
            ],
            history,
            held: HeldFacts::new(player, vocab.form_abilities)?,
            preview_own: 0,
            shown: [[None; POSITIONS]; 2],
            disguise: [[None; POSITIONS]; 2],
            pairs: FixedVec::new(),
            next_pair: 0,
            team: FixedVec::new(),
            actions: 0,
            actor: None,
            stalling: None,
            stalling_move: Id::new(),
            stalling_side: 0,
            guards: FixedVec::new(),
        };
        // Filled in place: a `Side` is about a hundred kilobytes, and a local of its own (built, filled, then moved into the
        // reducer) is a copy more on the caller's stack at every build.
        let [own, _] = &mut reducer.sides;
        for set in team {
            let mon = Self::own_mon(vocab, set)?;
            push(&mut own.roster, Field::Roster, mon)?;
        }
        for set in team {
            push(
                &mut reducer.team,
                Field::Roster,
                Self::team_ref(vocab, set)?,
            )?;
        }
        let [own, _] = &reducer.sides;
        let roster = own.roster.as_slice();
        for (at, mon) in roster.iter().enumerate() {
            if roster
                .iter()
                .take(at)
                .any(|earlier| earlier.name == mon.name)
            {
                return refuse(
                    Class::Malformed,
                    format_args!("own team has two Pokemon the protocol cannot tell apart by name"),
                );
            }
        }
        Ok(reducer)
    }

    /// What `_check_own_sheet` compares a sheet with: the given set as ids.
    fn team_ref(vocab: &Vocab<'_>, set: &TeamSet<'_>) -> Res<TeamRef> {
        let mut moves: FixedVec<Id, MOVES> = FixedVec::new();
        for given in set.moves.unwrap_or(&[]) {
            push(&mut moves, Field::Moves, vocab.move_(given)?)?;
        }
        let item = match set.item {
            Some(name) if !name.is_empty() => Some(vocab.item(name)?),
            _ => None,
        };
        let nature = match set.nature {
            Some(name) => {
                let id = to_id(name)?;
                if id.is_empty() { None } else { Some(id) }
            }
            None => None,
        };
        Ok(TeamRef {
            species: vocab.species(set.species.unwrap_or(""))?,
            item,
            ability: vocab.ability(set.ability.unwrap_or(""))?,
            moves,
            level: set.level.unwrap_or_default(),
            gender: put::<4>(set.gender.unwrap_or(""), Field::Text)?,
            nature,
        })
    }

    fn own_mon(vocab: &Vocab<'_>, set: &TeamSet<'_>) -> Res<Mon> {
        let lacks = |key: &str| -> Res<()> {
            refuse(
                Class::Malformed,
                format_args!("own team set lacks {}", Repr(key)),
            )
        };
        let Some(species) = set.species else {
            return lacks("species").map(|()| Mon::default());
        };
        let Some(name) = set.name else {
            return lacks("name").map(|()| Mon::default());
        };
        let Some(item) = set.item else {
            return lacks("item").map(|()| Mon::default());
        };
        let Some(ability) = set.ability else {
            return lacks("ability").map(|()| Mon::default());
        };
        let Some(moves) = set.moves else {
            return lacks("moves").map(|()| Mon::default());
        };
        let Some(level) = set.level else {
            return lacks("level").map(|()| Mon::default());
        };
        let Some(gender) = set.gender else {
            return lacks("gender").map(|()| Mon::default());
        };
        let species_id = vocab.species(species)?;
        let mut mon = Mon {
            own: true,
            name: Some(name_of(if name.is_empty() { species } else { name })?),
            base_species: vocab.base_species(species_id.as_str())?,
            species: Some(species_id),
            level: Some(level),
            gender: if gender.is_empty() {
                None
            } else {
                Some(put::<4>(gender, Field::Text)?)
            },
            item_known: true,
            ..Mon::default()
        };
        if !item.is_empty() {
            mon.item = Some(vocab.item(item)?);
        }
        mon.ability = Some(vocab.ability(ability)?);
        let mut own_moves: FixedVec<Id, MOVES> = FixedVec::new();
        for given in moves {
            push(&mut own_moves, Field::Moves, vocab.move_(given)?)?;
        }
        mon.moves_own = Some(own_moves);
        Ok(mon)
    }

    // ---- access ----

    /// Follow `held-facts/3` (`HeldFacts::correct_illusion`), before the first line.
    pub const fn correct_illusion(&mut self) {
        self.held.correct_illusion();
    }

    /// The reduced state and both sides (own first), which the encoder reads.
    #[must_use]
    pub const fn view(&self) -> (&State, &[Side; 2]) {
        (&self.state, &self.sides)
    }

    /// The history facts reader, when the vocabulary has the history data (`state.history` of the reference).
    #[must_use]
    pub const fn history(&self) -> Option<&HistoryReader<'a>> {
        self.history.as_ref()
    }

    fn side(&self, s: usize) -> Res<&Side> {
        self.sides.get(s).map_or_else(index_error, Ok)
    }

    fn side_mut(&mut self, s: usize) -> Res<&mut Side> {
        self.sides.get_mut(s).map_or_else(index_error, Ok)
    }

    fn mon(&self, r: MonRef) -> Res<&Mon> {
        self.side(r.0)?.roster.get(r.1).map_or_else(index_error, Ok)
    }

    fn mon_mut(&mut self, r: MonRef) -> Res<&mut Mon> {
        self.side_mut(r.0)?
            .roster
            .get_mut(r.1)
            .map_or_else(index_error, Ok)
    }

    // ---- references ----

    /// `_side`.
    fn side_index(&self, id: &str) -> Res<usize> {
        if self.side(0)?.player_id() == id {
            Ok(0)
        } else if self.side(1)?.player_id() == id {
            Ok(1)
        } else {
            refuse(
                Class::UnknownField,
                format_args!("unsupported side {}", Repr(id)),
            )
        }
    }

    /// `_ref`: the side, the position letter and the name of a Pokemon id.
    fn ref_of<'t>(&self, text: &'t str) -> Res<(usize, Option<usize>, &'t str)> {
        let Some(parts) = parse_ref(text) else {
            return refuse(
                Class::Malformed,
                format_args!("{} is not a Pokemon id", Repr(text)),
            );
        };
        Ok((self.side_index(parts.side)?, parts.letter, parts.name))
    }

    /// `_mon`.
    fn mon_of(&self, text: &str) -> Res<MonRef> {
        let (s, letter, name) = self.ref_of(text)?;
        let side = self.side(s)?;
        if let Some(l) = letter {
            if let Some(index) = side.slot(l) {
                let shown = self
                    .shown
                    .get(s)
                    .and_then(|row| row.get(l))
                    .and_then(Option::as_ref);
                if shown.is_some_and(|n| n.as_str() == name) {
                    return Ok((s, index));
                }
            }
        }
        for (index, mon) in side.roster.as_slice().iter().enumerate() {
            if mon.name.as_ref().is_some_and(|n| n.as_str() == name) {
                return Ok((s, index));
            }
        }
        refuse(
            Class::Malformed,
            format_args!(
                "{} names a Pokemon that has not been introduced",
                Repr(text)
            ),
        )
    }

    // ---- parsing helpers ----

    /// `_details`.
    fn details(&self, text: &str) -> Res<Details> {
        let mut parts = text.split(", ");
        let name = parts.next().unwrap_or("");
        let (hidden, bare) = match name.strip_suffix("-*") {
            Some(bare) => (true, bare),
            None => (false, name),
        };
        let species = self.vocab.species(bare)?;
        let mut level = 100;
        let mut gender = "";
        let mut shiny = false;
        for part in parts {
            if let Some(found) = level_of(part) {
                level = found;
            } else if part == "M" {
                gender = "M";
            } else if part == "F" {
                gender = "F";
            } else if part == "shiny" {
                shiny = true;
            } else {
                return refuse(
                    Class::UnknownField,
                    format_args!("unknown details field {}", Repr(part)),
                );
            }
        }
        let base_species = self.vocab.base_species(species.as_str())?;
        Ok(Details {
            species,
            base_species,
            hidden,
            level,
            gender,
            shiny,
        })
    }

    /// `_parse_hp`: the numerator, the denominator and the status.
    fn parse_hp(&self, text: &str, own: bool) -> Res<(i64, Option<i64>, Option<Id>)> {
        let (number, status) = text.split_once(' ').unwrap_or((text, ""));
        let not_an_hp = || -> Res<(i64, Option<i64>, Option<Id>)> {
            refuse(
                Class::Malformed,
                format_args!("{} is not an HP", Repr(text)),
            )
        };
        let Some((num, den, colour)) = hp_number(number)? else {
            return not_an_hp();
        };
        let Some(den) = den else {
            if status != "fnt" || num != 0 {
                return not_an_hp();
            }
            return Ok((0, None, None));
        };
        if !own && den != HP_PERCENT {
            return refuse(
                Class::OpponentSecret,
                format_args!("an opponent HP that is not a percentage"),
            );
        }
        if num > den || den == 0 {
            return not_an_hp();
        }
        if let Some(colour) = colour {
            let allowed = match num {
                50 => "gy",
                20 => "yr",
                _ => "",
            };
            if own || !allowed.contains(colour) {
                return refuse(
                    Class::Malformed,
                    format_args!("{} has a colour class an HP cannot carry", Repr(text)),
                );
            }
        }
        let mut found = None;
        if !status.is_empty() && status != "fnt" {
            found = Some(self.vocab.status(status)?);
        } else if status == "fnt" && num != 0 {
            return not_an_hp();
        }
        Ok((num, Some(den), found))
    }

    /// `_set_hp`.
    fn set_hp(&mut self, r: MonRef, text: &str, status: bool) -> Res {
        let own = self.mon(r)?.own;
        let (num, den, new_status) = self.parse_hp(text, own)?;
        let mon = self.mon_mut(r)?;
        mon.hp_num = Some(num);
        mon.hp_den = match den {
            Some(d) => Some(d),
            None => match mon.hp_den {
                Some(held) if held != 0 => Some(held),
                _ => {
                    if mon.own {
                        None
                    } else {
                        Some(HP_PERCENT)
                    }
                }
            },
        };
        if status {
            mon.status = new_status;
        }
        mon.fainted = num == 0;
        Ok(())
    }

    /// `_resolve_effect`: a field or side condition (a move or an ability), looked up. The kind is 0 move, 1
    /// ability, 2 item.
    fn resolve_effect(&self, text: &str) -> Res<(usize, Id)> {
        if let Some((kind, name)) = prefixed(text) {
            let (index, list) = match kind {
                "move" => (0, self.vocab.moves),
                "ability" => (1, self.vocab.abilities),
                _ => (2, self.vocab.items),
            };
            let found = to_id(name)?;
            if !has(list, found.as_str()) {
                return refuse(
                    Class::Vocabulary,
                    format_args!("unknown {kind} {}", Repr(name)),
                );
            }
            return Ok((index, found));
        }
        let found = to_id(text)?;
        if has(self.vocab.moves, found.as_str()) {
            return Ok((0, found));
        }
        if has(self.vocab.abilities, found.as_str()) {
            return Ok((1, found));
        }
        refuse(
            Class::Vocabulary,
            format_args!("unknown condition {}", Repr(text)),
        )
    }

    /// `_volatile`: whether the volatile is an ability's, and its id.
    fn volatile_of(&self, text: &str) -> Res<(bool, Id)> {
        let shaped = volatile_shape(text).filter(|_| text.len() <= MAX_VOLATILE_LENGTH);
        let Some((kind, name)) = shaped else {
            return refuse(
                Class::Malformed,
                format_args!("{} is not a volatile id", Repr(text)),
            );
        };
        let found = to_id(name)?;
        if kind == Some("ability") {
            return Ok((true, self.vocab.ability(name)?));
        }
        self.vocab.volatile(found.as_str(), kind)?;
        Ok((false, found))
    }

    /// `_reveal_from`: `[from] item:` / `[from] ability:` without `[of]` names the target's own.
    fn reveal_from(&mut self, r: MonRef, p: &Parsed<'_>) -> Res {
        let Some(source) = p.tag("from") else {
            return Ok(());
        };
        if p.tag("of").is_some() {
            return Ok(());
        }
        let Some((kind, name)) = prefixed(source) else {
            return Ok(());
        };
        let vocab = self.vocab;
        if kind == "item" {
            let item = vocab.item(name)?;
            let mon = self.mon_mut(r)?;
            if mon.own {
                mon.item = Some(item);
                mon.item_known = true;
            }
        } else if kind == "ability" {
            let ability = vocab.ability(name)?;
            self.own_ability(r, Some(ability))?;
        }
        Ok(())
    }

    /// `_own_ability`: an own Pokemon's ability as a line says it, until the next request states it. An opponent's
    /// comes from the held facts.
    fn own_ability(&mut self, r: MonRef, ability: Option<Id>) -> Res {
        let mon = self.mon_mut(r)?;
        if mon.own {
            mon.ability = ability;
        }
        Ok(())
    }

    /// `_show_held`: the opposing roster gets the facts of the tracker, by position on the field and by name on the
    /// bench. An added entry (Illusion) off the field keeps what it had.
    fn show_held(&mut self) -> Res {
        let vocab = self.vocab;
        for index in 0..self.side(1)?.roster.len() {
            let letter = self
                .side(1)?
                .slots
                .iter()
                .position(|slot| *slot == Some(index));
            let mon = self.mon((1, index))?;
            let held = match (letter, &mon.name) {
                (Some(letter), _) => self.held.at(letter),
                (None, Some(name)) if !mon.phantom => self.held.named(name.as_str()),
                _ => None,
            };
            let Some(held) = held else {
                continue;
            };
            let item = held.item.map(|id| vocab.item(id)).transpose()?;
            let ability = held.ability.map(|id| vocab.ability(id)).transpose()?;
            let (known, lost) = (held.item_known, held.item_lost);
            let mon = self.mon_mut((1, index))?;
            mon.item = item;
            mon.item_known = known;
            mon.item_lost = lost;
            mon.ability = ability;
        }
        Ok(())
    }

    // ---- driver ----

    /// `feed`: one line that is not a `|request|`.
    ///
    /// # Errors
    /// The reference's refusal, a capacity overflow or the explicit refusal of a line this slice does not port.
    pub fn feed(&mut self, raw: &str) -> Res {
        if raw.starts_with("|split|") {
            return refuse(
                Class::OpponentSecret,
                format_args!("an unresolved |split| holds the opponent's secret half"),
            );
        }
        let p = Parsed::parse(raw)?;
        if p.kind == "request" {
            return Err(Fail::Unsupported(REQUEST_PATH));
        }
        if let Some(history) = self.history.as_mut() {
            history.feed(raw);
        }
        self.dispatch(&p)?;
        self.held.feed(raw)?;
        if self.held.take_changed() {
            self.show_held()?;
        }
        Ok(())
    }

    /// `feed` of a `|request|` line, with its body parsed by the driver (or the refusal the driver found in it).
    ///
    /// # Errors
    /// As [`Reducer::feed`].
    pub fn feed_request(&mut self, raw: &str, input: Result<&RequestInput<'_>, Fail>) -> Res {
        if raw.starts_with("|split|") {
            return refuse(
                Class::OpponentSecret,
                format_args!("an unresolved |split| holds the opponent's secret half"),
            );
        }
        Parsed::parse(raw)?;
        let moves = input.as_ref().ok();
        if let Some(history) = self.history.as_mut() {
            let mut lists: [FixedVec<&str, REQUEST_MOVES>; 3] =
                [FixedVec::new(), FixedVec::new(), FixedVec::new()];
            let mut present = [false; 3];
            if let Some(body) = moves {
                for (index, active) in body.actives.iter().enumerate().take(3) {
                    let (Some(list), Some(seen)) = (lists.get_mut(index), present.get_mut(index))
                    else {
                        continue;
                    };
                    let ReqActive::Entry { moves, .. } = active else {
                        continue;
                    };
                    *seen = true;
                    for entry in *moves {
                        let Some(id) = entry.id else { continue };
                        if !entry.object || !entry.maxpp_numeric {
                            continue;
                        }
                        if list.as_slice().contains(&id) {
                            continue;
                        }
                        push(list, Field::Moves, id)?;
                    }
                }
            }
            history.feed_request([
                pick(present, &lists, 0),
                pick(present, &lists, 1),
                pick(present, &lists, 2),
            ]);
        }
        match input {
            Ok(body) => self.request(body),
            Err(fail) => Err(fail),
        }
    }

    fn dispatch(&mut self, p: &Parsed<'_>) -> Res {
        if let Some((low, high)) = no_state(p.kind) {
            p.arity(low, high)?;
            if matches!(p.kind, "cant" | "upkeep" | "-singleturn" | "-fail") {
                self.observe(p)?;
            }
            return Ok(());
        }
        match p.kind {
            "player" => self.player(p),
            "error" => Self::error(p),
            "tier" => self.tier(p),
            "gametype" => self.gametype(p),
            "clearpoke" => self.clearpoke(p),
            "poke" => self.poke(p),
            "teampreview" => Self::teampreview(p),
            "teamsize" => self.teamsize(p),
            "showteam" => self.showteam(p),
            "replace" => self.replace(p),
            "start" => self.start(p),
            "turn" => self.turn(p),
            "win" => self.win(p),
            "tie" => self.tie(p),
            "switch" | "drag" => self.switch(p),
            "detailschange" => self.detailschange(p),
            "-formechange" => self.formechange(p),
            "swap" => self.swap(p),
            "-activate" => self.activate(p),
            "move" => self.move_line(p),
            "faint" => self.faint(p),
            "-damage" | "-heal" => self.hp_line(p),
            "-sethp" => self.sethp(p),
            "-status" => self.status(p),
            "-curestatus" => self.curestatus(p),
            "-cureteam" => self.cureteam(p),
            "-boost" | "-unboost" | "-setboost" => self.boost(p),
            "-swapboost" => self.swapboost(p),
            "-invertboost" => self.invertboost(p),
            "-clearboost" => self.clearboost(p),
            "-clearallboost" => self.clearallboost(p),
            "-clearpositiveboost" => self.clearpositiveboost(p),
            "-clearnegativeboost" => self.clearnegativeboost(p),
            "-copyboost" => self.copyboost(p),
            "-weather" => self.weather(p),
            "-fieldstart" => self.fieldstart(p),
            "-fieldend" => self.fieldend(p),
            "-fieldactivate" => self.fieldactivate(p),
            "-sidestart" => self.sidestart(p),
            "-sideend" => self.sideend(p),
            "-swapsideconditions" => self.swapsideconditions(p),
            "-start" => self.volatile_start(p),
            "-end" => self.volatile_end(p),
            "-item" => self.item(p),
            "-enditem" => self.enditem(p),
            "-ability" => self.ability(p),
            "-endability" => self.endability(p),
            "-transform" => self.transform(p),
            "-mega" => self.mega(p),
            other => refuse(
                Class::UnknownLine,
                format_args!("no rule for line type {}", Repr(other)),
            ),
        }
    }

    // ---- header ----

    fn player(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(1, Some(4))?;
        let s = self.side_index(p.arg(0))?;
        if p.argc() > 1 {
            let name = p.arg(1);
            let username = if name.is_empty() {
                None
            } else {
                Some(put::<{ super::text::TEXT_BYTES }>(name, Field::Text)?)
            };
            self.side_mut(s)?.username = username;
        }
        Ok(())
    }

    fn tier(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(1, Some(1))?;
        self.state.format_name = Some(put::<{ super::text::TEXT_BYTES }>(p.arg(0), Field::Text)?);
        Ok(())
    }

    fn error(p: &Parsed<'_>) -> Res {
        if error_text(p.free) {
            Ok(())
        } else {
            refuse(
                Class::Malformed,
                format_args!("an |error| line that is not a choice refusal"),
            )
        }
    }

    fn gametype(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(1, Some(1))?;
        let Some(count) = side_letters(p.arg(0)) else {
            return refuse(
                Class::UnknownField,
                format_args!("unsupported gametype {}", Repr(p.arg(0))),
            );
        };
        self.state.gametype = static_gametype(p.arg(0));
        for side in &mut self.sides {
            side.slot_count = count;
            side.slots = [None; 3];
        }
        Ok(())
    }

    fn clearpoke(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(0, Some(0))?;
        let side = self.side_mut(1)?;
        side.roster.clear();
        side.slots = [None; 3];
        if let Some(row) = self.shown.get_mut(1) {
            *row = [None; 3];
        }
        if let Some(row) = self.disguise.get_mut(1) {
            *row = [None; 3];
        }
        self.pairs.remove_where(|pair| pair.side == 1);
        self.preview_own = 0;
        Ok(())
    }

    fn poke(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(2, Some(3))?;
        if p.argc() > 2 && !matches!(p.arg(2), "" | "item") {
            return refuse(
                Class::UnknownField,
                format_args!("unknown item flag {}", Repr(p.arg(2))),
            );
        }
        let s = self.side_index(p.arg(0))?;
        let details = self.details(p.arg(1))?;
        if s == 0 {
            let taken = self.preview_own;
            let found = self
                .side(0)?
                .roster
                .as_slice()
                .iter()
                .enumerate()
                .find(|(index, mon)| {
                    taken & (1u32 << *index) == 0 && mon.base_species == details.base_species
                })
                .map(|(index, _)| index);
            if let Some(index) = found {
                self.preview_own |= 1u32 << index;
                return Ok(());
            }
            return refuse(
                Class::Malformed,
                format_args!("team preview shows a Pokemon that is not in the own team"),
            );
        }
        let mon = Mon {
            own: false,
            base_species: details.base_species,
            species: if details.hidden {
                None
            } else {
                Some(details.species)
            },
            level: Some(details.level),
            gender: Self::gender_of(details.gender)?,
            shiny: details.shiny,
            ..Mon::default()
        };
        let side = self.side_mut(s)?;
        push(&mut side.roster, Field::Roster, mon)
    }

    fn gender_of(gender: &str) -> Res<Option<FixedStr<4>>> {
        if gender.is_empty() {
            Ok(None)
        } else {
            Ok(Some(put::<4>(gender, Field::Text)?))
        }
    }

    fn teampreview(p: &Parsed<'_>) -> Res {
        p.arity(0, Some(1))?;
        if p.argc() > 0 {
            integer(p.arg(0))?;
        }
        Ok(())
    }

    fn teamsize(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(2, Some(2))?;
        let s = self.side_index(p.arg(0))?;
        let size = integer(p.arg(1))?;
        self.side_mut(s)?.teamsize = Some(size);
        Ok(())
    }

    fn start(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(0, Some(0))?;
        self.state.started = true;
        Ok(())
    }

    fn turn(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(1, Some(1))?;
        self.require_stall_outcome()?;
        self.state.turn = integer(p.arg(0))?;
        self.expire_activations(0);
        self.actions = 0;
        self.actor = None;
        self.guards.clear();
        self.end_guards()?;
        let turn = self.state.turn;
        for side in &mut self.sides {
            for mon in side.roster.as_mut_slice() {
                let recent = &mut mon.recent;
                recent.hp_taken_last_turn = recent.hp_taken;
                recent.hp_taken = 0;
                recent.hp_dealt_last_turn = recent.hp_dealt;
                recent.hp_dealt = 0;
                if mon.active_slot.is_some() {
                    recent.active_turns += 1;
                }
                if recent.stall_turn.is_some_and(|began| began < turn - 1) {
                    recent.protect_streak = 0;
                    recent.stall_turn = None;
                }
            }
        }
        Ok(())
    }

    /// `_require_stall_outcome`.
    fn require_stall_outcome(&mut self) -> Res {
        let Some(held) = self.stalling else {
            return Ok(());
        };
        let turn = self.state.turn;
        let succeeded = self.held_mon(held)?.recent.stall_turn == Some(turn);
        let guarded = self
            .vocab
            .ally_side_moves
            .contains(&self.stalling_move.as_str())
            && self.guards.as_slice().iter().any(|(side, id)| {
                usize::from(*side) == self.stalling_side && *id == self.stalling_move
            });
        if succeeded || guarded {
            self.change_held(true, |mon| Self::stall_succeeded(turn, mon))?;
            self.stalling = None;
            return Ok(());
        }
        refuse(
            Class::Malformed,
            format_args!("a stalling move with no -singleturn or -fail"),
        )
    }

    fn stall_succeeded(turn: i64, mon: &mut Mon) {
        let recent = &mut mon.recent;
        let kept = recent.stall_turn.is_some_and(|began| began >= turn - 1);
        recent.protect_streak = if kept { recent.protect_streak + 1 } else { 1 };
        recent.stall_turn = Some(turn);
    }

    /// The Pokemon a held reference names.
    fn held_mon(&self, held: Held) -> Res<Mon> {
        match held {
            Held::Live(r) => self.mon(r).copied(),
            Held::Gone(mon) => Ok(mon),
        }
    }

    /// Change the Pokemon `_stalling` (or else `_actor`) holds, if it holds one.
    fn change_held(&mut self, stalling: bool, change: impl FnOnce(&mut Mon)) -> Res {
        let held = if stalling { self.stalling } else { self.actor };
        match held {
            None => Ok(()),
            Some(Held::Live(r)) => {
                change(self.mon_mut(r)?);
                Ok(())
            }
            Some(Held::Gone(mut mon)) => {
                change(&mut mon);
                let slot = if stalling {
                    &mut self.stalling
                } else {
                    &mut self.actor
                };
                *slot = Some(Held::Gone(mon));
                Ok(())
            }
        }
    }

    /// The reference replaced the roster object at `index` of side `s`: what it held of the old one stays with it.
    fn detach(&mut self, s: usize, index: usize) -> Res {
        let old = *self.mon((s, index))?;
        for held in [&mut self.actor, &mut self.stalling] {
            let live = matches!(held.as_ref(), Some(Held::Live(r)) if *r == (s, index));
            if live {
                *held = Some(Held::Gone(old));
            }
        }
        Ok(())
    }

    /// The reference dropped the roster object at `index` of side `s` (the later entries move down one place).
    fn drop_held(&mut self, s: usize, index: usize) -> Res {
        self.detach(s, index)?;
        for held in [&mut self.actor, &mut self.stalling] {
            if let Some(Held::Live((side, at))) = held {
                if *side == s && *at > index {
                    *at -= 1;
                }
            }
        }
        Ok(())
    }

    /// `_observe`: the no-state lines that feed the recent history.
    fn observe(&mut self, p: &Parsed<'_>) -> Res {
        match p.kind {
            "cant" => {
                self.require_stall_outcome()?;
                let r = self.mon_of(p.arg(0))?;
                self.acted(r)
            }
            "upkeep" => {
                self.actor = None;
                self.expire_activations(1);
                self.end_guards()?;
                Ok(())
            }
            "-singleturn" => {
                let (s, _, _) = self.ref_of(p.arg(0))?;
                let shown = to_id(p.arg(1).strip_prefix("move: ").unwrap_or(p.arg(1)))?;
                if has(self.vocab.ally_side_moves, shown.as_str()) {
                    self.start_guard(s, shown)?;
                    let entry = (u8::try_from(s).unwrap_or(0), shown);
                    if !self
                        .guards
                        .as_slice()
                        .iter()
                        .any(|g| g.0 == entry.0 && g.1 == entry.1)
                    {
                        push(&mut self.guards, Field::Flags, entry)?;
                    }
                }
                if let Some(held) = self.stalling {
                    let named = self.mon_of(p.arg(0))?;
                    if matches!(held, Held::Live(r) if r == named) {
                        let turn = self.state.turn;
                        self.change_held(true, |mon| Self::stall_succeeded(turn, mon))?;
                        self.stalling = None;
                    }
                }
                Ok(())
            }
            _ => {
                if let Some(held) = self.stalling {
                    if p.argc() > 0 {
                        let named = self.mon_of(p.arg(0))?;
                        if matches!(held, Held::Live(r) if r == named) {
                            self.change_held(true, |mon| {
                                mon.recent.protect_streak = 0;
                                mon.recent.stall_turn = None;
                            })?;
                            self.stalling = None;
                        }
                    }
                }
                Ok(())
            }
        }
    }

    fn acted(&mut self, r: MonRef) -> Res {
        self.actions += 1;
        let (turn, order) = (self.state.turn, self.actions);
        let recent = &mut self.mon_mut(r)?.recent;
        recent.last_action_turn = Some(turn);
        recent.last_action_order = Some(order);
        Ok(())
    }

    fn win(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(1, Some(1))?;
        self.require_stall_outcome()?;
        for (label, s) in [("own", 0), ("opponent", 1)] {
            let side = self.side(s)?;
            if side
                .username
                .as_ref()
                .is_some_and(|name| name.as_str() == p.arg(0))
            {
                self.state.winner = Some(label);
                return Ok(());
            }
        }
        refuse(
            Class::Malformed,
            format_args!("{} is neither player", Repr(p.arg(0))),
        )
    }

    fn tie(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(0, Some(0))?;
        self.require_stall_outcome()?;
        self.state.winner = Some("tie");
        Ok(())
    }

    // ---- requests ----

    /// `_own_by_ident`: the own roster index a request entry names.
    fn own_by_ident(&self, entry: &ReqMon<'_>) -> Res<usize> {
        let name = side_prefix(entry.ident)
            .and_then(|_| entry.ident.get(4..))
            .unwrap_or("");
        for (index, mon) in self.side(0)?.roster.as_slice().iter().enumerate() {
            if mon.name.as_ref().is_some_and(|n| n.as_str() == name) {
                return Ok(index);
            }
        }
        refuse(
            Class::Malformed,
            format_args!(
                "request lists {}, who is not in the own team",
                Repr(entry.ident)
            ),
        )
    }

    /// The ability a request entry holds: `ability`, else `baseAbility`.
    fn entry_ability<'e>(entry: &ReqMon<'e>) -> &'e str {
        match entry.ability {
            Some(held) if !held.is_empty() => held,
            _ => entry.base_ability.unwrap_or(""),
        }
    }

    fn request(&mut self, input: &RequestInput<'_>) -> Res {
        let kind = input.kind;
        if kind != ReqKind::Preview {
            self.settle_own(input.entries)?;
        }
        if self
            .side(0)?
            .roster
            .as_slice()
            .iter()
            .any(|mon| mon.phantom)
        {
            return refuse(
                Class::Illusion,
                format_args!("an own Pokemon the request cannot tell from its twin"),
            );
        }
        let mut listed: FixedVec<usize, LISTED> = FixedVec::new();
        for entry in input.entries {
            let index = self.apply_request_mon(entry)?;
            push(&mut listed, Field::Roster, index)?;
        }
        if kind != ReqKind::Preview {
            let held = listed;
            for (index, mon) in self
                .side_mut(0)?
                .roster
                .as_mut_slice()
                .iter_mut()
                .enumerate()
            {
                mon.brought = Some(held.as_slice().contains(&index));
            }
        }
        let vocab = self.vocab;
        for (index, active) in input.actives.iter().enumerate() {
            let ReqActive::Entry { extra, moves, mega } = active else {
                return refuse(
                    Class::Malformed,
                    format_args!("request active is not an object"),
                );
            };
            if !extra.is_empty() {
                return refuse(
                    Class::UnknownField,
                    format_args!("request active carries unknown keys {}", ReprList(extra)),
                );
            }
            let Some(&mon_index) = listed.get(index) else {
                return refuse(
                    Class::Malformed,
                    format_args!("request has more active entries than Pokemon"),
                );
            };
            for entry in *moves {
                if !entry.object {
                    return refuse(
                        Class::Malformed,
                        format_args!("request move is not an object"),
                    );
                }
                if !entry.extra.is_empty() {
                    return refuse(
                        Class::UnknownField,
                        format_args!(
                            "request move carries unknown keys {}",
                            ReprList(entry.extra)
                        ),
                    );
                }
                if let Some(pp) = entry.pp {
                    let id = vocab.move_(entry.id.unwrap_or(""))?;
                    let mon = self.mon_mut((0, mon_index))?;
                    put_counter(&mut mon.pp, Field::Pp, id, pp)?;
                }
            }
            self.mon_mut((0, mon_index))?.can_mega_evo = *mega;
        }
        self.state.request_kind = Some(kind.name());
        Ok(())
    }

    /// `_settle_own`: an own request names the Pokemon in each position, so an Illusion user shown as another
    /// Pokemon is found here, before its `|replace|`.
    fn settle_own(&mut self, entries: &[ReqMon<'_>]) -> Res {
        let illusion = self.vocab.ability("Illusion")?;
        // The reference sorts the positions by whether each is an added entry's (stable, the keys read up front).
        let mut order: FixedVec<usize, LISTED> = FixedVec::new();
        for added in [false, true] {
            for position in 0..entries.len() {
                if self.is_added(0, position) == added {
                    push(&mut order, Field::Roster, position)?;
                }
            }
        }
        for position in order.as_slice().iter().copied() {
            let (Some(entry), Some(disguise)) =
                (entries.get(position), self.disguise_at(0, position))
            else {
                continue;
            };
            let real = self.own_by_ident(entry)?;
            let added = self.pair_added(0, disguise.index);
            let shown_here = real == added.map_or(disguise.index, |pair| pair.owner);
            let is_illusion = self.vocab.ability(Self::entry_ability(entry))? == illusion;
            if !entry.active || shown_here || !is_illusion {
                self.set_disguise(0, position, None);
                continue;
            }
            self.settle(0, position, real)?;
        }
        self.settle_left_pairs(entries, illusion)
    }

    /// `_settle_left_pairs`: a pair whose first-shown entry left play. If the request finds the real Pokemon in the
    /// added entry's position, the first one was the Illusion user, and the own team (its abilities are known) names
    /// it when exactly one Pokemon could be.
    fn settle_left_pairs(&mut self, entries: &[ReqMon<'_>], illusion: Id) -> Res {
        let mut ids: FixedVec<u32, PAIRS> = FixedVec::new();
        for pair in self.pairs.as_slice() {
            if pair.side == 0 {
                push(&mut ids, Field::Roster, pair.id)?;
            }
        }
        for id in ids.as_slice().iter().copied() {
            let Some(pair) = self.pairs.as_slice().iter().find(|p| p.id == id).copied() else {
                continue;
            };
            let twin = *self.mon((0, pair.phantom))?;
            let owner = *self.mon((0, pair.owner))?;
            let (Some(slot), Some(owner_before)) = (twin.active_slot, pair.owner_before) else {
                continue;
            };
            if owner.active_slot.is_some() {
                continue;
            }
            let Some(entry) = entries.get(slot) else {
                return Err(Fail::Unsupported(CRASH));
            };
            if self.own_by_ident(entry)? != pair.owner {
                continue;
            }
            let mut users: FixedVec<usize, ROSTER> = FixedVec::new();
            for (index, mon) in self.side(0)?.roster.as_slice().iter().enumerate() {
                if mon.ability == Some(illusion) && index != pair.owner && !mon.phantom {
                    push(&mut users, Field::Roster, index)?;
                }
            }
            if let [user] = users.as_slice() {
                self.carry(owner, owner_before, (0, *user), None, None)?;
                let disguise = Disguise {
                    index: pair.owner,
                    before: Some(owner_before),
                    used: FixedVec::new(),
                };
                self.settle_owned(0, disguise, pair)?;
            }
        }
        Ok(())
    }

    /// `_apply_request_mon`.
    fn apply_request_mon(&mut self, entry: &ReqMon<'_>) -> Res<usize> {
        let index = self.own_by_ident(entry)?;
        let r = (0, index);
        let details = self.details(entry.details)?;
        let gender = Self::gender_of(details.gender)?;
        {
            let mon = self.mon_mut(r)?;
            mon.species = Some(details.species);
            mon.level = Some(details.level);
            mon.gender = gender;
            mon.shiny = details.shiny;
        }
        self.set_hp(r, entry.condition, true)?;
        let vocab = self.vocab;
        let item = match entry.item {
            Some(name) if !name.is_empty() => Some(vocab.item(name)?),
            _ => None,
        };
        let ability = vocab.ability(Self::entry_ability(entry))?;
        let mut stats: FixedVec<(FixedStr<24>, i64), STATS> = FixedVec::new();
        for (key, value) in entry.stats {
            push(
                &mut stats,
                Field::Stats,
                (put::<24>(key, Field::Stats)?, *value),
            )?;
        }
        let mut moves: FixedVec<Id, MOVES> = FixedVec::new();
        for name in entry.moves {
            push(&mut moves, Field::Moves, vocab.move_(name)?)?;
        }
        let mon = self.mon_mut(r)?;
        mon.item = item;
        mon.item_known = true;
        mon.ability = Some(ability);
        mon.stats = Some(stats);
        mon.moves_own = Some(moves);
        Ok(index)
    }

    // ---- switching and forms ----

    /// `_locate`.
    fn locate(&self, s: usize, name: &str, details: &Details) -> Res<Option<usize>> {
        let side = self.side(s)?;
        let roster = side.roster.as_slice();
        for (index, mon) in roster.iter().enumerate() {
            if mon.name.as_ref().is_some_and(|n| n.as_str() == name) {
                return Ok(Some(index));
            }
        }
        if roster.first().is_some_and(|m| m.own) {
            return Ok(None);
        }
        for (index, mon) in roster.iter().enumerate() {
            if mon.name.is_none()
                && mon.base_species == details.base_species
                && mon.species.is_none_or(|held| held == details.species)
            {
                return Ok(Some(index));
            }
        }
        Ok(None)
    }

    /// `_bind`.
    fn bind(&mut self, s: usize, name: &str, details: &Details) -> Res<usize> {
        if let Some(index) = self.locate(s, name, details)? {
            let named = name_of(name)?;
            let mon = self.mon_mut((s, index))?;
            if mon.name.is_none() {
                mon.name = Some(named);
            }
            return Ok(index);
        }
        let side = self.side_mut(s)?;
        if side.roster.as_slice().first().is_some_and(|m| m.own) {
            return refuse(
                Class::Malformed,
                format_args!("{} is not in the own team", Repr(name)),
            );
        }
        if let Some(size) = side.teamsize {
            if i64::try_from(side.roster.len()).unwrap_or(i64::MAX) >= size {
                return refuse(
                    Class::Malformed,
                    format_args!("{} is more Pokemon than the team size", Repr(name)),
                );
            }
        }
        let mon = Mon {
            own: false,
            name: Some(name_of(name)?),
            base_species: details.base_species,
            ..Mon::default()
        };
        push(&mut side.roster, Field::Roster, mon)?;
        Ok(side.roster.len() - 1)
    }

    /// `_switch_out`.
    fn switch_out(&mut self, r: MonRef) -> Res {
        let mon = self.mon_mut(r)?;
        mon.active_slot = None;
        mon.recent = Recent::default();
        mon.boosts = [0; 7];
        mon.volatiles.clear();
        mon.derived.clear();
        mon.types = None;
        mon.temp_species = None;
        mon.ability_suppressed = false;
        mon.called.clear();
        if let Some(base) = mon.moves_base.take() {
            mon.moves_revealed = base;
        }
        Ok(())
    }

    fn switch(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(3, Some(3))?;
        let (s, letter, name) = self.ref_of(p.arg(0))?;
        let slots = self.side(s)?.slot_count;
        let letter = match letter {
            Some(l) if l < slots => l,
            _ => {
                return refuse(
                    Class::Malformed,
                    format_args!("a switch needs an active position"),
                );
            }
        };
        let details = self.details(p.arg(1))?;
        let located = self.locate(s, name, &details)?;
        let mut before = match located {
            Some(at) => Some(*self.mon((s, at))?),
            None => None,
        };
        self.require_stall_outcome()?;
        self.actor = None;
        let mut index = self.bind(s, name, &details)?;
        let bound = *self.mon((s, index))?;
        if bound.fainted && !bound.own {
            // A fainted Pokemon cannot come back: the one that fainted was an Illusion user shown as this one (no
            // `|replace|`). Its faint stays on an entry of its own, whose identity the channel does not give, and
            // this entry starts again.
            let mut dead = bound;
            dead.phantom = true;
            push(&mut self.side_mut(s)?.roster, Field::Roster, dead)?;
            let fresh = Mon {
                own: false,
                name: bound.name,
                base_species: bound.base_species,
                species: bound.species,
                ..Mon::default()
            };
            *self.mon_mut((s, index))? = fresh;
            before = Some(fresh);
        }
        let shown_at = self.mon((s, index))?.active_slot;
        let disguise = match shown_at.filter(|held| *held != letter) {
            Some(held) => {
                // Shown in two positions: one of the two is an Illusion user, and the channel does not say which,
                // so this one gets an entry of its own until a replace or a request.
                let owner = index;
                let known = self
                    .pairs
                    .as_slice()
                    .iter()
                    .find(|pair| pair.side == s && pair.owner == owner)
                    .copied();
                match known {
                    None => {
                        let first = self.disguise_at(s, held);
                        index = self.phantom(s, index)?;
                        let pair = Pair {
                            id: self.next_pair,
                            side: s,
                            owner,
                            phantom: index,
                            owner_before: first.and_then(|d| d.before),
                            phantom_before: *self.mon((s, index))?,
                        };
                        self.next_pair += 1;
                        push(&mut self.pairs, Field::Roster, pair)?;
                    }
                    Some(known) => {
                        if self.mon((s, known.phantom))?.active_slot.is_some() {
                            return refuse(
                                Class::Illusion,
                                format_args!("a Pokemon is shown in three positions"),
                            );
                        }
                        index = known.phantom;
                    }
                }
                Disguise {
                    index,
                    before: Some(*self.mon((s, index))?),
                    used: FixedVec::new(),
                }
            }
            None => Disguise {
                index,
                before,
                used: FixedVec::new(),
            },
        };
        let r = (s, index);
        let previous = self.side(s)?.slots.get(letter).copied().flatten();
        let cause = to_id(p.tag("from").unwrap_or(""))?;
        let passed = match previous {
            Some(out) if matches!(cause.as_str(), "batonpass" | "shedtail") => {
                Some(self.passed(cause.as_str(), (s, out))?)
            }
            _ => None,
        };
        if let Some(out) = previous {
            self.switch_out((s, out))?;
        }
        let shown = name_of(name)?;
        if let Some(slot) = self.side_mut(s)?.slots.get_mut(letter) {
            *slot = Some(index);
        }
        if let Some(slot) = self.shown.get_mut(s).and_then(|row| row.get_mut(letter)) {
            *slot = Some(shown);
        }
        self.set_disguise(s, letter, Some(disguise));
        self.switch_out(r)?;
        let gender = Self::gender_of(details.gender)?;
        let mon = self.mon_mut(r)?;
        if let Some(handed) = passed {
            mon.boosts = handed.boosts;
            mon.volatiles = handed.volatiles;
            mon.ability_suppressed = handed.ability_suppressed;
            mon.derived = handed.derived;
        }
        mon.active_slot = Some(letter);
        mon.brought = Some(true);
        mon.species = Some(details.species);
        mon.level = Some(details.level);
        mon.gender = gender;
        mon.shiny = details.shiny;
        self.set_hp(r, p.arg(2), true)
    }

    /// `_passed`: what the outgoing Pokemon hands over on a Baton Pass or Shed Tail switch.
    fn passed(&self, cause: &str, out: MonRef) -> Res<Passed> {
        let from = self.mon(out)?;
        let kept: FixedVec<Id, VOLATILES> = self
            .vocab
            .passed_volatiles(cause, from.volatiles.as_slice())?;
        let mut derived: FixedVec<(Id, Id), DERIVED> = FixedVec::new();
        for (base, suffix) in from.derived.as_slice() {
            let mut joined = Id::new();
            if joined.write_str(base.as_str()).is_err()
                || joined.write_str(suffix.as_str()).is_err()
            {
                return cap(Field::Id);
            }
            if kept.as_slice().contains(&joined) {
                push(&mut derived, Field::Derived, (*base, *suffix))?;
            }
        }
        let suppressed = if from.ability_suppressed {
            let probe = [to_id("gastroacid")?];
            let held: FixedVec<Id, 1> = self.vocab.passed_volatiles(cause, &probe)?;
            !held.is_empty()
        } else {
            false
        };
        Ok(Passed {
            boosts: if cause == "batonpass" {
                from.boosts
            } else {
                [0; 7]
            },
            volatiles: kept,
            ability_suppressed: suppressed,
            derived,
        })
    }

    // ---- Illusion ----

    /// The disguise bound to position `letter` of side `s`.
    fn disguise_at(&self, s: usize, letter: usize) -> Option<Disguise> {
        self.disguise
            .get(s)
            .and_then(|row| row.get(letter))
            .copied()
            .flatten()
    }

    fn set_disguise(&mut self, s: usize, letter: usize, disguise: Option<Disguise>) {
        if let Some(slot) = self.disguise.get_mut(s).and_then(|row| row.get_mut(letter)) {
            *slot = disguise;
        }
    }

    /// The pair whose added entry is `index` of side `s`.
    fn pair_added(&self, s: usize, index: usize) -> Option<Pair> {
        self.pairs
            .as_slice()
            .iter()
            .find(|pair| pair.side == s && pair.phantom == index)
            .copied()
    }

    /// The first pair whose first-shown entry is `index` of side `s`.
    fn pair_owned(&self, s: usize, index: usize) -> Option<Pair> {
        self.pairs
            .as_slice()
            .iter()
            .find(|pair| pair.side == s && pair.owner == index)
            .copied()
    }

    /// `_is_added`: the position's disguise is an added entry's.
    fn is_added(&self, s: usize, letter: usize) -> bool {
        self.disguise_at(s, letter)
            .is_some_and(|disguise| self.pair_added(s, disguise.index).is_some())
    }

    /// `_phantom`: a fresh entry for a Pokemon that is already shown in another position; its roster index.
    fn phantom(&mut self, s: usize, index: usize) -> Res<usize> {
        let mon = *self.mon((s, index))?;
        let mut extra = if mon.own {
            let mut copy = mon;
            copy.moves_revealed = FixedVec::new();
            copy
        } else {
            Mon {
                own: false,
                name: mon.name,
                base_species: mon.base_species,
                ..Mon::default()
            }
        };
        extra.phantom = true;
        let side = self.side_mut(s)?;
        push(&mut side.roster, Field::Roster, extra)?;
        Ok(side.roster.len() - 1)
    }

    /// `_drop_phantom`: remove an added entry and renumber everything that names a later one.
    fn drop_phantom(&mut self, s: usize, index: usize) -> Res {
        self.drop_held(s, index)?;
        let shift = |held: usize| if held > index { held - 1 } else { held };
        let side = self.side_mut(s)?;
        side.roster.remove_at(index);
        for held in side.slots.iter_mut().flatten() {
            *held = shift(*held);
        }
        if let Some(row) = self.disguise.get_mut(s) {
            for disguise in row.iter_mut().flatten() {
                disguise.index = shift(disguise.index);
            }
        }
        for pair in self.pairs.as_mut_slice() {
            if pair.side == s {
                pair.owner = shift(pair.owner);
                pair.phantom = shift(pair.phantom);
            }
        }
        Ok(())
    }

    /// `_end_pair`: the pair is resolved; forget it, its positions' disguises and the added entry.
    fn end_pair(&mut self, pair: Pair) -> Res {
        let s = pair.side;
        self.pairs.remove_where(|held| held.id == pair.id);
        for letter in 0..POSITIONS {
            let named = self
                .disguise_at(s, letter)
                .is_some_and(|d| d.index == pair.owner || d.index == pair.phantom);
            if named {
                self.set_disguise(s, letter, None);
            }
        }
        self.drop_phantom(s, pair.phantom)
    }

    /// `_restore`: put the Pokemon the disguise was shown as back as it was before the switch-in; its roster index.
    fn restore(&mut self, s: usize, disguise: Disguise) -> Res<usize> {
        let Some(before) = disguise.before else {
            return Err(Fail::Unsupported(CRASH));
        };
        self.detach(s, disguise.index)?;
        *self.mon_mut((s, disguise.index))? = before;
        if before.active_slot.is_some() {
            // It was in play and left when the Illusion user took its place.
            self.switch_out((s, disguise.index))?;
        }
        Ok(disguise.index)
    }

    /// `_carry`: move what `shown` gained since `before` (the entry at the switch-in) to `real`. `used`: the moves since
    /// then, when those that `before` had too count (corrected held facts).
    fn carry(
        &mut self,
        shown: Mon,
        before: Mon,
        real: MonRef,
        letter: Option<usize>,
        used: Option<&FixedVec<Id, MOVES_REVEALED>>,
    ) -> Res {
        let mon = self.mon_mut(real)?;
        mon.hp_num = shown.hp_num;
        mon.hp_den = shown.hp_den;
        mon.status = shown.status;
        mon.fainted = shown.fainted;
        // What an opposing Pokemon holds and its ability come from the held facts.
        if mon.own {
            if (shown.item, shown.item_known, shown.item_lost)
                != (before.item, before.item_known, before.item_lost)
            {
                mon.item = shown.item;
                mon.item_known = shown.item_known;
                mon.item_lost = shown.item_lost;
            }
            if shown.ability != before.ability {
                mon.ability = shown.ability;
            }
        }
        if shown.mega != before.mega {
            mon.mega = shown.mega;
            mon.mega_stone = shown.mega_stone;
        }
        mon.boosts = shown.boosts;
        mon.volatiles = shown.volatiles;
        mon.derived = shown.derived;
        mon.types = shown.types;
        mon.temp_species = shown.temp_species;
        mon.ability_suppressed = shown.ability_suppressed;
        let held = mon.moves_revealed;
        for id in used.unwrap_or(&shown.moves_revealed).as_slice() {
            let had = used.is_none() && before.moves_revealed.as_slice().contains(id);
            if !held.as_slice().contains(id) && !had {
                push(&mut mon.moves_revealed, Field::Moves, *id)?;
            }
        }
        mon.called = shown.called;
        mon.recent = shown.recent;
        mon.active_slot = letter;
        mon.brought = Some(true);
        Ok(())
    }

    /// `_settle_owned`: the entry shown first was the Illusion user (its state is carried to it already); the added
    /// entry is the Pokemon it was shown as, and takes its place again.
    fn settle_owned(&mut self, s: usize, disguise: Disguise, pair: Pair) -> Res {
        let twin = *self.mon((s, pair.phantom))?;
        let restored = self.restore(s, disguise)?;
        self.carry(
            twin,
            pair.phantom_before,
            (s, restored),
            twin.active_slot,
            None,
        )?;
        let mon = self.mon_mut((s, restored))?;
        mon.name = twin.name;
        mon.species = twin.species;
        mon.level = twin.level;
        mon.gender = twin.gender;
        mon.shiny = twin.shiny;
        if let Some(slot) = twin.active_slot {
            if let Some(held) = self.side_mut(s)?.slots.get_mut(slot) {
                *held = Some(disguise.index);
            }
        }
        self.end_pair(pair)
    }

    /// `_settle`: the Pokemon at `letter` is the roster entry `real`; carry over what was seen there since its
    /// switch-in and put the Pokemon it was shown as back. The roster index of `real` afterwards.
    fn settle(&mut self, s: usize, letter: usize, real: usize) -> Res<usize> {
        let Some(disguise) = self.disguise_at(s, letter) else {
            return Err(Fail::Unsupported(CRASH));
        };
        self.set_disguise(s, letter, None);
        let shown = *self.mon((s, disguise.index))?;
        if self
            .mon((s, real))?
            .active_slot
            .is_some_and(|held| held != letter)
        {
            return refuse(
                Class::Illusion,
                format_args!("the replaced Pokemon is already in play"),
            );
        }
        let Some(before) = disguise.before else {
            return refuse(
                Class::Illusion,
                format_args!("the disguise was not on the roster"),
            );
        };
        let added = self.pair_added(s, disguise.index);
        let owned = self.pair_owned(s, disguise.index);
        let used = (self.held.corrected() && !shown.own).then_some(disguise.used);
        self.carry(shown, before, (s, real), Some(letter), used.as_ref())?;
        let mut at = real;
        if let Some(pair) = added {
            // The added entry was the Illusion user; the entry shown first is real as it stands.
            self.end_pair(pair)?;
            at = if at > pair.phantom { at - 1 } else { at };
        } else if let Some(pair) = owned {
            self.settle_owned(s, disguise, pair)?;
            at = if at > pair.phantom { at - 1 } else { at };
        } else {
            self.restore(s, disguise)?;
        }
        if let Some(slot) = self.side_mut(s)?.slots.get_mut(letter) {
            *slot = Some(at);
        }
        Ok(at)
    }

    /// `_locate_real`: the roster entry a replace names: the one called `name`, else the one never shown yet.
    fn locate_real(&self, s: usize, letter: usize, name: &str, details: &Details) -> Res<usize> {
        let Some(disguise) = self.disguise_at(s, letter) else {
            return Err(Fail::Unsupported(CRASH));
        };
        let shown = disguise.index;
        let mut skip: FixedVec<usize, SKIPPED> = FixedVec::new();
        push(&mut skip, Field::Roster, shown)?;
        for pair in self.pairs.as_slice() {
            if shown == pair.owner || shown == pair.phantom {
                push(&mut skip, Field::Roster, pair.owner)?;
                push(&mut skip, Field::Roster, pair.phantom)?;
            }
        }
        let roster = self.side(s)?.roster.as_slice();
        let open = |index: usize, mon: &Mon| !skip.as_slice().contains(&index) && !mon.phantom;
        let mut found: FixedVec<usize, ROSTER> = FixedVec::new();
        for (index, mon) in roster.iter().enumerate() {
            let named = mon.name.as_ref().is_some_and(|n| n.as_str() == name);
            if open(index, mon) && named {
                push(&mut found, Field::Roster, index)?;
            }
        }
        if found.is_empty() {
            for (index, mon) in roster.iter().enumerate() {
                let unseen = !mon.own
                    && mon.name.is_none()
                    && mon.base_species == details.base_species
                    && mon.species.is_none_or(|held| held == details.species);
                if open(index, mon) && unseen {
                    push(&mut found, Field::Roster, index)?;
                }
            }
        }
        match found.as_slice() {
            [one] => Ok(*one),
            [] => refuse(
                Class::Illusion,
                format_args!("a replace names a Pokemon outside the roster"),
            ),
            _ => refuse(
                Class::Illusion,
                format_args!("a replace that fits more than one Pokemon"),
            ),
        }
    }

    /// `_replace`: the disguise at that position ended; the Pokemon named is the real one.
    fn replace(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(2, Some(3))?;
        let (s, letter, name) = self.ref_of(p.arg(0))?;
        let held = match letter {
            Some(l) => self.side(s)?.slot(l).map(|index| (l, index)),
            None => None,
        };
        let Some((letter, shown_index)) = held else {
            return refuse(
                Class::Malformed,
                format_args!("replace names a position nobody holds"),
            );
        };
        let details = self.details(p.arg(1))?;
        let real = if self.disguise_at(s, letter).is_some() {
            let real = self.locate_real(s, letter, name, &details)?;
            self.settle(s, letter, real)?
        } else {
            // An own request settled it already (`settle_own`): the position holds the real one.
            let held = self.mon((s, shown_index))?;
            if !(held.own && held.name.as_ref().is_some_and(|n| n.as_str() == name)) {
                return refuse(
                    Class::Illusion,
                    format_args!("a replace with no disguise on record"),
                );
            }
            shown_index
        };
        let r = (s, real);
        if self.mon(r)?.base_species != details.base_species {
            return refuse(
                Class::Illusion,
                format_args!("the Pokemon shown in a replace is not the roster's"),
            );
        }
        let named = name_of(name)?;
        let gender = Self::gender_of(details.gender)?;
        let ability = self.vocab.ability("Illusion")?;
        {
            let mon = self.mon_mut(r)?;
            mon.name = Some(named);
            mon.brought = Some(true);
            mon.species = Some(details.species);
            mon.level = Some(details.level);
            mon.gender = gender;
            mon.shiny = details.shiny;
        }
        self.own_ability(r, Some(ability))?;
        if let Some(slot) = self.shown.get_mut(s).and_then(|row| row.get_mut(letter)) {
            *slot = Some(named);
        }
        if p.argc() > 2 {
            self.set_hp(r, p.arg(2), true)?;
        }
        Ok(())
    }

    // ---- the engine-sent team sheet ----

    /// `_showteam`: the engine-sent sheet of one side, once per side, before `|start`.
    fn showteam(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(2, Some(2))?;
        if self.state.started {
            return refuse(Class::Malformed, format_args!("a team sheet after |start"));
        }
        let s = self.side_index(p.arg(0))?;
        if self.side(s)?.sheet.is_some() {
            return refuse(
                Class::Malformed,
                format_args!("a second team sheet for one side"),
            );
        }
        let sheet = parse_sheet(p.arg(1), self.vocab)?;
        if s == 0 {
            self.check_own_sheet(&sheet)?;
        } else if !self.side(s)?.roster.is_empty() {
            self.check_preview(s, &sheet)?;
        }
        self.side_mut(s)?.sheet = Some(sheet);
        Ok(())
    }

    /// `_check_preview`: the sheet lists the preview's Pokemon, in the preview's order.
    fn check_preview(&self, s: usize, sheet: &FixedVec<SheetMon, SHEET>) -> Res {
        let roster = self.side(s)?.roster.as_slice();
        let mut same = sheet.len() == roster.len();
        for (mon, held) in sheet.as_slice().iter().zip(roster) {
            let base = self.vocab.base_species(mon.species.as_str())?;
            same &= base == held.base_species;
        }
        if same {
            Ok(())
        } else {
            refuse(
                Class::Malformed,
                format_args!("a team sheet that is not the team preview's"),
            )
        }
    }

    /// `_check_own_sheet`: the own sheet is the own team without Stat Points, IVs and nickname (a consistency check,
    /// never an input). An unset gender in the team is the engine's draw, so it is open; `N` (genderless) is shown as
    /// no gender.
    fn check_own_sheet(&self, sheet: &FixedVec<SheetMon, SHEET>) -> Res {
        let mut same = sheet.len() == self.team.len();
        for (shown, given) in sheet.as_slice().iter().zip(self.team.as_slice()) {
            let wanted = if given.gender.as_str() == "N" {
                None
            } else {
                Some(given.gender.as_str())
            };
            same &= shown.species == given.species
                && shown.item == given.item
                && shown.ability == given.ability
                && shown.moves.as_slice() == given.moves.as_slice()
                && shown.level == given.level
                && (given.gender.is_empty()
                    || shown.gender.as_ref().map(FixedStr::as_str) == wanted)
                && given
                    .nature
                    .is_none_or(|nature| shown.nature == Some(nature));
        }
        if same {
            Ok(())
        } else {
            refuse(
                Class::Malformed,
                format_args!("the own team sheet is not the own team"),
            )
        }
    }

    fn detailschange(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(2, Some(3))?;
        let r = self.mon_of(p.arg(0))?;
        let details = self.details(p.arg(1))?;
        let gender = Self::gender_of(details.gender)?;
        let mon = self.mon_mut(r)?;
        mon.species = Some(details.species);
        mon.level = Some(details.level);
        mon.gender = gender;
        mon.shiny = details.shiny;
        mon.types = None;
        if p.argc() > 2 {
            self.set_hp(r, p.arg(2), true)?;
        }
        Ok(())
    }

    fn formechange(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(2, Some(3))?;
        let r = self.mon_of(p.arg(0))?;
        let species = self.vocab.species(p.arg(1))?;
        let mon = self.mon_mut(r)?;
        mon.temp_species = Some(species);
        mon.types = None;
        Ok(())
    }

    fn swap(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(2, Some(2))?;
        let (s, letter, name) = self.ref_of(p.arg(0))?;
        let position = integer(p.arg(1))?;
        if !(-97..=0x10_FFFF - 97).contains(&position) {
            return Err(Fail::Unsupported(CRASH));
        }
        let slots = self.side(s)?.slot_count;
        let target = usize::try_from(position).ok().filter(|t| *t < slots);
        let (Some(letter), Some(target)) = (letter.filter(|l| *l < slots), target) else {
            return refuse(
                Class::Malformed,
                format_args!("swap names an unknown position"),
            );
        };
        let held = self.side(s)?.slot(letter).is_some();
        let shown_here = self
            .shown
            .get(s)
            .and_then(|row| row.get(letter))
            .and_then(Option::as_ref);
        if !(held && shown_here.is_some_and(|n| n.as_str() == name)) {
            return refuse(
                Class::Malformed,
                format_args!("swap of a Pokemon that is not in that position"),
            );
        }
        let side = self.side_mut(s)?;
        side.slots.swap(letter, target);
        if let Some(row) = self.shown.get_mut(s) {
            row.swap(letter, target);
        }
        if let Some(row) = self.disguise.get_mut(s) {
            row.swap(letter, target);
        }
        for slot in [letter, target] {
            if let Some(index) = self.side(s)?.slot(slot) {
                self.mon_mut((s, index))?.active_slot = Some(slot);
            }
        }
        Ok(())
    }

    fn activate(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(1, Some(4))?;
        if p.argc() > 1 && to_id(p.arg(1))?.as_str() == "moveskillswap" {
            let r = self.mon_of(p.arg(0))?;
            self.own_ability(r, None)?;
            if let Some(holder) = p.tag("of") {
                let other = self.mon_of(holder)?;
                self.own_ability(other, None)?;
            }
        }
        Ok(())
    }

    fn mega(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(3, Some(3))?;
        let r = self.mon_of(p.arg(0))?;
        self.vocab.species(p.arg(1))?;
        let stone = self.vocab.item(p.arg(2))?;
        let mon = self.mon_mut(r)?;
        mon.mega = true;
        mon.mega_stone = Some(stone);
        mon.can_mega_evo = false;
        Ok(())
    }

    fn transform(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(2, Some(2))?;
        let r = self.mon_of(p.arg(0))?;
        let t = self.mon_of(p.arg(1))?;
        let target = self.mon(t)?;
        let copied = target.temp_species.or(target.species);
        let boosts = target.boosts;
        let mon = self.mon_mut(r)?;
        mon.temp_species = copied;
        add_id(&mut mon.volatiles, Field::Volatiles, to_id("transform")?)?;
        mon.boosts = boosts;
        if mon.moves_base.is_none() {
            mon.moves_base = Some(mon.moves_revealed);
        }
        mon.moves_revealed = FixedVec::new();
        Ok(())
    }

    // ---- actions and hit points ----

    fn move_line(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(2, Some(3))?;
        let r = self.mon_of(p.arg(0))?;
        let move_id = self.vocab.move_(p.arg(1))?;
        let target = if p.argc() > 2 { Some(p.arg(2)) } else { None };
        let mut shown: Option<Id> = None;
        if let Some(target) = target.filter(|t| !t.is_empty() && *t != "null") {
            let (s, letter, _) = self.ref_of(target)?;
            if let Some(l) = letter {
                let mut text = Id::new();
                let who = if s == 0 { "own" } else { "opponent" };
                let letter = super::state::LETTERS.get(l).copied().unwrap_or("");
                if write!(text, "{who}:{letter}").is_err() {
                    return cap(Field::Id);
                }
                shown = Some(text);
            }
        }
        self.require_stall_outcome()?;
        self.actor = Some(Held::Live(r));
        let from = p.tag("from");
        let own_move = self.reveal_move(r, move_id, p)?;
        if own_move && self.held.corrected() && self.mon(r)?.moves_base.is_none() {
            self.note_used(p.arg(0), move_id)?;
        }
        if from.is_some_and(|tag| tag != "lockedmove") {
            return Ok(());
        }
        let Some(stall) = self.vocab.stall_moves else {
            return refuse(
                Class::Vocabulary,
                format_args!("no stall-moves table for this engine and format"),
            );
        };
        let turn = self.state.turn;
        let recent = &mut self.mon_mut(r)?.recent;
        recent.last_move = Some(move_id);
        recent.last_target = shown;
        recent.last_move_turn = Some(turn);
        self.acted(r)?;
        if has(stall, move_id.as_str()) {
            self.stalling = Some(Held::Live(r));
            self.stalling_move = move_id;
            self.stalling_side = self.ref_of(p.arg(0))?.0;
        }
        Ok(())
    }

    /// `_reveal_move`: a move no other effect called is the Pokemon's own. A called move that goes on in the next turn (a
    /// charge, a rampage) names its caller no more when a choice item forbids it. Such a line has no animation
    /// (`[still]`), as the first turn of a chosen charge has: it says nothing if that move was
    /// called since the Pokemon entered or last chose one, whatever else was called in between (Magic Bounce).
    /// Whether this one is.
    fn reveal_move(&mut self, r: MonRef, move_id: Id, p: &Parsed<'_>) -> Res<bool> {
        let place = self.vocab.moves.binary_search(&move_id.as_str());
        let Some(place) = place.ok().and_then(|at| u16::try_from(at).ok()) else {
            return index_error();
        };
        let mon = self.mon_mut(r)?;
        if p.tag("from").is_some() {
            if !mon.own && !mon.called.as_slice().contains(&place) {
                push(&mut mon.called, Field::Moves, place)?;
            }
            return Ok(false);
        }
        if p.tag("still").is_some() && mon.called.as_slice().contains(&place) {
            return Ok(false);
        }
        if move_id.as_str() != STRUGGLE {
            // No set holds Struggle: it does not end what was called.
            mon.called.clear();
        }
        if !mon.moves_revealed.as_slice().contains(&move_id) {
            push(&mut mon.moves_revealed, Field::Moves, move_id)?;
        }
        Ok(true)
    }

    /// The Pokemon shown at the position `who` names has used `move_id`, an own move.
    fn note_used(&mut self, who: &str, move_id: Id) -> Res {
        let (s, letter, _) = self.ref_of(who)?;
        let slot = letter.and_then(|at| self.disguise.get_mut(s)?.get_mut(at)?.as_mut());
        slot.map_or(Ok(()), |one| add_id(&mut one.used, Field::Moves, move_id))
    }

    fn faint(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(1, Some(1))?;
        let (s, letter, _) = self.ref_of(p.arg(0))?;
        let r = self.mon_of(p.arg(0))?;
        {
            let mon = self.mon_mut(r)?;
            mon.fainted = true;
            mon.hp_num = Some(0);
        }
        if let Some(l) = letter {
            if self.side(s)?.slot(l) == Some(r.1) {
                if let Some(slot) = self.side_mut(s)?.slots.get_mut(l) {
                    *slot = None;
                }
                if let Some(slot) = self.disguise.get_mut(s).and_then(|row| row.get_mut(l)) {
                    *slot = None;
                }
            }
        }
        self.switch_out(r)?;
        self.mon_mut(r)?.status = None;
        Ok(())
    }

    fn hp_line(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(2, Some(2))?;
        let r = self.mon_of(p.arg(0))?;
        let (before, units) = {
            let mon = self.mon(r)?;
            (mon.hp_num, mon.hp_den)
        };
        self.set_hp(r, p.arg(1), true)?;
        self.reveal_from(r, p)?;
        if p.kind == "-damage" {
            let (now, den) = {
                let mon = self.mon(r)?;
                (mon.hp_num, mon.hp_den)
            };
            if let Some(before) = before {
                if den == units {
                    let lost = before - now.unwrap_or(0);
                    if lost > 0 {
                        self.mon_mut(r)?.recent.hp_taken += lost;
                        if p.tag("from").is_none() {
                            self.change_held(false, |mon| mon.recent.hp_dealt += lost)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn sethp(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(2, Some(2))?;
        let r = self.mon_of(p.arg(0))?;
        self.set_hp(r, p.arg(1), false)
    }

    fn status(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(2, Some(2))?;
        let r = self.mon_of(p.arg(0))?;
        let found = self.vocab.status(p.arg(1))?;
        self.mon_mut(r)?.status = Some(found);
        self.reveal_from(r, p)
    }

    fn curestatus(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(2, Some(2))?;
        let r = self.mon_of(p.arg(0))?;
        self.vocab.status(p.arg(1))?;
        self.mon_mut(r)?.status = None;
        Ok(())
    }

    fn cureteam(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(1, Some(1))?;
        let (s, _, _) = self.ref_of(p.arg(0))?;
        for mon in self.side_mut(s)?.roster.as_mut_slice() {
            mon.status = None;
        }
        Ok(())
    }

    // ---- boosts ----

    fn stat(text: &str) -> Res<usize> {
        match stat_index(text) {
            Some(index) => Ok(index),
            None => refuse(
                Class::UnknownField,
                format_args!("unknown stat {}", Repr(text)),
            ),
        }
    }

    fn boost(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(3, Some(3))?;
        let r = self.mon_of(p.arg(0))?;
        let stat = Self::stat(p.arg(1))?;
        let amount = integer(p.arg(2))?;
        let held = self.mon(r)?.boosts.get(stat).copied().unwrap_or(0);
        let value = match p.kind {
            "-boost" => held + amount,
            "-unboost" => held - amount,
            _ => amount,
        };
        if value.abs() > MAX_BOOST {
            return refuse(
                Class::Malformed,
                format_args!("boost {value} is outside -{MAX_BOOST}..{MAX_BOOST}"),
            );
        }
        if let Some(slot) = self.mon_mut(r)?.boosts.get_mut(stat) {
            *slot = value;
        }
        self.reveal_from(r, p)
    }

    fn swapboost(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(2, Some(3))?;
        let source = self.mon_of(p.arg(0))?;
        let target = self.mon_of(p.arg(1))?;
        let swap = |this: &mut Self, stat: usize| -> Res {
            let a = this.mon(source)?.boosts.get(stat).copied().unwrap_or(0);
            let b = this.mon(target)?.boosts.get(stat).copied().unwrap_or(0);
            if let Some(slot) = this.mon_mut(source)?.boosts.get_mut(stat) {
                *slot = b;
            }
            if let Some(slot) = this.mon_mut(target)?.boosts.get_mut(stat) {
                *slot = a;
            }
            Ok(())
        };
        if p.argc() > 2 {
            for named in p.arg(2).split(',') {
                let stat = Self::stat(named.trim())?;
                swap(self, stat)?;
            }
        } else {
            for stat in 0..STAT_KEYS.len() {
                swap(self, stat)?;
            }
        }
        Ok(())
    }

    fn invertboost(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(1, Some(1))?;
        let r = self.mon_of(p.arg(0))?;
        for value in &mut self.mon_mut(r)?.boosts {
            *value = -*value;
        }
        Ok(())
    }

    fn clearboost(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(1, Some(1))?;
        let r = self.mon_of(p.arg(0))?;
        self.mon_mut(r)?.boosts = [0; 7];
        Ok(())
    }

    fn clearallboost(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(0, Some(0))?;
        for side in &mut self.sides {
            for mon in side.roster.as_mut_slice() {
                mon.boosts = [0; 7];
            }
        }
        Ok(())
    }

    fn clearpositiveboost(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(3, Some(3))?;
        let r = self.mon_of(p.arg(0))?;
        self.mon_of(p.arg(1))?;
        for value in &mut self.mon_mut(r)?.boosts {
            *value = (*value).min(0);
        }
        Ok(())
    }

    fn clearnegativeboost(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(1, Some(1))?;
        let r = self.mon_of(p.arg(0))?;
        for value in &mut self.mon_mut(r)?.boosts {
            *value = (*value).max(0);
        }
        Ok(())
    }

    fn copyboost(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(2, Some(2))?;
        let copier = self.mon_of(p.arg(0))?;
        let copied = self.mon_of(p.arg(1))?;
        let boosts = self.mon(copied)?.boosts;
        self.mon_mut(copier)?.boosts = boosts;
        Ok(())
    }

    // ---- field ----

    fn weather(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(1, Some(1))?;
        let found = if p.arg(0) == "none" {
            None
        } else {
            Some(self.vocab.weather(p.arg(0))?)
        };
        if found != self.state.weather {
            self.state.weather_started = found.map(|_| self.state.turn);
        }
        self.state.weather = found;
        Ok(())
    }

    fn field_effect(&self, p: &Parsed<'_>) -> Res<Id> {
        p.arity(1, Some(1))?;
        let (kind, found) = self.resolve_effect(p.arg(0))?;
        if kind >= 2 && !has(self.vocab.terrains, found.as_str()) {
            return refuse(
                Class::UnknownField,
                format_args!("{} is not a field condition", Repr(p.arg(0))),
            );
        }
        Ok(found)
    }

    fn fieldstart(&mut self, p: &Parsed<'_>) -> Res {
        let found = self.field_effect(p)?;
        let turn = self.state.turn;
        if has(self.vocab.terrains, found.as_str()) {
            if self.state.terrain != Some(found) {
                self.state.terrain_started = Some(turn);
            }
            self.state.terrain = Some(found);
            return Ok(());
        }
        add_id(
            &mut self.state.field_conditions,
            Field::FieldConditions,
            found,
        )?;
        if counter_get(self.state.field_started.as_slice(), found.as_str()).is_none() {
            push(
                &mut self.state.field_started,
                Field::FieldConditions,
                (found, turn),
            )?;
        }
        Ok(())
    }

    /// `_fieldactivate`: a field condition the engine announces only as `-fieldactivate` (Fairy Lock) is up from this turn;
    /// the `turn` line ends it after its fixed duration (`field_activations` of the history data).
    fn fieldactivate(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(1, Some(1))?;
        let Some(name) = p.arg(0).strip_prefix("move: ") else {
            return Ok(());
        };
        let found = to_id(name)?;
        if self.activation(found.as_str()).is_none() {
            return Ok(());
        }
        let turn = self.state.turn;
        add_id(
            &mut self.state.field_conditions,
            Field::FieldConditions,
            found,
        )?;
        if counter_get(self.state.field_started.as_slice(), found.as_str()).is_none() {
            push(
                &mut self.state.field_started,
                Field::FieldConditions,
                (found, turn),
            )?;
        }
        Ok(())
    }

    /// The duration of a field condition announced only by `-fieldactivate`, from the history data.
    fn activation(&self, id: &str) -> Option<i64> {
        let data = self.vocab.history?;
        data.field_activations
            .iter()
            .find(|(name, _)| *name == id)
            .map(|&(_, duration)| duration)
    }

    /// The end of the activated conditions whose duration has run out. The engine counts a condition down in the residual phase,
    /// before `|upkeep`, so an end-of-turn request already sees it gone (`early` is 1 at that line); the `turn` line is the
    /// fallback for a log without one.
    fn expire_activations(&mut self, early: i64) {
        let turn = self.state.turn;
        let Some(data) = self.vocab.history else {
            return;
        };
        for &(name, duration) in data.field_activations {
            let began = counter_get(self.state.field_started.as_slice(), name);
            if began.is_some_and(|began| turn - began >= duration - early) {
                self.state
                    .field_conditions
                    .remove_where(|id| id.as_str() == name);
                remove_counter::<FIELD_CONDITIONS>(&mut self.state.field_started, name);
            }
        }
    }

    fn fieldend(&mut self, p: &Parsed<'_>) -> Res {
        let found = self.field_effect(p)?;
        if has(self.vocab.terrains, found.as_str()) {
            if self.state.terrain == Some(found) {
                self.state.terrain = None;
                self.state.terrain_started = None;
            }
        } else {
            self.state.field_conditions.remove_where(|id| *id == found);
            remove_counter::<FIELD_CONDITIONS>(&mut self.state.field_started, found.as_str());
        }
        Ok(())
    }

    fn side_condition(&self, p: &Parsed<'_>) -> Res<(usize, Id)> {
        p.arity(2, Some(2))?;
        let Some(side) = side_prefix(p.arg(0)) else {
            return refuse(
                Class::Malformed,
                format_args!("{} is not a side", Repr(p.arg(0))),
            );
        };
        let (kind, found) = self.resolve_effect(p.arg(1))?;
        if kind == 2 {
            return refuse(
                Class::UnknownField,
                format_args!("{} is not a side condition", Repr(p.arg(1))),
            );
        }
        Ok((self.side_index(side)?, found))
    }

    /// The side-wide guard (a stalling move of the user's side) a `-singleturn` starts: the engine's side holds it until the
    /// turn's residual, so a request in the middle of the turn sees it.
    fn start_guard(&mut self, s: usize, shown: Id) -> Res {
        if !self
            .vocab
            .stall_moves
            .is_some_and(|moves| has(moves, shown.as_str()))
        {
            return Ok(());
        }
        let turn = self.state.turn;
        let side = self.side_mut(s)?;
        if counter_get(side.condition_started.as_slice(), shown.as_str()).is_none() {
            push(
                &mut side.condition_started,
                Field::SideConditions,
                (shown, turn),
            )?;
        }
        put_counter(&mut side.conditions, Field::SideConditions, shown, 1)
    }

    /// The turn's residual ends the side-wide guards (the engine prints no line for it).
    fn end_guards(&mut self) -> Res {
        let (Some(stall), ally) = (self.vocab.stall_moves, self.vocab.ally_side_moves) else {
            return Ok(());
        };
        for s in 0..2 {
            let side = self.side_mut(s)?;
            for guard in ally.iter().filter(|g| has(stall, g)) {
                remove_counter::<SIDE_CONDITIONS>(&mut side.conditions, guard);
                remove_counter::<SIDE_CONDITIONS>(&mut side.condition_started, guard);
            }
        }
        Ok(())
    }

    fn sidestart(&mut self, p: &Parsed<'_>) -> Res {
        let (s, found) = self.side_condition(p)?;
        let turn = self.state.turn;
        let side = self.side_mut(s)?;
        if counter_get(side.condition_started.as_slice(), found.as_str()).is_none() {
            push(
                &mut side.condition_started,
                Field::SideConditions,
                (found, turn),
            )?;
        }
        let layers = counter_get(side.conditions.as_slice(), found.as_str()).unwrap_or(0) + 1;
        put_counter(&mut side.conditions, Field::SideConditions, found, layers)
    }

    fn sideend(&mut self, p: &Parsed<'_>) -> Res {
        let (s, found) = self.side_condition(p)?;
        let side = self.side_mut(s)?;
        remove_counter::<SIDE_CONDITIONS>(&mut side.conditions, found.as_str());
        remove_counter::<SIDE_CONDITIONS>(&mut side.condition_started, found.as_str());
        Ok(())
    }

    fn swapsideconditions(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(0, Some(0))?;
        let [own, opponent] = &mut self.sides;
        core::mem::swap(&mut own.conditions, &mut opponent.conditions);
        core::mem::swap(&mut own.condition_started, &mut opponent.condition_started);
        Ok(())
    }

    // ---- volatile statuses, items, abilities ----

    fn volatile_start(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(2, Some(3))?;
        let r = self.mon_of(p.arg(0))?;
        let (ability, found) = self.volatile_of(p.arg(1))?;
        let derived = if ability {
            None
        } else {
            self.derived_of(found.as_str(), true)?
        };
        let changed = if found.as_str() == "typechange" {
            Some(self.type_change(p)?)
        } else {
            None
        };
        let mon = self.mon_mut(r)?;
        if ability && mon.own {
            mon.ability = Some(found);
        }
        add_id(&mut mon.volatiles, Field::Volatiles, found)?;
        if let Some((base, suffix)) = derived {
            put_derived(mon, base, suffix)?;
        }
        if let Some(types) = changed {
            mon.types = Some(types);
        }
        Ok(())
    }

    /// `_track_derived`: the `(base, suffix)` to record on a start, `None` otherwise (an end is `derived_end`).
    fn derived_of(&self, found: &str, start: bool) -> Res<Option<(Id, Id)>> {
        if self.vocab.conditions.is_none() {
            return Ok(None);
        }
        let base = self.vocab.resolve_volatile(found, None)?;
        if start && base.as_str() != found && found.starts_with(base.as_str()) {
            let suffix = found.get(base.len()..).unwrap_or("");
            return Ok(Some((
                base,
                put::<{ super::text::ID_BYTES }>(suffix, Field::Id)?,
            )));
        }
        Ok(None)
    }

    fn type_change(&self, p: &Parsed<'_>) -> Res<FixedVec<Id, TYPES>> {
        let mut types: FixedVec<Id, TYPES> = FixedVec::new();
        if p.argc() <= 2 {
            return Ok(types);
        }
        for part in p.arg(2).split('/') {
            let id = if part == TYPELESS {
                put::<{ super::text::ID_BYTES }>(TYPELESS, Field::Id)?
            } else {
                self.vocab.type_(part)?
            };
            push(&mut types, Field::Volatiles, id)?;
        }
        Ok(types)
    }

    fn volatile_end(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(2, Some(3))?;
        let r = self.mon_of(p.arg(0))?;
        let (ability, found) = self.volatile_of(p.arg(1))?;
        let base = if ability || self.vocab.conditions.is_none() {
            None
        } else {
            Some(self.vocab.resolve_volatile(found.as_str(), None)?)
        };
        let mon = self.mon_mut(r)?;
        mon.volatiles.remove_where(|id| *id == found);
        if let Some(base) = base {
            mon.derived.remove_where(|(key, _)| *key == base);
            // The engine has one volatile (`stockpile`) that the lines print as `stockpile1`, `stockpile2` and end as
            // `-end|Stockpile`: the numbered forms end with it.
            mon.volatiles
                .remove_where(|id| strip_derived(id.as_str()) == base.as_str());
        }
        if found.as_str() == "typechange" {
            mon.types = None;
        }
        Ok(())
    }

    fn item(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(2, Some(2))?;
        let r = self.mon_of(p.arg(0))?;
        let item = self.vocab.item(p.arg(1))?;
        let mon = self.mon_mut(r)?;
        if mon.own {
            mon.item = Some(item);
            mon.item_known = true;
            mon.item_lost = false;
        }
        if let Some(holder) = p.tag("of") {
            if to_id(p.tag("from").unwrap_or(""))?.as_str() == "abilityfrisk" {
                let frisker = self.mon_of(holder)?;
                let ability = self.vocab.ability("Frisk")?;
                self.own_ability(frisker, Some(ability))?;
            }
        }
        Ok(())
    }

    fn enditem(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(2, Some(2))?;
        let r = self.mon_of(p.arg(0))?;
        if !(p.arg(1).is_empty() && p.tag("from") == Some(FLING_SOURCE)) {
            self.vocab.item(p.arg(1))?;
        }
        let mon = self.mon_mut(r)?;
        if mon.own {
            mon.item = None;
            mon.item_known = true;
            mon.item_lost = true;
        }
        Ok(())
    }

    fn ability(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(2, Some(3))?;
        if p.argc() > 2 && p.arg(2) != "boost" {
            self.vocab.ability(p.arg(2))?;
        }
        let r = self.mon_of(p.arg(0))?;
        let ability = self.vocab.ability(p.arg(1))?;
        let mon = self.mon_mut(r)?;
        if mon.own {
            mon.ability = Some(ability);
        }
        mon.ability_suppressed = false;
        if let (Some(source), Some(holder)) = (p.tag("from"), p.tag("of")) {
            if matches!(to_id(source)?.as_str(), "abilitytrace" | "moveroleplay") {
                let other = self.mon_of(holder)?;
                self.own_ability(other, Some(ability))?;
            }
        }
        Ok(())
    }

    fn endability(&mut self, p: &Parsed<'_>) -> Res {
        p.arity(1, Some(1))?;
        let r = self.mon_of(p.arg(0))?;
        self.mon_mut(r)?.ability_suppressed = true;
        Ok(())
    }

    // ---- output ----

    /// `state.to_dict()` as the canonical JSON the reference's record carries.
    ///
    /// # Errors
    /// [`StateError`].
    pub fn write_state<W: Write>(&self, w: &mut JsonWriter<'_, W>) -> Result<(), StateError> {
        w.begin_object()?;
        self.state.write_head(w)?;
        if let Some(history) = &self.history {
            w.key("history")?;
            match history.refused_code() {
                Err(field) => return Err(StateError::Cap(field)),
                Ok(Some(code)) => {
                    w.begin_object()?;
                    w.key("refused")?;
                    w.string(code)?;
                    w.end_object()?;
                }
                Ok(None) => match history.write_facts(w) {
                    Ok(()) => {}
                    Err(FactsError::Write(error)) => return Err(StateError::Write(error)),
                    Err(FactsError::Refused(_)) => {
                        return Err(StateError::Write(WriteError::State));
                    }
                },
            }
        }
        w.key("opponent")?;
        self.side(1)
            .map_err(|_| StateError::Write(WriteError::State))?
            .write(w, self.state.turn)?;
        w.key("own")?;
        self.side(0)
            .map_err(|_| StateError::Write(WriteError::State))?
            .write(w, self.state.turn)?;
        self.state.write_tail(w)?;
        w.end_object()?;
        Ok(())
    }
}

/// `_Passed`.
struct Passed {
    boosts: [i64; 7],
    volatiles: FixedVec<Id, VOLATILES>,
    ability_suppressed: bool,
    derived: FixedVec<(Id, Id), DERIVED>,
}

fn put_derived(mon: &mut Mon, base: Id, suffix: Id) -> Res {
    if let Some(entry) = mon
        .derived
        .as_mut_slice()
        .iter_mut()
        .find(|(k, _)| *k == base)
    {
        entry.1 = suffix;
        return Ok(());
    }
    push(&mut mon.derived, Field::Derived, (base, suffix))
}

#[cfg(test)]
mod tests {
    extern crate std;

    use std::borrow::ToOwned;
    use std::boxed::Box;
    use std::format;
    use std::string::{String, ToString};
    use std::vec;
    use std::vec::Vec;

    use super::*;
    use crate::history::{HistoryData, StallCounter};
    use crate::reducer::request::ReqMove;

    /// The reducer is a fixed-capacity value that every caller holds, and a debug build holds several copies of it at once (the
    /// build, the `Result` it is returned in, a move into a box); the bounds keep one copy a fraction of a 2 MB thread stack,
    /// so a capacity raised without a thought for them fails here, not as a stack overflow in a worker.
    #[test]
    fn the_reducer_and_its_parts_stay_small_enough_for_a_thread_stack() {
        use core::mem::size_of;
        let sizes = format!(
            "mon {} side {} reducer {}",
            size_of::<Mon>(),
            size_of::<Side>(),
            size_of::<Reducer<'static>>()
        );
        assert!(size_of::<Mon>() <= 8 * 1024, "{sizes}");
        assert!(size_of::<Side>() <= 128 * 1024, "{sizes}");
        assert!(size_of::<Reducer<'static>>() <= 512 * 1024, "{sizes}");
    }
    use crate::reducer::state::PP;

    /// The PP entries one Pokemon holds: 64 distinct move ids, the 65th refused.
    const PP_CAPACITY: usize = 64;

    #[test]
    fn both_readers_hold_the_same_pp_capacity() {
        assert_eq!(PP, PP_CAPACITY);
        assert_eq!(crate::public::PP, PP_CAPACITY);
    }

    /// A reducer is a fixed-capacity value of hundreds of kilobytes: the tests run on a stack that holds it.
    fn big(body: impl FnOnce() + Send + 'static) {
        std::thread::Builder::new()
            .stack_size(256 << 20)
            .spawn(body)
            .unwrap()
            .join()
            .unwrap();
    }

    fn leak(mut list: Vec<&'static str>) -> &'static [&'static str] {
        list.sort_unstable();
        list.dedup();
        Box::leak(list.into_boxed_slice())
    }

    fn numbered(prefix: &str, count: usize) -> Vec<&'static str> {
        (1..=count)
            .map(|n| &*Box::leak(format!("{prefix}{n:02}").into_boxed_str()))
            .collect()
    }

    /// `count` distinct moves the test vocabulary knows (a request naming another is refused as vocabulary before any capacity).
    fn known_moves(count: usize) -> Vec<&'static str> {
        let mut ids = numbered("m", 30);
        ids.extend(numbered("qg", 10));
        ids.extend(numbered("x", 30));
        assert!(
            count <= ids.len(),
            "the test vocabulary knows {} moves",
            ids.len()
        );
        ids.truncate(count);
        ids
    }

    const HISTORY: HistoryData<'static> = HistoryData {
        stall_moves: &["protect"],
        ally_side_moves: &[],
        stall_counter: StallCounter {
            start: 1,
            factor: 3,
            max: 729,
        },
        action_source_ids: &[],
        external_action_source_ids: &[],
        eat_tags: &[],
        steal_eat_tags: &[],
        gem_tags: &[],
        direct_end_items: &[],
        eaten_berries: &[],
        last_item_restorer_ids: &[],
        last_item_taker_ids: &[],
        item_use_source_ids: &[],
        slot_conditions: &[],
        null_cant_reasons: &[],
        protect_breaker_moves: &[],
        volatile_not_copied: &[],
        shed_tail_copies: &[],
        smart_target_moves: &[],
        multiaccuracy_moves: &[],
        field_activations: &[("fairylock", 2)],
        protocol_starts: &[],
        volatile_overwrites: &[],
        field_removals: &[],
    };

    /// A vocabulary of small lists; `conditions` is `None` for a version 1 table.
    fn vocab(version2: bool, history: bool) -> Vocab<'static> {
        let mut moves = numbered("m", 30);
        moves.extend(numbered("x", 30));
        moves.extend(["protect", "tackle", "gastroacid"]);
        let mut conditions = numbered("v", 20);
        conditions.extend(["da", "db", "dc", "dd", "de", "gastroacid", "substitute"]);
        let ally: Vec<&'static str> = numbered("qg", 10);
        moves.extend(ally.iter().copied());
        let mut stall: Vec<&'static str> = vec!["protect"];
        stall.extend(ally.iter().copied());
        Vocab {
            species: Box::leak(Box::new([("a", "a"), ("amega", "a"), ("b", "b")])),
            moves: leak(moves),
            items: leak(vec!["leftovers", "sitrus"]),
            abilities: leak(vec!["frisk", "illusion", "pressure"]),
            statuses: leak(vec!["brn", "par"]),
            weathers: leak(vec!["sunnyday"]),
            terrains: leak(vec!["grassyterrain"]),
            types: leak(vec!["fire", "grass", "ice", "rock", "water"]),
            conditions: version2.then(|| leak(conditions)),
            not_copied: Some(leak(vec!["da"])),
            shed_tail_copies: Some(leak(vec!["substitute"])),
            stall_moves: Some(leak(stall)),
            ally_side_moves: leak(ally),
            form_abilities: &[],
            history: history.then_some(&HISTORY),
        }
    }

    fn team(count: usize) -> Vec<TeamSet<'static>> {
        let names: Vec<&'static str> = (0..count)
            .map(|n| &*Box::leak(format!("P{n}").into_boxed_str()))
            .collect();
        names
            .into_iter()
            .map(|name| TeamSet {
                species: Some("a"),
                name: Some(name),
                item: Some("leftovers"),
                ability: Some("pressure"),
                moves: Some(&["m01", "m02"]),
                level: Some(50),
                gender: Some("F"),
                nature: None,
            })
            .collect()
    }

    const HEADER: [&str; 9] = [
        "|gametype|doubles",
        "|player|p1|Al|",
        "|player|p2|Bo|",
        "|teamsize|p1|2",
        "|teamsize|p2|6",
        "|start",
        "|switch|p1a: P0|a, L50, F|100/100",
        "|switch|p2a: O|b, L50|100/100",
        "|turn|1",
    ];

    fn start(vocab: &Vocab<'static>) -> Reducer<'static> {
        let leaked: &'static Vocab<'static> = Box::leak(Box::new(*vocab));
        let mut reducer = Reducer::new("p1", &team(2), leaked).unwrap();
        for line in HEADER {
            reducer.feed(line).unwrap();
        }
        reducer
    }

    #[test]
    fn a_field_condition_announced_only_by_fieldactivate_lasts_its_duration() {
        let up = |reducer: &Reducer<'static>| {
            (
                reducer
                    .state
                    .field_conditions
                    .as_slice()
                    .iter()
                    .any(|id| id.as_str() == "fairylock"),
                counter_get(reducer.state.field_started.as_slice(), "fairylock"),
            )
        };
        let mut reducer = start(&vocab(true, true));
        reducer.feed("|-fieldactivate|move: Fairy Lock").unwrap();
        assert_eq!(up(&reducer), (true, Some(1)));
        reducer.feed("|-fieldactivate|move: Fairy Lock").unwrap();
        assert_eq!(up(&reducer), (true, Some(1)));
        reducer.feed("|upkeep").unwrap();
        assert_eq!(up(&reducer), (true, Some(1)));
        reducer.feed("|turn|2").unwrap();
        assert_eq!(up(&reducer), (true, Some(1)));
        reducer.feed("|upkeep").unwrap();
        assert_eq!(up(&reducer), (false, None));
        reducer.feed("|-fieldactivate|move: Fairy Lock").unwrap();
        assert_eq!(up(&reducer), (true, Some(2)));
        reducer.feed("|turn|4").unwrap();
        assert_eq!(up(&reducer), (false, None));
        // other `-fieldactivate` lines change nothing, and a reducer without the history data keeps the old state
        reducer.feed("|-fieldactivate|move: Pay Day").unwrap();
        reducer.feed("|-fieldactivate|Delta Stream").unwrap();
        assert_eq!(up(&reducer), (false, None));
        assert!(reducer.feed("|-fieldactivate").is_err());
        let mut bare = start(&vocab(true, false));
        bare.feed("|-fieldactivate|move: Fairy Lock").unwrap();
        bare.feed("|turn|2").unwrap();
        assert_eq!(up(&bare), (false, None));
    }

    #[test]
    fn a_side_wide_guard_is_a_condition_of_its_side_until_the_turns_residual() {
        let held = |reducer: &Reducer<'static>, side: usize| {
            let side = reducer.sides.get(side).unwrap();
            (
                counter_get(side.conditions.as_slice(), "qg01"),
                counter_get(side.condition_started.as_slice(), "qg01"),
            )
        };
        let mut reducer = start(&vocab(true, true));
        assert_eq!(held(&reducer, 0), (None, None));
        reducer.feed("|move|p1a: P0|qg01|p1a: P0").unwrap();
        reducer.feed("|-singleturn|p1a: P0|move: qg01").unwrap();
        assert_eq!(held(&reducer, 0), (Some(1), Some(1)));
        assert_eq!(held(&reducer, 1), (None, None));
        // a second use in the turn keeps the one entry and the turn it started
        reducer.feed("|-singleturn|p1a: P0|move: qg01").unwrap();
        assert_eq!(held(&reducer, 0), (Some(1), Some(1)));
        reducer.feed("|upkeep").unwrap();
        assert_eq!(held(&reducer, 0), (None, None));
        // the turn line takes it off as well, and a guard of the other side is that side's
        reducer.feed("|-singleturn|p2a: O|move: qg01").unwrap();
        assert_eq!(held(&reducer, 1), (Some(1), Some(1)));
        reducer.feed("|turn|2").unwrap();
        assert_eq!(held(&reducer, 1), (None, None));
        // a vocabulary without the stall table has no guard to start
        let mut v = vocab(true, false);
        v.stall_moves = None;
        let mut bare = start(&v);
        bare.feed("|-singleturn|p1a: P0|move: qg01").unwrap();
        bare.feed("|upkeep").unwrap();
        assert_eq!(held(&bare, 0), (None, None));
    }

    /// Feed lines until one fails; the failure and its position.
    fn fails(vocab: &Vocab<'static>, lines: &[String]) -> Option<(usize, Fail)> {
        let mut reducer = start(vocab);
        for (at, line) in lines.iter().enumerate() {
            if let Err(fail) = reducer.feed(line) {
                return Some((at, fail));
            }
        }
        None
    }

    fn lines(items: impl IntoIterator<Item = String>) -> Vec<String> {
        items.into_iter().collect()
    }

    fn assert_cap(vocab: &Vocab<'static>, input: &[String], field: Field) {
        match fails(vocab, input) {
            Some((at, Fail::Cap(got))) => {
                assert_eq!(got, field);
                assert_eq!(at, input.len() - 1, "overflow at the last line only");
            }
            other => panic!("expected an overflow of {field:?}, got {other:?}"),
        }
    }

    fn refused(vocab: &Vocab<'static>, input: &[&str]) -> (Class, String) {
        let owned: Vec<String> = input.iter().map(ToString::to_string).collect();
        match fails(vocab, &owned) {
            Some((_, Fail::Refuse(class, message))) => (class, message.as_str().to_owned()),
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn a_full_list_refuses_and_never_truncates_in_every_list_of_the_state() {
        big(|| {
            let v = vocab(true, false);
            // volatiles (16)
            let input = lines((1..=17).map(|n| format!("|-start|p2a: O|v{n:02}")));
            assert_cap(&v, &input, Field::Volatiles);
            assert!(fails(&v, &input[..16]).is_none());
            // derived suffixes (4 conditions), each start also a volatile
            let input = lines(
                ["da1", "db1", "dc1", "dd1", "de1"]
                    .iter()
                    .map(|id| format!("|-start|p2a: O|{id}")),
            );
            assert_cap(&v, &input, Field::Derived);
            // revealed moves (16)
            let input = lines((1..=17).map(|n| format!("|move|p2a: O|m{n:02}|p1a: P0")));
            assert_cap(&v, &input, Field::Moves);
            assert!(fails(&v, &input[..16]).is_none());
            // types of a type change (4)
            let input = lines(["|-start|p2a: O|typechange|fire/grass/ice/rock/water".to_owned()]);
            assert_cap(&v, &input, Field::Volatiles);
            // side conditions (23) and their start turns
            let input = lines((1..=24).map(|n| format!("|-sidestart|p1: Al|move: m{n:02}")));
            assert_cap(&v, &input, Field::SideConditions);
            // field conditions (9)
            let input = lines((1..=10).map(|n| format!("|-fieldstart|move: m{n:02}")));
            assert_cap(&v, &input, Field::FieldConditions);
            // the side-condition stalling moves of a turn (8 per game)
            let input = lines((1..=9).map(|n| format!("|-singleturn|p1a: P0|move: qg{n:02}")));
            assert_cap(&v, &input, Field::Flags);
            // opponent roster (12)
            let mut reducer = start(&v);
            let mut got = None;
            for _ in 0..12 {
                if let Err(fail) = reducer.feed("|poke|p2|b, L50") {
                    got = Some(fail);
                }
            }
            assert!(matches!(got, Some(Fail::Cap(Field::Roster))));
        });
    }

    #[test]
    fn a_text_or_a_name_too_long_for_its_slot_refuses_as_an_overflow() {
        big(|| {
            let v = vocab(true, false);
            let long = "x".repeat(200);
            for line in [
                format!("|player|p1|{long}"),
                format!("|tier|{long}"),
                format!("|switch|p2b: {long}|b, L50|100/100"),
            ] {
                let (at, got) = fails(&v, &[line]).map_or((9, None), |(a, f)| (a, Some(f)));
                assert_eq!(at, 0);
                assert!(matches!(got, Some(Fail::Cap(_))), "{got:?}");
            }
            // an id longer than any the engine has
            let line = format!("|switch|p2b: Q|{}, L50|100/100", "z".repeat(41));
            assert!(matches!(
                fails(&v, &[line]),
                Some((0, Fail::Cap(Field::Id)))
            ));
            // a message longer than a refusal holds
            let line = format!("|-fieldstart|{}", " ".repeat(600));
            assert!(matches!(
                fails(&v, &[line]),
                Some((0, Fail::Cap(Field::Text)))
            ));
            // an own team of a name longer than a nickname
            let mut set = team(1);
            let name: &'static str = Box::leak("n".repeat(70).into_boxed_str());
            set[0].name = Some(name);
            assert!(matches!(
                Reducer::new("p1", &set, Box::leak(Box::new(v))),
                Err(Fail::Cap(Field::Nickname))
            ));
            // more own Pokemon than the roster holds, and more moves than a set holds
            assert!(matches!(
                Reducer::new("p1", &team(13), Box::leak(Box::new(v))),
                Err(Fail::Cap(Field::Roster))
            ));
            let mut set = team(1);
            let moves: &'static [&'static str] = Box::leak(numbered("m", 9).into_boxed_slice());
            set[0].moves = Some(moves);
            assert!(matches!(
                Reducer::new("p1", &set, Box::leak(Box::new(v))),
                Err(Fail::Cap(Field::Moves))
            ));
        });
    }

    fn request_for<'a>(
        entries: &'a [ReqMon<'a>],
        actives: &'a [ReqActive<'a>],
    ) -> RequestInput<'a> {
        RequestInput {
            kind: ReqKind::Move,
            entries,
            actives,
        }
    }

    fn entry<'a>(stats: &'a [(&'a str, i64)], moves: &'a [&'a str]) -> ReqMon<'a> {
        ReqMon {
            ident: "p1: P0",
            details: "a, L50, F",
            condition: "100/100",
            item: Some("leftovers"),
            ability: Some("pressure"),
            base_ability: None,
            active: true,
            stats,
            moves,
        }
    }

    #[test]
    fn a_request_larger_than_a_slot_refuses_as_an_overflow() {
        big(|| {
            let v = vocab(true, false);
            let move_ids = known_moves(PP_CAPACITY + 1);
            let rows: Vec<ReqMove<'_>> = move_ids
                .iter()
                .map(|id| ReqMove {
                    object: true,
                    extra: &[],
                    id: Some(id),
                    pp: Some(5),
                    maxpp_numeric: true,
                })
                .collect();
            let run = |input: &RequestInput<'_>| {
                let mut reducer = start(&v);
                reducer.feed_request("|request|{}", Ok(input))
            };
            // move PP of one Pokemon (PP)
            let entries = [entry(&[], &[])];
            let active = [ReqActive::Entry {
                extra: &[],
                moves: &rows,
                mega: false,
            }];
            assert!(matches!(
                run(&request_for(&entries, &active)),
                Err(Fail::Cap(Field::Pp))
            ));
            let ok = [ReqActive::Entry {
                extra: &[],
                moves: &rows[..PP_CAPACITY],
                mega: true,
            }];
            assert!(run(&request_for(&entries, &ok)).is_ok());
            // the stats and the moves an entry lists
            let stats: Vec<(&str, i64)> = move_ids.iter().take(9).map(|k| (*k, 1)).collect();
            let entries = [entry(&stats, &[])];
            assert!(matches!(
                run(&request_for(&entries, &[])),
                Err(Fail::Cap(Field::Stats))
            ));
            let entries = [entry(&[], &move_ids[..9])];
            assert!(matches!(
                run(&request_for(&entries, &[])),
                Err(Fail::Cap(Field::Moves))
            ));
            // more entries than any request lists
            let entries: Vec<ReqMon<'_>> = (0..17).map(|_| entry(&[], &[])).collect();
            assert!(matches!(
                run(&request_for(&entries, &[])),
                Err(Fail::Cap(Field::Roster))
            ));
        });
    }

    #[test]
    fn the_pp_of_every_move_a_copying_pokemon_listed_is_kept_and_written() {
        big(|| {
            let v = vocab(true, false);
            let move_ids = known_moves(PP_CAPACITY);
            let entries = [entry(&[], &[])];
            let mut reducer = start(&v);
            // A Ditto that copied a new foe each time lists four new moves in each request.
            for group in move_ids.chunks(4) {
                let rows: Vec<ReqMove<'_>> = group
                    .iter()
                    .map(|id| ReqMove {
                        object: true,
                        extra: &[],
                        id: Some(id),
                        pp: Some(5),
                        maxpp_numeric: true,
                    })
                    .collect();
                let active = [ReqActive::Entry {
                    extra: &[],
                    moves: &rows,
                    mega: false,
                }];
                reducer
                    .feed_request("|request|{}", Ok(&request_for(&entries, &active)))
                    .unwrap();
            }
            let mut text = String::new();
            let mut writer = JsonWriter::new(&mut text);
            reducer.write_state(&mut writer).unwrap();
            // The keys are sorted, so the first listed move opens the entries of the Pokemon the requests named.
            let (_, after_first) = text.split_once("\"m01\":5").unwrap();
            let (rest, _) = after_first.split_once('}').unwrap();
            assert_eq!(rest.matches(":5").count() + 1, PP_CAPACITY);
            // The next new move is a refusal, not a truncation.
            let one = [ReqMove {
                object: true,
                extra: &[],
                id: Some("tackle"),
                pp: Some(5),
                maxpp_numeric: true,
            }];
            let active = [ReqActive::Entry {
                extra: &[],
                moves: &one,
                mega: false,
            }];
            assert!(matches!(
                reducer.feed_request("|request|{}", Ok(&request_for(&entries, &active))),
                Err(Fail::Cap(Field::Pp))
            ));
        });
    }

    #[test]
    fn the_history_overflows_through_the_request_and_the_state_says_so() {
        big(|| {
            let v = vocab(true, true);
            let move_ids = numbered("m", 33);
            let rows = |count: usize| -> Vec<ReqMove<'_>> {
                move_ids
                    .iter()
                    .take(count)
                    .map(|id| ReqMove {
                        object: true,
                        extra: &[],
                        id: Some(id),
                        pp: None,
                        maxpp_numeric: true,
                    })
                    .collect()
            };
            let entries = [entry(&[], &[])];
            // more ids than the request buffer holds (32)
            let many = rows(33);
            let active = [ReqActive::Entry {
                extra: &[],
                moves: &many,
                mega: false,
            }];
            let mut reducer = start(&v);
            assert!(matches!(
                reducer.feed_request("|request|{}", Ok(&request_for(&entries, &active))),
                Err(Fail::Cap(Field::Moves))
            ));
            // seventeen ids fit the buffer and overflow the history reader (16), which keeps the failure for the state
            let nine = rows(17);
            let active = [ReqActive::Entry {
                extra: &[],
                moves: &nine,
                mega: false,
            }];
            let mut reducer = start(&v);
            reducer
                .feed_request("|request|{}", Ok(&request_for(&entries, &active)))
                .unwrap();
            let mut text = String::new();
            let mut writer = JsonWriter::new(&mut text);
            assert_eq!(
                reducer.write_state(&mut writer),
                Err(StateError::Cap(Field::Moves))
            );
        });
    }

    #[test]
    fn the_state_names_the_history_it_has_or_leaves_the_key_out() {
        big(|| {
            let with = start(&vocab(true, true));
            let mut text = String::new();
            let mut writer = JsonWriter::new(&mut text);
            with.write_state(&mut writer).unwrap();
            writer.finish().unwrap();
            assert!(text.contains("\"history\":{"), "{text}");
            let without = start(&vocab(true, false));
            let mut text = String::new();
            let mut writer = JsonWriter::new(&mut text);
            without.write_state(&mut writer).unwrap();
            writer.finish().unwrap();
            assert!(!text.contains("history"), "{text}");
            // a refusal of the history is the state's `refused` code
            let mut stalled = start(&vocab(true, true));
            stalled.feed("|move|p2a: O|protect|p2a: O").unwrap();
            let mut text = String::new();
            let mut writer = JsonWriter::new(&mut text);
            stalled.write_state(&mut writer).unwrap();
            writer.finish().unwrap();
            assert!(
                text.contains("\"history\":{\"refused\":\"stall_unresolved\"}"),
                "{text}"
            );
        });
    }

    #[test]
    fn a_construction_refuses_in_the_reference_order() {
        big(|| {
            let v: &'static Vocab<'static> = Box::leak(Box::new(vocab(true, false)));
            let refuse_of = |result: Res<Reducer<'static>>| match result {
                Err(Fail::Refuse(class, message)) => (class, message.as_str().to_owned()),
                other => panic!("{other:?}"),
            };
            let (class, message) = refuse_of(Reducer::new("p3", &team(1), v));
            assert_eq!(
                (class, message.as_str()),
                (Class::Malformed, "unsupported player 'p3'")
            );
            for (key, edit) in [
                (
                    "species",
                    (|s: &mut TeamSet<'static>| s.species = None) as fn(&mut _),
                ),
                ("name", |s| s.name = None),
                ("item", |s| s.item = None),
                ("ability", |s| s.ability = None),
                ("moves", |s| s.moves = None),
                ("level", |s| s.level = None),
                ("gender", |s| s.gender = None),
            ] {
                let mut set = team(1);
                edit(&mut set[0]);
                let (_, message) = refuse_of(Reducer::new("p1", &set, v));
                assert_eq!(message, format!("own team set lacks '{key}'"));
            }
            let mut set = team(2);
            set[1].name = set[0].name;
            let (_, message) = refuse_of(Reducer::new("p1", &set, v));
            assert!(message.starts_with("own team has two Pokemon"));
            let mut set = team(1);
            set[0].species = Some("nobody");
            let (class, _) = refuse_of(Reducer::new("p1", &set, v));
            assert_eq!(class, Class::Vocabulary);
            // an empty nickname is the species, an empty item is none, an empty gender is none
            let mut set = team(1);
            set[0].name = Some("");
            set[0].item = Some("");
            set[0].gender = Some("");
            let reducer = Reducer::new("p1", &set, v).unwrap();
            let mut text = String::new();
            let mut writer = JsonWriter::new(&mut text);
            reducer.write_state(&mut writer).unwrap();
            writer.finish().unwrap();
            assert!(text.contains("\"name\":\"a\""), "{text}");
        });
    }

    #[test]
    fn a_request_line_has_its_own_entry_point_and_a_swap_position_chr_cannot_take_crashes() {
        big(|| {
            let v = vocab(true, false);
            let got = fails(&v, &["|request|{}".to_owned()]);
            assert!(matches!(got, Some((0, Fail::Unsupported(REQUEST_PATH)))));
            let got = fails(&v, &["|swap|p1a: P0|99999999".to_owned()]);
            assert!(matches!(got, Some((0, Fail::Unsupported(CRASH)))));
        });
    }

    fn roster_of(reducer: &Reducer<'_>, side: usize) -> Vec<Mon> {
        reducer.sides[side].roster.as_slice().to_vec()
    }

    #[test]
    fn an_own_request_finds_an_illusion_user_before_its_replace() {
        big(|| {
            let v = vocab(true, false);
            let mut reducer = start(&v);
            let mut input = entry(&[], &[]);
            input.ability = Some("illusion");
            input.ident = "p1: P1";
            let entries = [input];
            reducer
                .feed_request("|request|{}", Ok(&request_for(&entries, &[])))
                .unwrap();
            let own = roster_of(&reducer, 0);
            assert_eq!(own[1].active_slot, Some(0));
            assert_eq!(own[0].active_slot, None);
            assert_eq!(reducer.sides[0].slot(0), Some(1));
            assert!(reducer.disguise_at(0, 0).is_none());
            // the position now holds the real Pokemon: a replace there names it
            reducer.feed("|replace|p1a: P1|a, L50, F").unwrap();
            let (class, message) = match reducer.feed("|replace|p1a: Q|a, L50, F") {
                Err(Fail::Refuse(class, message)) => (class, message.as_str().to_owned()),
                other => panic!("{other:?}"),
            };
            assert_eq!(
                (class, message.as_str()),
                (Class::Illusion, "a replace with no disguise on record")
            );
        });
    }

    #[test]
    fn a_replace_names_the_real_pokemon_and_puts_the_shown_one_back() {
        big(|| {
            let v = vocab(true, false);
            let mut reducer = start(&v);
            for line in [
                "|clearpoke",
                "|poke|p2|a, L50",
                "|poke|p2|b, L50",
                "|switch|p2b: Shown|a, L50|50/100",
                "|-damage|p2b: Shown|20/100",
                "|replace|p2b: Zorua|b, L50, F|30/100",
            ] {
                reducer.feed(line).unwrap();
            }
            let opponent = roster_of(&reducer, 1);
            assert_eq!(opponent.len(), 2);
            assert_eq!(opponent[1].name.as_ref().map(Name::as_str), Some("Zorua"));
            assert_eq!(opponent[1].hp_num, Some(30));
            assert_eq!(
                opponent[1].ability.as_ref().map(Id::as_str),
                Some("illusion")
            );
            assert_eq!(opponent[1].active_slot, Some(1));
            assert!(opponent[0].name.is_none() && opponent[0].hp_num.is_none());
            assert_eq!(reducer.sides[1].slot(1), Some(1));
            // the disguise is gone
            assert!(reducer.disguise_at(1, 1).is_none());
            for (line, class, words) in [
                (
                    "|replace|p2c: X|b, L50",
                    Class::Malformed,
                    "replace names a position nobody holds",
                ),
                (
                    "|replace|p2: X|b, L50",
                    Class::Malformed,
                    "replace names a position nobody holds",
                ),
            ] {
                match reducer.feed(line) {
                    Err(Fail::Refuse(got, message)) => {
                        assert_eq!((got, message.as_str()), (class, words));
                    }
                    other => panic!("{other:?}"),
                }
            }
        });
    }

    #[test]
    fn an_item_a_disguised_pokemon_received_moves_to_the_real_one_on_the_replace() {
        big(|| {
            let v = vocab(true, false);
            let mut reducer = start(&v);
            for line in [
                "|clearpoke",
                "|poke|p2|a, L50",
                "|poke|p2|b, L50",
                "|switch|p2b: Shown|a, L50|50/100",
                // a Trick lands on the shown entry, which is the Illusion user
                "|-item|p2b: Shown|Leftovers|[from] move: Trick",
            ] {
                reducer.feed(line).unwrap();
            }
            let shown = roster_of(&reducer, 1);
            assert_eq!(shown[0].item.as_ref().map(Id::as_str), Some("leftovers"));
            reducer
                .feed("|replace|p2b: Zorua|b, L50, F|30/100")
                .unwrap();
            let opponent = roster_of(&reducer, 1);
            // the real Pokemon holds the item, and the shown entry is back as it was at the switch-in
            assert_eq!(opponent[1].item.as_ref().map(Id::as_str), Some("leftovers"));
            assert!(opponent[0].item.is_none() && !opponent[0].item_known);
        });
    }

    #[test]
    fn frisk_shows_the_targets_item_and_names_the_frisker_s_ability() {
        big(|| {
            let v = vocab(true, false);
            let mut reducer = start(&v);
            for line in [
                "|clearpoke",
                "|poke|p2|a, L50",
                "|switch|p1a: P1|a, L50|100/100",
                "|switch|p2a: X|a, L50|100/100",
                "|-item|p2a: X|Leftovers|[from] ability: Frisk|[of] p1a: P1",
            ] {
                reducer.feed(line).unwrap();
            }
            let target = roster_of(&reducer, 1);
            assert_eq!(target[0].item.as_ref().map(Id::as_str), Some("leftovers"));
            let frisker = roster_of(&reducer, 0);
            let named = frisker
                .iter()
                .find(|m| m.name.as_ref().map(Name::as_str) == Some("P1"))
                .unwrap();
            assert_eq!(named.ability.as_ref().map(Id::as_str), Some("frisk"));
        });
    }

    #[test]
    fn a_fainted_opponent_shown_again_keeps_its_faint_on_an_entry_of_its_own() {
        big(|| {
            let v = vocab(true, false);
            let mut reducer = start(&v);
            for line in ["|faint|p2a: O", "|switch|p2a: O|b, L50|100/100"] {
                reducer.feed(line).unwrap();
            }
            let opponent = roster_of(&reducer, 1);
            assert_eq!(opponent.len(), 2);
            assert!(!opponent[0].fainted && !opponent[0].phantom);
            assert!(opponent[1].fainted && opponent[1].phantom);
            assert_eq!(opponent[0].active_slot, Some(0));
        });
    }

    #[test]
    fn a_pokemon_shown_in_a_second_position_gets_an_entry_until_something_says_which() {
        big(|| {
            let v = vocab(true, false);
            let mut reducer = start(&v);
            reducer.feed("|switch|p1b: P0|a, L50, F|100/100").unwrap();
            let own = roster_of(&reducer, 0);
            assert_eq!(own.len(), 3);
            assert!(own[2].phantom && own[2].active_slot == Some(1));
            assert_eq!(reducer.pairs.len(), 1);
            let mut input = entry(&[], &[]);
            input.ident = "p1: P0";
            let mut other = entry(&[], &[]);
            other.ident = "p1: P1";
            let entries = [input, other];
            let got = reducer.feed_request("|request|{}", Ok(&request_for(&entries, &[])));
            match got {
                Err(Fail::Refuse(class, message)) => assert_eq!(
                    (class, message.as_str()),
                    (
                        Class::Illusion,
                        "an own Pokemon the request cannot tell from its twin"
                    )
                ),
                other => panic!("{other:?}"),
            }
            // an opponent shown in two positions, and the added entry shown again
            let mut reducer = start(&v);
            for line in [
                "|switch|p2b: O|b, L50|100/100",
                "|switch|p2b: Q|b, L50|100/100",
                "|switch|p2b: O|b, L50|100/100",
            ] {
                reducer.feed(line).unwrap();
            }
            let opponent = roster_of(&reducer, 1);
            assert_eq!(opponent.len(), 3);
            assert!(opponent[1].phantom && !opponent[2].phantom);
            assert_eq!(
                (reducer.pairs.len(), reducer.sides[1].slot(1)),
                (1, Some(1))
            );
            reducer.feed("|clearpoke").unwrap();
            assert_eq!(reducer.pairs.len(), 0);
        });
    }

    const SHEET: &str = "a||leftovers|pressure|m01,m02|||F|||50|";

    fn raw(vocab: &Vocab<'static>, team: &[TeamSet<'static>]) -> Reducer<'static> {
        let leaked: &'static Vocab<'static> = Box::leak(Box::new(*vocab));
        Reducer::new("p1", team, leaked).unwrap()
    }

    fn refusal_of(reducer: &mut Reducer<'static>, line: &str) -> (Class, String) {
        match reducer.feed(line) {
            Err(Fail::Refuse(class, message)) => (class, message.as_str().to_owned()),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_team_sheet_is_kept_and_checked_against_the_own_team_and_the_preview() {
        big(|| {
            let v = vocab(true, false);
            let two = format!("|showteam|p1|{SHEET}]{SHEET}");
            let mut reducer = raw(&v, &team(2));
            reducer.feed(&two).unwrap();
            assert_eq!(reducer.sides[0].sheet.as_ref().map(FixedVec::len), Some(2));
            let mut text = String::new();
            let mut writer = JsonWriter::new(&mut text);
            reducer.write_state(&mut writer).unwrap();
            writer.finish().unwrap();
            assert!(text.contains("\"sheet\":[{\"ability\":\"pressure\",\"gender\":\"F\""));
            assert_eq!(
                refusal_of(&mut reducer, &two).1,
                "a second team sheet for one side"
            );
            // the own sheet is the own team: size, level, gender, nature
            let mut fresh = raw(&v, &team(2));
            assert_eq!(
                refusal_of(&mut fresh, &format!("|showteam|p1|{SHEET}")).1,
                "the own team sheet is not the own team"
            );
            let changed = SHEET.replace("|50|", "|51|");
            assert_eq!(
                refusal_of(&mut fresh, &format!("|showteam|p1|{changed}]{SHEET}")).1,
                "the own team sheet is not the own team"
            );
            let male = SHEET.replace('F', "M");
            assert_eq!(
                refusal_of(&mut fresh, &format!("|showteam|p1|{male}]{SHEET}")).1,
                "the own team sheet is not the own team"
            );
            // an unset gender is open, `N` is no gender, a nature is checked when the team has one
            let mut set = team(1);
            set[0].gender = Some("");
            raw(&v, &set).feed(&format!("|showteam|p1|{male}")).unwrap();
            set[0].gender = Some("N");
            let none = SHEET.replace('F', "");
            raw(&v, &set).feed(&format!("|showteam|p1|{none}")).unwrap();
            assert!(
                raw(&v, &set)
                    .feed(&format!("|showteam|p1|{SHEET}"))
                    .is_err()
            );
            set[0].gender = Some("F");
            set[0].nature = Some("Adamant");
            let adamant = SHEET.replace("m02|||", "m02|Adamant||");
            raw(&v, &set)
                .feed(&format!("|showteam|p1|{adamant}"))
                .unwrap();
            let jolly = SHEET.replace("m02|||", "m02|Jolly||");
            assert!(
                raw(&v, &set)
                    .feed(&format!("|showteam|p1|{jolly}"))
                    .is_err()
            );
            assert!(
                raw(&v, &set)
                    .feed(&format!("|showteam|p1|{SHEET}"))
                    .is_err()
            );
            // the opponent's sheet is the preview's, when there is one
            let mut reducer = raw(&v, &team(2));
            reducer.feed("|showteam|p2|zzz").unwrap_err();
            reducer.feed("|poke|p2|b, L50").unwrap();
            assert_eq!(
                refusal_of(&mut reducer, &format!("|showteam|p2|{SHEET}")).1,
                "a team sheet that is not the team preview's"
            );
            assert_eq!(
                refusal_of(&mut reducer, &format!("|showteam|p2|{SHEET}]{SHEET}")).1,
                "a team sheet that is not the team preview's"
            );
            reducer.feed("|clearpoke").unwrap();
            reducer.feed("|poke|p2|a, L50").unwrap();
            reducer.feed(&format!("|showteam|p2|{SHEET}")).unwrap();
            assert!(reducer.sides[1].sheet.is_some());
            let mut open = raw(&v, &team(2));
            open.feed(&format!("|showteam|p2|{SHEET}")).unwrap();
            // refusals before the sheet is read
            assert_eq!(
                refusal_of(&mut open, "|showteam|p3|x").1,
                "unsupported side 'p3'"
            );
            assert_eq!(
                refusal_of(&mut open, "|showteam|p2").1,
                "showteam needs at least 2 fields"
            );
            open.feed("|start").unwrap();
            assert_eq!(refusal_of(&mut open, &two).1, "a team sheet after |start");
        });
    }

    #[test]
    fn the_stall_table_and_the_condition_table_are_checked_when_a_line_needs_them() {
        big(|| {
            let mut v = vocab(true, false);
            v.stall_moves = None;
            let (class, message) = refused(&v, &["|move|p2a: O|tackle|p1a: P0"]);
            assert_eq!(class, Class::Vocabulary);
            assert!(message.starts_with("no stall-moves table"));
            let mut v = vocab(true, false);
            v.not_copied = None;
            let (class, _) = refused(&v, &["|switch|p2a: Q|b, L50|100/100|[from] Baton Pass"]);
            let _ = class;
            let v1 = vocab(false, false);
            assert!(fails(&v1, &["|-start|p2a: O|anythinggoes".to_owned()]).is_none());
            let (class, message) = refused(&vocab(true, false), &["|-start|p2a: O|nonsense"]);
            assert_eq!(class, Class::Vocabulary);
            assert_eq!(message, "unknown volatile 'nonsense'");
        });
    }
}
