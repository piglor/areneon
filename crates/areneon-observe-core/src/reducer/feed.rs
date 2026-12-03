//! The reducer (`reducer.py`): one player's own channel, line by line, into a [`State`]. The Illusion machinery
//! (`|replace|`, the settle of a disguise, the phantom entries of a Pokemon shown twice) and the engine-sent team
//! sheet (`|showteam|`) are not ported here: a line that would enter them is the explicit refusal
//! [`Fail::Unsupported`] (`DEFERRED`), exactly where the Python wrapper (`scripts/native_reducer_subset.py`) gives it.

use core::fmt::Write;

use crate::capacity::{DERIVED, MOVES, VOLATILES};
use crate::error::Field;
use crate::fixed::{FixedStr, FixedVec};
use crate::history::{FactsError, HistoryReader};
use crate::json::{JsonWriter, WriteError};

use super::request::{ReqActive, ReqKind, ReqMon, RequestInput};
use super::state::{
    Counter, FIELD_CONDITIONS, Mon, Recent, SIDE_CONDITIONS, STAT_KEYS, STATS, Side, State, TYPES,
    counter_get,
};
use super::text::{
    Class, Fail, Id, Name, Parsed, Repr, ReprList, Res, cap, error_text, hp_number, integer,
    level_of, name_of, parse_ref, prefixed, put, refuse, side_prefix, to_id, volatile_shape,
};
use super::vocab::{Vocab, has};

/// The fixed refusal of everything this slice does not port.
pub const DEFERRED: &str = "reducer: the Illusion and team-sheet machinery is outside this slice";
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
/// Roster indices a request may list.
const LISTED: usize = 16;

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
    preview_own: u32,
    shown: [[Option<Name>; 3]; 2],
    disguise: [[Option<usize>; 3]; 2],
    actions: i64,
    actor: Option<MonRef>,
    stalling: Option<MonRef>,
    stalling_move: Id,
    stalling_side: usize,
    guards: FixedVec<(u8, Id), 8>,
}

/// The move ids a position's request listed, `None` when it listed none.
fn pick<'s, 'x>(
    present: &[bool; 3],
    lists: &'s [FixedVec<&'x str, 16>; 3],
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
        "gen" | "rule" | "-crit" | "-fieldactivate" | "-mustrecharge" | "-zbroken" => (1, Some(1)),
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
        let mut own = Side::new(player);
        let opponent = Side::new(if seat == 0 { "p2" } else { "p1" });
        for set in team {
            let mon = Self::own_mon(vocab, set)?;
            push(&mut own.roster, Field::Roster, mon)?;
        }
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
        Ok(Reducer {
            vocab,
            state: State::new(player),
            sides: [own, opponent],
            history,
            preview_own: 0,
            shown: [[None; 3]; 2],
            disguise: [[None; 3]; 2],
            actions: 0,
            actor: None,
            stalling: None,
            stalling_move: Id::new(),
            stalling_side: 0,
            guards: FixedVec::new(),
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
            mon.item = Some(item);
            mon.item_known = true;
        } else if kind == "ability" {
            let ability = vocab.ability(name)?;
            self.mon_mut(r)?.ability = Some(ability);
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
        self.dispatch(&p)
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
        let moves = match &input {
            Ok(body) => Some(body),
            Err(_) => None,
        };
        if let Some(history) = self.history.as_mut() {
            let mut lists: [FixedVec<&str, 16>; 3] =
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
                pick(&present, &lists, 0),
                pick(&present, &lists, 1),
                pick(&present, &lists, 2),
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
            "showteam" | "replace" => Err(Fail::Unsupported(DEFERRED)),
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
        self.actions = 0;
        self.actor = None;
        self.guards.clear();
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
        let Some(r) = self.stalling else {
            return Ok(());
        };
        let turn = self.state.turn;
        let succeeded = self.mon(r)?.recent.stall_turn == Some(turn);
        let guarded = self
            .vocab
            .ally_side_moves
            .contains(&self.stalling_move.as_str())
            && self.guards.as_slice().iter().any(|(side, id)| {
                usize::from(*side) == self.stalling_side && *id == self.stalling_move
            });
        if succeeded || guarded {
            self.stall_succeeded(r)?;
            self.stalling = None;
            return Ok(());
        }
        refuse(
            Class::Malformed,
            format_args!("a stalling move with no -singleturn or -fail"),
        )
    }

    fn stall_succeeded(&mut self, r: MonRef) -> Res {
        let turn = self.state.turn;
        let recent = &mut self.mon_mut(r)?.recent;
        let kept = recent.stall_turn.is_some_and(|began| began >= turn - 1);
        recent.protect_streak = if kept { recent.protect_streak + 1 } else { 1 };
        recent.stall_turn = Some(turn);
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
                Ok(())
            }
            "-singleturn" => {
                let (s, _, _) = self.ref_of(p.arg(0))?;
                let shown = to_id(p.arg(1).strip_prefix("move: ").unwrap_or(p.arg(1)))?;
                if has(self.vocab.ally_side_moves, shown.as_str()) {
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
                if let Some(stalling) = self.stalling {
                    if self.mon_of(p.arg(0))? == stalling {
                        self.stall_succeeded(stalling)?;
                        self.stalling = None;
                    }
                }
                Ok(())
            }
            _ => {
                if let Some(stalling) = self.stalling {
                    if p.argc() > 0 && self.mon_of(p.arg(0))? == stalling {
                        let recent = &mut self.mon_mut(stalling)?.recent;
                        recent.protect_streak = 0;
                        recent.stall_turn = None;
                        self.stalling = None;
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
                    format_args!("request active carries unknown keys {}", ReprList(*extra)),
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

    /// `_settle_own` up to where it would settle a disguise (deferred).
    fn settle_own(&mut self, entries: &[ReqMon<'_>]) -> Res {
        let illusion = self.vocab.ability("Illusion")?;
        for (position, entry) in entries.iter().enumerate() {
            let Some(shown_as) = self
                .disguise
                .first()
                .and_then(|row| row.get(position))
                .copied()
                .flatten()
            else {
                continue;
            };
            let real = self.own_by_ident(entry)?;
            let shown_here = real == shown_as;
            let is_illusion = self.vocab.ability(Self::entry_ability(entry))? == illusion;
            if !entry.active || shown_here || !is_illusion {
                if let Some(slot) = self
                    .disguise
                    .first_mut()
                    .and_then(|row| row.get_mut(position))
                {
                    *slot = None;
                }
                continue;
            }
            return Err(Fail::Unsupported(DEFERRED));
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
        self.require_stall_outcome()?;
        self.actor = None;
        let index = self.bind(s, name, &details)?;
        let r = (s, index);
        {
            let mon = self.mon(r)?;
            if (mon.fainted && !mon.own) || mon.active_slot.is_some_and(|held| held != letter) {
                return Err(Fail::Unsupported(DEFERRED));
            }
        }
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
        if let Some(slot) = self.disguise.get_mut(s).and_then(|row| row.get_mut(letter)) {
            *slot = Some(index);
        }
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
        if !held || !shown_here.is_some_and(|n| n.as_str() == name) {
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
            self.mon_mut(r)?.ability = None;
            if let Some(holder) = p.tag("of") {
                let other = self.mon_of(holder)?;
                self.mon_mut(other)?.ability = None;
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
        self.actor = Some(r);
        let from = p.tag("from");
        if from.is_none() {
            let mon = self.mon_mut(r)?;
            if !mon.moves_revealed.as_slice().contains(&move_id) {
                push(&mut mon.moves_revealed, Field::Moves, move_id)?;
            }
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
            self.stalling = Some(r);
            self.stalling_move = move_id;
            self.stalling_side = self.ref_of(p.arg(0))?.0;
        }
        Ok(())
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
                        if let Some(actor) = self.actor {
                            if p.tag("from").is_none() {
                                self.mon_mut(actor)?.recent.hp_dealt += lost;
                            }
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
        if ability {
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
        mon.item = Some(item);
        mon.item_known = true;
        mon.item_lost = false;
        if let Some(holder) = p.tag("of") {
            if to_id(p.tag("from").unwrap_or(""))?.as_str() == "abilityfrisk" {
                let frisker = self.mon_of(holder)?;
                let ability = self.vocab.ability("Frisk")?;
                self.mon_mut(frisker)?.ability = Some(ability);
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
        mon.item = None;
        mon.item_known = true;
        mon.item_lost = true;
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
        mon.ability = Some(ability);
        mon.ability_suppressed = false;
        if let (Some(source), Some(holder)) = (p.tag("from"), p.tag("of")) {
            if matches!(to_id(source)?.as_str(), "abilitytrace" | "moveroleplay") {
                let other = self.mon_of(holder)?;
                self.mon_mut(other)?.ability = Some(ability);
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
