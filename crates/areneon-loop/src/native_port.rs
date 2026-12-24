//! The native [`Port`] of the `damage-aware@v3` scorer (ADR-032 step L4b-2, #1588): what `damageView` of the TypeScript actor does
//! between the scorer and the probe, over three seams.
//!
//! * [`View`] reads one request: the own actives as probe combatants, the opposing positions with their public facts and the
//!   declared field. The real one is the public-state reader plus the player's own request and team.
//! * [`Assumer`] gives the assumed set of an opposing Pokemon from public facts alone (the assumed-set round machine of ADR A, over
//!   the legality cache), optionally with abilities ruled out.
//! * [`Probe`] answers `stats`, `damage` and `speed_order` queries. The real one is [`Routed`]: the admitted native probe, and the
//!   pinned TypeScript probe for every query the native layer abstains on or the ledger does not admit (never a guess).
//!
//! The port owns what is not data plumbing: the per-game memo of probe answers (a repeated query is asked once, so `probe_runs`
//! counts probes actually run), the refusal and limit rules of `askLimitedG`, the choice-location numbering (location L is the foe in
//! position L - 1 of the sorted position letters, empty and fainted positions included), the hit-point rounding of the record,
//! the status rule of `assumedForG` (an unrevealed ability that blocks a public status is ruled out) and the counts that building
//! the foes adds. It computes no stat, damage or speed number and knows no game rule.

#![allow(clippy::missing_errors_doc, clippy::module_name_repetitions)]

use std::collections::{BTreeMap, HashMap};

use crate::damage_aware::{
    Asked, DamageAnswer, DamageQ, Defect, Fail, Foe, OrderQ, Port, Reply, Revealed, SpeedOrder,
    ViewDelta, Who,
};

/// The record's hit-point rounding (`DamageAwareConfig.hp_rounding`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HpRounding {
    Floor,
    Ceil,
    Nearest,
}

/// The hit points of a shown percentage of `max_hp`, rounded as the record states; a shown percentage above 0 never reaches 0
/// (`assumedHp`). `None` for a percentage outside 0 to 100 or a maximum below 1: the reference's `AssumedSetError`.
#[must_use]
pub fn assumed_hp(percent: i64, max_hp: i64, rounding: HpRounding) -> Option<i64> {
    if !(0..=100).contains(&percent) || max_hp < 1 {
        return None;
    }
    if percent == 0 {
        return Some(0);
    }
    let scaled = max_hp * percent;
    let raw = match rounding {
        HpRounding::Floor => scaled / 100,
        HpRounding::Ceil => (scaled + 99) / 100,
        HpRounding::Nearest => (scaled * 2 + 100) / 200,
    };
    Some(raw.clamp(1, max_hp))
}

/// One Pokemon as a probe combatant.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Fighter {
    /// The engine's canonical paste of the set.
    pub paste: String,
    /// Current hit points; `None` for full.
    pub hp: Option<i64>,
    pub status: Option<String>,
    /// The stages: atk, def, spa, spd, spe.
    pub boosts: [i64; 5],
    pub mega: bool,
    /// The ability in force (an engine id), where the set does not give it; a damage query's alone.
    pub ability: Option<String>,
}

/// The declared field, the attacker's side first. `sides[n]` holds aurora veil, light screen, reflect and tailwind.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Field {
    pub weather: Option<String>,
    pub terrain: Option<String>,
    pub trick_room: bool,
    pub sides: [[bool; 4]; 2],
}

/// One probe question, equal exactly when the TypeScript queries are equal (so a memo keyed by it is one keyed by query hash).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ProbeQuery {
    /// The six stats of one set, for its maximum hit points.
    Stats { set: String },
    Damage {
        attacker: Fighter,
        defender: Fighter,
        mv: String,
        field: Field,
        /// The damage after the steps the engine's hit loop runs before it: the corrected feature sets ask so, the baseline never.
        hit_steps: bool,
    },
    /// The own action against the foe's threat: sides `[[own], [foe]]`, actions on position 0 of each.
    Speed {
        own: Fighter,
        foe: Fighter,
        own_move: String,
        own_mega: bool,
        foe_move: String,
        field: Field,
    },
}

/// What the scorer reads of a computed answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProbeAnswer {
    Stats { hp: i64 },
    Damage(DamageAnswer),
    Speed(SpeedOrder),
}

/// The probe's answer: computed, or `unsupported` (scored 0, never approximated).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProbeResult {
    Computed(ProbeAnswer),
    Unsupported,
}

/// Why the engine refused a declared state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The engine does not take the declared status (an ability blocks it): the assumed set is not the Pokemon.
    Status,
    Other,
}

/// A probe that could not answer a query.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProbeFailure {
    /// A speed order the probe cannot queue (an action that queues more than a move and a Mega Evolution).
    Unqueueable,
    /// A speed order whose priority is not a whole number.
    FractionalPriority,
    /// A declared state the engine does not take: the request falls back.
    Refused(Refusal),
    /// A defect of the run (a wrong config, a shape the port does not know): the run stops.
    Defect(String),
}

/// Answers probe queries.
pub trait Probe {
    fn ask(&mut self, query: &ProbeQuery) -> Result<ProbeResult, ProbeFailure>;
}

/// What a native probe may do besides answering: abstain (a query it does not model), which routes it to the pinned probe.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NativeFailure {
    /// `entity` is the abstention's name (`move:counter`, `state:status:slp`, `native:process`).
    Abstain(String),
    Failure(ProbeFailure),
}

/// The admitted native probe (the fork's declared layer behind the process transport).
pub trait NativeProbe {
    fn ask(&mut self, query: &ProbeQuery) -> Result<ProbeResult, NativeFailure>;
}

/// The differential ledger's verdict: whether the native probe is admitted for the entities a query names.
pub trait Admission {
    fn admitted(&self, query: &ProbeQuery) -> bool;

    /// Why `query` is not admitted, as a rule word (the first entity or pair the ledger refuses, never a path or a team); only
    /// asked of a query [`Admission::admitted`] refused. Operational: it names a route in the run's counts and changes no answer.
    fn refusal(&self, _query: &ProbeQuery) -> String {
        "unadmitted".to_string()
    }
}

/// Every query is admitted (tests, and a ledger that lists the whole content).
#[derive(Clone, Copy, Debug, Default)]
pub struct AllAdmitted;

impl Admission for AllAdmitted {
    fn admitted(&self, _query: &ProbeQuery) -> bool {
        true
    }
}

/// How the routed probe answered: the per-entity fallbacks a run reports.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RouteCounts {
    pub native: u64,
    /// Queries the ledger does not admit, answered by the pinned probe.
    pub unadmitted: u64,
    /// `unadmitted` by the reason [`Admission::refusal`] gives (not part of any record: a diagnostic of what the ledger lacks).
    pub unadmitted_by: BTreeMap<String, u64>,
    /// Queries the native probe abstained on, by entity, answered by the pinned probe.
    pub abstained: BTreeMap<String, u64>,
}

/// The probe the loop uses: native where admitted and modelled, the pinned probe for everything else.
#[derive(Debug)]
pub struct Routed<N, F, A> {
    native: N,
    fallback: F,
    admission: A,
    counts: RouteCounts,
}

impl<N: NativeProbe, F: Probe, A: Admission> Routed<N, F, A> {
    #[must_use]
    pub fn new(native: N, fallback: F, admission: A) -> Self {
        Self {
            native,
            fallback,
            admission,
            counts: RouteCounts::default(),
        }
    }

    #[must_use]
    pub const fn counts(&self) -> &RouteCounts {
        &self.counts
    }
}

impl<N: NativeProbe, F: Probe, A: Admission> Probe for Routed<N, F, A> {
    fn ask(&mut self, query: &ProbeQuery) -> Result<ProbeResult, ProbeFailure> {
        if !self.admission.admitted(query) {
            self.counts.unadmitted += 1;
            let why = self.admission.refusal(query);
            *self.counts.unadmitted_by.entry(why).or_default() += 1;
            return self.fallback.ask(query);
        }
        match self.native.ask(query) {
            Ok(result) => {
                self.counts.native += 1;
                Ok(result)
            }
            Err(NativeFailure::Failure(failure)) => Err(failure),
            Err(NativeFailure::Abstain(entity)) => {
                *self.counts.abstained.entry(entity).or_default() += 1;
                self.fallback.ask(query)
            }
        }
    }
}

/// What the memo keeps of one query.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Kept {
    Answer(ProbeResult),
    /// A speed order the probe cannot take as a query.
    Limit,
    /// A declared state the engine does not take.
    Refused(Refusal),
}

struct Resolved {
    kept: Result<Kept, Defect>,
    /// The probe was actually run (not answered from the memo).
    ran: bool,
}

/// One game's probe state: the memo of answers by query, the maximum hit points by paste and the counts the foes' building adds.
#[derive(Debug)]
pub struct Session<P> {
    probe: P,
    memo: HashMap<ProbeQuery, Kept>,
    max_hp: HashMap<String, i64>,
    delta: ViewDelta,
}

impl<P: Probe> Session<P> {
    /// A new game's session over `probe`.
    #[must_use]
    pub fn new(probe: P) -> Self {
        Self {
            probe,
            memo: HashMap::new(),
            max_hp: HashMap::new(),
            delta: ViewDelta::default(),
        }
    }

    /// The probe, for its own counts.
    #[must_use]
    pub const fn probe(&self) -> &P {
        &self.probe
    }

    /// One answer (`askLimitedG`): from the memo, else from the probe, remembered. A speed order the probe cannot queue is a limit; any
    /// other refusal is remembered and asked again as a refusal; a defect is never remembered.
    fn resolve(&mut self, query: &ProbeQuery) -> Resolved {
        if let Some(kept) = self.memo.get(query) {
            return Resolved {
                kept: Ok(kept.clone()),
                ran: false,
            };
        }
        let kept = match self.probe.ask(query) {
            Ok(result) => Kept::Answer(result),
            Err(ProbeFailure::Defect(message)) => {
                return Resolved {
                    kept: Err(Defect(message)),
                    ran: true,
                };
            }
            Err(ProbeFailure::Unqueueable | ProbeFailure::FractionalPriority)
                if matches!(query, ProbeQuery::Speed { .. }) =>
            {
                Kept::Limit
            }
            Err(ProbeFailure::Refused(kind)) => Kept::Refused(kind),
            Err(ProbeFailure::Unqueueable | ProbeFailure::FractionalPriority) => {
                Kept::Refused(Refusal::Other)
            }
        };
        self.memo.insert(query.clone(), kept.clone());
        Resolved {
            kept: Ok(kept),
            ran: true,
        }
    }

    /// `resolve` for a query the view itself asks (the maximum hit points, the status check): its counts go to the foes' delta.
    fn counted(&mut self, query: &ProbeQuery) -> Result<Kept, Defect> {
        self.delta.queries += 1;
        let resolved = self.resolve(query);
        if resolved.ran {
            self.delta.probe_runs += 1;
        }
        let kept = resolved.kept?;
        if matches!(kept, Kept::Limit | Kept::Answer(ProbeResult::Unsupported)) {
            self.delta.unsupported_queries += 1;
        }
        Ok(kept)
    }
}

/// An opposing position's public facts (the reader's `PublicMon` fields the view reads).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoeMon {
    /// The Pokemon's index in the reader's opponent roster, which `assumedOf` takes in the TypeScript view (`index` of
    /// `state.opponent.slots[letter]`): the port hands it to the [`Assumer`], not the position's index among the sorted letters.
    pub roster: usize,
    pub fainted: bool,
    pub status: Option<String>,
    pub boosts: [i64; 5],
    /// The ability is revealed: no status check on the assumed one.
    pub ability_known: bool,
}

/// Reads one request.
pub trait View {
    /// The own actives by request slot, as probe combatants; `Fail::ReaderGap` when the reader does not show one the request lists.
    fn own(&mut self) -> Result<Vec<Fighter>, Fail>;
    /// The opposing positions in the sorted order of their letters: `None` for a position with no Pokemon, fainted ones included.
    fn foe_slots(&mut self) -> Vec<Option<FoeMon>>;
    /// The declared field, the attacker's side first (`field(state, attackerIsOwn)`).
    fn field(&self, attacker_is_own: bool) -> Field;
}

/// An assumed opposing set, legal for the format.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Assumed {
    pub paste: String,
    /// The moves the opponent was seen to use, in order, with whether each is a Status move: the only threats.
    pub revealed: Vec<Revealed>,
    /// The id of the set's first move, for the status check.
    pub first_move: String,
    pub ability: String,
    /// The shown hit-point percentage; `None` before the Pokemon was seen.
    pub shown_hp_percent: Option<i64>,
    pub mega: bool,
}

/// Why no set was built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AssumeFail {
    /// No legal set holds what was revealed (every ability ruled out, or the species is not in the vocabulary).
    NoSet,
    Defect(Defect),
}

/// Builds the assumed set of an opposing Pokemon, from public facts only.
pub trait Assumer {
    /// `roster` is the Pokemon's roster index (`FoeMon::roster`). `ruled_out` are the abilities a public status contradicted, in the
    /// order they were ruled out. An implementation MUST fail with [`AssumeFail::NoSet`] when `ruled_out` exhausts the abilities the
    /// species can hold, as `buildAssumedSet` throws; the port also refuses a set whose ability was already ruled out, so an
    /// implementation that repeats one cannot loop the request forever.
    fn assume(&mut self, roster: usize, ruled_out: &[String]) -> Result<Assumed, AssumeFail>;
}

fn fail_of(fail: AssumeFail) -> Fail {
    match fail {
        AssumeFail::NoSet => Fail::AssumedSet,
        AssumeFail::Defect(defect) => Fail::Defect(defect),
    }
}

fn wrong_kind(what: &str) -> Defect {
    Defect(format!(
        "the probe answered a {what} query with another kind"
    ))
}

/// The [`Port`] for one request of one game.
pub struct NativePort<'a, V, A, P> {
    view: V,
    assumer: A,
    session: &'a mut Session<P>,
    rounding: HpRounding,
    own: Vec<Fighter>,
    foes: Vec<(i64, Fighter)>,
}

impl<'a, V: View, A: Assumer, P: Probe> NativePort<'a, V, A, P> {
    #[must_use]
    pub fn new(view: V, assumer: A, session: &'a mut Session<P>, rounding: HpRounding) -> Self {
        Self {
            view,
            assumer,
            session,
            rounding,
            own: Vec::new(),
            foes: Vec::new(),
        }
    }

    fn fighter(&self, who: Who) -> Result<Fighter, Defect> {
        let found = match who {
            Who::Own(slot) => self.own.get(slot),
            Who::Foe(loc) => self
                .foes
                .iter()
                .find(|(at, _)| *at == loc)
                .map(|(_, fighter)| fighter),
        };
        found
            .cloned()
            .ok_or_else(|| Defect("a query names a Pokemon the view did not build".to_string()))
    }

    /// The maximum hit points of a set: one `stats` query per paste for the whole game.
    fn max_hp(&mut self, paste: &str) -> Result<i64, Fail> {
        if let Some(hp) = self.session.max_hp.get(paste) {
            return Ok(*hp);
        }
        let query = ProbeQuery::Stats {
            set: paste.to_string(),
        };
        match self.session.counted(&query)? {
            Kept::Answer(ProbeResult::Computed(ProbeAnswer::Stats { hp })) => {
                self.session.max_hp.insert(paste.to_string(), hp);
                Ok(hp)
            }
            Kept::Refused(_) => Err(Fail::ProbeRefusal),
            _ => Err(Defect(
                "the probe could not give an assumed set's maximum hit points".to_string(),
            )
            .into()),
        }
    }

    /// True when the engine refuses the Pokemon's public status on this assumed set. Any other outcome, a refusal that is not about the
    /// status included, is false: scoring meets it and falls back (`statusBlockedG`).
    fn status_blocked(&mut self, set: &Assumed, mon: &FoeMon) -> bool {
        let attacker = Fighter {
            paste: set.paste.clone(),
            hp: None,
            status: None,
            boosts: mon.boosts,
            mega: set.mega,
            ability: None,
        };
        let defender = Fighter {
            status: mon.status.clone(),
            ..attacker.clone()
        };
        let query = ProbeQuery::Damage {
            attacker,
            defender,
            mv: set.first_move.clone(),
            field: self.view.field(false),
            hit_steps: false,
        };
        matches!(
            self.session.counted(&query),
            Ok(Kept::Refused(Refusal::Status))
        )
    }

    /// The assumed set of the Pokemon `mon`, consistent with its public status (`assumedForG`).
    fn assumed_for(&mut self, mon: &FoeMon) -> Result<Assumed, Fail> {
        let position = mon.roster;
        let mut set = self.assumer.assume(position, &[]).map_err(fail_of)?;
        if mon.status.is_none() || mon.ability_known {
            return Ok(set);
        }
        let mut ruled_out: Vec<String> = Vec::new();
        while self.status_blocked(&set, mon) {
            if ruled_out.contains(&set.ability) {
                // the assumer repeated an ability it was told is ruled out: no set is left
                return Err(Fail::AssumedSet);
            }
            ruled_out.push(set.ability.clone());
            set = self.assumer.assume(position, &ruled_out).map_err(fail_of)?;
        }
        Ok(set)
    }

    fn build_foes(&mut self) -> Result<Vec<Foe>, Fail> {
        let slots = self.view.foe_slots();
        let mut out = Vec::new();
        for (loc, slot) in (1_i64..).zip(slots.iter()) {
            let Some(mon) = slot else { continue };
            if mon.fainted {
                continue;
            }
            let assumed = self.assumed_for(mon)?;
            let Some(percent) = assumed.shown_hp_percent.filter(|percent| *percent != 0) else {
                continue;
            };
            let max = self.max_hp(&assumed.paste)?;
            let Some(hp) = assumed_hp(percent, max, self.rounding) else {
                return Err(Fail::AssumedSet);
            };
            self.foes.push((
                loc,
                Fighter {
                    paste: assumed.paste.clone(),
                    hp: if hp == max { None } else { Some(hp) },
                    status: mon.status.clone(),
                    boosts: mon.boosts,
                    mega: assumed.mega,
                    ability: None,
                },
            ));
            out.push(Foe {
                loc,
                revealed: assumed.revealed,
            });
        }
        Ok(out)
    }
}

impl<V: View, A: Assumer, P: Probe> Port for NativePort<'_, V, A, P> {
    fn own_slots(&mut self) -> Result<(), Fail> {
        self.own = self.view.own()?;
        Ok(())
    }

    fn foes(&mut self) -> (Result<Vec<Foe>, Fail>, ViewDelta) {
        self.session.delta = ViewDelta::default();
        self.foes.clear();
        let built = self.build_foes();
        (built, std::mem::take(&mut self.session.delta))
    }

    fn damage(&mut self, query: &DamageQ<'_>) -> Result<Asked<DamageAnswer>, Defect> {
        let mut attacker = self.fighter(query.attacker)?;
        if matches!(query.attacker, Who::Own(_)) {
            attacker.mega = attacker.mega || query.mega;
        }
        let defender = self.fighter(query.defender)?;
        let probe = ProbeQuery::Damage {
            attacker,
            defender,
            mv: query.mv.to_string(),
            field: self.view.field(matches!(query.attacker, Who::Own(_))),
            hit_steps: false,
        };
        let resolved = self.session.resolve(&probe);
        let reply = match resolved.kept? {
            Kept::Answer(ProbeResult::Computed(ProbeAnswer::Damage(answer))) => {
                Reply::Computed(answer)
            }
            Kept::Answer(ProbeResult::Computed(_)) => return Err(wrong_kind("damage")),
            Kept::Answer(ProbeResult::Unsupported) => Reply::Unsupported,
            Kept::Limit => Reply::Limit,
            Kept::Refused(_) => Reply::Refused,
        };
        Ok(Asked {
            reply,
            ran: resolved.ran,
        })
    }

    fn order(&mut self, query: &OrderQ<'_>) -> Result<Asked<SpeedOrder>, Defect> {
        let probe = ProbeQuery::Speed {
            own: self.fighter(Who::Own(query.slot))?,
            foe: self.fighter(Who::Foe(query.foe))?,
            own_move: query.mv.to_string(),
            own_mega: query.mega,
            foe_move: query.threat.to_string(),
            field: self.view.field(true),
        };
        let resolved = self.session.resolve(&probe);
        let reply = match resolved.kept? {
            Kept::Answer(ProbeResult::Computed(ProbeAnswer::Speed(order))) => {
                Reply::Computed(order)
            }
            Kept::Answer(ProbeResult::Computed(_)) => return Err(wrong_kind("speed order")),
            Kept::Answer(ProbeResult::Unsupported) => Reply::Unsupported,
            Kept::Limit => Reply::Limit,
            Kept::Refused(_) => Reply::Refused,
        };
        Ok(Asked {
            reply,
            ran: resolved.ran,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::damage_aware::{Actor, CritChance, Decision, Move, Phase, Scoring};
    use std::cell::RefCell;
    use std::rc::Rc;

    const SCORING: Scoring = Scoring {
        ko_weight_ppm: 1_000_000,
        turn_order_discount_ppm: 500_000,
        crit_weight_ppm: 1_000_000,
    };

    fn fighter(paste: &str) -> Fighter {
        Fighter {
            paste: paste.to_string(),
            hp: None,
            status: None,
            boosts: [0; 5],
            mega: false,
            ability: None,
        }
    }

    fn field() -> Field {
        Field {
            weather: None,
            terrain: None,
            trick_room: false,
            sides: [[false; 4]; 2],
        }
    }

    fn mon(status: Option<&str>, ability_known: bool) -> FoeMon {
        mon_at(0, status, ability_known)
    }

    fn mon_at(roster: usize, status: Option<&str>, ability_known: bool) -> FoeMon {
        FoeMon {
            roster,
            fainted: false,
            status: status.map(ToString::to_string),
            boosts: [0, 1, 0, 0, 0],
            ability_known,
        }
    }

    fn set(paste: &str, ability: &str, percent: Option<i64>) -> Assumed {
        Assumed {
            paste: paste.to_string(),
            revealed: vec![Revealed {
                id: "tackle".to_string(),
                status: false,
            }],
            first_move: "tackle".to_string(),
            ability: ability.to_string(),
            shown_hp_percent: percent,
            mega: false,
        }
    }

    fn damage_answer(roll: i64, hp: i64) -> DamageAnswer {
        DamageAnswer {
            no_crit: vec![roll; 16],
            crit: vec![roll; 16],
            crit_chance: CritChance::Never,
            hp_current: hp,
        }
    }

    /// A scripted probe: the answers of each query kind from closures, every call logged.
    type Log = Rc<RefCell<Vec<ProbeQuery>>>;

    type Answer = Box<dyn FnMut(&ProbeQuery) -> Result<ProbeResult, ProbeFailure>>;

    struct Scripted {
        log: Log,
        answer: Answer,
    }

    impl Probe for Scripted {
        fn ask(&mut self, query: &ProbeQuery) -> Result<ProbeResult, ProbeFailure> {
            self.log.borrow_mut().push(query.clone());
            (self.answer)(query)
        }
    }

    fn scripted(
        answer: impl FnMut(&ProbeQuery) -> Result<ProbeResult, ProbeFailure> + 'static,
    ) -> (Session<Scripted>, Log) {
        let log: Log = Rc::default();
        (
            Session::new(Scripted {
                log: Rc::clone(&log),
                answer: Box::new(answer),
            }),
            log,
        )
    }

    /// The answer a plain world gives: 200 hit points, the damage a function of the defender's paste, speed order own first.
    #[allow(clippy::unnecessary_wraps)]
    fn plain(query: &ProbeQuery) -> Result<ProbeResult, ProbeFailure> {
        Ok(ProbeResult::Computed(match query {
            ProbeQuery::Stats { .. } => ProbeAnswer::Stats { hp: 200 },
            ProbeQuery::Damage { defender, .. } => {
                let roll = if defender.paste.contains("adamant") {
                    90
                } else {
                    20
                };
                ProbeAnswer::Damage(damage_answer(roll, defender.hp.unwrap_or(200)))
            }
            ProbeQuery::Speed { .. } => ProbeAnswer::Speed(SpeedOrder {
                groups: vec![vec![0], vec![1]],
            }),
        }))
    }

    struct FakeView {
        own: Result<Vec<Fighter>, Fail>,
        foes: Vec<Option<FoeMon>>,
    }

    impl View for FakeView {
        fn own(&mut self) -> Result<Vec<Fighter>, Fail> {
            self.own.clone()
        }
        fn foe_slots(&mut self) -> Vec<Option<FoeMon>> {
            self.foes.clone()
        }
        fn field(&self, attacker_is_own: bool) -> Field {
            Field {
                trick_room: attacker_is_own,
                ..field()
            }
        }
    }

    /// An assumer over a table of (position, ruled-out count) to set; the calls are logged.
    type Calls = Rc<RefCell<Vec<(usize, Vec<String>)>>>;

    struct Table {
        sets: Vec<Vec<Result<Assumed, AssumeFail>>>,
        calls: Calls,
    }

    impl Assumer for Table {
        fn assume(&mut self, position: usize, ruled_out: &[String]) -> Result<Assumed, AssumeFail> {
            self.calls.borrow_mut().push((position, ruled_out.to_vec()));
            self.sets
                .get(position)
                .and_then(|list| list.get(ruled_out.len()))
                .cloned()
                .unwrap_or(Err(AssumeFail::NoSet))
        }
    }

    fn table(sets: Vec<Vec<Result<Assumed, AssumeFail>>>) -> Table {
        Table {
            sets,
            calls: Rc::default(),
        }
    }

    fn view(foes: Vec<Option<FoeMon>>) -> FakeView {
        FakeView {
            own: Ok(vec![fighter("own0"), fighter("own1")]),
            foes,
        }
    }

    #[test]
    fn hit_points_round_as_the_record_states() {
        assert_eq!(assumed_hp(50, 201, HpRounding::Floor), Some(100));
        assert_eq!(assumed_hp(50, 201, HpRounding::Ceil), Some(101));
        assert_eq!(assumed_hp(50, 201, HpRounding::Nearest), Some(101));
        assert_eq!(assumed_hp(49, 201, HpRounding::Nearest), Some(98));
        // a shown percentage above 0 never reaches 0, and 100 is the maximum
        assert_eq!(assumed_hp(1, 50, HpRounding::Floor), Some(1));
        assert_eq!(assumed_hp(100, 77, HpRounding::Ceil), Some(77));
        assert_eq!(assumed_hp(0, 77, HpRounding::Ceil), Some(0));
        assert_eq!(assumed_hp(101, 77, HpRounding::Floor), None);
        assert_eq!(assumed_hp(-1, 77, HpRounding::Floor), None);
        assert_eq!(assumed_hp(50, 0, HpRounding::Floor), None);
    }

    #[test]
    fn the_memo_asks_a_query_once_and_counts_runs_not_asks() {
        let (mut session, log) = scripted(plain);
        let assumer = table(vec![vec![Ok(set("foe0", "a", Some(50)))]]);
        let mut port = NativePort::new(
            view(vec![Some(mon(None, false))]),
            assumer,
            &mut session,
            HpRounding::Floor,
        );
        port.own_slots().unwrap();
        let (foes, delta) = port.foes();
        assert_eq!(foes.unwrap().len(), 1);
        // the maximum hit points: one query, one run
        assert_eq!(
            delta,
            ViewDelta {
                queries: 1,
                probe_runs: 1,
                unsupported_queries: 0
            }
        );
        let query = DamageQ {
            attacker: Who::Own(0),
            defender: Who::Foe(1),
            mv: "surf",
            mega: false,
        };
        let first = port.damage(&query).unwrap();
        let second = port.damage(&query).unwrap();
        assert!(first.ran && !second.ran);
        assert_eq!(first.reply, second.reply);
        // the defender is the assumed foe at half hit points, the field is the attacker's side first
        let asked = log.borrow().clone();
        let ProbeQuery::Damage {
            defender, field, ..
        } = asked.last().unwrap()
        else {
            panic!("the last query is a damage query");
        };
        assert_eq!(defender.hp, Some(100));
        assert!(field.trick_room);
        assert_eq!(asked.len(), 2);
    }

    #[test]
    fn the_maximum_hit_points_are_asked_once_per_paste_for_the_whole_game() {
        let (mut session, log) = scripted(plain);
        for _ in 0..2 {
            let assumer = table(vec![vec![Ok(set("foe0", "a", Some(100)))]]);
            let mut port = NativePort::new(
                view(vec![Some(mon(None, false))]),
                assumer,
                &mut session,
                HpRounding::Floor,
            );
            assert!(port.foes().0.is_ok());
            // a full-health foe is declared at full health (no hit points)
            assert_eq!(port.foes[0].1.hp, None);
        }
        assert_eq!(log.borrow().len(), 1);
        let assumer = table(vec![vec![Ok(set("foe0", "a", Some(100)))]]);
        let mut port = NativePort::new(
            view(vec![Some(mon(None, false))]),
            assumer,
            &mut session,
            HpRounding::Floor,
        );
        let (_, delta) = port.foes();
        assert_eq!(delta, ViewDelta::default());
    }

    #[test]
    fn a_choice_location_is_the_position_plus_one_empty_and_fainted_positions_included() {
        let (mut session, _) = scripted(plain);
        let fainted = FoeMon {
            fainted: true,
            ..mon(None, false)
        };
        let assumer = table(vec![
            vec![Ok(set("never", "a", Some(80)))],
            vec![],
            vec![Ok(set("third", "a", Some(80)))],
        ]);
        let calls = Rc::clone(&assumer.calls);
        let mut port = NativePort::new(
            view(vec![Some(fainted), None, Some(mon_at(2, None, false))]),
            assumer,
            &mut session,
            HpRounding::Floor,
        );
        let (foes, _) = port.foes();
        let foes = foes.unwrap();
        assert_eq!(foes.len(), 1);
        assert_eq!(foes[0].loc, 3);
        assert_eq!(foes[0].revealed[0].id, "tackle");
        // the fainted position and the empty one build nothing
        assert_eq!(calls.borrow().as_slice(), &[(2, Vec::<String>::new())]);
        assert_eq!(port.foes[0].1.hp, Some(160));
    }

    #[test]
    fn a_foe_not_yet_seen_or_at_zero_is_left_out() {
        let (mut session, _) = scripted(plain);
        let assumer = table(vec![
            vec![Ok(set("unseen", "a", None))],
            vec![Ok(set("zero", "a", Some(0)))],
        ]);
        let mut port = NativePort::new(
            view(vec![
                Some(mon_at(0, None, false)),
                Some(mon_at(1, None, false)),
            ]),
            assumer,
            &mut session,
            HpRounding::Floor,
        );
        let (foes, delta) = port.foes();
        assert!(foes.unwrap().is_empty());
        // no maximum hit points were needed
        assert_eq!(delta, ViewDelta::default());
    }

    #[test]
    fn an_impossible_percentage_is_an_assumed_set_failure_after_the_stats_query() {
        let (mut session, _) = scripted(plain);
        let assumer = table(vec![vec![Ok(set("foe0", "a", Some(101)))]]);
        let mut port = NativePort::new(
            view(vec![Some(mon(None, false))]),
            assumer,
            &mut session,
            HpRounding::Floor,
        );
        let (foes, delta) = port.foes();
        assert_eq!(foes.unwrap_err(), Fail::AssumedSet);
        assert_eq!(delta.queries, 1);
    }

    #[test]
    fn a_public_status_rules_out_the_abilities_the_engine_refuses_it_for() {
        // the first assumed ability blocks the status; the second does not
        let (mut session, log) = scripted(|query| match query {
            ProbeQuery::Damage { defender, .. }
                if defender.status.is_some() && defender.paste == "foe-limber" =>
            {
                Err(ProbeFailure::Refused(Refusal::Status))
            }
            other => plain(other),
        });
        let assumer = table(vec![vec![
            Ok(set("foe-limber", "limber", Some(50))),
            Ok(set("foe-keen", "keeneye", Some(50))),
        ]]);
        let calls = Rc::clone(&assumer.calls);
        let mut port = NativePort::new(
            view(vec![Some(mon(Some("par"), false))]),
            assumer,
            &mut session,
            HpRounding::Floor,
        );
        let (foes, delta) = port.foes();
        assert_eq!(foes.unwrap().len(), 1);
        assert_eq!(
            calls.borrow().as_slice(),
            &[(0, Vec::<String>::new()), (0, vec!["limber".to_string()])]
        );
        // two status queries and one maximum: three asks, three runs
        assert_eq!(delta.queries, 3);
        assert_eq!(delta.probe_runs, 3);
        // the status query is the assumed set against itself with the public status, the foe attacking, the foe's stages declared
        let first = log.borrow()[0].clone();
        let ProbeQuery::Damage {
            attacker,
            defender,
            mv,
            field,
            hit_steps,
        } = first
        else {
            panic!("the status check is a damage query");
        };
        assert!(!hit_steps, "the baseline asks no hit steps");
        assert_eq!(attacker.status, None);
        assert_eq!(defender.status.as_deref(), Some("par"));
        assert_eq!(attacker.boosts, [0, 1, 0, 0, 0]);
        assert_eq!(mv, "tackle");
        assert!(!field.trick_room);
        assert_eq!(port.foes[0].1.paste, "foe-keen");
        assert_eq!(port.foes[0].1.status.as_deref(), Some("par"));
    }

    #[test]
    fn every_ability_ruled_out_is_an_assumed_set_failure() {
        let (mut session, _) = scripted(|query| match query {
            ProbeQuery::Damage { .. } => Err(ProbeFailure::Refused(Refusal::Status)),
            other => plain(other),
        });
        let assumer = table(vec![vec![Ok(set("a", "x", Some(50)))]]);
        let mut port = NativePort::new(
            view(vec![Some(mon(Some("slp"), false))]),
            assumer,
            &mut session,
            HpRounding::Floor,
        );
        assert_eq!(port.foes().0.unwrap_err(), Fail::AssumedSet);
    }

    #[test]
    fn the_status_is_not_checked_when_the_ability_is_known_or_there_is_no_status() {
        for (status, known) in [(Some("par"), true), (None, false)] {
            let (mut session, log) = scripted(plain);
            let assumer = table(vec![vec![Ok(set("foe", "x", Some(50)))]]);
            let mut port = NativePort::new(
                view(vec![Some(mon(status, known))]),
                assumer,
                &mut session,
                HpRounding::Floor,
            );
            assert!(port.foes().0.is_ok());
            // only the maximum hit points
            assert_eq!(log.borrow().len(), 1);
        }
    }

    #[test]
    fn a_refusal_that_is_not_about_the_status_or_a_defect_ends_the_check_as_not_blocked() {
        for failure in [
            ProbeFailure::Refused(Refusal::Other),
            ProbeFailure::Defect("a defect".to_string()),
            ProbeFailure::Unqueueable,
        ] {
            let (mut session, _) = scripted(move |query| match query {
                ProbeQuery::Damage { .. } => Err(failure.clone()),
                other => plain(other),
            });
            let assumer = table(vec![vec![Ok(set("foe", "x", Some(50)))]]);
            let mut port = NativePort::new(
                view(vec![Some(mon(Some("brn"), false))]),
                assumer,
                &mut session,
                HpRounding::Floor,
            );
            let (foes, delta) = port.foes();
            assert_eq!(foes.unwrap().len(), 1);
            assert_eq!(delta.queries, 2);
        }
    }

    #[test]
    fn a_refused_or_wrong_stats_query_ends_the_foes() {
        let (mut session, _) = scripted(|query| match query {
            ProbeQuery::Stats { .. } => Err(ProbeFailure::Refused(Refusal::Other)),
            other => plain(other),
        });
        let assumer = table(vec![vec![Ok(set("foe", "x", Some(50)))]]);
        let mut port = NativePort::new(
            view(vec![Some(mon(None, false))]),
            assumer,
            &mut session,
            HpRounding::Floor,
        );
        assert_eq!(port.foes().0.unwrap_err(), Fail::ProbeRefusal);
        // a refused query is remembered: asking again counts the ask, not a run
        assert_eq!(port.foes().1.probe_runs, 0);

        let (mut session, _) = scripted(|_| Ok(ProbeResult::Unsupported));
        let assumer = table(vec![vec![Ok(set("foe", "x", Some(50)))]]);
        let mut port = NativePort::new(
            view(vec![Some(mon(None, false))]),
            assumer,
            &mut session,
            HpRounding::Floor,
        );
        let (foes, delta) = port.foes();
        assert!(matches!(foes.unwrap_err(), Fail::Defect(_)));
        assert_eq!(delta.unsupported_queries, 1);

        let (mut session, _) = scripted(|_| Err(ProbeFailure::Defect("down".to_string())));
        let assumer = table(vec![vec![Ok(set("foe", "x", Some(50)))]]);
        let mut port = NativePort::new(
            view(vec![Some(mon(None, false))]),
            assumer,
            &mut session,
            HpRounding::Floor,
        );
        assert_eq!(
            port.foes().0.unwrap_err(),
            Fail::Defect(Defect("down".to_string()))
        );
    }

    #[test]
    fn an_assumer_failure_is_the_requests_fallback_or_a_defect() {
        let (mut session, _) = scripted(plain);
        let mut port = NativePort::new(
            view(vec![Some(mon(None, false))]),
            table(vec![vec![Err(AssumeFail::NoSet)]]),
            &mut session,
            HpRounding::Floor,
        );
        assert_eq!(port.foes().0.unwrap_err(), Fail::AssumedSet);
        let mut port = NativePort::new(
            view(vec![Some(mon(None, false))]),
            table(vec![vec![Err(AssumeFail::Defect(Defect("d".to_string())))]]),
            &mut session,
            HpRounding::Floor,
        );
        assert_eq!(
            port.foes().0.unwrap_err(),
            Fail::Defect(Defect("d".to_string()))
        );
    }

    #[test]
    fn the_own_actives_come_from_the_view_and_a_gap_is_the_readers() {
        let (mut session, _) = scripted(plain);
        let mut gap = view(vec![]);
        gap.own = Err(Fail::ReaderGap);
        let mut port = NativePort::new(gap, table(vec![]), &mut session, HpRounding::Floor);
        assert_eq!(port.own_slots().unwrap_err(), Fail::ReaderGap);
        // a query before the foes are built names a Pokemon nobody built
        let query = DamageQ {
            attacker: Who::Own(0),
            defender: Who::Foe(1),
            mv: "surf",
            mega: false,
        };
        assert!(port.damage(&query).is_err());
    }

    #[test]
    fn replies_map_to_the_scorers_kinds() {
        let (mut session, _) = scripted(|query| match query {
            ProbeQuery::Damage { attacker, .. } if attacker.paste == "own0" => {
                Ok(ProbeResult::Unsupported)
            }
            ProbeQuery::Damage { attacker, .. } if attacker.paste == "own1" => {
                Err(ProbeFailure::Refused(Refusal::Other))
            }
            ProbeQuery::Damage { .. } => {
                Ok(ProbeResult::Computed(ProbeAnswer::Speed(SpeedOrder {
                    groups: vec![],
                })))
            }
            ProbeQuery::Speed { own_move, .. } if own_move == "limit" => {
                Err(ProbeFailure::FractionalPriority)
            }
            ProbeQuery::Speed { own_move, .. } if own_move == "unsupported" => {
                Ok(ProbeResult::Unsupported)
            }
            ProbeQuery::Speed { own_move, .. } if own_move == "wrong" => {
                Ok(ProbeResult::Computed(ProbeAnswer::Stats { hp: 1 }))
            }
            ProbeQuery::Speed { own_move, .. } if own_move == "refused" => {
                Err(ProbeFailure::Refused(Refusal::Other))
            }
            other => plain(other),
        });
        let assumer = table(vec![vec![Ok(set("foe", "x", Some(50)))]]);
        let mut port = NativePort::new(
            view(vec![Some(mon(None, false))]),
            assumer,
            &mut session,
            HpRounding::Floor,
        );
        port.own = vec![fighter("own0"), fighter("own1"), fighter("own2")];
        port.foes().0.unwrap();
        let damage = |port: &mut NativePort<'_, _, _, _>, slot| {
            port.damage(&DamageQ {
                attacker: Who::Own(slot),
                defender: Who::Foe(1),
                mv: "surf",
                mega: false,
            })
        };
        assert_eq!(damage(&mut port, 0).unwrap().reply, Reply::Unsupported);
        assert_eq!(damage(&mut port, 1).unwrap().reply, Reply::Refused);
        // the same query again is a remembered refusal: not run
        let again = damage(&mut port, 1).unwrap();
        assert_eq!((again.reply, again.ran), (Reply::Refused, false));
        assert!(damage(&mut port, 2).is_err());
        let order = |port: &mut NativePort<'_, _, _, _>, mv| {
            port.order(&OrderQ {
                slot: 0,
                foe: 1,
                mv,
                mega: true,
                threat: "tackle",
            })
        };
        assert_eq!(order(&mut port, "limit").unwrap().reply, Reply::Limit);
        assert_eq!(
            order(&mut port, "unsupported").unwrap().reply,
            Reply::Unsupported
        );
        assert_eq!(order(&mut port, "refused").unwrap().reply, Reply::Refused);
        assert!(order(&mut port, "wrong").is_err());
        assert!(matches!(
            order(&mut port, "plain").unwrap().reply,
            Reply::Computed(_)
        ));
    }

    #[test]
    fn a_limit_is_a_speed_order_only_and_a_defect_is_never_remembered() {
        let (mut session, log) = scripted(|query| match query {
            ProbeQuery::Speed { .. } | ProbeQuery::Damage { .. } => Err(ProbeFailure::Unqueueable),
            ProbeQuery::Stats { set } if set == "a" => Err(ProbeFailure::Defect("x".to_string())),
            ProbeQuery::Stats { .. } => plain(query),
        });
        let speed = ProbeQuery::Speed {
            own: fighter("o"),
            foe: fighter("f"),
            own_move: "m".to_string(),
            own_mega: false,
            foe_move: "t".to_string(),
            field: field(),
        };
        let damage = ProbeQuery::Damage {
            attacker: fighter("o"),
            defender: fighter("f"),
            mv: "m".to_string(),
            field: field(),
            hit_steps: false,
        };
        assert_eq!(session.resolve(&speed).kept, Ok(Kept::Limit));
        assert_eq!(
            session.resolve(&damage).kept,
            Ok(Kept::Refused(Refusal::Other))
        );
        let stats = ProbeQuery::Stats {
            set: "a".to_string(),
        };
        assert!(session.resolve(&stats).kept.is_err());
        assert!(session.resolve(&stats).kept.is_err());
        // two answers remembered, the defect asked twice
        assert_eq!(log.borrow().len(), 4);
        assert_eq!(session.probe().log.borrow().len(), 4);
    }

    struct Fixed(Result<ProbeResult, NativeFailure>);

    impl NativeProbe for Fixed {
        fn ask(&mut self, _query: &ProbeQuery) -> Result<ProbeResult, NativeFailure> {
            self.0.clone()
        }
    }

    struct Fallback(u64);

    impl Probe for Fallback {
        fn ask(&mut self, _query: &ProbeQuery) -> Result<ProbeResult, ProbeFailure> {
            self.0 += 1;
            Ok(ProbeResult::Unsupported)
        }
    }

    struct Only(&'static str);

    impl Admission for Only {
        fn admitted(&self, query: &ProbeQuery) -> bool {
            matches!(query, ProbeQuery::Damage { mv, .. } if mv == self.0)
        }

        fn refusal(&self, query: &ProbeQuery) -> String {
            match query {
                ProbeQuery::Damage { mv, .. } => format!("move:{mv}"),
                _ => "unadmitted".to_string(),
            }
        }
    }

    #[test]
    fn the_routed_probe_never_guesses_for_what_the_native_layer_does_not_answer() {
        let query = |mv: &str| ProbeQuery::Damage {
            attacker: fighter("o"),
            defender: fighter("f"),
            mv: mv.to_string(),
            field: field(),
            hit_steps: false,
        };
        let computed = ProbeResult::Computed(ProbeAnswer::Stats { hp: 5 });
        // the default reason of an admission that gives none
        assert_eq!(AllAdmitted.refusal(&query("a")), "unadmitted");
        // answered natively, admitted
        let mut routed = Routed::new(Fixed(Ok(computed.clone())), Fallback(0), AllAdmitted);
        assert_eq!(routed.ask(&query("a")), Ok(computed.clone()));
        assert_eq!(routed.counts().native, 1);
        // not admitted by the ledger: the pinned probe answers, the native one is never asked
        let mut routed = Routed::new(Fixed(Ok(computed.clone())), Fallback(0), Only("a"));
        assert_eq!(routed.ask(&query("b")), Ok(ProbeResult::Unsupported));
        assert_eq!(routed.counts().unadmitted, 1);
        assert_eq!(routed.counts().unadmitted_by.get("move:b"), Some(&1));
        assert_eq!(routed.counts().native, 0);
        // an abstention is counted by entity and answered by the pinned probe
        let mut routed = Routed::new(
            Fixed(Err(NativeFailure::Abstain("move:counter".to_string()))),
            Fallback(0),
            AllAdmitted,
        );
        for _ in 0..2 {
            assert_eq!(routed.ask(&query("a")), Ok(ProbeResult::Unsupported));
        }
        assert_eq!(routed.counts().abstained.get("move:counter"), Some(&2));
        assert_eq!(routed.fallback.0, 2);
        // a native failure is the failure: the pinned probe is not asked
        let mut routed = Routed::new(
            Fixed(Err(NativeFailure::Failure(ProbeFailure::Unqueueable))),
            Fallback(0),
            AllAdmitted,
        );
        assert_eq!(routed.ask(&query("a")), Err(ProbeFailure::Unqueueable));
        assert_eq!(routed.fallback.0, 0);
    }

    fn mv(id: &str, target: &str) -> Move {
        Move {
            id: id.to_string(),
            target: Some(target.to_string()),
            damaging: true,
        }
    }

    #[test]
    fn the_assumer_gets_the_roster_index_not_the_position() {
        // positions 0 and 1 hold roster entries 4 and 2: the table is keyed by roster index, the locations by position
        let (mut session, _) = scripted(plain);
        let mut sets: Vec<Vec<Result<Assumed, AssumeFail>>> = vec![vec![]; 5];
        sets[4] = vec![Ok(set("roster4", "a", Some(100)))];
        sets[2] = vec![Ok(set("roster2", "a", Some(100)))];
        let assumer = table(sets);
        let calls = Rc::clone(&assumer.calls);
        let mut port = NativePort::new(
            view(vec![
                Some(mon_at(4, None, false)),
                Some(mon_at(2, None, false)),
            ]),
            assumer,
            &mut session,
            HpRounding::Floor,
        );
        let foes = port.foes().0.unwrap();
        assert_eq!(foes.iter().map(|f| f.loc).collect::<Vec<_>>(), vec![1, 2]);
        assert_eq!(port.foes[0].1.paste, "roster4");
        assert_eq!(port.foes[1].1.paste, "roster2");
        assert_eq!(
            calls.borrow().iter().map(|c| c.0).collect::<Vec<_>>(),
            vec![4, 2]
        );
    }

    /// An assumer that ignores the ruled-out list and always returns the same ability.
    struct Stubborn;

    impl Assumer for Stubborn {
        fn assume(&mut self, _roster: usize, _ruled: &[String]) -> Result<Assumed, AssumeFail> {
            Ok(set("same", "limber", Some(50)))
        }
    }

    #[test]
    fn an_assumer_that_repeats_a_ruled_out_ability_cannot_loop_the_request() {
        let (mut session, _) = scripted(|query| match query {
            ProbeQuery::Damage { .. } => Err(ProbeFailure::Refused(Refusal::Status)),
            other => plain(other),
        });
        let mut port = NativePort::new(
            view(vec![Some(mon(Some("par"), false))]),
            Stubborn,
            &mut session,
            HpRounding::Floor,
        );
        assert_eq!(port.foes().0.unwrap_err(), Fail::AssumedSet);
    }

    /// What only the opponent knows: a stage each of the two actives holds that the player has not been shown.
    #[derive(Clone, Copy)]
    struct World {
        hidden_boost: [i64; 2],
    }

    /// The view of a world. `leak` is the negative control: it lets the hidden fact into the facts the port reads.
    struct WorldView {
        world: World,
        leak: bool,
    }

    impl View for WorldView {
        fn own(&mut self) -> Result<Vec<Fighter>, Fail> {
            Ok(vec![fighter("own0")])
        }
        fn foe_slots(&mut self) -> Vec<Option<FoeMon>> {
            (0..2)
                .map(|n| {
                    let hidden = self.world.hidden_boost.get(n).copied().unwrap_or(0);
                    Some(FoeMon {
                        boosts: [if self.leak { hidden } else { 0 }, 0, 0, 0, 0],
                        ..mon_at(n, None, false)
                    })
                })
                .collect()
        }
        fn field(&self, _attacker_is_own: bool) -> Field {
            field()
        }
    }

    /// Builds sets from the roster index alone: public facts.
    struct ByRoster;

    impl Assumer for ByRoster {
        fn assume(&mut self, roster: usize, _ruled: &[String]) -> Result<Assumed, AssumeFail> {
            Ok(set(&format!("foe{roster}-hardy"), "a", Some(100)))
        }
    }

    /// A probe that makes a foe's stage matter: the damage a defender takes grows with its attack stage.
    #[allow(clippy::unnecessary_wraps)]
    fn by_boost(query: &ProbeQuery) -> Result<ProbeResult, ProbeFailure> {
        match query {
            ProbeQuery::Damage { defender, .. } => {
                let roll = 20 + 70 * defender.boosts[0];
                Ok(ProbeResult::Computed(ProbeAnswer::Damage(damage_answer(
                    roll,
                    defender.hp.unwrap_or(200),
                ))))
            }
            other => plain(other),
        }
    }

    /// The choice, the counts and every query the probe was asked, in order.
    fn play(world: World, leak: bool) -> (String, crate::damage_aware::Counts, Vec<ProbeQuery>) {
        let (mut session, log) = scripted(by_boost);
        let mut port = NativePort::new(
            WorldView { world, leak },
            ByRoster,
            &mut session,
            HpRounding::Floor,
        );
        let choices = vec!["move 1 1".to_string(), "move 1 2".to_string()];
        let none: Vec<String> = vec![];
        let active = vec![vec![mv("surf", "normal")]];
        let decision = Decision {
            phase: Phase::Move,
            choices: &choices,
            pending: &none,
            flagged: false,
            active: &active,
        };
        let mut actor = Actor::new(SCORING, 0, None).unwrap();
        let chosen = actor.decide(&decision, &mut port).unwrap();
        let counts = *actor.counts();
        let asked = log.borrow().clone();
        (chosen, counts, asked)
    }

    #[test]
    fn the_actor_over_the_native_port_scores_and_counts_like_the_typescript_one() {
        // hand-worked: both foes take 20 of 200 (100,000 ppm), so the first candidate wins (the legal set's order); the asks are
        // two maximum-hit-point queries (one per assumed paste), two damage queries and the two threat checks of the foes' revealed
        // move (no knock-out, so no speed order), each a distinct query run once
        let (chosen, counts, asked) = play(
            World {
                hidden_boost: [0, 0],
            },
            false,
        );
        assert_eq!(chosen, "move 1 1");
        assert_eq!(counts.scored_decisions, 1);
        assert_eq!(counts.queries, 6);
        assert_eq!(counts.probe_runs, 6);
        assert_eq!(counts.unsupported_queries, 0);
        assert_eq!(asked.len(), 6);
    }

    #[test]
    fn equal_player_views_give_equal_asks_and_choices_whatever_the_opponent_holds_unrevealed() {
        // two worlds that differ only in what the opponent holds unrevealed (a stage on one active or the other)
        let a = World {
            hidden_boost: [1, 0],
        };
        let b = World {
            hidden_boost: [0, 1],
        };
        // the view the port reads is built from public facts: the same queries in the same order, the same choice and counts
        assert_eq!(play(a, false), play(b, false));
        // negative control: the same port, handed the hidden fact through the view, asks other queries and chooses otherwise
        let (chose_a, _, asked_a) = play(a, true);
        let (chose_b, _, asked_b) = play(b, true);
        assert_ne!(asked_a, asked_b);
        assert_eq!(chose_a, "move 1 1");
        assert_eq!(chose_b, "move 1 2");
    }
}
