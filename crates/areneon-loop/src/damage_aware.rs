//! The `damage-aware@v3` scorer, ported from `packages/showdown-bridge/src/damage-aware-*.ts` (ADR-032 step L4b, #1588).
//!
//! No decision logic is new here: this reproduces the TypeScript actor's integer scoring, its tie order, its
//! fallbacks and its nine counts for the records `config/baselines/damage-aware.v1.json` (weights, no belief) and
//! `damage-aware.v3.json` (the engine's choice-location convention). The scorer is pure integer arithmetic over
//! what a [`Port`] answers; it computes no stat, damage or speed number and knows no game rule beyond the engine's
//! request target-type names that the TypeScript view also lists.
//!
//! Slice L4b-1 is the scorer: the choice parser, the value function, the target rules, the discount, the tie order,
//! the fallbacks, the epsilon draw and the counts. What a [`Port`] is made of (the public-state reader, the assumed
//! sets of ADR A, the probe queries of the admitted native backend, the memo that decides `probe_runs`) is the next
//! slice; here a port is whatever answers the same questions, and the regression set (`tests/damage_aware_regression.rs`)
//! replays the TypeScript actor's recorded answers through it. The `damage-aware@v4` and later situational records and
//! the `v2` belief record are out of scope: a record that carries their fields is not this actor.

#![allow(clippy::missing_errors_doc)]

use std::collections::HashMap;
use std::fmt;

/// Parts per million, the unit of every score.
pub const PPM: i64 = 1_000_000;
/// The rolls of one damage vector.
pub const ROLLS: usize = 16;
const ROLLS_I64: i64 = 16;

/// The reviewed weights of the record (`DamageAwareConfig.scoring`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scoring {
    pub ko_weight_ppm: i64,
    pub turn_order_discount_ppm: i64,
    pub crit_weight_ppm: i64,
}

/// A defect of the run: a shape the baseline does not know. It stops the run; no request falls back on it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Defect(pub String);

impl fmt::Display for Defect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "damage-aware: {}", self.0)
    }
}

impl std::error::Error for Defect {}

fn defect<T>(message: &str) -> Result<T, Defect> {
    Err(Defect(message.to_string()))
}

/// Why a request is answered by the `actor-rule` candidate instead of a score, or that the run stops.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fail {
    /// The reader does not show an own Pokemon the request lists (`reader_fallbacks`).
    ReaderGap,
    /// No legal assumed opponent set could be built (`assumed_set_fallbacks`).
    AssumedSet,
    /// The probe refused a query: a declared state the engine does not take (`probe_refusals`).
    ProbeRefusal,
    /// A defect: the run stops.
    Defect(Defect),
}

impl From<Defect> for Fail {
    fn from(value: Defect) -> Self {
        Self::Defect(value)
    }
}

/// The probe's exact crit chance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CritChance {
    Never,
    Always,
    /// The engine's own `randomChance(numerator, denominator)`.
    Fraction {
        numerator: i64,
        denominator: i64,
    },
}

/// The part of a probe `damage` answer the scorer reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DamageAnswer {
    pub no_crit: Vec<i64>,
    pub crit: Vec<i64>,
    pub crit_chance: CritChance,
    pub hp_current: i64,
}

/// The part of a probe `speed_order` answer the scorer reads: the tie groups in execution order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpeedOrder {
    pub groups: Vec<Vec<usize>>,
}

/// One probe answer as the scorer meets it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reply<T> {
    Computed(T),
    /// The probe answered `unsupported`: scored 0, never approximated.
    Unsupported,
    /// A speed order the probe cannot queue: no discount, counted as unsupported.
    Limit,
    /// A declared state the engine does not take: the request falls back.
    Refused,
}

/// A probe answer and whether the probe was actually run (false: answered from the game's memo).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Asked<T> {
    pub reply: Reply<T>,
    pub ran: bool,
}

/// One Pokemon of a query: an own active (by request slot) or a foe (by choice location).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Who {
    Own(usize),
    Foe(i64),
}

/// A damage query: one attacker, one defender, one move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DamageQ<'a> {
    pub attacker: Who,
    pub defender: Who,
    pub mv: &'a str,
    /// The candidate's Mega Evolution, declared on an own attacker.
    pub mega: bool,
}

impl DamageQ<'_> {
    /// The key the regression record names the query by (`d:o<slot>:<mega>><f<loc>:<move>`, `d:f<loc>>o<slot>:<move>`).
    #[must_use]
    pub fn key(&self) -> String {
        let attacker = match self.attacker {
            Who::Own(slot) => format!("o{slot}:{}", u8::from(self.mega)),
            Who::Foe(loc) => format!("f{loc}"),
        };
        let defender = match self.defender {
            Who::Own(slot) => format!("o{slot}"),
            Who::Foe(loc) => format!("f{loc}"),
        };
        format!("d:{attacker}>{defender}:{}", self.mv)
    }
}

/// A 1v1 speed-order query: the own action against the foe's first knock-out-capable revealed move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrderQ<'a> {
    pub slot: usize,
    pub foe: i64,
    pub mv: &'a str,
    pub mega: bool,
    pub threat: &'a str,
}

impl OrderQ<'_> {
    /// The key the regression record names the query by (`s:o<slot>:<mega>:<move>|f<loc>:<threat>`).
    #[must_use]
    pub fn key(&self) -> String {
        format!(
            "s:o{}:{}:{}|f{}:{}",
            self.slot,
            u8::from(self.mega),
            self.mv,
            self.foe,
            self.threat
        )
    }
}

/// A revealed move of an assumed opponent set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Revealed {
    pub id: String,
    /// A Status move: never a threat.
    pub status: bool,
}

/// An opposing active with its assumed set, by choice location.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Foe {
    /// Engine convention (`getAtLoc`): location L is the foe in active slot L - 1.
    pub loc: i64,
    pub revealed: Vec<Revealed>,
}

/// What building the foes (the assumed sets and the maximum hit points) added to the view's counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ViewDelta {
    pub queries: u64,
    pub probe_runs: u64,
    pub unsupported_queries: u64,
}

/// What the scorer asks of the view and the probe. The next slice implements it over the native reader, the assumed
/// sets and the admitted probes; the regression set replays recorded answers.
pub trait Port {
    /// The own actives are read from the request and the reader's state; `ReaderGap` when the reader does not show one.
    fn own_slots(&mut self) -> Result<(), Fail>;
    /// The opposing actives with their assumed sets, built on first use (once per request).
    fn foes(&mut self) -> (Result<Vec<Foe>, Fail>, ViewDelta);
    fn damage(&mut self, query: &DamageQ<'_>) -> Result<Asked<DamageAnswer>, Defect>;
    fn order(&mut self, query: &OrderQ<'_>) -> Result<Asked<SpeedOrder>, Defect>;
}

/// The nine counts of `DamageAwareCounts`, per game.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub decisions: u64,
    pub preview_decisions: u64,
    pub scored_decisions: u64,
    pub queries: u64,
    pub probe_runs: u64,
    pub unsupported_queries: u64,
    pub reader_fallbacks: u64,
    pub assumed_set_fallbacks: u64,
    pub epsilon_plays: u64,
    pub probe_refusals: u64,
}

/// One slot part of a joint choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotPart {
    Pass,
    Switch(u64),
    Move {
        index: u64,
        target: Option<i64>,
        mega: bool,
    },
}

fn positive(text: Option<&str>) -> Result<u64, Defect> {
    let valid = text.is_some_and(|t| {
        !t.starts_with('0') && !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit())
    });
    match text.filter(|_| valid).and_then(|t| t.parse::<u64>().ok()) {
        Some(value) => Ok(value),
        None => defect("a choice index is a positive integer"),
    }
}

fn parse_slot(text: &str) -> Result<SlotPart, Defect> {
    let words: Vec<&str> = text.split(' ').collect();
    match (words.first().copied(), words.len()) {
        (Some("pass"), 1) => Ok(SlotPart::Pass),
        (Some("switch"), 2) => Ok(SlotPart::Switch(positive(words.get(1).copied())?)),
        (Some("move"), _) => {
            let mut rest: Vec<&str> = words.iter().skip(2).copied().collect();
            let mega = rest.last() == Some(&"mega");
            if mega {
                rest.pop();
            }
            if rest.len() > 1 {
                return defect("a move names at most one target");
            }
            let target = match rest.first() {
                None => None,
                Some(word) => {
                    let digits = word.strip_prefix('-').unwrap_or(word);
                    let valid = !digits.is_empty()
                        && !digits.starts_with('0')
                        && digits.bytes().all(|b| b.is_ascii_digit());
                    match word.parse::<i64>() {
                        Ok(value) if valid => Some(value),
                        _ => return defect("a move target is a signed location"),
                    }
                }
            };
            Ok(SlotPart::Move {
                index: positive(words.get(1).copied())?,
                target,
                mega,
            })
        }
        _ => defect("a slot part is pass, switch or move"),
    }
}

/// The slot parts of a battle choice, in slot order (`damage-aware-choice.ts`). A Team Preview choice is refused.
pub fn parse_joint_choice(choice: &str) -> Result<Vec<SlotPart>, Defect> {
    choice.split(", ").map(parse_slot).collect()
}

/// The mean over the 16 rolls of `min(roll, hp) / hp` plus the KO term, in ppm (`rollsValue`).
pub fn rolls_value(rolls: &[i64], hp: i64, ko_weight_ppm: i64) -> Result<i64, Defect> {
    if rolls.len() != ROLLS || hp < 1 {
        return defect("a damage vector has 16 rolls and the target has at least 1 hit point");
    }
    let mut dealt = 0_i64;
    let mut reaching = 0_i64;
    for &roll in rolls {
        dealt += roll.min(hp);
        if roll >= hp {
            reaching += 1;
        }
    }
    Ok((dealt * PPM).div_euclid(ROLLS_I64 * hp) + (ko_weight_ppm * reaching).div_euclid(ROLLS_I64))
}

/// The probe's crit chance in ppm (`critChancePpm`).
pub fn crit_chance_ppm(chance: CritChance) -> Result<i64, Defect> {
    match chance {
        CritChance::Never => Ok(0),
        CritChance::Always => Ok(PPM),
        CritChance::Fraction {
            numerator,
            denominator,
        } => {
            if denominator < 1 {
                return defect("a crit chance has a positive denominator");
            }
            Ok((numerator * PPM).div_euclid(denominator))
        }
    }
}

/// The value of one move into one target (`damageValue`): the no-crit vector and the crit vector in the weighted share.
pub fn damage_value(answer: &DamageAnswer, scoring: &Scoring) -> Result<i64, Defect> {
    let plain = rolls_value(&answer.no_crit, answer.hp_current, scoring.ko_weight_ppm)?;
    let weight = (crit_chance_ppm(answer.crit_chance)? * scoring.crit_weight_ppm).div_euclid(PPM);
    if weight == 0 {
        return Ok(plain);
    }
    let crit = rolls_value(&answer.crit, answer.hp_current, scoring.ko_weight_ppm)?;
    Ok(((PPM - weight) * plain + weight * crit).div_euclid(PPM))
}

/// True when some no-crit roll reaches the target's current hit points (`canKnockOut`).
#[must_use]
pub fn can_knock_out(answer: &DamageAnswer) -> bool {
    answer.hp_current >= 1 && answer.no_crit.iter().any(|&roll| roll >= answer.hp_current)
}

/// `value` after the turn-order discount (`discounted`).
#[must_use]
pub fn discounted(value: i64, discount_ppm: i64) -> i64 {
    (value * (PPM - discount_ppm)).div_euclid(PPM)
}

/// True when action `first` is in a strictly earlier tie group than `second` (`actsBefore`).
pub fn acts_before(order: &SpeedOrder, first: usize, second: usize) -> Result<bool, Defect> {
    let group = |action: usize| {
        order
            .groups
            .iter()
            .position(|members| members.contains(&action))
    };
    match (group(first), group(second)) {
        (Some(a), Some(b)) => Ok(a < b),
        _ => defect("a speed order names every action in some group"),
    }
}

/// What a move's request target type hits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Aim {
    Single,
    Random,
    Every,
    None,
}

/// The engine's `MoveTarget` names by what the scorer does with them; any other name fails closed.
fn aim_of(target: Option<&str>) -> Result<Aim, Defect> {
    match target {
        Some("normal" | "any" | "adjacentFoe") => Ok(Aim::Single),
        Some("randomNormal") => Ok(Aim::Random),
        Some("allAdjacentFoes" | "allAdjacent") => Ok(Aim::Every),
        None
        | Some(
            "self" | "adjacentAlly" | "adjacentAllyOrSelf" | "allySide" | "allyTeam" | "allies"
            | "foeSide" | "all" | "scripted",
        ) => Ok(Aim::None),
        Some(_) => defect("a move target type the baseline does not know"),
    }
}

/// A move of the request's active entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Move {
    pub id: String,
    /// The request's target type; `None` for a locked move.
    pub target: Option<String>,
    /// The engine knows the move and it is not a Status move.
    pub damaging: bool,
}

/// What kind of request is being answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Preview,
    Move,
    /// A forced switch or a wait: nothing to score.
    Other,
}

/// One request as the actor receives it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decision<'a> {
    pub phase: Phase,
    /// The legal choice set's non-pending candidates in canonical order, then its pending ones.
    pub choices: &'a [String],
    pub pending: &'a [String],
    /// The reader flagged a line fed with this request.
    pub flagged: bool,
    /// Own actives' moves, by request slot.
    pub active: &'a [Vec<Move>],
}

/// A defect-free choice, or the run stops.
pub type Chosen = Result<String, Defect>;

/// The first non-pending candidate in canonical order, else the first pending one (`actorRule`).
fn actor_rule(decision: &Decision<'_>) -> Chosen {
    match decision
        .choices
        .first()
        .or_else(|| decision.pending.first())
    {
        Some(choice) => Ok(choice.clone()),
        None => defect("the legal choice set has no candidate"),
    }
}

/// One step of Mulberry32 (`random-legal.ts`): the next state and a uniform 32-bit output.
fn mulberry32(state: u32) -> (u32, u32) {
    let next = state.wrapping_add(0x6D2B_79F5);
    let mut t = (next ^ (next >> 15)).wrapping_mul(next | 0x1);
    t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 0x3D));
    (next, t ^ (t >> 14))
}

/// A uniform integer in `[0, n)` from 32-bit draws, rejection removing the modulo bias (`randomBelow`).
fn below(n: u64, state: u32) -> (u32, u64) {
    let limit = (1_u64 << 32) - ((1_u64 << 32) % n);
    let (mut next, mut value) = mulberry32(state);
    while u64::from(value) >= limit {
        (next, value) = mulberry32(next);
    }
    (next, u64::from(value) % n)
}

/// The scorer's cache key of a move part.
type PartKey = (usize, u64, Option<i64>, bool);

/// One request's scoring: the caches, the foes (built on first use) and the counts it adds to.
struct Run<'a> {
    scoring: &'a Scoring,
    counts: &'a mut Counts,
    port: &'a mut dyn Port,
    foes: Option<Vec<Foe>>,
    scores: HashMap<PartKey, i64>,
    threats: HashMap<(usize, i64), Option<String>>,
}

impl Run<'_> {
    fn foes_now(&mut self) -> Result<Vec<Foe>, Fail> {
        if let Some(foes) = &self.foes {
            return Ok(foes.clone());
        }
        let (built, delta) = self.port.foes();
        self.counts.queries += delta.queries;
        self.counts.probe_runs += delta.probe_runs;
        self.counts.unsupported_queries += delta.unsupported_queries;
        let foes = built?;
        self.foes = Some(foes.clone());
        Ok(foes)
    }

    /// The foes a move part hits, by the request's target type (`foesHit`); the foes are built only for the types that need them.
    fn foes_hit(
        &mut self,
        target_type: Option<&str>,
        target: Option<i64>,
    ) -> Result<(Aim, Vec<Foe>), Fail> {
        let aim = aim_of(target_type)?;
        let foes = match aim {
            Aim::None => Vec::new(),
            Aim::Single => {
                let Some(location) = target else {
                    return Err(Defect("a move that needs a target has none".to_string()).into());
                };
                self.foes_now()?
                    .into_iter()
                    .filter(|foe| foe.loc == location)
                    .collect()
            }
            Aim::Random | Aim::Every => self.foes_now()?,
        };
        Ok((aim, foes))
    }

    fn ask_damage(&mut self, query: &DamageQ<'_>) -> Result<Option<DamageAnswer>, Fail> {
        let asked = self.port.damage(query)?;
        self.counts.queries += 1;
        if asked.ran {
            self.counts.probe_runs += 1;
        }
        match asked.reply {
            Reply::Computed(answer) => Ok(Some(answer)),
            Reply::Unsupported | Reply::Limit => {
                self.counts.unsupported_queries += 1;
                Ok(None)
            }
            Reply::Refused => Err(Fail::ProbeRefusal),
        }
    }

    fn ask_order(&mut self, query: &OrderQ<'_>) -> Result<Option<SpeedOrder>, Fail> {
        let asked = self.port.order(query)?;
        self.counts.queries += 1;
        if asked.ran {
            self.counts.probe_runs += 1;
        }
        match asked.reply {
            Reply::Computed(order) => Ok(Some(order)),
            Reply::Unsupported | Reply::Limit => {
                self.counts.unsupported_queries += 1;
                Ok(None)
            }
            Reply::Refused => Err(Fail::ProbeRefusal),
        }
    }

    /// The first revealed move of `foe` that can knock own slot `slot` out, or `None` (`threatOf`).
    fn threat_of(&mut self, slot: usize, foe: &Foe) -> Result<Option<String>, Fail> {
        if let Some(known) = self.threats.get(&(slot, foe.loc)) {
            return Ok(known.clone());
        }
        let mut found: Option<String> = None;
        for revealed in &foe.revealed {
            if found.is_some() || revealed.status {
                continue;
            }
            let query = DamageQ {
                attacker: Who::Foe(foe.loc),
                defender: Who::Own(slot),
                mv: &revealed.id,
                mega: false,
            };
            if self
                .ask_damage(&query)?
                .is_some_and(|answer| can_knock_out(&answer))
            {
                found = Some(revealed.id.clone());
            }
        }
        self.threats.insert((slot, foe.loc), found.clone());
        Ok(found)
    }

    /// One own move into one foe, discounted when the foe can knock the actor out and acts first (`against`).
    fn against(&mut self, slot: usize, mv: &str, mega: bool, foe: &Foe) -> Result<i64, Fail> {
        let query = DamageQ {
            attacker: Who::Own(slot),
            defender: Who::Foe(foe.loc),
            mv,
            mega,
        };
        let Some(answer) = self.ask_damage(&query)? else {
            return Ok(0);
        };
        let value = damage_value(&answer, self.scoring)?;
        let threat = if value == 0 {
            None
        } else {
            self.threat_of(slot, foe)?
        };
        let Some(threat) = threat else {
            return Ok(value);
        };
        let order = OrderQ {
            slot,
            foe: foe.loc,
            mv,
            mega,
            threat: &threat,
        };
        let Some(order) = self.ask_order(&order)? else {
            return Ok(value);
        };
        if acts_before(&order, 1, 0)? {
            Ok(discounted(value, self.scoring.turn_order_discount_ppm))
        } else {
            Ok(value)
        }
    }

    fn move_score(
        &mut self,
        active: &[Vec<Move>],
        slot: usize,
        index: u64,
        target: Option<i64>,
        mega: bool,
    ) -> Result<i64, Fail> {
        let key = (slot, index, target, mega);
        if let Some(known) = self.scores.get(&key) {
            return Ok(*known);
        }
        // `score_choices` has checked that every choice has one part per active entry, so `slot` indexes `active`.
        let moves = &active[slot];
        let position = usize::try_from(index).ok().and_then(|i| i.checked_sub(1));
        let Some(slot_move) = position.and_then(|p| moves.get(p)) else {
            return Err(Defect("a move of the request is not an object".to_string()).into());
        };
        let mut value = 0;
        if slot_move.damaging {
            let (aim, targets) = self.foes_hit(slot_move.target.as_deref(), target)?;
            let mut sum = 0_i64;
            for foe in &targets {
                sum += self.against(slot, &slot_move.id, mega, foe)?;
            }
            value = match i64::try_from(targets.len()) {
                Ok(n) if aim == Aim::Random && n > 0 => sum.div_euclid(n),
                _ => sum,
            };
        }
        self.scores.insert(key, value);
        Ok(value)
    }

    /// The score of every legal choice, in the legal set's order (`scoreChoices`, no situational or success parts).
    fn score_choices(&mut self, decision: &Decision<'_>) -> Result<Vec<i64>, Fail> {
        let mut totals = Vec::with_capacity(decision.choices.len());
        for choice in decision.choices {
            let parts = parse_joint_choice(choice)?;
            if parts.len() != decision.active.len() {
                return Err(Defect(
                    "a choice has a different number of parts than the request has active Pokemon"
                        .to_string(),
                )
                .into());
            }
            let mut total = 0_i64;
            for (slot, part) in parts.iter().enumerate() {
                if let SlotPart::Move {
                    index,
                    target,
                    mega,
                } = *part
                {
                    total += self.move_score(decision.active, slot, index, target, mega)?;
                }
            }
            totals.push(total);
        }
        Ok(totals)
    }
}

/// The index of the first of the highest totals (`best`): ties keep the legal set's order.
fn best(totals: &[i64]) -> usize {
    let mut pick = 0;
    for (index, total) in totals.iter().enumerate() {
        if *total > totals[pick] {
            pick = index;
        }
    }
    pick
}

/// One damage-aware seat of one game: its counts and, for a record with `epsilon_ppm` above 0, its random stream.
#[derive(Clone, Debug)]
pub struct Actor {
    scoring: Scoring,
    epsilon_ppm: u64,
    stream: u32,
    counts: Counts,
}

impl Actor {
    /// A new actor; a record with `epsilon_ppm` above 0 needs the seat's baseline seed (`DamageAwareError` otherwise).
    pub fn new(scoring: Scoring, epsilon_ppm: u64, seed: Option<u32>) -> Result<Self, Defect> {
        if epsilon_ppm > 0 && seed.is_none() {
            return defect("epsilon_ppm above 0 needs the seat's baseline seed");
        }
        Ok(Self {
            scoring,
            epsilon_ppm,
            stream: seed.unwrap_or(0),
            counts: Counts::default(),
        })
    }

    /// The counts so far.
    #[must_use]
    pub const fn counts(&self) -> &Counts {
        &self.counts
    }

    /// Answer one request (`decide`): Team Preview, the epsilon play, the requests with nothing to score, the reader fallback,
    /// then the scored choice or the `actor-rule` candidate of a fallback.
    pub fn decide(&mut self, decision: &Decision<'_>, port: &mut dyn Port) -> Chosen {
        self.counts.decisions += 1;
        if decision.phase == Phase::Preview {
            self.counts.preview_decisions += 1;
            return actor_rule(decision);
        }
        if self.epsilon_ppm > 0 {
            let (state, value) = below(1_000_000, self.stream);
            self.stream = state;
            if value < self.epsilon_ppm {
                let pool = if decision.choices.is_empty() {
                    decision.pending
                } else {
                    decision.choices
                };
                if pool.is_empty() {
                    return defect("the legal choice set has no candidate");
                }
                let (state, value) = below(pool.len() as u64, self.stream);
                self.stream = state;
                self.counts.epsilon_plays += 1;
                return usize::try_from(value)
                    .ok()
                    .and_then(|i| pool.get(i))
                    .cloned()
                    .ok_or_else(|| Defect("a draw is below the pool".to_string()));
            }
        }
        if decision.phase != Phase::Move || decision.choices.len() < 2 {
            return actor_rule(decision);
        }
        if decision.flagged {
            self.counts.reader_fallbacks += 1;
            return actor_rule(decision);
        }
        match self.score(decision, port) {
            Ok(choice) => {
                self.counts.scored_decisions += 1;
                Ok(choice)
            }
            Err(fail) => {
                let counter = match fail {
                    Fail::Defect(error) => return Err(error),
                    Fail::ReaderGap => &mut self.counts.reader_fallbacks,
                    Fail::AssumedSet => &mut self.counts.assumed_set_fallbacks,
                    Fail::ProbeRefusal => &mut self.counts.probe_refusals,
                };
                *counter += 1;
                actor_rule(decision)
            }
        }
    }

    fn score(&mut self, decision: &Decision<'_>, port: &mut dyn Port) -> Result<String, Fail> {
        port.own_slots()?;
        let mut run = Run {
            scoring: &self.scoring,
            counts: &mut self.counts,
            port,
            foes: None,
            scores: HashMap::new(),
            threats: HashMap::new(),
        };
        let totals = run.score_choices(decision)?;
        decision.choices.get(best(&totals)).cloned().ok_or_else(|| {
            Fail::Defect(Defect("the legal choice set has no candidate".to_string()))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCORING: Scoring = Scoring {
        ko_weight_ppm: 1_000_000,
        turn_order_discount_ppm: 500_000,
        crit_weight_ppm: 1_000_000,
    };

    fn rolls(v: i64) -> Vec<i64> {
        vec![v; ROLLS]
    }

    fn answer(no_crit: Vec<i64>, crit: Vec<i64>, chance: CritChance, hp: i64) -> DamageAnswer {
        DamageAnswer {
            no_crit,
            crit,
            crit_chance: chance,
            hp_current: hp,
        }
    }

    fn strings(list: &[&str]) -> Vec<String> {
        list.iter().map(ToString::to_string).collect()
    }

    fn mv(id: &str, target: Option<&str>, damaging: bool) -> Move {
        Move {
            id: id.to_string(),
            target: target.map(ToString::to_string),
            damaging,
        }
    }

    #[test]
    fn parses_every_slot_shape() {
        assert_eq!(
            parse_joint_choice("move 2 1 mega, switch 3").unwrap(),
            vec![
                SlotPart::Move {
                    index: 2,
                    target: Some(1),
                    mega: true
                },
                SlotPart::Switch(3)
            ]
        );
        assert_eq!(
            parse_joint_choice("move 1, pass").unwrap(),
            vec![
                SlotPart::Move {
                    index: 1,
                    target: None,
                    mega: false
                },
                SlotPart::Pass
            ]
        );
        assert_eq!(
            parse_joint_choice("move 1 -2").unwrap(),
            vec![SlotPart::Move {
                index: 1,
                target: Some(-2),
                mega: false
            }]
        );
        assert_eq!(
            parse_joint_choice("move 4 mega").unwrap(),
            vec![SlotPart::Move {
                index: 4,
                target: None,
                mega: true
            }]
        );
    }

    #[test]
    fn refuses_every_malformed_slot() {
        for bad in [
            "team 1234",
            "move",
            "move 0",
            "move 01",
            "move x",
            "move 1 2 3",
            "move 1 0",
            "move 1 x",
            "move 1 -",
            "move 1 -0",
            "switch",
            "switch 0",
            "switch 1 2",
            "pass 1",
            "",
            "move 99999999999999999999",
        ] {
            assert!(parse_joint_choice(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn rolls_value_matches_hand_values() {
        // all rolls 50 into 100 hp: mean 500000, none reaches
        assert_eq!(rolls_value(&rolls(50), 100, 1_000_000).unwrap(), 500_000);
        // 8 rolls reach 40 hp (min 40, share 1/2) and 8 do 20: dealt = 8*40 + 8*20 = 480, over 16 * 40 = 750000, plus 500000
        let mut mixed = rolls(40);
        for roll in mixed.iter_mut().take(8) {
            *roll = 20;
        }
        assert_eq!(
            rolls_value(&mixed, 40, 1_000_000).unwrap(),
            750_000 + 500_000
        );
        assert_eq!(rolls_value(&mixed, 40, 0).unwrap(), 750_000);
        assert!(rolls_value(&rolls(1)[..15], 10, 0).is_err());
        assert!(rolls_value(&rolls(1), 0, 0).is_err());
    }

    #[test]
    fn crit_chance_and_blend() {
        assert_eq!(crit_chance_ppm(CritChance::Never).unwrap(), 0);
        assert_eq!(crit_chance_ppm(CritChance::Always).unwrap(), PPM);
        assert_eq!(
            crit_chance_ppm(CritChance::Fraction {
                numerator: 1,
                denominator: 24
            })
            .unwrap(),
            41_666
        );
        assert!(
            crit_chance_ppm(CritChance::Fraction {
                numerator: 1,
                denominator: 0
            })
            .is_err()
        );
        // never: the plain vector alone
        let plain = answer(rolls(50), rolls(100), CritChance::Never, 100);
        assert_eq!(damage_value(&plain, &SCORING).unwrap(), 500_000);
        // always, weight 1: the crit vector alone (100 into 100 reaches: 1000000 + 1000000)
        let always = answer(rolls(50), rolls(100), CritChance::Always, 100);
        assert_eq!(damage_value(&always, &SCORING).unwrap(), 2_000_000);
        // chance 1/2 at crit weight 500000: weight 250000, (750000 * 500000 + 250000 * 2000000) / 1000000 = 875000
        let half = Scoring {
            crit_weight_ppm: 500_000,
            ..SCORING
        };
        let chance = answer(
            rolls(50),
            rolls(100),
            CritChance::Fraction {
                numerator: 1,
                denominator: 2,
            },
            100,
        );
        assert_eq!(damage_value(&chance, &half).unwrap(), 875_000);
    }

    #[test]
    fn knock_out_discount_and_order() {
        assert!(can_knock_out(&answer(
            rolls(10),
            rolls(10),
            CritChance::Never,
            10
        )));
        assert!(!can_knock_out(&answer(
            rolls(9),
            rolls(9),
            CritChance::Never,
            10
        )));
        assert!(!can_knock_out(&answer(
            rolls(9),
            rolls(9),
            CritChance::Never,
            0
        )));
        assert_eq!(discounted(1_000_001, 500_000), 500_000);
        let order = SpeedOrder {
            groups: vec![vec![1], vec![0]],
        };
        assert!(acts_before(&order, 1, 0).unwrap());
        assert!(!acts_before(&order, 0, 1).unwrap());
        let tie = SpeedOrder {
            groups: vec![vec![0, 1]],
        };
        assert!(!acts_before(&tie, 1, 0).unwrap());
        assert!(acts_before(&tie, 2, 0).is_err());
    }

    #[test]
    fn target_types() {
        assert_eq!(aim_of(None).unwrap(), Aim::None);
        assert_eq!(aim_of(Some("normal")).unwrap(), Aim::Single);
        assert_eq!(aim_of(Some("any")).unwrap(), Aim::Single);
        assert_eq!(aim_of(Some("adjacentFoe")).unwrap(), Aim::Single);
        assert_eq!(aim_of(Some("randomNormal")).unwrap(), Aim::Random);
        assert_eq!(aim_of(Some("allAdjacentFoes")).unwrap(), Aim::Every);
        assert_eq!(aim_of(Some("allAdjacent")).unwrap(), Aim::Every);
        for none in [
            "self",
            "adjacentAlly",
            "adjacentAllyOrSelf",
            "allySide",
            "allyTeam",
            "allies",
            "foeSide",
            "all",
            "scripted",
        ] {
            assert_eq!(aim_of(Some(none)).unwrap(), Aim::None);
        }
        assert!(aim_of(Some("mystery")).is_err());
    }

    #[test]
    fn query_keys() {
        let own = DamageQ {
            attacker: Who::Own(1),
            defender: Who::Foe(2),
            mv: "surf",
            mega: true,
        };
        assert_eq!(own.key(), "d:o1:1>f2:surf");
        let foe = DamageQ {
            attacker: Who::Foe(1),
            defender: Who::Own(0),
            mv: "surf",
            mega: false,
        };
        assert_eq!(foe.key(), "d:f1>o0:surf");
        let order = OrderQ {
            slot: 0,
            foe: 2,
            mv: "surf",
            mega: false,
            threat: "tackle",
        };
        assert_eq!(order.key(), "s:o0:0:surf|f2:tackle");
    }

    #[test]
    fn mulberry_is_the_ts_stream() {
        // vectors computed with the TypeScript `random-legal.ts` (`mulberry32`, `randomBelow`)
        assert_eq!(mulberry32(0), (1_831_565_813, 1_144_304_738));
        assert_eq!(mulberry32(1), (1_831_565_814, 2_693_262_067));
        assert_eq!(mulberry32(u32::MAX), (1_831_565_812, 3_850_105_811));
        assert_eq!(below(1_000_000, 0), (1_831_565_813, 304_738));
        assert_eq!(below(1_000_000, 12345), (1_831_578_158, 900_869));
        assert_eq!(below(3, 0), (1_831_565_813, 2));
        // a rejected draw (n = 3e9: values at or above 2^32 - 2^32 % n are redrawn)
        assert_eq!(below(3_000_000_000, 2), (3_663_131_628, 1_395_857_638));
        // sequences from the TypeScript `randomBelow` for the seats' seeds used by the epsilon test (12345 and 7)
        let mut state = 12345;
        for (n, next, value) in [
            (1_000_000, 1_831_578_158, 900_869),
            (1_000_000, 3_663_143_971, 490_944),
            (3, 1_199_742_488, 1),
            (8, 3_031_308_301, 0),
            (1_000_000, 567_906_818, 978_186),
        ] {
            assert_eq!(below(n, state), (next, value));
            state = next;
        }
        state = 7;
        for (n, next, value) in [
            (1_000_000, 1_831_565_820, 271_532),
            (1_000_000, 3_663_131_633, 108_690),
            (3, 1_199_730_150, 2),
            (8, 3_031_295_963, 6),
            (1_000_000, 567_894_480, 590_375),
        ] {
            assert_eq!(below(n, state), (next, value));
            state = next;
        }
    }

    /// A port with one scripted answer per kind.
    struct Stub {
        gap: bool,
        foes: Result<Vec<Foe>, Fail>,
        delta: ViewDelta,
        damage: HashMap<String, Reply<DamageAnswer>>,
        order: Option<Reply<SpeedOrder>>,
        asked: Vec<String>,
    }

    impl Stub {
        fn new(foes: Result<Vec<Foe>, Fail>) -> Self {
            Self {
                gap: false,
                foes,
                delta: ViewDelta::default(),
                damage: HashMap::new(),
                order: None,
                asked: Vec::new(),
            }
        }
    }

    impl Port for Stub {
        fn own_slots(&mut self) -> Result<(), Fail> {
            if self.gap {
                Err(Fail::ReaderGap)
            } else {
                Ok(())
            }
        }
        fn foes(&mut self) -> (Result<Vec<Foe>, Fail>, ViewDelta) {
            (self.foes.clone(), self.delta)
        }
        fn damage(&mut self, query: &DamageQ<'_>) -> Result<Asked<DamageAnswer>, Defect> {
            self.asked.push(query.key());
            let reply = self
                .damage
                .get(&query.key())
                .cloned()
                .unwrap_or(Reply::Unsupported);
            Ok(Asked { reply, ran: true })
        }
        fn order(&mut self, query: &OrderQ<'_>) -> Result<Asked<SpeedOrder>, Defect> {
            self.asked.push(query.key());
            Ok(Asked {
                reply: self.order.clone().unwrap_or(Reply::Limit),
                ran: false,
            })
        }
    }

    fn foe(loc: i64, revealed: &[(&str, bool)]) -> Foe {
        Foe {
            loc,
            revealed: revealed
                .iter()
                .map(|(id, status)| Revealed {
                    id: (*id).to_string(),
                    status: *status,
                })
                .collect(),
        }
    }

    fn hit(value: i64, hp: i64) -> Reply<DamageAnswer> {
        Reply::Computed(answer(rolls(value), rolls(value), CritChance::Never, hp))
    }

    fn actor() -> Actor {
        Actor::new(SCORING, 0, None).unwrap()
    }

    fn decision<'a>(
        phase: Phase,
        choices: &'a [String],
        pending: &'a [String],
        active: &'a [Vec<Move>],
    ) -> Decision<'a> {
        Decision {
            phase,
            choices,
            pending,
            flagged: false,
            active,
        }
    }

    #[test]
    fn preview_and_unscored_requests_play_the_actor_rule() {
        let mut stub = Stub::new(Ok(vec![]));
        let mut a = actor();
        let choices = strings(&["team 1234", "team 1243"]);
        let none = strings(&[]);
        assert_eq!(
            a.decide(&decision(Phase::Preview, &choices, &none, &[]), &mut stub)
                .unwrap(),
            "team 1234"
        );
        // a lone candidate, a forced switch and a pending-only set are not scored
        let one = strings(&["move 1"]);
        assert_eq!(
            a.decide(&decision(Phase::Move, &one, &none, &[]), &mut stub)
                .unwrap(),
            "move 1"
        );
        assert_eq!(
            a.decide(&decision(Phase::Other, &choices, &none, &[]), &mut stub)
                .unwrap(),
            "team 1234"
        );
        let pending = strings(&["move 2"]);
        assert_eq!(
            a.decide(&decision(Phase::Move, &none, &pending, &[]), &mut stub)
                .unwrap(),
            "move 2"
        );
        assert_eq!(a.counts().decisions, 4);
        assert_eq!(a.counts().preview_decisions, 1);
        assert_eq!(a.counts().scored_decisions, 0);
        assert!(stub.asked.is_empty());
        let empty = strings(&[]);
        assert!(
            a.decide(&decision(Phase::Move, &empty, &empty, &[]), &mut stub)
                .is_err()
        );
    }

    #[test]
    fn scores_single_target_and_picks_the_first_of_the_best() {
        let active = vec![vec![
            mv("a", Some("normal"), true),
            mv("b", Some("normal"), true),
            mv("s", Some("self"), false),
        ]];
        let choices = strings(&["move 3", "move 1 1", "move 2 1", "move 1 2"]);
        let none = strings(&[]);
        let mut stub = Stub::new(Ok(vec![foe(1, &[]), foe(2, &[])]));
        stub.damage.insert("d:o0:0>f1:a".into(), hit(50, 100));
        stub.damage.insert("d:o0:0>f1:b".into(), hit(50, 100));
        stub.damage.insert("d:o0:0>f2:a".into(), hit(30, 100));
        let mut a = actor();
        // "move 1 1" and "move 2 1" tie at 500000: the first in the legal set's order wins
        assert_eq!(
            a.decide(&decision(Phase::Move, &choices, &none, &active), &mut stub)
                .unwrap(),
            "move 1 1"
        );
        assert_eq!(a.counts().scored_decisions, 1);
        // an unanswered query (b into f2 is not asked) and the unsupported ones are counted
        assert_eq!(a.counts().queries, 3);
        assert_eq!(a.counts().unsupported_queries, 0);
    }

    #[test]
    fn spread_sums_and_random_averages_and_unsupported_scores_zero() {
        let active = vec![vec![
            mv("spread", Some("allAdjacentFoes"), true),
            mv("rand", Some("randomNormal"), true),
            mv("u", Some("normal"), true),
        ]];
        let choices = strings(&["move 1", "move 2", "move 3 1"]);
        let none = strings(&[]);
        let mut stub = Stub::new(Ok(vec![foe(1, &[]), foe(2, &[])]));
        stub.damage.insert("d:o0:0>f1:spread".into(), hit(20, 100));
        stub.damage.insert("d:o0:0>f2:spread".into(), hit(30, 100));
        stub.damage.insert("d:o0:0>f1:rand".into(), hit(20, 100));
        stub.damage.insert("d:o0:0>f2:rand".into(), hit(30, 100));
        stub.delta = ViewDelta {
            queries: 2,
            probe_runs: 2,
            unsupported_queries: 1,
        };
        let mut a = actor();
        // spread 200000 + 300000 = 500000; random floor(250000); the unsupported one scores 0
        assert_eq!(
            a.decide(&decision(Phase::Move, &choices, &none, &active), &mut stub)
                .unwrap(),
            "move 1"
        );
        // 2 + 2 + 1 asked, plus the view's 2; unsupported: 1 asked + 1 of the view
        assert_eq!(a.counts().queries, 2 + 5);
        assert_eq!(a.counts().probe_runs, 2 + 5);
        assert_eq!(a.counts().unsupported_queries, 2);
    }

    #[test]
    fn a_threat_that_acts_first_discounts_once_per_slot_and_foe() {
        let active = vec![vec![
            mv("a", Some("normal"), true),
            mv("b", Some("normal"), true),
        ]];
        let choices = strings(&["move 1 1", "move 2 1"]);
        let none = strings(&[]);
        let mut stub = Stub::new(Ok(vec![foe(
            1,
            &[("status", true), ("big", false), ("other", false)],
        )]));
        stub.damage.insert("d:o0:0>f1:a".into(), hit(50, 100));
        stub.damage.insert("d:o0:0>f1:b".into(), hit(40, 100));
        // the foe's `big` knocks the actor out (hp 10, rolls 10); `other` is never asked once `big` is found
        stub.damage.insert("d:f1>o0:big".into(), hit(10, 10));
        stub.order = Some(Reply::Computed(SpeedOrder {
            groups: vec![vec![1], vec![0]],
        }));
        let mut a = actor();
        // a: 500000 discounted to 250000; b: 400000 discounted to 200000
        assert_eq!(
            a.decide(&decision(Phase::Move, &choices, &none, &active), &mut stub)
                .unwrap(),
            "move 1 1"
        );
        assert_eq!(
            stub.asked
                .iter()
                .filter(|k| k.starts_with("d:f1>o0"))
                .count(),
            1
        );
        assert_eq!(stub.asked.iter().filter(|k| k.starts_with("s:")).count(), 2);
    }

    #[test]
    fn a_threat_acting_second_or_unqueueable_keeps_the_value() {
        let active = vec![vec![mv("a", Some("normal"), true)]];
        let choices = strings(&["move 1 1", "move 1 2"]);
        let none = strings(&[]);
        for order in [
            Reply::Computed(SpeedOrder {
                groups: vec![vec![0], vec![1]],
            }),
            Reply::Limit,
            Reply::Unsupported,
        ] {
            let mut stub = Stub::new(Ok(vec![foe(1, &[("big", false)]), foe(2, &[])]));
            stub.damage.insert("d:o0:0>f1:a".into(), hit(50, 100));
            stub.damage.insert("d:f1>o0:big".into(), hit(10, 10));
            stub.order = Some(order.clone());
            let mut a = actor();
            assert_eq!(
                a.decide(&decision(Phase::Move, &choices, &none, &active), &mut stub)
                    .unwrap(),
                "move 1 1"
            );
            // the second foe's damage query is unanswered (`Unsupported`); a limit or unsupported speed order counts one more
            let unsupported = 1 + u64::from(
                order
                    != Reply::Computed(SpeedOrder {
                        groups: vec![vec![0], vec![1]],
                    }),
            );
            assert_eq!(a.counts().unsupported_queries, unsupported);
        }
    }

    #[test]
    fn fallbacks_are_counted_and_play_the_actor_rule() {
        let active = vec![vec![mv("a", Some("normal"), true)]];
        let choices = strings(&["move 1 2", "move 1 1"]);
        let none = strings(&[]);
        let mut a = actor();
        // flagged line
        let mut flagged = decision(Phase::Move, &choices, &none, &active);
        flagged.flagged = true;
        assert_eq!(
            a.decide(&flagged, &mut Stub::new(Ok(vec![]))).unwrap(),
            "move 1 2"
        );
        // reader gap
        let mut gap = Stub::new(Ok(vec![]));
        gap.gap = true;
        assert_eq!(
            a.decide(&decision(Phase::Move, &choices, &none, &active), &mut gap)
                .unwrap(),
            "move 1 2"
        );
        // assumed set, and the view's counts still add up
        let mut assumed = Stub::new(Err(Fail::AssumedSet));
        assumed.delta = ViewDelta {
            queries: 3,
            probe_runs: 1,
            unsupported_queries: 1,
        };
        assert_eq!(
            a.decide(
                &decision(Phase::Move, &choices, &none, &active),
                &mut assumed
            )
            .unwrap(),
            "move 1 2"
        );
        // a refused foe build and a refused damage query
        assert_eq!(
            a.decide(
                &decision(Phase::Move, &choices, &none, &active),
                &mut Stub::new(Err(Fail::ProbeRefusal))
            )
            .unwrap(),
            "move 1 2"
        );
        let mut refused = Stub::new(Ok(vec![foe(1, &[])]));
        refused.damage.insert("d:o0:0>f1:a".into(), Reply::Refused);
        assert_eq!(
            a.decide(
                &decision(Phase::Move, &choices, &none, &active),
                &mut refused
            )
            .unwrap(),
            "move 1 2"
        );
        let counts = a.counts();
        assert_eq!(
            (
                counts.reader_fallbacks,
                counts.assumed_set_fallbacks,
                counts.probe_refusals
            ),
            (2, 1, 2)
        );
        assert_eq!(counts.scored_decisions, 0);
        assert_eq!(
            (
                counts.queries,
                counts.probe_runs,
                counts.unsupported_queries
            ),
            (3 + 1, 1 + 1, 1)
        );
    }

    #[test]
    fn defects_stop_the_run() {
        let none = strings(&[]);
        let mut a = actor();
        // a part count that differs from the active count
        let choices = strings(&["move 1 1, move 1 1", "move 1 1, pass"]);
        let active = vec![vec![mv("a", Some("normal"), true)]];
        assert!(
            a.decide(
                &decision(Phase::Move, &choices, &none, &active),
                &mut Stub::new(Ok(vec![]))
            )
            .is_err()
        );
        // a move past the request's moves, a missing slot, an unknown target type, a targetless single-target move
        let past = strings(&["move 2 1", "move 1 1"]);
        assert!(
            a.decide(
                &decision(Phase::Move, &past, &none, &active),
                &mut Stub::new(Ok(vec![]))
            )
            .is_err()
        );
        assert!(
            a.decide(
                &decision(Phase::Move, &past, &none, &[vec![]]),
                &mut Stub::new(Ok(vec![]))
            )
            .is_err()
        );
        let two = strings(&["move 1 1", "move 1 2"]);
        assert!(
            a.decide(
                &decision(Phase::Move, &two, &none, &[]),
                &mut Stub::new(Ok(vec![]))
            )
            .is_err()
        );
        let odd = vec![vec![mv("a", Some("mystery"), true)]];
        assert!(
            a.decide(
                &decision(Phase::Move, &two, &none, &odd),
                &mut Stub::new(Ok(vec![]))
            )
            .is_err()
        );
        let aimless = strings(&["move 1", "move 1 1"]);
        assert!(
            a.decide(
                &decision(Phase::Move, &aimless, &none, &active),
                &mut Stub::new(Ok(vec![foe(1, &[])]))
            )
            .is_err()
        );
        // a bad choice and a bad answer
        let bad = strings(&["move 1 1", "team 12"]);
        assert!(
            a.decide(
                &decision(Phase::Move, &bad, &none, &active),
                &mut Stub::new(Ok(vec![]))
            )
            .is_err()
        );
        let mut broken = Stub::new(Ok(vec![foe(1, &[])]));
        broken.damage.insert(
            "d:o0:0>f1:a".into(),
            Reply::Computed(answer(rolls(1), rolls(1), CritChance::Never, 0)),
        );
        assert!(
            a.decide(&decision(Phase::Move, &two, &none, &active), &mut broken)
                .is_err()
        );
    }

    #[test]
    fn a_locked_move_and_a_status_move_score_zero_without_foes() {
        let active = vec![vec![
            mv("locked", None, true),
            mv("self", Some("self"), true),
        ]];
        let choices = strings(&["move 1", "move 2"]);
        let none = strings(&[]);
        let mut stub = Stub::new(Err(Fail::AssumedSet));
        let mut a = actor();
        assert_eq!(
            a.decide(&decision(Phase::Move, &choices, &none, &active), &mut stub)
                .unwrap(),
            "move 1"
        );
        assert_eq!(a.counts().scored_decisions, 1);
    }

    #[test]
    fn the_epsilon_path_draws_from_the_seats_stream() {
        assert!(Actor::new(SCORING, 1, None).is_err());
        let none = strings(&[]);
        let choices = strings(&["move 1 1", "move 1 2", "move 2 1"]);
        let active = vec![vec![
            mv("a", Some("normal"), true),
            mv("b", Some("normal"), true),
        ]];
        // epsilon of 1,000,000: every move request is a random play from the stream
        let mut a = Actor::new(SCORING, 1_000_000, Some(12345)).unwrap();
        let mut seen = Vec::new();
        for _ in 0..8 {
            seen.push(
                a.decide(
                    &decision(Phase::Move, &choices, &none, &active),
                    &mut Stub::new(Ok(vec![])),
                )
                .unwrap(),
            );
        }
        assert_eq!(a.counts().epsilon_plays, 8);
        assert_eq!(a.counts().scored_decisions, 0);
        assert!(seen.iter().all(|c| choices.contains(c)));
        // the pending-only pool, and an empty set
        let pending = strings(&["move 1 1"]);
        assert_eq!(
            a.decide(
                &decision(Phase::Move, &none, &pending, &active),
                &mut Stub::new(Ok(vec![]))
            )
            .unwrap(),
            "move 1 1"
        );
        assert!(
            a.decide(
                &decision(Phase::Move, &none, &none, &active),
                &mut Stub::new(Ok(vec![]))
            )
            .is_err()
        );
        // epsilon 1 ppm leaves almost every request to the scorer, and the draw is taken before it
        let mut b = Actor::new(SCORING, 1, Some(7)).unwrap();
        let mut stub = Stub::new(Ok(vec![foe(1, &[]), foe(2, &[])]));
        stub.damage.insert("d:o0:0>f1:a".into(), hit(50, 100));
        assert_eq!(
            b.decide(&decision(Phase::Move, &choices, &none, &active), &mut stub)
                .unwrap(),
            "move 1 1"
        );
        assert_eq!(b.counts().epsilon_plays, 0);
    }
}
