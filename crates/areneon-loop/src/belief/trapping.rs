//! The trapping evidence of the player's own move request (`trapping.ts` and `trapEvidence` of `evidence.ts`).
//!
//! The own move request carries `trapped` and `maybeTrapped` for its active Pokemon; both are the player's own information and
//! evidence about the opponent's abilities. The engine raises the flags, so the belief asks the engine: [`TrapCheck`] is what
//! the belief reads (per informative own active the level the request showed, and the level a candidate foe would show), and
//! [`TrapProbe`] is what an engine implements (the scenario battle of the pinned engine, or of Ninjask). Nothing is decided here
//! by a written ability, move or item: only the logic that joins the engine's verdicts with the observed flags.
//!
//! Two constraints follow, both sound while the own active has no cause of its own that the check does not model:
//!
//! * **Upper bound.** Every foe shows at most what was observed, so an ability whose level exceeds the observed one is excluded.
//! * **Lower bound.** Where the observed level is above 0 some foe shows exactly that. If exactly one active foe could show it,
//!   that foe must; with two or more candidates the disjunction would couple the slots and is left out, and with none the flag
//!   has another cause. The bound is also left out when an active foe is not eligible (its ability is known to have changed or
//!   be suppressed, or a disguise mixture is in play).
//!
//! The check declines (no information) exactly where the TypeScript check does: see [`TrapInput`].

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::slot::BeliefError;
use super::vocab::RosterEntry;

/// What an own active shows of the trapping flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TrapLevel {
    /// Nothing.
    No = 0,
    /// `maybeTrapped`.
    Maybe = 1,
    /// `trapped: true`.
    Trapped = 2,
}

/// A candidate opponent active as the engine sees it: the forme it is shown as, an ability, the item the forme requires.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TrapCandidate {
    pub species: String,
    pub ability: String,
    pub item: Option<String>,
}

impl TrapCandidate {
    /// The engine entities the candidate's scenario touches: the species, the ability and the item, as `kind:id`.
    #[must_use]
    pub fn entities(&self) -> BTreeSet<String> {
        let mut found = BTreeSet::new();
        found.insert(format!("species:{}", self.species));
        found.insert(format!("ability:{}", self.ability));
        if let Some(item) = &self.item {
            found.insert(format!("item:{item}"));
        }
        found
    }
}

/// What the belief reads of an own request's trapping flags.
pub trait TrapCheck {
    /// Per informative own active, the level the request showed. Never empty.
    fn observed(&self) -> &[TrapLevel];
    /// Per informative own active, the level it would show with this candidate as both foes. A candidate the engine cannot
    /// judge shows what was observed: it constrains nothing.
    fn shows(&self, candidate: &TrapCandidate) -> Vec<TrapLevel>;
}

/// One own Pokemon of the request's side, in the request's order, as the scenario builds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnMon {
    /// The own team's set that the request's Pokemon matches (the set JSON as brought).
    pub set: serde_json::Value,
    /// The gender the request's details show (`M` or `F`), if any.
    pub gender: Option<String>,
    /// The item id the request shows now (empty: none).
    pub item: String,
    /// The ability id the request shows now.
    pub ability: String,
    /// The species id the request's details show (a Mega forme once it has evolved).
    pub species: String,
    /// The request's condition is `0 fnt`.
    pub fainted: bool,
}

/// The own side of a move request as the trapping scenario needs it: built by `SeatRows::trap_input`, which holds the check's
/// decline rules (it gives `None` for a non-move request, a field condition in play, an own team that cannot be matched, or no
/// informative own active). An own active is informative when the request says no `trapped: true` and the reader shows it with
/// no volatile and not fainted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrapInput {
    /// The own seat: 0 for `p1`, 1 for `p2`.
    pub seat: usize,
    /// The request's `side.pokemon`, in order.
    pub own: Vec<OwnMon>,
    /// The request positions of the informative own actives.
    pub indices: Vec<usize>,
    /// The level each informative own active showed, in the order of `indices`.
    pub observed: Vec<TrapLevel>,
}

impl TrapInput {
    /// The engine entities the own side of the scenario touches (`species:`, `item:` and `ability:` ids): what a routing rule
    /// reads to decide whether the check may be answered natively.
    #[must_use]
    pub fn entities(&self) -> BTreeSet<String> {
        let mut found = BTreeSet::new();
        for mon in &self.own {
            found.insert(format!("species:{}", mon.species));
            found.insert(format!("ability:{}", mon.ability));
            if !mon.item.is_empty() {
                found.insert(format!("item:{}", mon.item));
            }
        }
        found
    }
}

/// An engine's answer to the trapping question.
pub trait TrapProbe {
    /// The levels the informative own actives of `input` show with `candidate` as both foes, or `None` when the scenario cannot
    /// say (it cannot be built, or a switch-in effect changed an ability or item that the request or the candidate declares).
    fn shows(&self, input: &TrapInput, candidate: &TrapCandidate) -> Option<Vec<TrapLevel>>;

    /// Whether the probe cannot model `input`'s own side at all, where the TypeScript check can (the engine it asks has no way to
    /// build the state): every answer it gives for this input may then differ from the check's, so a block computed over it must
    /// not be served. A `None` from [`TrapProbe::shows`] is not this: the check declines the same scenarios (it cannot be built,
    /// the game ended, a switch-in effect changed an ability or item), and the candidate then shows what was observed in both.
    fn unmodelled(&self, _input: &TrapInput) -> bool {
        false
    }
}

/// A [`TrapCheck`] over a probe: the answers are memoised per candidate. A candidate the probe cannot judge shows what was
/// observed, as the TypeScript check's does. An own side the probe cannot model at all ([`TrapProbe::unmodelled`]) is recorded
/// ([`ProbedCheck::declined`]): the caller must not serve a block computed over it, since that can differ from the TypeScript
/// block.
pub struct ProbedCheck<'a> {
    input: &'a TrapInput,
    probe: &'a dyn TrapProbe,
    memo: RefCell<HashMap<TrapCandidate, Vec<TrapLevel>>>,
    declined: Cell<bool>,
    told: Cell<bool>,
}

impl<'a> ProbedCheck<'a> {
    #[must_use]
    pub fn new(input: &'a TrapInput, probe: &'a dyn TrapProbe) -> Self {
        Self {
            input,
            probe,
            memo: RefCell::new(HashMap::new()),
            declined: Cell::new(probe.unmodelled(input)),
            told: Cell::new(false),
        }
    }

    /// The probe cannot model the own side of the request.
    #[must_use]
    pub fn declined(&self) -> bool {
        self.declined.get()
    }

    /// Some candidate showed an own active at a level above none. Until one does, the answers exclude nothing: no level is above an
    /// observed one, and none is one that was observed.
    #[must_use]
    pub fn told(&self) -> bool {
        self.told.get()
    }
}

impl TrapCheck for ProbedCheck<'_> {
    fn observed(&self) -> &[TrapLevel] {
        &self.input.observed
    }

    fn shows(&self, candidate: &TrapCandidate) -> Vec<TrapLevel> {
        if let Some(hit) = self.memo.borrow().get(candidate) {
            return hit.clone();
        }
        let found = self
            .probe
            .shows(self.input, candidate)
            .unwrap_or_else(|| self.input.observed.clone());
        if found.iter().any(|level| *level != TrapLevel::No) {
            self.told.set(true);
        }
        self.memo
            .borrow_mut()
            .insert(candidate.clone(), found.clone());
        found
    }
}

/// What the belief reads of one opponent Pokemon for the trapping constraint (`PublicMon`'s fields `trapEvidence` reads).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrapMon {
    /// In play and living: a foe of the own actives in the engine's trap loop.
    pub active: bool,
    /// The species it is shown as, a temporary forme included (the engine reads the current species' ability list).
    pub species: Option<String>,
    /// Its ability is its own and unchanged: not received, suppressed or Transformed.
    pub own_ability: bool,
}

/// One opponent slot as the constraint reads it (`TrapSlot`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrapSlot {
    pub index: usize,
    pub active: bool,
    pub species: Option<String>,
    /// Its ability is its own and unchanged and no disguise mixture is in play.
    pub eligible: bool,
    /// The abilities the vocabulary lists for the species it is shown as; `None` when the species is not in the roster.
    pub abilities: Option<Vec<String>>,
    /// The item its shown forme requires (a Mega forme's stone), else `None`.
    pub item: Option<String>,
}

/// `trapEvidence`: what the trapping constraint reads of one opponent Pokemon. `roster` gives the vocabulary's entry of a species.
#[must_use]
pub fn trap_slot<'r>(
    index: usize,
    mon: &TrapMon,
    roster: impl Fn(&str) -> Option<&'r RosterEntry>,
    undisguised: bool,
) -> TrapSlot {
    let entry = mon.species.as_deref().and_then(roster);
    TrapSlot {
        index,
        active: mon.active,
        species: mon.species.clone(),
        eligible: undisguised && mon.own_ability,
        abilities: entry.map(|e| e.abilities.clone()),
        item: entry.and_then(|e| e.required_item.clone()),
    }
}

/// A slot's listed abilities, each with the levels it shows.
type Shown = Vec<(String, Vec<TrapLevel>)>;

/// Abilities to give weight 0 per roster position.
pub type TrapExclusions = BTreeMap<usize, BTreeSet<String>>;

/// `trapExclusions`: the abilities the observed flags exclude, per slot.
///
/// # Errors
/// The check answered with another shape than its observation (a defect of the run).
pub fn trap_exclusions(
    check: &dyn TrapCheck,
    slots: &[TrapSlot],
) -> Result<TrapExclusions, BeliefError> {
    let mut excluded: TrapExclusions = BTreeMap::new();
    let observed = check.observed();
    if observed.is_empty() {
        return Ok(excluded);
    }

    // Per eligible active slot, in slot order, each listed ability with the levels it shows.
    let mut levels: Vec<(usize, Shown)> = Vec::new();
    for slot in slots {
        let (true, true, Some(species), Some(abilities)) =
            (slot.active, slot.eligible, &slot.species, &slot.abilities)
        else {
            continue;
        };
        let mut per = Vec::with_capacity(abilities.len());
        for ability in abilities {
            let shown = check.shows(&TrapCandidate {
                species: species.clone(),
                ability: ability.clone(),
                item: slot.item.clone(),
            });
            if shown.len() != observed.len() {
                return Err(BeliefError::TrapCheckShape);
            }
            per.push((ability.clone(), shown));
        }
        levels.push((slot.index, per));
    }

    for (index, per) in &levels {
        for (ability, shown) in per {
            if shown.iter().zip(observed).any(|(s, o)| s > o) {
                excluded.entry(*index).or_default().insert(ability.clone());
            }
        }
    }
    if levels.is_empty() {
        return Ok(excluded);
    }

    // The lower bound needs every active foe's contribution to be known.
    let known = slots.iter().all(|slot| {
        !slot.active || (slot.eligible && slot.species.is_some() && slot.abilities.is_some())
    });
    if known {
        for (k, wanted) in observed.iter().enumerate() {
            if *wanted == TrapLevel::No {
                continue;
            }
            let capable: Vec<&(usize, Shown)> = levels
                .iter()
                .filter(|(index, per)| {
                    per.iter().any(|(ability, shown)| {
                        shown[k] == *wanted
                            && !excluded.get(index).is_some_and(|set| set.contains(ability))
                    })
                })
                .collect();
            let [(index, per)] = capable.as_slice() else {
                continue;
            };
            for (ability, shown) in per {
                if shown[k] != *wanted {
                    excluded.entry(*index).or_default().insert(ability.clone());
                }
            }
        }
    }
    Ok(excluded)
}

#[cfg(test)]
mod tests {
    use super::*;

    use TrapLevel::{Maybe, No, Trapped};

    /// A check from a function of the candidate.
    struct Table {
        observed: Vec<TrapLevel>,
        answer: fn(&TrapCandidate) -> Vec<TrapLevel>,
    }

    impl TrapCheck for Table {
        fn observed(&self) -> &[TrapLevel] {
            &self.observed
        }
        fn shows(&self, candidate: &TrapCandidate) -> Vec<TrapLevel> {
            (self.answer)(candidate)
        }
    }

    fn slot(index: usize, species: &str, abilities: &[&str]) -> TrapSlot {
        TrapSlot {
            index,
            active: true,
            species: Some(species.to_owned()),
            eligible: true,
            abilities: Some(abilities.iter().map(|a| (*a).to_owned()).collect()),
            item: None,
        }
    }

    fn set(of: &[&str]) -> BTreeSet<String> {
        of.iter().map(|a| (*a).to_owned()).collect()
    }

    /// `tag` traps hidden (level 2 on an earlier active); `mark` only marks.
    fn by_name(c: &TrapCandidate) -> Vec<TrapLevel> {
        vec![match c.ability.as_str() {
            "tag" => Trapped,
            "mark" => Maybe,
            _ => No,
        }]
    }

    #[test]
    fn nothing_observed_constrains_nothing() {
        let check = Table {
            observed: vec![],
            answer: by_name,
        };
        assert!(
            trap_exclusions(&check, &[slot(0, "a", &["tag"])])
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn the_upper_bound_excludes_an_ability_that_shows_more_than_was_observed() {
        let check = Table {
            observed: vec![No],
            answer: by_name,
        };
        let slots = [
            slot(0, "a", &["tag", "mark", "plain"]),
            slot(1, "b", &["plain"]),
        ];
        let found = trap_exclusions(&check, &slots).unwrap();
        assert_eq!(found.get(&0), Some(&set(&["mark", "tag"])));
        assert_eq!(found.get(&1), None);
    }

    #[test]
    fn a_foe_out_of_play_or_unlisted_or_ineligible_is_not_asked() {
        let check = Table {
            observed: vec![No],
            answer: by_name,
        };
        let mut benched = slot(0, "a", &["tag"]);
        benched.active = false;
        let mut changed = slot(1, "b", &["tag"]);
        changed.eligible = false;
        let mut unlisted = slot(2, "c", &["tag"]);
        unlisted.abilities = None;
        let mut hidden = slot(3, "d", &["tag"]);
        hidden.species = None;
        let found = trap_exclusions(&check, &[benched, changed, unlisted, hidden]).unwrap();
        assert!(found.is_empty());
    }

    #[test]
    fn the_lower_bound_fixes_the_one_foe_that_could_show_the_flag() {
        let check = Table {
            observed: vec![Maybe],
            answer: by_name,
        };
        // Only slot 0 has an ability that shows `Maybe`; slot 1 cannot, so slot 0 must hold it.
        let slots = [slot(0, "a", &["mark", "plain"]), slot(1, "b", &["plain"])];
        let found = trap_exclusions(&check, &slots).unwrap();
        assert_eq!(found.get(&0), Some(&set(&["plain"])));
        assert_eq!(found.get(&1), None);
    }

    #[test]
    fn two_candidates_for_the_flag_leave_the_belief_wider() {
        let check = Table {
            observed: vec![Maybe],
            answer: by_name,
        };
        let slots = [
            slot(0, "a", &["mark", "plain"]),
            slot(1, "b", &["mark", "plain"]),
        ];
        assert!(trap_exclusions(&check, &slots).unwrap().is_empty());
    }

    #[test]
    fn no_candidate_for_the_flag_means_another_cause() {
        let check = Table {
            observed: vec![Maybe],
            answer: by_name,
        };
        assert!(
            trap_exclusions(&check, &[slot(0, "a", &["plain"])])
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn the_lower_bound_waits_for_every_active_foe_to_be_known() {
        let check = Table {
            observed: vec![Maybe],
            answer: by_name,
        };
        let mut changed = slot(1, "b", &["plain"]);
        changed.eligible = false;
        let found = trap_exclusions(&check, &[slot(0, "a", &["mark", "plain"]), changed]).unwrap();
        assert!(found.is_empty());
        // A benched foe does not count against it.
        let mut benched = slot(1, "b", &["plain"]);
        benched.active = false;
        benched.eligible = false;
        let found = trap_exclusions(&check, &[slot(0, "a", &["mark", "plain"]), benched]).unwrap();
        assert_eq!(found.get(&0), Some(&set(&["plain"])));
    }

    #[test]
    fn a_flag_an_excluded_ability_would_show_does_not_count_as_a_candidate() {
        // Two actives, observed at levels 0 and 1.
        fn two(c: &TrapCandidate) -> Vec<TrapLevel> {
            match c.ability.as_str() {
                "tag" => vec![Trapped, Maybe],
                "mark" => vec![No, Maybe],
                _ => vec![No, No],
            }
        }
        let check = Table {
            observed: vec![No, Maybe],
            answer: two,
        };
        // `tag` shows Trapped on the first active, more than observed: excluded. `mark` is then the one that shows Maybe on the second.
        let found = trap_exclusions(&check, &[slot(0, "a", &["tag", "mark", "plain"])]).unwrap();
        assert_eq!(found.get(&0), Some(&set(&["tag", "plain"])));
    }

    #[test]
    fn an_answer_of_another_shape_than_the_observation_is_a_defect() {
        let check = Table {
            observed: vec![No, No],
            answer: by_name,
        };
        assert_eq!(
            trap_exclusions(&check, &[slot(0, "a", &["plain"])]).unwrap_err(),
            BeliefError::TrapCheckShape
        );
    }

    #[test]
    fn the_evidence_of_a_mon_reads_the_roster() {
        let entry = RosterEntry {
            id: "mega".to_owned(),
            abilities: vec!["x".to_owned()],
            moves: vec![],
            required_item: Some("stone".to_owned()),
        };
        let roster = |id: &str| (id == "mega").then_some(&entry);
        let mon = |species: Option<&str>, own_ability: bool| TrapMon {
            active: true,
            species: species.map(str::to_owned),
            own_ability,
        };
        let listed = trap_slot(2, &mon(Some("mega"), true), roster, true);
        assert_eq!(listed.index, 2);
        assert!(listed.eligible);
        assert_eq!(listed.abilities, Some(vec!["x".to_owned()]));
        assert_eq!(listed.item.as_deref(), Some("stone"));
        // A disguise mixture, a changed ability: not eligible. An unlisted or hidden species: no list.
        assert!(!trap_slot(0, &mon(Some("mega"), true), roster, false).eligible);
        assert!(!trap_slot(0, &mon(Some("mega"), false), roster, true).eligible);
        assert_eq!(
            trap_slot(0, &mon(Some("zzz"), true), roster, true).abilities,
            None
        );
        assert_eq!(trap_slot(0, &mon(None, true), roster, true).abilities, None);
    }

    struct Counting {
        calls: RefCell<u32>,
        answer: Option<Vec<TrapLevel>>,
    }

    impl TrapProbe for Counting {
        fn shows(&self, _: &TrapInput, _: &TrapCandidate) -> Option<Vec<TrapLevel>> {
            *self.calls.borrow_mut() += 1;
            self.answer.clone()
        }
    }

    struct Unmodelled;

    impl TrapProbe for Unmodelled {
        fn shows(&self, _: &TrapInput, _: &TrapCandidate) -> Option<Vec<TrapLevel>> {
            None
        }

        fn unmodelled(&self, _: &TrapInput) -> bool {
            true
        }
    }

    #[test]
    fn a_probed_check_memoises_and_a_candidate_it_cannot_judge_shows_what_was_observed() {
        let input = TrapInput {
            seat: 0,
            own: vec![OwnMon {
                set: serde_json::Value::Null,
                gender: None,
                item: "leftovers".to_owned(),
                ability: "pressure".to_owned(),
                species: "alpha".to_owned(),
                fainted: false,
            }],
            indices: vec![0],
            observed: vec![Maybe],
        };
        let candidate = TrapCandidate {
            species: "a".to_owned(),
            ability: "b".to_owned(),
            item: Some("c".to_owned()),
        };
        let judged = Counting {
            calls: RefCell::new(0),
            answer: Some(vec![Trapped]),
        };
        let check = ProbedCheck::new(&input, &judged);
        assert_eq!(check.observed(), [Maybe]);
        assert_eq!(check.shows(&candidate), [Trapped]);
        assert_eq!(check.shows(&candidate), [Trapped]);
        assert_eq!(*judged.calls.borrow(), 1);
        let unsure = Counting {
            calls: RefCell::new(0),
            answer: None,
        };
        let declining = ProbedCheck::new(&input, &unsure);
        assert_eq!(declining.shows(&candidate), [Maybe]);
        // a candidate the scenario cannot judge is not an own side the probe cannot model: the TypeScript check shows the same
        assert!(!declining.declined());
        assert!(!check.declined());
        // both told something: a level above none, observed or found
        assert!(check.told() && declining.told());
        let quiet = Counting {
            calls: RefCell::new(0),
            answer: Some(vec![No]),
        };
        let silent = ProbedCheck::new(&input, &quiet);
        assert_eq!(silent.shows(&candidate), [No]);
        assert!(!silent.told());
        assert!(ProbedCheck::new(&input, &Unmodelled).declined());
    }

    #[test]
    fn the_entities_a_scenario_touches_are_named_by_kind() {
        let mon = |species: &str, item: &str| OwnMon {
            set: serde_json::Value::Null,
            gender: None,
            item: item.to_owned(),
            ability: "pressure".to_owned(),
            species: species.to_owned(),
            fainted: false,
        };
        let input = TrapInput {
            seat: 1,
            own: vec![mon("alpha", "leftovers"), mon("beta", "")],
            indices: vec![],
            observed: vec![],
        };
        assert_eq!(
            input.entities(),
            set(&[
                "species:alpha",
                "species:beta",
                "ability:pressure",
                "item:leftovers"
            ])
        );
        let candidate = TrapCandidate {
            species: "a".to_owned(),
            ability: "b".to_owned(),
            item: None,
        };
        assert_eq!(candidate.entities(), set(&["species:a", "ability:b"]));
        let with = TrapCandidate {
            item: Some("c".to_owned()),
            ..candidate
        };
        assert!(with.entities().contains("item:c"));
    }
}
