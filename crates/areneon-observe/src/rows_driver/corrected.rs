//! The passes of `probe-damage/4` and `probe-damage-sheet/1`: `probe-damage/1`'s rows with each Pokemon as it is on the field now (the Rust
//! twin of `candidate-features-4.ts` and `candidate-features-sheet.ts`). The two differ in the source of the opposing sets alone.

use core::fmt::Write as _;

use areneon_observe_core::assumed::MonFacts;
use areneon_observe_core::held_facts::{HeldFact, HeldFacts};
use serde_json::{Map, Value, json};

use super::{
    Fighter, Foe, FoeFacts, OwnSlot, Pass, R, Reply, RowsEnv, RowsError, STATS, STATUS_REFUSED,
    Stop, array_of, assumed_hp, boosts_of, damage_query, fatal, field_of, object_of,
    parsed_candidates, query_of, text_of,
};
use crate::sheet_sets::SheetEntry;
use crate::shown_state::{NO_ABILITY, ability_to_declare, to_id, unpriced_state};

/// What the corrected sets read of the channel beside the reader's state.
#[derive(Clone, Copy)]
pub(super) struct Seen<'a> {
    /// What each opposing Pokemon holds and which ability is in force on it.
    pub held: &'a HeldFacts<'a>,
    /// The opponent's sheet; only `probe-damage-sheet/1` is given it.
    pub sheet: Option<&'a [SheetEntry]>,
}

/// The form that exists only in battle and is shown, or `None` (`battleForm`). The reader shows a lasting change in `species` and a passing
/// one in `temp_species`; a form of another species is a copy, and a Mega Evolution is declared by the query.
///
/// # Errors
/// A species the exported tables lack.
pub(crate) fn battle_form(env: &RowsEnv, mon: &Value) -> Result<Option<String>, RowsError> {
    if mon["mega"] == Value::Bool(true) {
        return Ok(None);
    }
    let base = |id: &str| {
        env.bases
            .get(id)
            .ok_or_else(|| RowsError::Data("a species is not in the exported table".to_owned()))
    };
    for id in [&mon["temp_species"], &mon["species"]] {
        let Some(id) = id.as_str().filter(|id| env.battle_forms.contains(*id)) else {
            continue;
        };
        // After a lasting change the reader's `base_species` is the form too, so the engine's base species of both are compared.
        if base(id)? == base(mon["base_species"].as_str().unwrap_or(""))? {
            return Ok(Some(id.to_owned()));
        }
    }
    Ok(None)
}

/// What a Pokemon's set gives it: the set's ability, or its Mega form's once it has Mega Evolved (`givenAbility`).
fn given_ability(env: &RowsEnv, mon: &Value, ability: &str) -> R<String> {
    if mon["mega"] != Value::Bool(true) {
        return Ok(to_id(ability));
    }
    let Some(species) = mon["species"].as_str() else {
        return Ok(to_id(ability));
    };
    match env.species.get(species) {
        Some((_, form)) => Ok(form.clone()),
        None => fatal("a Mega form is not in the exported table"),
    }
}

fn suppressed(mon: &Value) -> bool {
    mon["ability_suppressed"] == Value::Bool(true)
}

/// A Pokemon that Mega Evolves with this move: a gained ability gives way to its Mega form's own, a suppressed one stays suppressed.
pub(super) fn evolving(mut fighter: Fighter) -> Fighter {
    if !fighter.mega && fighter.ability.as_deref() != Some(NO_ABILITY) {
        fighter.ability = None;
    }
    fighter
}

/// What an opposing Pokemon holds and which ability is in force on it (`shownFoe`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ShownFoe<'a> {
    /// The ability in force; for a Mega Evolved Pokemon `None` is its form's.
    in_force: Option<&'a str>,
    /// Its own ability as far as it was revealed: a gained one is never taken for it.
    own: Option<&'a str>,
    /// What it holds and whether that is known; `None` while no line has named the Pokemon.
    item: Option<(Option<&'a str>, bool)>,
}

/// `mon` is an entry of the reader's opposing roster.
fn shown_foe<'a>(held: &'a HeldFacts<'_>, mon: &Value) -> ShownFoe<'a> {
    let Some(fact) = fact_of(held, mon) else {
        return ShownFoe::default();
    };
    let of_its_form = mon["mega"] == Value::Bool(true) && !fact.ability_borrowed;
    ShownFoe {
        in_force: fact.ability.filter(|_| !of_its_form),
        own: fact.own_ability,
        item: Some((fact.item, fact.item_known)),
    }
}

/// The facts of a roster entry (`factsOf`): a phantom's by its position, any other's by its name.
fn fact_of<'a>(held: &'a HeldFacts<'_>, mon: &Value) -> Option<HeldFact<'a>> {
    if mon["phantom"] != Value::Bool(true) {
        return held.named(mon["name"].as_str()?);
    }
    let letter = ["a", "b", "c"]
        .iter()
        .position(|letter| mon["active_slot"] == **letter)?;
    held.at(letter).filter(|fact| fact.phantom)
}

/// The facts the assumed set is built from, with the form, the item and the ability of now.
fn facts_now(
    env: &RowsEnv,
    facts: &MonFacts,
    mon: &Value,
    shown: ShownFoe<'_>,
) -> Result<MonFacts, RowsError> {
    let id = |text: &str| {
        let mut out = areneon_observe_core::reducer::text::Id::new();
        out.write_str(text)
            .map(|()| out)
            .map_err(|_| RowsError::Data("an id is too long".to_owned()))
    };
    let mut now = *facts;
    if let Some(form) = battle_form(env, mon)? {
        now.species = Some(id(&form)?);
    }
    if let Some((item, known)) = shown.item {
        now.item = item.map(id).transpose()?;
        now.item_known = known;
    }
    now.ability = shown.in_force.or(shown.own).map(id).transpose()?;
    Ok(now)
}

impl Pass<'_> {
    /// The features of the request under `set`: `requestRowsG` with the sides of the corrected sets.
    pub(super) fn features_now(
        &mut self,
        set: &str,
        hash: &str,
        candidates: &[String],
    ) -> R<Value> {
        self.foes = None;
        self.unpriced.clear();
        let slots = array_of(&self.body["active"], "active")?.len();
        // Neither depends on an answer of the probe, so the first pass makes them for all.
        let (own, parsed) = match self.settled.own.take() {
            Some(made) => made,
            None => (self.own_now(slots)?, parsed_candidates(candidates, slots)?),
        };
        let rows = self.damage_rows(&own, &parsed);
        self.settled.own = Some((own, parsed));
        let rows = rows?;
        self.state_rows = rows.len();
        Ok(json!({"feature_set": set, "feature_set_hash": hash, "rows": rows}))
    }

    /// The own actives as they are now (`ownNow`).
    fn own_now(&mut self, slots: usize) -> R<Vec<OwnSlot>> {
        let (env, state, body) = (self.env, self.state, self.body);
        let roster = &state["own"]["roster"];
        let active: Vec<&Value> = state["own"]["slots"]
            .as_object()
            .into_iter()
            .flat_map(Map::values)
            .filter_map(|index| roster.get(usize::try_from(index.as_u64()?).ok()?))
            .collect();
        let mut now = Vec::with_capacity(self.team.len());
        for set in self.team {
            let species = set["species"].as_str().unwrap_or("");
            let own_name = set["name"].as_str().unwrap_or("");
            let Some(base) = env.bases.get(&to_id(species)) else {
                return fatal("an own species is not in the exported table");
            };
            let mon = active.iter().find(|mon| {
                mon["name"].as_str().is_some_and(|name| {
                    name == own_name
                        || name == if own_name.is_empty() { species } else { "" }
                        || name == base
                })
            });
            let mut set = set.clone();
            if let Some(mon) = mon.filter(|mon| unpriced_state(mon).is_none())
                && let Some(form) = battle_form(env, mon).map_err(Stop::Fatal)?
            {
                let Some((name, _)) = env.species.get(&form) else {
                    return fatal("a battle form is not in the exported table");
                };
                set["species"] = json!(name);
            }
            now.push(set);
        }
        let mut out = Vec::with_capacity(slots);
        for index in 0..slots {
            let mut slot = self.own_slot(&now, index, false)?;
            let mon = active
                .iter()
                .find(|mon| mon["name"].as_str() == Some(slot.name.as_str()));
            if let Some(mon) = mon {
                slot.unpriced = unpriced_state(mon);
                if slot.unpriced.is_none() {
                    let requested =
                        object_of(&body["side"]["pokemon"][index], "an active Pokemon")?;
                    // The request states the ability our Pokemon has now.
                    let stated = text_of(
                        requested.get("ability").unwrap_or(&Value::Null),
                        "an ability",
                    )?;
                    let given = given_ability(env, mon, &slot.ability)?;
                    slot.fighter.ability =
                        ability_to_declare(&given, Some(stated), suppressed(mon));
                }
            }
            out.push(slot);
        }
        Ok(out)
    }

    /// The living opposing actives in the order of their positions, each with the set the source gives it, or marked with why it has none
    /// (`foesNowG`). Built once per pass.
    pub(super) fn foes_corrected(&mut self, seen: Seen<'_>) -> R<()> {
        let (env, state) = (self.env, self.state);
        let roster = &state["opponent"]["roster"];
        let slots: Vec<(char, Option<&Value>)> = state["opponent"]["slots"]
            .as_object()
            .into_iter()
            .flatten()
            .filter_map(|(letter, index)| {
                let mon = index
                    .as_u64()
                    .and_then(|index| roster.get(usize::try_from(index).ok()?));
                Some((letter.chars().next()?, mon))
            })
            .collect();
        // The source is asked about the Pokemon that can have a number, as they are now.
        let mut priced = Vec::new();
        for (letter, facts) in self.actives {
            let Some((_, Some(mon))) = slots.iter().find(|(at, _)| at == letter) else {
                return fatal("an opposing active is not in the state");
            };
            if unpriced_state(mon).is_none() {
                let shown = shown_foe(seen.held, mon);
                priced.push((
                    *letter,
                    facts_now(env, facts, mon, shown).map_err(Stop::Fatal)?,
                ));
            }
        }
        let sets = self.sets_of_foes(&priced, seen.sheet)?;
        let mut out = Vec::new();
        let mut deferred = false;
        for (position, (letter, mon)) in slots.iter().enumerate() {
            let Some(mon) = mon.filter(|mon| mon["fainted"] != Value::Bool(true)) else {
                continue;
            };
            let loc = i64::try_from(position + 1).unwrap_or(i64::MAX);
            let mut unpriced = unpriced_state(mon);
            let mut facts = None;
            if unpriced.is_none() {
                let Some(entry) = sets.iter().find(|entry| entry.slot == *letter) else {
                    return fatal("an opposing active has no set entry");
                };
                unpriced = entry.unpriced;
                facts = entry.set.as_ref();
                if facts.is_none() && unpriced.is_none() {
                    // No legal set can be what the player sees: this Pokemon has no number (`assumedFoesG`).
                    unpriced = Some(crate::shown_state::Unpriced::NoLegalSet);
                }
            }
            if let (None, Some(set)) = (unpriced, facts) {
                match self.priced_foe(mon, set, shown_foe(seen.held, mon).in_force, loc) {
                    Err(Stop::Pending) => deferred = true,
                    Err(other) => return Err(other),
                    Ok(foe) => out.extend(foe),
                }
            } else if mon["hp_num"].as_i64().is_some_and(|hp| hp > 0) {
                out.push(Foe {
                    moves: Vec::new(),
                    fighter: Fighter::default(),
                    loc,
                    unpriced,
                });
            }
        }
        if deferred {
            return Err(Stop::Pending);
        }
        self.foes = Some(out);
        Ok(())
    }

    /// One opposing active with its set; `None` when it is no target (no shown hit points).
    fn priced_foe(
        &mut self,
        mon: &Value,
        set: &FoeFacts,
        in_force: Option<&str>,
        loc: i64,
    ) -> R<Option<Foe>> {
        let given = given_ability(self.env, mon, &set.ability)?;
        let ability = ability_to_declare(&given, in_force, suppressed(mon));
        // With another ability in force the set's own blocks nothing; the probe judges the declared one.
        if set.status_unchecked && ability.is_none() && self.status_blocked(mon, set)? {
            let shown_hp = mon["hp_num"].as_i64().is_some_and(|hp| hp > 0);
            return Ok(shown_hp.then(|| Foe {
                moves: Vec::new(),
                fighter: Fighter::default(),
                loc,
                unpriced: Some(crate::shown_state::Unpriced::StatusBlocked),
            }));
        }
        let Some(percent) = set.shown_hp_percent.filter(|p| *p != 0) else {
            return Ok(None);
        };
        let max = self.max_hp(&set.paste)?;
        let hp = assumed_hp(percent, max, &self.env.hp_rounding)?;
        Ok(Some(Foe {
            moves: Vec::new(),
            fighter: Fighter {
                paste: set.paste.clone(),
                hp: (hp != max).then_some(hp),
                status: mon["status"].as_str().map(str::to_owned),
                boosts: boosts_of(mon),
                mega: set.mega,
                ability,
            },
            loc,
            unpriced: None,
        }))
    }

    /// Whether the engine refuses the shown status on this set, as its ability blocks it (`statusBlockedG`). Any other refusal is not
    /// about the ability.
    fn status_blocked(&mut self, mon: &Value, set: &FoeFacts) -> R<bool> {
        let Some(status) = mon["status"].as_str() else {
            return Ok(false);
        };
        let mut boosts = Map::new();
        for (key, n) in STATS.iter().zip(boosts_of(mon)) {
            boosts.insert((*key).to_owned(), json!(n));
        }
        let combatant = |status: Value| json!({"set": set.paste, "boosts": boosts, "status": status, "hp": null, "mega": set.mega});
        let first = set.moves.first().map_or("", String::as_str);
        let body = damage_query(
            &combatant(Value::Null),
            &combatant(json!(status)),
            first,
            &field_of(self.env, self.state, false),
            true,
        );
        let query = query_of(self.env, body).map_err(Stop::Fatal)?;
        match self.memo.get(&query.hash) {
            None => {
                if !self.pending.iter().any(|q| q.hash == query.hash) {
                    self.pending.push(query);
                }
                Err(Stop::Pending)
            }
            Some(Reply::Refused { message }) => Ok(message.starts_with(STATUS_REFUSED)),
            Some(Reply::Result(_)) => Ok(false),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env() -> RowsEnv {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        RowsEnv::load(&root).unwrap()
    }

    #[test]
    fn a_form_that_exists_only_in_battle_is_the_pokemons_own_in_whichever_field_it_shows() {
        let env = env();
        let form = |base: &str, species: &str, temp: Value, mega: bool| {
            battle_form(
                &env,
                &json!({"base_species": base, "species": species, "temp_species": temp, "mega": mega}),
            )
        };
        let blade = || json!("aegislashblade");
        let shown = |id: &str| Ok(Some(id.to_owned()));
        assert_eq!(
            form("aegislash", "aegislash", blade(), false),
            shown("aegislashblade")
        );
        assert_eq!(
            form("palafinhero", "palafinhero", Value::Null, false),
            shown("palafinhero")
        );
        assert_eq!(form("aegislash", "aegislash", Value::Null, false), Ok(None));
        assert_eq!(form("garchomp", "garchomp", blade(), false), Ok(None));
        assert_eq!(form("aegislash", "aegislash", blade(), true), Ok(None));
        assert_eq!(
            form("charizard", "charizardmegax", Value::Null, false),
            Ok(None),
            "a Mega form is none of them"
        );
        assert!(form("nosuch", "nosuch", blade(), false).is_err());
    }

    #[test]
    fn a_mega_form_gives_its_own_ability() {
        let env = env();
        let given = |mon: Value| given_ability(&env, &mon, "Blaze").ok();
        let of = |id: &str| Some(id.to_owned());
        assert_eq!(
            given(json!({"mega": false, "species": "charizard"})),
            of("blaze")
        );
        assert_eq!(
            given(json!({"mega": true, "species": "charizardmegax"})),
            of("toughclaws")
        );
        assert_eq!(given(json!({"mega": true, "species": null})), of("blaze"));
        assert_eq!(given(json!({"mega": true, "species": "nosuch"})), None);
    }

    #[test]
    fn a_gained_ability_gives_way_to_the_mega_form_in_the_row_that_evolves() {
        let fighter = |mega, ability: &str| Fighter {
            mega,
            ability: Some(ability.to_owned()),
            ..Fighter::default()
        };
        assert_eq!(evolving(fighter(false, "levitate")).ability, None);
        assert_eq!(
            evolving(fighter(false, NO_ABILITY)).ability.as_deref(),
            Some(NO_ABILITY)
        );
        assert_eq!(
            evolving(fighter(true, "levitate")).ability.as_deref(),
            Some("levitate")
        );
    }
    #[test]
    fn an_opposing_pokemon_is_shown_with_what_it_holds_and_the_ability_in_force() {
        let fed = |lines: &[&str]| {
            let mut held = HeldFacts::new("p1", &[("miloticmega", "multiscale")]).unwrap();
            for line in lines {
                held.feed(line).unwrap();
            }
            held
        };
        let enters = "|switch|p2a: Milotic|Milotic, L50, F|100/100";
        let milotic = json!({"name": "Milotic", "mega": false, "active_slot": "a"});
        let own = "|-ability|p2a: Milotic|Competitive|boost";
        let gained = "|-ability|p2a: Milotic|Levitate|[from] ability: Trace|[of] p1a: Rotom";
        let held = fed(&[enters, own, "|-item|p2a: Milotic|Leftovers"]);
        let shown = shown_foe(&held, &milotic);
        assert_eq!(
            (shown.in_force, shown.own),
            (Some("competitive"), Some("competitive"))
        );
        assert_eq!(shown.item, Some((Some("leftovers"), true)));
        let held = fed(&[enters, own, gained, "|-enditem|p2a: Milotic|Sitrus Berry"]);
        let shown = shown_foe(&held, &milotic);
        assert_eq!(
            (shown.in_force, shown.own),
            (Some("levitate"), Some("competitive"))
        );
        assert_eq!(shown.item, Some((None, true)));
        // Its Mega form's ability is the query's to give, an ability it was handed over since is not.
        let mega = json!({"name": "Milotic", "mega": true, "active_slot": "a"});
        let evolves = [
            enters,
            "|detailschange|p2a: Milotic|Milotic-Mega, L50, F",
            "|-mega|p2a: Milotic|Milotic|Miloticite",
        ];
        assert_eq!(shown_foe(&fed(&evolves), &mega).in_force, None);
        let held = fed(&[&evolves[..], &[gained]].concat());
        assert_eq!(shown_foe(&held, &mega).in_force, Some("levitate"));
        // A second entry under a name on the field is found by its position, and nobody by a name no line has said.
        let held = fed(&[enters, "|switch|p2b: Milotic|Milotic, L50, F|80/100", own]);
        let phantom = json!({"name": "Milotic", "phantom": true, "active_slot": "b"});
        assert!(fact_of(&held, &phantom).is_some_and(|fact| fact.phantom));
        let left = json!({"name": "Milotic", "phantom": true, "active_slot": null});
        assert_eq!(shown_foe(&held, &left), ShownFoe::default());
        assert_eq!(
            shown_foe(&held, &json!({"name": "Rotom"})),
            ShownFoe::default()
        );
    }

    #[test]
    fn a_pokemon_no_line_has_named_keeps_the_readers_item() {
        let env = env();
        let id = |text: &str| {
            let mut out = areneon_observe_core::reducer::text::Id::new();
            out.write_str(text).unwrap();
            out
        };
        let facts = MonFacts {
            item: Some(id("leftovers")),
            item_known: true,
            ability: Some(id("levitate")),
            ..MonFacts::default()
        };
        let mon = json!({"species": "milotic", "base_species": "milotic"});
        let now = facts_now(&env, &facts, &mon, ShownFoe::default()).unwrap();
        assert_eq!((now.item, now.item_known), (facts.item, true));
        assert_eq!(now.ability, None);
        let lost = ShownFoe {
            item: Some((None, true)),
            ..ShownFoe::default()
        };
        assert_eq!(facts_now(&env, &facts, &mon, lost).unwrap().item, None);
    }
}
