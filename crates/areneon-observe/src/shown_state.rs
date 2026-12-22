//! What a Pokemon on the field is now, where that differs from its set, on either side: the Rust twin of `shown-state.ts`, which
//! `probe-damage/4` and `probe-damage-sheet/1` read. Everything here comes from the player's own channel and the reader's state of it. No
//! form, move or ability is named: which forms exist only in battle is the engine's word (`form-table.json`, read by `rows_driver`).

// `Value["key"]` of serde_json never panics (a missing key is `Null`), which is what the indexing lint cannot see.
#![allow(clippy::indexing_slicing)]

use std::collections::BTreeMap;

use serde_json::Value;

/// What the probe is asked to put in the place of a suppressed ability.
pub const NO_ABILITY: &str = "noability";

/// Why a Pokemon has no number: its own state, or a sheet that gives no set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Unpriced {
    Transformed,
    ChangedTypes,
    NoSheetEntry,
    NoLegalSet,
    StatusBlocked,
}

impl Unpriced {
    /// The name a run counts the cause under.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Unpriced::Transformed => "transformed",
            Unpriced::ChangedTypes => "changed_types",
            Unpriced::NoSheetEntry => "no_sheet_entry",
            Unpriced::NoLegalSet => "no_legal_set",
            Unpriced::StatusBlocked => "status_blocked",
        }
    }
}

/// The id the engine gives a name (`toID`): lowercase letters and digits.
#[must_use]
pub fn to_id(name: &str) -> String {
    name.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// A Pokemon that is transformed, or whose types were changed or added to.
#[must_use]
pub fn unpriced_state(mon: &Value) -> Option<Unpriced> {
    let has = |id: &str| {
        mon["volatiles"]
            .as_array()
            .is_some_and(|list| list.iter().any(|v| v == id))
    };
    if has("transform") {
        return Some(Unpriced::Transformed);
    }
    (has("typechange") || has("typeadd")).then_some(Unpriced::ChangedTypes)
}

/// What a query declares for a Pokemon whose set gives `given` and for which the player sees `shown` (`None`: nothing says).
#[must_use]
pub fn ability_to_declare(given: &str, shown: Option<&str>, suppressed: bool) -> Option<String> {
    if suppressed {
        return Some(NO_ABILITY.to_owned());
    }
    shown.filter(|ability| *ability != given).map(str::to_owned)
}

/// A Pokemon that got an ability.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Got<'l> {
    pub who: &'l str,
    /// `None`: the line does not say which.
    pub ability: Option<String>,
    /// The one it had before, where the line says it.
    pub replaced: Option<String>,
}

/// What one line says of abilities.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AbilityLine<'l> {
    Nothing,
    /// This one is in force.
    Shown {
        who: &'l str,
        ability: String,
    },
    Got(Vec<Got<'l>>),
}

/// Lines whose `[of]` may be the other Pokemon and not the ability's holder: an item that moved, a healing, a gained ability.
const HOLDER_UNCLEAR: [&str; 4] = ["-item", "-enditem", "-heal", "-ability"];
const ABILITY: &str = "ability: ";

fn named(text: &str) -> Option<String> {
    Some(to_id(text)).filter(|id| !id.is_empty())
}

/// The protocol's general forms, as `abilityLine` of the reference reads them.
#[must_use]
pub fn ability_line(line: &str) -> AbilityLine<'_> {
    if !line.contains("bility") && !line.contains("Skill Swap") {
        return AbilityLine::Nothing;
    }
    let mut parts = line.split('|').skip(1);
    let (kind, who) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    let fields: Vec<&str> = parts.collect();
    let what = fields.first().copied().unwrap_or("");
    let rest = fields.get(1..).unwrap_or(&[]);
    let tag = |name: &str| fields.iter().find_map(|part| part.strip_prefix(name));
    let (of, from) = (tag("[of] "), tag("[from] "));
    if kind == "-ability" {
        if from.is_none() && of.is_none() {
            return AbilityLine::Shown {
                who,
                ability: to_id(what),
            };
        }
        return AbilityLine::Got(vec![Got {
            who,
            ability: Some(to_id(what)),
            replaced: rest
                .first()
                .filter(|part| !part.starts_with('['))
                .map(|part| to_id(part)),
        }]);
    }
    if kind == "-activate" {
        if let Some(old) = tag("[ability] ") {
            return AbilityLine::Got(vec![Got {
                who: rest.first().copied().unwrap_or(""),
                ability: Some(to_id(what.get(ABILITY.len()..).unwrap_or(""))),
                replaced: Some(to_id(old)),
            }]);
        }
        if let (true, Some(other)) = (to_id(what).ends_with("skillswap"), of) {
            let first = rest.first().and_then(|part| named(part));
            let second = rest.get(1).and_then(|part| named(part));
            return AbilityLine::Got(vec![
                Got {
                    who,
                    ability: first.clone(),
                    replaced: second.clone(),
                },
                Got {
                    who: other,
                    ability: second,
                    replaced: first,
                },
            ]);
        }
    }
    if let Some(ability) = what.strip_prefix(ABILITY) {
        // An ability that ends is in force no more.
        if kind == "-end" {
            return AbilityLine::Nothing;
        }
        return AbilityLine::Shown {
            who: of.filter(|_| kind == "-block").unwrap_or(who),
            ability: to_id(ability),
        };
    }
    match from.and_then(|source| source.strip_prefix(ABILITY)) {
        Some(ability) if of.is_none() || !HOLDER_UNCLEAR.contains(&kind) => AbilityLine::Shown {
            who: of.unwrap_or(who),
            ability: to_id(ability),
        },
        _ => AbilityLine::Nothing,
    }
}

/// An opposing Pokemon's ability as the battle shows it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShownAbility {
    /// The one in force, or `None` when nothing shows it; for a Mega Evolved Pokemon `None` is its form's.
    pub in_force: Option<String>,
    /// Its own as far as it was revealed: a gained one is never taken for it.
    pub own: Option<String>,
}

/// The ability a Pokemon gained; `None` is one no line named.
#[derive(Clone, Debug)]
struct Gained(Option<String>);

/// What the lines said of one name so far.
#[derive(Clone, Debug, Default)]
struct Track {
    /// The gained ability in force.
    gained: Option<Gained>,
    own: Option<String>,
    evolved: bool,
    ever_gained: bool,
}

/// The opposing side's abilities, read along with the channel: the state `foeAbility` of the reference ends in after the same lines.
#[derive(Clone, Debug)]
pub struct FoeAbilities {
    /// `p1` or `p2`.
    side: &'static str,
    tracks: BTreeMap<String, Track>,
}

impl FoeAbilities {
    /// For the opponent of `seat`.
    #[must_use]
    pub fn against(seat: &str) -> Self {
        Self {
            side: if seat == "p1" { "p2" } else { "p1" },
            tracks: BTreeMap::new(),
        }
    }

    /// The name in `p2a: Name` when it is of this side.
    fn name_of<'w>(&self, who: &'w str) -> Option<&'w str> {
        if !who.starts_with(self.side) {
            return None;
        }
        who.get(who.find(": ").map_or(1, |at| at + 2)..)
    }

    fn track(&mut self, name: &str) -> &mut Track {
        self.tracks.entry(name.to_owned()).or_default()
    }

    /// Take one line, before the reader does. `reader` gives the ability the reader shows for a name at that point; it is asked only
    /// when a Pokemon gains its first ability and no line said its own.
    ///
    /// # Errors
    /// Those of `reader`.
    pub fn read<E>(
        &mut self,
        line: &str,
        mut reader: impl FnMut(&str) -> Result<Option<String>, E>,
    ) -> Result<(), E> {
        let mut parts = line.split('|').skip(1);
        let (kind, who) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
        if matches!(kind, "switch" | "drag" | "replace" | "-mega")
            && let Some(name) = self.name_of(who)
        {
            let track = self.track(name);
            track.gained = None;
            track.evolved |= kind == "-mega";
        }
        match ability_line(line) {
            AbilityLine::Nothing => {}
            AbilityLine::Shown { who, ability } => {
                if let Some(name) = self.name_of(who) {
                    let track = self.track(name);
                    // While a gained ability is in force, one that shows itself is a gained one too.
                    if track.gained.is_some() {
                        track.gained = Some(Gained(Some(ability)));
                    } else if !track.evolved {
                        track.own = Some(ability);
                    }
                }
            }
            AbilityLine::Got(all) => {
                for got in all {
                    let Some(name) = self.name_of(got.who) else {
                        continue;
                    };
                    let track = self.track(name);
                    if track.gained.is_none() && !track.evolved {
                        if got.replaced.is_some() {
                            track.own = got.replaced;
                        } else if track.own.is_none() && !track.ever_gained {
                            track.own = reader(name)?;
                        }
                    }
                    track.gained = Some(Gained(got.ability));
                    track.ever_gained = true;
                }
            }
        }
        Ok(())
    }

    /// What was shown of `mon`, an entry of the reader's opposing roster.
    #[must_use]
    pub fn shown(&self, mon: &Value) -> ShownAbility {
        let track = mon["name"]
            .as_str()
            .and_then(|name| self.tracks.get(name))
            .cloned()
            .unwrap_or_default();
        let mut own = track.own;
        // Never gained: what the reader shows is its own too (it follows a Pokemon through a disguise).
        if own.is_none() && !track.ever_gained {
            own = mon["ability"].as_str().map(str::to_owned);
        }
        let in_force = match track.gained {
            Some(Gained(ability)) => ability,
            None if mon["mega"] == Value::Bool(true) => None,
            None => own.clone(),
        };
        ShownAbility { in_force, own }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn read(line: &str) -> Option<(&str, String)> {
        match ability_line(line) {
            AbilityLine::Shown { who, ability } => Some((who, ability)),
            _ => None,
        }
    }

    #[test]
    fn an_ability_is_read_from_every_general_form_whoever_its_holder_is() {
        for (line, who, ability) in [
            (
                "|-ability|p2a: Milotic|Competitive|boost",
                "p2a: Milotic",
                "competitive",
            ),
            (
                "|-activate|p2a: Slaking|ability: Telepathy",
                "p2a: Slaking",
                "telepathy",
            ),
            (
                "|cant|p2a: Golduck|ability: Damp|Explosion|[of] p1a: Gengar",
                "p2a: Golduck",
                "damp",
            ),
            (
                "|-block|p2b: Milotic|ability: Aroma Veil|[of] p2a: Aromatisse",
                "p2a: Aromatisse",
                "aromaveil",
            ),
            (
                "|-weather|RainDance|[from] ability: Drizzle|[of] p2a: Pelipper",
                "p2a: Pelipper",
                "drizzle",
            ),
            (
                "|-damage|p1a: Garchomp|90/100|[from] ability: Rough Skin|[of] p2a: Sharpedo",
                "p2a: Sharpedo",
                "roughskin",
            ),
            (
                "|-immune|p2a: Gengar|[from] ability: Levitate",
                "p2a: Gengar",
                "levitate",
            ),
        ] {
            assert_eq!(read(line), Some((who, ability.to_owned())), "{line}");
        }
        for line in [
            "|-item|p2a: Weavile|Leftovers|[from] ability: Pickpocket|[of] p1a: Garchomp",
            "|-heal|p2a: Toxicroak|81/100|[from] ability: Dry Skin|[of] p1b: Tauros",
            "|-end|p2a: Heatran|ability: Flash Fire|[silent]",
            "|move|p2a: Reuniclus|Skill Swap|p1a: Garchomp",
            "|-weather|RainDance|[upkeep]",
        ] {
            assert_eq!(ability_line(line), AbilityLine::Nothing, "{line}");
        }
    }

    #[allow(clippy::unnecessary_wraps)]
    fn some(id: &str) -> Option<String> {
        Some(id.to_owned())
    }

    /// The ability in force and the own one after `lines`, for `mon` of `p2`.
    fn after(lines: &[&str], mon: &Value) -> (Option<String>, Option<String>) {
        let mut foes = FoeAbilities::against("p1");
        for line in lines {
            foes.read(line, |_| Ok::<_, ()>(None)).unwrap();
        }
        let ShownAbility { in_force, own } = foes.shown(mon);
        (in_force, own)
    }

    const GAINED: &str = "|-ability|p2a: Milotic|Levitate|[from] ability: Trace|[of] p1a: Rotom";
    const BACK: &str = "|switch|p2a: Milotic|Milotic, L50, F|100/100";
    const OWN: &str = "|-ability|p2a: Milotic|Competitive|boost";

    #[test]
    fn a_gained_ability_holds_until_the_pokemon_enters_again() {
        let mon = json!({"name": "Milotic", "ability": "levitate", "mega": false});
        let own = (some("competitive"), some("competitive"));
        assert_eq!(after(&[GAINED], &mon), (some("levitate"), None));
        assert_eq!(after(&[GAINED, BACK], &mon), (None, None));
        assert_eq!(after(&[GAINED, BACK, OWN], &mon), own);
        let seed = "|-ability|p2a: Milotic|Insomnia|Competitive|[from] move: Worry Seed";
        assert_eq!(
            after(&[seed], &mon),
            (some("insomnia"), some("competitive"))
        );
        assert_eq!(after(&[seed, BACK], &mon), own);
        // The one replaced was a gained one, so it says nothing of its own.
        assert_eq!(after(&[GAINED, seed, BACK], &mon), (None, None));
        // Another side's lines, and another Pokemon's, say nothing of it.
        let others = [
            GAINED,
            "|switch|p1a: Milotic|Milotic, L50|100/100",
            "|switch|p2b: Gengar|Gengar, L50|100/100",
        ];
        assert_eq!(after(&others, &mon), (some("levitate"), None));
        assert_eq!(after(&[], &mon), (some("levitate"), some("levitate")));
    }

    #[test]
    fn an_ability_shown_before_a_mega_evolution_is_in_force_no_more() {
        let mega = json!({"name": "Milotic", "ability": "competitive", "mega": true});
        let evolved = "|-mega|p2a: Milotic|Milotic|Miloticite";
        assert_eq!(after(&[OWN, evolved], &mega), (None, some("competitive")));
        assert_eq!(after(&[GAINED, evolved, OWN], &mega), (None, None));
        assert_eq!(after(&[evolved, GAINED], &mega), (some("levitate"), None));
    }

    #[test]
    fn an_ability_changes_hands_by_a_swap_that_names_both_and_by_contact() {
        let mon = json!({"name": "Milotic", "ability": null, "mega": false});
        for line in [
            "|-activate|p2a: Milotic|Skill Swap|Rough Skin|Competitive|[of] p1a: Garchomp",
            "|-activate|p1a: Garchomp|Skill Swap|Competitive|Rough Skin|[of] p2a: Milotic",
        ] {
            assert_eq!(
                after(&[line], &mon),
                (some("roughskin"), some("competitive"))
            );
        }
        let allies = "|-activate|p2a: Milotic|Skill Swap|||[of] p2b: Rotom";
        assert_eq!(after(&[OWN, allies], &mon), (None, some("competitive")));
        let levitate = "|-immune|p2a: Milotic|[from] ability: Levitate";
        assert_eq!(
            after(&[OWN, allies, levitate], &mon),
            (some("levitate"), some("competitive"))
        );
        let mummy = "|-activate|p1a: Cofagrigus|ability: Mummy|p2a: Milotic|[ability] Competitive";
        assert_eq!(after(&[mummy], &mon), (some("mummy"), some("competitive")));
    }

    #[test]
    fn the_reader_is_asked_for_an_own_ability_no_line_said() {
        let gained = "|-ability|p1a: Milotic|Levitate|[from] move: Skill Swap|[of] p1b: Rotom";
        let mut foes = FoeAbilities::against("p2");
        foes.read(gained, |name| {
            assert_eq!(name, "Milotic");
            Ok::<_, ()>(some("frisk"))
        })
        .unwrap();
        let mon = json!({"name": "Milotic", "ability": "levitate", "mega": false});
        assert_eq!(foes.shown(&mon).own, some("frisk"));
        assert_eq!(
            FoeAbilities::against("p2").read(gained, |_| Err("no state")),
            Err("no state")
        );
    }

    #[test]
    fn a_state_without_a_number_has_its_cause() {
        let state = |ids: Value| unpriced_state(&json!({"volatiles": ids}));
        assert_eq!(
            state(json!(["typeadd", "transform"])),
            Some(Unpriced::Transformed)
        );
        assert_eq!(state(json!(["typeadd"])), Some(Unpriced::ChangedTypes));
        assert_eq!(state(json!(["typechange"])), Some(Unpriced::ChangedTypes));
        assert_eq!(state(json!(["confusion"])), None);
        let names: Vec<&str> = [
            Unpriced::Transformed,
            Unpriced::ChangedTypes,
            Unpriced::NoSheetEntry,
            Unpriced::NoLegalSet,
            Unpriced::StatusBlocked,
        ]
        .into_iter()
        .map(Unpriced::name)
        .collect();
        assert_eq!(
            names,
            [
                "transformed",
                "changed_types",
                "no_sheet_entry",
                "no_legal_set",
                "status_blocked"
            ]
        );
    }

    #[test]
    fn an_ability_is_declared_only_where_the_set_does_not_give_it() {
        assert_eq!(ability_to_declare("blaze", Some("blaze"), false), None);
        assert_eq!(ability_to_declare("blaze", None, false), None);
        let levitate = Some("levitate");
        assert_eq!(
            ability_to_declare("blaze", levitate, false),
            some("levitate")
        );
        assert_eq!(
            ability_to_declare("blaze", levitate, true),
            some(NO_ABILITY)
        );
    }
}
