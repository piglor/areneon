// The evidence allowlist of slice 2 (ADR-025 section 3): which parts of the shared reader's state
// the belief treats as hard constraints. The belief reads the reader's state at the request, with what the
// held facts say of each SET in place of what is on the Pokemon now (`setFactsSide` of the public-state package), and
// never folds lines itself, so this module is a projection of one opponent `PublicMon`. The
// allowlist is protocol semantics that the reader (and the Python reducer) already encode, not a
// game rule, and a test pins it to the reader's line grammar:
//
//   species, forme, level, gender   `|poke|` and the switch-in details
//   brought                         the Pokemon has been in play, so it is in the brought set
//   moves_revealed                  a `|move|` the Pokemon chose (no `[from]` call by another effect, none it copied)
//   ability, item                   the ability or item its set was built with, once a line proved it, also when it is used up or gone
//   mega, mega_stone, species       a Mega Evolution (`detailschange`, `-mega`): forme and stone
//
// Everything else the reader tracks (hit points, status, boosts, volatiles, conditions) adds no
// constraint in this slice: the belief stays wider, never wrong. Damage taken and move order are
// slice 4.

import type { PublicMon, PublicSheetMon } from "@areneon/public-state";

/** What `PublicSide.set_facts` names in a half the belief reads (`HELD_FACTS_FORMAT` of the public-state package; a test holds them equal). */
export const SET_FACTS = "held-facts/1";

/** The `PublicMon` fields the belief reads. */
export const EVIDENCE_FIELDS = [
  "base_species",
  "species",
  "name",
  "level",
  "gender",
  "brought",
  "fainted",
  "active_slot",
  "item",
  "ability",
  "ability_received",
  "ability_suppressed",
  "temp_species",
  "moves_revealed",
  "volatiles",
  "mega",
  "mega_stone",
  "phantom",
] as const satisfies readonly (keyof PublicMon)[];

/** The `PublicMon` fields the belief deliberately does not read. */
export const IGNORED_FIELDS = [
  "item_known",
  "item_received",
  "own",
  "shiny",
  "hp_num",
  "hp_den",
  "status",
  "boosts",
  "item_lost",
  "stats",
  "moves_own",
  "pp",
  "can_mega_evo",
] as const satisfies readonly (keyof PublicMon)[];

/**
 * The `PublicSheetMon` fields the belief reads (ADR-025 erratum E1): the engine-sent sheet of an open-sheet format, the team as
 * built. All of them are hard facts about the slot. `PublicSide.sheet` is the one side-level field the belief reads besides the roster.
 */
export const SHEET_FIELDS = ["species", "item", "ability", "moves", "nature", "gender", "level"] as const satisfies readonly (keyof PublicSheetMon)[];

/** The reader's id for a Pokemon that has copied another (its moves are the copied Pokemon's). */
const TRANSFORM = "transform";

export interface SlotEvidence {
  readonly name: string | null;
  /** The forme the Pokemon is shown as, null while the preview hides it. */
  readonly shown: string | null;
  readonly level: number | null;
  readonly gender: string | null;
  /** Known to be in the brought set: it has been in play. */
  readonly settled: boolean;
  /** The item revealed on the Pokemon, if any. */
  readonly item: string | null;
  readonly ability: string | null;
  /** Moves of its set the Pokemon chose, none it copied. */
  readonly moves: readonly string[];
  readonly transformed: boolean;
  readonly mega: boolean;
  readonly megaStone: string | null;
}

export function slotEvidence(mon: PublicMon): SlotEvidence {
  const transformed = mon.volatiles.includes(TRANSFORM);
  return {
    name: mon.name,
    shown: mon.species,
    level: mon.level,
    gender: mon.gender,
    settled: mon.brought === true || mon.fainted || mon.active_slot !== null,
    // The side is the sets' (`set_facts`): an item, ability or move that came from elsewhere is not in these fields.
    item: mon.item,
    ability: mon.ability,
    moves: [...mon.moves_revealed],
    transformed,
    mega: mon.mega,
    megaStone: mon.mega ? mon.mega_stone : null,
  };
}

/**
 * What the trapping constraint reads of one opponent Pokemon: whether it is a foe of the own actives (in play
 * and living), the species it is shown as (a temporary forme counts: the engine reads the current species'
 * ability list), whether its ability is still its own (received, suppressed and Transformed abilities are not
 * the species' list), and the vocabulary's ability list and stone for that species.
 */
export function trapEvidence(mon: PublicMon, roster: ReadonlyMap<string, { readonly abilities: readonly string[]; readonly required_item?: string }>, undisguised: boolean): { active: boolean; species: string | null; eligible: boolean; abilities: readonly string[] | null; item: string | null } {
  const species = mon.temp_species ?? mon.species;
  const entry = species === null ? undefined : roster.get(species);
  return {
    active: mon.active_slot !== null && !mon.fainted,
    species,
    eligible: undisguised && !mon.ability_received && !mon.ability_suppressed && !mon.volatiles.includes(TRANSFORM),
    abilities: entry?.abilities ?? null,
    item: entry?.required_item ?? null,
  };
}
