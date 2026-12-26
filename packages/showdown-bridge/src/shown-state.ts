// What a Pokemon on the field is now, where that differs from its set (`probe-damage/4`, `probe-damage-sheet/1`), on either side.
//
// Everything here is read from the player's own channel, through the shared reader and the held facts. No form, move or ability is named: which forms exist only in
// battle is the engine's `battleOnly`.
//
//   1. A transformed Pokemon has another's stats, types and moves, and its opponent's exact ones are not known: it has no number.
//   2. A Pokemon whose types were changed or added to has no number either: the reader keeps that they were, not to what.
//   3. A form that exists only in battle and is shown is the set's species, so the engine prices that form.
//   4. An ability in force that neither the set nor its Mega Evolution gives (gained in battle, or suppressed) is declared beside the set, which
//      stays the legal one.
//
//   5. The item an opposing Pokemon holds and the ability in force on it are the held facts' (`held-facts.ts`): the reader brings an eaten berry back
//      and misses an ability that was handed over.
//
// 1 and 2 end it; 3 and 4 can both hold. Every other Pokemon is priced as `probe-damage/1` prices it.
import { createHeldFacts, factsOf, type HeldFacts, type HeldFactsData, type PublicMon } from "@areneon/public-state";
import type { Engine } from "./engine.ts";
import { heldFactsData } from "./held-facts-data.ts";
import { NO_ABILITY } from "./mechanics-damage.ts";

/** Why a Pokemon has no number: its own state, or (`probe-damage-sheet/1`) a sheet that gives no set. */
export type UnpricedCause = "transformed" | "changed_types" | "no_sheet_entry" | "no_legal_set" | "status_blocked";

const TYPE_VOLATILES = ["typechange", "typeadd"];

/** Rules 1 and 2. */
export function unpricedState(mon: PublicMon): UnpricedCause | undefined {
  if (mon.volatiles.includes("transform")) return "transformed";
  return TYPE_VOLATILES.some((id) => mon.volatiles.includes(id)) ? "changed_types" : undefined;
}

/**
 * Rule 3: the id of the form that exists only in battle and is shown, or null. The reader shows a lasting change in `species` and a passing one in
 * `temp_species`. A form of another species is a copy, never this Pokemon's; a Mega Evolution is no such form here (the query declares it).
 */
export function battleForm(engine: Engine, formatId: string, mon: PublicMon): string | null {
  if (mon.mega) return null;
  const dex = engine.sim.Dex.mod(engine.sim.Dex.formats.get(formatId).mod);
  const species = (id: string) => dex.species.get(id) as unknown as { baseSpecies: string; battleOnly?: string | string[]; isMega?: boolean };
  // After a lasting change the reader's `base_species` is the form too, so the engine's base species of both are compared.
  const own = species(mon.base_species).baseSpecies;
  return [mon.temp_species, mon.species].find((id) => id !== null && species(id).battleOnly !== undefined && species(id).isMega !== true && species(id).baseSpecies === own) ?? null;
}

const toId = (text: string): string => text.toLowerCase().replace(/[^a-z0-9]/g, "");

/** What a Pokemon's set gives it: the set's ability, or its Mega form's once it has Mega Evolved. */
export function givenAbility(engine: Engine, formatId: string, mon: PublicMon, ability: string): string {
  if (!mon.mega || mon.species === null) return toId(ability);
  const species = engine.sim.Dex.mod(engine.sim.Dex.formats.get(formatId).mod).species.get(mon.species) as unknown as { abilities: Record<string, string> };
  return toId(species.abilities["0"] ?? ability);
}

/** Rule 4: what a query declares for a Pokemon whose set gives `given` and for which the player sees `shown` (null: nothing says). */
export const abilityToDeclare = (given: string, shown: string | null, suppressed: boolean): string | undefined => (suppressed ? NO_ABILITY : shown !== null && shown !== given ? shown : undefined);

/** What an opposing Pokemon holds and which ability is in force on it (`held-facts.ts`), as the damage rows read it. */
export interface ShownFoe {
  /** The reader's Pokemon with the item it holds now. */
  mon: PublicMon;
  /** The ability in force, or null when nothing says; for a Mega Evolved Pokemon null is its form's. */
  inForce: string | null;
  /** The Pokemon's own ability as far as it was revealed, or null: a gained one is never taken for it. */
  own: string | null;
}

export function shownFoe(facts: readonly HeldFacts[], mon: PublicMon): ShownFoe {
  const one = factsOf(facts, mon);
  if (one === undefined) return { mon, inForce: null, own: null };
  return {
    mon: { ...mon, item: one.item, item_known: one.item_known, item_lost: one.item_lost },
    inForce: mon.mega && !one.ability_borrowed ? null : one.ability,
    own: one.own_ability,
  };
}

const tables = new WeakMap<Engine, Map<string, HeldFactsData>>();

/** The held facts after the lines of the player's own channel, with the engine's table of the Mega forms' abilities. */
export function heldFactsNow(engine: Engine, formatId: string, player: string, lines: readonly string[]): HeldFacts[] {
  const formats = tables.get(engine) ?? new Map<string, HeldFactsData>();
  tables.set(engine, formats);
  const data = formats.get(formatId) ?? heldFactsData(engine, formatId);
  formats.set(formatId, data);
  const tracker = createHeldFacts(player, data);
  for (const line of lines) tracker.feed(line);
  return tracker.snapshot();
}
