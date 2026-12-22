// What a Pokemon on the field is now, where that differs from its set (`probe-damage/4`, `probe-damage-sheet/1`), on either side.
//
// Everything here is read from the shared reader's state of the player's own channel. No form, move or ability is named: which forms exist only in
// battle is the engine's `battleOnly`.
//
//   1. A transformed Pokemon has another's stats, types and moves, and its opponent's exact ones are not known: it has no number.
//   2. A Pokemon whose types were changed or added to has no number either: the reader keeps that they were, not to what.
//   3. A form that exists only in battle and is shown is the set's species, so the engine prices that form.
//
// 1 and 2 end it. Every other Pokemon is priced as `probe-damage/1` prices it.
import type { PublicMon } from "@areneon/public-state";
import type { Engine } from "./engine.ts";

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
