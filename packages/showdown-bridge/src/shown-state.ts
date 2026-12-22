// What a Pokemon on the field is now, where that differs from its set (`probe-damage/4`, `probe-damage-sheet/1`), on either side.
//
// Everything here is read from the shared reader's state of the player's own channel. No form, move or ability is named: which forms exist only in
// battle is the engine's `battleOnly`.
//
//   1. A transformed Pokemon has another's stats, types and moves, and its opponent's exact ones are not known: it has no number.
//   2. A Pokemon whose types were changed or added to has no number either: the reader keeps that they were, not to what.
//   3. A form that exists only in battle and is shown is the set's species, so the engine prices that form.
//   4. An ability in force that neither the set nor its Mega Evolution gives (gained in battle, or suppressed) is declared beside the set, which
//      stays the legal one.
//
// 1 and 2 end it; 3 and 4 can both hold. Every other Pokemon is priced as `probe-damage/1` prices it.
import { createInterpreter, type PublicMon } from "@areneon/public-state";
import type { Engine } from "./engine.ts";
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

export interface ShownAbility {
  /** The ability in force as the battle shows it, or null when it shows none. */
  inForce: string | null;
  /** The Pokemon's own ability as far as it was revealed, or null: a gained one is never taken for it. */
  own: string | null;
}

/**
 * An opposing Pokemon's ability, from the lines of the player's own channel. A gained ability (`-ability` with where it came from) holds until the
 * Pokemon enters the field again, where its own is back, or Mega Evolves. The shared reader keeps the gained one after that, so it is worked out here.
 */
export function foeAbility(lines: readonly string[], player: string, mon: PublicMon): ShownAbility {
  if (!mon.ability_received || mon.name === null) return { inForce: mon.ability, own: mon.ability };
  const side = player === "p1" ? "p2" : "p1";
  let [gained, first]: [string | null, number | null] = [null, null];
  for (const [at, line] of lines.entries()) {
    const [, kind, who, what, ...tags] = line.split("|");
    if (who === undefined || !who.startsWith(side) || who.slice(who.indexOf(": ") + 2) !== mon.name) continue;
    if (kind === "switch" || kind === "drag" || kind === "replace" || kind === "-mega") gained = null;
    if (kind !== "-ability") continue;
    const received = tags.some((tag) => tag.startsWith("[from]") || tag.startsWith("[of]"));
    if (received) first ??= at;
    // An ability that announces itself after it was gained (Intimidate, traced) is that ability still.
    if (received || gained !== null) gained = toId(what as string);
  }
  const reader = createInterpreter({ player });
  for (const line of lines.slice(0, first ?? 0)) reader.feed(line);
  const own = reader.snapshot().opponent.roster.find((one) => one.name === mon.name)?.ability ?? null;
  return { inForce: gained ?? own, own };
}
