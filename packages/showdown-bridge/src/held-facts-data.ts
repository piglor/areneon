// The engine data the held facts (`packages/public-state/src/held-facts.ts`) read: the ability of each Mega form, from the pinned engine.
import type { HeldFactsData } from "../../public-state/src/held-facts.ts";
import type { Engine } from "./engine.ts";

const toId = (text: string): string => text.toLowerCase().replace(/[^a-z0-9]/g, "");

export function heldFactsData(engine: Engine, formatId: string): HeldFactsData {
  const dex = engine.sim.Dex.mod(engine.sim.Dex.formats.get(formatId).mod);
  const all = (dex.species as unknown as { all(): { id: string; isMega?: boolean; abilities: Record<string, string> }[] }).all();
  return { mega_abilities: Object.fromEntries(all.filter((one) => one.isMega === true).map((one) => [one.id, toId(one.abilities["0"] ?? "")])) };
}
