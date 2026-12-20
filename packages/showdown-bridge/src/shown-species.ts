// The species the pinned engine announces each species as (#1757), read from the engine itself: for every species of the
// format's mod, the name `Pokemon.getUpdatedDetails` prints in Team Preview and in switch lines (the details a Pokemon is
// introduced with, before any reveal). A species printed as another one is a hidden forme (a Greninja-Bond is printed as
// Greninja). No species name is written here: the engine's own method decides. The table is written to
// `fixtures/showdown/<format>/shown-species.json` by `scripts/export-shown-species.ts`; the readers and the belief load it
// through `@areneon/public-state`, and a test holds the committed file equal to a fresh export.
import { readShownSpecies, type ShownSpecies, ShownSpeciesError } from "@areneon/public-state";
import { type Engine, EngineError } from "./engine.ts";

interface RawSpecies {
  id: string;
  name: string;
  exists: boolean;
}
interface RawSim {
  Dex: { formats: { get(id: string): { exists: boolean; mod: string } }; mod(name: string): { species: { all(): RawSpecies[]; get(name: string): RawSpecies } } };
  Pokemon: { prototype: { getUpdatedDetails(this: unknown, level?: number): string } };
}

/**
 * The species the engine's details name for a Pokemon of `species`: the engine method run on the fields it reads (the species,
 * level 100 so no level is printed, no gender, no shiny flag). The species is the first comma-separated field.
 */
function shownName(sim: RawSim, species: RawSpecies): string {
  const details = sim.Pokemon.prototype.getUpdatedDetails.call({ species, level: 100, gender: "", set: {} });
  return details.split(", ")[0] as string; // a split always holds a first field
}

/** The shown-species table of `formatId`'s mod in the pinned engine. */
export function exportShownSpecies(engine: Engine, formatId: string): ShownSpecies {
  const sim = engine.sim as unknown as RawSim;
  const format = sim.Dex.formats.get(formatId);
  if (!format.exists) throw new EngineError(`unknown format ${formatId}`);
  const dex = sim.Dex.mod(format.mod);
  const shown_as: Record<string, string> = {};
  // Species ids are unique, so the order has no ties. Every species the mod lists is one of it (a listed species that does not exist
  // is no species the engine prints: the check below refuses it).
  for (const species of [...dex.species.all()].sort((a, b) => (a.id < b.id ? -1 : 1))) {
    const name = shownName(sim, species);
    const shown = dex.species.get(name);
    // The engine prints a species name: anything else is a change of the method this export reads, so it refuses the engine.
    if (!shown.exists || shown.name !== name) throw new ShownSpeciesError("the engine's details name no species of the mod");
    if (shown.id !== species.id) shown_as[species.id] = shown.id;
  }
  return readShownSpecies({ schema_version: 1, showdown_commit: engine.commit, format_id: formatId, shown_as });
}
