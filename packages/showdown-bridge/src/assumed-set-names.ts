// The names the native assumed-set builder needs (ADR-033 section 5, step A4, core half).
//
// `buildAssumedSet` writes a `PokemonSet` in the engine's display NAMES (`dex.species.get(id).name`, and the same for items,
// abilities and moves); the team vocabulary holds ids. This table is the id to name map of the ids that can reach a set: the
// roster's species, every ability a roster entry lists, every move of a roster entry's pool, and every item of the format's mod
// (a revealed item may be any). It is read from the pinned engine, hashed by the vocabulary it was built against, and carries the
// default IVs (`defaultIvs`) the set writes. No rule is here: a name is the engine's word, and an id the engine does not know is
// absent, which the native builder refuses rather than guesses.
import { createHash } from "node:crypto";
import { jcs, type Json } from "./canonical-json.ts";
import { defaultIvs, type Engine } from "./engine.ts";
import { teamVocabularyHash, type TeamVocabulary } from "./team-vocabulary.ts";

export const ASSUMED_NAMES_FILE = "assumed-set-names.json";

export interface IdName {
  id: string;
  name: string;
}

export interface AssumedSetNames {
  schema_version: 1;
  showdown_commit: string;
  format_id: string;
  /** The `teamVocabularyHash` of the vocabulary the lists were built against. */
  vocabulary_hash: string;
  /** The IVs of every assumed set, as `defaultIvs` writes them, in the order hp, atk, def, spa, spd, spe. */
  ivs: number[];
  species: IdName[];
  abilities: IdName[];
  moves: IdName[];
  items: IdName[];
}

interface RawDex {
  species: { get(id: string): { exists: boolean; id: string; name: string } };
  abilities: { get(id: string): { exists: boolean; id: string; name: string } };
  moves: { get(id: string): { exists: boolean; id: string; name: string } };
  items: { all(): { exists: boolean; id: string; name: string }[] };
}

export class AssumedNamesError extends Error {
  override name = "AssumedNamesError";
}

/** Ids are unique in every table, so no two compare equal. */
const byId = (a: IdName, b: IdName): number => (a.id < b.id ? -1 : 1);

/** The names of the ids a set can name, from the pinned engine's data for the vocabulary's format. */
export function exportAssumedSetNames(engine: Engine, vocabulary: TeamVocabulary): AssumedSetNames {
  const dex = engine.sim.Dex.mod(engine.sim.Dex.formats.get(vocabulary.format_id).mod) as unknown as RawDex;
  const named = (kind: "species" | "abilities" | "moves", ids: Iterable<string>): IdName[] =>
    [...new Set(ids)].map((id) => {
      const entry = dex[kind].get(id);
      if (!entry.exists || entry.id !== id) throw new AssumedNamesError(`the engine does not know a ${kind} id the vocabulary lists`);
      return { id, name: entry.name };
    }).sort(byId);
  const items = dex.items.all().filter((item) => item.exists).map((item) => ({ id: item.id, name: item.name })).sort(byId);
  return {
    schema_version: 1,
    showdown_commit: engine.commit,
    format_id: vocabulary.format_id,
    vocabulary_hash: teamVocabularyHash(vocabulary),
    ivs: ["hp", "atk", "def", "spa", "spd", "spe"].map((stat) => defaultIvs()[stat as keyof ReturnType<typeof defaultIvs>]),
    species: named("species", vocabulary.roster.map((entry) => entry.id)),
    abilities: named("abilities", vocabulary.roster.flatMap((entry) => entry.abilities)),
    moves: named("moves", vocabulary.roster.flatMap((entry) => entry.moves)),
    items,
  };
}

/** SHA-256 of the table's JCS bytes. */
export function assumedSetNamesHash(names: AssumedSetNames): string {
  return createHash("sha256").update(jcs(names as unknown as Json)).digest("hex");
}
