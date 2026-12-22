// The pinned format's real vocabulary and a usage prior that is uniform over it, for tests that run the
// belief on committed channels. With the uniform prior the constraints are the evidence alone, and the
// residual mass gives every legal set a weight above zero.

import { readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { exportEngineData, loadEngine, megaPreviewSpecies } from "../../showdown-bridge/src/index.ts";
import { shownSpecies } from "@areneon/public-state";
import type { TeamVocabulary } from "@areneon/schema/types/v1/team-vocabulary.ts";
import type { UsagePrior } from "@areneon/schema/types/v1/usage-prior.ts";

export const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..", "..", "..");
// The active regulation record (`config/regulation/active.json`), read directly: opponent-model does not depend on showdown-bridge.
const ACTIVE = JSON.parse(readFileSync(join(ROOT, "config", "regulation", "active.json"), "utf8")) as { format_id: string; open_format_id: string };
export const OPEN_FORMAT: string = ACTIVE.open_format_id;
export const DIR = join(ROOT, "fixtures", "showdown", ACTIVE.format_id);
const summary = JSON.parse(readFileSync(join(DIR, "team-vocabulary.summary.json"), "utf8")) as { vocabulary_hash: string };
/** The committed team vocabulary with its hash (`team-vocabulary.test.ts` holds both equal to a fresh export). */
const vocabularyRecord = JSON.parse(readFileSync(join(DIR, "team-vocabulary.json"), "utf8")) as TeamVocabulary;
/** The committed team vocabulary with its hash and the engine's shown-species table of the format (the belief's view). */
export const realVocabulary: TeamVocabulary & { readonly vocabulary_hash: string; readonly shown_species: Readonly<Record<string, string>> } = { ...vocabularyRecord, vocabulary_hash: summary.vocabulary_hash, shown_species: shownSpecies(vocabularyRecord.format_id) };

type Forme = UsagePrior["species"][number]["formes"][number];
const uniformForme = (id: string, weight: number): Forme => ({
  id,
  weight,
  abilities: { denominator: 1, entries: [], residual: 1, unmapped: 0 },
  items: { denominator: 2, entries: [], no_item: 1, residual: 1, unmapped: 0 },
  spreads: { denominator: 1, entries: [], residual: 1, unmapped: 0 },
  moves: { denominator: 2, slots: 4, entries: [], empty_slots: 0, residual: 8, unmapped: 0 },
});

let showsAs: ReadonlyMap<string, string> | undefined;
/** Each Mega forme of the roster with the species it shows as at Team Preview, from the pinned engine's stone data (`megaPreviewSpecies`). */
function megaShows(): ReadonlyMap<string, string> {
  if (showsAs === undefined) {
    const engine = loadEngine();
    const table = exportEngineData(engine, realVocabulary.format_id);
    showsAs = megaPreviewSpecies(engine, realVocabulary as unknown as Parameters<typeof megaPreviewSpecies>[1], table);
  }
  return showsAs;
}

/** The Mega formes of a species: the roster entries the engine's stone data shows as that species at Team Preview. */
export function megasOf(id: string): TeamVocabulary["roster"][number][] {
  const shows = megaShows();
  return realVocabulary.roster.filter((r) => r.required_item !== undefined && shows.get(r.id) === id);
}

/** A prior uniform over the vocabulary for the given preview species: the species and its Mega formes. */
export function uniformPrior(ids: readonly string[]): UsagePrior {
  const species = [...ids].sort().map((id) => {
    const formes = [...realVocabulary.roster.filter((r) => r.id === id), ...megasOf(id)].map((r) => uniformForme(r.id, 1));
    return { id, denominator: formes.length, formes: formes as [Forme, ...Forme[]] };
  });
  return { schema_version: 1, format_id: realVocabulary.format_id, engine_data_hash: realVocabulary.engine_data_hash, vocabulary_hash: realVocabulary.vocabulary_hash, source: { kind: "generator-matched", generator_config_hash: "0".repeat(64), generator_commit: "a".repeat(40) }, derivation: { script_version: "test", k_items: 16, k_moves: 24, k_spreads: 32 }, species: species as UsagePrior["species"] };
}
