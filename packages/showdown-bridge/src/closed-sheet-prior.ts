// The closed-sheet opponent belief prior of the active regulation (ADR-025 section 10, the owner's choice for #1715): the
// generator-matched prior of the 70/30 role-set / uniform mixture that the training opponents are drawn from. Its three
// file names live here and nowhere else; a record that names a prior by hash (the damage-aware v2 record) resolves it with
// `readPriorNamedByHash`, so no consumer of that record holds a prior name of its own.

import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { type TeamVocabulary } from "./team-vocabulary.ts";
import { type UsagePrior, readUsagePrior, usagePriorHash } from "./usage-prior.ts";

export class ClosedSheetPriorError extends Error {
  override name = "ClosedSheetPriorError";
}

/** The closed-sheet prior, in `config/opponent-model/<format>/`. */
export const CLOSED_SHEET_PRIOR_FILE = "generator-matched.mixture-r-v1.a2eddd7d.json";
/** The role-sets prior whose fill is the closed-sheet prior, in `config/opponent-model/<format>/`. */
export const CLOSED_SHEET_FILL_FILE = "role-sets.fill-mixture-r-v1.a2eddd7d.json";
/** The generator config the closed-sheet prior was derived from, in `config/teams/<format>/`. */
export const CLOSED_SHEET_GENERATOR_FILE = "generator.mixture-r.a2eddd7d.json";

/** The committed generator-matched prior of `modelDir` whose hash is `hash`: the one a record names. Fails closed when there is none. */
export function readPriorNamedByHash(modelDir: string, vocabulary: TeamVocabulary, hash: string): { file: string; prior: UsagePrior } {
  const files = readdirSync(modelDir).filter((name) => name.startsWith("generator-matched.") && name.endsWith(".json")).sort();
  for (const file of files) {
    const prior = readUsagePrior(JSON.parse(readFileSync(join(modelDir, file), "utf8")) as unknown, vocabulary);
    if (usagePriorHash(prior) === hash) return { file, prior };
  }
  throw new ClosedSheetPriorError("no committed generator-matched prior has the hash the record names");
}
