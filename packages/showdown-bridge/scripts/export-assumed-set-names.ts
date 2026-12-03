// Export the id to name table of the native assumed-set builder (ADR-033 section 5) and print its hash:
//   node packages/showdown-bridge/scripts/export-assumed-set-names.ts
// Rewrites fixtures/showdown/<format>/assumed-set-names.json. Review the diff: a changed name is a change of the engine's
// own data, and a pin bump regenerates the file.
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { ASSUMED_NAMES_FILE, assumedSetNamesHash, exportAssumedSetNames } from "../src/assumed-set-names.ts";
import { loadEngine } from "../src/engine.ts";
import { GOLDEN_DIR, goldenTeamVocabulary } from "../src/golden.ts";

const names = exportAssumedSetNames(loadEngine(), goldenTeamVocabulary());
writeFileSync(join(GOLDEN_DIR, ASSUMED_NAMES_FILE), `${JSON.stringify(names)}\n`);
console.log(`wrote ${ASSUMED_NAMES_FILE} ${assumedSetNamesHash(names)}`);
