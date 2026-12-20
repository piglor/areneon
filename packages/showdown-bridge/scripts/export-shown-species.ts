// Export the species the pinned engine announces each species as (#1757: a hidden forme such as Greninja-Bond is shown as its
// base species until a reveal) to fixtures/showdown/<format>/shown-species.json, for the active format and every other format
// named on the command line:
//   node packages/showdown-bridge/scripts/export-shown-species.ts [format ...]
// Review the diff: a changed entry is a change of the engine's own display. Run after a pin bump.
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import { shownSpeciesPath } from "@areneon/public-state";
import { loadEngine } from "../src/engine.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { exportShownSpecies } from "../src/shown-species.ts";

const engine = loadEngine();
for (const format of new Set([GOLDEN_FORMAT, ...process.argv.slice(2)])) {
  const table = exportShownSpecies(engine, format);
  const path = shownSpeciesPath(format);
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, `${JSON.stringify(table, null, 2)}\n`);
  console.log(`wrote ${path}: ${Object.entries(table.shown_as).map(([id, shown]) => `${id} shown as ${shown}`).join(", ") || "no hidden forme"}`);
}
