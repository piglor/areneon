// Export the cosmetic formes of the pinned engine that the engine-data table has no row for (Florges-Blue, Furfrou-Dandy, ...) to
// fixtures/showdown/<format>/cosmetic-forms.json, for the active format and every other format named on the command line:
//   node packages/showdown-bridge/scripts/export-cosmetic-forms.ts [format ...]
// Run after the engine-data export. Review the diff: a changed entry is a change of the engine's own forme list.
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import { cosmeticFormsPath } from "@areneon/public-state";
import { cosmeticFormsHash, exportCosmeticForms } from "../src/cosmetic-forms.ts";
import { exportEngineData } from "../src/engine-data.ts";
import { loadEngine } from "../src/engine.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";

const engine = loadEngine();
for (const format of new Set([GOLDEN_FORMAT, ...process.argv.slice(2)])) {
  const table = exportCosmeticForms(engine, format, exportEngineData(engine, format));
  const path = cosmeticFormsPath(format);
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, `${JSON.stringify(table, null, 2)}\n`);
  console.log(`wrote ${path}: ${Object.keys(table.forms).length} formes, hash ${cosmeticFormsHash(table)}`);
}
