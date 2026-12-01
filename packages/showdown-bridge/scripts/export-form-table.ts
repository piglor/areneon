// Export the pinned engine's form table (what a held stone, a starting ability or a battle forme can turn a Pokemon into; ADR-031
// erratum E31-1) to the golden file under fixtures/showdown/<format>/:
//   node packages/showdown-bridge/scripts/export-form-table.ts
// Review the diff: a changed entry is a change of the engine's own data. Run after a pin bump.
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { loadEngine } from "../src/engine.ts";
import { exportFormTable, FORM_TABLE_FILE } from "../src/form-table.ts";
import { GOLDEN_DIR, GOLDEN_FORMAT } from "../src/golden.ts";

const table = exportFormTable(loadEngine(), GOLDEN_FORMAT);
mkdirSync(GOLDEN_DIR, { recursive: true });
writeFileSync(join(GOLDEN_DIR, FORM_TABLE_FILE), `${JSON.stringify(table, null, 2)}\n`);
console.log(`wrote ${FORM_TABLE_FILE}: ${Object.keys(table.item_formes).length} items that make a forme, ${table.changers.length} forme-changing abilities, ${Object.keys(table.battle_formes).length} species with battle formes`);
