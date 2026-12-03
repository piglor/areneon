// Export the pinned engine's side-condition and pseudo-weather ids (ADR-033 section 1, #1592) and print the hash:
//   node packages/showdown-bridge/scripts/export-field-conditions.ts
// Rewrites ml/areneon_ml/reducer/data/field-conditions.<format>.json, beside the stall-move and volatile-copy tables.
// The native observation core reads its side-condition and field capacities from it. Review the diff; run after a pin bump.
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { loadEngine } from "../src/engine.ts";
import { exportFieldConditions, FIELD_CONDITIONS_DIR, fieldConditionsFile } from "../src/field-conditions.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";

const engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
const table = exportFieldConditions(engine, GOLDEN_FORMAT, process.env.SHOWDOWN_DIR || undefined);
mkdirSync(FIELD_CONDITIONS_DIR, { recursive: true });
writeFileSync(join(FIELD_CONDITIONS_DIR, fieldConditionsFile(GOLDEN_FORMAT)), `${JSON.stringify(table, null, 2)}\n`);
console.log(`wrote ${fieldConditionsFile(GOLDEN_FORMAT)}: ${table.side_conditions.length} side conditions, ${table.pseudo_weathers.length} pseudo-weathers`);
console.log(`field_conditions_hash ${table.field_conditions_hash}`);
