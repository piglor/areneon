// Export the effects of the pinned engine that take part in trapping, or can change what does, to
// fixtures/showdown/<format>/trap-effects.json, for the active format and every other format named on the command line:
//   node packages/showdown-bridge/scripts/export-trap-effects.ts [format ...]
// Review the diff: an entry that is gone lets its scenarios be left out. Run after a pin bump.
import { writeFileSync } from "node:fs";
import { loadEngine } from "../src/engine.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { readTrapEffects, trapEffectsPath } from "../src/trap-effects.ts";

const engine = loadEngine();
for (const format of new Set([GOLDEN_FORMAT, ...process.argv.slice(2)])) {
  const table = readTrapEffects(engine, format);
  writeFileSync(trapEffectsPath(format), `${JSON.stringify(table, null, 2)}\n`);
  console.log(`wrote ${trapEffectsPath(format)}: ${table.abilities.length} abilities, ${table.items.length} items, ${table.moves.length} moves`);
}
