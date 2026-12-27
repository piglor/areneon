// node packages/showdown-bridge/test/support/damage-aware-games-cli.ts [--per-corpus 4] [--pairs 3] [--max-turns 30] [--out FILE]
// or: ... damage-aware-games-cli.ts --replaced-terrain [--out FILE], which records `replaced-terrain.json` beside it
// or: ... damage-aware-games-cli.ts --cosmetic-forms [--out FILE], which records `cosmetic-forms.json` beside it
// Records `fixtures/loop/<format>/damage-aware-v3/games.json` (see `damage-aware-games.ts`). SHOWDOWN_DIR points at a built checkout.
import { writeFileSync } from "node:fs";
import { recordCosmeticForms, recordGames, recordReplacedTerrain } from "./damage-aware-games.ts";

const flag = (name: string, fallback: number): number => {
  const at = process.argv.indexOf(`--${name}`);
  if (at < 0) return fallback;
  const value = Number(process.argv[at + 1]);
  if (!Number.isInteger(value) || value < 0) throw new Error(`--${name} needs a non-negative integer`);
  return value;
};
const out = process.argv.indexOf("--out") >= 0 ? process.argv[process.argv.indexOf("--out") + 1] : undefined;
const record = process.argv.includes("--cosmetic-forms") ? await recordCosmeticForms() : process.argv.includes("--replaced-terrain") ? await recordReplacedTerrain() : await recordGames({ perCorpus: flag("per-corpus", 4), pairs: flag("pairs", 3), maxTurns: flag("max-turns", 30) });
if (out !== undefined) writeFileSync(out, `${JSON.stringify(record)}\n`);
console.log(JSON.stringify({ games: record.games.length, decisions: record.games.reduce((n, g) => n + g.decisions.length, 0), legality: Object.keys(record.legality).length, probe: Object.keys(record.probe).length }));
