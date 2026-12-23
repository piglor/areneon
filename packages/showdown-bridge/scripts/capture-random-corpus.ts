// Re-capture the random-play channel corpus (src/random-corpus.ts) after a
// Showdown pin bump or an engine-facing change:
//   node packages/showdown-bridge/scripts/capture-random-corpus.ts
// Teams are drawn here, from a fixed seed, out of the pinned engine's
// learnsets and kept only if the pinned TeamValidator accepts them. About
// half of the Pokémon hold their Mega Stone when they have one. The found
// specs are committed; CI replays them and never re-runs this search.
// SHOWDOWN_DIR points at another built checkout (a worktree without its own).
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { loadEngine } from "../src/engine.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { teamDrawer } from "../src/random-teams.ts";
import {
  playRandomBattle,
  RANDOM_DIR,
  RANDOM_MANIFEST,
  type RandomBattleSpec,
  randomBattleFile,
} from "../src/random-corpus.ts";

const BATTLES = 40;
const engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);

const drawer = teamDrawer(engine, 0x5eed1234);
const randomTeam = drawer.team;

rmSync(RANDOM_DIR, { recursive: true, force: true });
mkdirSync(RANDOM_DIR, { recursive: true });
const manifest: { id: string; seed: string; turns: number; winner: string | null }[] = [];
for (let i = 0; i < BATTLES; i++) {
  const id = `b${String(i).padStart(2, "0")}`;
  const spec: RandomBattleSpec = {
    id,
    seed: `sodium,${(i + 1).toString(16).padStart(32, "0")}`,
    actor_seeds: { p1: (2 * i + 1) * 2654435761 >>> 0, p2: (2 * i + 2) * 2654435761 >>> 0 },
    teams: { p1: randomTeam(), p2: randomTeam() },
  };
  const file = randomBattleFile(spec, await playRandomBattle(engine, spec));
  writeFileSync(join(RANDOM_DIR, `${id}.json`), `${JSON.stringify(file)}\n`);
  manifest.push({ id, seed: spec.seed, turns: file.turns, winner: file.winner });
  console.log(`wrote ${id}.json (${file.turns} turns, ${file.channels.p1.lines.length} lines)`);
}
writeFileSync(
  join(RANDOM_DIR, RANDOM_MANIFEST),
  `${JSON.stringify(
    { provenance: "synthetic: see b*.json; teams drawn by capture-random-corpus.ts", format: GOLDEN_FORMAT, battles: manifest },
    null,
    2,
  )}\n`,
);
