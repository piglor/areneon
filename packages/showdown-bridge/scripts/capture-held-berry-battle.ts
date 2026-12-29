// Re-capture the held-berry battle (fixtures/showdown/<format>/held-berry/):
//   node packages/showdown-bridge/scripts/capture-held-berry-battle.ts
// A seeded random-legal vs random-legal battle (the random corpus's machinery) in which p1's Banette shows
// a Regice's Lum Berry (Frisk) and burns it while p1's Pyroar keeps the berry from being eaten (Unnerve),
// found by searching actor seeds until p1 is asked for a move with that burn in play. The damage rows take no
// legal set for such a Pokemon: the probe has no Unnerve beside it, so there the berry cures the burn at once.
// The found spec is committed; CI replays it and never re-runs this search.
// SHOWDOWN_DIR points at another built checkout (a worktree without its own).
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { loadEngine, type PokemonSet } from "../src/engine.ts";
import { syntheticTeam } from "../src/golden.ts";
import {
  playRandomBattle,
  RANDOM_DIR,
  RANDOM_MAX_TURNS,
  type RandomBattleSpec,
  randomBattleFile,
} from "../src/random-corpus.ts";

const BERRY_DIR = join(RANDOM_DIR, "..", "held-berry");

const engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
const spread = { hp: 4, atk: 0, def: 0, spa: 0, spd: 0, spe: 4 };
const set = (species: string, item: string, ability: string, moves: string[]): PokemonSet => ({
  name: "",
  species,
  item,
  ability,
  moves,
  nature: "Serious",
  gender: "",
  evs: spread,
  ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 },
  level: 50,
});
const golden = syntheticTeam();
const banette = set("Banette", "", "Frisk", ["Will-O-Wisp", "Shadow Claw", "Protect", "Gunk Shot"]);
const pyroar = set("Pyroar", "", "Unnerve", ["Hyper Voice", "Protect", "Taunt", "Scorching Sands"]);
const regice = set("Regice", "Lum Berry", "Ice Body", ["Protect", "Ice Beam", "Charge Beam", "Facade"]);
const teams = { p1: [banette, pyroar, ...golden.slice(0, 4)], p2: [regice, ...golden.slice(0, 5)] };

/** Whether p1 is asked for a move while a Regice is burnt and holds the Lum Berry that Frisk showed. */
const held = (lines: readonly string[]): boolean => {
  let berry = false;
  let burnt = false;
  for (const line of lines) {
    if (/^\|-item\|p2[ab]: Regice\|Lum Berry\|\[from\] ability: Frisk/.test(line)) berry = true;
    else if (/^\|-(enditem|curestatus)\|p2[ab]?: Regice|^\|faint\|p2[ab]: Regice/.test(line)) return false;
    else if (/^\|-status\|p2[ab]: Regice\|brn/.test(line)) burnt = true;
    else if (/^\|switch\|p2/.test(line)) burnt = burnt && line.includes(": Regice|");
    else if (berry && burnt && line.startsWith('|request|{"active":')) return true;
  }
  return false;
};

for (let i = 0; i < 4000; i++) {
  const spec: RandomBattleSpec = {
    id: "held-berry",
    seed: `sodium,${i.toString(16).padStart(32, "0")}`,
    actor_seeds: { p1: i, p2: i + 1 },
    teams,
  };
  const record = await playRandomBattle(engine, spec);
  if (record.forfeit !== undefined || record.turns >= RANDOM_MAX_TURNS) continue;
  if (!held(record.channels.p1 as string[])) continue;
  mkdirSync(BERRY_DIR, { recursive: true });
  writeFileSync(join(BERRY_DIR, "battle.json"), `${JSON.stringify(randomBattleFile(spec, record), null, 2)}\n`);
  console.log(`wrote held-berry/battle.json (${spec.seed}, actor seeds ${i}, ${i + 1}, ${record.turns} turns)`);
  process.exit(0);
}
throw new Error("no battle with a burn beside a held Lum Berry in 4000 seeds");
