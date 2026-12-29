// Re-capture the battles with a foe whose status the damage probe refuses (fixtures/showdown/<format>/held-berry/ and asleep-in-terrain/):
//   node packages/showdown-bridge/scripts/capture-refused-status-battles.ts
// Seeded random-legal vs random-legal battles (the random corpus's machinery). The probe is asked about the status without
// what else is in play, so it takes no legal set for such a Pokemon and the damage rows have no number for it:
//   held-berry          p1's Banette shows a Regice's Lum Berry (Frisk) and burns it while p1's Pyroar keeps the berry from being
//                       eaten (Unnerve). The probe has no Unnerve, so there the berry cures the burn at once.
//   asleep-in-terrain   p2's Raichu is put to sleep and then starts Electric Terrain by its Mega Evolution. The probe has the
//                       terrain first, and there nothing on the ground falls asleep.
// Each is found by searching actor seeds until p1 is asked for a move in that state.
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
const vivillon = set("Vivillon", "", "Compound Eyes", ["Sleep Powder", "Protect", "Hurricane", "Pollen Puff"]);
const raichu = set("Raichu", "Raichunite X", "Static", ["Protect", "Fake Out", "Brick Break", "Nuzzle"]);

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

/** Whether p1 is asked for a move while a Raichu that fell asleep before its Mega Evolution sleeps on in its own Electric Terrain. */
const asleep = (lines: readonly string[]): boolean => {
  let sleeps = false;
  let terrain = false;
  for (const line of lines) {
    if (/^\|-status\|p2[ab]: Raichu\|slp/.test(line)) sleeps = true;
    else if (/^\|-curestatus\|p2[ab]?: Raichu|^\|faint\|p2[ab]: Raichu/.test(line)) return false;
    else if (/^\|switch\|p2/.test(line)) sleeps = sleeps && line.includes(": Raichu|");
    else if (/^\|-fieldstart\|move: Electric Terrain\|\[from\] ability: Electric Surge\|\[of\] p2[ab]: Raichu/.test(line)) terrain = sleeps;
    else if (/^\|-field(start|end)\|/.test(line)) terrain = false;
    else if (sleeps && terrain && line.startsWith('|request|{"active":')) return true;
  }
  return false;
};

const CASES = [
  { id: "held-berry", teams: { p1: [banette, pyroar, ...golden.slice(0, 4)], p2: [regice, ...golden.slice(0, 5)] }, reached: held },
  { id: "asleep-in-terrain", teams: { p1: [vivillon, ...golden.slice(0, 5)], p2: [raichu, ...golden.slice(0, 5)] }, reached: asleep },
];

for (const { id, teams, reached } of CASES) {
  let found = false;
  for (let i = 0; i < 4000 && !found; i++) {
    const seed = `sodium,${i.toString(16).padStart(32, "0")}`;
    const spec: RandomBattleSpec = { id, seed, actor_seeds: { p1: i, p2: i + 1 }, teams };
    const record = await playRandomBattle(engine, spec);
    if (record.forfeit !== undefined || record.turns >= RANDOM_MAX_TURNS) continue;
    if (!reached(record.channels.p1 as string[])) continue;
    const dir = join(RANDOM_DIR, "..", id);
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, "battle.json"), `${JSON.stringify(randomBattleFile(spec, record), null, 2)}\n`);
    console.log(`wrote ${id}/battle.json (${seed}, actor seeds ${i}, ${i + 1}, ${record.turns} turns)`);
    found = true;
  }
  if (!found) throw new Error(`no ${id} battle in 4000 seeds`);
}
