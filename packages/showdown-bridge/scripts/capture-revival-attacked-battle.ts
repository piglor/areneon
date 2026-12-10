// Re-capture the attacked-then-revived battle (fixtures/showdown/<format>/revival-attacked/):
//   node packages/showdown-bridge/scripts/capture-revival-attacked-battle.ts
// The revival battle's teams and machinery (see capture-revival-battle.ts), searched for the state the history
// fact `times_attacked` must follow (#1637): a Pokemon hit by a move, then fainted, then revived by Revival
// Blessing, then hit again. The state is read off the live engine's own `timesAttacked` through a test-only spy on
// the battle, never off the channel; the found spec is committed and CI replays it.
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { loadEngine, type PokemonSet } from "../src/engine.ts";
import { syntheticTeam } from "../src/golden.ts";
import { randomLegalActor } from "../src/random-legal.ts";
import { playRandomBattle, RANDOM_DIR, type RandomBattleSpec, randomBattleFile } from "../src/random-corpus.ts";
import type { Actor } from "../src/runner.ts";

const DIR = join(RANDOM_DIR, "..", "revival-attacked");
const engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
const golden = syntheticTeam();
const pawmot: PokemonSet = {
  name: "",
  species: "Pawmot",
  item: "Lum Berry",
  ability: "Iron Fist",
  moves: ["Revival Blessing", "Protect", "Close Combat", "Thunder Punch"],
  nature: "Serious",
  gender: "",
  evs: { hp: 4, atk: 0, def: 0, spa: 0, spd: 0, spe: 4 },
  ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 },
  level: 50,
};

interface Seen {
  attacked: boolean;
  fainted: boolean;
  revived: boolean;
  times: number;
}

for (let i = 0; i < 5000; i++) {
  const spec: RandomBattleSpec = {
    id: "revival-attacked",
    seed: `sodium,${i.toString(16).padStart(32, "0")}`,
    actor_seeds: { p1: i, p2: i + 1 },
    teams: { p1: [pawmot, ...golden.slice(1)], p2: golden },
  };
  let stream: { battle?: { sides: { id: string; pokemon: { name: string; fainted: boolean; timesAttacked: number }[] }[] } } | null = null;
  const capture = (made: unknown): void => {
    stream = made as typeof stream;
  };
  const Base = engine.sim.BattleStream as unknown as new () => object;
  class Spy extends Base {
    constructor() {
      super();
      capture(this);
    }
  }
  const spy = { ...engine, sim: { ...engine.sim, BattleStream: Spy as never } };
  const seen = new Map<string, Seen>();
  let found = false;
  const actorFor = (seed: number): Actor => {
    const inner = randomLegalActor(seed);
    return (request, ctx) => {
      for (const side of stream?.battle?.sides ?? []) {
        for (const p of side.pokemon) {
          const key = `${side.id}:${p.name}`;
          const was = seen.get(key) ?? { attacked: false, fainted: false, revived: false, times: 0 };
          if (p.fainted && was.attacked) was.fainted = true;
          if (!p.fainted && was.fainted) was.revived = true;
          if (!p.fainted && was.revived && p.timesAttacked > was.times) found = true;
          if (p.timesAttacked > was.times && !was.fainted) was.attacked = true;
          was.times = p.timesAttacked;
          seen.set(key, was);
        }
      }
      return inner(request, ctx);
    };
  };
  const record = await playRandomBattle(spy, spec, actorFor);
  if (!found) continue;
  mkdirSync(DIR, { recursive: true });
  writeFileSync(join(DIR, "battle.json"), `${JSON.stringify(randomBattleFile(spec, record), null, 2)}\n`);
  console.log(`wrote revival-attacked/battle.json (${spec.seed}, actor seeds ${i}, ${i + 1}, ${record.turns} turns)`);
  process.exit(0);
}
throw new Error("no attacked, fainted, revived and attacked-again Pokemon in 5000 battles");
