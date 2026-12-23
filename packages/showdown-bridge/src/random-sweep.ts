// Fresh random battles for the sweep that compares the reader's facts and the reducer's state with the live engine at every request
// (`test/history-facts-parity.test.ts`, `test/sweep-random.python.test.ts`): battle `n` has its own seed, actor seeds and teams, drawn from
// `n` alone (a team has no species twice), so a shard of any range gives the same battles as one run of all of them.
import type { Engine } from "./engine.ts";
import type { RandomBattleSpec } from "./random-corpus.ts";
import { teamDrawer } from "./random-teams.ts";

/** The first index of the sweep's battles: the committed corpora use seeds below it. */
export const SWEEP_BASE = 1_000_000;

/** The specs of the battles `from` to `from + count - 1`. */
export function sweepSpecs(engine: Engine, from: number, count: number): RandomBattleSpec[] {
  const specs: RandomBattleSpec[] = [];
  for (let i = from; i < from + count; i++) {
    const n = SWEEP_BASE + i;
    const drawer = teamDrawer(engine, (n * 2654435761) >>> 0, true);
    specs.push({
      id: `s${String(i).padStart(6, "0")}`,
      seed: `sodium,${n.toString(16).padStart(32, "0")}`,
      actor_seeds: { p1: ((2 * n + 1) * 2654435761) >>> 0, p2: ((2 * n + 2) * 2654435761) >>> 0 },
      teams: { p1: drawer.team(), p2: drawer.team() },
    });
  }
  return specs;
}
