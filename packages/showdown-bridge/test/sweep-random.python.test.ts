import { appendFileSync } from "node:fs";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { loadBattleStateSpec, type BattleStateSpec } from "../src/battle-state-spec.ts";
import { type Engine, loadEngine } from "../src/engine.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { projectionBattle, SPEC_V2_PATH } from "../src/projection-points.ts";
import { RANDOM_MAX_TURNS } from "../src/random-corpus.ts";
import { randomLegalActor } from "../src/random-legal.ts";
import { goldenHistoryFactsData } from "../src/history-facts-data.ts";
import { sweepSpecs } from "../src/random-sweep.ts";
import { Child, CORPUS_TIMEOUT_MS, pointFrame, skipProjection } from "./support/projection-corpus.ts";

const toId = (text: string): string => text.toLowerCase().replace(/[^a-z0-9]/g, "");

/**
 * A request in the middle of a turn (a forced switch after Eject Button or U-turn) while a side-wide guard is up: the engine has the guard as
 * a side condition for the rest of the turn, the channel carries only the Pokemon's `-singleturn` line. Only a difference in the side's
 * fields, in such a request, is tagged as that known class (`config/sweep/explained-classes.json`); any other stays untagged and fails.
 */
function guardUpMidTurn(log: readonly string[], differences: Record<string, { column?: string | null }>): boolean {
  const guards = new Set(goldenHistoryFactsData().ally_side_moves);
  const sinceTurn = log.slice(Math.max(0, log.map((l) => l.startsWith("|turn|")).lastIndexOf(true)));
  const guarded = sinceTurn.some((l) => {
    const m = /^\|-singleturn\|[^|]*\|(?:move: )?(.+)$/.exec(l);
    return m !== null && guards.has(toId(m[1] as string));
  });
  return guarded && Object.values(differences).every((d) => /^(own|opp)\w*_side_\d+$/.test(d.column ?? ""));
}

// The reducer half of the sweep over fresh random battles (the facts half is in `history-facts-parity.test.ts`; CI:
// `.github/workflows/sweep-random.yml`): at every request of both seats the state the Python reducer and encoder build from the seat's own
// channel is compared with the projection of the live engine's state, as the committed corpus gate does. `ARENEON_SWEEP_FROM` and
// `ARENEON_SWEEP_COUNT` name the range; the differences go to `ARENEON_SWEEP_OUT` and fail the test; a refusal is counted and listed.
describe.skipIf(skipProjection || process.env.ARENEON_SWEEP_COUNT === undefined)("fresh random battles: the reducer's state equals the engine's at every request", () => {
  let engine: Engine;
  let record: BattleStateSpec;
  let child: Child;
  beforeAll(() => {
    engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
    record = loadBattleStateSpec(engine, GOLDEN_FORMAT, new URL(`file://${SPEC_V2_PATH}`));
    child = new Child();
  });
  afterAll(() => child?.close());

  it("equal at every request", async () => {
    const from = Number(process.env.ARENEON_SWEEP_FROM ?? "0");
    const count = Number(process.env.ARENEON_SWEEP_COUNT);
    const lines: string[] = [];
    let decisions = 0;
    let illusionRefusals = 0;
    const refusalCodes = new Map<string, number>();
    for (const spec of sweepSpecs(engine, from, count)) {
      const battle = await projectionBattle(engine, {
        battle_id: `sweep/${spec.id}`,
        format_id: GOLDEN_FORMAT,
        seed: spec.seed,
        teams: spec.teams,
        actors: { p1: randomLegalActor(spec.actor_seeds.p1), p2: randomLegalActor(spec.actor_seeds.p2) },
        max_turns: RANDOM_MAX_TURNS,
      }, record);
      const holdsIllusionUser = Object.values(spec.teams).some((team) => team.some((set) => set.ability.toLowerCase() === "illusion"));
      for (const point of battle.points) {
        for (const decision of point.decisions) {
          decisions += 1;
          const id = `${battle.battle_id}/${point.step}/${decision.seat}`;
          const reply = await child.ask({ kind: "check", id, point: pointFrame(battle, point), seat: decision.seat, query: decision.query });
          if (reply.status === "refused") {
            refusalCodes.set(String(reply.code ?? "none"), (refusalCodes.get(String(reply.code ?? "none")) ?? 0) + 1);
            // As the committed gate: a refusal is expected in a battle that holds an Illusion user (an Illusion twin), and in no other.
            if (holdsIllusionUser) illusionRefusals += 1;
            else lines.push(`reducer ${id}: refused ${reply.code ?? "none"}`);
          }
          else if (reply.status !== "equal") {
            const log = battle.channels[decision.seat].slice(0, point.cut[decision.seat]);
            const tag = guardUpMidTurn(log, reply.differences as Record<string, { column?: string | null }>) ? " [explained: guard-up-mid-turn]" : "";
            lines.push(`reducer ${id}: ${JSON.stringify(reply.differences)}${tag}`);
          }
          else if (reply.canary?.engine !== true || !reply.canary.tensors) lines.push(`reducer ${id}: canary ${JSON.stringify(reply.canary)}`);
        }
      }
    }
    // The counts the version-2 evidence reads: every request, and every refusal by its code (the expected Illusion ones too).
    if (process.env.ARENEON_SWEEP_COUNTS !== undefined) {
      appendFileSync(process.env.ARENEON_SWEEP_COUNTS, `requests ${decisions}\n${[...refusalCodes].map(([code, n]) => `refused ${code} ${n}\n`).join("")}`);
    }
    if (process.env.ARENEON_SWEEP_OUT !== undefined) appendFileSync(process.env.ARENEON_SWEEP_OUT, lines.map((l) => `${l}\n`).join(""));
    console.log(`sweep ${from}+${count}: ${decisions} requests, ${illusionRefusals} Illusion refusals, ${lines.length} differences or refusals, first:\n${lines.slice(0, 20).join("\n")}`);
    // with an output file the merge job reads the differences and decides (`scripts/sweep_explained.py`)
    if (process.env.ARENEON_SWEEP_OUT === undefined) expect(lines).toEqual([]);
  }, CORPUS_TIMEOUT_MS * 2);
});
