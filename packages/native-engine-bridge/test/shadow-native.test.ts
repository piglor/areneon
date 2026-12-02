// The shadow check on games the native engine really played (ADR-031 section 3): Showdown's recorded battles are played on the native
// backend, its step outputs are what the shadow compares with Showdown's replay; an agreeing recording passes and a doctored one is
// caught and revokes the entities of its item. Skipped without the built module (the `ninjask` CI job requires it).
import type { BattleStepOutput, BattleTrace } from "@areneon/differential/battle";
import { teamEntities } from "@areneon/differential/battle";
import { committedBattles, recordBattleTrace } from "@areneon/showdown-bridge";
import { beforeAll, describe, expect, it } from "vitest";
import { afterShadow, newStanding, nativeBattleBackend, runShadow, weightedShadowSample } from "../src/index.ts";
import { classes, ledgerOf } from "./shadow-support.ts";
import { COMMIT, engine, HAVE_NATIVE, nativeCommand, PYTHON_MESSAGE, PYTHON_OK, REQUIRED } from "./support.ts";

it("has the built module when it is required", () => {
  if (REQUIRED) expect(PYTHON_OK, PYTHON_MESSAGE).toBe(true);
  if (REQUIRED) expect(HAVE_NATIVE).toBe(true);
});

const run = HAVE_NATIVE ? describe : describe.skip;

run("the shadow check on native games", () => {
  const traces: BattleTrace[] = [];
  const recorded = new Map<string, BattleStepOutput[]>();
  beforeAll(async () => {
    for (const { spec } of committedBattles(["random"]).slice(0, 6)) traces.push((await recordBattleTrace(engine, spec)).trace as unknown as BattleTrace);
    const backend = nativeBattleBackend(engine, { command: nativeCommand(), backend_commit: COMMIT });
    try {
      for (const trace of traces) {
        const start = backend.start([{ battle_id: trace.battle_id, format_id: trace.format_id, seed: trace.seed, teams: trace.teams, draws: [] }])[0];
        if (start?.ok !== true) throw new Error("the native engine did not start a recorded battle");
        const outs = [start.result.output];
        for (const step of trace.steps.slice(1)) {
          const out = backend.step([{ handle: start.result.handle, actions: step.actions, draws: [] }])[0];
          if (out?.ok !== true) throw new Error("the native engine refused a recorded step");
          outs.push(out.result);
        }
        recorded.set(trace.battle_id, outs);
      }
    } finally {
      backend.close();
    }
  }, 600_000);

  const games = () => traces.map((t) => ({ id: t.battle_id, entities: teamEntities(t) }));
  const input = (ledger: ReturnType<typeof ledgerOf>, recording: (id: string) => readonly BattleStepOutput[]) => ({
    generation: 3,
    attempt: 1,
    plan_hash: "8".repeat(64),
    games: games(),
    ledger,
    classes,
    replay: async (id: string) => traces.find((t) => t.battle_id === id) as BattleTrace,
    recorded: recording,
    backend_commit: COMMIT,
  });

  it("passes games the native engine played as Showdown does", async () => {
    const ledger = ledgerOf([{ count: 30, entities: ["species:x"] }]);
    const report = await runShadow(input(ledger, (id) => recorded.get(id) as BattleStepOutput[]));
    expect(report?.sample).toEqual(weightedShadowSample(games(), ledger));
    expect(report?.differences).toEqual([]);
    expect(report?.steps).toBeGreaterThan(50);
    expect(afterShadow(newStanding(ledger), { generation: 3, attempt: 1, at: 1, report, entities: games().flatMap((g) => g.entities) }).decision).toEqual({ kind: "commit" });
  });

  it("catches a doctored recording and re-runs the generation under a ledger without those entities", async () => {
    const ledger = ledgerOf([{ count: 30, entities: ["species:x"] }]);
    const doctored = (id: string): readonly BattleStepOutput[] => {
      const steps = structuredClone(recorded.get(id) as BattleStepOutput[]);
      const at = steps.findIndex((s) => s.draws.length > 0);
      if (at >= 0) (steps[at] as BattleStepOutput).draws = [];
      return steps;
    };
    const report = await runShadow(input(ledger, doctored));
    expect(report?.differences.length).toBeGreaterThan(0);
    const out = afterShadow(newStanding(ledger), { generation: 3, attempt: 1, at: 1, report, entities: games().flatMap((g) => g.entities) });
    expect(out.decision).toEqual({ kind: "rerun", attempt: 2 });
    expect(out.standing.events[0]).toMatchObject({ kind: "ledger", cause: "shadow_difference" });
    expect(out.standing.ledger.revoked.length).toBeGreaterThan(0);
  });
});
