// The weighted shadow sample and the shadow check of native games (ADR-031 section 3).
import { LEVEL_2_RULE, shadowSize, withCorpus } from "@areneon/differential";
import { beforeAll, describe, expect, it } from "vitest";
import { freshExercised, gameWeight, MAX_WEIGHT, recordedBattleBackend, REFERENCE_LIMIT, runShadow, ShadowError, shadowCorpusId, THIN_EXERCISED, weightedShadowSample } from "../src/index.ts";
import type { BackendAdmission } from "@areneon/differential";
import type { BattleTrace } from "@areneon/differential/battle";
import { BACKEND, classes, echo, entitiesOf, ledgerOf, reportOf, sample, traceNamed } from "./shadow-support.ts";

let ledger: BackendAdmission;
beforeAll(() => {
  ledger = ledgerOf([
    { count: 5000, entities: ["species:common", "move:common"] },
    { count: 25, entities: ["species:rare", "move:rare"] },
  ]);
});

describe("a game's weight", () => {
  const seen = new Map([["move:common", 5000], ["move:rare", 25], ["move:new", 0]]);
  it("is 1 for well-evidenced entities and grows with the shortfall of the thin ones", () => {
    expect(gameWeight(["move:common"], seen)).toBe(1);
    expect(gameWeight(["move:rare"], seen)).toBe(1 + THIN_EXERCISED - 25);
    expect(gameWeight(["move:new", "move:rare"], seen)).toBe(1 + THIN_EXERCISED + (THIN_EXERCISED - 25));
  });
  it("counts an entity once, treats an unseen one as no evidence and is capped", () => {
    expect(gameWeight(["move:rare", "move:rare"], seen)).toBe(1 + THIN_EXERCISED - 25);
    expect(gameWeight(["move:unknown"], seen)).toBe(1 + THIN_EXERCISED);
    expect(gameWeight(Array.from({ length: 20_000 }, (_, i) => `x:${i}`), seen)).toBe(MAX_WEIGHT);
  });
});

describe("the weighted bottom-k sample", () => {
  const games = (n: number, thin: number) => Array.from({ length: n }, (_, i) => ({ id: `game-${i}`, entities: i < thin ? ["move:rare", "move:new"] : ["move:common"] }));
  it("takes max(5% of the games, 64), all of them when fewer", () => {
    expect(weightedShadowSample(games(2000, 0), ledger)).toHaveLength(shadowSize(2000, LEVEL_2_RULE));
    expect(shadowSize(2000, LEVEL_2_RULE)).toBe(100);
    expect(weightedShadowSample(games(1000, 0), ledger)).toHaveLength(64);
    expect(weightedShadowSample(games(40, 0), ledger)).toHaveLength(40);
    expect(weightedShadowSample([], ledger)).toEqual([]);
  });
  it("favours games with thin evidence over a uniform draw (50 of 1000 games are thin; uniform would take about 3 of 64)", () => {
    const sampled = weightedShadowSample(games(1000, 50), ledger);
    expect(sampled.filter((id) => Number(id.slice(5)) < 50).length).toBeGreaterThan(20);
  });
  it("is the same whatever order the games come in, and gives them in game order", () => {
    const list = games(500, 20);
    const reversed = [...list].reverse();
    expect([...weightedShadowSample(reversed, ledger)].sort()).toEqual([...weightedShadowSample(list, ledger)].sort());
    const ids = weightedShadowSample(list, ledger);
    expect(ids).toEqual([...ids].sort((a, b) => Number(a.slice(5)) - Number(b.slice(5))));
  });
  it("breaks a tie of equal keys and weights by position, and counts an entity the fresh corpus never saw as no evidence", async () => {
    const twins = [{ id: "same", entities: ["move:common"] }, { id: "same", entities: ["move:common"] }, { id: "other", entities: ["move:common"] }];
    expect(weightedShadowSample(twins, ledger, { share_ppm: 0, min: 2 }).length).toBe(2);
    const report = await reportOf(ledger, 1, 1, "differs");
    const grown = withCorpus(ledger, report.tally);
    expect(freshExercised(grown).get("species:venusaur")).toBe(0);
    expect(freshExercised(grown).get("move:common")).toBe(5000);
  });
  it("does not depend on the games' entities when every weight is equal", () => {
    expect(weightedShadowSample(games(500, 0), ledger)).toEqual(weightedShadowSample(games(500, 0).map((g) => ({ ...g, entities: ["move:common", "species:common"] })), ledger));
  });
});

describe("the shadow check", () => {
  it("replays the sample it is given instead of drawing one, in the games' order, and refuses one that is not of its games", async () => {
    const traces = new Map(["game-1", "game-5", "game-9"].map((id) => [id, traceNamed(id)]));
    const input = {
      generation: 7,
      attempt: 1,
      plan_hash: "8".repeat(64),
      games: [...traces].map(([id, trace]) => ({ id, entities: entitiesOf(trace) })),
      ledger,
      classes,
      replay: (id: string) => Promise.resolve(traces.get(id) as BattleTrace),
      recorded: (id: string) => echo(traces.get(id) as BattleTrace),
      backend_commit: BACKEND.backend_commit,
    };
    expect((await runShadow(input))?.sample).toEqual(["game-1", "game-5", "game-9"]);
    expect(await runShadow({ ...input, sample: ["game-9", "game-1"] })).toMatchObject({ sample: ["game-1", "game-9"], battles: 2, differences: [] });
    expect(await runShadow({ ...input, sample: [] })).toMatchObject({ sample: [], battles: 0, steps: 0 });
    await expect(runShadow({ ...input, sample: ["game-2"] })).rejects.toThrow("the given shadow sample names a game that is not among the native games");
    await expect(runShadow({ ...input, sample: ["game-1", "game-1"] })).rejects.toThrow("the given shadow sample names a game twice");
  });
  it("compares every step of a sampled game and tallies them as a shadow corpus the ledger can take", async () => {
    const report = await reportOf(ledger, 7, 1, "equal");
    expect(report).toMatchObject({ generation: 7, attempt: 1, sample: ["g7"], differences: [], reference_limit: [], battles: 1, steps: 2 });
    expect(report.tally.spec).toMatchObject({ id: shadowCorpusId(7, 1), kind: "shadow", battles: 1 });
    expect(report.tally.items).toBe(2);
    expect(shadowCorpusId(7, 1)).toBe("shadow-g000007-a001");
  });
  it("reports the first difference of a battle with its kind and puts the differing step's entities in the tally", async () => {
    const report = await reportOf(ledger, 7, 1, "differs");
    expect(report.differences).toHaveLength(1);
    expect(report.differences[0]).toMatchObject({ battle_id: "g7", kind: "draws", step: 0 });
    expect([...report.tally.entities.values()].some((e) => e.differing > 0)).toBe(true);
  });
  it("does not compare a game the pinned reference cannot replay: it is one item of its own with all its entities", async () => {
    const report = await reportOf(ledger, 7, 1, "limit");
    expect(report.reference_limit).toEqual(["g7"]);
    expect(report.differences).toEqual([]);
    expect(report.tally.items).toBe(1);
    expect(report.battles).toBe(1);
    for (const id of entitiesOf(traceNamed("g7"))) expect(report.tally.entities.get(id)?.differing).toBe(1);
  });
  it("checks nothing without native games, and refuses a replay of another battle", async () => {
    const base = { generation: 1, attempt: 1, plan_hash: "8".repeat(64), ledger, classes, recorded: () => [], backend_commit: BACKEND.backend_commit };
    expect(await runShadow({ ...base, games: [], replay: async () => REFERENCE_LIMIT })).toBeNull();
    await expect(runShadow({ ...base, games: [{ id: "a", entities: [] }], replay: async () => traceNamed("b") })).rejects.toThrow(ShadowError);
  });
  it("refuses two native games with one id (their recordings could not be told apart)", async () => {
    const trace = traceNamed("g1");
    const game = { id: "g1", entities: entitiesOf(trace) };
    await expect(runShadow({ generation: 1, attempt: 1, plan_hash: "8".repeat(64), games: [game, game], ledger, classes, replay: async () => trace, recorded: () => echo(trace), backend_commit: BACKEND.backend_commit })).rejects.toThrow("distinct ids");
  });
  it("takes the recording as it is: a missing step is a refusal, not a pass", async () => {
    const trace = traceNamed("g1");
    const report = await runShadow({ generation: 1, attempt: 1, plan_hash: "8".repeat(64), games: [{ id: "g1", entities: entitiesOf(trace) }], ledger, classes, replay: async () => trace, recorded: () => echo(trace).slice(0, 1), backend_commit: BACKEND.backend_commit });
    expect(report?.differences[0]).toMatchObject({ kind: "refusal", step: 1 });
  });
});

describe("the recording as a backend", () => {
  it("answers each battle's steps in order, once, and does not read a step twice", () => {
    const trace = sample("minimal");
    const backend = recordedBattleBackend(new Map([[trace.battle_id, echo(trace)]]), BACKEND);
    expect(backend).toMatchObject({ id: "recorded-native", backend_commit: BACKEND.backend_commit });
    const started = backend.start([{ battle_id: trace.battle_id, format_id: trace.format_id, seed: trace.seed, teams: trace.teams, draws: [] }]);
    expect(started[0]).toMatchObject({ ok: true });
    expect(backend.step([{ handle: trace.battle_id, actions: [], draws: [] }])[0]).toMatchObject({ ok: true });
    expect(backend.step([{ handle: trace.battle_id, actions: [], draws: [] }])[0]).toMatchObject({ ok: false });
    expect(backend.step([{ handle: "unknown", actions: [], draws: [] }])[0]).toMatchObject({ ok: false });
    backend.release([trace.battle_id]);
  });
});
