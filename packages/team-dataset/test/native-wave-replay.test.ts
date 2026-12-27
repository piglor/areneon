// The shadow steps of the wave path by native re-simulation (ADR-032 erratum proposed in docs/architecture/native-loop.md): a wave record without steps is
// replayed on the native engine in natural mode from its choices, only for a game the shadow samples, and the replayed channels must equal the record's.
import type { BattleBackend, BattleStepOutput } from "@areneon/differential/battle";
import { teamEntities } from "@areneon/differential/battle";
import { playBackendGame, runShadow } from "@areneon/native-engine-bridge";
import { type Actor, actorRule, CloneJudge, replayActor, GOLDEN_FORMAT, type GamePlan, loadEngine, type NativeGameRecord, type PokemonSet, readTrainingRunConfig, recordBattleTrace, showdownBattleBackend, trainingTeamPool } from "@areneon/showdown-bridge";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { beforeAll, describe, expect, it, vi } from "vitest";
import { classes, ledgerOf } from "../../native-engine-bridge/test/shadow-support.ts";
import { firstReplayDifference, type WaveEvent, type WaveHost, WaveHostError, waveBackend } from "../src/native-wave-host.ts";
import { activeFormatSample } from "@areneon/showdown-bridge";
import { withForcedLists } from "./support/listed-record.ts";

const engine = loadEngine();
const config = readTrainingRunConfig(activeFormatSample(JSON.parse(readFileSync(fileURLToPath(new URL("../../../fixtures/contracts/v1/training-run-config/valid/tiny.json", import.meta.url)), "utf8"))) as object);
const pool = trainingTeamPool(engine, config.generation.excluded_abilities);
const first: Actor = (request) => actorRule({ choices: request.legal?.choices ?? [], pending: request.legal?.pending ?? [] });
const showdown = (): BattleBackend => showdownBattleBackend(engine) as unknown as BattleBackend;
const CTX = { generation: 1, attempt: 1, ledger_hash: "a".repeat(64) };
const entry: GamePlan = { game: 4, seed: "sodium,00000000000000000000000000000009", teams: { p1: 2, p2: 3 }, opponent: "self", policy_seat: "both", baseline_seed: 0 };
let played: Awaited<ReturnType<typeof playBackendGame>>;
beforeAll(async () => {
  played = await playBackendGame({ engine, backend: showdown(), battle_id: "game-4", format_id: GOLDEN_FORMAT, seed: entry.seed, teams: { p1: pool.teams[2] as PokemonSet[], p2: pool.teams[3] as PokemonSet[] }, actors: { p1: first, p2: first }, plan_index: 4, team_indices: { p1: 2, p2: 3 }, attempt: 1, ledger_hash: CTX.ledger_hash, max_turns: 300 });
}, 120_000);

const hostOf = (record: NativeGameRecord, steps?: BattleStepOutput[]): WaveHost => ({
  async *play(): AsyncGenerator<WaveEvent> {
    yield { kind: "record", record: withForcedLists(record), ...(steps === undefined ? {} : { steps }) } as WaveEvent;
    yield { kind: "done", games: 1 };
  },
  close: () => Promise.resolve(),
});
const backendOf = (host: WaveHost, natural?: () => BattleBackend, yields?: boolean) =>
  waveBackend({ ...(yields === undefined ? {} : { yields }), host, engine, format_id: GOLDEN_FORMAT, teams: pool.teams, team_hashes: pool.hashes, sampling: { mode: "sample", temperature_ppm: 1_000_000, truncation_min_ppm: 0 }, inference_env_path: "inference-env.json", max_turns: 300, backend_commit: "c".repeat(40), policy_id: "policy:x", threads: 1, forced: showdown, ...(natural === undefined ? {} : { natural }) });
const drain = async (backend: ReturnType<typeof backendOf>): Promise<void> => {
  for await (const _ of backend.play([entry], null as never, CTX)) void _;
};

describe("a wave record without steps", () => {
  it("is shadow-checked from the native replay of its choices, and unsampled games never replay", async () => {
    let opened = 0;
    const backend = backendOf(hostOf(played.record as NativeGameRecord), () => (opened += 1, showdown()));
    await drain(backend);
    expect(opened).toBe(0);
    expect(() => backend.steps("game-4")).toThrow(WaveHostError);
    const trace = await recordBattleTrace(engine, { battle_id: "game-4", format_id: GOLDEN_FORMAT, seed: entry.seed, teams: { p1: pool.teams[2] as PokemonSet[], p2: pool.teams[3] as PokemonSet[] }, actors: { p1: first, p2: first }, max_turns: 300 });
    const report = await runShadow({ generation: 1, attempt: 1, plan_hash: "8".repeat(64), games: [{ id: "game-4", entities: teamEntities(trace.trace as never) }], ledger: ledgerOf([{ count: 30, entities: ["species:x"] }]), classes, replay: (id) => backend.replay(id), recorded: (id) => backend.steps(id), backend_commit: "c".repeat(40) });
    expect(report?.differences).toEqual([]);
    expect(report?.sample).toEqual(["game-4"]);
    expect(opened).toBe(1);
    expect(backend.steps("game-4")).toEqual(played.steps);
    await backend.close();
  }, 120_000);

  it("gives the event loop a turn before each choice when it is asked to, and replays the same game", async () => {
    const replayed = async (yields: boolean): Promise<{ turns: number; trace: string; steps: BattleStepOutput[] }> => {
      const backend = backendOf(hostOf(played.record as NativeGameRecord), showdown, yields);
      await drain(backend);
      let turns = 0;
      let open = true;
      const count = (): void => {
        turns += 1;
        if (open) setImmediate(count);
      };
      setImmediate(count);
      const trace = JSON.stringify(await backend.replay("game-4"));
      open = false;
      const steps = [...backend.steps("game-4")];
      await backend.close();
      return { turns, trace, steps };
    };
    const [held, giving] = [await replayed(false), await replayed(true)];
    expect(giving.trace).toBe(held.trace);
    expect(giving.steps).toEqual(held.steps);
    const requests = Math.max(...(played.record as NativeGameRecord).choices.map((c) => c.request_seq));
    // Both replays of the game (on Showdown and on the native engine) give a turn at each request.
    expect(giving.turns).toBeGreaterThanOrEqual(2 * requests);
    expect(held.turns).toBeLessThan(requests);
  }, 120_000);

  it("fails closed when a replayed channel differs from the record's", async () => {
    const tampered = structuredClone(played.record as NativeGameRecord);
    tampered.channels.p2 = [...tampered.channels.p2.slice(0, -1), "|tampered|"];
    const backend = backendOf(hostOf(tampered), showdown);
    await drain(backend);
    await expect(backend.replay("game-4")).rejects.toThrow(/does not reproduce its channels and request hashes \(game 4, p2 channel line \d+ of \d+ recorded and \d+ replayed lines: recorded \|tampered, replayed \S+, first difference at character \d+, \d+ lines differ\)/);
  }, 120_000);

  it("names the first difference of two records, a request hash included, and nothing when they agree", () => {
    const record = { channels: { p1: ["|a|x", "|request|{}"], p2: ["|b|y"] }, request_hashes: { p1: ["h1", "h2"], p2: ["h3"] } };
    expect(firstReplayDifference(record, structuredClone(record))).toBeNull();
    expect(firstReplayDifference(record, { ...record, request_hashes: { p1: ["h1"], p2: ["h3"] } })).toBe("p1 request hash 1 of 2 recorded and 1 replayed");
    expect(firstReplayDifference(record, { ...record, channels: { p1: ["|a|x"], p2: ["|b|y"] } })).toBe("p1 channel line 1 of 2 recorded and 1 replayed lines: recorded |request, replayed (none), first difference at character 0, 1 lines differ");
    expect(firstReplayDifference(record, { ...record, channels: { p1: ["|a|x", "|request|{}"], p2: ["|b|z"] } })).toContain("p2 channel line 0 of 1 recorded and 1 replayed lines: recorded |b, replayed |b, first difference at character 3, 1 lines differ");
  });

  it("fails closed when no native backend was given", async () => {
    const backend = backendOf(hostOf(played.record as NativeGameRecord));
    await drain(backend);
    await expect(backend.replay("game-4")).rejects.toThrow(WaveHostError);
  }, 120_000);
});

describe("a wave record that carries steps", () => {
  it("keeps them, with no replay on the native engine", async () => {
    let opened = 0;
    const backend = backendOf(hostOf(played.record as NativeGameRecord, played.steps), () => (opened += 1, showdown()));
    await drain(backend);
    await backend.replay("game-4");
    expect(backend.steps("game-4")).toEqual(played.steps);
    expect(opened).toBe(0);
  }, 120_000);
});

describe("the shadow's Showdown replay", () => {
  // A seat that tries a pending candidate whenever one is offered, so the game holds hidden verdicts for a judge to produce.
  const pendingFirst: Actor = (request) => actorRule({ choices: request.legal?.pending.length ? request.legal.pending : (request.legal?.choices ?? []), pending: [] });
  it("judges each request once (the trace's judge), not a second time in the runner", async () => {
    const pending = await playBackendGame({ engine, backend: showdown(), battle_id: "game-4", format_id: GOLDEN_FORMAT, seed: entry.seed, teams: { p1: pool.teams[2] as PokemonSet[], p2: pool.teams[3] as PokemonSet[] }, actors: { p1: pendingFirst, p2: pendingFirst }, plan_index: 4, team_indices: { p1: 2, p2: 3 }, attempt: 1, ledger_hash: CTX.ledger_hash, max_turns: 300 });
    const record = pending.record as NativeGameRecord;
    const spec = { battle_id: "game-4", format_id: GOLDEN_FORMAT, seed: entry.seed, teams: { p1: pool.teams[2] as PokemonSet[], p2: pool.teams[3] as PokemonSet[] }, actors: { p1: replayActor(record.choices as never, "p1"), p2: replayActor(record.choices as never, "p2") }, max_turns: 300 };
    const judge = vi.spyOn(CloneJudge.prototype, "judge");
    const both = await recordBattleTrace(engine, spec);
    const judgedTwice = judge.mock.calls.length;
    judge.mockClear();
    const backend = backendOf(hostOf(record, pending.steps), showdown);
    await drain(backend);
    const trace = await backend.replay("game-4");
    const judgedOnce = judge.mock.calls.length;
    judge.mockRestore();
    expect(judgedTwice).toBeGreaterThan(0);
    expect(judgedOnce * 2).toBeLessThanOrEqual(judgedTwice + 1);
    expect(judgedOnce).toBeLessThan(judgedTwice);
    expect(JSON.stringify(trace)).toBe(JSON.stringify(both.trace));
  }, 120_000);
});
