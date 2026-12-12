// The wave request as the wire protocol of a real host process (ADR-032 section 7, M-C MC-7): the committed fixture round-trips, a request is closed and
// versioned, and it refuses what a host cannot rebuild safely (no teams, a team the entries do not use, an unknown seat code, an unknown format).
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { loadEngine, type GamePlan, trainingTeamPool } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { buildWaveRequest, parseWaveRequest, WAVE_REQUEST_FORMAT, WaveRequestError, type WaveRequest } from "../src/native-wave-request.ts";

const FIXTURE = fileURLToPath(new URL("../../../fixtures/native-loop/wave-request.json", import.meta.url));
const fixture = (): Record<string, unknown> => JSON.parse(readFileSync(FIXTURE, "utf8")) as Record<string, unknown>;
const engine = loadEngine();

const plan = (pool: { teams: unknown[] }): GamePlan[] => [
  { game: 0, seed: `sodium,${"0".repeat(31)}1`, teams: { p1: 0, p2: 1 }, opponent: "self", policy_seat: "both", baseline_seed: 0 },
  { game: 1, seed: `sodium,${"0".repeat(31)}2`, teams: { p1: 2, p2: 0 }, opponent: { actor: "actor-rule", policy_id: "baseline:actor-rule" }, policy_seat: "p2", baseline_seed: 4_000_000_001 },
  { game: 2, seed: `sodium,${"0".repeat(31)}3`, teams: { p1: 1, p2: pool.teams.length > 3 ? 3 : 2 }, opponent: { actor: "random-legal", policy_id: "baseline:random-legal" }, policy_seat: "p1", baseline_seed: 17 },
];

describe("the wave request", () => {
  it("round-trips the committed fixture, and builds it from a pool and a plan", () => {
    const text = readFileSync(FIXTURE, "utf8");
    const parsed = parseWaveRequest(JSON.parse(text));
    expect(parsed.request_format).toBe(WAVE_REQUEST_FORMAT);
    expect(JSON.parse(JSON.stringify(parsed))).toEqual(JSON.parse(text));
    const pool = trainingTeamPool(engine, []);
    const built = buildWaveRequest({
      engine,
      teams: pool.teams,
      team_hashes: pool.hashes,
      plan: plan(pool),
      ctx: { generation: 3, attempt: 2, ledger_hash: "l".repeat(64) },
      policy_id: `policy:${"c".repeat(64)}`,
      threads: 16,
      sampling: { mode: "sample", temperature_ppm: 500_000, truncation_min_ppm: 20_000 },
      inference_env_path: "generations/0003/inference-env.json",
    });
    expect(built).toEqual(parsed);
    expect(built.teams.map((t) => t.index)).toEqual([...new Set(built.entries.flatMap((e) => [e.teams.p1, e.teams.p2]))].sort((a, b) => a - b));
    expect(built.entries.map((e) => e.seats)).toEqual([{ p1: 0, p2: 0 }, { p1: 1, p2: 0 }, { p1: 0, p2: 2 }]);
  });

  it("refuses a request without teams, with a team no entry uses, or an entry whose team is missing", () => {
    const base = fixture();
    const { teams: _gone, ...without } = base;
    expect(() => parseWaveRequest(without)).toThrow(WaveRequestError);
    expect(() => parseWaveRequest({ ...base, teams: [] })).toThrow(/teams/);
    const teams = base.teams as { index: number }[];
    expect(() => parseWaveRequest({ ...base, teams: teams.slice(1) })).toThrow(/team/);
    expect(() => parseWaveRequest({ ...base, teams: [...teams, { ...teams[0], index: 99 }] })).toThrow(/no entry uses/);
  });

  it("refuses a seat code that is not policy, actor-rule or random-legal, and a damage-aware seat when building", () => {
    const base = fixture() as unknown as WaveRequest;
    for (const bad of [3, -1, 1.5, "0"]) {
      const entries = base.entries.map((e, i) => (i === 1 ? { ...e, seats: { ...e.seats, p1: bad } } : e));
      expect(() => parseWaveRequest({ ...base, entries })).toThrow(/seat code/);
    }
    const pool = trainingTeamPool(engine, []);
    const damage: GamePlan[] = [{ game: 0, seed: "s", teams: { p1: 0, p2: 1 }, opponent: { actor: "damage-aware", policy_id: "x" }, policy_seat: "p1", baseline_seed: 1 }];
    expect(() => buildWaveRequest({ engine, teams: pool.teams, team_hashes: pool.hashes, plan: damage, ctx: { generation: 1, attempt: 1, ledger_hash: "l" }, policy_id: "p", threads: 1, sampling: { mode: "argmax", temperature_ppm: 1_000_000, truncation_min_ppm: 0 }, inference_env_path: "e.json" })).toThrow(/seat code/);
  });

  it("refuses an unknown or absent request format, an unknown field, and non-integer numbers", () => {
    const base = fixture();
    expect(() => parseWaveRequest({ ...base, request_format: "wave-request/2" })).toThrow(/request_format/);
    const { request_format: _f, ...unversioned } = base;
    expect(() => parseWaveRequest(unversioned)).toThrow(/request_format/);
    expect(() => parseWaveRequest({ ...base, extra: 1 })).toThrow(/unknown field/);
    expect(() => parseWaveRequest({ ...base, threads: 1.5 })).toThrow(/threads/);
    expect(() => parseWaveRequest({ ...base, threads: 0 })).toThrow(/threads/);
    expect(() => parseWaveRequest({ ...base, sampling: { mode: "sample", temperature_ppm: 0, truncation_min_ppm: 0 } })).toThrow(/sampling/);
    expect(() => parseWaveRequest({ ...base, sampling: { mode: "argmax", temperature_ppm: 500_000, truncation_min_ppm: 0 } })).toThrow(/sampling/);
    expect(() => parseWaveRequest({ ...base, inference_env_path: "" })).toThrow(/inference_env_path/);
    expect(() => parseWaveRequest(null)).toThrow(WaveRequestError);
  });
});
