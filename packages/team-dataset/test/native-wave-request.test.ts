// The wave request as the wire protocol of a real host process (ADR-032 section 7, M-C MC-7): the committed fixture round-trips, a request is closed and
// versioned, and it refuses what a host cannot rebuild safely (no teams, a team the entries do not use, an unknown seat code, an unknown format).
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { loadEngine, type GamePlan, trainingTeamPool } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { selfEntry, stubEngine, stubHashes, stubTeams, SAMPLING } from "./support/wave-pool.ts";
import { buildWaveRequest, parseWaveRequest, seatCodes, WAVE_REQUEST_FORMAT, WaveRequestError, type WaveRequest } from "../src/native-wave-request.ts";

const FIXTURE = fileURLToPath(new URL("../../../fixtures/native-loop/wave-request.json", import.meta.url));
const fixture = (): Record<string, unknown> => JSON.parse(readFileSync(FIXTURE, "utf8")) as Record<string, unknown>;
const engine = loadEngine();

const plan = (pool: { teams: readonly unknown[] }): GamePlan[] => [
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

  it("carries max_turns when given and is byte for byte the old request when it is absent", () => {
    const text = readFileSync(FIXTURE, "utf8");
    const base = fixture();
    expect("max_turns" in base).toBe(false);
    expect("max_turns" in parseWaveRequest(base)).toBe(false);
    expect(JSON.stringify(parseWaveRequest(base))).toBe(JSON.stringify(JSON.parse(text)));
    expect(parseWaveRequest({ ...base, max_turns: 6 }).max_turns).toBe(6);
    for (const bad of [0, -1, 1.5, "6", null, 2 ** 32]) expect(() => parseWaveRequest({ ...base, max_turns: bad })).toThrow(/max_turns/);
    const common = { engine: stubEngine, teams: stubTeams, team_hashes: stubHashes, ctx: { generation: 1, attempt: 1, ledger_hash: "l" }, policy_id: "p", threads: 1, sampling: SAMPLING, inference_env_path: "e.json", plan: [selfEntry(0)] };
    expect(buildWaveRequest({ ...common, max_turns: 6 }).max_turns).toBe(6);
    expect("max_turns" in buildWaveRequest(common)).toBe(false);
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

  it("refuses a seat code that is not policy, actor-rule, random-legal or damage-aware, and a damage-aware baseline that is not v3 when building", () => {
    const base = fixture() as unknown as WaveRequest;
    for (const bad of [4, -1, 1.5, "0"]) {
      const entries = base.entries.map((e, i) => (i === 1 ? { ...e, seats: { ...e.seats, p1: bad } } : e));
      expect(() => parseWaveRequest({ ...base, entries })).toThrow(/seat code/);
    }
    const pool = trainingTeamPool(engine, []);
    const damage: GamePlan[] = [{ game: 0, seed: "s", teams: { p1: 0, p2: 1 }, opponent: { actor: "damage-aware", policy_id: "damage-aware@v1" }, policy_seat: "p1", baseline_seed: 1 }];
    expect(() => buildWaveRequest({ engine, teams: pool.teams, team_hashes: pool.hashes, plan: damage, ctx: { generation: 1, attempt: 1, ledger_hash: "l" }, policy_id: "p", threads: 1, sampling: { mode: "argmax", temperature_ppm: 1_000_000, truncation_min_ppm: 0 }, inference_env_path: "e.json" })).toThrow(/seat code/);
  });

  it("seats the native damage-aware@v3 on seat code 3 and carries nothing of its admission (the host checks the record)", () => {
    const base = fixture() as unknown as WaveRequest;
    const entries = base.entries.map((e, i) => (i === 1 ? { ...e, seats: { ...e.seats, p2: 3 } } : e));
    expect(parseWaveRequest({ ...base, entries }).entries[1]?.seats.p2).toBe(3);
    const v3: GamePlan = { game: 0, seed: "s", teams: { p1: 0, p2: 1 }, opponent: { actor: "damage-aware", policy_id: "damage-aware@v3" }, policy_seat: "p1", baseline_seed: 1 };
    expect(seatCodes(v3)).toEqual({ p1: 0, p2: 3 });
    expect(seatCodes({ ...v3, policy_seat: "p2" })).toEqual({ p1: 3, p2: 0 });
    // absent keeps every byte: the committed fixture holds no seat 3 and no admission field
    expect(JSON.stringify(base)).not.toMatch(/admission/);
    expect(base.entries.flatMap((e) => [e.seats.p1, e.seats.p2])).not.toContain(3);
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

  it("refuses what a plan entry or a request has no way to say", () => {
    const base = fixture() as unknown as WaveRequest;
    const common = { engine: stubEngine, teams: stubTeams, team_hashes: stubHashes, ctx: { generation: 1, attempt: 1, ledger_hash: "l" }, policy_id: "p", threads: 1, sampling: SAMPLING, inference_env_path: "e.json" };
    const baseline = { actor: "actor-rule" as const, policy_id: "x" };
    expect(() => buildWaveRequest({ ...common, plan: [selfEntry(0, { p1: 0, p2: 1000 })] })).toThrow(/outside the pool/);
    expect(() => buildWaveRequest({ ...common, plan: [{ ...selfEntry(0), opponent: baseline, policy_seat: "both" }] })).toThrow(/one seat/);
    expect(seatCodes({ ...selfEntry(0), opponent: baseline, policy_seat: "p1" })).toEqual({ p1: 0, p2: 1 });
    // an entry of a run with sheet_regimes has seats like any other; a baseline game is never open
    expect(seatCodes({ ...selfEntry(0), format_id: "open" })).toEqual({ p1: 0, p2: 0 });
    expect(() => buildWaveRequest({ ...common, open_format: "open", plan: [{ ...selfEntry(0), opponent: baseline, policy_seat: "p1", format_id: "open" }] })).toThrow(/closed format only/);
    expect(buildWaveRequest({ ...common, plan: [] }).teams).toEqual([]);
    expect(() => parseWaveRequest({ ...base, teams: [], entries: base.entries })).toThrow(/carries the teams/);
    expect(() => parseWaveRequest({ ...base, entries: "x" })).toThrow(/entries/);
    expect(() => parseWaveRequest({ ...base, generation: -1 })).toThrow(/generation/);
    expect(() => parseWaveRequest({ ...base, ledger_hash: "" })).toThrow(/ledger_hash/);
    expect(() => parseWaveRequest({ ...base, sampling: 3 })).toThrow(/sampling/);
    expect(() => parseWaveRequest({ ...base, sampling: { ...base.sampling, extra: 1 } })).toThrow(/unknown field/);
    const team = base.teams[0] as WaveRequest["teams"][number];
    expect(() => parseWaveRequest({ ...base, teams: [3, ...base.teams.slice(1)] })).toThrow(/team/);
    expect(() => parseWaveRequest({ ...base, teams: [{ ...team, sets: [] }, ...base.teams.slice(1)] })).toThrow(/team/);
    expect(() => parseWaveRequest({ ...base, teams: [team, team] })).toThrow(/sorted/);
    const entry = base.entries[0] as WaveRequest["entries"][number];
    for (const bad of [4, { ...entry, game: -1 }, { ...entry, baseline_seed: 2 ** 32 }, { ...entry, teams: 1 }, { ...entry, teams: { ...entry.teams, p1: 99 } }, { ...entry, seats: { p1: 0 } }]) {
      expect(() => parseWaveRequest({ ...base, entries: [bad] })).toThrow(WaveRequestError);
    }
  });

  it("marks the entries of the open format `regime: open`, and leaves every other entry byte for byte what it was", () => {
    const common = { engine: stubEngine, teams: stubTeams, team_hashes: stubHashes, ctx: { generation: 1, attempt: 1, ledger_hash: "l" }, policy_id: "p", threads: 1, sampling: SAMPLING, inference_env_path: "e.json" };
    const closedFirst = { ...selfEntry(0), format_id: "closed" };
    const openSecond = { ...selfEntry(1), format_id: "open" };
    const closedOnly = buildWaveRequest({ ...common, plan: [selfEntry(0), selfEntry(1)] });
    expect(closedOnly.entries.every((e) => !("regime" in e))).toBe(true);
    const mixed = buildWaveRequest({ ...common, open_format: "open", plan: [closedFirst, openSecond] });
    expect(mixed.entries.map((e) => e.regime)).toEqual([undefined, "open"]);
    expect(JSON.stringify(mixed.entries[0])).toBe(JSON.stringify(closedOnly.entries[0]));
    expect(parseWaveRequest(JSON.parse(JSON.stringify(mixed)))).toEqual(mixed);
    // a shard keeps the regime of each of its entries
    const base = fixture() as unknown as WaveRequest;
    const entry = base.entries[0] as WaveRequest["entries"][number];
    expect(parseWaveRequest({ ...base, entries: [{ ...entry, regime: "open" }, ...base.entries.slice(1)] }).entries[0]?.regime).toBe("open");
    for (const bad of ["closed", "", 1, null]) expect(() => parseWaveRequest({ ...base, entries: [{ ...entry, regime: bad }] })).toThrow(/regime is open/);
  });
});
