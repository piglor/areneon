// The native backend over a wave host (ADR-032 L5a): what crosses the port and every way the host can break its word, each ending the attempt.
import type { GamePlan, NativeForfeit, NativeGameRecord, NativeSkip } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { WaveCounters } from "../src/native-wave-counters.ts";
import { RerouteError } from "../src/refused-games.ts";
import { parseWaveEvent, type WaveEvent, type WaveHost, WaveHostError, waveBackend } from "../src/native-wave-host.ts";
import { fakeWaveHost, recordFor, scriptedHost, stepsFor } from "./support/fake-wave-host.ts";
import { requestOf, selfEntry, waveDefaults } from "./support/wave-pool.ts";

const CTX = { generation: 3, attempt: 2, ledger_hash: "ledger-hash" };
const entries = (count: number): GamePlan[] => Array.from({ length: count }, (_, game) => selfEntry(game + 10, { p1: game, p2: game + 1 }));
const goodRecord = (entry: GamePlan): Record<string, unknown> => recordFor(entry, CTX) as unknown as Record<string, unknown>;
const record = (entry: Pick<GamePlan, "game" | "seed" | "teams">, change: Partial<NativeGameRecord> = {}): WaveEvent => ({ kind: "record", record: { ...recordFor(entry, CTX), ...change }, steps: stepsFor(entry) });
const forfeit = (entry: GamePlan): NativeForfeit => ({ plan_index: entry.game, loser: "p1", winner: "p2", cause: "timeout", request_seq: 3, detail: "x", turns: 2 }) as unknown as NativeForfeit;
const done = (games: number): WaveEvent => ({ kind: "done", games });
const skipped = (entry: Pick<GamePlan, "game">): WaveEvent => ({ kind: "skipped", skipped: { plan_index: entry.game, cause: "reader_capacity" } });
const backendOf = (host: WaveHost, extra: Record<string, unknown> = {}) =>
  waveBackend({ host, format_id: "f", ...waveDefaults, max_turns: 100, backend_commit: "c".repeat(40), policy_id: "policy:x", threads: 7, forced: () => null as never, ...extra });
const collect = async (host: WaveHost, plan: GamePlan[], extra: Record<string, unknown> = {}): Promise<{ items: (NativeGameRecord | NativeForfeit | NativeSkip)[]; backend: ReturnType<typeof backendOf> }> => {
  const backend = backendOf(host, extra);
  const items: (NativeGameRecord | NativeForfeit | NativeSkip)[] = [];
  for await (const item of backend.play(plan, null as never, CTX)) items.push(item as NativeGameRecord | NativeForfeit | NativeSkip);
  return { items, backend };
};

describe("the done line's stats and stages", () => {
  const stages = { engine_ns: 1, reducer_encoder_ns: 2, policy_ns: 3, sampler_ns: 4 };
  it("reach the counters, summed over attempts", async () => {
    const counters = new WaveCounters();
    const plan = entries(2);
    const host = (): WaveHost => scriptedHost((request) => [...request.entries.map((e) => record(plan.find((p) => p.game === e.game) as GamePlan)), { kind: "done", games: 2, stats: { cycles: 4 }, stages }]);
    await collect(host(), plan, { counters });
    await collect(host(), plan, { counters });
    expect(counters.hostReport()).toEqual({ host_stats: { cycles: 8 }, stages: { engine_ns: 2, reducer_encoder_ns: 4, policy_ns: 6, sampler_ns: 8 } });
  });

  it("sum the damage-aware seats' shadow differences and reference errors over reports and attempts, and report none when no seat played", async () => {
    const counters = new WaveCounters();
    const plan = entries(2);
    const seat = (plan_index: number, differences: number, reference_errors: number) => ({ plan_index, seat: "p1" as const, counts: {}, routing: { native: 0, unadmitted: 0, abstained: {} }, shadow: { decisions: 9, differences, reference_errors } });
    const host = (reports: ReturnType<typeof seat>[] | undefined): WaveHost => scriptedHost((request) => [...request.entries.map((e) => record(plan.find((p) => p.game === e.game) as GamePlan)), { kind: "done", games: 2, ...(reports === undefined ? {} : { seat_reports: reports }) }]);
    await collect(host(undefined), plan, { counters });
    expect(counters.hostReport()).toEqual({});
    await collect(host([seat(0, 1, 0), seat(1, 0, 2)]), plan, { counters });
    await collect(host([seat(0, 3, 4)]), plan, { counters });
    expect(counters.hostReport()).toEqual({ seat_shadow: { differences: 4, missing_reports: 0, reference_errors: 6 } });
    const bare = { ...seat(0, 0, 0), shadow: { decisions: 9 } } as unknown as ReturnType<typeof seat>; // a malformed report on purpose
    await expect(collect(host([bare]), plan, { counters })).rejects.toThrow(/names its differences/);
  });

  it("hand a game's damage-aware seat counts to the generation once the attempt has played", async () => {
    const plan = entries(2);
    const seat = (plan_index: number, decisions: number) => ({ plan_index, seat: "p1" as const, counts: { decisions }, routing: { native: 0, unadmitted: 0, abstained: {} }, shadow: { decisions: 9, differences: 0, reference_errors: 0 } });
    const host = (reports: ReturnType<typeof seat>[]): WaveHost => scriptedHost((request) => [...request.entries.map((e) => record(plan.find((p) => p.game === e.game) as GamePlan)), { kind: "done", games: 2, seat_reports: reports }]);
    const { backend } = await collect(host([seat(plan[0]?.game as number, 7)]), plan);
    expect(backend.seat_counts?.(plan[0]?.game as number)).toEqual({ decisions: 7 });
    expect(backend.seat_counts?.(plan[1]?.game as number)).toBeUndefined();
  });

  it("count the damage-aware seats the request seats and report the ones no report came back for (missing evidence is never clean)", async () => {
    const counters = new WaveCounters();
    const plan = entries(2).map((entry) => ({ ...entry, opponent: { actor: "damage-aware", policy_id: "damage-aware@v3" }, policy_seat: "p1" }) as unknown as GamePlan);
    const report = { plan_index: 10, seat: "p2" as const, counts: {}, routing: { native: 0, unadmitted: 0, abstained: {} }, shadow: { decisions: 9, differences: 0, reference_errors: 0 } };
    const host = (reports: unknown[] | undefined): WaveHost => scriptedHost((request) => [...request.entries.map((e) => record(plan.find((p) => p.game === e.game) as GamePlan)), { kind: "done", games: 2, ...(reports === undefined ? {} : { seat_reports: reports }) }] as WaveEvent[]);
    await collect(host(undefined), plan, { counters });
    expect(counters.hostReport()).toEqual({ seat_shadow: { differences: 0, missing_reports: 2, reference_errors: 0 } });
    await collect(host([report, { ...report, plan_index: 11 }]), plan, { counters });
    expect(counters.hostReport()).toEqual({ seat_shadow: { differences: 0, missing_reports: 2, reference_errors: 0 } });
    const full = new WaveCounters();
    await collect(host([report, { ...report, plan_index: 11 }]), plan, { counters: full });
    expect(full.hostReport()).toEqual({ seat_shadow: { differences: 0, missing_reports: 0, reference_errors: 0 } });
  });

  it("are refused when they are not whole numbers under the protocol's names", () => {
    for (const bad of [{ stats: { cycles: 1.5 } }, { stats: { cycles: -1 } }, { stats: { Cycles: 1 } }, { stats: [] }, { stages: { engine_ns: 1 } }, { stages: { ...stages, sampler_ns: -1 } }, { stages: { ...stages, extra_ns: 1 } }, { stages: 3 }, { extra: 1 }]) {
      expect(() => parseWaveEvent({ kind: "done", games: 1, ...bad })).toThrow(WaveHostError);
    }
    expect(parseWaveEvent({ kind: "done", games: 1, stats: {}, stages })).toEqual({ kind: "done", games: 1, stats: {}, stages });
  });

  it("carry the damage-aware seat reports when a seat played, and refuse a malformed one", () => {
    const report = { plan_index: 3, seat: "p2", counts: { decisions: 4 }, routing: { native: 2, unadmitted: 1, abstained: { "move:counter": 1 } }, shadow: { decisions: 4, differences: 0 } };
    expect(parseWaveEvent({ kind: "done", games: 1, seat_reports: [report] })).toEqual({ kind: "done", games: 1, seat_reports: [report] });
    for (const bad of [[{ ...report, seat: "p3" }], [{ ...report, counts: { decisions: 1.5 } }], [{ ...report, routing: { native: 1 } }], [{ ...report, plan_index: -1 }], "none"]) {
      expect(() => parseWaveEvent({ kind: "done", games: 1, seat_reports: bad })).toThrow(WaveHostError);
    }
  });
});

describe("waveBackend", () => {
  it("asks the host for the attempt's entries with the attempt's identity, and hands the records back as the games end", async () => {
    const plan = entries(4);
    const host = scriptedHost((request) => [...request.entries].reverse().map((e) => record(e)).concat(done(4)));
    const requests: unknown[] = [];
    const watched: WaveHost = { play: (request) => (requests.push(request), host.play(request)), close: () => host.close() };
    const { items, backend } = await collect(watched, plan);
    expect(items.map((r) => (r as NativeGameRecord).plan_index)).toEqual([13, 12, 11, 10]);
    // The run config's max_turns is the one the request carries to the host.
    expect(requests).toEqual([{ ...requestOf(plan, CTX, 7), max_turns: 100 }]);
    expect(backend.id(plan[0] as GamePlan)).toBe("game-10");
    expect(backend.has("game-10")).toBe(true);
    expect(backend.steps("game-11")).toEqual(stepsFor(plan[1] as GamePlan));
    expect(backend.backend_commit).toBe("c".repeat(40));
    backend.forget();
    expect(backend.has("game-10")).toBe(false);
  });

  it("yields a forfeit as a forfeit, keeps no steps for it, and counts the samples and the writers' time", async () => {
    const plan = entries(3);
    const counters = new WaveCounters();
    let t = 0;
    const events: WaveEvent[] = [record(plan[0] as GamePlan), { kind: "sample", dt_ms: 4, live: 0, slots: 3, busy: false }, { kind: "forfeit", forfeit: forfeit(plan[1] as GamePlan) }, record(plan[2] as GamePlan), done(3)];
    const { items, backend } = await collect(scriptedHost(events), plan, { counters, now_us: () => (t += 5) });
    expect(items.map((i) => i.plan_index)).toEqual([10, 11, 12]);
    expect("loser" in (items[1] as object)).toBe(true);
    expect(backend.has("game-11")).toBe(false);
    expect(counters.snapshot()).toMatchObject({ samples: 1, play_wall_ms: 4, tail_ms: 4, writer_records: 3, writer_decisions: 10, writer_us: 15 });
  });

  it("times the writers on the default clock too", async () => {
    const counters = new WaveCounters();
    await collect(fakeWaveHost({ mode: "off" }), entries(3), { counters });
    expect(counters.snapshot()).toMatchObject({ writer_records: 3, samples: expect.any(Number) as number });
  });

  it("fails closed on a record or forfeit the plan did not ask for, or a game sent twice", async () => {
    const plan = entries(2);
    const stranger = { ...plan[0], game: 99 } as GamePlan;
    await expect(collect(scriptedHost([record(stranger), done(2)]), plan)).rejects.toThrow(/did not ask for/);
    await expect(collect(scriptedHost([{ kind: "forfeit", forfeit: forfeit(stranger) }, done(2)]), plan)).rejects.toThrow(/forfeit for a game/);
    await expect(collect(scriptedHost([record(plan[0] as GamePlan), record(plan[0] as GamePlan), done(2)]), plan)).rejects.toThrow(/twice/);
    await expect(collect(scriptedHost([record(plan[1] as GamePlan), { kind: "forfeit", forfeit: forfeit(plan[1] as GamePlan) }, done(2)]), plan)).rejects.toThrow(/twice/);
    await expect(collect(scriptedHost([done(2)]), [plan[0] as GamePlan, plan[0] as GamePlan])).rejects.toThrow(/names a game twice/);
  });

  it("fails closed on a record of another attempt, ledger, seed or team indices", async () => {
    const plan = entries(1);
    const entry = plan[0] as GamePlan;
    for (const change of [{ attempt: 1 }, { ledger_hash: "other" }] as Partial<NativeGameRecord>[]) {
      await expect(collect(scriptedHost([record(entry, change), done(1)]), plan)).rejects.toThrow(/another attempt or ledger/);
    }
    const wrong: Partial<NativeGameRecord>[] = [{ seed: "other" }, { team_indices: { p1: 9, p2: 1 } }, { team_indices: { p1: 0, p2: 9 } }];
    for (const change of wrong) await expect(collect(scriptedHost([record(entry, change), done(1)]), plan)).rejects.toThrow(/not its plan entry's game/);
  });

  it("fails closed on a stream that has no done line, a line after it, a wrong count, or a missing game", async () => {
    const plan = entries(2);
    const [a, b] = plan as [GamePlan, GamePlan];
    await expect(collect(scriptedHost([record(a), record(b)]), plan)).rejects.toThrow(/without its done line/);
    await expect(collect(scriptedHost([record(a), record(b), done(2), record(b)]), plan)).rejects.toThrow(/after its done line/);
    await expect(collect(scriptedHost([record(a), record(b), done(3)]), plan)).rejects.toThrow(/game count/);
    await expect(collect(scriptedHost([record(a), done(2)]), plan)).rejects.toThrow(/without all of the attempt's games/);
    await expect(collect(scriptedHost([]), plan)).rejects.toThrow(WaveHostError);
  });

  it("hands on only the games the host finished: a host that fails after two gives those two and then the failure", async () => {
    const plan = entries(3);
    const backend = backendOf(scriptedHost([record(plan[0] as GamePlan), record(plan[2] as GamePlan)], new WaveHostError("the wave host exited with code 3")));
    const got: number[] = [];
    await expect(
      (async () => {
        for await (const item of backend.play(plan, null as never, CTX)) got.push(item.plan_index);
      })(),
    ).rejects.toThrow(/exited with code 3/);
    expect(got).toEqual([10, 12]);
    expect(backend.has("game-11")).toBe(false);
  });

  it("refuses a line that is not a wave event", async () => {
    await expect(collect(scriptedHost([{ kind: "banana" } as never]), entries(1))).rejects.toThrow(/unknown kind/);
  });

  it("answers the shadow's questions about a game it did not play with a rule, and closes the host", async () => {
    const host = scriptedHost([]);
    const backend = backendOf(host);
    expect(() => backend.steps("game-1")).toThrow(/did not play/);
    await expect(backend.replay("game-1")).rejects.toThrow(WaveHostError);
    await expect(backend.forced("game-1")).rejects.toThrow(WaveHostError);
    await backend.close();
    expect(host.closed).toBe(1);
  });
});

describe("a run with sheet_regimes", () => {
  it("sends the entries of the open format as open entries, and every other entry as closed", async () => {
    const plan = entries(3).map((entry, i) => ({ ...entry, format_id: i === 1 ? "open" : "closed" }) as GamePlan);
    const sent: (string | undefined)[][] = [];
    const host = (): WaveHost =>
      scriptedHost((request) => {
        sent.push(request.entries.map((e) => e.regime));
        return [...request.entries.map((e) => record(plan.find((p) => p.game === e.game) as GamePlan)), done(request.entries.length)];
      });
    const { items } = await collect(host(), plan, { open_format: "open" });
    expect(items.map((item) => item.plan_index)).toEqual(plan.map((entry) => entry.game));
    expect(sent).toEqual([[undefined, "open", undefined]]);
    // without the run's open format no entry is open, whatever format it names: the request is what it always was
    await collect(host(), plan);
    expect(sent[1]).toEqual([undefined, undefined, undefined]);
  });
});

describe("parseWaveEvent", () => {
  it("passes the four kinds of line", () => {
    const sample = { kind: "sample", dt_ms: 1, live: 2, slots: 3, busy: true };
    expect(parseWaveEvent(sample)).toEqual(sample);
    expect(parseWaveEvent({ kind: "done", games: 0 })).toEqual({ kind: "done", games: 0 });
    const entry = entries(1)[0] as GamePlan;
    expect(parseWaveEvent({ kind: "record", record: goodRecord(entry), steps: [] }).kind).toBe("record");
    expect(parseWaveEvent({ kind: "forfeit", forfeit: forfeit(entry) }).kind).toBe("forfeit");
    // The state counts of a game's feature rows, on either line.
    const lines = (feature_state: unknown) => [{ kind: "record", record: { ...goodRecord(entry), feature_state } }, { kind: "forfeit", forfeit: { ...forfeit(entry), feature_state } }];
    for (const line of lines({ rows: 3, unpriced: { transformed: 1 } })) expect(parseWaveEvent(line)).toEqual(line);
    for (const bad of [null, { rows: 3 }, { rows: -1, unpriced: {} }, { rows: 3, unpriced: { transformed: "1" } }, { rows: 3, unpriced: {}, more: 1 }]) for (const line of lines(bad)) expect(() => parseWaveEvent(line)).toThrow(WaveHostError);
  });

  it("takes a record with the lists of its forced switches, when they are whole", () => {
    const line = (forced_lists: unknown) => ({ kind: "record", record: { ...goodRecord(entries(1)[0] as GamePlan), forced_lists } });
    const list = { player: "p2", request_seq: 5, offered: ["pass, switch 3"] };
    expect(parseWaveEvent(line([list]))).toEqual(line([list]));
    for (const bad of [[], {}, [null], [{ ...list, request_seq: 0 }], [{ ...list, offered: [1] }], [{ ...list, offered: "x" }], [{ player: "p2", request_seq: 5 }]]) expect(() => parseWaveEvent(line(bad))).toThrow(/record is malformed/);
  });

  it("refuses everything else with a rule", () => {
    for (const bad of [null, 5, [], "x", {}, { kind: "record" }, { kind: "record", record: {}, steps: 1 }, { kind: "record", record: {}, steps: [] }, { kind: "record", record: { ...goodRecord(entries(1)[0] as GamePlan), team_indices: {} }, steps: [] }, { kind: "record", record: { ...goodRecord(entries(1)[0] as GamePlan), decisions: 1 }, steps: [] }, { kind: "forfeit" }, { kind: "forfeit", forfeit: {} }, { kind: "forfeit", forfeit: { ...forfeit(entries(1)[0] as GamePlan), loser: "p3" } }, { kind: "sample", dt_ms: -1, live: 0, slots: 0, busy: true }, { kind: "sample", dt_ms: 1, live: 0, slots: 0, busy: 1 }, { kind: "done" }, { kind: "done", games: 1.5 }]) {
      expect(() => parseWaveEvent(bad)).toThrow(WaveHostError);
    }
  });
});

describe("a game the host skipped for a reader capacity refusal", () => {
  const plan = entries(3);
  const played = (index: number): WaveEvent => record(plan[index] as GamePlan);

  it("is handed on as a skip, keeps no steps, and is accounted for in the done line's game count", async () => {
    const { items, backend } = await collect(scriptedHost([played(2), skipped(plan[1] as GamePlan), played(0), done(3)]), plan);
    expect(items.map((i) => i.plan_index)).toEqual([12, 11, 10]);
    expect(items[1]).toEqual({ plan_index: 11, skipped: "reader_capacity" });
    expect(backend.has("game-11")).toBe(false);
    expect(backend.has("game-10")).toBe(true);
  });

  it("keeps the cause the host gave", async () => {
    const refused: WaveEvent = { kind: "skipped", skipped: { plan_index: 11, cause: "refused_choice" } };
    const { items } = await collect(scriptedHost([played(2), refused, played(0), done(3)]), plan);
    expect(items[1]).toEqual({ plan_index: 11, skipped: "refused_choice" });
  });

  it("may carry what is left of a game whose choice was refused, which play does not hand on", async () => {
    const refused = { turn: 2, choices: [{ player: "p2", request_seq: 1, choice: "team 1" }, { player: "p1", request_seq: 1, choice: "team 2", refused: "why" }], refusals: [{ player: "p1", request_seq: 4, choice: "switch 3, pass", offered: ["switch 3, pass", "switch 4, pass"] }], forced_lists: [{ player: "p1", request_seq: 4, offered: ["switch 3, pass", "switch 4, pass"] }] };
    const line = (change: Record<string, unknown> = {}, cause = "refused_choice"): unknown => ({ kind: "skipped", skipped: { plan_index: 11, cause, refused: { ...refused, ...change } } });
    expect(parseWaveEvent(line())).toEqual(line());
    expect(parseWaveEvent(line({ forced_lists: undefined, turn: 0, choices: [] })).kind).toBe("skipped");
    const { items } = await collect(scriptedHost([played(2), line() as WaveEvent, played(0), done(3)]), plan);
    expect(items[1]).toEqual({ plan_index: 11, skipped: "refused_choice" });
    const refusal = refused.refusals[0];
    for (const bad of [{ turn: -1 }, { turn: "2" }, { choices: {} }, { choices: [{ player: "p1", request_seq: 0, choice: "x" }] }, { choices: [{ player: "p1", request_seq: 1 }] }, { choices: [{ player: "p1", request_seq: 1, choice: "x", refused: 1 }] }, { refusals: [] }, { refusals: 1 }, { refusals: [{ ...refusal, choice: "switch 5, pass" }] }, { refusals: [{ ...refusal, player: "p3" }] }, { refusals: [{ ...refusal, offered: [] }] }, { forced_lists: [] }, { forced_lists: [{ ...refused.forced_lists[0], seed: "x" }] }, { extra: 1 }]) {
      expect(() => parseWaveEvent(line(bad)), JSON.stringify(bad)).toThrow(/refused game belongs to a refused choice/);
    }
    expect(() => parseWaveEvent(line({}, "reader_capacity"))).toThrow(WaveHostError);
    expect(() => parseWaveEvent({ kind: "skipped", skipped: { plan_index: 11, cause: "refused_choice", refused, extra: 1 } })).toThrow(/and nothing else/);
  });

  it("is not a damage-aware seat to wait a report for", async () => {
    const counters = new WaveCounters();
    const seated = plan.map((entry) => ({ ...entry, opponent: { actor: "damage-aware", policy_id: "damage-aware@v3" }, policy_seat: "p1" }) as unknown as GamePlan);
    const report = (plan_index: number) => ({ plan_index, seat: "p2" as const, counts: {}, routing: { native: 0, unadmitted: 0, abstained: {} }, shadow: { decisions: 9, differences: 0, reference_errors: 0 } });
    const events: WaveEvent[] = [record(seated[0] as GamePlan), skipped(seated[1] as GamePlan), record(seated[2] as GamePlan), { kind: "done", games: 3, seat_reports: [report(10), report(12)] }];
    await collect(scriptedHost(events), seated, { counters });
    expect(counters.hostReport()).toEqual({ seat_shadow: { differences: 0, missing_reports: 0, reference_errors: 0 } });
  });

  it("is held to the cap of the attempt: one game in a hundred, at least one", async () => {
    await expect(collect(scriptedHost([played(0), skipped(plan[1] as GamePlan), skipped(plan[2] as GamePlan), done(3)]), plan)).rejects.toThrow(/more games than the attempt's cap allows: .*2 reader_capacity/);
    const many = Array.from({ length: 200 }, (_, game) => selfEntry(game + 10));
    const events: WaveEvent[] = [...many.slice(2).map((e) => record(e)), skipped(many[0] as GamePlan), skipped(many[1] as GamePlan), done(200)];
    const { items } = await collect(scriptedHost(events), many);
    expect(items).toHaveLength(200);
    const three: WaveEvent[] = [...many.slice(3).map((e) => record(e)), ...many.slice(0, 3).map((e) => skipped(e)), done(200)];
    await expect(collect(scriptedHost(three), many)).rejects.toThrow(/more games than the attempt's cap/);
    // A part of a generation is held to the cap of all its native games.
    const part = [];
    for await (const item of backendOf(scriptedHost(three)).play(many, null as never, { ...CTX, skips_of: 201 })) part.push(item);
    expect(part).toHaveLength(200);
  });

  it("fails closed on a skip for a game the plan did not ask for, a game skipped twice, or a game that also has a record", async () => {
    const stranger = skipped({ game: 99 });
    await expect(collect(scriptedHost([played(0), stranger, done(3)]), plan)).rejects.toThrow(/did not ask for/);
    await expect(collect(scriptedHost([played(0), skipped(plan[1] as GamePlan), skipped(plan[1] as GamePlan), done(3)]), plan)).rejects.toThrow(/twice/);
    await expect(collect(scriptedHost([played(0), skipped(plan[0] as GamePlan), done(3)]), plan)).rejects.toThrow(/twice/);
  });

  it("counts toward the done line's games: a host that leaves a game out of both fails closed", async () => {
    await expect(collect(scriptedHost([played(0), skipped(plan[1] as GamePlan), done(2)]), plan)).rejects.toThrow(/game count is not the plan's/);
    await expect(collect(scriptedHost([played(0), skipped(plan[1] as GamePlan), done(3)]), plan)).rejects.toThrow(/without all of the attempt's games/);
  });

  it("whose feature rows the host could not build ends the attempt with every such game named, once the host has finished", async () => {
    const unfeatured = (index: number, detail: string): WaveEvent => ({ kind: "skipped", skipped: { plan_index: (plan[index] as GamePlan).game, cause: "feature_rows", detail } });
    const failed = await collect(scriptedHost([unfeatured(1, "a rule"), played(2), unfeatured(0, "another"), done(3)]), plan).catch((e: unknown) => e);
    expect(failed).toBeInstanceOf(RerouteError);
    expect([...(failed as RerouteError).games]).toEqual([11, 10]);
    expect([...(failed as RerouteError).unfeatured]).toEqual([[11, "a rule"], [10, "another"]]);
    expect((failed as RerouteError).message).toContain("in 2 games: Showdown plays them (a rule)");
    // The plan's rules hold for it too, and its line is exactly these members.
    await expect(collect(scriptedHost([played(0), played(2), unfeatured(1, "x"), unfeatured(1, "x"), done(3)]), plan)).rejects.toThrow(/twice/);
    for (const bad of [{ plan_index: 1, cause: "feature_rows" }, { plan_index: -1, cause: "feature_rows", detail: "x" }, { plan_index: 1, cause: "feature_rows", detail: 1 }, { plan_index: 1, cause: "reader_capacity", detail: "x" }]) expect(() => parseWaveEvent({ kind: "skipped", skipped: bad })).toThrow(WaveHostError);
  });

  it("is a line of exactly a plan index and a known cause", () => {
    expect(parseWaveEvent({ kind: "skipped", skipped: { plan_index: 3, cause: "reader_capacity" } }).kind).toBe("skipped");
    expect(parseWaveEvent({ kind: "skipped", skipped: { plan_index: 3, cause: "refused_choice" } }).kind).toBe("skipped");
    for (const bad of [{ kind: "skipped" }, { kind: "skipped", skipped: { plan_index: 3 } }, { kind: "skipped", skipped: { plan_index: -1, cause: "reader_capacity" } }, { kind: "skipped", skipped: { plan_index: 1.5, cause: "reader_capacity" } }, { kind: "skipped", skipped: { plan_index: 3, cause: "other" } }, { kind: "skipped", skipped: { plan_index: 3, cause: "reader_capacity", extra: 1 } }, { kind: "skipped", skipped: [] }]) {
      expect(() => parseWaveEvent(bad)).toThrow(WaveHostError);
    }
  });
});
