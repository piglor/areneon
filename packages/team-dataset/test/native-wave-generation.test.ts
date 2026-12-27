// A generation whose native games are played by a wave host (ADR-032 L5a): the attempt machine, the L4 writers and the shadow check over `waveBackend`,
// with the pinned Showdown standing in for the wave host's engine (no native module needed). The host answers in the reverse of the plan order, so the
// backend's ordering is in the path; a corrupted attempt is voided and rerun, and a crashed host commits nothing.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { type BackendAdmission } from "@areneon/differential";
import type { BattleBackend } from "@areneon/differential/battle";
import { newStanding, playBackendGame, type Standing } from "@areneon/native-engine-bridge";
import { actorRule, GOLDEN_FORMAT, loadEngine, type GamePlan, type NativeTools, planGeneration, type PolicyClient, poolShape, readTrainingRunConfig, showdownBattleBackend, trainingTeamPool, type TrainingPool } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { BACKEND, classes, entitiesOf, ledgerOf, traceNamed } from "../../native-engine-bridge/test/shadow-support.ts";
import { auditFloor, type AuditFloorSeen } from "../src/native-audit-floor.ts";
import { type NativeGenerationAborted, playNativeGeneration } from "../src/native-generation.ts";
import type { NativeBackend } from "../src/native-host.ts";
import { WaveCounters } from "../src/native-wave-counters.ts";
import { type WaveEvent, type WaveHost, WaveHostError, WaveSkipCapError, waveBackend } from "../src/native-wave-host.ts";
import { processWaveHost } from "../src/native-wave-process.ts";
import { OfferedListError, RerouteError } from "../src/refused-games.ts";
import { withForcedLists } from "./support/listed-record.ts";
import { activeFormatSample } from "@areneon/showdown-bridge";

const engine = loadEngine();
const root = (path: string): string => fileURLToPath(new URL(`../../../${path}`, import.meta.url));
const raw = activeFormatSample(JSON.parse(readFileSync(root("fixtures/contracts/v1/training-run-config/valid/tiny.json"), "utf8"))) as { generation: Record<string, unknown> };
const backends = JSON.parse(readFileSync(root("fixtures/contracts/v1/training-run-config/valid/native-backend-full.json"), "utf8")).generation.backends;
const config = readTrainingRunConfig({ ...raw, generation: { ...raw.generation, backends } });
const POLICY = `policy:${"c".repeat(64)}`;
const ROUTED = `policy:${"d".repeat(64)}`;
const TEAM = entitiesOf(traceNamed("x"));
const forms = { forms: [] } as never;
let pool: TrainingPool;
let dir: string;
let ledger: BackendAdmission;
beforeAll(() => {
  pool = trainingTeamPool(engine, config.generation.excluded_abilities);
  dir = mkdtempSync(join(tmpdir(), "areneon-native-wave-"));
  ledger = ledgerOf([{ count: 60, entities: TEAM }, { count: 22, entities: ["ability:p", "ability:q"], exercised: ["ability:p"] }, { count: 25, entities: ["ability:p"] }, { count: 25, entities: ["ability:q"] }]);
});
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const client = (): PolicyClient & { beginGame: () => Promise<void> } => ({
  beginGame: () => Promise.resolve(),
  ask(_battle, query) {
    const open = query.candidates.filter((c) => !c.pending).map((c) => c.choice);
    const pending = query.candidates.filter((c) => c.pending).map((c) => c.choice);
    return Promise.resolve({ schema_version: 1 as const, identity: query.identity, choice: actorRule({ choices: open, pending }), source_policy_id: query.policy_id, elapsed_ms: 0, deadline_outcome: "in_time" } as never);
  },
});

/** The native engine in natural mode, played by the pinned Showdown: the start output of a game it replays has its draws dropped while `corrupt` says so. */
function resimulated(corrupt: () => boolean): BattleBackend {
  const inner = showdownBattleBackend(engine) as unknown as BattleBackend;
  return {
    id: inner.id,
    backend_format: inner.backend_format,
    backend_commit: inner.backend_commit,
    start: (batch) => inner.start(batch).map((s) => (s.ok && corrupt() ? { ...s, result: { ...s.result, output: { ...s.result.output, draws: [] } } } : s)),
    step: (batch) => inner.step(batch),
    release: (handles) => inner.release(handles),
  };
}

/** The wave host's engine, played by the pinned Showdown: the games of a request answered last game first, the steps of attempts `corrupt` names with their draws dropped. */
function wave(corrupt: (attempt: number) => boolean, crashAfter?: number, replayed = false, digests?: (player: string, seq: number, game: number) => string, environment = "inference-env.json", other?: WaveHost): { backend: NativeBackend; counters: WaveCounters } {
  let tools: NativeTools | undefined;
  let planned: readonly GamePlan[] = [];
  let attemptNow = 0;
  const showdown = showdownBattleBackend(engine) as unknown as BattleBackend;
  const host: WaveHost = {
    async *play(request): AsyncGenerator<WaveEvent> {
      attemptNow = request.attempt;
      const events: WaveEvent[] = [];
      for (const wire of request.entries) {
        const entry = planned.find((e) => e.game === wire.game) as GamePlan;
        const played = await playBackendGame({
          engine,
          backend: showdown,
          battle_id: `game-${entry.game}`,
          format_id: entry.format_id ?? GOLDEN_FORMAT,
          seed: entry.seed,
          teams: { p1: pool.teams[entry.teams.p1] as never, p2: pool.teams[entry.teams.p2] as never },
          actors: await (tools as NativeTools).actors(entry),
          plan_index: entry.game,
          team_indices: { p1: entry.teams.p1, p2: entry.teams.p2 },
          attempt: request.attempt,
          ledger_hash: request.ledger_hash,
          max_turns: config.generation.max_turns,
        });
        // The decisions the host's rows would record: the digest of each policy decision of a seat, by its request number.
        if (played.record !== null && digests !== undefined) {
          const seen = new Set<string>();
          played.record.decisions = played.record.choices.filter((c) => !seen.has(`${c.player}${c.request_seq}`) && seen.add(`${c.player}${c.request_seq}`)).map((c) => ({ player: c.player, request_seq: c.request_seq, rows: null, tensor_sha256: digests(c.player, c.request_seq, entry.game) }));
        }
        if (played.record === null) events.push({ kind: "forfeit", forfeit: played.forfeit as never });
        else if (replayed) events.push({ kind: "record", record: withForcedLists(played.record) });
        else events.push({ kind: "record", record: withForcedLists(played.record), steps: corrupt(request.attempt) ? played.steps.map((s, i) => (i === 0 ? { ...s, draws: [] } : s)) : played.steps });
      }
      events.reverse();
      for (const [index, event] of events.entries()) {
        if (index === crashAfter) throw new WaveHostError("the wave host exited with code 9");
        yield event;
        yield { kind: "sample", dt_ms: 1, live: events.length - index, slots: events.length, busy: true };
      }
      yield { kind: "done", games: request.entries.length };
    },
    close: () => Promise.resolve(),
  };
  const counters = new WaveCounters();
  const inner = waveBackend({ host: other ?? host, engine, format_id: GOLDEN_FORMAT, teams: pool.teams, team_hashes: pool.hashes, sampling: { mode: "sample", temperature_ppm: 1_000_000, truncation_min_ppm: 0 }, inference_env_path: environment, max_turns: config.generation.max_turns, backend_commit: BACKEND.backend_commit, policy_id: POLICY, threads: 1, forced: () => showdownBattleBackend(engine) as unknown as BattleBackend, counters, ...(replayed ? { natural: () => resimulated(() => corrupt(attemptNow)) } : {}) });
  return {
    counters,
    backend: {
      ...inner,
      play(entries, t, ctx) {
        tools = t;
        planned = entries;
        return inner.play(entries, t, ctx);
      },
    },
  };
}

const even = (plan: readonly { game: number }[], s: Standing) => new Set(s.mode === "native" ? plan.filter((e) => e.game % 2 === 0).map((e) => e.game) : []);
const input = (out: string, standing: Standing, backend: NativeBackend) => ({
  options: { engine, config, generation: 1, policy_id: POLICY, client: client(), pool },
  routed_policy_id: ROUTED,
  out,
  standing,
  backend,
  forms,
  classes,
  writers: 2,
  now: () => 1_800_000_000,
  route: even,
  entities: () => TEAM,
});

describe("a generation whose native games are played by a wave host", () => {
  it("commits attempt 1 with the host's games written through the L4 writers, and counts the wave", async () => {
    const out = join(dir, "clean");
    mkdirSync(out, { recursive: true });
    const { backend, counters } = wave(() => false);
    const run = await playNativeGeneration(input(out, newStanding(ledger), backend));
    expect(run.summary.committed_attempt).toBe(1);
    expect(readdirSync(out).sort()).toEqual(["episodes", "generation.json", "league-run.json", "plan.json", "stream.jsonl", "training-set.json"]);
    const plan = planGeneration(config, 1, poolShape(pool));
    expect(run.summary.native).toMatchObject({ native_games: Math.ceil(plan.length / 2), routed_games: Math.floor(plan.length / 2), divergences: 0 });
    expect(run.summary.native.shadow_games).toBeGreaterThan(0);
    expect(counters.snapshot()).toMatchObject({ samples: run.summary.native.native_games, writer_records: run.summary.native.native_games });
    await backend.close();
  }, 300_000);

  it("shadow-checks records without steps by their native replay, and voids an attempt whose replay differs", async () => {
    const clean = join(dir, "replay-clean");
    mkdirSync(clean, { recursive: true });
    const a = wave(() => false, undefined, true);
    const ran = await playNativeGeneration(input(clean, newStanding(ledger), a.backend));
    expect(ran.summary.committed_attempt).toBe(1);
    expect(ran.summary.native.shadow_games).toBeGreaterThan(0);
    await a.backend.close();
    const out = join(dir, "replay-rerun");
    mkdirSync(out, { recursive: true });
    const b = wave((attempt) => attempt === 1, undefined, true);
    const run = await playNativeGeneration(input(out, newStanding(ledger), b.backend));
    expect(run.summary.attempts.map((x) => [x.attempt, x.decision.kind])).toEqual([[1, "rerun"], [2, "commit"]]);
    await b.backend.close();
  }, 300_000);

  it("voids a corrupted attempt, revokes in the ledger and commits attempt 2", async () => {
    const out = join(dir, "rerun");
    mkdirSync(out, { recursive: true });
    const { backend } = wave((attempt) => attempt === 1);
    const run = await playNativeGeneration(input(out, newStanding(ledger), backend));
    expect(run.summary.committed_attempt).toBe(2);
    expect(run.summary.attempts.map((a) => [a.attempt, a.decision.kind])).toEqual([[1, "rerun"], [2, "commit"]]);
    expect(run.summary.events.map((e) => [e.kind, e.attempt])).toEqual([["ledger", 1]]);
    expect(existsSync(join(out, "attempts"))).toBe(false);
    expect(run.standing.ledger.revoked.length).toBeGreaterThan(0);
    await backend.close();
  }, 300_000);

  it("plays the generation again on Showdown when the host dies, before its first game or among them, and says so", async () => {
    const plain = join(dir, "crash-plain");
    mkdirSync(plain, { recursive: true });
    const never = wave(() => false);
    const showdown = await playNativeGeneration(input(plain, { ...newStanding(ledger), mode: "showdown" }, never.backend));
    await never.backend.close();
    for (const after of [0, 1]) {
      const out = join(dir, `crash-${after}`);
      mkdirSync(out, { recursive: true });
      // Before its first game a host has only written down what it runs on: it had started.
      const environment = join(dir, `environment-${after}.json`);
      if (after === 0) writeFileSync(environment, "{}");
      const { backend } = wave(() => false, after, false, undefined, environment);
      const run = await playNativeGeneration(input(out, newStanding(ledger), backend));
      expect(run.summary.events).toMatchObject([{ kind: "mode", cause: "host_failure", backend_mode: "showdown", attempt: 1 }]);
      expect(run.summary.host_failures).toEqual([{ attempt: 1, message: "the wave host exited with code 9" }]);
      expect(run.standing.mode).toBe("showdown");
      expect(run.summary).toMatchObject({ committed_attempt: 2, history: null, native: { native_games: 0 } });
      // Nothing of the failed attempt is left: the files are those of a generation that was on Showdown from the start.
      expect(existsSync(join(out, "attempts"))).toBe(false);
      expect(readdirSync(join(out, "episodes")).sort()).toEqual(readdirSync(join(plain, "episodes")).sort());
      expect(readFileSync(join(out, "stream.jsonl"), "utf8")).toBe(readFileSync(join(plain, "stream.jsonl"), "utf8"));
      await backend.close();
    }
    expect(showdown.summary).not.toHaveProperty("host_failures");
  }, 300_000);

  it("ends the generation, with the reason, when the host of an attempt never started: no such program, or one that ends in its start", async () => {
    const programs = [
      ["/nonexistent/program", [], "the native host did not start: the wave host process could not be started"],
      [process.execPath, ["-e", "process.exit(3)"], "the native host did not start: the wave host exited with code 3"],
      [process.execPath, ["-e", "console.log('no module named x')"], "the native host did not start: a wave host line is not JSON"],
      [process.execPath, ["-e", ""], "the native host did not start: it ended without a word"],
    ] as const;
    for (const [index, [command, args, message]] of programs.entries()) {
      const out = join(dir, `unstarted-${index}`);
      mkdirSync(out, { recursive: true });
      const { backend } = wave(() => false, undefined, false, undefined, join(out, "inference-env.json"), processWaveHost({ command, args: [...args] }));
      const error = await playNativeGeneration(input(out, newStanding(ledger), backend)).then(() => expect.unreachable("nothing can be played"), (found: NativeGenerationAborted) => found);
      expect(error.message).toBe(message);
      expect(error.summary.events).toEqual([]);
      expect(existsSync(join(out, "generation.json"))).toBe(false);
      await backend.close();
    }
  }, 300_000);

  it("still ends the generation when the host skipped more games than the cap allows, or when something else broke", async () => {
    for (const [name, error] of [["skips", new WaveSkipCapError("too many skips")], ["other", new Error("no space left")]] as const) {
      const out = join(dir, `ends-${name}`);
      mkdirSync(out, { recursive: true });
      const { backend } = wave(() => false);
      const failing: NativeBackend = { ...backend, play: () => { throw error; } };
      await expect(playNativeGeneration(input(out, newStanding(ledger), failing))).rejects.toThrow(error.message);
      expect(existsSync(join(out, "generation.json"))).toBe(false);
      await backend.close();
    }
  }, 300_000);

  it("commits a generation whose every game goes to Showdown, audited in full, without asking the host for anything", async () => {
    const out = join(dir, "none-native");
    mkdirSync(out, { recursive: true });
    const { backend } = wave(() => false);
    const asked: number[] = [];
    const watched: NativeBackend = { ...backend, play: (entries, tools, ctx) => (asked.push(entries.length), backend.play(entries, tools, ctx)) };
    const run = await playNativeGeneration({ ...input(out, newStanding(ledger), watched), route: () => new Set<number>(), audit: { mode: "full", digest: () => Promise.reject(new Error("no decision to audit")) } });
    expect(asked).toEqual([]);
    expect(run.summary.committed_attempt).toBe(1);
    expect(run.summary.native).toMatchObject({ native_games: 0, routed_games: planGeneration(config, 1, poolShape(pool)).length });
    expect(run.summary.history).toBeNull();
    expect(existsSync(join(out, "generation.json"))).toBe(true);
    await backend.close();
  }, 300_000);

  describe("games with a wrong list", () => {
    /** The backend whose first play ends with `error`; the later ones go through `later`. */
    const failingFirst = (backend: NativeBackend, error: Error, before = (): void => undefined, later: NativeBackend["play"] = (...asked) => backend.play(...asked)): NativeBackend & { asked: number[][] } => {
      const asked: number[][] = [];
      return { ...backend, asked, play(entries, tools, ctx) {
        asked.push(entries.map(({ game }) => game));
        if (asked.length > 1) return later(entries, tools, ctx);
        before();
        throw error;
      } };
    };
    const made = (name: string): string => {
      const out = join(dir, name);
      mkdirSync(out, { recursive: true });
      return out;
    };
    const files = (out: string): Record<string, string> => Object.fromEntries(["stream.jsonl", "generation.json", "training-set.json"].map((name) => [name, readFileSync(join(out, name), "utf8")]));

    it("are Showdown's in the same attempt, and the generation is the one that had sent them there from the start; their records stay", async () => {
      const out = made("rerouted");
      const { backend } = wave(() => false);
      const failing = failingFirst(backend, new RerouteError(new Set([2]), 0), () => {
        mkdirSync(join(out, "refused-games"));
        writeFileSync(join(out, "refused-games", "game-2-x.json"), "kept");
      });
      const run = await playNativeGeneration(input(out, newStanding(ledger), failing));
      expect(failing.asked[0]).toContain(2);
      expect(failing.asked.slice(1)).toEqual([failing.asked[0]?.filter((game) => game !== 2)]);
      expect(run.summary).toMatchObject({ committed_attempt: 1, events: [], rerouted: [2], native: { native_games: (failing.asked[0]?.length as number) - 1 } });
      expect(run.summary.attempts).toHaveLength(1);
      expect(readFileSync(join(out, "refused-games", "game-2-x.json"), "utf8")).toBe("kept");
      await backend.close();
      const plain = made("rerouted-from-the-start");
      const other = wave(() => false);
      const from_start = await playNativeGeneration({ ...input(plain, newStanding(ledger), other.backend), route: (plan, s) => new Set([...even(plan, s)].filter((game) => game !== 2)) });
      expect(files(out)).toEqual(files(plain));
      expect(from_start.summary).not.toHaveProperty("rerouted");
      await other.backend.close();
    }, 300_000);

    it("end the generation when they and the skipped games are together over the cap", async () => {
      // The plan is small: its cap is one game.
      for (const [name, error] of [["two", new RerouteError(new Set([0, 2]), 0)], ["one-and-a-skip", new RerouteError(new Set([0]), 1)]] as const) {
        const { backend } = wave(() => false);
        await expect(playNativeGeneration(input(made(`over-${name}`), newStanding(ledger), failingFirst(backend, error)))).rejects.toThrow(/together more than the cap allows/);
        await backend.close();
      }
      const { backend } = wave(() => false);
      const skipping: NativeBackend["play"] = async function* (entries, tools, ctx) {
        for await (const item of backend.play(entries, tools, ctx)) yield item.plan_index === 2 ? { plan_index: 2, skipped: "refused_choice" as const } : item;
      };
      await expect(playNativeGeneration(input(made("over-later"), newStanding(ledger), failingFirst(backend, new RerouteError(new Set([0]), 0), undefined, skipping)))).rejects.toThrow(/together more than the cap allows/);
      await backend.close();
    }, 300_000);

    it("end native play when a list differs in a way no rule explains, as a differing tensor does", async () => {
      const { backend } = wave(() => false);
      const run = await playNativeGeneration(input(made("other-list"), newStanding(ledger), failingFirst(backend, new OfferedListError(2, [{ player: "p2", turn: 1, request_seq: 3, native: ["x"] }]))));
      expect(run.summary.events.map((event) => event.cause)).toEqual(["canary_failure"]);
      expect(run.summary.audit_failures).toEqual([{ attempt: 1, comparison: "offered_list", plan_index: 2, player: "p2", request_seqs: [3] }]);
      expect(run.standing.mode).toBe("showdown");
      await backend.close();
    }, 300_000);
  });

  describe("the tensor audit (ADR-032 section 5.4)", () => {
    // The recorded digest of a decision, and the audit's recomputation of it from the observation, are one function of the seat and the request.
    const H = (player: string, seq: number): string => createHash("sha256").update(`${player}:${seq}`).digest("hex");
    const recompute = (calls: string[]) => (o: { player: string; identity: { request_seq: number } }): Promise<string> => (calls.push(`${o.player}:${o.identity.request_seq}`), Promise.resolve(H(o.player, o.identity.request_seq)));

    it("has no mismatch on a clean record: every decision of every native game is checked and the attempt commits", async () => {
      const out = join(dir, "audit-clean");
      mkdirSync(out, { recursive: true });
      const decisions: number[] = [];
      const { backend } = wave(() => false, undefined, false, (p, s, game) => (decisions.push(game), H(p, s)));
      const calls: string[] = [];
      const run = await playNativeGeneration({ ...input(out, newStanding(ledger), backend), audit: { mode: "full", digest: recompute(calls) } });
      expect(run.summary.committed_attempt).toBe(1);
      expect(run.summary.tensor_audit).toMatchObject({ mode: "full", checked: decisions.length, mismatched: 0 });
      expect(decisions.length).toBeGreaterThan(0);
      expect(calls).toHaveLength(decisions.length);
      await backend.close();
    }, 300_000);

    it("audits the run's own policy seats by their real side ids, and a full audit that checks nothing fails closed", async () => {
      const own = (side: string): boolean => side === POLICY || side === ROUTED;
      const out = join(dir, "audit-seat");
      mkdirSync(out, { recursive: true });
      const { backend } = wave(() => false, undefined, false, (p, s) => H(p, s));
      const run = await playNativeGeneration({ ...input(out, newStanding(ledger), backend), audit: { mode: "full", seat: own, digest: recompute([]) } });
      expect(run.summary.tensor_audit.checked).toBeGreaterThan(0);
      await backend.close();
      const none = join(dir, "audit-none");
      mkdirSync(none, { recursive: true });
      const again = wave(() => false, undefined, false, (p, s) => H(p, s));
      await expect(playNativeGeneration({ ...input(none, newStanding(ledger), again.backend), audit: { mode: "full", seat: () => false, digest: recompute([]) } })).rejects.toThrow(/full tensor audit checked no decision/);
      await again.backend.close();
    }, 300_000);

    it("catches a flipped tensor_sha256: the attempt is voided, nothing of it is written and native play halts", async () => {
      const out = join(dir, "audit-flipped");
      mkdirSync(out, { recursive: true });
      const { backend } = wave(() => false, undefined, false, (p, s) => (s === 2 ? "f".repeat(64) : H(p, s)));
      const run = await playNativeGeneration({ ...input(out, newStanding(ledger), backend), audit: { mode: "full", digest: recompute([]) } });
      expect(run.summary.events.map((e) => [e.kind, e.cause])).toEqual([["mode", "canary_failure"]]);
      expect(run.standing.mode).toBe("showdown");
      expect(existsSync(join(out, "attempts"))).toBe(false);
      const record = JSON.parse(readFileSync(join(out, "league-run.json"), "utf8")) as { native: Record<string, number> };
      expect(record.native.native_games).toBe(0);
      await backend.close();
    }, 300_000);

    it("compares at least the larger of 5% and 1,024 decisions, or all there are", () => {
      expect([0, 10, 1024, 1025, 20_480, 20_481, 64_000].map(auditFloor)).toEqual([0, 10, 1024, 1024, 1024, 1025, 3200]);
    });

    it("audits exactly the decisions of the sampled games, the same ones on every run of the plan", async () => {
      const perGame = new Map<number, number>();
      const sampled = async (name: string, floor?: (eligible: number) => number, wrong = -1): Promise<{ checked: number; calls: string[]; floor: AuditFloorSeen | null; events: { kind: string }[] }> => {
        const out = join(dir, name);
        mkdirSync(out, { recursive: true });
        perGame.clear();
        const { backend } = wave(() => false, undefined, false, (p, s, game) => (perGame.set(game, (perGame.get(game) ?? 0) + 1), game === wrong ? "f".repeat(64) : H(p, s)));
        const calls: string[] = [];
        const run = await playNativeGeneration({ ...input(out, newStanding(ledger), backend), audit: { mode: "sampled", stride: 4, digest: recompute(calls), ...(floor === undefined ? {} : { floor }) } });
        await backend.close();
        return { checked: run.summary.tensor_audit.checked, calls, floor: run.summary.audit_floor, events: run.summary.events };
      };
      const none = (): number => 0;
      const first = await sampled("audit-sampled-1", none);
      const expected = [...perGame].filter(([game]) => game % 4 === 0).reduce((n, [, count]) => n + count, 0);
      expect(expected).toBeGreaterThan(0);
      expect(first.checked).toBe(expected);
      expect(first.calls).toHaveLength(expected);
      const second = await sampled("audit-sampled-2", none);
      expect(second.calls.sort()).toEqual(first.calls.sort());
      const total = [...perGame].reduce((n, [, count]) => n + count, 0);
      expect(first.checked).toBeLessThan(total);
      expect(first.floor).toEqual({ eligible: total, required: 0, sampled: expected });
      // One decision more than the sample holds: seats of the first game of the plan that was not in it are audited too, until the floor holds.
      const more = await sampled("audit-floor-1", () => expected + 1);
      const added = [...perGame].filter(([game]) => game % 4 !== 0).sort(([a], [b]) => a - b)[0] as [number, number];
      expect(more.checked).toBeGreaterThan(expected);
      expect(more.checked).toBeLessThanOrEqual(expected + added[1]);
      expect(more.calls).toHaveLength(more.checked);
      // The real floor: a generation with fewer than 1,024 auditable decisions is audited whole.
      const whole = await sampled("audit-floor-2");
      expect(whole.checked).toBe(total);
      expect(whole.floor).toEqual({ eligible: total, required: total, sampled: expected });
      // A digest that differs in an added game voids the attempt as one in the sample does.
      const wrong = await sampled("audit-floor-3", undefined, added[0]);
      expect(wrong.events.map((event) => event.kind)).toEqual(["mode"]);
    }, 300_000);
  });
});
