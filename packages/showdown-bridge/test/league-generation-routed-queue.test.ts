// The routed games of a native generation run as one continuous queue over every policy worker, beside the native wave and writer:
// no worker waits for the slowest game of a wave, the routed games do not wait for the native phase, and the entries, Episodes and
// their names are the same as when the games are played one after the other.
import { activeFormatSample } from "../src/active-sample.ts";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { getEventListeners } from "node:events";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { actorRule } from "../src/actor-rule.ts";
import { GOLDEN_FORMAT, firstLegal } from "../src/golden.ts";
import { type Engine, loadEngine, type NativeGameRecord, type PolicyClient } from "../src/index.ts";
import { type GamePlan, type GenerationOptions, planGeneration, playEntries, poolShape, trainingTeamPool, type TrainingPool } from "../src/league-generation.ts";
import { runBattle } from "../src/runner.ts";
import { SAMPLES_DIR } from "../src/samples.ts";
import { readTrainingRunConfig } from "../src/training-run-config.ts";

const engine: Engine = loadEngine();
const sample = (name: string): unknown => activeFormatSample(JSON.parse(readFileSync(join(SAMPLES_DIR, `v1/training-run-config/valid/${name}.json`), "utf8")) as Record<string, unknown>);
const config = readTrainingRunConfig(sample("tiny"));
const POLICY = `policy:${"c".repeat(64)}`;
const ROUTED = `policy:${"d".repeat(64)}`;
let pool: TrainingPool;
let dir: string;

const sleep = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));

let tick = 0;
/** The tick of each battle's first and last query, over every worker. */
const firstTick = new Map<string, number>();
const lastTick = new Map<string, number>();

/** A worker that answers like the golden seat; the battle named in `slow` takes `delay` ms a query. */
function worker(trace: { started: string[]; last: Map<string, number>; on: Map<string, number> }, label: number, slow?: () => string | undefined, delay = 0): PolicyClient & { beginGame: () => Promise<void>; begins: number } {
  const self = {
    begins: 0,
    beginGame: () => {
      self.begins++;
      return Promise.resolve();
    },
    async ask(battle: string, query: Parameters<PolicyClient["ask"]>[1]) {
      tick++;
      if (!trace.on.has(battle)) {
        trace.on.set(battle, label);
        trace.started.push(battle);
        firstTick.set(battle, tick);
      }
      if (delay > 0 && slow?.() === battle) await sleep(delay);
      const open = query.candidates.filter((c) => !c.pending).map((c) => c.choice);
      const pending = query.candidates.filter((c) => c.pending).map((c) => c.choice);
      lastTick.set(battle, tick);
      trace.last.set(battle, tick);
      return { schema_version: 1 as const, identity: query.identity, choice: actorRule({ choices: open, pending }), source_policy_id: query.policy_id, elapsed_ms: 0, deadline_outcome: "in_budget" as const };
    },
  };
  return self;
}

beforeAll(() => {
  pool = trainingTeamPool(engine, config.generation.excluded_abilities);
  dir = mkdtempSync(join(tmpdir(), "areneon-routed-queue-"));
});
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const opts = (name: string, change: Partial<GenerationOptions> = {}): GenerationOptions => {
  const out = join(dir, name);
  mkdirSync(join(out, "episodes"), { recursive: true });
  return { engine, config, generation: 1, policy_id: POLICY, client: worker({ started: [], last: new Map(), on: new Map() }, 0), pool, episodes_dir: join(out, "episodes"), ...change };
};
const files = (name: string): string[] => readdirSync(join(dir, name, "episodes")).filter((n) => n.endsWith(".json")).sort();

async function* nativePlay(entries: readonly GamePlan[], pause = 0): AsyncGenerator<NativeGameRecord> {
  for (const entry of entries) {
    if (pause > 0) await sleep(pause);
    const record = await runBattle({ engine, formatId: GOLDEN_FORMAT, seed: entry.seed, teams: { p1: pool.teams[entry.teams.p1] as never, p2: pool.teams[entry.teams.p2] as never }, actors: { p1: firstLegal, p2: firstLegal }, maxTurns: config.generation.max_turns });
    yield {
      plan_index: entry.game,
      seed: record.seed,
      attempt: 1,
      ledger_hash: "0".repeat(64),
      team_indices: { p1: entry.teams.p1, p2: entry.teams.p2 },
      channels: structuredClone(record.channels),
      team_hashes: { ...record.team_hashes },
      request_hashes: { p1: record.requests.p1.map((r) => r.request_hash), p2: record.requests.p2.map((r) => r.request_hash) },
      choices: structuredClone(record.choices),
      decisions: [],
      winner: record.winner,
      turns: record.turns,
    };
  }
}

describe("the routed games of a generation", () => {
  const plan = (): GamePlan[] => planGeneration(config, 1, poolShape(pool));

  it("keep every worker busy while games remain: a slow game holds back only its own place", async () => {
    firstTick.clear();
    lastTick.clear();
    const total = plan().length;
    const lanes = config.generation.n_parallel * 2;
    expect(total).toBeGreaterThan(lanes); // a wave barrier would have something to wait for
    const trace = { started: [] as string[], last: new Map<string, number>(), on: new Map<string, number>() };
    const slow = (): string | undefined => trace.started[0];
    const a = worker(trace, 0, slow, 15);
    const b = worker(trace, 1, slow, 15);
    const played = await playEntries(opts("busy", { client: a, peers: [b] }));
    expect(played.length).toBe(total);
    const first = trace.started[0] as string;
    // Every battle began before the slow game made its last query: none waited for the slow game's wave to end.
    const lastOfSlow = lastTick.get(first) as number;
    expect(trace.started.length).toBeGreaterThanOrEqual(total);
    expect(trace.started.filter((battle) => (firstTick.get(battle) as number) < lastOfSlow).length).toBe(trace.started.length);
    // Both workers played games, each had `beginGame` called while idle.
    expect(new Set(trace.on.values()).size).toBe(2);
    expect(a.begins).toBeGreaterThan(0);
    expect(b.begins).toBeGreaterThan(0);
  }, 300_000);

  it("start before the native wave has finished, and the native writer waits for no routed game", async () => {
    const all = plan();
    const nativeGames = new Set(all.filter((e) => e.game % 2 === 0).map((e) => e.game));
    const trace = { started: [] as string[], last: new Map<string, number>(), on: new Map<string, number>() };
    const seen: string[] = [];
    let nativeDone = false;
    let routedBeforeNativeEnd = 0;
    const client = worker(trace, 0);
    const ask = client.ask.bind(client);
    client.ask = (battle, query) => {
      if (!nativeDone) routedBeforeNativeEnd++;
      return ask(battle, query);
    };
    async function* play(entries: readonly GamePlan[]): AsyncGenerator<NativeGameRecord> {
      for await (const record of nativePlay(entries, 40)) {
        seen.push(`native:${record.plan_index}`);
        yield record;
      }
      nativeDone = true;
    }
    await playEntries(opts("overlap", { client, routed_policy_id: ROUTED, native: { route: (entries) => new Set(entries.filter((e) => nativeGames.has(e.game)).map((e) => e.game)), play, writers: 2 } }));
    expect(nativeDone).toBe(true);
    expect(routedBeforeNativeEnd).toBeGreaterThan(0);
  }, 300_000);

  it("give the same entries, Episode names and bytes as one worker playing them in turn, for one and four workers", async () => {
    const all = plan();
    const nativeGames = new Set(all.filter((e) => e.game % 3 === 0).map((e) => e.game));
    const native = { route: (entries: readonly GamePlan[]) => new Set(entries.filter((e) => nativeGames.has(e.game)).map((e) => e.game)), play: (entries: readonly GamePlan[]) => nativePlay(entries), writers: 2 };
    const serial = config.generation.n_parallel;
    expect(serial).toBeGreaterThan(0);
    const one = await playEntries(opts("same1", { routed_policy_id: ROUTED, native }));
    const mk = (): PolicyClient[] => [1, 2, 3].map((i) => worker({ started: [], last: new Map(), on: new Map() }, i));
    const four = await playEntries(opts("same4", { routed_policy_id: ROUTED, native, peers: mk() }));
    expect(four).toEqual(one);
    expect(one.map((e) => e.game)).toEqual(all.map((e) => e.game));
    expect(files("same4")).toEqual(files("same1"));
    for (const name of files("same1")) expect(readFileSync(join(dir, "same4", "episodes", name))).toEqual(readFileSync(join(dir, "same1", "episodes", name)));
  }, 600_000);

  it("discard the attempt's Episodes when the native side fails, and stop the routed games", async () => {
    const all = plan();
    const nativeGames = new Set(all.filter((e) => e.game % 2 === 0).map((e) => e.game));
    async function* dying(entries: readonly GamePlan[]): AsyncGenerator<NativeGameRecord> {
      let n = 0;
      for await (const record of nativePlay(entries, 20)) {
        if (n++ === 1) throw new Error("backend down");
        yield record;
      }
    }
    const change = { routed_policy_id: ROUTED, native: { route: (entries: readonly GamePlan[]) => new Set(entries.filter((e) => nativeGames.has(e.game)).map((e) => e.game)), play: dying, writers: 1 } };
    await expect(playEntries(opts("nativefail", change))).rejects.toThrow("backend down");
    expect(existsSync(join(dir, "nativefail", "episodes"))).toBe(false);
  }, 300_000);

  it("discard the attempt's Episodes when a routed game fails, native ones included", async () => {
    const all = plan();
    const nativeGames = new Set(all.filter((e) => e.game % 2 === 0).map((e) => e.game));
    const client = worker({ started: [], last: new Map(), on: new Map() }, 0);
    client.beginGame = () => Promise.reject(new Error("worker lost"));
    const change = { client, routed_policy_id: ROUTED, native: { route: (entries: readonly GamePlan[]) => new Set(entries.filter((e) => nativeGames.has(e.game)).map((e) => e.game)), play: (entries: readonly GamePlan[]) => nativePlay(entries), writers: 1 } };
    await expect(playEntries(opts("routedfail", change))).rejects.toThrow();
    expect(existsSync(join(dir, "routedfail", "episodes"))).toBe(false);
  }, 300_000);

  it("restart a worker that forfeited a game only once its running games have ended, and play every game", async () => {
    const trace = { started: [] as string[], last: new Map<string, number>(), on: new Map<string, number>() };
    const client = worker(trace, 0);
    const ask = client.ask.bind(client);
    let running = 0;
    let restartedWhileRunning = false;
    const begin = client.beginGame;
    client.beginGame = () => {
      if (running > 0) restartedWhileRunning = true;
      return begin();
    };
    let failed = false;
    client.ask = async (battle, query) => {
      running++;
      try {
        if (!failed && trace.started.length > 0) {
          failed = true;
          throw new Error("worker lost a query");
        }
        return await ask(battle, query);
      } finally {
        running--;
      }
    };
    const played = await playEntries(opts("forfeit", { client }));
    expect(played.map((e) => e.game)).toEqual(plan().map((e) => e.game));
    expect(played.filter((e) => e.row.outcome === "forfeit").length).toBeGreaterThan(0);
    expect(client.begins).toBeGreaterThan(1);
    expect(restartedWhileRunning).toBe(false);
  }, 300_000);

  it("remove its abort listener from the caller's signal when the generation ends", async () => {
    const stop = new AbortController();
    expect(getEventListeners(stop.signal, "abort").length).toBe(0);
    await playEntries(opts("listener", { signal: stop.signal }));
    expect(getEventListeners(stop.signal, "abort").length).toBe(0);
    const failing = worker({ started: [], last: new Map(), on: new Map() }, 0);
    failing.beginGame = () => Promise.reject(new Error("worker lost"));
    await expect(playEntries(opts("listener-failed", { client: failing, signal: stop.signal }))).rejects.toThrow();
    expect(getEventListeners(stop.signal, "abort").length).toBe(0);
  }, 300_000);

  it("start no game once the generation is stopped", async () => {
    const stop = new AbortController();
    stop.abort();
    await expect(playEntries(opts("stopped", { signal: stop.signal }))).rejects.toThrow(/was stopped/);
    expect(existsSync(join(dir, "stopped", "episodes"))).toBe(true);
  });
});
