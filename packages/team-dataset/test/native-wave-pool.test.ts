// The threads that replay the shadow check's games beside each other (`native-wave-pool.ts`): they give the replays this thread gives, a difference in any one game is
// still found, and a thread that fails or ends fails the check and is never taken for a game without a difference.
import { readFileSync } from "node:fs";
import { playBackendGame, runShadow, type ShadowReport } from "@areneon/native-engine-bridge";
import { type Actor, activeFormatSample, actorRule, GOLDEN_FORMAT, type GamePlan, loadEngine, type NativeGameRecord, type PokemonSet, readTrainingRunConfig, showdownBattleBackend, trainingTeamPool } from "@areneon/showdown-bridge";
import { afterEach, beforeAll, describe, expect, it } from "vitest";
import { classes, ledgerOf } from "../../native-engine-bridge/test/shadow-support.ts";
import { createReplayService, type ReplaySpec, type ReplayTask, type WaveEvent, type WaveBackendOptions, type WaveHost, WaveHostError, waveBackend } from "../src/native-wave-host.ts";
import { headOf, readRecord, type RecordReader, recordOf } from "../src/held-record.ts";
import { ReplayPool, ReplayPoolError } from "../src/native-wave-pool.ts";
import { withForcedLists } from "./support/listed-record.ts";

const engine = loadEngine();
const config = readTrainingRunConfig(activeFormatSample(JSON.parse(readFileSync(new URL("../../../fixtures/contracts/v1/training-run-config/valid/tiny.json", import.meta.url), "utf8"))) as object);
const teams = trainingTeamPool(engine, config.generation.excluded_abilities);
type Backend = ReturnType<WaveBackendOptions["forced"]>;
const showdown = (): Backend => showdownBattleBackend(engine) as unknown as Backend;
const first: Actor = (request) => actorRule({ choices: request.legal?.choices ?? [], pending: request.legal?.pending ?? [] });
const CTX = { generation: 1, attempt: 1, ledger_hash: "a".repeat(64) };
const COMMIT = "c".repeat(40);
const SPEC: ReplaySpec = { showdown_commit: engine.commit, backend_commit: COMMIT, commands: {} };
const GAMES = 5;
const plan: GamePlan[] = Array.from({ length: GAMES }, (_, game) => ({ game, seed: `sodium,${String(game + 1).padStart(32, "0")}`, teams: { p1: game, p2: game + 1 }, opponent: "self", policy_seat: "both", baseline_seed: 0 }));
const ids = plan.map(({ game }) => `game-${game}`);
let records: NativeGameRecord[];
let recorded: Awaited<ReturnType<typeof playBackendGame>>["steps"][];
beforeAll(async () => {
  const played = [];
  for (const { game, seed, teams: at } of plan) played.push(await playBackendGame({ engine, backend: showdown(), battle_id: `game-${game}`, format_id: GOLDEN_FORMAT, seed, teams: { p1: teams.teams[at.p1] as PokemonSet[], p2: teams.teams[at.p2] as PokemonSet[] }, actors: { p1: first, p2: first }, plan_index: game, team_indices: at, attempt: 1, ledger_hash: CTX.ledger_hash, max_turns: 300 }));
  records = played.map(({ record }) => record as NativeGameRecord);
  recorded = played.map(({ steps }) => steps);
}, 120_000);

const url = (path: string): string => JSON.stringify(new URL(path, import.meta.url).href);
/** The real service in the thread, with the pinned Showdown in the native engine's place; `change` is code that may alter an `answer` for a `task`, or end the thread. */
const threadOf = (change = ""): string =>
  `data:text/javascript,${encodeURIComponent(
    `import { createReplayService as real } from ${url("../src/native-wave-host.ts")}; import { loadEngine, showdownBattleBackend } from ${url("../../showdown-bridge/src/index.ts")};` +
      `export const createReplayService = (spec) => { const engine = loadEngine(); const service = real(spec, engine, () => showdownBattleBackend(engine));` +
      `return { close: () => service.close(), async answer(task) { const answer = await service.answer(task); ${change} return answer; } }; };`,
  )}`;
/** A thread that loads no engine: `body` answers for a task. */
const standIn = (body: string, close = ""): string => `data:text/javascript,${encodeURIComponent(`export const createReplayService = () => ({ async answer(task) { ${body} }, async close() { ${close} } });`)}`;
const pools: ReplayPool[] = [];
const poolOf = (size: number, module?: string, grace_ms?: number): ReplayPool => {
  const pool = new ReplayPool(size, SPEC, module, grace_ms);
  pools.push(pool);
  return pool;
};
afterEach(async () => void (await Promise.all(pools.splice(0).map((pool) => pool.close()))));

const taskOf = (game: number, change: Partial<ReplayTask> = {}): ReplayTask => {
  const { seed, teams: at } = plan[game] as GamePlan;
  return { battle_id: `game-${game}`, format_id: GOLDEN_FORMAT, seed, teams: { p1: teams.teams[at.p1] as PokemonSet[], p2: teams.teams[at.p2] as PokemonSet[] }, record: records[game] as NativeGameRecord, max_turns: 300, stepped: false, ...change };
};
const small = (n: number): ReplayTask => ({ battle_id: `game-${n}` }) as ReplayTask;

const lineOf = (record: unknown): Uint8Array => Buffer.from(JSON.stringify({ kind: "record", record }));
const backendOf = async (replays: ReplayPool | undefined, change: (record: NativeGameRecord) => NativeGameRecord = (record) => record, read?: RecordReader, more: Partial<WaveBackendOptions> = {}) => {
  const host: WaveHost = {
    async *play(_request, reader): AsyncGenerator<WaveEvent> {
      for (const record of records) yield reader !== undefined ? { kind: "read", record: await reader(lineOf(change(withForcedLists(record)))) } : { kind: "record", record: change(withForcedLists(record)) } as WaveEvent;
      yield { kind: "done", games: GAMES };
    },
    close: () => Promise.resolve(),
  };
  const backend = waveBackend({ host, engine, format_id: GOLDEN_FORMAT, teams: teams.teams, team_hashes: teams.hashes, sampling: { mode: "sample", temperature_ppm: 1_000_000, truncation_min_ppm: 0 }, inference_env_path: "inference-env.json", max_turns: 300, backend_commit: COMMIT, policy_id: "policy:x", threads: 1, forced: showdown, natural: showdown, ...(replays === undefined ? {} : { replays }), ...more });
  for await (const _ of backend.play(plan, null as never, { ...CTX, ...(read === undefined ? {} : { read }) })) void _;
  return backend;
};
/** The shadow check of every game, the replays asked for ahead as `playNativeGeneration` does. */
const shadow = async (backend: Awaited<ReturnType<typeof backendOf>>): Promise<ShadowReport> => {
  backend.ahead?.(ids);
  return (await runShadow({ generation: 1, attempt: 1, plan_hash: "8".repeat(64), games: ids.map((id) => ({ id, entities: ["species:x"] })), sample: ids, ledger: ledgerOf([{ count: 30, entities: ["species:x"] }]), classes, replay: (id) => backend.replay(id), recorded: (id) => backend.steps(id), backend_commit: COMMIT })) as ShadowReport;
};

describe("the shadow check with its replays on threads", () => {
  it("gives the report, the traces and the steps of the check without threads", async () => {
    const alone = await backendOf(undefined);
    const beside = await backendOf(poolOf(3, threadOf()));
    const report = await shadow(alone);
    expect(report.differences).toEqual([]);
    expect(await shadow(beside)).toEqual(report);
    for (const [game, id] of ids.entries()) {
      expect(JSON.stringify(await beside.replay(id))).toBe(JSON.stringify(await alone.replay(id)));
      expect(beside.steps(id)).toEqual(alone.steps(id));
      expect(beside.steps(id)).toEqual(recorded[game]);
    }
    await beside.close();
  }, 180_000);

  it("finds a difference in any one game, whichever thread replayed it", async () => {
    for (const id of ids) {
      // One step of one game's native replay is another: what a thread hands back is compared, not trusted.
      const backend = await backendOf(poolOf(2, threadOf(`if (task.battle_id === ${JSON.stringify(id)}) answer.replayed.steps.at(-1).state_sha256 = "f".repeat(64);`)));
      const { differences } = await shadow(backend);
      expect(differences.length).toBeGreaterThan(0);
      expect(JSON.stringify(differences)).toContain(id);
      for (const other of ids) if (other !== id) expect(JSON.stringify(differences)).not.toContain(`"${other}"`);
    }
  }, 300_000);

  it("fails with the words of the check without threads when a record is not what its replay gives", async () => {
    for (const tampered of [0, GAMES - 1]) {
      const change = (record: NativeGameRecord): NativeGameRecord => (record.plan_index === tampered ? { ...record, channels: { ...record.channels, p2: [...record.channels.p2.slice(0, -1), "|tampered|"] } } : record);
      const said = await shadow(await backendOf(undefined, change)).catch((error: unknown) => error);
      const beside = await shadow(await backendOf(poolOf(2, threadOf()), change)).catch((error: unknown) => error);
      expect(said).toBeInstanceOf(WaveHostError);
      expect(beside).toBeInstanceOf(WaveHostError);
      expect((beside as Error).message).toBe((said as Error).message);
    }
  }, 180_000);

  it("fails when a thread ends or fails at any one game, and never reports", async () => {
    for (const id of [ids[0], ids.at(-1)] as string[]) {
      for (const [body, said] of [["process.exit(0);", "ended"], ["setImmediate(() => { throw new Error('x'); }); await new Promise(() => undefined);", "failed"]] as const) {
        const backend = await backendOf(poolOf(2, threadOf(`if (task.battle_id === ${JSON.stringify(id)}) { ${body} }`)));
        await expect(shadow(backend)).rejects.toThrow(`a thread that replays the shadow's games ${said}`);
      }
    }
  }, 300_000);

  it("replays a game itself that nobody asked for ahead, and passes over a game it does not know", async () => {
    const backend = await backendOf(poolOf(1, standIn("process.exit(0);")));
    backend.ahead?.(["game-99"]);
    expect((await backend.replay("game-0")) as { battle_id: string }).toMatchObject({ battle_id: "game-0" });
    await expect(backend.replay("game-99")).rejects.toThrow("did not play");
    const without = await backendOf(undefined);
    without.ahead?.(ids);
    expect(await without.replay("game-0")).toMatchObject({ battle_id: "game-0" });
  }, 60_000);
});

describe("the shadow check of games whose records are held elsewhere", () => {
  it("gives the report of the check whose records this process read, reads only the games it looks at, and finds the same difference", async () => {
    const lines: number[] = [];
    const dropped: number[] = [];
    const reader: RecordReader = (line) => {
      const head = headOf(recordOf(line));
      const record = readRecord(line, head, () => void dropped.push(head.plan_index));
      return Promise.resolve({ ...record, whole: () => (lines.push(head.plan_index), record.whole()) });
    };
    const backend = await backendOf(undefined, undefined, reader);
    expect(lines).toEqual([]);
    expect(await shadow(backend)).toEqual(await shadow(await backendOf(undefined)));
    expect([...new Set(lines)].sort()).toEqual(plan.map(({ game }) => game));
    const change = (record: NativeGameRecord): NativeGameRecord => (record.plan_index === 1 ? { ...record, channels: { ...record.channels, p1: [...record.channels.p1, "|upkeep"] } } : record);
    const words = (run: Promise<unknown>): Promise<string> => run.then(() => "none", (error: Error) => `${error.name}: ${error.message}`);
    const said = await words(backendOf(undefined, change).then(shadow));
    expect(said).toContain("does not reproduce its channels");
    expect(await words(backendOf(undefined, change, reader).then(shadow))).toBe(said);
    expect(dropped).toEqual([]);
  }, 120_000);

  it("keeps a game with another list than the pinned enumerator's and lets its thread go, with the words used for a record read here", async () => {
    const wrong = (record: NativeGameRecord): NativeGameRecord => (record.plan_index === 1 ? ({ ...record, forced_lists: [{ player: "p1", request_seq: 1, offered: ["switch 9"] }] } as NativeGameRecord) : record);
    const outcome = async (read?: RecordReader) => {
      const seen: unknown[] = [];
      const error = (await backendOf(undefined, wrong, read, { keep: (game) => Promise.resolve(void seen.push(game)) }).catch((e: unknown) => e)) as Error;
      return { seen, name: error.name, message: error.message };
    };
    const dropped: number[] = [];
    const here = await outcome();
    expect(here.seen).toHaveLength(1);
    expect(await outcome((line) => {
      const head = headOf(recordOf(line));
      return Promise.resolve(readRecord(line, head, () => void dropped.push(head.plan_index)));
    })).toEqual(here);
    expect(dropped).toEqual([1]);
  }, 120_000);
});

describe("the replay pool", () => {
  it("gives each caller its own game, whatever order the threads finish in", async () => {
    const pool = poolOf(3, standIn("await new Promise((next) => setTimeout(next, task.battle_id === 'game-0' ? 300 : 0)); return { replayed: { trace: task.battle_id } };"));
    const replayed = await Promise.all(Array.from({ length: 9 }, (_, n) => pool.replay(small(n))));
    expect(replayed.map(({ trace }) => trace)).toEqual(Array.from({ length: 9 }, (_, n) => `game-${n}`));
  });

  it("runs the games beside each other", async () => {
    // Each game waits until two are under way: one thread alone would never answer.
    const pool = poolOf(2, standIn("const channel = new BroadcastChannel('wave-pool-test'); const other = new Promise((next) => { channel.onmessage = next; }); const call = setInterval(() => channel.postMessage(1), 5); await other; await new Promise((next) => setTimeout(next, 50)); clearInterval(call); channel.close(); return { replayed: { trace: task.battle_id } };"));
    expect(await Promise.all([0, 1].map((n) => pool.replay(small(n))))).toHaveLength(2);
  }, 30_000);

  it("fails everybody who waits and everybody after when a thread ends, and starts no other", async () => {
    const pool = poolOf(2, standIn("if (task.battle_id === 'game-0') process.exit(0); await new Promise((next) => setTimeout(next, 60_000));"));
    const ended = await Promise.allSettled([1, 0, 2, 3].map((n) => pool.replay(small(n))));
    for (const one of ended) expect((one as PromiseRejectedResult).reason).toBeInstanceOf(ReplayPoolError);
    pool.warm();
    await expect(pool.replay(small(4))).rejects.toThrow("ended");
  });

  it("fails when a thread cannot load", async () => {
    await expect(poolOf(1, "data:text/javascript,throw new Error('x')").replay(small(0))).rejects.toThrow("a thread that replays the shadow's games failed");
  });

  it("passes on a failure's name and words and goes on with the next game", async () => {
    const pool = poolOf(1, standIn("return task.battle_id === 'game-0' ? { failure: { name: 'RunnerError', message: 'a rule' } } : { replayed: { trace: 1 } };"));
    const [failed, next] = await Promise.allSettled([pool.replay(small(0)), pool.replay(small(1))]);
    expect((failed as PromiseRejectedResult).reason).toMatchObject({ name: "RunnerError", message: "a rule" });
    expect(next).toMatchObject({ status: "fulfilled" });
  });

  it("lets every thread end what it started before it closes, tells who still waits, and closes twice", async () => {
    const heard: unknown[] = [];
    const channel = new BroadcastChannel("wave-pool-close");
    channel.onmessage = (event) => void heard.push((event as MessageEvent).data);
    // The second thread needs longer than the first, whose end must not cut it short.
    const pool = poolOf(2, standIn("globalThis.last = task.battle_id; if (task.battle_id === 'game-2') await new Promise(() => undefined); return { replayed: { trace: 1 } };", "const channel = new BroadcastChannel('wave-pool-close'); await new Promise((next) => setTimeout(next, globalThis.last === 'game-1' ? 300 : 0)); channel.postMessage(globalThis.last); await new Promise((next) => setTimeout(next, 50)); channel.close();"));
    await Promise.all([pool.replay(small(0)), pool.replay(small(1))]);
    const waiting = pool.replay(small(2)).catch((error: unknown) => error);
    await pool.close();
    expect(await waiting).toMatchObject({ name: "ReplayPoolError", message: "the threads that replay the shadow's games are closed" });
    await new Promise((next) => setTimeout(next, 50));
    channel.close();
    expect(heard).toHaveLength(2);
    await pool.close();
    await expect(pool.replay(small(3))).rejects.toThrow("closed");
  });

  it("ends a thread that does not close in time", async () => {
    const pool = poolOf(1, standIn("for (;;);"), 100);
    const waiting = pool.replay(small(0)).catch((error: unknown) => (error as Error).name);
    await new Promise((next) => setTimeout(next, 300));
    await pool.close();
    expect(await waiting).toBe("ReplayPoolError");
  });

  it("has at least one thread", () => {
    for (const size of [0, 1.5]) expect(() => new ReplayPool(size, SPEC)).toThrow("a whole number of at least 1");
  });
});

describe("the replay service", () => {
  it("replays a game on both engines, on Showdown alone when the record carried its steps, and closes the engine it opened", async () => {
    let opened = 0;
    let closed = 0;
    const service = createReplayService(SPEC, engine, () => ((opened += 1), { ...showdown(), closeAndWait: () => ((closed += 1), Promise.resolve()) }));
    const stepped = await service.answer(taskOf(0, { stepped: true }));
    expect(stepped).toMatchObject({ replayed: { trace: { battle_id: "game-0" } } });
    expect("replayed" in stepped && stepped.replayed.steps).toBeFalsy();
    expect(opened).toBe(0);
    for (const game of [0, 1]) expect(await service.answer(taskOf(game))).toMatchObject({ replayed: { steps: recorded[game] } });
    expect(opened).toBe(1);
    await service.close();
    expect(closed).toBe(1);
  }, 60_000);

  it("answers with the failure of a game", async () => {
    const service = createReplayService(SPEC, engine);
    expect(await service.answer(taskOf(0))).toEqual({ failure: { name: "WaveHostError", message: "a replay thread was given no native engine for a game's format" } });
    const thrown = createReplayService(SPEC, engine, () => {
      throw "words";
    });
    expect(await thrown.answer(taskOf(0))).toEqual({ failure: { name: "Error", message: "words" } });
  }, 60_000);

  it("opens the native engine by the format's command, and says so when it cannot start", async () => {
    const service = createReplayService({ ...SPEC, commands: { [GOLDEN_FORMAT]: { bin: "/nowhere/server", dex: "x", env: {} } } }, engine);
    expect(await service.answer(taskOf(0))).toMatchObject({ failure: { name: "WaveHostError", message: expect.stringMatching(/^the native replay of a wave record failed: /) as string } });
    await service.close();
  }, 60_000);

  it("refuses another Showdown than the play process runs", () => {
    expect(() => createReplayService({ ...SPEC, showdown_commit: "0".repeat(40) }, engine)).toThrow("another Showdown");
  });
});
