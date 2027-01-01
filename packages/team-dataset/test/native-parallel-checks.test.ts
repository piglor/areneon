// The shadow check and the re-score side by side (`parallel_checks`): they really overlap, every outcome is the one of the two run one after the other, and nothing
// is handed back before both have ended. The pinned Showdown stands in for the native engine.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { newStanding, runShadow, type ShadowInput, type ShadowReport } from "@areneon/native-engine-bridge";
import { activeFormatSample, actorRule, GOLDEN_FORMAT, loadEngine, type PolicyClient, readTrainingRunConfig, showdownBattleBackend, trainingTeamPool, type TrainingPool } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { BACKEND, classes, entitiesOf, ledgerOf, traceNamed } from "../../native-engine-bridge/test/shadow-support.ts";
import { type FinishedGames, NativeGenerationAborted, type NativeGenerationInput, type PlayedStream, playNativeGeneration } from "../src/native-generation.ts";
import { nativeHost, type NativeBackend } from "../src/native-host.ts";
import { readyWorkers, type RescoreInput, type RescoreWorker } from "../src/native-rescore.ts";
import { ReplayPool } from "../src/native-wave-pool.ts";

const engine = loadEngine();
const root = (path: string): string => fileURLToPath(new URL(`../../../${path}`, import.meta.url));
const raw = activeFormatSample(JSON.parse(readFileSync(root("fixtures/contracts/v1/training-run-config/valid/tiny.json"), "utf8"))) as { generation: Record<string, unknown> };
const backends = JSON.parse(readFileSync(root("fixtures/contracts/v1/training-run-config/valid/native-backend-full.json"), "utf8")).generation.backends;
const config = readTrainingRunConfig({ ...raw, generation: { ...raw.generation, backends } });
const POLICY = `policy:${"c".repeat(64)}`;
const TEAM = entitiesOf(traceNamed("x"));
let pool: TrainingPool;
let dir: string;
let ledger: ReturnType<typeof ledgerOf>;
beforeAll(() => {
  pool = trainingTeamPool(engine, config.generation.excluded_abilities);
  dir = mkdtempSync(join(tmpdir(), "areneon-parallel-checks-"));
  ledger = ledgerOf([{ count: 60, entities: TEAM }, { count: 22, entities: ["ability:p", "ability:q"], exercised: ["ability:p"] }, { count: 25, entities: ["ability:p"] }, { count: 25, entities: ["ability:q"] }]);
});
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const choiceOf = (query: Parameters<PolicyClient["ask"]>[1]): string => actorRule({ choices: query.candidates.filter((c) => !c.pending).map((c) => c.choice), pending: query.candidates.filter((c) => c.pending).map((c) => c.choice) });
const client = (): PolicyClient & { beginGame: () => Promise<void> } => ({
  beginGame: () => Promise.resolve(),
  ask: (_battle, query) => Promise.resolve({ schema_version: 1 as const, identity: query.identity, choice: choiceOf(query), source_policy_id: query.policy_id, elapsed_ms: 0, deadline_outcome: "in_time" } as never),
});
/** All the probability on the first candidate. */
const priorOf = (query: { candidates: readonly unknown[] }): number[] => query.candidates.map((_, i) => (i === 0 ? 1_000_000 : 0));
/** What the play answered with; `far`: not what the worker answers. */
const playedPriors = (far: boolean): RescoreInput["played"] => (decisions) => new Map(decisions.map(({ key, query }) => [key, far ? priorOf(query).reverse().map((p, i, all) => (all.length === 1 ? 0 : p)) : priorOf(query)]));

type Happened = string[];
const worker = (happened: Happened, before: () => Promise<void> = () => Promise.resolve()) => (): RescoreWorker => ({
  start: async () => {
    happened.push("rescore starts");
    await before();
  },
  close: () => (happened.push("rescore ends"), Promise.resolve()),
  ask: () => Promise.reject(new Error("no second forward")),
  evaluate: (_battle, query) => Promise.resolve({ identity: query.identity, prior_ppm: priorOf(query), value_ppm: 0, choice: choiceOf(query as never) }) as never,
});

/** Showdown as the native engine; in an attempt `corrupt` names, its games' last recorded step is another. */
const standIn = (corrupt: (attempt: number) => boolean = () => false): NativeBackend => {
  const real = showdownBattleBackend(engine) as never;
  const backend = nativeHost({ engine, command: { bin: "x", prefix: [], dex: "x" }, backend_commit: BACKEND.backend_commit, format_id: GOLDEN_FORMAT, teams: pool.teams, max_turns: config.generation.max_turns, natural: () => real, forcedBackend: () => real });
  let attempt = 0;
  return {
    ...backend,
    play: (entries, tools, ctx) => ((attempt = ctx.attempt), backend.play(entries, tools, ctx)),
    steps: (id) => (corrupt(attempt) ? backend.steps(id).map((step, i, all) => (i === all.length - 1 ? { ...step, state_sha256: "f".repeat(64) } : step)) : backend.steps(id)),
  };
};

interface Change {
  parallel?: boolean;
  processes?: number;
  early?: boolean;
  audit?: NativeGenerationInput["audit"];
  backend?: NativeBackend;
  corrupt?: (attempt: number) => boolean;
  far?: boolean;
  shadow?: (input: ShadowInput) => Promise<ShadowReport | null>;
  worker?: () => RescoreWorker;
  max_attempts?: number;
  on_played?: (played: PlayedStream) => void;
  on_finished?: (finished: FinishedGames) => void;
}
const play = (name: string, change: Change = {}) => {
  const out = join(dir, name);
  mkdirSync(out, { recursive: true });
  return playNativeGeneration({
    options: { engine, config, generation: 1, policy_id: POLICY, client: client(), pool },
    routed_policy_id: `policy:${"d".repeat(64)}`,
    out,
    standing: newStanding(ledger),
    backend: change.backend ?? standIn(change.corrupt),
    forms: { forms: [] } as never,
    classes,
    writers: 2,
    now: () => 1_800_000_000,
    route: (plan) => new Set(plan.filter((e) => e.game % 2 === 0).map((e) => e.game)),
    entities: () => TEAM,
    rescore: { worker: change.worker ?? worker([]), played: playedPriors(change.far === true) },
    ...(change.shadow === undefined ? {} : { shadow: change.shadow }),
    ...(change.max_attempts === undefined ? {} : { max_attempts: change.max_attempts }),
    ...(change.parallel === undefined ? {} : { parallel_checks: change.parallel }),
    ...(change.processes === undefined ? {} : { check_processes: change.processes }),
    ...(change.audit === undefined ? {} : { audit: change.audit }),
    ...(change.early === undefined ? {} : { early_checks: change.early }),
    ...(change.on_played === undefined ? {} : { on_played: change.on_played }),
    ...(change.on_finished === undefined ? {} : { on_finished: change.on_finished }),
  });
};
/** Every file of a directory with the hash of its bytes. */
const files = (name: string): Record<string, string> =>
  Object.fromEntries(
    (readdirSync(join(dir, name), { recursive: true, encoding: "utf8" }) as string[])
      .sort()
      .filter((path) => statSync(join(dir, name, path)).isFile())
      .map((path) => [path, createHash("sha256").update(readFileSync(join(dir, name, path))).digest("hex")]),
  );
/** A summary without its times. */
const untimed = (summary: object): unknown => JSON.parse(JSON.stringify(summary, (key, value: unknown) => (key === "ms" ? 0 : value)));
const failureOf = async (run: Promise<unknown>): Promise<NativeGenerationAborted> => {
  const error = await run.then(() => undefined, (e: unknown) => e);
  expect(error).toBeInstanceOf(NativeGenerationAborted);
  return error as NativeGenerationAborted;
};

describe("the shadow check beside the re-score", () => {
  it("runs both at once: each waits for the other to have started", async () => {
    let shadowStarted = (): void => undefined;
    let rescoreStarted = (): void => undefined;
    const shadowing = new Promise<void>((resolve) => (shadowStarted = resolve));
    const rescoring = new Promise<void>((resolve) => (rescoreStarted = resolve));
    const run = await play("both", {
      parallel: true,
      worker: worker([], () => (rescoreStarted(), shadowing)),
      shadow: async (input) => {
        shadowStarted();
        await rescoring;
        return runShadow(input);
      },
    });
    expect(run.summary.committed_attempt).toBe(1);
    expect(run.summary.shadow).toHaveLength(1);
    expect(run.summary.rescore?.sampled).toBeGreaterThan(0);
  }, 60_000);

  it("is off by default: the shadow starts when the re-score has ended", async () => {
    const happened: Happened = [];
    await play("serial", { worker: worker(happened), shadow: (input) => (happened.push("shadow starts"), runShadow(input)) });
    expect(happened).toEqual(["rescore starts", "rescore ends", "shadow starts"]);
  }, 60_000);

  it("commits the same files, events and summary as one after the other, also when the shadow finds a difference", async () => {
    for (const [name, corrupt] of [["clean", () => false], ["differs", (attempt: number) => attempt === 1]] as const) {
      const serial = await play(`${name}-serial`, { corrupt });
      const parallel = await play(`${name}-parallel`, { corrupt, parallel: true });
      expect(parallel.summary.committed_attempt).toBe(name === "clean" ? 1 : 2);
      expect(untimed(parallel.summary)).toEqual(untimed(serial.summary));
      expect(parallel.standing).toEqual(serial.standing);
      expect(files(`${name}-parallel`)).toEqual(files(`${name}-serial`));
    }
  }, 300_000);

  it("a re-score that fails voids the attempt as it does alone, after the shadow has ended, and what the shadow saw is kept", async () => {
    let ended = false;
    const shadow = async (input: ShadowInput): Promise<ShadowReport | null> => {
      const report = await runShadow(input);
      await new Promise((resolve) => setTimeout(resolve, 200));
      ended = true;
      return report;
    };
    const alone = await failureOf(play("far-serial", { far: true, corrupt: () => true, max_attempts: 1 }));
    const beside = await failureOf(play("far-parallel", { far: true, corrupt: () => true, max_attempts: 1, parallel: true, shadow }));
    expect(ended).toBe(true);
    expect(beside.message).toBe(alone.message);
    expect(beside.message).toMatch(/more than the reviewed bound/);
    expect(beside.summary.events).toEqual(alone.summary.events);
    expect(alone.summary.shadow).toEqual([]);
    expect(beside.summary.shadow[0]?.differences.length).toBeGreaterThan(0);
    expect(existsSync(join(dir, "far-parallel", "attempts"))).toBe(false);
    expect(files("far-parallel")).toEqual({});
  }, 120_000);

  it("a shadow that cannot run voids the attempt with its own words, after the re-score has ended", async () => {
    const happened: Happened = [];
    const shadow = (): Promise<never> => Promise.reject(new Error("the replay failed"));
    const failed = await failureOf(play("shadow-throws", { parallel: true, shadow, worker: worker(happened) }));
    expect(failed.message).toBe("the replay failed");
    expect(happened).toEqual(["rescore starts", "rescore ends"]);
    expect(files("shadow-throws")).toEqual({});
    // Both fail: the re-score's failure is the one that is told, as when it runs first.
    const both = await failureOf(play("both-throw", { parallel: true, shadow, far: true }));
    expect(both.message).toMatch(/more than the reviewed bound/);
  }, 120_000);

  it("writes a phase for the two together, beside their own", async () => {
    const log = join(dir, "phases.jsonl");
    writeFileSync(log, "");
    process.env.ARENEON_PHASE_LOG = log;
    try {
      await play("phases", { parallel: true });
    } finally {
      delete process.env.ARENEON_PHASE_LOG;
    }
    const phases = readFileSync(log, "utf8").trim().split("\n").map((line) => (JSON.parse(line) as { phase: string }).phase);
    expect(phases.filter((phase) => ["checks", "rescore", "shadow"].includes(phase)).sort()).toEqual(["checks", "rescore", "shadow"]);
    expect(phases.indexOf("checks")).toBeGreaterThan(Math.max(phases.indexOf("rescore"), phases.indexOf("shadow")));
  }, 60_000);

  it("is refused for a generation played in shares, whose parts replay their own games", async () => {
    await expect(playNativeGeneration({ parallel_checks: true, shares: {}, audit: { mode: "full", digest: () => Promise.resolve("") }, options: { generation: 1, config, pool } } as never)).rejects.toThrow(/shares/);
  });
});

describe("word of a stream that is written", () => {
  it("comes once for each attempt, before its checks begin, with the stream and the TrainingSet that are committed if they pass, and changes no file", async () => {
    for (const parallel of [false, true]) {
      const happened: Happened = [];
      const told: { played: PlayedStream; stream: string }[] = [];
      const name = `told-${String(parallel)}`;
      const corrupt = (attempt: number): boolean => attempt === 1; // the shadow voids the first attempt
      const run = await play(name, { corrupt, parallel, worker: worker(happened), on_played: (played) => (happened.push("stream written"), told.push({ played, stream: readFileSync(played.stream_path, "utf8") })) });
      expect(run.summary.committed_attempt).toBe(2);
      expect(happened).toEqual(Array.from({ length: 2 }, () => ["stream written", "rescore starts", "rescore ends"]).flat());
      expect(told.map(({ played }) => played.attempt)).toEqual([1, 2]);
      expect(told[1]?.stream).toBe(readFileSync(join(dir, name, "stream.jsonl"), "utf8"));
      expect(told[1]?.played.training_set).toEqual(JSON.parse(readFileSync(join(dir, name, "training-set.json"), "utf8")));
      await play(`${name}-not`, { corrupt, parallel });
      expect(files(name)).toEqual(files(`${name}-not`));
    }
  }, 300_000);
});

describe("word of games that are finished", () => {
  it("comes once for each attempt, before its stream is written, with the Episodes in the stream's order and their examples as the stream then holds them, and changes no file", async () => {
    const happened: string[] = [];
    const told: { finished: FinishedGames; written: boolean; lines: string }[] = [];
    const corrupt = (attempt: number): boolean => attempt === 1; // the shadow voids the first attempt
    const change = { corrupt, parallel: true }; // half of the games are played on Showdown
    const body = (path: string): string => readFileSync(path, "utf8").split("\n").slice(1).join("\n");
    const run = await play("finished", {
      ...change,
      on_played: () => void happened.push("stream written"),
      on_finished: (finished) => {
        happened.push("games finished");
        told.push({ finished, written: existsSync(join(finished.spool, "..", "stream.jsonl")), lines: finished.episodes.map((hash) => body(join(finished.spool, `${hash}.jsonl`))).join("") });
      },
    });
    expect(run.summary.committed_attempt).toBe(2);
    expect(run.summary.native.routed_games).toBeGreaterThan(0);
    expect(happened).toEqual(["games finished", "stream written", "games finished", "stream written"]);
    expect(told.map(({ finished, written }) => [finished.attempt, written])).toEqual([[1, false], [2, false]]);
    expect(told[1]?.finished.episodes).toEqual((JSON.parse(readFileSync(join(dir, "finished", "training-set.json"), "utf8")) as { episode_hashes: string[] }).episode_hashes);
    expect(told[1]?.lines).toBe(readFileSync(join(dir, "finished", "stream.jsonl"), "utf8"));
    await play("finished-not", change);
    expect(files("finished")).toEqual(files("finished-not"));
  }, 300_000);
});

describe("the two checks in several parts", () => {
  it("commits the same files, events and summary as in one part, also when the shadow finds a difference, with the two checks one after the other or at once", async () => {
    for (const [name, corrupt] of [["clean", () => false], ["differs", (attempt: number) => attempt === 1]] as const) {
      const happened: Happened = [];
      const one = await play(`parts-${name}-1`, { corrupt });
      const three = await play(`parts-${name}-3`, { corrupt, processes: 3, worker: worker(happened) });
      const both = await play(`parts-${name}-both`, { corrupt, processes: 3, parallel: true });
      const attempts = name === "clean" ? 1 : 2;
      expect(three.summary.committed_attempt).toBe(attempts);
      expect(happened.filter((what) => what === "rescore starts")).toHaveLength(3 * attempts);
      expect(happened.filter((what) => what === "rescore ends")).toHaveLength(3 * attempts);
      for (const [run, dirname] of [[three, `parts-${name}-3`], [both, `parts-${name}-both`]] as const) {
        expect(untimed(run.summary)).toEqual(untimed(one.summary));
        expect(run.standing).toEqual(one.standing);
        expect(files(dirname)).toEqual(files(`parts-${name}-1`));
      }
    }
  }, 300_000);

  it("tells the backend ahead of exactly the games the shadow then asks for, and nothing with one part", async () => {
    for (const processes of [1, 2]) {
      const ahead: string[] = [];
      const asked: string[] = [];
      const backend = standIn();
      await play(`ahead-${processes}`, { processes, backend: { ...backend, ahead: (ids) => void ahead.push(...ids), replay: (id) => (asked.push(id), backend.replay(id)) } });
      expect(asked.length).toBeGreaterThan(0);
      expect(ahead).toEqual(processes === 1 ? [] : asked);
    }
  }, 120_000);

  it("a replay thread that dies aborts the generation and leaves nothing", async () => {
    const replays = new ReplayPool(2, {} as never, `data:text/javascript,${encodeURIComponent("export const createReplayService = () => ({ answer: () => process.exit(0), close: async () => undefined });")}`);
    const backend = standIn();
    const waiting = new Map<string, Promise<unknown>>();
    const failed = await failureOf(
      play("thread-dies", {
        processes: 2,
        max_attempts: 1,
        backend: {
          ...backend,
          ahead: (ids) => {
            for (const id of ids) {
              const one = replays.replay({ battle_id: id } as never);
              one.catch(() => undefined);
              waiting.set(id, one);
            }
          },
          replay: async (id) => (await waiting.get(id)) as never,
        },
      }),
    );
    expect(failed.message).toBe("a thread that replays the shadow's games ended");
    expect(failed.summary.shadow).toEqual([]);
    expect(files("thread-dies")).toEqual({});
    await replays.close();
  }, 60_000);

  it("is a whole number of at least 1, and one for a generation played in shares", async () => {
    for (const processes of [0, 1.5]) await expect(play(`parts-${processes}`, { processes })).rejects.toThrow("a whole number of at least 1");
    await expect(playNativeGeneration({ check_processes: 2, shares: {}, audit: { mode: "full", digest: () => Promise.resolve("") }, options: { generation: 1, config, pool } } as never)).rejects.toThrow(/shares/);
  });
});

describe("the checks started when the last native game is written", () => {
  /** A backend that says which games it is told ahead. */
  const telling = (happened: Happened, corrupt?: (attempt: number) => boolean): NativeBackend => ({ ...standIn(corrupt), ahead: (ids) => void happened.push(`ahead ${[...ids].sort().join(" ")}`) });

  it("commits the same files, events and summary, and has begun before word of the stream", async () => {
    const late: Happened = [];
    const serial = await play("early-off", { parallel: true, processes: 2, backend: telling(late), worker: worker(late), on_played: () => void late.push("stream told") });
    const happened: Happened = [];
    const run = await play("early-on", { parallel: true, processes: 2, early: true, backend: telling(happened), worker: worker(happened), on_played: () => void happened.push("stream told") });
    expect(late[0]).toBe("stream told");
    const sample = late.find((what) => what.startsWith("ahead"));
    expect(sample).toMatch(/^ahead ./);
    // The sample named early is the one the shadow draws.
    expect(happened.slice(0, 4)).toEqual(["rescore starts", "rescore starts", sample, "stream told"]);
    expect(happened.filter((what) => what.startsWith("ahead"))).toEqual([sample, sample]);
    expect(happened.filter((what) => what === "rescore ends")).toHaveLength(2);
    expect(untimed(run.summary)).toEqual(untimed(serial.summary));
    expect(run.standing).toEqual(serial.standing);
    expect(files("early-on")).toEqual(files("early-off"));
  }, 600_000);

  it("a difference found by either check has the outcome it has without it", async () => {
    const corrupt = (attempt: number): boolean => attempt === 1;
    const alone = await play("early-corrupt-off", { parallel: true, corrupt });
    const run = await play("early-corrupt-on", { parallel: true, early: true, corrupt });
    expect(run.summary.events).toEqual(alone.summary.events);
    expect(run.summary.events.length).toBeGreaterThan(0);
    expect(run.standing).toEqual(alone.standing);
    expect(files("early-corrupt-on")).toEqual(files("early-corrupt-off"));
    const failed = await failureOf(play("early-far", { parallel: true, early: true, far: true }));
    expect(failed.message).toMatch(/more than the reviewed bound/);
    expect(files("early-far")).toEqual({});
  }, 600_000);

  it("a worker that fails to start early is replaced, and only a second failure fails the re-score", async () => {
    const run = (name: string, failures: number): { done: ReturnType<typeof play>; happened: Happened } => {
      const happened: Happened = [];
      let starts = 0;
      return { happened, done: play(name, { parallel: true, early: true, worker: worker(happened, () => (++starts <= failures ? Promise.reject(new Error("no start")) : Promise.resolve())) }) };
    };
    const once = run("early-start-once", 1);
    expect((await once.done).summary.committed_attempt).toBe(1);
    expect(once.happened).toEqual(["rescore starts", "rescore ends", "rescore starts", "rescore ends"]);
    const twice = run("early-start-twice", 2);
    expect((await failureOf(twice.done)).message).toMatch(/could not score the sample/);
  }, 600_000);

  it("an attempt that fails before the checks ends the workers it started", async () => {
    const happened: Happened = [];
    const failed = await failureOf(play("early-dies", { parallel: true, processes: 2, early: true, worker: worker(happened), on_played: () => { throw new Error("the attempt fails here"); } }));
    expect(failed.message).toBe("the attempt fails here");
    expect(happened).toEqual(["rescore starts", "rescore starts", "rescore ends", "rescore ends"]);
    expect(files("early-dies")).toEqual({});
  }, 600_000);

  it("an attempt that fails between its last written game and the end of the stream ends them too", async () => {
    const all = ["rescore starts", "rescore starts", "rescore ends", "rescore ends"];
    const common = { parallel: true, processes: 2, early: true } as const;
    const thrown: Happened = [];
    const failed = await failureOf(play("early-dies-in", { ...common, worker: worker(thrown), on_finished: () => { throw new Error("the attempt fails here"); } }));
    expect(failed.message).toBe("the attempt fails here");
    expect(thrown).toEqual(all);
    // The audit's floor asks for more digests when every game is written. One that differs voids the attempt. Before that nothing is audited here.
    const differs: Happened = [];
    const audit = { mode: "sampled", stride: 1_000, floor: (eligible: number) => eligible, seat: () => differs.length > 0, digest: () => Promise.resolve("0".repeat(64)) } as const;
    const voided = await failureOf(play("early-floor", { ...common, worker: worker(differs), audit, max_attempts: 1 }));
    expect(voided.message).toBe("the generation was not committed within 1 attempts");
    expect(differs).toEqual(all);
  }, 600_000);

  it("is refused without the checks beside each other", async () => {
    await expect(play("early-alone", { early: true })).rejects.toThrow("early_checks needs parallel_checks and rescore");
  }, 60_000);
});

describe("readyWorkers", () => {
  it("hands out the started ones first, then new ones, and closes what is left", async () => {
    const happened: Happened = [];
    const ready = readyWorkers(worker(happened), 1);
    expect(happened).toEqual(["rescore starts"]);
    const [first, second] = [ready.worker(), ready.worker()];
    await first.start();
    expect(happened).toHaveLength(1);
    await expect(first.ask("b", {} as never)).rejects.toThrow("no second forward");
    await second.start();
    expect(happened).toEqual(["rescore starts", "rescore starts"]);
    await ready.close();
    expect(happened).toHaveLength(2); // both are the caller's now
    await readyWorkers(() => ({ ...worker(happened)(), close: () => Promise.reject(new Error("no close")) }), 1).close();
  });
});
