// The probe-rows shadow on threads (`rows-check.ts`): it gives the report this process gives, a planted difference is found whichever thread has the Episode, and a thread
// that ends, fails or runs another feature set fails the check. Then the generation: the check beside the two others gives the outcome of the checks one after the other.
import { createHash } from "node:crypto";
import { cpSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import type { BackendAdmission } from "@areneon/differential";
import { newStanding, runShadow, type ShadowInput, type ShadowReport } from "@areneon/native-engine-bridge";
import { activeFormatSample, actorRule, compareSidecarRows, type FeatureConfigs, featureSetup, GOLDEN_FORMAT, loadEngine, type PolicyClient, readTrainingRunConfig, type RowsEpisode, showdownBattleBackend, trainingTeamPool, type TrainingPool, type TrainingRunConfig } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { BACKEND, classes, entitiesOf, ledgerOf, traceNamed } from "../../native-engine-bridge/test/shadow-support.ts";
import { NativeGenerationAborted, type NativeGenerationInput, playNativeGeneration } from "../src/native-generation.ts";
import { nativeHost, type NativeBackend } from "../src/native-host.ts";
import type { RescoreInput, RescoreWorker } from "../src/native-rescore.ts";
import { compareRowsOnThreads, RowsCheckError } from "../src/rows-check.ts";
import { createRowsService, type RowsServiceSpec } from "../src/rows-service.ts";

const engine = loadEngine();
const root = (path: string): string => fileURLToPath(new URL(`../../../${path}`, import.meta.url));
const json = (path: string): never => JSON.parse(readFileSync(path, "utf8")) as never;
const raw = activeFormatSample(json(root("fixtures/contracts/v1/training-run-config/valid/tiny.json"))) as { generation: object; model: { encoder: object } };
const { backends } = (json(root("fixtures/contracts/v1/training-run-config/valid/native-backend-full.json")) as { generation: { backends: object[] } }).generation;
const withSet = (hash: string): TrainingRunConfig => readTrainingRunConfig({ ...raw, generation: { ...raw.generation, backends }, model: { ...raw.model, encoder: { ...raw.model.encoder, options: { candidate_features: { feature_set: "probe-damage/1", feature_set_hash: hash } } } } });
const POLICY = `policy:${"c".repeat(64)}`;
const TEAM = entitiesOf(traceNamed("x"));
let config: TrainingRunConfig;
let features: FeatureConfigs;
let hash = "";
let pool: TrainingPool;
let dir: string;
let ledger: BackendAdmission;
/** An attempt's Episodes and rows files, as the check finds them. */
let kept: { episodes: RowsEpisode[]; dir: string };

beforeAll(async () => {
  try {
    featureSetup(engine, withSet("0".repeat(64)));
  } catch (error) {
    hash = /computes as ([0-9a-f]{64})/.exec((error as Error).message)?.[1] as string;
  }
  config = withSet(hash);
  features = (featureSetup(engine, config) as NonNullable<ReturnType<typeof featureSetup>>).configs;
  pool = trainingTeamPool(engine, config.generation.excluded_abilities);
  dir = mkdtempSync(join(tmpdir(), "areneon-rows-check-"));
  ledger = ledgerOf([{ count: 60, entities: TEAM }, { count: 22, entities: ["ability:p", "ability:q"], exercised: ["ability:p"] }, { count: 25, entities: ["ability:p"] }, { count: 25, entities: ["ability:q"] }]);
  const at = join(dir, "kept");
  mkdirSync(at);
  await play("kept-run", {
    compare_rows: (episodes, rows) => {
      cpSync(rows, join(at, "features"), { recursive: true });
      kept = { episodes: episodes.map(({ hash: name, path }) => (cpSync(path, join(at, `${name}.json`)), { hash: name, path: join(at, `${name}.json`) })), dir: join(at, "features") };
      return here(episodes, rows);
    },
  });
}, 600_000);
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const here = (episodes: readonly RowsEpisode[], rows: string) => compareSidecarRows({ engine, configs: features, known_synthetic: pool.known_synthetic }, episodes, rows);
const specOf = (change: Partial<RowsServiceSpec> = {}): RowsServiceSpec => ({ config, showdown_commit: engine.commit, feature_set_hash: hash, known_synthetic: [...pool.known_synthetic], ...change });
const untimed = (value: unknown): unknown => JSON.parse(JSON.stringify(value, (key, found: unknown) => (key === "ms" ? 0 : found)));
/** The kept rows files with a changed row in the Episodes `which` names. */
const planted = (name: string, which: readonly number[]): string => {
  const at = join(dir, name);
  cpSync(kept.dir, at, { recursive: true });
  for (const index of which) {
    const path = join(at, `${kept.episodes[index]?.hash}.rows.json`);
    const file = json(path) as { rows: { rows: { slot: number }[] }[] };
    const row = file.rows.flatMap(({ rows }) => rows)[0] as { slot: number };
    row.slot += 1;
    writeFileSync(path, JSON.stringify(file));
  }
  return at;
};
/** A service that answers through `body`, which has the task and the real service's `answer` for it. */
const threadOf = (body: string): string => {
  const real = JSON.stringify(new URL("../src/rows-service.ts", import.meta.url).href);
  return `data:text/javascript,${encodeURIComponent(`import { createRowsService as real } from ${real}; export const createRowsService = (spec) => { const service = real(spec); return { close: () => service.close(), async answer(task) { ${body} return service.answer(task); } }; };`)}`;
};

describe("the comparison of the rows on threads", () => {
  it("gives the report of this process, with one thread and with more than there are Episodes", async () => {
    const alone = await here(kept.episodes, kept.dir);
    expect(alone.rows).toBeGreaterThan(0);
    expect(alone.differences).toEqual([]);
    for (const threads of [1, 3, kept.episodes.length + 1]) expect(untimed(await compareRowsOnThreads(threads, specOf(), kept.episodes, kept.dir))).toEqual(untimed(alone));
    expect(await compareRowsOnThreads(3, specOf(), [], kept.dir)).toEqual({ episodes: 0, rows: 0, without_sidecar: 0, differences: [], ms: 0 });
  }, 300_000);

  it("finds a planted difference in any Episode, names them in the Episodes' order, and counts one without a rows file", async () => {
    const last = kept.episodes.length - 1;
    for (const which of [[0], [last], [0, last]]) {
      const at = planted(`planted-${which.join("-")}`, which);
      const alone = await here(kept.episodes, at);
      expect(alone.differences.map(({ episode_hash }) => episode_hash)).toEqual(which.map((index) => kept.episodes[index]?.hash));
      expect(untimed(await compareRowsOnThreads(2, specOf(), kept.episodes, at))).toEqual(untimed(alone));
    }
    const missing = planted("missing", []);
    rmSync(join(missing, `${kept.episodes[1]?.hash}.rows.json`));
    const alone = await here(kept.episodes, missing);
    expect(alone.without_sidecar).toBe(1);
    expect(untimed(await compareRowsOnThreads(2, specOf(), kept.episodes, missing))).toEqual(untimed(alone));
  }, 300_000);

  it("fails with the words of this process when an Episode is not the one its name addresses", async () => {
    const wrong = kept.episodes.map((episode, index) => (index === 1 ? { ...episode, path: kept.episodes[0]?.path as string } : episode));
    const said = await here(wrong, kept.dir).catch((error: unknown) => error as Error);
    const beside = await compareRowsOnThreads(2, specOf(), wrong, kept.dir).catch((error: unknown) => error as Error);
    expect((said as Error).message).toMatch(/does not read back/);
    expect((beside as Error).message).toBe((said as Error).message);
  }, 120_000);

  it("fails when a thread ends or fails at one Episode, and never reports", async () => {
    const name = JSON.stringify(kept.episodes.at(-1)?.hash);
    for (const [what, said] of [["process.exit(0);", "ended"], ["setImmediate(() => { throw new Error('x'); }); await new Promise(() => undefined);", "failed"]] as const) {
      const run = compareRowsOnThreads(2, specOf(), kept.episodes, kept.dir, threadOf(`if (task.episode.hash === ${name}) { ${what} }`));
      await expect(run).rejects.toThrow(RowsCheckError);
      await expect(run).rejects.toThrow(`a thread that checks the damage rows ${said}`);
    }
  }, 120_000);

  it("answers one Episode at a time with its own report, or with the name and the words of the failure", async () => {
    const service = createRowsService(specOf(), engine);
    const [first, second] = kept.episodes as [RowsEpisode, RowsEpisode];
    expect(untimed(await service.answer({ episode: first, dir: kept.dir }))).toEqual(untimed({ report: await here([first], kept.dir) }));
    expect(await service.answer({ episode: { hash: first.hash, path: second.path }, dir: kept.dir })).toEqual({ failure: { name: "Error", message: "an Episode does not read back as the one its name addresses" } });
    await service.close();
  }, 120_000);

  it("fails when a thread has another Showdown or another feature set than the play process", async () => {
    for (const change of [{ showdown_commit: "0".repeat(40) }, { feature_set_hash: "0".repeat(64) }]) {
      expect(() => createRowsService(specOf(change), engine)).toThrow(/than the play process/);
      await expect(compareRowsOnThreads(2, specOf(change), kept.episodes, kept.dir)).rejects.toThrow("a thread that checks the damage rows failed");
    }
    expect(() => createRowsService(specOf({ config: readTrainingRunConfig(raw) }), engine)).toThrow(/names no candidate feature set/);
    await expect(compareRowsOnThreads(0, specOf(), kept.episodes, kept.dir)).rejects.toThrow("a whole number of at least 1");
  }, 120_000);
});

// ---- the generation ----

const choiceOf = (query: Parameters<PolicyClient["ask"]>[1]): string => actorRule({ choices: query.candidates.filter((c) => !c.pending).map((c) => c.choice), pending: query.candidates.filter((c) => c.pending).map((c) => c.choice) });
const client = () => ({
  featureSet: { feature_set: "probe-damage/1", feature_set_hash: hash },
  beginGame: () => Promise.resolve(),
  ask: (_battle: unknown, query: Parameters<PolicyClient["ask"]>[1]) => Promise.resolve({ schema_version: 1 as const, identity: query.identity, choice: choiceOf(query), source_policy_id: query.policy_id, elapsed_ms: 0, deadline_outcome: "in_time" }),
});
const priorOf = (query: { candidates: readonly unknown[] }): number[] => query.candidates.map((_, i) => (i === 0 ? 1_000_000 : 0));
const playedPriors = (far: boolean): RescoreInput["played"] => (decisions) => new Map(decisions.map(({ key, query }) => [key, far ? priorOf(query).reverse().map((p, i, all) => (all.length === 1 ? 0 : p)) : priorOf(query)]));
const worker = (happened: string[]) => (): RescoreWorker => ({
  start: () => (happened.push("rescore starts"), Promise.resolve()),
  close: () => (happened.push("rescore ends"), Promise.resolve()),
  ask: () => Promise.reject(new Error("no second forward")),
  evaluate: (_battle, query) => Promise.resolve({ identity: query.identity, prior_ppm: priorOf(query), value_ppm: 0, choice: choiceOf(query as never) }) as never,
});
const standIn = (): NativeBackend => {
  const real = showdownBattleBackend(engine) as never;
  return nativeHost({ engine, command: { bin: "x", prefix: [], dex: "x" }, backend_commit: BACKEND.backend_commit, format_id: GOLDEN_FORMAT, teams: pool.teams, max_turns: config.generation.max_turns, natural: () => real, forcedBackend: () => real });
};
interface Change extends Pick<NativeGenerationInput, "compare_rows" | "on_probe_rows" | "parallel_checks" | "check_processes" | "on_played" | "max_attempts" | "shadow"> {
  far?: boolean;
  happened?: string[];
}
function play(name: string, { far = false, happened = [], ...change }: Change = {}) {
  const out = join(dir, name);
  mkdirSync(out, { recursive: true });
  return playNativeGeneration({
    options: { engine, config, generation: 1, policy_id: POLICY, client: client() as never, pool, features },
    routed_policy_id: `policy:${"d".repeat(64)}`,
    out,
    standing: newStanding(ledger),
    backend: standIn(),
    forms: { forms: [] } as never,
    classes,
    writers: 2,
    now: () => 1_800_000_000,
    route: (plan, standing) => new Set(standing.mode === "native" ? plan.filter((e) => e.game % 2 === 0).map((e) => e.game) : []),
    entities: () => TEAM,
    rescore: { worker: worker(happened), played: playedPriors(far) },
    ...change,
  });
}
const files = (name: string): Record<string, string> =>
  Object.fromEntries((readdirSync(join(dir, name), { recursive: true, encoding: "utf8" }) as string[]).sort().filter((path) => statSync(join(dir, name, path)).isFile()).map((path) => [path, createHash("sha256").update(readFileSync(join(dir, name, path))).digest("hex")]));
/** The comparison, with the first row of the first Episode's file changed before it. */
const changed: NonNullable<NativeGenerationInput["compare_rows"]> = (episodes, rows) => {
  const path = join(rows, `${episodes[0]?.hash}.rows.json`);
  const file = json(path) as { rows: { rows: { slot: number }[] }[] };
  (file.rows.flatMap((one) => one.rows)[0] as { slot: number }).slot += 1;
  writeFileSync(path, JSON.stringify(file));
  return here(episodes, rows);
};
const failureOf = async (run: Promise<unknown>): Promise<NativeGenerationAborted> => {
  const error = await run.then(() => undefined, (e: unknown) => e);
  expect(error).toBeInstanceOf(NativeGenerationAborted);
  return error as NativeGenerationAborted;
};

describe("the damage row check beside the two other checks", () => {
  it("commits the same files, events and summary as one after the other, on threads or not", async () => {
    const serial = await play("serial");
    for (const [name, change] of [["alone", {}], ["beside", { compare_rows: here }], ["threads", { check_processes: 2, compare_rows: (episodes: readonly RowsEpisode[], rows: string) => compareRowsOnThreads(2, specOf(), episodes, rows) }]] as const) {
      const run = await play(name, { parallel_checks: true, ...change });
      expect(untimed(run.summary)).toEqual(untimed(serial.summary));
      expect(run.summary.probe_rows[0]?.rows).toBeGreaterThan(0);
      expect(run.standing).toEqual(serial.standing);
      expect(files(name)).toEqual(files("serial"));
    }
  }, 600_000);

  it("runs while the others run, after word of the stream; one after the other it still comes before both and before that word", async () => {
    const order = async (parallel: boolean): Promise<string[]> => {
      const happened: string[] = [];
      await play(`order-${String(parallel)}`, {
        parallel_checks: parallel,
        happened,
        on_played: () => void happened.push("stream told"),
        compare_rows: async (episodes, rows) => {
          happened.push("rows start");
          const report = await here(episodes, rows);
          // Beside the others: it ends only when both have ended.
          while (parallel && !(happened.includes("rescore ends") && happened.includes("shadow ends"))) await new Promise((resolve) => setTimeout(resolve, 20));
          happened.push("rows end");
          return report;
        },
        shadow: async (input: ShadowInput): Promise<ShadowReport | null> => {
          const report = await runShadow(input);
          happened.push("shadow ends");
          return report;
        },
      });
      return happened;
    };
    const beside = await order(true);
    expect(beside[0]).toBe("stream told");
    expect(beside.at(-1)).toBe("rows end");
    expect(await order(false)).toEqual(["rows start", "rows end", "stream told", "rescore starts", "rescore ends", "shadow ends"]);
  }, 600_000);

  it("runs before the others when it has only this process to run in: it gives no other work a turn, and a worker that starts meanwhile would pass its time limit", async () => {
    const happened: string[] = [];
    await play("blocking", { parallel_checks: true, happened, on_played: () => void happened.push("stream told"), on_probe_rows: () => void happened.push("rows seen") });
    expect(happened).toEqual(["rows seen", "stream told", "rescore starts", "rescore ends"]);
  }, 600_000);

  it("a row that differs voids the attempt as it does alone, whatever the re-score says: native play stops and Showdown plays the generation", async () => {
    const alone = await play("differs-serial", { compare_rows: changed });
    for (const far of [false, true]) {
      const beside = await play(`differs-${String(far)}`, { compare_rows: changed, parallel_checks: true, far });
      expect(beside.summary.events.map((event) => [event.kind, event.cause])).toEqual([["mode", "canary_failure"]]);
      expect(beside.summary.attempts.map(({ attempt, canary_failed }) => [attempt, canary_failed])).toEqual([[1, true], [2, false]]);
      expect(beside.summary.events).toEqual(alone.summary.events);
      expect(untimed(beside.summary.probe_rows)).toEqual(untimed(alone.summary.probe_rows));
      expect(beside.summary.native).toEqual(alone.summary.native);
      expect(beside.standing).toEqual(alone.standing);
      expect(files(`differs-${String(far)}`)).toEqual(files("differs-serial"));
    }
  }, 600_000);

  it("a check that cannot run ends the generation with its own words, after the others have ended, and leaves nothing", async () => {
    for (const parallel_checks of [false, true]) {
      const happened: string[] = [];
      const name = `cannot-${String(parallel_checks)}`;
      const failed = await failureOf(play(name, { parallel_checks, happened, far: true, compare_rows: () => Promise.reject(new RowsCheckError("a thread that checks the damage rows ended")) }));
      expect(failed.message).toBe("a thread that checks the damage rows ended");
      expect(happened).toEqual(parallel_checks ? ["rescore starts", "rescore ends"] : []);
      expect(files(name)).toEqual({});
    }
  }, 600_000);

  it("a re-score that fails deletes nothing the row check still reads", async () => {
    let read = 0;
    const failed = await failureOf(play("far", {
      parallel_checks: true,
      far: true,
      compare_rows: async (episodes, rows) => {
        await new Promise((resolve) => setTimeout(resolve, 1_500));
        const report = await here(episodes, rows);
        read = report.rows;
        return report;
      },
    }));
    expect(read).toBeGreaterThan(0);
    expect(failed.message).toMatch(/more than the reviewed bound/);
    expect(files("far")).toEqual({});
  }, 600_000);
});
