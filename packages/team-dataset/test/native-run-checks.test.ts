// The loop's `--parallel-checks`, `--check-processes` and `--rescore-every-graph` reach the generation: the members it writes into the standing file are the ones the play side reads.
import { mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { activeFormatSample, configuredSetHash, loadEngine, readTrainingRunConfig, trainingTeamPool } from "@areneon/showdown-bridge";
import { afterEach, expect, it, vi } from "vitest";
import { entitiesOf, ledgerOf, traceNamed } from "../../native-engine-bridge/test/shadow-support.ts";
import { harnessConfigs } from "../src/differential-mechanics.ts";
import { poolHash } from "../src/differential-battle.ts";
import type { NativeGenerationInput } from "../src/native-generation.ts";
import { nativeRunnerWith } from "../src/native-run.ts";
import type { WaveBackendOptions } from "../src/native-wave-host.ts";
import { scriptedHost } from "./support/fake-wave-host.ts";

const asked = vi.hoisted((): NativeGenerationInput[] => []);
vi.mock("../src/native-generation.ts", async (original) => ({
  ...(await original<typeof import("../src/native-generation.ts")>()),
  playNativeGeneration: (input: NativeGenerationInput) => (asked.push(input), Promise.reject(new Error("only the input is wanted"))),
}));
/** The number of replay threads each generation's native host was given; undefined: none. */
const threads = vi.hoisted((): (number | undefined)[] => []);
vi.mock("../src/native-wave-host.ts", async (original) => {
  const real = await original<typeof import("../src/native-wave-host.ts")>();
  return { ...real, waveBackend: (options: WaveBackendOptions) => (threads.push((options.replays as { size?: number } | undefined)?.size), real.waveBackend(options)) };
});
/** What each comparison on threads was asked. */
const compared = vi.hoisted((): unknown[][] => []);
vi.mock("../src/rows-check.ts", async (original) => ({ ...(await original<object>()), compareRowsOnThreads: (...given: unknown[]) => (compared.push(given), Promise.resolve()) }));
/** What the writers' threads were started with. */
const started = vi.hoisted((): unknown[][] => []);
const kept = vi.hoisted((): unknown[][] => []);
vi.mock("../src/writer-pool.ts", async (original) => ({ ...(await original<object>()), writerThreads: (...given: unknown[]) => void started.push(given), keptWriterThreads: (...given: unknown[]) => void kept.push(given) }));
const scratch = mkdtempSync(join(tmpdir(), "areneon-run-checks-"));
afterEach(() => {
  vi.unstubAllEnvs();
  rmSync(scratch, { recursive: true, force: true });
});

it("runs the two checks after the play at once when the standing file says so, and one after the other when it does not", async () => {
  const sample = (name: string): { generation: Record<string, unknown> } => JSON.parse(readFileSync(fileURLToPath(new URL(`../../../fixtures/contracts/v1/training-run-config/valid/${name}.json`, import.meta.url)), "utf8"));
  const tiny = activeFormatSample(sample("tiny")) as { generation: Record<string, unknown> };
  const config = readTrainingRunConfig({ ...tiny, generation: { ...tiny.generation, backends: sample("native-backend-full").generation.backends } });
  const engine = loadEngine();
  const pool = trainingTeamPool(engine, config.generation.excluded_abilities);
  for (const name of ["PYTHON", "PYTHONPATH", "DATA"]) vi.stubEnv(`ARENEON_NINJASK_${name}`, "/nowhere");
  const state = { ledger: ledgerOf([{ count: 60, entities: entitiesOf(traceNamed("x")) }], poolHash(pool)), routing: { routing_format: 1, tier: "provisional", experiment_arm: false }, events: [], committed: [], journaled: [], last_committed: 0 };
  const run = nativeRunnerWith({ audit: () => ({ digest: () => Promise.resolve(""), close: () => Promise.resolve() }), wave_host: () => scriptedHost([]) as never });
  for (const change of [{}, { parallel_checks: false }, { parallel_checks: true }, { check_processes: 3 }, { played: join(scratch, "played.json"), finished: join(scratch, "finished.json") }, { rescore_every_graph: true }, { parallel_checks: true, early_checks: true }]) {
    const context = { engine, config, generation: 1, pair: { preview: "a".repeat(64), battle: "b".repeat(64) }, policy_id: `policy:${"c".repeat(64)}`, routed_policy_id: `policy:${"d".repeat(64)}`, client: {}, pool, out: "/nowhere", state: { ...state, ...change }, native_wave: {}, batch1: () => ({}) };
    await expect(run(context as never)).rejects.toThrow("only the input is wanted");
  }
  expect(asked.map((input) => input.parallel_checks)).toEqual([false, false, true, false, false, false, true]);
  // The checks start when the last native game is written only when the standing file says so.
  expect(asked.map((input) => input.early_checks)).toEqual([undefined, undefined, undefined, undefined, undefined, undefined, true]);
  // The number of parts of each check: 1 unless the standing file names another. Only then has the backend threads to give its replays to.
  expect(asked.map((input) => input.check_processes)).toEqual([1, 1, 1, 3, 1, 1, 1]);
  expect(threads).toEqual([undefined, undefined, undefined, 3, undefined, undefined, undefined]);
  expect(asked.every((input) => input.compare_rows === undefined)).toBe(true); // a run without damage rows has none to compare
  // Word of a written stream is left where the standing file says, whole, and only when it says so.
  expect(asked.map((input) => input.on_played !== undefined)).toEqual([false, false, false, false, true, false, false]);
  const played = { attempt: 1, stream_path: "/nowhere/stream.jsonl", training_set: { examples: 3 } };
  asked[4]?.on_played?.(played as never);
  expect(readdirSync(scratch)).toEqual(["played.json"]);
  expect(JSON.parse(readFileSync(join(scratch, "played.json"), "utf8"))).toEqual(played);
  expect(asked.map((input) => input.on_finished !== undefined)).toEqual([false, false, false, false, true, false, false]);
  const finished = { attempt: 1, spool: "/nowhere/spool", episodes: ["b", "a"] };
  asked[4]?.on_finished?.(finished);
  expect(JSON.parse(readFileSync(join(scratch, "finished.json"), "utf8"))).toEqual(finished);
  // A session that begins the next generation early is told as well, with or without a file.
  for (const named of [{}, { finished: join(scratch, "told.json") }]) {
    const told = vi.fn();
    const context = { engine, config, generation: 1, pair: { preview: "a".repeat(64), battle: "b".repeat(64) }, policy_id: `policy:${"c".repeat(64)}`, routed_policy_id: `policy:${"d".repeat(64)}`, client: {}, pool, out: "/nowhere", state: { ...state, ...named }, native_wave: { routed: 1 }, batch1: () => ({}), on_games_written: told };
    await expect(run(context as never)).rejects.toThrow("only the input is wanted");
    asked.pop()?.on_finished?.(finished);
    expect(told.mock.calls).toEqual([[]]);
    threads.pop();
  }
  expect(JSON.parse(readFileSync(join(scratch, "told.json"), "utf8"))).toEqual(finished);
  // The re-score looks at every used graph only when the standing file says so.
  expect(asked.map((input) => input.rescore?.every_graph)).toEqual([false, false, false, false, false, true, false]);
  // With damage rows: threads as many as the parts of each check, which have the engine, the feature set and the teams of this process. One part: this process compares them itself,
  // unless the checks run at once: it would then keep the re-score's worker waiting past its time limit, so one thread does it.
  const features = harnessConfigs(engine).sets["probe-damage/2"];
  const compare: NativeGenerationInput["compare_rows"][] = [];
  for (const change of [{}, { check_processes: 3 }, { parallel_checks: true }, { check_processes: 3, parallel_checks: true, rows_check_threads: 4 }]) {
    const context = { engine, config, generation: 1, pair: { preview: "a".repeat(64), battle: "b".repeat(64) }, policy_id: `policy:${"c".repeat(64)}`, routed_policy_id: `policy:${"d".repeat(64)}`, client: {}, pool, features, out: "/nowhere", state: { ...state, ...change }, native_wave: {}, batch1: () => ({}) };
    await expect(run(context as never)).rejects.toThrow("only the input is wanted");
    compare.push(asked.at(-1)?.compare_rows);
  }
  expect(compare[0]).toBeUndefined();
  // A number of its own for the row check: as many threads, which start when the last native game is written.
  expect(asked.slice(-4).map((input) => input.early_rows)).toEqual([undefined, undefined, undefined, true]);
  expect(asked.at(-1)?.check_processes).toBe(3);
  // The writers have threads, with the same engine, feature set and teams, only when the standing file says so; a run that reads opponent sheet blocks is refused before anything starts.
  expect(asked.every((input) => input.writer_threads === undefined)).toBe(true);
  const base = { engine, config, generation: 1, pair: { preview: "a".repeat(64), battle: "b".repeat(64) }, policy_id: `policy:${"c".repeat(64)}`, routed_policy_id: `policy:${"d".repeat(64)}`, client: {}, pool, out: "/nowhere", state: { ...state, writer_threads: true, writers: 5 }, native_wave: {}, batch1: () => ({}) };
  for (const change of [{ features }, {}]) {
    await expect(run({ ...base, ...change } as never)).rejects.toThrow("only the input is wanted");
    asked.at(-1)?.writer_threads?.();
  }
  expect(started).toEqual([configuredSetHash(engine, features), null].map((feature_set_hash) => [5, { config, showdown_commit: engine.commit, feature_set_hash, known_synthetic: [...pool.known_synthetic] }]));
  await expect(run({ ...base, sheet: {} } as never)).rejects.toThrow("opponent sheet blocks");
  // The threads stay for the run only when the standing file says that too, and only if there are threads.
  expect(kept).toEqual([]);
  await expect(run({ ...base, features, state: { ...base.state, keep_writer_threads: true } } as never)).rejects.toThrow("only the input is wanted");
  asked.at(-1)?.writer_threads?.();
  expect(kept).toEqual(started.slice(0, 1));
  expect(started).toHaveLength(2);
  await expect(run({ ...base, state: { ...base.state, writer_threads: false, keep_writer_threads: true } } as never)).rejects.toThrow("threads of their own");
  const episodes = [{ hash: "e".repeat(64), path: "/nowhere/e.json" }];
  for (const each of compare) await each?.(episodes, "/nowhere/rows");
  expect(compared.map(([threads]) => threads)).toEqual([3, 1, 4]);
  for (const given of compared) expect(given.slice(1)).toEqual([{ config, showdown_commit: engine.commit, feature_set_hash: configuredSetHash(engine, features), known_synthetic: [...pool.known_synthetic] }, episodes, "/nowhere/rows"]);
}, 60_000);
