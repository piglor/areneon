// The writers of finished native games on threads (`writer-pool.ts`): whole rounds have the files, the summary and the standing of rounds written by the play process, for any
// number of threads; a planted difference is found and told in the same words; a thread that ends or fails, or has another engine or feature set, fails the attempt.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { newStanding } from "@areneon/native-engine-bridge";
import { activeFormatSample, actorRule, type FeatureConfigs, featureSetup, GOLDEN_FORMAT, loadEngine, NativeAuditError, type NativeGameRecord, NativeRecordError, type PolicyClient, readTrainingRunConfig, type RecordTask, showdownBattleBackend, trainingTeamPool, type TrainingPool, type TrainingRunConfig } from "@areneon/showdown-bridge";
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { BACKEND, classes, entitiesOf, ledgerOf, traceNamed } from "../../native-engine-bridge/test/shadow-support.ts";
import { AuditPortError, defaultAuditPort, type DigestPort } from "../src/native-audit-port.ts";
import { NativeGenerationAborted, type NativeGenerationInput, playNativeGeneration } from "../src/native-generation.ts";
import { nativeHost, type NativeBackend } from "../src/native-host.ts";
import { endKeptWriters, keptWriterThreads, writerThreads, WriterPoolError } from "../src/writer-pool.ts";
import { createWriterService, errorOf, failureOf, type ReadAnswer, type WriterAnswer, type WriterServiceSpec } from "../src/writer-service.ts";
import type { FailingWriterSpec } from "./support/failing-writer-service.ts";

const engine = loadEngine();
const root = (path: string): string => fileURLToPath(new URL(`../../../${path}`, import.meta.url));
const json = (path: string): never => JSON.parse(readFileSync(path, "utf8")) as never;
const raw = activeFormatSample(json(root("fixtures/contracts/v1/training-run-config/valid/tiny.json"))) as { generation: object; model: { encoder: object } };
const { backends } = (json(root("fixtures/contracts/v1/training-run-config/valid/native-backend-full.json")) as { generation: { backends: object[] } }).generation;
const withSet = (hash: string): TrainingRunConfig => readTrainingRunConfig({ ...raw, generation: { ...raw.generation, backends }, model: { ...raw.model, encoder: { ...raw.model.encoder, options: { candidate_features: { feature_set: "probe-damage/1", feature_set_hash: hash } } } } });
const POLICY = `policy:${"c".repeat(64)}`;
const TEAM = entitiesOf(traceNamed("x"));
const FAILING = new URL("./support/failing-writer-service.ts", import.meta.url).href;
let config: TrainingRunConfig;
let features: FeatureConfigs;
let hash = "";
let pool: TrainingPool;
let dir: string;
let ledger: ReturnType<typeof ledgerOf>;

beforeAll(() => {
  try {
    featureSetup(engine, withSet("0".repeat(64)));
  } catch (error) {
    hash = /computes as ([0-9a-f]{64})/.exec((error as Error).message)?.[1] as string;
  }
  config = withSet(hash);
  features = (featureSetup(engine, config) as NonNullable<ReturnType<typeof featureSetup>>).configs;
  pool = trainingTeamPool(engine, config.generation.excluded_abilities);
  dir = mkdtempSync(join(tmpdir(), "areneon-writer-pool-"));
  ledger = ledgerOf([{ count: 60, entities: TEAM }, { count: 22, entities: ["ability:p", "ability:q"], exercised: ["ability:p"] }, { count: 25, entities: ["ability:p"] }, { count: 25, entities: ["ability:q"] }]);
}, 300_000);
afterAll(endKeptWriters);
afterAll(() => rmSync(dir, { recursive: true, force: true }));
// The audit's process, here and in the threads: it answers with the digest of the seat's own channel.
const audited = (mode = "ok"): void => {
  vi.stubEnv("ARENEON_AUDIT_COMMAND", JSON.stringify([process.execPath, root("packages/team-dataset/test/support/fake-digest-process.ts")]));
  vi.stubEnv("MODE", mode);
};
afterEach(() => vi.unstubAllEnvs());

const digestAt = (channel: readonly string[], request_seq: number): string => {
  let seen = 0;
  const end = channel.findIndex((line) => line.startsWith("|request|") && ++seen === request_seq);
  return createHash("sha256").update(JSON.stringify(channel.slice(0, end + 1))).digest("hex");
};
const choiceOf = (query: Parameters<PolicyClient["ask"]>[1]): string => actorRule({ choices: query.candidates.filter((c) => !c.pending).map((c) => c.choice), pending: query.candidates.filter((c) => c.pending).map((c) => c.choice) });
const client = {
  featureSet: { feature_set: "probe-damage/1", feature_set_hash: "" },
  beginGame: () => Promise.resolve(),
  ask: (_battle: unknown, query: Parameters<PolicyClient["ask"]>[1]) => Promise.resolve({ schema_version: 1 as const, identity: query.identity, choice: choiceOf(query), source_policy_id: query.policy_id, elapsed_ms: 0, deadline_outcome: "in_time" }),
};
const lineOf = (record: unknown): Uint8Array => Buffer.from(JSON.stringify({ kind: "record", record }));
/** The stand-in engine; every decision's digest is the one the audit recomputes, unless `change` plants another. */
const standIn = (change: (record: NativeGameRecord) => NativeGameRecord): NativeBackend => {
  const real = showdownBattleBackend(engine) as never;
  const host = nativeHost({ engine, command: { bin: "x", prefix: [], dex: "x" }, backend_commit: BACKEND.backend_commit, format_id: GOLDEN_FORMAT, teams: pool.teams, max_turns: config.generation.max_turns, natural: () => real, forcedBackend: () => real });
  return {
    ...host,
    async *play(entries, tools, ctx) {
      for await (const item of host.play(entries, tools, ctx)) {
        if (!("channels" in item)) {
          yield item;
          continue;
        }
        // The rows the pair's seats attached to their queries, with a digest, as a native loop records them (this host records none).
        const kept = tools.finish(item.plan_index);
        const seqs = new Map(item.choices.map(({ player, request_seq }) => [`${player}:${String(request_seq)}`, { player, request_seq }]));
        const played = change({ ...item, decisions: [...seqs.values()].map(({ player, request_seq }) => ({ player, request_seq, rows: (kept[player]?.get(request_seq) ?? null) as never, tensor_sha256: digestAt(item.channels[player], request_seq) })) });
        // A wave host hands the line of each game to who reads it.
        yield ctx.read === undefined ? played : await ctx.read(lineOf(played));
      }
    },
  };
};
const specOf = (change: Partial<WriterServiceSpec> = {}): WriterServiceSpec => ({ config, showdown_commit: engine.commit, feature_set_hash: hash, known_synthetic: [...pool.known_synthetic], ...change });
interface Change extends Partial<Pick<NativeGenerationInput, "writer_threads" | "max_attempts">> {
  generation?: number;
  plant?: (record: NativeGameRecord) => NativeGameRecord;
  port?: DigestPort;
}
async function play(name: string, { generation = 1, plant = (record) => record, port = defaultAuditPort(2), ...change }: Change = {}) {
  const out = join(dir, name);
  mkdirSync(out, { recursive: true });
  try {
    return await playNativeGeneration({
      options: { engine, config, generation, policy_id: POLICY, client: { ...client, featureSet: { feature_set: "probe-damage/1", feature_set_hash: hash } } as never, pool, features },
      routed_policy_id: `policy:${"d".repeat(64)}`,
      out,
      standing: newStanding(ledger),
      backend: standIn(plant),
      forms: { forms: [] } as never,
      classes,
      writers: 2,
      now: () => 1_800_000_000,
      route: (plan, standing) => new Set(standing.mode === "native" ? plan.filter((e) => e.game % 2 === 0).map((e) => e.game) : []),
      entities: () => TEAM,
      audit: { mode: "full", digest: port.digest, seat: (side) => side === POLICY },
      ...change,
    });
  } finally {
    await port.close();
  }
}
const files = (name: string): Record<string, string> =>
  Object.fromEntries((readdirSync(join(dir, name), { recursive: true, encoding: "utf8" }) as string[]).sort().filter((path) => statSync(join(dir, name, path)).isFile()).map((path) => [path, createHash("sha256").update(readFileSync(join(dir, name, path))).digest("hex")]));
const untimed = (value: unknown): unknown => JSON.parse(JSON.stringify(value, (key, found: unknown) => (key === "ms" || key === "wall_ms" ? 0 : found)));

describe("a round whose games are written on threads", () => {
  it("has the files, the summary and the standing of one written by the play process, in two rounds and for one and three threads", async () => {
    audited();
    for (const generation of [1, 2]) {
      const alone = await play(`alone-${String(generation)}`, { generation });
      for (const threads of [1, 3]) {
        const name = `threads-${String(threads)}-${String(generation)}`;
        // The play process's own port must not be asked: every digest is recomputed in the threads.
        const port: DigestPort = { digest: () => Promise.reject(new Error("not here")), close: () => Promise.resolve() };
        const run = await play(name, { generation, port, writer_threads: () => writerThreads(threads, specOf()) });
        expect(files(name)).toEqual(files(`alone-${String(generation)}`));
        expect(untimed(run.summary)).toEqual(untimed(alone.summary));
        expect(run.standing).toEqual(alone.standing);
        expect(run.summary.tensor_audit.checked).toBeGreaterThan(0);
        expect(run.summary.tensor_audit.ms).toBeGreaterThan(0);
      }
    }
  }, 900_000);

  it("finds a planted digest and voids the attempt as the play process does", async () => {
    audited();
    const plant = (record: NativeGameRecord): NativeGameRecord => (record.plan_index === 2 ? { ...record, decisions: record.decisions.map((decision) => ({ ...decision, tensor_sha256: "0".repeat(64) })) } : record);
    const said = [];
    for (const [name, change] of [["planted-alone", {}], ["planted-threads", { writer_threads: () => writerThreads(2, specOf()) }]] as const) {
      const run = await play(name, { plant, ...change });
      said.push(untimed({ summary: run.summary, standing: run.standing }));
    }
    expect(JSON.stringify(said[0])).toContain("tensor_digest");
    expect(said[1]).toEqual(said[0]);
    expect(files("planted-threads")).toEqual(files("planted-alone"));
  }, 600_000);

  it("fails when a thread ends or fails at one game, and leaves no Episode", async () => {
    audited();
    for (const [how, words] of [["ends", "a thread that writes native games ended"], ["throws", "a thread that writes native games failed"]] as const) {
      const spec: FailingWriterSpec = { ...specOf(), at: 2, how };
      const run = play(`dies-${how}`, { writer_threads: () => writerThreads(2, spec, FAILING) });
      const error = (await run.catch((e: unknown) => e)) as Error;
      expect(error).toBeInstanceOf(NativeGenerationAborted);
      expect(error.message).toContain(words);
      expect(Object.keys(files(`dies-${how}`)).filter((path) => path.includes("episodes"))).toEqual([]);
    }
  }, 600_000);
});

describe("rounds whose games are read and written on kept threads", () => {
  const port: DigestPort = { digest: () => Promise.reject(new Error("not here")), close: () => Promise.resolve() };
  const kept = (threads: number, spec = specOf(), module?: string) => ({ port, writer_threads: () => keptWriterThreads(threads, spec, module) });

  it("have the files, the summary and the standing of rounds written by the play process, with the full audit and with a sampled one and its floor", async () => {
    audited();
    for (const sampled of [false, true]) {
      const audit = (digest: DigestPort["digest"]) => (sampled ? { audit: { mode: "sampled" as const, stride: 4, digest, seat: (side: string) => side === POLICY } } : {});
      for (const generation of [1, 2]) {
        const name = `${String(sampled)}-${String(generation)}`;
        const own = defaultAuditPort(1);
        try {
          const alone = await play(`kept-alone-${name}`, { generation, ...audit(own.digest) });
          // The floor of a sampled audit is filled by the play process: it reads those games' lines itself.
          const run = await play(`kept-${name}`, { generation, ...kept(2), ...audit(own.digest) });
          expect(files(`kept-${name}`)).toEqual(files(`kept-alone-${name}`));
          expect(untimed(run.summary)).toEqual(untimed(alone.summary));
          expect(run.standing).toEqual(alone.standing);
          expect(run.summary.tensor_audit.checked).toBeGreaterThan(0);
        } finally {
          await own.close();
        }
      }
    }
  }, 900_000);

  it("find a planted digest, and the same threads write the next round", async () => {
    audited();
    const plant = (record: NativeGameRecord): NativeGameRecord => (record.plan_index === 2 ? { ...record, decisions: record.decisions.map((decision) => ({ ...decision, tensor_sha256: "0".repeat(64) })) } : record);
    const alone = await play("kept-planted-alone", { plant });
    const run = await play("kept-planted", { plant, ...kept(2) });
    expect(JSON.stringify(alone.summary)).toContain("tensor_digest");
    expect(untimed(run.summary)).toEqual(untimed(alone.summary));
    expect(files("kept-planted")).toEqual(files("kept-planted-alone"));
    await play("kept-after", kept(2));
    await play("alone-after");
    expect(files("kept-after")).toEqual(files("alone-after"));
  }, 900_000);

  it("fail when a thread ends at one game, leave no Episode, and the next round has new threads", async () => {
    audited();
    const spec: FailingWriterSpec = { ...specOf(), at: 2, how: "ends" };
    const run = play("kept-dies", kept(2, spec, FAILING));
    const error = (await run.catch((e: unknown) => e)) as Error;
    expect(error).toBeInstanceOf(NativeGenerationAborted);
    expect(error.message).toContain("a thread that writes native games ended");
    expect(Object.keys(files("kept-dies")).filter((path) => path.includes("episodes"))).toEqual([]);
    const next = await keptWriterThreads(2, spec, FAILING);
    await expect(next.read?.(Buffer.from("{"))).rejects.toThrow("a wave host line is not JSON");
    await next.close();
  }, 600_000);

  it("are at one attempt at a time, the next one waits for them, and are not those of another config", async () => {
    const got: string[] = [];
    const ask = (name: string, spec = specOf()) => keptWriterThreads(1, spec).then((threads) => (got.push(name), threads));
    const asked = [ask("first"), ask("second"), ask("other", specOf({ known_synthetic: [] }))] as const;
    const first = await asked[0];
    await first.read?.(Buffer.from("{")).catch(() => undefined); // time enough for the next one, if it did not wait
    expect(got).toEqual(["first"]);
    await first.close();
    await first.close();
    const second = await asked[1];
    await first.close(); // who gave them back does not take them from the next one
    await second.read?.(Buffer.from("{")).catch(() => undefined);
    expect(got).toEqual(["first", "second"]);
    await second.close();
    const other = await asked[2];
    await expect(second.read?.(Buffer.from("{"))).rejects.toThrow(WriterPoolError);
    await other.close();
  }, 120_000);

  it("go to the next one that asks when they could not be started", async () => {
    await expect(keptWriterThreads(0, specOf())).rejects.toThrow();
    await (await keptWriterThreads(1, specOf())).close();
  }, 30_000);

  it("write no game whose record none of them holds", async () => {
    const threads = await keptWriterThreads(1, specOf());
    await expect(threads.write({ record: { whole: () => ({}) } } as never)).rejects.toThrow("a game is held by no thread");
    await threads.close();
    await endKeptWriters();
    await endKeptWriters();
  }, 120_000);
});

describe("the writer of a thread", () => {
  /** A task of a played round, with directories of its own. */
  const taskOf = async (name: string): Promise<RecordTask> => {
    const tasks: RecordTask[] = [];
    const seen = play(`${name}-round`, { writer_threads: () => ({ write: (task) => (tasks.push(structuredClone(task as RecordTask)), Promise.reject(new Error("only the task is wanted"))), digestMs: () => 0, close: () => Promise.resolve() }) });
    await expect(seen).rejects.toThrow("only the task is wanted");
    const [task] = tasks as [RecordTask];
    const at = join(dir, name);
    const spool_dir = join(at, "spool");
    for (const made of ["episodes", "spool", "rows"]) mkdirSync(join(at, made), { recursive: true });
    return { ...task, attempt: { ...task.attempt, dir: at, features_dir: join(at, "rows"), train: { ...(task.attempt.train as NonNullable<RecordTask["attempt"]["train"]>), spool_dir } } };
  };

  it("reads a line, holds its record until it is written or the thread rests, and writes what the whole record gives", async () => {
    audited();
    const { record, ...game } = await taskOf("held");
    const service = createWriterService(specOf(), engine);
    const plan_index = record.plan_index;
    const read = (await service.answer({ line: lineOf(record) })) as Extract<ReadAnswer, { head: unknown }>;
    expect(read.head).toMatchObject({ plan_index, seed: record.seed, winner: record.winner, turns: record.turns, decided: record.decisions.length });
    expect(JSON.stringify(read).length).toBeLessThan(JSON.stringify(record).length / 4);
    const held = await service.answer({ held: game, plan_index });
    expect(held).toMatchObject({ written: { stored: [{}, {}] } });
    expect((held as Extract<WriterAnswer, { written: unknown }>).written).toEqual(((await service.answer({ ...game, record })) as Extract<WriterAnswer, { written: unknown }>).written);
    const gone = { failure: { message: "a thread was asked to write a game whose record it does not hold" } };
    expect(await service.answer({ held: game, plan_index })).toMatchObject(gone);
    await service.answer({ line: lineOf(record) });
    expect(await service.answer({ held: game, plan_index: plan_index + 1 })).toMatchObject(gone);
    await service.answer({ line: lineOf(record) });
    await service.answer("rest");
    expect(await service.answer({ held: game, plan_index })).toMatchObject(gone);
    expect(await service.answer({ line: Buffer.from("{}") })).toEqual({ refused: "a wave host line has an unknown kind" });
    // A record the list check cannot even look at is a fault of this program or the engine, not a line that breaks a rule.
    await expect(service.answer({ line: lineOf({ ...record, channels: {} }) })).rejects.toThrow(TypeError);
    await service.close();
  }, 300_000);

  it("writes a record, counts the digests' time and starts no digest process for a game that is not audited", async () => {
    audited();
    const task = await taskOf("one");
    const service = createWriterService(specOf()); // with an engine of its own, as in a thread
    const answer = (await service.answer(task)) as WriterAnswer;
    if ("failure" in answer) throw new Error(answer.failure.kind);
    expect(answer.digest_ms).toBeGreaterThan(0);
    expect(answer.written.checked).toBeGreaterThan(0);
    for (const { hash: name } of answer.written.stored) expect(existsSync(join(task.attempt.dir, "episodes", `${name}.json`))).toBe(true);
    await service.close();
    const never = vi.fn<() => DigestPort>();
    const quiet = createWriterService(specOf(), engine, never);
    expect(await quiet.answer({ ...task, audited: [] })).toMatchObject({ digest_ms: 0, written: { checked: 0 } });
    await quiet.close();
    expect(never).not.toHaveBeenCalled();
  }, 300_000);

  it("carries each kind of error across as itself", async () => {
    audited("refuse");
    const service = createWriterService(specOf(), engine);
    const task = await taskOf("refused");
    const answer = (await service.answer(task)) as WriterAnswer;
    await service.close();
    expect(answer).toMatchObject({ failure: { kind: "port" } });
    if ("failure" in answer) expect(errorOf(answer.failure)).toBeInstanceOf(AuditPortError);
    const seen = { comparison: "tensor_digest" as const, plan_index: 4, player: "p2" as const, request_seqs: [3, 5] };
    const crossed = [new NativeAuditError(seen), new NativeRecordError("bad_decision"), Object.assign(new Error("words"), { name: "EpisodeError" })].map((error) => [error, errorOf(structuredClone(failureOf(error)))] as const);
    for (const [error, back] of crossed) expect([back.name, back.message]).toEqual([error.name, error.message]);
    expect(crossed[0]?.[1]).toBeInstanceOf(NativeAuditError);
    expect((crossed[0]?.[1] as NativeAuditError).seen).toEqual(seen);
    expect((crossed[1]?.[1] as NativeRecordError).code).toBe("bad_decision");
    expect(errorOf(failureOf("text")).message).toBe("a writer of native games failed");
  }, 300_000);

  it("refuses another Showdown or another feature set than the play process's", async () => {
    for (const change of [{ showdown_commit: "0".repeat(40) }, { feature_set_hash: "0".repeat(64) }]) expect(() => createWriterService(specOf(change), engine)).toThrow(/than the play process/);
    const none = createWriterService(specOf({ config: readTrainingRunConfig(raw), feature_set_hash: null }), engine);
    await none.close();
    const threads = writerThreads(1, specOf({ showdown_commit: "0".repeat(40) }));
    const refused = threads.write({ record: {} } as RecordTask);
    await expect(refused).rejects.toThrow(WriterPoolError);
    await expect(refused).rejects.toThrow("a thread that writes native games failed");
    expect(threads.digestMs()).toBe(0);
    await threads.close();
    expect(() => writerThreads(0, specOf())).toThrow("a whole number of at least 1");
  }, 120_000);
});
