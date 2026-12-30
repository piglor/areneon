// The divergence tripwire of the native wave path: the sample's size and determinism, and an attempt scored again at batch 1 on the real
// native-generation code (the pinned Showdown stands in for the native engine): a clean run records the counts, a different action voids the attempt.
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { type BackendAdmission } from "@areneon/differential";
import type { BattleBackend } from "@areneon/differential/battle";
import { newStanding } from "@areneon/native-engine-bridge";
import { actorRule, featureSetup, GOLDEN_FORMAT, loadEngine, PolicyHandshakeError, type PolicyClient, PolicyReplyError, readTrainingRunConfig, showdownBattleBackend, trainingTeamPool, type TrainingPool } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { BACKEND, classes, entitiesOf, ledgerOf, traceNamed } from "../../native-engine-bridge/test/shadow-support.ts";
import { playNativeGeneration } from "../src/native-generation.ts";
import { nativeHost, type NativeBackend } from "../src/native-host.ts";
import { GRAPH_SAMPLE, GRAPH_WIDTHS, graphOf, loadRescoreBound, NativeRescoreError, RESCORE_PURPOSE, type RescoreInput, rescoreAttempt, rescoreKey, rescoreSample, type RescoreWorker, temperedPpm } from "../src/native-rescore.ts";
import { NativePriorsError, priorsDir, priorsKey, readPriors, writePriors } from "../src/native-rescore-priors.ts";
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
  dir = mkdtempSync(join(tmpdir(), "areneon-native-rescore-"));
  ledger = ledgerOf([{ count: 60, entities: TEAM }, { count: 22, entities: ["ability:p", "ability:q"], exercised: ["ability:p"] }, { count: 25, entities: ["ability:p"] }, { count: 25, entities: ["ability:q"] }]);
});
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const answer = (query: Parameters<PolicyClient["ask"]>[1]) => {
  const open = query.candidates.filter((c) => !c.pending).map((c) => c.choice);
  const pending = query.candidates.filter((c) => c.pending).map((c) => c.choice);
  return { schema_version: 1 as const, identity: query.identity, choice: actorRule({ choices: open, pending }), source_policy_id: query.policy_id, elapsed_ms: 0, deadline_outcome: "in_time" } as never;
};
const client = (): PolicyClient & { beginGame: () => Promise<void> } => ({ beginGame: () => Promise.resolve(), ask: (_battle, query) => Promise.resolve(answer(query)) });

type Mode = "same" | "flip" | "ask-fails" | "start-fails" | "close-fails" | "ask-fails-close-fails" | "drift-first";
/** The pick of a combined query: the draw, temperature and truncation of the play's own sample query. */
type Pick = { u: number; temperature_ppm?: number; truncation?: { kind: "threshold"; min_ppm: number } };
type Sent = Parameters<PolicyClient["ask"]>[1] & { sampling: { kind: string; pick?: Pick } };
type Log = { started: number; closed: number; asked: number; queries: Sent[] };

/** The fake policy's probabilities of a query: weights 1, 2, 3... over its candidates, in ppm (the first takes the rounding). */
const priorOf = (query: Parameters<PolicyClient["ask"]>[1]): number[] => {
  const n = query.candidates.length;
  const total = (n * (n + 1)) / 2;
  const ppm = Array.from({ length: n }, (_, i) => Math.floor(((i + 1) * 1_000_000) / total));
  ppm[0] = (ppm[0] as number) + 1_000_000 - ppm.reduce((a, b) => a + b, 0);
  return ppm;
};

/** What the play answered with for each sampled decision: the fake policy's probabilities at the play's temperature, `offset` ppm moved from the second candidate to the first. */
const playedWith = (offset: number, temperature_ppm?: number): RescoreInput["played"] => (decisions) =>
  new Map(
    decisions.map(({ key, query }) => {
      const p = temperedPpm(priorOf(query), temperature_ppm);
      if (p.length > 1) {
        p[0] = (p[0] as number) + offset;
        p[1] = (p[1] as number) - offset;
      }
      return [key, p];
    }),
  );

/** A batch-1 worker that answers as the play's did (or, with `flip`, another action), and fails the way a worker does when told to. */
const batch1 = (log: Log, mode: Mode = "same"): (() => RescoreWorker) => () => ({
  start: () => (log.started++, mode === "start-fails" ? Promise.reject(new PolicyHandshakeError("secret handshake words")) : Promise.resolve()),
  close: () => (log.closed++, mode === "close-fails" || mode === "ask-fails-close-fails" ? Promise.reject(new Error("close failed")) : Promise.resolve()),
  // One forward answers both: the worker's second call is never made.
  ask: () => (log.asked++, Promise.reject(new Error("the re-score asked a second forward"))),
  evaluate: (_battle, query) => {
    log.queries.push(query as Sent);
    if (mode === "ask-fails" || mode === "ask-fails-close-fails") return Promise.reject(new PolicyReplyError("secret reply words"));
    const pick = (query.sampling as { pick?: Pick }).pick as Pick;
    const found = answer({ ...query, sampling: { kind: "sample", ...pick } } as never) as { choice: string };
    const prior = priorOf(query);
    if (mode === "drift-first" && log.queries.length === 1 && prior.length > 1) {
      prior[0] = (prior[0] as number) + loadRescoreBound().bound_ppm + 1;
      prior[1] = (prior[1] as number) - loadRescoreBound().bound_ppm - 1;
    }
    return Promise.resolve({ identity: query.identity, prior_ppm: prior, value_ppm: 0, choice: mode === "flip" ? `${found.choice} other` : found.choice }) as never;
  },
});
const logOf = (): Log => ({ started: 0, closed: 0, asked: 0, queries: [] });

const standIn = (): NativeBackend => {
  const real = showdownBattleBackend(engine) as unknown as BattleBackend;
  return nativeHost({ engine, command: { bin: "x", prefix: [], dex: "x" }, backend_commit: BACKEND.backend_commit, format_id: GOLDEN_FORMAT, teams: pool.teams, max_turns: config.generation.max_turns, natural: () => real, forcedBackend: () => real });
};
const even = (plan: readonly { game: number }[]) => new Set(plan.filter((e) => e.game % 2 === 0).map((e) => e.game));
const input = (out: string, change: Record<string, unknown> = {}) => ({
  options: { engine, config, generation: 1, policy_id: POLICY, client: client(), pool },
  routed_policy_id: ROUTED,
  out,
  standing: newStanding(ledger),
  backend: standIn(),
  forms,
  classes,
  writers: 2,
  now: () => 1_800_000_000,
  route: even,
  entities: () => TEAM,
  ...change,
});

const withPlayed = (played: RescoreInput["played"], worker: () => RescoreWorker, more: Record<string, unknown> = {}) => ({ rescore: { worker, played, ...more } });

describe("the sample of the re-score", () => {
  const refs = (n: number, seed = "s") => Array.from({ length: n }, (_, i) => ({ seed, game: i % 17, player: i % 2 === 0 ? ("p1" as const) : ("p2" as const), request_seq: i, graph: "battle:128" }));
  const key = (r: { game: number; request_seq: number }): string => `${r.game}/${r.request_seq}`;

  it("is 1% of the decisions, at least 256, and all of them when fewer", () => {
    expect(rescoreSample([])).toEqual([]);
    expect(rescoreSample(refs(10))).toHaveLength(10);
    expect(rescoreSample(refs(256))).toHaveLength(256);
    expect(rescoreSample(refs(300))).toHaveLength(256);
    expect(rescoreSample(refs(25_600))).toHaveLength(256);
    expect(rescoreSample(refs(30_000))).toHaveLength(300);
    expect(rescoreSample(refs(30_001))).toHaveLength(301);
  });

  it("is the same sample for the same seed and decisions, whatever order they are listed in", () => {
    const all = refs(2000);
    const a = rescoreSample(all);
    expect(rescoreSample(all)).toEqual(a);
    expect(rescoreSample([...all].reverse()).map(key).sort()).toEqual(a.map(key).sort());
  });

  it("is another sample under another seed", () => {
    const a = new Set(rescoreSample(refs(2000)).map(key));
    expect(rescoreSample(refs(2000, "other")).filter((r) => a.has(key(r))).length).toBeLessThan(a.size);
    expect(rescoreKey({ seed: "s", game: 1, player: "p1", request_seq: 2 })).not.toBe(rescoreKey({ seed: "s", game: 1, player: "p2", request_seq: 2 }));
  });

  it("keeps the order given for decisions with one key", () => {
    const same = [{ seed: "s", game: 1, player: "p1" as const, request_seq: 2, graph: "battle:16", tag: "a" }, { seed: "s", game: 1, player: "p1" as const, request_seq: 2, graph: "battle:16", tag: "b" }];
    expect(rescoreSample(same).map((r) => r.tag)).toEqual(["a", "b"]);
  });

  it("takes at least 32 decisions of each graph on top of the 1%, all of them when there are fewer, and drops none of the 1%", () => {
    const graphs = (i: number): string => (i % 3000 === 0 ? "battle:1024" : i % 100 === 1 ? "battle:32" : i % 10 === 2 ? "preview:384" : "battle:128");
    const plain = refs(30_000);
    const mixed = plain.map((r, i) => ({ ...r, graph: graphs(i) }));
    const sample = rescoreSample(mixed);
    const of = (graph: string) => sample.filter((r) => r.graph === graph);
    expect(of("battle:1024")).toHaveLength(10); // all there are
    expect(of("battle:32")).toHaveLength(GRAPH_SAMPLE); // 300 decisions, about 3 in the 1%
    // Decisions that name no graph are not looked at by graph: the 1% alone.
    const share = rescoreSample(plain.map(({ graph: _graph, ...ref }) => ref)).map(key);
    const taken = new Set(sample.map(key));
    expect(share).toHaveLength(300);
    expect(share.every((k) => taken.has(k))).toBe(true);
    // The 32 of a graph are its smallest keys, and the whole sample is in key order.
    const smallest = mixed.filter((r) => r.graph === "battle:32").map(rescoreKey).sort((a, b) => (a < b ? -1 : 1)).slice(0, GRAPH_SAMPLE);
    expect(of("battle:32").map(rescoreKey)).toEqual(smallest);
    const keys = sample.map(rescoreKey);
    expect(keys.every((k, i) => i === 0 || (keys[i - 1] as bigint) <= k)).toBe(true);
  });

  it("names the narrowest graph that holds the candidates, with the widths the wave host has, and refuses more than the widest", () => {
    const shared = JSON.parse(readFileSync(root("fixtures/native-loop/graph-widths.json"), "utf8")) as unknown;
    expect(shared).toEqual({ widths: GRAPH_WIDTHS, graph_sample: GRAPH_SAMPLE });
    expect([1, 16, 17, 385, 1024].map((candidates) => graphOf({ kind: "battle", candidates }))).toEqual(["battle:16", "battle:16", "battle:32", "battle:1024", "battle:1024"]);
    expect(graphOf({ kind: "preview", candidates: 360 })).toBe("preview:384");
    expect(() => graphOf({ kind: "battle", candidates: 1025 })).toThrow("more candidates than the widest");
  });
});

describe("the reviewed bound", () => {
  it("comes from the record under config/native, with the hash of its canonical bytes", () => {
    const bound = loadRescoreBound();
    expect(bound.bound_ppm).toBe((JSON.parse(readFileSync(root("config/native/rescore-bound.v1.json"), "utf8")) as { bound_ppm: number }).bound_ppm);
    expect(bound.hash).toMatch(/^[0-9a-f]{64}$/);
    expect(loadRescoreBound().hash).toBe(bound.hash);
  });

  it("refuses a record that is not closed, or has no integer bound of 1 to 1000000, or cannot be read", () => {
    const file = join(dir, "bound.json");
    const write = (record: unknown): string => (writeFileSync(file, JSON.stringify(record)), file);
    const good = { bound_ppm: 500, format: "native-rescore-bound/1", source: "words" };
    expect(loadRescoreBound(write(good)).bound_ppm).toBe(500);
    for (const bad of [{ ...good, extra: 1 }, { ...good, format: "other" }, { ...good, bound_ppm: 0 }, { ...good, bound_ppm: 1.5 }, { ...good, bound_ppm: 1_000_001 }, { ...good, source: 3 }, null]) {
      expect(() => loadRescoreBound(write(bad))).toThrow(NativeRescoreError);
    }
    expect(() => loadRescoreBound(join(dir, "nowhere.json"))).toThrow("cannot be read");
  });
});

describe("the played-priors sidecar", () => {
  it("is read from the file the Rust wave host writes, byte for byte (the fixture its writer test is held to)", () => {
    const sample = join(dir, "rust-written");
    mkdirSync(sample, { recursive: true });
    copyFileSync(root("fixtures/native-loop/rescore-priors-sample.jsonl"), join(sample, "host-1.jsonl"));
    expect(readPriors(sample)).toEqual(new Map([[priorsKey(3, "p2", 5), [600_000, 400_000]], [priorsKey(0, "p1", 1), [1_000_000]]]));
  });

  it("keys a decision as the Rust host does (the vectors its key test is held to)", () => {
    const vectors = JSON.parse(readFileSync(root("fixtures/native-loop/rescore-key-vectors.json"), "utf8")) as { purpose: string; vectors: { seed: string; game: number; player: "p1" | "p2"; request_seq: number; head: string }[] };
    expect(vectors.purpose).toBe(RESCORE_PURPOSE);
    expect(vectors.vectors.length).toBeGreaterThanOrEqual(12);
    for (const v of vectors.vectors) expect(rescoreKey(v).toString(16).padStart(16, "0")).toBe(v.head);
  });

  const entries = [{ game: 3, player: "p2" as const, request_seq: 5, prior_ppm: [600_000, 400_000] }, { game: 0, player: "p1" as const, request_seq: 1, prior_ppm: [1_000_000] }];

  it("reads back what was written, from several processes' files, and writes the same bytes for the same decisions", () => {
    const one = join(dir, "priors-a");
    writePriors(one, "w0", entries.slice(0, 1));
    writePriors(one, "w1", entries.slice(1));
    expect(readPriors(one)).toEqual(new Map([[priorsKey(3, "p2", 5), [600_000, 400_000]], [priorsKey(0, "p1", 1), [1_000_000]]]));
    const two = join(dir, "priors-b");
    writePriors(two, "w0", entries.slice(0, 1));
    expect(readFileSync(join(two, "w0.jsonl"), "utf8")).toBe(readFileSync(join(one, "w0.jsonl"), "utf8"));
    expect(readFileSync(join(one, "w0.jsonl"), "utf8").split("\n")[0]).toBe('{"format":"native-priors/2"}');
    expect(priorsDir("/out", 2)).toBe("/out/rescore-priors/2");
  });

  it("holds none for an absent directory, and refuses anything that is not the closed format", () => {
    expect(readPriors(join(dir, "nowhere")).size).toBe(0);
    const bad = join(dir, "priors-bad");
    mkdirSync(bad, { recursive: true });
    const put = (text: string): void => writeFileSync(join(bad, "x.jsonl"), text);
    const header = '{"format":"native-priors/2"}\n';
    const line = '{"game":0,"player":"p1","prior_ppm":[1000000],"request_seq":1}\n';
    put(header + line);
    expect(readPriors(bad).size).toBe(1);
    for (const text of ["", "not json\n", '{"format":"native-priors/1"}\n', '{"format":"native-priors/2","x":1}\n', header + "not json\n", header + line + line, header + line.replace('"game"', '"gem"'), header + line.replace('"p1"', '"p3"'), header + line.replace("[1000000]", "[]"), header + line.replace("[1000000]", "[1.5]"), header + line.replace(":0,", ":-1,")]) {
      put(text);
      expect(() => readPriors(bad)).toThrow(NativePriorsError);
    }
  });
});

describe("a generation scored again at batch 1", () => {
  it("records the figures of a clean run, held to the bound of the reviewed record", async () => {
    const out = join(dir, "clean");
    mkdirSync(out, { recursive: true });
    const log = logOf();
    const run = await playNativeGeneration(input(out, withPlayed(playedWith(0), batch1(log))));
    const seen = run.summary.rescore;
    expect(seen).toMatchObject({ attempt: 1, differing: 0, max_prior_diff_ppm: 0, bound_ppm: loadRescoreBound().bound_ppm });
    expect(seen?.decisions).toBeGreaterThan(0);
    expect(seen?.sampled).toBe(Math.min(seen?.decisions as number, Math.max(256, Math.ceil((seen?.decisions as number) / 100))));
    expect(seen?.ms).toBeGreaterThanOrEqual(0);
    expect(log).toMatchObject({ started: 1, closed: 1 });
    expect(log.queries).toHaveLength(seen?.sampled as number);
    expect(log.queries.every((q) => q.sampling.kind === "evaluate" && Number.isInteger(q.sampling.pick?.u) && q.policy_id === POLICY)).toBe(true);
    // One forward per decision: the combined query, never a second ask.
    expect(log.asked).toBe(0);
    // The same generation draws the same sample again.
    const again = logOf();
    await playNativeGeneration(input(join(dir, "clean-again"), withPlayed(playedWith(0), batch1(again))));
    const ids = (l: Log): string[] => l.queries.map((q) => `${q.identity.request_hash}/${q.sampling.pick?.u ?? ""}`).sort();
    expect(ids(again)).toEqual(ids(log));
  }, 300_000);

  it("leaves no played priors in the committed generation, whether the re-score passed or voided the attempt (the directory is hashed whole)", async () => {
    // A host's files, as the re-score reads them: left in the attempt's directory under the generation's own.
    const left = (out: string, played: RescoreInput["played"]): RescoreInput["played"] => (decisions) => {
      mkdirSync(priorsDir(out, 1), { recursive: true });
      writeFileSync(join(priorsDir(out, 1), "host-1-0.jsonl"), '{"format":"native-priors/2"}\n');
      return played(decisions);
    };
    const out = join(dir, "scratch-clean");
    await playNativeGeneration(input(out, withPlayed(left(out, playedWith(0)), batch1(logOf()))));
    expect(existsSync(join(out, "rescore-priors"))).toBe(false);
    const listing = (path: string): string[] => readdirSync(path, { recursive: true, encoding: "utf8" });
    expect(listing(out).filter((name) => name.includes("rescore-priors"))).toEqual([]);
    const voided = join(dir, "scratch-voided");
    const failure = await playNativeGeneration(input(voided, { ...withPlayed(left(voided, playedWith(loadRescoreBound().bound_ppm + 1)), batch1(logOf())), max_attempts: 1 })).catch((e: unknown) => e as Error);
    expect(failure).toBeInstanceOf(Error);
    expect(existsSync(join(voided, "rescore-priors"))).toBe(false);
  }, 300_000);

  it("passes a difference at the bound, fails one above it, and a flipped action alone is only counted", async () => {
    const bound = loadRescoreBound().bound_ppm;
    const at = await playNativeGeneration(input(join(dir, "at"), withPlayed(playedWith(bound), batch1(logOf(), "flip"))));
    expect(at.summary.rescore?.max_prior_diff_ppm).toBe(bound);
    expect(at.summary.rescore?.differing).toBe(at.summary.rescore?.sampled);
    const above = await playNativeGeneration(input(join(dir, "above"), { ...withPlayed(playedWith(bound + 1), batch1(logOf())), max_attempts: 1 })).catch((e: unknown) => e as Error);
    let error: unknown = above;
    while (error instanceof Error && !(error instanceof NativeRescoreError)) error = error.cause;
    expect((above as Error).message).toMatch(/more than the reviewed bound/);
    expect((error as NativeRescoreError).seen).toMatchObject({ max_prior_diff_ppm: bound + 1, bound_ppm: bound });
    expect(existsSync(join(dir, "above", "attempts", "1"))).toBe(false);
  }, 300_000);

  it("trips on one planted divergence in the worker's own prior, and on a sampled decision the worker answers without a choice", async () => {
    const bound = loadRescoreBound().bound_ppm;
    const planted = await playNativeGeneration(input(join(dir, "planted"), { ...withPlayed(playedWith(0), batch1(logOf(), "drift-first")), max_attempts: 1 })).catch((e: unknown) => e as Error);
    let error: unknown = planted;
    while (error instanceof Error && !(error instanceof NativeRescoreError)) error = error.cause;
    expect(error).toBeInstanceOf(NativeRescoreError);
    expect((error as NativeRescoreError).seen).toMatchObject({ max_prior_diff_ppm: bound + 1, bound_ppm: bound });
    // A worker that answers the combined query with no choice is a typed failure of the rule, not a silent pass.
    const headless = (): RescoreWorker => ({ ...batch1(logOf())(), evaluate: (_battle, query) => Promise.resolve({ identity: query.identity, prior_ppm: priorOf(query), value_ppm: 0 }) as never });
    const failure = await playNativeGeneration(input(join(dir, "headless"), { ...withPlayed(playedWith(0), headless), max_attempts: 1 })).catch((e: unknown) => e as Error);
    let cause: unknown = failure;
    while (cause instanceof Error && !(cause instanceof NativeRescoreError)) cause = cause.cause;
    expect((cause as NativeRescoreError).message).toMatch(/^the batch-1 worker could not score the sample/);
  }, 300_000);

  it("takes the bound from the config record, not from the code", async () => {
    const out = join(dir, "own-bound");
    const run = await playNativeGeneration(input(out, withPlayed(playedWith(0), batch1(logOf()), { bound_ppm: 7 })));
    expect(run.summary.rescore?.bound_ppm).toBe(7);
  }, 300_000);

  it("fails closed when the host left no played priors for a sampled decision (the default reads the attempt's sidecar)", async () => {
    const failure = await playNativeGeneration(input(join(dir, "no-sidecar"), { rescore: { worker: batch1(logOf()) }, max_attempts: 1 })).catch((e: unknown) => e as Error);
    let error: unknown = failure;
    while (error instanceof Error && !(error instanceof NativeRescoreError)) error = error.cause;
    expect((error as NativeRescoreError).message).toMatch(/has no played priors/);
    const short = await playNativeGeneration(input(join(dir, "short"), { ...withPlayed((decisions) => new Map(decisions.map(({ key, query }) => [key, priorOf(query).slice(1)])), batch1(logOf())), max_attempts: 1 })).catch((e: unknown) => e as Error);
    expect((short as Error).message).toMatch(/has no played priors/);
  }, 300_000);

  it("does not read priors an earlier run of the attempt left: the attempt's directory is removed before its play", async () => {
    const out = join(dir, "stale-priors");
    const stale = priorsDir(out, 1);
    mkdirSync(stale, { recursive: true });
    writeFileSync(join(stale, "old.jsonl"), "not a priors file\n");
    const failure = await playNativeGeneration(input(out, { rescore: { worker: batch1(logOf()) }, max_attempts: 1 })).catch((e: unknown) => e as Error);
    let error: unknown = failure;
    while (error instanceof Error && !(error instanceof NativeRescoreError)) error = error.cause;
    // Not a NativePriorsError from the stale file: the host left none, so the sampled decision has none.
    expect((error as NativeRescoreError).message).toMatch(/has no played priors/);
    expect(existsSync(join(stale, "old.jsonl"))).toBe(false);
  }, 300_000);

  it("carries the run's play temperature and truncation in the sampling of each query, as the play's seat does", async () => {
    const out = join(dir, "truncated");
    mkdirSync(out, { recursive: true });
    const truncated = { ...config, generation: { ...config.generation, play: { temperature_ppm: 500_000, truncation: { min_ppm: 50_000 } } } } as typeof config;
    const log = logOf();
    await playNativeGeneration(input(out, { options: { engine, config: truncated, generation: 1, policy_id: POLICY, client: client(), pool }, ...withPlayed(playedWith(0, 500_000), batch1(log)) }));
    expect(log.queries.length).toBeGreaterThan(0);
    expect(log.queries.every((q) => q.sampling.kind === "evaluate" && q.sampling.pick?.temperature_ppm === 500_000 && q.sampling.pick.truncation?.kind === "threshold" && q.sampling.pick.truncation.min_ppm === 50_000)).toBe(true);
  }, 300_000);

  it("voids the attempt, and leaves its files, when the worker cannot start", async () => {
    const out = join(dir, "start-fails");
    mkdirSync(out, { recursive: true });
    const failure = await playNativeGeneration(input(out, { ...withPlayed(playedWith(0), batch1(logOf(), "start-fails")), max_attempts: 1 })).catch((e: unknown) => e as Error);
    let error: unknown = failure;
    while (error instanceof Error && !(error instanceof NativeRescoreError)) error = error.cause;
    expect((error as NativeRescoreError).message).toBe("the batch-1 worker could not score the sample (PolicyHandshakeError)");
    expect(existsSync(join(out, "attempts", "1"))).toBe(false);
    expect(existsSync(join(out, "episodes"))).toBe(false);
  }, 300_000);

  it("starts no worker when the generation played no native decision", async () => {
    const out = join(dir, "none");
    mkdirSync(out, { recursive: true });
    const log = logOf();
    const run = await playNativeGeneration(input(out, { route: () => new Set<number>(), ...withPlayed(playedWith(0), batch1(log)) }));
    expect(run.summary.rescore).toBeNull();
    expect(log).toMatchObject({ started: 0, closed: 0 });
  }, 300_000);

  it("scores nothing without the option, and records null", async () => {
    const out = join(dir, "off");
    mkdirSync(out, { recursive: true });
    expect((await playNativeGeneration(input(out))).summary.rescore).toBeNull();
  }, 300_000);

  it("reads the rows the seat played with and fails closed when they are missing, skips refused decisions, and types a failing worker", async () => {
    const withSet = (hash: string) => readTrainingRunConfig({ ...raw, generation: { ...raw.generation, backends }, model: { ...(raw as unknown as { model: { encoder: object } }).model, encoder: { ...(raw as unknown as { model: { encoder: object } }).model.encoder, options: { candidate_features: { feature_set: "probe-damage/1", feature_set_hash: hash } } } } });
    let hash = "";
    try {
      featureSetup(engine, withSet("0".repeat(64)));
    } catch (error) {
      hash = /computes as ([0-9a-f]{64})/.exec((error as Error).message)?.[1] as string;
    }
    const featured = withSet(hash);
    const features = (featureSetup(engine, featured) as NonNullable<ReturnType<typeof featureSetup>>).configs;
    const worker = Object.assign(client(), { featureSet: { feature_set: "probe-damage/1", feature_set_hash: hash } });
    const options = { engine, config: featured, generation: 1, policy_id: POLICY, client: worker, pool, features };
    const log = logOf();
    const out = join(dir, "rows");
    mkdirSync(out, { recursive: true });
    const run = await playNativeGeneration(input(out, { options, ...withPlayed(playedWith(0), batch1(log), { every_graph: true }) }));
    expect(run.summary.rescore?.max_prior_diff_ppm).toBe(0);
    expect(log.queries.every((q) => q.candidate_features?.feature_set_hash === hash)).toBe(true);
    // The play's sidecars do not stay in a committed generation: scoring its Episodes needs the rows, so it fails closed, and so does a game the plan does not hold.
    const hashes = readdirSync(join(out, "episodes")).map((name) => name.replace(/\.json$/, ""));
    // The first Episode of the M-D pool holds no decision the run's own policy made, so the case names an Episode that holds one.
    const held = hashes.find((h) => (JSON.parse(readFileSync(join(out, "episodes", `${h}.json`), "utf8")) as { decisions: { source_policy_id?: string; refused?: string }[] }).decisions.some((d) => d.source_policy_id === POLICY && d.refused === undefined)) as string;
    const written = { games: [{ plan_index: 0, stored: [{ hash: held, behaviour_policy_id: POLICY }] }], audit: { checked: 0, mismatched: [] } };
    const base = { attempt: 1, bound_ppm: 500, played: playedWith(0), dir: out, engine, pool, policy_id: POLICY, features, written, seeds: new Map([[0, "seed"]]), worker: batch1(logOf()) };
    await expect(rescoreAttempt(base)).rejects.toThrow("the rows a sampled decision was played with are missing");
    await expect(rescoreAttempt({ ...base, seeds: new Map() })).rejects.toThrow("not in the plan");
    // A decision the engine refused is drawn again, so it is not scored; a generation of no game scores nothing and starts no worker.
    const copy = join(dir, "refused");
    mkdirSync(join(copy, "episodes"), { recursive: true });
    let marked = 0;
    for (const name of readdirSync(join(out, "episodes"))) {
      const episode = JSON.parse(readFileSync(join(out, "episodes", name), "utf8")) as { decisions: { refused?: string }[] };
      (episode.decisions[0] as { refused?: string }).refused = "x";
      marked += 1;
      writeFileSync(join(copy, "episodes", name), JSON.stringify(episode));
    }
    const { features: _f, ...bare } = { ...base, written: { ...written, games: hashes.map((h, i) => ({ plan_index: i, stored: [{ hash: h, behaviour_policy_id: POLICY }] })) }, seeds: new Map(hashes.map((_, i) => [i, "seed"])) };
    const baseline = await rescoreAttempt({ ...bare, dir: out, every_graph: true });
    // Without the writer's word the graphs are counted from the Episodes: the same as the run's own, which the writer counted.
    expect(baseline.graphs).toEqual(run.summary.rescore?.graphs);
    const graphs = Object.values(baseline.graphs ?? {});
    expect(graphs.length).toBeGreaterThan(1);
    expect(graphs.reduce((n, g) => n + g.sampled, 0)).toBe(baseline.sampled);
    expect(graphs.reduce((n, g) => n + g.decisions, 0)).toBe(baseline.decisions);
    // Unless it is asked for, no graph is counted or named.
    const { graphs: _graphs, ms: _ms, ...counts } = baseline;
    const { ms: _took, ...plain } = await rescoreAttempt({ ...bare, dir: out });
    expect(plain).toEqual({ ...counts, sampled: Math.min(256, counts.decisions) });
    const full = await rescoreAttempt({ ...bare, dir: copy });
    const idle = logOf();
    const none = await rescoreAttempt({ ...bare, written: { ...written, games: [] }, worker: batch1(idle) });
    expect(none).toMatchObject({ decisions: 0, sampled: 0, differing: 0 });
    expect(idle.started).toBe(0);
    expect(marked).toBeGreaterThan(0);
    expect(full.decisions).toBeLessThan(baseline.decisions);
    // A worker that fails is a typed error of the rule (never its own words), and a worker that cannot close hides nothing.
    for (const mode of ["ask-fails", "start-fails", "ask-fails-close-fails"] as const) {
      const failed = logOf();
      const error = (await rescoreAttempt({ ...bare, dir: out, worker: batch1(failed, mode) }).catch((e: unknown) => e)) as Error;
      expect(error).toBeInstanceOf(NativeRescoreError);
      expect(error.message).toMatch(/^the batch-1 worker could not score the sample \(Policy(Reply|Handshake)Error\)$/);
      expect(failed.closed).toBe(1);
    }
    expect((await rescoreAttempt({ ...bare, dir: out, worker: batch1(logOf(), "close-fails") })).max_prior_diff_ppm).toBe(0);
    // The same sample in parts, each scored by a worker of its own.
    const whole = logOf();
    const alone = await rescoreAttempt({ ...bare, dir: out, worker: batch1(whole), clock: () => 7 });
    const sent = (logs: Log[]): string[] => logs.flatMap((l) => l.queries.map((q) => JSON.stringify(q))).sort();
    const parts = (count: number, modes: Partial<Record<number, Mode>> = {}, played = playedWith(0)) => {
      const logs: Log[] = [];
      const worker = (): RescoreWorker => {
        const log = logOf();
        logs.push(log);
        return batch1(log, modes[logs.length - 1])();
      };
      return { logs, ended: rescoreAttempt({ ...bare, dir: out, processes: count, worker, played, clock: () => 7 }) };
    };
    for (const count of [1, 2, 3]) {
      const { logs, ended } = parts(count);
      expect(await ended).toEqual(alone);
      expect(logs).toHaveLength(count);
      expect(logs.every((l) => l.started === 1 && l.closed === 1 && l.queries.length >= Math.floor(alone.sampled / count))).toBe(true);
      expect(sent(logs)).toEqual(sent([whole]));
    }
    // More workers than decisions: no worker without one.
    const many = parts(alone.sampled + 5);
    expect(await many.ended).toEqual(alone);
    expect(many.logs).toHaveLength(alone.sampled);
    // One decision played with other probabilities, or with none, fails the whole whichever part it falls to; another action is counted from every part.
    const bound = loadRescoreBound().bound_ppm;
    for (const part of [0, 1, 2]) {
      const one = (change: (prior: number[]) => number[] | undefined): RescoreInput["played"] => (decisions) => {
        const at = decisions.findIndex(({ query }, i) => i % 3 === part && query.candidates.length > 1);
        expect(at).toBeGreaterThanOrEqual(0);
        return new Map(decisions.flatMap(({ key, query }, i) => {
          const prior = i === at ? change(priorOf(query)) : priorOf(query);
          return prior === undefined ? [] : [[key, prior] as const];
        }));
      };
      const moved = one(([a, b, ...rest]) => [(a as number) + bound + 1, (b as number) - bound - 1, ...rest]);
      const far = (await parts(3, {}, moved).ended.catch((e: unknown) => e)) as NativeRescoreError;
      expect(far.message).toMatch(/more than the reviewed bound/);
      expect(far.seen).toMatchObject({ sampled: alone.sampled, max_prior_diff_ppm: bound + 1 });
      await expect(parts(3, {}, one(() => undefined)).ended).rejects.toThrow(/has no played priors/);
      const flipped = parts(3, { [part]: "flip" });
      expect((await flipped.ended).differing).toBe(flipped.logs[part]?.queries.length);
      // A worker that cannot start or dies fails the whole with the words one alone has, and every worker is closed.
      for (const mode of ["start-fails", "ask-fails", "ask-fails-close-fails"] as const) {
        const dead = parts(3, { [part]: mode });
        const error = (await dead.ended.catch((e: unknown) => e)) as Error;
        expect(error).toBeInstanceOf(NativeRescoreError);
        expect(error.message).toMatch(/^the batch-1 worker could not score the sample \(Policy(Reply|Handshake)Error\)$/);
        expect(dead.logs.map((l) => l.closed)).toEqual([1, 1, 1]);
      }
    }
    // Without a feature set no rows are read, and a temperature reaches the query.
    const log2 = logOf();
    const seen = await rescoreAttempt({ ...bare, temperature_ppm: 500_000, played: playedWith(0, 500_000), worker: batch1(log2), clock: () => 7 });
    expect(seen).toMatchObject({ max_prior_diff_ppm: 0, ms: 0 });
    expect(log2.queries.every((q) => q.sampling.kind === "evaluate" && q.sampling.pick?.temperature_ppm === 500_000)).toBe(true);
  }, 300_000);
});
