import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it, vi } from "vitest";
import { PolicyWorkerError, UnsupportedCandidateError } from "../src/evaluation-harness.ts";
import { EncoderCapacityError, type EvaluateQueryInput, PolicyProtocolError, type PolicyQueryInput, readPolicyQuery, type ValueQueryInput } from "../src/policy-protocol.ts";
import { PolicyHandshakeError, PolicyReplyError, PolicyWorkerClient, type PolicyWorkerOptions } from "../src/policy-worker.ts";
import { SAMPLES_DIR } from "../src/samples.ts";
import { CHECKPOINTS, ENCODER_VERSION, ENGINE_DATA_HASH, MAX_LINE_BYTES } from "./policy-fake.ts";

const FAKE = fileURLToPath(new URL("./fake-policy-worker.ts", import.meta.url));
const { query_id: _id, ...INPUT } = JSON.parse(readFileSync(`${SAMPLES_DIR}/v1/policy-query/valid/battle.json`, "utf8")) as PolicyQueryInput & { query_id: number };

const EVALUATE: EvaluateQueryInput = { ...INPUT, sampling: { kind: "evaluate" } };

const VALUE: ValueQueryInput = { ...INPUT, candidates: [], sampling: { kind: "value" } } as unknown as ValueQueryInput;
const VALUE_ENV = { FAKE_VALUE_QUERY: "1" };

const opened: PolicyWorkerClient[] = [];
afterEach(async () => {
  await Promise.all(opened.splice(0).map((client) => client.close()));
});

function client(mode: string, change: Partial<PolicyWorkerOptions> = {}): PolicyWorkerClient {
  const made = new PolicyWorkerClient({
    command: process.execPath,
    args: [FAKE, mode],
    env: {},
    max_line_bytes: MAX_LINE_BYTES,
    n_parallel: 1,
    handshake_timeout_ms: 10_000,
    expect: { encoder_version: ENCODER_VERSION, engine_data_hash: ENGINE_DATA_HASH, checkpoints: CHECKPOINTS },
    ...change,
  });
  opened.push(made);
  return made;
}

async function started(mode: string, change: Partial<PolicyWorkerOptions> = {}): Promise<PolicyWorkerClient> {
  const made = client(mode, change);
  await made.start();
  return made;
}

describe("the handshake (ADR-008 section 3)", () => {
  it("opens a session with a worker that speaks the same contracts and loaded what is expected", async () => {
    const worker = await started("ok");
    const recommendation = await worker.ask("g1", INPUT);
    expect(recommendation.identity).toEqual(INPUT.identity);
    expect(INPUT.candidates.map((c) => c.choice)).toContain(recommendation.choice);
  });

  it.each([
    ["bad-contracts", /other contract versions/],
    ["bad-encoder", /encoder_version other-1 is not the expected fake-1/],
    ["bad-engine", /engine_data_hash 0{64} is not the expected e{64}/],
    ["bad-checkpoints", /other checkpoints/],
    ["no-ready", /did not answer the hello with ready/],
  ])("refuses a worker that differs (%s) before any battle", async (mode, message) => {
    await expect(client(mode).start()).rejects.toThrow(PolicyHandshakeError);
    await expect(client(mode).start()).rejects.toThrow(message);
  });

  it("refuses a worker that does not answer the hello in time", async () => {
    await expect(client("silent", { handshake_timeout_ms: 300 }).start()).rejects.toThrow(/no handshake reply within 300 ms/);
  });

  it("does not end a session that outlives the handshake timeout", async () => {
    const worker = await started("ok", { handshake_timeout_ms: 2000 });
    await new Promise((resolve) => setTimeout(resolve, 2300));
    const recommendation = await worker.ask("g1", INPUT);
    expect(INPUT.candidates.map((c) => c.choice)).toContain(recommendation.choice);
  }, 15_000);

  it("closes the worker and clears the timer when the hello cannot be written", async () => {
    const cleared = vi.spyOn(globalThis, "clearTimeout");
    try {
      const worker = client("ok", { max_line_bytes: 8 });
      await expect(worker.start()).rejects.toThrow();
      // the failed start left no child behind: a second start is not "already started"
      await expect(worker.start()).rejects.not.toThrow(/already started/);
      expect(cleared).toHaveBeenCalled();
    } finally {
      cleared.mockRestore();
    }
  });

  it("refuses a hello answered with something that is not a handshake", async () => {
    await expect(client("garbage-ready").start()).rejects.toThrow(/not UTF-8 JSON/);
  });

  it("reports a worker that cannot be started as a crash", async () => {
    const error = await client("ok", { command: "/nonexistent/worker" }).start().catch((e: unknown) => e);
    expect(error).toBeInstanceOf(PolicyWorkerError);
    expect((error as PolicyWorkerError).worker_cause).toBe("crash");
  });

  it("cannot be started twice, nor asked before it is started", async () => {
    const worker = await started("ok");
    await expect(worker.start()).rejects.toThrow(/already started/);
    await expect(client("ok").ask("g1", INPUT)).rejects.toThrow(PolicyWorkerError);
  });

  it("refuses options that make no sense", () => {
    expect(() => client("ok", { n_parallel: 0 })).toThrow(RangeError);
    expect(() => client("ok", { max_line_bytes: 0 })).toThrow(RangeError);
  });
});

describe("failures are classified for guardActor (ADR-010 section 2)", () => {
  it.each([
    ["crash", "crash", /exit code 3/],
    ["oom", "out_of_memory", /MemoryError/],
    ["kill", "out_of_memory", /signal SIGKILL/],
  ])("a worker that dies (%s) is a PolicyWorkerError, and nothing is retried", async (mode, cause, detail) => {
    const worker = await started(mode);
    const error = await worker.ask("g1", INPUT).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(PolicyWorkerError);
    expect((error as PolicyWorkerError).worker_cause).toBe(cause);
    expect((error as Error).message).toMatch(detail);
    // The session is over: a later query fails at once with the same cause.
    await expect(worker.ask("g2", INPUT)).rejects.toBe(error);
  });

  it.each([
    ["malformed", /not UTF-8 JSON/],
    ["bad-utf8", /not UTF-8 JSON/],
    ["spaced", /not in RFC 8785/],
    ["duplicate-key", /not in RFC 8785/],
    ["unknown-id", /names no outstanding query/],
    ["long", /longer than 4000000 bytes/],
    ["long-unterminated", /longer than 4000000 bytes/],
  ])("a malformed frame (%s) is an invalid reply and ends the session", async (mode, message) => {
    const worker = await started(mode);
    const error = await worker.ask("g1", INPUT).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(PolicyReplyError);
    expect((error as Error).message).toMatch(message);
    await expect(worker.ask("g2", INPUT)).rejects.toBe(error);
  });

  it.each([
    ["bad-schema", /not a PolicyReply/],
    ["wrong-identity", /another request/],
    ["wrong-choice", /not among the candidates/],
    ["wrong-policy", /names policy policy:other/],
  ])("an invalid reply (%s) is a PolicyReplyError", async (mode, message) => {
    const worker = await started(mode);
    await expect(worker.ask("g1", INPUT)).rejects.toThrow(PolicyReplyError);
    await expect(worker.ask("g2", INPUT)).rejects.toThrow(message);
  });

  it("a schema-invalid reply for one query leaves the session usable for the next game", async () => {
    const worker = await started("bad-then-ok");
    await expect(worker.ask("g1", INPUT)).rejects.toThrow(PolicyReplyError);
    expect((await worker.ask("g2", INPUT)).identity).toEqual(INPUT.identity);
  });

  it("an unsupported candidate is a harness incident, not a policy failure", async () => {
    const worker = await started("unsupported");
    await expect(worker.ask("g1", INPUT)).rejects.toThrow(UnsupportedCandidateError);
  });

  it("a refused query is a protocol fault of the harness", async () => {
    const worker = await started("invalid-query");
    await expect(worker.ask("g1", INPUT)).rejects.toThrow(PolicyProtocolError);
    await expect(worker.ask("g1", INPUT)).rejects.not.toThrow(EncoderCapacityError);
  });

  it("a state the worker's encoder has no place for has an error of its own", async () => {
    await expect((await started("encoder-capacity")).ask("g1", INPUT)).rejects.toThrow(EncoderCapacityError);
  });

  it("refuses to send a query above the candidate cap, or above the line limit", async () => {
    const worker = await started("ok");
    const many: PolicyQueryInput = { ...INPUT, candidates: Array.from({ length: 1025 }, (_, i) => ({ choice: `team ${i}`, pending: false })) as PolicyQueryInput["candidates"] };
    await expect(worker.ask("g1", many)).rejects.toThrow(/not a PolicyQuery/);
    const small = await started("ok", { max_line_bytes: 3000 });
    await expect(small.ask("g1", INPUT)).rejects.toThrow(/exceeds the maximum line length 3000/);
  });
});

describe("a worker that was never started", () => {
  it("is started by the first beginGame (the routed games of a native generation start it), and not again by the next", async () => {
    const worker = client("ok");
    await worker.beginGame();
    expect(INPUT.candidates.map((c) => c.choice)).toContain((await worker.ask("g1", INPUT)).choice);
    await worker.beginGame();
    expect(INPUT.candidates.map((c) => c.choice)).toContain((await worker.ask("g1", INPUT)).choice);
  });
});

describe("evaluate queries (ADR-026 section 5)", () => {
  it("returns the prior and value of the worker, re-checked against the query", async () => {
    const worker = await started("ok");
    const evaluation = await worker.evaluate("g1", EVALUATE);
    expect(evaluation.identity).toEqual(INPUT.identity);
    expect(evaluation.prior_ppm).toHaveLength(INPUT.candidates.length);
    expect(evaluation.value_ppm).toBe(500000);
    // the same session still answers a choice query
    expect(INPUT.candidates.map((c) => c.choice)).toContain((await worker.ask("g1", INPUT)).choice);
  });

  it("answers a combined query (a pick) with the choice of the same reply, and none without one", async () => {
    const worker = await started("ok");
    const pick = { u: 4_503_599_627_370_496, temperature_ppm: 500_000, truncation: { kind: "threshold", min_ppm: 30_000 } };
    const combined = await worker.evaluate("g1", { ...INPUT, sampling: { kind: "evaluate", pick } } as unknown as EvaluateQueryInput);
    expect(INPUT.candidates.map((c) => c.choice)).toContain((combined as { choice?: string }).choice);
    expect("choice" in (await worker.evaluate("g1", EVALUATE))).toBe(false);
  });

  it.each([
    ["eval-choice-missing", /no choice/],
    ["eval-choice-outside", /not among the candidates/],
  ])("a combined query's invalid reply (%s) is a PolicyReplyError", async (mode, message) => {
    const worker = await started(mode);
    await expect(worker.evaluate("g1", { ...INPUT, sampling: { kind: "evaluate", pick: { u: 1 } } } as unknown as EvaluateQueryInput)).rejects.toThrow(message);
  });

  it("an evaluation with a choice nobody asked for is a PolicyReplyError", async () => {
    const worker = await started("eval-choice-unasked");
    await expect(worker.evaluate("g1", EVALUATE)).rejects.toThrow(/asked no pick/);
  });

  it("readPolicyQuery refuses an explicit default temperature in a pick", () => {
    expect(() => readPolicyQuery({ ...INPUT, query_id: 1, sampling: { kind: "evaluate", pick: { u: 1, temperature_ppm: 1_000_000 } } })).toThrow(/must be omitted/);
  });

  it("keeps the two entry points apart", async () => {
    const worker = await started("ok");
    await expect(worker.ask("g1", EVALUATE)).rejects.toThrow(/evaluate\(\)/);
    await expect(worker.evaluate("g1", INPUT as unknown as EvaluateQueryInput)).rejects.toThrow(/sampling is evaluate/);
  });

  it.each([
    ["eval-short", /1 prior entries for 2 candidates|prior entries for/],
    ["eval-long", /prior entries for/],
    ["eval-wrong-identity", /another request/],
    ["eval-bad-schema", /not an EvaluationReply/],
    ["eval-recommendation", /not an EvaluationReply/],
  ])("an invalid evaluation (%s) is a PolicyReplyError", async (mode, message) => {
    const worker = await started(mode);
    const error = await worker.evaluate("g1", EVALUATE).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(PolicyReplyError);
    expect((error as Error).message).toMatch(message);
  });

  it("classifies a refusal as for a recommendation", async () => {
    await expect((await started("unsupported")).evaluate("g1", EVALUATE)).rejects.toThrow(UnsupportedCandidateError);
    await expect((await started("invalid-query")).evaluate("g1", EVALUATE)).rejects.toThrow(PolicyProtocolError);
  });
});

describe("value queries (ADR-026 erratum E2 decision 7)", () => {
  it("returns the value of a worker that stated value_query, re-checked against the query", async () => {
    const worker = await started("ok", { env: VALUE_ENV });
    expect(worker.valueQuery).toBe(true);
    const value = await worker.value("g1", VALUE);
    expect(value).toEqual({ identity: INPUT.identity, value_ppm: 500000 });
    // the same session still answers evaluate and choice queries, rows and candidates intact
    expect((await worker.evaluate("g1", EVALUATE)).prior_ppm).toHaveLength(INPUT.candidates.length);
    expect(INPUT.candidates.map((c) => c.choice)).toContain((await worker.ask("g1", INPUT)).choice);
  });

  it("refuses to send a value query to a worker that did not state value_query", async () => {
    const worker = await started("ok");
    expect(worker.valueQuery).toBe(false);
    await expect(worker.value("g1", VALUE)).rejects.toThrow(/stated no value_query/);
  });

  it("keeps the entry points apart", async () => {
    const worker = await started("ok", { env: VALUE_ENV });
    await expect(worker.ask("g1", VALUE as unknown as PolicyQueryInput)).rejects.toThrow(/evaluate\(\) or value\(\)/);
    await expect(worker.evaluate("g1", VALUE as unknown as EvaluateQueryInput)).rejects.toThrow(/sampling is evaluate/);
    await expect(worker.value("g1", EVALUATE as unknown as ValueQueryInput)).rejects.toThrow(/sampling is value/);
  });

  it("refuses a value query that carries candidates, rows or a sheet (the reader rules)", async () => {
    const worker = await started("ok", { env: VALUE_ENV });
    await expect(worker.value("g1", { ...VALUE, candidates: INPUT.candidates } as unknown as ValueQueryInput)).rejects.toThrow(/carries no candidates/);
    await expect(worker.value("g1", { ...VALUE, candidate_features: { feature_set: "probe-damage/1", feature_set_hash: "a".repeat(64), rows: [] } } as unknown as ValueQueryInput)).rejects.toThrow(/no candidate_features/);
    await expect(worker.ask("g1", { ...INPUT, candidates: [] })).rejects.toThrow(/only a value query/);
  });

  it("sends no rows to a worker that stated a feature set, for a value query", async () => {
    const set = { feature_set: "probe-damage/1", feature_set_hash: "a".repeat(64) };
    const worker = await started("ok", { env: { ...VALUE_ENV, FAKE_FEATURE_SET: JSON.stringify(set) }, features: set });
    expect((await worker.value("g1", VALUE)).value_ppm).toBe(500000);
    await expect(worker.ask("g1", INPUT)).rejects.toThrow(/carries no candidate_features/);
  });

  it.each([
    ["value-wrong-identity", /another request/],
    ["value-evaluation", /not a value/],
  ])("an invalid value reply (%s) is a PolicyReplyError", async (mode, message) => {
    const worker = await started(mode, { env: VALUE_ENV });
    const error = await worker.value("g1", VALUE).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(PolicyReplyError);
    expect((error as Error).message).toMatch(message);
  });

  it("classifies a refusal as for a recommendation", async () => {
    await expect((await started("unsupported", { env: VALUE_ENV })).value("g1", VALUE)).rejects.toThrow(UnsupportedCandidateError);
    await expect((await started("invalid-query", { env: VALUE_ENV })).value("g1", VALUE)).rejects.toThrow(PolicyProtocolError);
  });

  it("an evaluate query answered with a value is a PolicyReplyError", async () => {
    const error = await (await started("eval-value")).evaluate("g1", EVALUATE).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(PolicyReplyError);
    expect((error as Error).message).toMatch(/not an evaluation/);
  });
});

describe("a stated batch of value queries", () => {
  const batch = (n: number): ValueQueryInput[] => Array.from({ length: n }, () => ({ ...VALUE, sampling: { kind: "value", batch: n } }) as ValueQueryInput);

  it("returns one value per query in order, whatever n_parallel is, and holds the battle until all are answered", async () => {
    const worker = await started("ok", { env: VALUE_ENV, n_parallel: 1 });
    const asked = worker.values("g1", batch(3));
    await expect(worker.value("g1", VALUE)).rejects.toThrow(/already has a query outstanding/);
    const others = [worker.value("g2", VALUE), worker.value("g3", VALUE)];
    expect(await asked).toEqual(Array.from({ length: 3 }, () => ({ identity: INPUT.identity, value_ppm: 500000 })));
    expect(await Promise.all(others)).toHaveLength(2);
    expect((await worker.value("g1", VALUE)).value_ppm).toBe(500000);
  });

  it("refuses a list that is not the stated batch, and a worker without value_query", async () => {
    const worker = await started("ok", { env: VALUE_ENV });
    for (const bad of [[], [VALUE], batch(3).slice(1), [...batch(2).slice(1), VALUE], [EVALUATE, EVALUATE] as unknown as ValueQueryInput[]]) {
      await expect(worker.values("g1", bad)).rejects.toThrow(/states the number of queries/);
    }
    await expect(worker.value("g1", batch(2)[0] as ValueQueryInput)).rejects.toThrow(/sent with values\(\)/);
    await expect((await started("ok")).values("g1", batch(2))).rejects.toThrow(/stated no value_query/);
  });

  it("sends nothing when one query is refused here", async () => {
    const worker = await started("ok", { env: VALUE_ENV });
    const [first, second] = batch(2) as [ValueQueryInput, ValueQueryInput];
    await expect(worker.values("g1", [first, { ...second, candidates: INPUT.candidates } as unknown as ValueQueryInput])).rejects.toThrow(/carries no candidates/);
    expect(await worker.values("g1", batch(2))).toHaveLength(2);
  });

  it("re-checks every reply, and leaves the session usable after a bad one", async () => {
    const worker = await started("value-wrong-identity", { env: VALUE_ENV });
    await expect(worker.values("g1", batch(2))).rejects.toThrow(/another request/);
    await expect(worker.values("g1", batch(2))).rejects.toThrow(PolicyReplyError);
  });
});

describe("a worker's stderr", () => {
  it("never reaches a forfeit detail beyond the class of its last line", async () => {
    const worker = await started("leaky");
    const error = (await worker.ask("g1", INPUT).catch((e: unknown) => e)) as PolicyWorkerError;
    expect(error).toBeInstanceOf(PolicyWorkerError);
    expect(error.message).toContain("ValueError");
    for (const leaked of ["bad value", "species", "Traceback"]) expect(error.message).not.toContain(leaked);
  });
});

describe("one query per battle, at most n_parallel at once (ADR-010 section 2)", () => {
  it("refuses a second query for a battle that has one outstanding", async () => {
    const worker = await started("slow");
    const first = worker.ask("g1", INPUT);
    await expect(worker.ask("g1", INPUT)).rejects.toThrow(/already has a query outstanding/);
    await first;
    // Answered: the battle may ask again.
    await worker.ask("g1", INPUT);
  });

  it("holds a query back while n_parallel are outstanding", async () => {
    const serial = await started("concurrency", { n_parallel: 1 });
    const replies = await Promise.all([serial.ask("g1", INPUT), serial.ask("g2", INPUT), serial.ask("g3", INPUT)]);
    expect(replies.map((r) => r.elapsed_ms)).toEqual([1, 1, 1]);
    const parallel = await started("concurrency", { n_parallel: 2 });
    const both = await Promise.all([parallel.ask("g1", INPUT), parallel.ask("g2", INPUT), parallel.ask("g3", INPUT)]);
    expect(Math.max(...both.map((r) => r.elapsed_ms))).toBe(2);
  });

  it("fails the queries that wait when the worker dies", async () => {
    const worker = await started("crash");
    const results = await Promise.allSettled([worker.ask("g1", INPUT), worker.ask("g2", INPUT)]);
    expect(results.map((r) => r.status)).toEqual(["rejected", "rejected"]);
  });
});

describe("peak memory (#1069)", () => {
  it("reports the worker's high-water mark, and keeps it after the worker is closed or restarted", async () => {
    const worker = await started("ok");
    const live = worker.peakRssBytes();
    if (process.platform === "linux") expect(live).toBeGreaterThan(10_000_000);
    await worker.restart();
    expect(worker.peakRssBytes() ?? 0).toBeGreaterThanOrEqual(live ?? 0);
    await worker.close();
    expect(worker.peakRssBytes() ?? 0).toBeGreaterThanOrEqual(live ?? 0);
    expect(client("ok").peakRssBytes()).toBeNull(); // never started
  });
});

describe("restart and close", () => {
  it("beginGame leaves a healthy worker running, and restarts one that has an abandoned query", async () => {
    const worker = await started("slow");
    await worker.beginGame();
    const abandoned = worker.ask("g1", INPUT).catch((e: unknown) => e);
    // The query is still outstanding (a guard gave up on it): its battle id is taken.
    await expect(worker.ask("g1", INPUT)).rejects.toThrow(/already has a query outstanding/);
    await worker.beginGame();
    expect(await abandoned).toBeInstanceOf(PolicyWorkerError);
    expect((await worker.ask("g1", INPUT)).identity).toEqual(INPUT.identity);
  });

  it("restarts a crashed worker between games, with a fresh session", async () => {
    const worker = await started("crash");
    await expect(worker.ask("g1", INPUT)).rejects.toThrow(PolicyWorkerError);
    await worker.restart();
    // Still the crashing fake: the new session begins, and fails on its own query.
    await expect(worker.ask("g2", INPUT)).rejects.toThrow(/exit code 3/);
  });

  it("closes cleanly and is idempotent", async () => {
    const worker = await started("ok");
    await worker.close();
    await worker.close();
    await expect(worker.ask("g1", INPUT)).rejects.toThrow(/closed/);
  });

  it("closes a worker that is slow to end by killing it", async () => {
    const worker = await started("slow");
    const pending = worker.ask("g1", INPUT).catch((e: unknown) => e);
    await worker.close();
    expect(await pending).toBeInstanceOf(PolicyWorkerError);
  });
});
