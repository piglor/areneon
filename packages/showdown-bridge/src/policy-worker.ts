// The TS side of the policy worker (ADR-010 §2): spawns the Python worker with
// stdio only, opens the session with the handshake (ADR-008 §3), and answers
// `ask` with a re-checked Recommendation. Every failure is classified for
// `guardActor`: a dead worker is a `PolicyWorkerError`, a bad reply a
// `PolicyReplyError` (a policy forfeit), an unsupported candidate an
// `UnsupportedCandidateError` and a query the client itself cannot send a
// `PolicyProtocolError` (both harness incidents). Nothing is retried; a
// crashed worker is restarted between games (`restart`), never mid-game.
//
// Overrun rule: `guardActor` cannot cancel a query that ran past its budget,
// so that query stays outstanding (its battle id and its `n_parallel` slot
// stay taken) until the worker answers, and a serial worker makes the next
// game's queries wait behind it. Call `beginGame()` before every game, while
// no game is running on the client: it restarts the worker if a query was
// abandoned or the session has failed, so the next game gets a clean worker
// and is never charged for the last one's overrun. Without a restart it does
// nothing.
//
// Frames are as strict as the worker's: a reply line must be the JCS bytes of
// its value (no duplicate keys, no spacing, no floats), or it is invalid.

import { type ChildProcessWithoutNullStreams, spawn } from "node:child_process";
import type { FeatureSetStatement, Ready } from "@areneon/schema/types/v1/policy-handshake.ts";
import type { Recommendation } from "@areneon/schema/types/v1/recommendation.ts";
import { type Json, jcs } from "./canonical-json.ts";
import { PolicyWorkerError, UnsupportedCandidateError } from "./evaluation-harness.ts";
import { answersRequest } from "./episode.ts";
import { largest, peakRssOf } from "./process-usage.ts";
import { sheetSourceFits } from "./sheet-builders.ts";
import {
  contractVersions,
  type EvaluateQueryInput,
  type Evaluation,
  encodeFrame,
  inferenceWire,
  type InferenceSettings,
  EncoderCapacityError,
  PolicyProtocolError,
  type PolicyQuery,
  type PolicyQueryInput,
  readEvaluationReply,
  readHandshake,
  readPolicyQuery,
  readPolicyReply,
  type ValueEvaluation,
  type ValueQueryInput,
} from "./policy-protocol.ts";

/** What the actor needs from a worker: one query, one re-checked answer. */
export interface PolicyClient {
  /**
   * The candidate feature set the worker stated at the handshake (ADR-022 section 3), or null/absent when its
   * checkpoints need none. `policyActor` attaches `candidate_features` only for a client that states one.
   */
  readonly featureSet?: FeatureSetStatement | null;
  /**
   * The opponent sheet source the worker stated at the handshake (ADR-027 slice 4), or null/absent when its checkpoints
   * need none. `policyActor` attaches `opponent_sheet` only for a client that states one.
   */
  readonly sheetSource?: FeatureSetStatement | null;
  /**
   * Ask for one choice. `battle` names the game: a second query for a battle
   * that still has one outstanding is refused, so the worker never holds two.
   */
  ask(battle: string, query: PolicyQueryInput): Promise<Recommendation>;
}

/**
 * What a search needs from a worker (ADR-026 section 5): the policy's prior over a request's candidates and its value of the
 * state, from one batch-1 forward pass, as an `EvaluationReply` the client has re-checked.
 */
export interface EvaluationClient {
  evaluate(battle: string, query: EvaluateQueryInput): Promise<Evaluation>;
  /**
   * True when the worker stated `value_query` at the handshake (ADR-026 erratum E2 decision 7): its encoder reads nothing of the
   * candidates or their rows in the trunk, so it answers `value` queries. Absent or false: the search asks `evaluate` for its leaves
   * (and refuses a pair that reads candidate features).
   */
  readonly valueQuery?: boolean;
  /** The policy's value of a state with no candidates and no rows, from the trunk and value head alone (same session rules as `evaluate`). */
  value?(battle: string, query: ValueQueryInput): Promise<ValueEvaluation>;
  /** The values of several states from one forward pass: every query states their number (`sampling.batch`). One value per query, in order. */
  values?(battle: string, queries: readonly ValueQueryInput[]): Promise<ValueEvaluation[]>;
}

/** The error a worker's typed refusal of a query stands for. */
function refusalOf(reply: { error: string; detail: string; cause?: string }): Error {
  if (reply.error === "unsupported_candidate") return new UnsupportedCandidateError(reply.detail);
  const message = `the worker refused the query: ${reply.detail}`;
  return reply.cause === "encoder_capacity" ? new EncoderCapacityError(message) : new PolicyProtocolError(message);
}

/** The worker's reply is invalid: schema-invalid, for another query, wrong identity, or a choice outside the candidates. A policy forfeit. */
export class PolicyReplyError extends Error {
  override name = "PolicyReplyError";
}

/** The worker is not the one the run expects. Raised before any battle starts. */
export class PolicyHandshakeError extends Error {
  override name = "PolicyHandshakeError";
}

export interface PolicyWorkerOptions {
  /** The program to run, resolved against `env.PATH`. */
  command: string;
  args: readonly string[];
  cwd?: string;
  /** The child's whole environment: it inherits nothing else. */
  env?: Readonly<Record<string, string>>;
  /** The longest line either side may send (`TrainingRunConfig`). */
  max_line_bytes: number;
  /** Most queries outstanding at once, one per battle (`n_parallel`). */
  n_parallel: number;
  /** How long the worker may take to answer the hello. */
  handshake_timeout_ms: number;
  /**
   * The feature set this side can supply (ADR-022 section 3), when it can supply one. A worker that states another
   * set, or any set when this is absent, is refused at the handshake; a worker that states none needs none.
   */
  features?: FeatureSetStatement;
  /**
   * The opponent sheet source this side can supply (ADR-027 slice 4): `{feature_set: "opponent-sheet/1", feature_set_hash}`. A
   * worker that states another source, or any source when this is absent, is refused at the handshake.
   */
  sheet?: FeatureSetStatement;
  /**
   * The batching this client asks of the worker (ADR-028 section 2 F2): set only by a training self-play client of a run whose config
   * says `generation.inference`. It goes in the hello and the worker must state exactly it in `ready`. Absent is batch 1, and a
   * worker that states any batching is then refused: every evaluation, head-to-head, private-test and sealed client leaves it absent.
   */
  inference?: InferenceSettings;
  /** What the run expects the worker to have loaded. */
  expect: {
    encoder_version: string;
    engine_data_hash: string;
    checkpoints: Ready["checkpoints"];
  };
}

interface Outstanding {
  query: PolicyQuery;
  resolve: (answer: Recommendation | Evaluation | ValueEvaluation) => void;
  reject: (error: Error) => void;
}

const STDERR_TAIL = 2048;
const OUT_OF_MEMORY = /MemoryError|out of memory/i;

/**
 * What a forfeit detail may say of a worker's stderr: the class of its last
 * line (`MemoryError` of `MemoryError: ...`) and nothing else, since the rest
 * may hold values from a query.
 */
function errorClass(stderr: string): string {
  const last = stderr.trim().split("\n").at(-1) ?? "";
  return /^([A-Za-z_][A-Za-z0-9_.]*):/.exec(last)?.[1] ?? "unknown error";
}

/** A `PolicyClient` on a child process speaking the worker protocol. */
export class PolicyWorkerClient implements PolicyClient, EvaluationClient {
  readonly #options: PolicyWorkerOptions;
  #child: ChildProcessWithoutNullStreams | undefined;
  #failure: Error | undefined;
  #featureSet: FeatureSetStatement | null = null;
  #sheetSource: FeatureSetStatement | null = null;
  #valueQuery = false;
  #closing = false;
  #peakRss: number | null = null;
  #stderr = "";
  #rest: Buffer = Buffer.alloc(0);
  #onReady: ((line: unknown) => void) | undefined;
  #rejectReady: ((error: Error) => void) | undefined;
  #nextId = 1;
  readonly #outstanding = new Map<number, Outstanding>();
  readonly #battles = new Set<string>();
  readonly #waiting: (() => void)[] = [];

  constructor(options: PolicyWorkerOptions) {
    if (!Number.isInteger(options.n_parallel) || options.n_parallel < 1) {
      throw new RangeError("n_parallel must be a positive integer");
    }
    if (!Number.isInteger(options.max_line_bytes) || options.max_line_bytes < 1) {
      throw new RangeError("max_line_bytes must be a positive integer");
    }
    if (options.inference !== undefined && (options.inference.kind !== "batched" || !Number.isInteger(options.inference.max_batch) || options.inference.max_batch < 2 || options.inference.max_batch > options.n_parallel)) {
      throw new RangeError("inference is {kind: batched, max_batch} with 2 <= max_batch <= n_parallel");
    }
    if (options.inference?.device !== undefined && options.inference.device !== "cuda") throw new RangeError("inference device is cuda, or absent for the CPU");
    this.#options = options;
  }

  /** The feature set the worker stated at the last handshake, or null. */
  get featureSet(): FeatureSetStatement | null {
    return this.#featureSet;
  }

  /** The opponent sheet source the worker stated at the last handshake, or null. */
  get sheetSource(): FeatureSetStatement | null {
    return this.#sheetSource;
  }

  /** Whether the worker stated `value_query` at the last handshake. */
  get valueQuery(): boolean {
    return this.#valueQuery;
  }

  /** Spawn the worker and open the session; resolves once the handshake agrees. */
  async start(): Promise<void> {
    if (this.#child !== undefined) throw new Error("the policy worker is already started");
    const { command, args, cwd, env = {}, handshake_timeout_ms, max_line_bytes } = this.#options;
    this.#failure = undefined;
    this.#featureSet = null;
    this.#sheetSource = null;
    this.#valueQuery = false;
    this.#closing = false;
    this.#stderr = "";
    this.#rest = Buffer.alloc(0);
    this.#nextId = 1;
    const child = spawn(command, [...args], { cwd, env: { ...env }, stdio: ["pipe", "pipe", "pipe"] });
    this.#child = child;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const ready = new Promise<unknown>((resolve, reject) => {
      this.#onReady = resolve;
      timer = setTimeout(
        () => this.#fail(new PolicyHandshakeError(`no handshake reply within ${handshake_timeout_ms} ms`)),
        handshake_timeout_ms,
      );
      child.once("close", () => clearTimeout(timer));
      this.#rejectReady = reject;
    });
    // If the hello cannot be written, `ready` is never awaited: its later rejection is not unhandled.
    ready.catch(() => undefined);
    child.stdout.on("data", (chunk: Buffer) => this.#read(chunk));
    child.stderr.on("data", (chunk: Buffer) => {
      this.#stderr = (this.#stderr + chunk.toString("utf8")).slice(-STDERR_TAIL);
    });
    child.stdin.on("error", () => {
      // A broken pipe: the close handler reports why the worker is gone.
    });
    child.once("error", (error) => this.#fail(new PolicyWorkerError("crash", `cannot start the worker: ${error.message}`)));
    child.once("close", (code, signal) => this.#closed(code, signal));
    try {
      const { inference } = this.#options;
      child.stdin.write(encodeFrame({ schema_version: 1, message: { kind: "hello", contracts: contractVersions(), ...(inference === undefined ? {} : { inference: inferenceWire(inference) }) } }, max_line_bytes));
      this.#check(await ready);
    } catch (error) {
      await this.close();
      throw error;
    } finally {
      // The timer bounds the handshake only: left running it would end every
      // session that lasts that long, killing the worker mid-game (#912).
      clearTimeout(timer);
    }
  }

  #check(line: unknown): void {
    const { message } = readHandshake(line);
    if (message.kind !== "ready") throw new PolicyHandshakeError("the worker did not answer the hello with ready");
    const { expect, features: expect_features } = this.#options;
    const same = (a: unknown, b: unknown): boolean => jcs(a as Json) === jcs(b as Json);
    if (!same(message.contracts, contractVersions())) {
      throw new PolicyHandshakeError(`the worker speaks other contract versions: ${jcs(message.contracts as unknown as Json)}`);
    }
    if (message.encoder_version !== expect.encoder_version) {
      throw new PolicyHandshakeError(`encoder_version ${message.encoder_version} is not the expected ${expect.encoder_version}`);
    }
    if (message.engine_data_hash !== expect.engine_data_hash) {
      throw new PolicyHandshakeError(`engine_data_hash ${message.engine_data_hash} is not the expected ${expect.engine_data_hash}`);
    }
    if (!same(message.checkpoints, expect.checkpoints)) {
      throw new PolicyHandshakeError(`the worker loaded other checkpoints: ${jcs(message.checkpoints as unknown as Json)}`);
    }
    // The batching: exactly what the hello asked for (none: batch 1), so a client that asks for batch 1 refuses a batching worker.
    const asked = this.#options.inference;
    // The whole setting, device included: a batch-1 (evaluation) client refuses any batching worker, the GPU one too (ADR-030 step 4).
    if (!same(message.inference ?? null, asked === undefined ? null : inferenceWire(asked))) {
      throw new PolicyHandshakeError(`the worker states the batching ${message.inference === undefined ? "none (batch 1)" : jcs(message.inference as unknown as Json)}, not the expected ${asked === undefined ? "none (batch 1)" : jcs(asked as unknown as Json)}`);
    }
    // A stated feature set must be exactly one this side supplies; no statement means the checkpoints need none.
    const stated = message.feature_set;
    if (stated !== undefined && (expect_features === undefined || !same(stated, expect_features))) {
      throw new PolicyHandshakeError(`the worker needs the candidate feature set ${jcs(stated as unknown as Json)}, which this side cannot supply`);
    }
    this.#featureSet = stated ?? null;
    // Likewise a stated opponent sheet source must be exactly the one this side supplies.
    const sheet = message.opponent_sheet;
    if (sheet !== undefined && (this.#options.sheet === undefined || !same(sheet, this.#options.sheet))) {
      throw new PolicyHandshakeError(`the worker needs the opponent sheet source ${jcs(sheet as unknown as Json)}, which this side cannot supply`);
    }
    this.#sheetSource = sheet ?? null;
    this.#valueQuery = message.value_query === true;
  }

  async ask(battle: string, input: PolicyQueryInput): Promise<Recommendation> {
    if (input.sampling.kind === "evaluate" || input.sampling.kind === "value") throw new PolicyProtocolError("an evaluate or value query is sent with evaluate() or value(), not ask()");
    return (await this.#send(battle, input)) as Recommendation;
  }

  /**
   * Ask for the policy's prior and value (ADR-026 section 5): the same session rules as `ask` (one query per battle, at most
   * `n_parallel`), the same classification of failures. The reply is re-checked against the query before it is returned.
   */
  async evaluate(battle: string, input: EvaluateQueryInput): Promise<Evaluation> {
    if (input.sampling.kind !== "evaluate") throw new PolicyProtocolError("evaluate() takes a query whose sampling is evaluate");
    return (await this.#send(battle, input)) as Evaluation;
  }

  /**
   * Ask for the policy's value of a state alone (ADR-026 erratum E2 decision 7): a query with no candidates and no rows, which the
   * search sends for its leaves to a worker that stated `value_query`. The same session rules as `evaluate`; refused for a worker that
   * did not state it. The reply is re-checked against the query before it is returned.
   */
  async value(battle: string, input: ValueQueryInput): Promise<ValueEvaluation> {
    if (input.sampling.kind !== "value") throw new PolicyProtocolError("value() takes a query whose sampling is value");
    if (input.sampling.batch !== undefined) throw new PolicyProtocolError("a query of a stated batch is sent with values()");
    if (!this.#valueQuery) throw new PolicyProtocolError("the worker stated no value_query: it answers no value query");
    return (await this.#send(battle, input as unknown as PolicyQueryInput)) as ValueEvaluation;
  }

  /**
   * Ask for the values of several states in one forward pass: each query states their number, and they are written one after the other with
   * nothing between them. The battle is held until all are answered. The batch goes out as soon as there is room for one query, so it may
   * exceed `n_parallel`; the other battles wait meanwhile. The first failure in the queries' order is thrown, once every reply is in.
   */
  async values(battle: string, inputs: readonly ValueQueryInput[]): Promise<ValueEvaluation[]> {
    if (inputs.length === 0 || inputs.some(({ sampling }) => sampling.kind !== "value" || sampling.batch !== inputs.length)) {
      throw new PolicyProtocolError("values() takes value queries of which each states the number of queries as its batch");
    }
    if (!this.#valueQuery) throw new PolicyProtocolError("the worker stated no value_query: it answers no value query");
    return (await this.#sendAll(battle, inputs as unknown as readonly PolicyQueryInput[])) as ValueEvaluation[];
  }

  async #send(battle: string, input: PolicyQueryInput): Promise<Recommendation | Evaluation | ValueEvaluation> {
    return (await this.#sendAll(battle, [input]))[0] as Recommendation | Evaluation | ValueEvaluation;
  }

  /** Check every query, then write them in one go; nothing is sent when one is refused here. */
  async #sendAll(battle: string, inputs: readonly PolicyQueryInput[]): Promise<(Recommendation | Evaluation | ValueEvaluation)[]> {
    if (this.#failure !== undefined) throw this.#failure;
    if (this.#child === undefined) throw new PolicyWorkerError("crash", "the policy worker is not started");
    if (this.#battles.has(battle)) {
      throw new PolicyProtocolError(`battle ${battle} already has a query outstanding`);
    }
    this.#battles.add(battle);
    try {
      while (this.#outstanding.size >= this.#options.n_parallel) {
        await new Promise<void>((resolve) => this.#waiting.push(resolve));
        if (this.#failure !== undefined) throw this.#failure;
      }
      const framed = inputs.map((input) => {
        const query = readPolicyQuery({ ...input, query_id: this.#nextId++ });
        this.#checkFeatures(query);
        this.#checkSheet(query);
        return { query, frame: encodeFrame(query, this.#options.max_line_bytes) };
      });
      const replies = await Promise.allSettled(
        framed.map(
          ({ query, frame }) =>
            new Promise<Recommendation | Evaluation | ValueEvaluation>((resolve, reject) => {
              this.#outstanding.set(query.query_id, { query, resolve, reject });
              (this.#child as ChildProcessWithoutNullStreams).stdin.write(frame);
            }),
        ),
      );
      return replies.map((reply) => {
        if (reply.status === "rejected") throw reply.reason as Error;
        return reply.value;
      });
    } finally {
      this.#battles.delete(battle);
      // A batch frees several places at once: every waiting query looks again. One query frees one.
      for (const resume of this.#waiting.splice(0, inputs.length > 1 ? this.#waiting.length : 1)) resume();
    }
  }

  /** `candidate_features` go to a worker that stated a feature set, and then must be that set; to no other. */
  #checkFeatures(query: PolicyQuery): void {
    if (query.sampling.kind === "value") return; // value-only: the reader has refused rows
    const sent = query.candidate_features;
    const stated = this.#featureSet;
    if (stated === null) {
      if (sent !== undefined) throw new PolicyProtocolError("the query carries candidate_features, but the worker stated no feature set");
    } else if (sent === undefined) {
      throw new PolicyProtocolError("the worker stated a feature set, but the query carries no candidate_features");
    } else if (sent.feature_set !== stated.feature_set || sent.feature_set_hash !== stated.feature_set_hash) {
      throw new PolicyProtocolError("the query's candidate_features are of another feature set than the worker stated");
    }
  }

  /** `opponent_sheet` goes to a worker that stated a source, and then must be that source's block; to no other. */
  #checkSheet(query: PolicyQuery): void {
    if (query.sampling.kind === "value") return; // value-only: the reader has refused a block
    const sent = query.opponent_sheet;
    const stated = this.#sheetSource;
    if (stated === null) {
      if (sent !== undefined) throw new PolicyProtocolError("the query carries opponent_sheet, but the worker stated no sheet source");
    } else if (sent === undefined) {
      throw new PolicyProtocolError("the worker stated a sheet source, but the query carries no opponent_sheet");
    } else if (!sheetSourceFits(sent, stated.feature_set_hash)) {
      throw new PolicyProtocolError("the query's opponent_sheet is of another source than the worker stated");
    }
  }

  /** End the session: close the worker's stdin and wait for it to exit (killing it after a second). */
  async close(): Promise<void> {
    const child = this.#child;
    if (child === undefined) return;
    this.#closing = true;
    this.peakRssBytes(); // the worker's high-water mark, before it goes
    const exited = new Promise<void>((resolve) => child.once("close", () => resolve()));
    child.stdin.end();
    const kill = setTimeout(() => child.kill("SIGKILL"), 1000);
    await exited;
    clearTimeout(kill);
  }

  /** The largest resident set any worker of this client has had so far (Linux; null where it cannot be read). Diagnostics only. */
  peakRssBytes(): number | null {
    this.#peakRss = largest([this.#peakRss, peakRssOf(this.#child?.pid)]);
    return this.#peakRss;
  }

  /**
   * Call before each game, with no game running on this client: restarts the
   * worker if a query was abandoned (it overran its budget) or the session
   * failed; otherwise does nothing. See the overrun rule above.
   */
  async beginGame(): Promise<void> {
    if (this.#child === undefined || this.#failure !== undefined || this.#outstanding.size > 0) {
      await this.restart();
    }
  }

  /** Close, then start again: between games only, never within one. */
  async restart(): Promise<void> {
    await this.close();
    await this.start();
  }

  #read(chunk: Buffer): void {
    const max = this.#options.max_line_bytes;
    this.#rest = Buffer.concat([this.#rest, chunk]);
    while (this.#child !== undefined && !this.#closing) {
      const end = this.#rest.indexOf(10);
      if (end < 0) {
        if (this.#rest.length > max) this.#fail(new PolicyReplyError(`a reply line is longer than ${max} bytes`));
        return;
      }
      const line = this.#rest.subarray(0, end);
      this.#rest = this.#rest.subarray(end + 1);
      if (line.length > max) {
        this.#fail(new PolicyReplyError(`a reply line is longer than ${max} bytes`));
        return;
      }
      this.#line(line);
    }
  }

  #line(bytes: Buffer): void {
    let value: unknown;
    try {
      const text = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
      value = JSON.parse(text);
      // JSON.parse keeps the last of two equal keys and reads 1.0 as 1; the
      // canonical form of what it kept differs from the line in both cases.
      if (jcs(value as Json) !== text) {
        this.#fail(new PolicyReplyError("a reply line is not in RFC 8785 (JCS) canonical form"));
        return;
      }
    } catch {
      this.#fail(new PolicyReplyError("a reply line is not UTF-8 JSON"));
      return;
    }
    if (this.#onReady !== undefined) {
      const ready = this.#onReady;
      this.#onReady = undefined;
      ready(value);
      return;
    }
    const id = (value as { query_id?: unknown } | null)?.query_id;
    const pending = typeof id === "number" ? this.#outstanding.get(id) : undefined;
    if (pending === undefined) {
      this.#fail(new PolicyReplyError("a reply names no outstanding query"));
      return;
    }
    this.#outstanding.delete(pending.query.query_id);
    try {
      const { kind } = pending.query.sampling;
      pending.resolve(kind === "evaluate" ? this.#evaluation(pending.query, value) : kind === "value" ? this.#valueReply(pending.query, value) : this.#answer(pending.query, value));
    } catch (error) {
      pending.reject(error as Error);
    }
  }

  /** The Recommendation of a reply, once it is of the query's request and among its candidates. */
  #answer(query: PolicyQuery, value: unknown): Recommendation {
    let reply;
    try {
      reply = readPolicyReply(value).reply;
    } catch (error) {
      throw new PolicyReplyError((error as Error).message);
    }
    if (reply.kind === "error") {
      throw refusalOf(reply);
    }
    const { recommendation } = reply;
    if (!answersRequest(recommendation, query.identity)) {
      throw new PolicyReplyError("the reply answers another request than the query's");
    }
    if (recommendation.source_policy_id !== query.policy_id) {
      throw new PolicyReplyError(`the reply names policy ${recommendation.source_policy_id}, not ${query.policy_id}`);
    }
    if (!query.candidates.some((candidate) => candidate.choice === recommendation.choice)) {
      throw new PolicyReplyError(`the reply's choice "${recommendation.choice}" is not among the candidates`);
    }
    return recommendation;
  }

  /** The Evaluation of a reply, once it is of the query's request and has one prior entry per candidate, in the query's order. */
  #evaluation(query: PolicyQuery, value: unknown): Evaluation {
    let reply;
    try {
      reply = readEvaluationReply(value).reply;
    } catch (error) {
      throw new PolicyReplyError((error as Error).message);
    }
    if (reply.kind === "error") {
      throw refusalOf(reply);
    }
    if (reply.kind !== "evaluation") throw new PolicyReplyError("the reply to an evaluate query is not an evaluation");
    const { evaluation } = reply;
    if (!answersRequest(evaluation, query.identity)) {
      throw new PolicyReplyError("the reply answers another request than the query's");
    }
    if (evaluation.prior_ppm.length !== query.candidates.length) {
      throw new PolicyReplyError(`the reply has ${evaluation.prior_ppm.length} prior entries for ${query.candidates.length} candidates`);
    }
    // The choice is asked for by a pick and by nothing else, and it is one of the query's candidates.
    const picked = (query.sampling as { pick?: unknown }).pick !== undefined;
    if (!picked && evaluation.choice !== undefined) throw new PolicyReplyError("the reply carries a choice, but the query asked no pick");
    if (picked) {
      if (evaluation.choice === undefined) throw new PolicyReplyError("the reply to a query with a pick has no choice");
      if (!query.candidates.some((candidate) => candidate.choice === evaluation.choice)) throw new PolicyReplyError(`the reply's choice "${evaluation.choice}" is not among the candidates`);
    }
    return evaluation;
  }

  /** The value of a reply to a `value` query, once it is of the query's request. */
  #valueReply(query: PolicyQuery, value: unknown): ValueEvaluation {
    let reply;
    try {
      reply = readEvaluationReply(value).reply;
    } catch (error) {
      throw new PolicyReplyError((error as Error).message);
    }
    if (reply.kind === "error") {
      throw refusalOf(reply);
    }
    if (reply.kind !== "value") throw new PolicyReplyError("the reply to a value query is not a value");
    if (!answersRequest(reply.value, query.identity)) {
      throw new PolicyReplyError("the reply answers another request than the query's");
    }
    return reply.value;
  }

  #closed(code: number | null, signal: NodeJS.Signals | null): void {
    const tail = this.#stderr.trim();
    const cause = OUT_OF_MEMORY.test(tail) || signal === "SIGKILL" ? "out_of_memory" : "crash";
    const summary = tail === "" ? "" : `; ${errorClass(tail)}`;
    const how = signal === null ? `exit code ${code}` : `signal ${signal}`;
    this.#child = undefined;
    if (this.#closing) {
      this.#fail(new PolicyWorkerError("crash", "the policy worker was closed"), false);
    } else {
      this.#fail(new PolicyWorkerError(cause, `the policy worker ended (${how}${summary})`), false);
    }
  }

  /** The session is over: nothing more is sent or accepted, and everything outstanding fails with `error`. */
  #fail(error: Error, kill = true): void {
    this.#failure ??= error;
    if (kill) this.#child?.kill("SIGKILL");
    this.#rejectReady?.(error);
    this.#onReady = undefined;
    const failed = [...this.#outstanding.values()];
    this.#outstanding.clear();
    for (const pending of failed) pending.reject(error);
    for (const resume of this.#waiting.splice(0)) resume();
  }
}
