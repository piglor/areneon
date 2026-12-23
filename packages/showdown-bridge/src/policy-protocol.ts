// The policy worker's wire protocol (ADR-010 §2, ADR-008 §3): the contracts it
// speaks, their validators, the reader rules the profile cannot say, and the
// framing. One JCS JSON object per line, UTF-8, `\n`-terminated. The worker
// (`ml/areneon_ml/worker`) implements the same rules in Python.

import { createHash } from "node:crypto";
import { ajvFor } from "@areneon/schema/ajv";
import battleSchema from "@areneon/schema/contracts/v1/battle-observation.schema.json" with { type: "json" };
import evaluationReplySchema from "@areneon/schema/contracts/v1/evaluation-reply.schema.json" with { type: "json" };
import handshakeSchema from "@areneon/schema/contracts/v1/policy-handshake.schema.json" with { type: "json" };
import querySchema from "@areneon/schema/contracts/v1/policy-query.schema.json" with { type: "json" };
import replySchema from "@areneon/schema/contracts/v1/policy-reply.schema.json" with { type: "json" };
import previewSchema from "@areneon/schema/contracts/v1/preview-observation.schema.json" with { type: "json" };
import recommendationSchema from "@areneon/schema/contracts/v1/recommendation.schema.json" with { type: "json" };
import type { ContractVersion, PolicyHandshake } from "@areneon/schema/types/v1/policy-handshake.ts";
import type { EvaluationReply } from "@areneon/schema/types/v1/evaluation-reply.ts";
import type { PolicyQuery } from "@areneon/schema/types/v1/policy-query.ts";
import type { PolicyReply } from "@areneon/schema/types/v1/policy-reply.ts";
import { type Json, jcs } from "./canonical-json.ts";
import { featureRowsProblem } from "./feature-rows.ts";
import { opponentSheetProblem } from "./opponent-sheet.ts";

export type { EvaluationReply, PolicyHandshake, PolicyQuery, PolicyReply };

/** A query as the actor builds it; the client assigns the `query_id`. */
export type PolicyQueryInput = Omit<PolicyQuery, "query_id">;

/** A query whose `sampling` is `evaluate` (ADR-026 section 5): answered by an `EvaluationReply`, never a recommendation. With a `pick` the reply also carries the choice a `sample` query with that draw would take, from the same forward pass. */
export type EvaluateQueryInput = PolicyQueryInput & { sampling: { kind: "evaluate" } };

/** The policy's prior and value for one request, in integer ppm (the rounding rule is the contract's). */
export type Evaluation = Extract<EvaluationReply["reply"], { kind: "evaluation" }>["evaluation"];

/**
 * A query whose `sampling` is `value` (ADR-026 erratum E2 decision 7): no candidates, no `candidate_features`, no `opponent_sheet`;
 * answered by an `EvaluationReply` holding the policy's value of the state alone.
 */
export type ValueQueryInput = Omit<PolicyQueryInput, "candidates" | "candidate_features" | "opponent_sheet"> & { candidates: []; sampling: { kind: "value" } };

/** The policy's value for one request, in integer ppm (the same rounding as `Evaluation.value_ppm`). */
export type ValueEvaluation = Extract<EvaluationReply["reply"], { kind: "value" }>["value"];

/** The message does not match its contract, or breaks one of its reader rules. */
export class PolicyProtocolError extends Error {
  override name = "PolicyProtocolError";
}

/** The worker's encoder has no place for what the game has shown (`max_moves`, `max_team`): an unusual game, which a generation may leave out within its cap. */
export class EncoderCapacityError extends PolicyProtocolError {
  override name = "EncoderCapacityError";
}

const contract = ajvFor("contract");
const validQuery = contract.compile(querySchema);
const validReply = contract.compile(replySchema);
const validEvaluationReply = contract.compile(evaluationReplySchema);
const validHandshake = contract.compile(handshakeSchema);

// The contracts both sides must agree on (the handshake schema's name enum).
const SCHEMAS = [battleSchema, querySchema, replySchema, previewSchema, recommendationSchema];

/**
 * The contracts this side speaks, sorted by name: each with its
 * `schema_version` and the SHA-256 of its schema file's JCS bytes.
 */
export function contractVersions(): ContractVersion[] {
  return SCHEMAS.map((schema) => ({
    name: schema.title as ContractVersion["name"],
    schema_version: (schema.properties.schema_version as { const: number }).const,
    schema_sha256: createHash("sha256").update(jcs(schema as unknown as Json)).digest("hex"),
  })).sort((a, b) => (a.name < b.name ? -1 : 1));
}

const describe = (errors: unknown): string => JSON.stringify(errors);

/** `value` as a PolicyQuery, or a `PolicyProtocolError`: the schema, then the reader rules. */
export function readPolicyQuery(value: unknown): PolicyQuery {
  if (!validQuery(value)) throw new PolicyProtocolError(`not a PolicyQuery: ${describe(validQuery.errors)}`);
  const query = value as unknown as PolicyQuery;
  if (jcs(query.identity as unknown as Json) !== jcs(query.observation.identity as unknown as Json)) {
    throw new PolicyProtocolError("the query's identity differs from its observation's identity");
  }
  if (query.sampling.kind === "value") {
    if (query.candidates.length > 0) throw new PolicyProtocolError("a value query carries no candidates");
    if (query.candidate_features !== undefined || query.opponent_sheet !== undefined) {
      throw new PolicyProtocolError("a value query carries no candidate_features and no opponent_sheet");
    }
    return query;
  }
  if (query.candidates.length === 0) throw new PolicyProtocolError("only a value query may have no candidates");
  const seen = new Set<string>();
  for (const { choice } of query.candidates) {
    if (seen.has(choice)) throw new PolicyProtocolError(`the candidate "${choice}" is listed twice`);
    seen.add(choice);
  }
  const drawn = query.sampling.kind === "sample" ? query.sampling : query.sampling.kind === "evaluate" ? query.sampling.pick : undefined;
  if (drawn?.temperature_ppm === FULL_TEMPERATURE_PPM) {
    throw new PolicyProtocolError("temperature_ppm 1000000 is the default and must be omitted");
  }
  if (query.candidate_features !== undefined) {
    const problem = featureRowsProblem(query.candidate_features);
    if (problem !== null) throw new PolicyProtocolError(problem);
  }
  if (query.opponent_sheet !== undefined) {
    const problem = opponentSheetProblem(query.opponent_sheet);
    if (problem !== null) throw new PolicyProtocolError(`opponent_sheet: ${problem}`);
  }
  return query;
}

/** Temperature 1 in millionths: the default, which a query never writes (ADR-023 §1). */
export const FULL_TEMPERATURE_PPM = 1_000_000;

/** How the worker batches the forward pass of a training self-play client (ADR-028 section 2 F2, `generation.inference`); absent is batch 1. */
export interface InferenceSettings {
  kind: "batched";
  max_batch: number;
  /** `cuda`: the batched forward pass runs on the GPU (ADR-030 step 4, #1458); absent is the CPU. */
  device?: "cuda";
}

/**
 * The wire and preimage form of an inference setting: `{kind, max_batch}`, plus `device` only for the GPU, so the CPU batching of
 * #1195 keeps its bytes and ids. Throws `PolicyProtocolError` for a setting it cannot encode.
 */
export function inferenceWire(inference: InferenceSettings): { kind: "batched"; max_batch: number; device?: "cuda" } {
  if (inference.kind !== "batched" || !Number.isInteger(inference.max_batch) || inference.max_batch < 2) throw new PolicyProtocolError("inference is {kind: batched, max_batch: an integer of at least 2}");
  if (inference.device !== undefined && inference.device !== "cuda") throw new PolicyProtocolError("inference device is cuda, or absent for the CPU");
  return { kind: inference.kind, max_batch: inference.max_batch, ...(inference.device === undefined ? {} : { device: inference.device }) };
}

/**
 * The `native-wave` inference member of a policy id (ADR-032 section 4): the native training loop's batched GPU forward pass.
 * It is a preimage member only: the stdio worker handshake never carries it (`inferenceWire` refuses it).
 */
export interface NativeWaveInference {
  kind: "native-wave";
  device: "cuda";
  precision: "fp32";
  tf32: false;
  /** Strictly ascending by `max_candidates`. */
  buckets: { max_candidates: number; rows: number }[];
  native_observation: { commit: string; corpus_sha256: string };
}

/** The checked wire (preimage) form of a `native-wave` setting, or a `PolicyProtocolError`. */
export function nativeWaveWire(inference: NativeWaveInference): Json {
  const bad = (what: string): never => {
    throw new PolicyProtocolError(`native-wave inference: ${what}`);
  };
  const { kind, device, precision, tf32, buckets, native_observation } = inference as unknown as Record<string, unknown>;
  if (Object.keys(inference).length !== 6) bad("an unknown setting");
  if (kind !== "native-wave" || device !== "cuda" || precision !== "fp32" || tf32 !== false) bad("cuda, fp32, tf32 false");
  if (!Array.isArray(buckets) || buckets.length === 0) bad("at least one bucket");
  let last = 0;
  const wire: Json[] = [];
  for (const bucket of buckets as Record<string, unknown>[]) {
    const { max_candidates, rows } = bucket;
    if (Object.keys(bucket).length !== 2 || !Number.isSafeInteger(max_candidates) || !Number.isSafeInteger(rows) || (max_candidates as number) < 1 || (rows as number) < 1 || (max_candidates as number) <= last) {
      bad("positive sizes, strictly ascending by max_candidates");
    }
    last = max_candidates as number;
    wire.push({ max_candidates: max_candidates as number, rows: rows as number });
  }
  const observation = native_observation as Record<string, unknown>;
  if (typeof observation !== "object" || observation === null || Object.keys(observation).length !== 2 || !/^[0-9a-f]{40}$/.test(String(observation.commit)) || !/^[0-9a-f]{64}$/.test(String(observation.corpus_sha256))) {
    bad("native_observation is a 40-hex commit and a 64-hex corpus_sha256");
  }
  return { kind, device, precision, tf32, buckets: wire, native_observation: { commit: observation.commit as string, corpus_sha256: observation.corpus_sha256 as string } } as Json;
}

/** How a sampled policy is played beyond temperature 1 (ADR-023 §1); both parts optional. */
export interface PlaySettings {
  /** 1 to 999,999; absent is temperature 1. */
  temperature_ppm?: number;
  truncation?: { kind: "threshold"; min_ppm: number };
}

/**
 * The `policy:` id of a frozen pair played in `mode` (ADR-010 §2): SHA-256 of
 * `JCS({preview, battle, mode, temperature, precision})`. Play settings enter the preimage only
 * when set (`temperature_ppm` replaces `temperature`; `truncation` is added), so every earlier id
 * is unchanged. A pair that reads a candidate feature set (ADR-022 section 6) adds `features: <feature_set_hash>`;
 * `features` is absent for every other pair, whose id is unchanged. A pair played with decision-time search
 * (ADR-026 section 5) adds `search: <search identity hash>` (`searchIdentityHash`), with the play settings of its
 * underlying mode as above; `search` is absent for every other policy, whose id is unchanged. A pair whose Team Preview is chosen
 * by the solver (ADR-029 section 4) adds `preview_solve: <solver identity hash>` (`previewSolveIdentityHash`), independently of
 * `search` (a pair with the solver, with search, or with both are three different policies); it is absent for every other
 * policy, whose id is unchanged. A pair whose self-play forward pass is batched (ADR-028 section 2 F2) adds
 * `inference: {kind, max_batch}` (and `device: "cuda"` when the GPU answers it, ADR-030 step 4), absent for every other policy; the native training loop's `native-wave` member (ADR-032 section 4) is `NativeWaveInference`. The Python
 * `areneon_ml.loop.records.policy_id` computes the same value.
 */
export function policyId(pair: { preview: string; battle: string }, mode: "sample" | "argmax", play: PlaySettings = {}, features?: string, search?: string, previewSolve?: string, inference?: InferenceSettings | NativeWaveInference): string {
  const body: Record<string, Json> = { preview: pair.preview, battle: pair.battle, mode, temperature: 1, precision: "float32" };
  if (inference !== undefined) body.inference = inference.kind === "native-wave" ? nativeWaveWire(inference) : inferenceWire(inference);
  if (previewSolve !== undefined) {
    if (!/^[0-9a-f]{64}$/.test(previewSolve)) throw new PolicyProtocolError("preview_solve is a Team Preview solver identity hash: 64 lowercase hex digits");
    body.preview_solve = previewSolve;
  }
  if (search !== undefined) {
    if (!/^[0-9a-f]{64}$/.test(search)) throw new PolicyProtocolError("search is a search identity hash: 64 lowercase hex digits");
    body.search = search;
  }
  if (features !== undefined) {
    if (!/^[0-9a-f]{64}$/.test(features)) throw new PolicyProtocolError("features is a feature_set_hash: 64 lowercase hex digits");
    body.features = features;
  }
  if (play.temperature_ppm !== undefined || play.truncation !== undefined) {
    if (mode !== "sample") throw new PolicyProtocolError("a temperature or a truncation applies to sample mode only");
    if (play.temperature_ppm !== undefined) {
      if (!Number.isInteger(play.temperature_ppm) || play.temperature_ppm < 1 || play.temperature_ppm >= FULL_TEMPERATURE_PPM) {
        throw new PolicyProtocolError("temperature_ppm must be 1 to 999999; the default is omitted");
      }
      delete body.temperature;
      body.temperature_ppm = play.temperature_ppm;
    }
    if (play.truncation !== undefined) {
      const { kind, min_ppm } = play.truncation;
      if (kind !== "threshold" || !Number.isInteger(min_ppm) || min_ppm < 1 || min_ppm > 999_999) {
        throw new PolicyProtocolError("an unknown truncation, or min_ppm outside 1 to 999999");
      }
      body.truncation = { kind, min_ppm };
    }
  }
  return `policy:${createHash("sha256").update(jcs(body)).digest("hex")}`;
}

/** `value` as a PolicyReply, or a `PolicyProtocolError`. */
export function readPolicyReply(value: unknown): PolicyReply {
  if (!validReply(value)) throw new PolicyProtocolError(`not a PolicyReply: ${describe(validReply.errors)}`);
  return value as unknown as PolicyReply;
}

/** `value` as an EvaluationReply (the worker's answer to an `evaluate` or a `value` query), or a `PolicyProtocolError`. */
export function readEvaluationReply(value: unknown): EvaluationReply {
  if (!validEvaluationReply(value)) throw new PolicyProtocolError(`not an EvaluationReply: ${describe(validEvaluationReply.errors)}`);
  return value as unknown as EvaluationReply;
}

/** `value` as a PolicyHandshake message, or a `PolicyProtocolError`. */
export function readHandshake(value: unknown): PolicyHandshake {
  if (!validHandshake(value)) throw new PolicyProtocolError(`not a PolicyHandshake: ${describe(validHandshake.errors)}`);
  const handshake = value as unknown as PolicyHandshake;
  const { message } = handshake;
  const names = message.contracts.map((c) => c.name);
  if (names.some((name, i) => i > 0 && (names[i - 1] as string) >= name)) {
    throw new PolicyProtocolError("the handshake's contracts must be sorted by name, each once");
  }
  if (message.kind === "ready") {
    const roles = message.checkpoints.map((c) => c.role);
    if (roles.some((role, i) => i > 0 && (roles[i - 1] as string) >= role)) {
      throw new PolicyProtocolError("the handshake's checkpoints must be sorted by role, each once");
    }
  }
  return handshake;
}

/**
 * One frame: the JCS bytes of `value` and `\n`. Refused if the line (without
 * its newline) is longer than `maxLineBytes`, the limit both sides apply.
 */
export function encodeFrame(value: unknown, maxLineBytes: number): Buffer {
  const line = Buffer.from(jcs(value as Json), "utf8");
  if (line.length > maxLineBytes) {
    throw new PolicyProtocolError(`a frame of ${line.length} bytes exceeds the maximum line length ${maxLineBytes}`);
  }
  return Buffer.concat([line, Buffer.from("\n")]);
}
