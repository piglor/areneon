import { ajvFor } from "@areneon/schema/ajv";
import engineRequestSchema from "@areneon/schema/contracts/v1/engine-request.schema.json" with { type: "json" };
import type { Json } from "./canonical-json.ts";
import { nodeSha256Hex } from "./request-identity.ts";
import { requestIdentityBytes } from "./request-bytes.ts";

export type JsonObject = { [key: string]: Json };

/** The decision a `|request|` asks for. `wait` asks for nothing. */
export type RequestPhase = "preview" | "move" | "forceSwitch" | "wait";

export interface DecodedRequest {
  phase: RequestPhase;
  player: string;
  /** Present only on the Showdown server path (ADR-008 §4). */
  rqid?: number;
  request_hash: string;
  /** Preview only: Pokémon brought and how many must be chosen. */
  preview?: { teamSize: number; maxChosenTeamSize: number };
  request: JsonObject;
}

/** A request validated and decoded, not yet hashed (`decodeRequest` adds `request_hash`). */
export type ParsedRequest = Omit<DecodedRequest, "request_hash"> & {
  /** The bytes `request_hash` is the SHA-256 of (`requestIdentityBytes`). */
  identity_bytes: Uint8Array;
};

export class RequestDecodeError extends Error {
  override name = "RequestDecodeError";
}

// The engine's own wire shape, closed (ADR-008 §1b): a key the pinned engine
// does not send, or one no supported format uses, fails here, before hashing.
const validEngineRequest = ajvFor("engine-mirror").compile(engineRequestSchema);

// One marker per engine request variant (`sim/side.ts` ChoiceRequest). The
// schema is one closed object, so it cannot refuse two markers at once.
const PHASE_MARKERS: readonly [RequestPhase, (request: JsonObject) => boolean][] = [
  ["preview", (r) => r.teamPreview === true],
  ["wait", (r) => r.wait === true],
  ["forceSwitch", (r) => Array.isArray(r.forceSwitch)],
  ["move", (r) => Array.isArray(r.active)],
];

function phaseOf(request: JsonObject): RequestPhase {
  const phases = PHASE_MARKERS.filter(([, marks]) => marks(request)).map(([phase]) => phase);
  if (phases.length === 0) throw new RequestDecodeError("request has no recognisable phase");
  if (phases.length > 1) throw new RequestDecodeError(`request marks more than one phase: ${phases.join(", ")}`);
  return phases[0] as RequestPhase;
}

/**
 * Parse the JSON body of one `|request|` line. Pure: it validates the body
 * against the engine-mirror `EngineRequest` schema (ADR-008 §4), decodes the
 * phase and returns the bytes a request identity hashes, and it hashes
 * nothing, so it runs wherever a `Sha256` port does.
 */
export function parseRequest(body: string): ParsedRequest {
  const parsed = JSON.parse(body) as Json;
  if (!validEngineRequest(parsed)) {
    const why = (validEngineRequest.errors ?? [])
      .map((e) => {
        const key = (e.params as { additionalProperty?: string }).additionalProperty;
        return `${e.instancePath || "/"} ${e.message}${key === undefined ? "" : ` (${key})`}`;
      })
      .join("; ");
    throw new RequestDecodeError(`request does not match the engine's request shape: ${why}`);
  }
  const request = parsed as JsonObject;
  const side = request.side as { id: string; pokemon: Json[] };
  const result: ParsedRequest = {
    phase: phaseOf(request),
    player: side.id,
    identity_bytes: requestIdentityBytes(request),
    request,
  };
  if (typeof request.rqid === "number") result.rqid = request.rqid;
  if (result.phase === "preview") {
    const max = request.maxChosenTeamSize;
    if (typeof max !== "number") {
      throw new RequestDecodeError("preview request has no maxChosenTeamSize");
    }
    result.preview = { teamSize: side.pokemon.length, maxChosenTeamSize: max };
  }
  return result;
}

/** `parseRequest`, then `request_hash` on Node (the A1 and A2 Node path). */
export function decodeRequest(body: string): DecodedRequest {
  const { identity_bytes, ...parsed } = parseRequest(body);
  return { ...parsed, request_hash: nodeSha256Hex(identity_bytes) };
}

/**
 * The recent bodies and their decodings, for readers that only look. A game's request line is decoded at every stage its record
 * passes through (the record check, the Episode read-back, each decision's observation, the training example, the tensor audit);
 * `decodeRequestShared` validates, canonicalises and hashes a body once and hands every reader the same result, which is frozen
 * (the whole of it, `request` included) so that no reader can change what another sees. `decodeRequest` stays the caller's own copy.
 * Oldest-first eviction; a refused body is never kept.
 */
export const REQUEST_MEMO_LIMIT = 1024;
const SHARED = new Map<string, DecodedRequest>();

function deepFreeze(value: Json): void {
  if (value === null || typeof value !== "object" || Object.isFrozen(value)) return;
  for (const item of Object.values(value)) deepFreeze(item);
  Object.freeze(value);
}

export function decodeRequestShared(body: string): Readonly<DecodedRequest> {
  const known = SHARED.get(body);
  if (known !== undefined) return known;
  const decoded = decodeRequest(body);
  deepFreeze(decoded.request);
  if (decoded.preview !== undefined) Object.freeze(decoded.preview);
  Object.freeze(decoded);
  SHARED.set(body, decoded);
  if (SHARED.size > REQUEST_MEMO_LIMIT) SHARED.delete(SHARED.keys().next().value as string);
  return decoded;
}
