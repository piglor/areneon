// A decoded request shared by the readers that only look (#1686). It lives beside `request.ts`, not in it: the differential harness hashes
// the closure of the probe and the builders, which does not reach this file, so reading a request once does not move that identity.
import type { Json } from "./canonical-json.ts";
import { type DecodedRequest, decodeRequest } from "./request.ts";

/**
 * The recent bodies and their decodings. A game's request line is decoded at every stage its record passes through (the record check,
 * the Episode read-back, each decision's observation, the training example, the tensor audit); `decodeRequestShared` validates,
 * canonicalises and hashes a body once and hands every reader the same result, which is frozen (the whole of it, `request` included) so
 * that no reader can change what another sees. `decodeRequest` stays the caller's own copy. Oldest-first eviction; a refused body is
 * never kept.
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
