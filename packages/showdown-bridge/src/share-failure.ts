// The ShareFailure: a machine says that its share of a ShareOrder failed, and by which rule. It is final for its attempt. The schema says all there is to
// check. Reader messages quote no value.
import { ajvFor } from "@areneon/schema/ajv";
import shareFailureSchema from "@areneon/schema/contracts/v1/share-failure.schema.json" with { type: "json" };
import type { ShareFailure } from "@areneon/schema/types/v1/share-failure.ts";
import { type Json, jcs } from "./canonical-json.ts";

export type { ShareFailure };

export class ShareFailureError extends Error {
  override name = "ShareFailureError";
}

const validFailure = ajvFor("contract").compile(shareFailureSchema);

/** Read a ShareFailure. Returns a copy. */
export function readShareFailure(value: unknown): ShareFailure {
  if (!validFailure(value)) throw new ShareFailureError(`invalid ShareFailure: ${JSON.stringify(validFailure.errors)}`);
  return structuredClone(value) as unknown as ShareFailure;
}

/** The bytes the failure is stored as: its JCS form. */
export const shareFailureBytes = (failure: ShareFailure): Uint8Array => new TextEncoder().encode(jcs(failure as unknown as Json));
