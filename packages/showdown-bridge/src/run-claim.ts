// The RunClaim (ADR-008): that one machine goes on with a public training run. The
// schema says all there is to check about one record; which claim holds is a question
// about the numbers in the bucket (`run-archive-claim.ts` of the team-dataset package).

import { ajvFor } from "@areneon/schema/ajv";
import runClaimSchema from "@areneon/schema/contracts/v1/run-claim.schema.json" with { type: "json" };
import type { RunClaim } from "@areneon/schema/types/v1/run-claim.ts";
import { type Json, jcs } from "./canonical-json.ts";

export type { RunClaim };

export class RunClaimError extends Error {
  override name = "RunClaimError";
}

const validClaim = ajvFor("contract").compile(runClaimSchema);

/** Read one RunClaim. Returns a copy. */
export function readRunClaim(value: unknown): RunClaim {
  if (!validClaim(value)) throw new RunClaimError(`invalid RunClaim: ${JSON.stringify(validClaim.errors)}`);
  return structuredClone(value) as unknown as RunClaim;
}

/** The bytes the claim is stored as: its JCS form. */
export const runClaimBytes = (claim: RunClaim): Uint8Array => new TextEncoder().encode(jcs(claim as unknown as Json));
