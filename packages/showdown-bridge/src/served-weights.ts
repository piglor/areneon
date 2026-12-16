// `served-weights.json`: which weights a generation was played with. Every generation directory carries one (both arms, native and
// Showdown-routed), so the records of generations played by different processes stay comparable. Per role (`preview`, `battle`) it
// names the checkpoint by its id, which is the SHA-256 of the checkpoint file's bytes: this module reads the file from the run's
// checkpoint store and refuses one whose bytes hash to another id, so the id proves the bytes. The record holds strings only and is
// written canonically (RFC 8785), so the same checkpoints give the same bytes in any process.
//
// `served_weights_digest` is an optional field of a role, absent when the generation is played with the service started for it (the
// play lifetime, the only one there is today). A service that outlives a generation (the run lifetime) states the digest of the parameters it reloaded
// there; a record without the field keeps every byte and hash it has.

import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { type Json, jcs } from "./canonical-json.ts";
import { GenerationError, writeDurable } from "./league-generation.ts";

/** The layout of the record. */
export const SERVED_WEIGHTS_FORMAT = "served-weights/1";
/** The file in a generation directory. */
export const SERVED_WEIGHTS_FILE = "served-weights.json";

/** One role's entry: the checkpoint id, and optionally the digest of the parameters a long-lived service served (see the header). */
export interface ServedRole {
  id: string;
  served_weights_digest?: string;
}

export interface ServedWeights {
  format: typeof SERVED_WEIGHTS_FORMAT;
  preview: ServedRole;
  battle: ServedRole;
}

const CHECKPOINT_ID = /^[0-9a-f]{64}$/;

/** Check that a checkpoint is in the run's store and that its bytes hash to its id; a missing, unreadable or mismatching one is refused. */
function checkCheckpoint(runDir: string, id: string): void {
  if (!CHECKPOINT_ID.test(id)) throw new GenerationError("a checkpoint id is 64 lowercase hex digits");
  let bytes: Buffer;
  try {
    bytes = readFileSync(join(runDir, "checkpoints", `${id}.safetensors`));
  } catch (error) {
    throw new GenerationError(`checkpoint ${id} cannot be read from the run directory: ${(error as NodeJS.ErrnoException).code ?? "error"}`);
  }
  if (createHash("sha256").update(bytes).digest("hex") !== id) throw new GenerationError(`checkpoint ${id}: its bytes hash to another id`);
}

/** The record for the pair a generation plays, read from the run directory's checkpoint store. */
export function servedWeights(runDir: string, preview: string, battle: string, digests?: { preview: string; battle: string }): ServedWeights {
  checkCheckpoint(runDir, preview);
  checkCheckpoint(runDir, battle);
  if (digests !== undefined && !(CHECKPOINT_ID.test(digests.preview) && CHECKPOINT_ID.test(digests.battle))) throw new GenerationError("a served weights digest is 64 lowercase hex digits");
  const role = (id: string, digest: string | undefined): ServedRole => (digest === undefined ? { id } : { id, served_weights_digest: digest });
  return { format: SERVED_WEIGHTS_FORMAT, preview: role(preview, digests?.preview), battle: role(battle, digests?.battle) };
}

/** Write the record into a generation directory (durably, canonical, one trailing newline). */
export function writeServedWeights(dir: string, record: ServedWeights): void {
  writeDurable(join(dir, SERVED_WEIGHTS_FILE), `${jcs(record as unknown as Json)}\n`);
}
