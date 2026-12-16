// `served-weights.json`: which weights a generation was played with. Every generation directory carries one (both arms, native and
// Showdown-routed), so the records of generations played by different processes stay comparable: the file names the preview and battle
// checkpoints and the SHA-256 of the bytes each was read from. It holds strings only and is written canonically (RFC 8785), so the same
// checkpoints give the same bytes in any process.

import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { type Json, jcs } from "./canonical-json.ts";
import { GenerationError, writeDurable } from "./league-generation.ts";

/** The layout of the record. */
export const SERVED_WEIGHTS_FORMAT = "served-weights/1";
/** The file in a generation directory. */
export const SERVED_WEIGHTS_FILE = "served-weights.json";

export interface ServedWeights {
  format: typeof SERVED_WEIGHTS_FORMAT;
  preview: { id: string; weights_digest: string };
  battle: { id: string; weights_digest: string };
}

const CHECKPOINT_ID = /^[0-9a-f]{64}$/;

/** The SHA-256 of a checkpoint's bytes in the run's store; a checkpoint whose bytes hash to another id is refused. */
function weightsDigest(runDir: string, id: string): string {
  if (!CHECKPOINT_ID.test(id)) throw new GenerationError("a checkpoint id is 64 lowercase hex digits");
  let bytes: Buffer;
  try {
    bytes = readFileSync(join(runDir, "checkpoints", `${id}.safetensors`));
  } catch (error) {
    throw new GenerationError(`checkpoint ${id} cannot be read from the run directory: ${(error as NodeJS.ErrnoException).code ?? "error"}`);
  }
  const digest = createHash("sha256").update(bytes).digest("hex");
  if (digest !== id) throw new GenerationError(`checkpoint ${id}: its bytes hash to another id`);
  return digest;
}

/** The record for the pair a generation plays, read from the run directory's checkpoint store. */
export function servedWeights(runDir: string, preview: string, battle: string): ServedWeights {
  return {
    format: SERVED_WEIGHTS_FORMAT,
    preview: { id: preview, weights_digest: weightsDigest(runDir, preview) },
    battle: { id: battle, weights_digest: weightsDigest(runDir, battle) },
  };
}

/** Write the record into a generation directory (durably, canonical, one trailing newline). */
export function writeServedWeights(dir: string, record: ServedWeights): void {
  writeDurable(join(dir, SERVED_WEIGHTS_FILE), `${jcs(record as unknown as Json)}\n`);
}
