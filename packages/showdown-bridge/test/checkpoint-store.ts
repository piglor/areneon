// A run directory's checkpoint store for tests: a checkpoint's id is the SHA-256 of its file's bytes.
import { createHash } from "node:crypto";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

/** Write a checkpoint file (the bytes are `label`) into `<runDir>/checkpoints` and return its id. */
export function writeCheckpoint(runDir: string, label: string): string {
  const bytes = Buffer.from(`checkpoint ${label}`);
  const id = createHash("sha256").update(bytes).digest("hex");
  mkdirSync(join(runDir, "checkpoints"), { recursive: true });
  writeFileSync(join(runDir, "checkpoints", `${id}.safetensors`), bytes);
  return id;
}
