// The closed-sheet opponent belief the learner trains against, as a reviewed record (`config/opponent-model/<format>/
// closed-sheet-belief.v1.<engine>.json`): it names, by hash, the generator-matched prior (the 70/30 role-set and uniform mix
// the training opponents are drawn from), the role-sets prior filled from it and the generator config the prior was derived
// from. The scripted `damage-aware` baseline names its own prior in its own record and is not touched by this one.
// Consumers resolve every file from the record by hash (`closedSheetFiles`), and a hash no committed file has is refused.

import { createHash } from "node:crypto";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { type Json, jcs } from "./canonical-json.ts";

export class ClosedSheetPriorError extends Error {
  override name = "ClosedSheetPriorError";
}

export interface ClosedSheetBelief {
  readonly schema_version: 1;
  readonly format_id: string;
  readonly prior_hash: string;
  readonly role_sets_prior_hash: string;
  readonly generator_config_hash: string;
}

const HEX64 = /^[0-9a-f]{64}$/;
const KEYS = ["format_id", "generator_config_hash", "prior_hash", "role_sets_prior_hash", "schema_version"];

/** Read the record against the format it is read for: closed fields, hashes in lower-case hexadecimal. */
export function readClosedSheetBelief(value: unknown, formatId: string): ClosedSheetBelief {
  if (typeof value !== "object" || value === null || Array.isArray(value)) throw new ClosedSheetPriorError("the closed-sheet belief record is an object");
  const o = value as Record<string, unknown>;
  if (Object.keys(o).sort().join() !== KEYS.join()) throw new ClosedSheetPriorError("the closed-sheet belief record has exactly its own fields");
  if (o.schema_version !== 1) throw new ClosedSheetPriorError("the closed-sheet belief record is schema version 1");
  if (o.format_id !== formatId) throw new ClosedSheetPriorError("the closed-sheet belief record is for another format");
  for (const key of ["prior_hash", "role_sets_prior_hash", "generator_config_hash"]) {
    if (typeof o[key] !== "string" || !HEX64.test(o[key])) throw new ClosedSheetPriorError(`${key} is a SHA-256 in lower-case hexadecimal`);
  }
  return o as unknown as ClosedSheetBelief;
}

const hashOf = (value: unknown): string => createHash("sha256").update(jcs(value as Json), "utf8").digest("hex");

const readJson = (path: string): unknown => {
  try {
    return JSON.parse(readFileSync(path, "utf8")) as unknown;
  } catch {
    throw new ClosedSheetPriorError("a committed file the closed-sheet belief reads is not valid JSON");
  }
};

// The hash of a file, kept while the file is the same (path, size and modification time): the priors are megabytes each.
const hashes = new Map<string, string>();
const fileHash = (path: string): string => {
  const { size, mtimeMs } = statSync(path);
  const key = `${path}\0${size}\0${mtimeMs}`;
  let hash = hashes.get(key);
  if (hash === undefined) {
    hash = hashOf(readJson(path));
    hashes.set(key, hash);
  }
  return hash;
};

/** The `.json` file of `dir` that starts with `prefix` and whose JCS SHA-256 is `hash`. Fails closed when there is none. */
export function fileNamedByHash(dir: string, prefix: string, hash: string): string {
  for (const name of readdirSync(dir).filter((n) => n.startsWith(prefix) && n.endsWith(".json")).sort()) {
    if (fileHash(join(dir, name)) === hash) return join(dir, name);
  }
  throw new ClosedSheetPriorError("no committed file has the hash the closed-sheet belief record names");
}

export interface ClosedSheetFiles {
  readonly generator_prior_file: string;
  readonly role_sets_prior_file: string;
  readonly generator_file: string;
}

const modelDirOf = (repoRoot: string, formatId: string): string => join(repoRoot, "config", "opponent-model", formatId);

/** The record `config/opponent-model/<format>/closed-sheet-belief.v1.*.json` of `repoRoot` (`modelDir` overrides the directory). */
export function loadClosedSheetBelief(repoRoot: string, formatId: string, modelDir: string = modelDirOf(repoRoot, formatId)): ClosedSheetBelief {
  const records = readdirSync(modelDir).filter((n) => n.startsWith("closed-sheet-belief.v1.") && n.endsWith(".json"));
  if (records.length !== 1) throw new ClosedSheetPriorError("exactly one closed-sheet belief record is committed per format");
  return readClosedSheetBelief(readJson(join(modelDir, records[0] as string)), formatId);
}

/** The three files the record names. */
export function closedSheetFiles(repoRoot: string, formatId: string, modelDir: string = modelDirOf(repoRoot, formatId)): ClosedSheetFiles {
  const record = loadClosedSheetBelief(repoRoot, formatId, modelDir);
  return {
    generator_prior_file: fileNamedByHash(modelDir, "generator-matched.", record.prior_hash),
    role_sets_prior_file: fileNamedByHash(modelDir, "role-sets.", record.role_sets_prior_hash),
    generator_file: fileNamedByHash(join(repoRoot, "config", "teams", formatId), "generator.", record.generator_config_hash),
  };
}

const REPO_ROOT = fileURLToPath(new URL("../../..", import.meta.url));

/** This checkout's closed-sheet belief record of a format. */
export const activeClosedSheetBelief = (formatId: string): ClosedSheetBelief => loadClosedSheetBelief(REPO_ROOT, formatId);
