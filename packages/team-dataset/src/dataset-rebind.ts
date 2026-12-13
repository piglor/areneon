// The dataset rebind (Redmine #1636, ADR-003): a dataset generated under one Showdown pin that the next pin
// is shown to read identically. config/identity/dataset-rebind-*.json is a hashed, reviewed record naming the
// dataset (its dataset hash), the version manifest it was generated under and the pin's manifest it is read
// under now, the counts the verifier measured per split and the digest of that re-validation. `readDataset`
// accepts a manifest whose Showdown commit is not the pin's only through such a record that carries the
// owner's approval, binds exactly this content, and names this dataset and both manifests. The record never
// relaxes anything else: every team is still read and validated by the pinned engine.
//
// The approval is {journal, record_sha256}: the Redmine journal of the owner's decision and the SHA-256 of the
// RFC 8785 JCS bytes of the record with its approval removed. Any edit of the record voids it.

import { createHash } from "node:crypto";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import type { DatasetRebind } from "@areneon/schema/types/v1/dataset-rebind.ts";
import { jcs, type TeamVocabulary, teamVocabularyHash, type VersionManifest } from "@areneon/showdown-bridge";

export class DatasetRebindError extends Error {
  override name = "DatasetRebindError";
}

const bad = (message: string): never => {
  throw new DatasetRebindError(message);
};

/** Where the records live: config/identity of this repository. */
export const REBIND_DIR = fileURLToPath(new URL("../../../config/identity", import.meta.url));
export const REBIND_FILE = /^dataset-rebind-[0-9a-f]{12}-[0-9a-f]{8}-[0-9a-f]{8}\.json$/;

export const REBIND_SPLITS = ["dev", "validation", "training"] as const;
export type RebindSplit = SplitCounts["split"];

/** The record, as the contract (packages/schema/contracts/v1/dataset-rebind.schema.json) generates it. */
export type { DatasetRebind };
export type SplitCounts = DatasetRebind["verification"]["splits"][number];
export type DeclaredDifference = DatasetRebind["verification"]["differences"][number];

/** The SHA-256 of a record's JCS bytes with its approval removed: what the approval binds. */
export function rebindSha256(record: object): string {
  const { approval: _approval, ...content } = record as Record<string, unknown>;
  return createHash("sha256").update(jcs(content as never), "utf8").digest("hex");
}

/** The vocabulary fields that name the engine: the only ones that may differ between two pins' vocabularies. */
export const ENGINE_BOUND_FIELDS = ["engine_data_hash", "showdown_commit"] as const;
export type VocabularyBinding = DatasetRebind["vocabulary"];

/** SHA-256 of the vocabulary's JCS bytes without its engine-bound fields: what two pins' vocabularies share. */
export function vocabularyUnchangedHash(vocabulary: TeamVocabulary): string {
  const { engine_data_hash: _e, showdown_commit: _c, ...rest } = vocabulary;
  return createHash("sha256").update(jcs(rest as never), "utf8").digest("hex");
}

/** Whether `binding` names a manifest's vocabulary hash (`old`) and the vocabulary the reader was given (`given`). */
export const bindsVocabulary = (binding: VocabularyBinding, old: string, given: TeamVocabulary): boolean =>
  binding.old_hash === old && binding.new_hash === teamVocabularyHash(given) && binding.unchanged_hash === vocabularyUnchangedHash(given) && binding.new_engine_data_hash === given.engine_data_hash;

const HEX = /^[0-9a-f]{64}$/;
const isObject = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
const isCount = (v: unknown): v is number => Number.isSafeInteger(v) && (v as number) >= 0;

function manifestOf(value: unknown, what: string): VersionManifest {
  if (!isObject(value)) return bad(`${what} is not an object`);
  const keys = ["format_id", "format_rules_hash", "regulation", "ruleset_hash", "showdown_commit"];
  if (Object.keys(value).sort().join() !== keys.join()) bad(`${what} does not have exactly the version manifest's fields`);
  if (!keys.every((k) => typeof value[k] === "string")) bad(`${what} holds a non-string field`);
  return value as unknown as VersionManifest;
}

/** The structure of a record, fail closed: closed objects, integers and strings only. The approval is read apart. */
export function readDatasetRebind(value: unknown): DatasetRebind {
  if (!isObject(value)) return bad("the rebind record is not an object");
  const allowed = ["schema_version", "format_id", "dataset_id", "dataset_hash", "old_version_manifest", "new_version_manifest", "vocabulary", "verification", "approval"];
  for (const key of Object.keys(value)) if (!allowed.includes(key)) bad(`the rebind record has an unknown field ${key}`);
  if (value.schema_version !== 1) bad("the rebind record is not schema version 1");
  if (typeof value.format_id !== "string" || typeof value.dataset_id !== "string") bad("the rebind record names no format or dataset");
  if (typeof value.dataset_hash !== "string" || !HEX.test(value.dataset_hash)) bad("the rebind record's dataset_hash is not a SHA-256");
  manifestOf(value.old_version_manifest, "old_version_manifest");
  manifestOf(value.new_version_manifest, "new_version_manifest");
  const b = value.vocabulary;
  const names = ["old_hash", "new_hash", "old_engine_data_hash", "new_engine_data_hash", "differing_fields", "unchanged_hash"];
  if (!isObject(b) || Object.keys(b).sort().join() !== [...names].sort().join()) bad("the rebind record's vocabulary binding is malformed");
  const binding = b as Record<string, unknown>;
  for (const key of names.filter((k) => k !== "differing_fields")) if (typeof binding[key] !== "string" || !HEX.test(binding[key] as string)) bad(`the vocabulary binding's ${key} is not a SHA-256`);
  const fields = binding.differing_fields;
  if (!Array.isArray(fields) || fields.length < 1 || fields.length > 2 || fields.join() !== [...new Set(fields)].sort().join() || !fields.every((f) => (ENGINE_BOUND_FIELDS as readonly unknown[]).includes(f))) {
    bad("the vocabulary binding's differing_fields are not engine-bound fields");
  }
  const v = value.verification;
  if (!isObject(v) || !Array.isArray(v.splits) || !Array.isArray(v.differences) || !isObject(v.negative_control) || typeof v.digest !== "string" || !HEX.test(v.digest)) {
    return bad("the rebind record's verification is malformed");
  }
  for (const s of v.splits) {
    const split = s as Partial<Record<keyof SplitCounts, unknown>>;
    if (!isObject(s) || !(REBIND_SPLITS as readonly unknown[]).includes(split.split)) bad("a verified split is malformed");
    for (const key of ["teams", "round_trip", "valid", "team_hash", "canonical_team_hash", "labels", "record_set", "differing"] as const) if (!isCount(split[key])) bad(`a verified split's ${key} is not a count`);
  }
  for (const d of v.differences) if (!isObject(d) || !isCount(d.index) || !Array.isArray(d.fields)) bad("a declared difference is malformed");
  if (value.approval !== undefined) {
    const a = value.approval;
    if (!isObject(a) || !Number.isSafeInteger(a.journal) || (a.journal as number) < 1 || typeof a.record_sha256 !== "string" || !HEX.test(a.record_sha256)) bad("the approval is malformed");
  }
  return value as unknown as DatasetRebind;
}

/** What the record claims must itself be complete: each split once, every check holding for every team, the control fully caught. */
function claimsComplete(record: DatasetRebind): boolean {
  const names = record.verification.splits.map((x) => x.split);
  if (new Set(names).size !== names.length || !names.includes("dev") || !names.includes("validation")) return false;
  const full = record.verification.splits.every((x) => [x.round_trip, x.valid, x.team_hash, x.canonical_team_hash, x.labels].every((n) => n === x.teams));
  const control = record.verification.negative_control;
  return full && control.tampered_caught === control.tampered && control.illegal_caught === control.illegal;
}

/** The verified differing teams of a record: every difference the verifier found must be declared. */
const declaredDifferences = (record: DatasetRebind): boolean => record.verification.splits.reduce((n, s) => n + s.differing, 0) === record.verification.differences.length;

/**
 * The approved records in `dir` that bind a dataset generated under `old` to the pin's manifest `current`, or why none does.
 * A record is approved when it is well formed, its content hashes to the approval's `record_sha256` (a tampered record does
 * not), and it counts its differences honestly. Records that name other manifests are not candidates.
 */
export function approvedRebinds(dir: string, old: VersionManifest, current: VersionManifest): { records: DatasetRebind[]; reasons: string[] } {
  const records: DatasetRebind[] = [];
  const reasons: string[] = [];
  let names: string[];
  try {
    names = readdirSync(dir).filter((n) => REBIND_FILE.test(n)).sort();
  } catch {
    return { records, reasons: ["no rebind records"] };
  }
  for (const name of names) {
    try {
      const record = readDatasetRebind(JSON.parse(readFileSync(join(dir, name), "utf8")));
      if (jcs(record.old_version_manifest as never) !== jcs(old as never) || jcs(record.new_version_manifest as never) !== jcs(current as never)) continue;
      if (record.approval === undefined) bad("the rebind record carries no approval");
      if (record.approval?.record_sha256 !== rebindSha256(record)) bad("the rebind record's approval names other content than the record holds");
      // Only the Showdown commit may differ between the two manifests.
      const { showdown_commit: oldCommit, ...oldRest } = record.old_version_manifest;
      const { showdown_commit: newCommit, ...newRest } = record.new_version_manifest;
      if (oldCommit === newCommit || jcs(oldRest as never) !== jcs(newRest as never)) bad("the rebind record's manifests differ in more than the Showdown commit");
      const moved = record.vocabulary.old_engine_data_hash !== record.vocabulary.new_engine_data_hash;
      if (record.vocabulary.old_hash === record.vocabulary.new_hash || !record.vocabulary.differing_fields.includes("showdown_commit") || record.vocabulary.differing_fields.includes("engine_data_hash") !== moved) bad("the rebind record's vocabulary binding does not move with the pin");
      if (!claimsComplete(record)) bad("the rebind record does not claim a complete verification");
      if (!declaredDifferences(record)) bad("the rebind record does not declare every differing team");
      records.push(record);
    } catch (error) {
      reasons.push(error instanceof DatasetRebindError ? error.message : `a rebind record is unreadable: ${(error as Error).message}`);
    }
  }
  if (names.length === 0) reasons.push("no rebind records");
  return { records, reasons };
}
