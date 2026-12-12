// The declared-change rebind of a candidate feature set across a Showdown pin (Redmine #1636, ADR-003, ADR-022 section 3).
// A run config names its feature set by `feature_set_hash`, the hash of the set's identity (`featureSetIdentity`: the mechanics and
// assumed-set configs, the probe adapter, the version manifest, the history facts format and source, ...), so the hash moves with the
// pin and with the history facts format. config/identity/feature-set-rebind-*.json is a hashed, reviewed record that names the old
// and the new hash and both pins, the identity fields that differ (only the Showdown commit of the version manifest and the history
// facts format and source: ALLOWED_DIFFERING_FIELDS), the hash of everything that does not, and the rows of a fixed corpus of
// decisions built under both pins with the differing ones declared. `featureSetup` accepts the old hash at the new pin only
// through such a record that carries the owner's approval, binds exactly this content, and names the hash this checkout computes.
//
// The approval is {journal, record_sha256}: the Redmine journal of the owner's decision and the SHA-256 of the RFC 8785 JCS bytes of
// the record with its approval removed. Any edit of the record voids it. The record relaxes nothing else: the rows are still built
// by this checkout from this checkout's records, and only their label is the hash the run names.

import { createHash } from "node:crypto";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import type { FeatureSetRebind } from "@areneon/schema/types/v1/feature-set-rebind.ts";
import { type Json, jcs } from "./canonical-json.ts";

export type { FeatureSetRebind };

export class FeatureSetRebindError extends Error {
  override name = "FeatureSetRebindError";
}

const bad = (message: string): never => {
  throw new FeatureSetRebindError(message);
};

/** Where the records live: config/identity of this repository. */
export const REBIND_DIR = fileURLToPath(new URL("../../../config/identity", import.meta.url));
export const FEATURE_SET_REBIND_FILE = /^feature-set-rebind-[0-9a-f]{12}-[0-9a-f]{12}(-\d+)?\.json$/;

/**
 * The identity fields that may differ between the two pins' feature sets, as dotted paths into the identity, sorted: the Showdown commit of
 * the version manifest (the pin), and the history facts format and source (history-facts/3, #1637, whose change the encoder rebind of the
 * same cut declares). Any other field that differs (a mechanics or assumed-set config, the adapter, the reader, an outcome record) is a
 * change of the set itself, not of the pin, and no record may say otherwise.
 */
export const ALLOWED_DIFFERING_FIELDS = ["history_facts_format", "history_facts_sha256", "version_manifest.showdown_commit"] as const;

const HEX = /^[0-9a-f]{64}$/;
const COMMIT = /^[0-9a-f]{40}$/;
const isObject = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
const isCount = (v: unknown): v is number => Number.isSafeInteger(v) && (v as number) >= 0;

/** The SHA-256 of a record's JCS bytes with its approval removed: what the approval binds. */
export function featureSetRebindSha256(record: object): string {
  const { approval: _approval, ...content } = record as Record<string, unknown>;
  return createHash("sha256").update(jcs(content as Json), "utf8").digest("hex");
}

/** `identity` without the dotted `fields` (a path through objects). */
export function withoutFields(identity: Json, fields: readonly string[]): Json {
  const copy = structuredClone(identity) as Record<string, Json>;
  for (const field of fields) {
    const path = field.split(".");
    let at: Record<string, Json> = copy;
    for (const key of path.slice(0, -1)) at = at[key] as Record<string, Json>;
    Reflect.deleteProperty(at, path[path.length - 1] as string);
  }
  return copy;
}

/** SHA-256 of the identity's JCS bytes without the `fields`: what two pins' identities share. */
export const unchangedHash = (identity: object, fields: readonly string[]): string => createHash("sha256").update(jcs(withoutFields(identity as Json, fields)), "utf8").digest("hex");

function sideOf(value: unknown, what: string): void {
  if (!isObject(value) || Object.keys(value).sort().join() !== "engine_data_hash,feature_set_hash,showdown_commit") bad(`${what} does not have exactly the pin's fields`);
  const side = value as Record<string, unknown>;
  if (typeof side.showdown_commit !== "string" || !COMMIT.test(side.showdown_commit)) bad(`${what}'s showdown_commit is not a commit`);
  for (const key of ["engine_data_hash", "feature_set_hash"]) if (typeof side[key] !== "string" || !HEX.test(side[key] as string)) bad(`${what}'s ${key} is not a SHA-256`);
}

/** The structure of a record, fail closed: closed objects, integers and strings only. The approval is read apart. */
export function readFeatureSetRebind(value: unknown): FeatureSetRebind {
  if (!isObject(value)) return bad("the rebind record is not an object");
  const allowed = ["schema_version", "format_id", "feature_set", "old", "new", "identity", "verification", "approval"];
  for (const key of Object.keys(value)) if (!allowed.includes(key)) bad(`the rebind record has an unknown field ${key}`);
  if (value.schema_version !== 1) bad("the rebind record is not schema version 1");
  if (typeof value.format_id !== "string" || typeof value.feature_set !== "string") bad("the rebind record names no format or feature set");
  sideOf(value.old, "old");
  sideOf(value.new, "new");
  const identity = value.identity;
  if (!isObject(identity) || Object.keys(identity).sort().join() !== "differing_fields,unchanged_hash" || typeof identity.unchanged_hash !== "string" || !HEX.test(identity.unchanged_hash)) bad("the rebind record's identity binding is malformed");
  const fields = (identity as Record<string, unknown>).differing_fields;
  if (!Array.isArray(fields) || fields.length < 1 || fields.join() !== [...new Set(fields)].sort().join() || !fields.every((f) => (ALLOWED_DIFFERING_FIELDS as readonly unknown[]).includes(f))) {
    bad("the identity binding's differing_fields are not fields a pin may change");
  }
  const v = value.verification;
  if (!isObject(v) || !Array.isArray(v.corpus) || !Array.isArray(v.differences) || !isObject(v.negative_control) || typeof v.differences_digest !== "string" || !HEX.test(v.differences_digest) || typeof v.corpus_digest !== "string" || !HEX.test(v.corpus_digest)) {
    return bad("the rebind record's verification is malformed");
  }
  if (v.corpus.length < 1) bad("the rebind record verifies no corpus");
  let decisions = 0;
  let differing = 0;
  for (const c of v.corpus) {
    if (!isObject(c) || typeof c.id !== "string" || !isCount(c.decisions) || !isCount(c.differing)) bad("a verified corpus is malformed");
    decisions += (c as { decisions: number }).decisions;
    differing += (c as { differing: number }).differing;
  }
  if (decisions !== v.decisions || differing !== v.differing || v.differences.length !== v.differing || !isCount(v.decisions) || v.decisions < 1) bad("the rebind record's counts do not add up");
  if (Math.floor((differing * 1_000_000) / decisions) !== v.differing_share_ppm) bad("the rebind record declares another share of differing decisions");
  for (const d of v.differences) if (!isObject(d) || typeof d.decision !== "string" || typeof d.old_digest !== "string" || !HEX.test(d.old_digest) || typeof d.new_digest !== "string" || !HEX.test(d.new_digest)) bad("a declared difference is malformed");
  const control = v.negative_control as Record<string, unknown>;
  if (!isCount(control.tampered) || control.tampered < 1 || control.tampered_caught !== control.tampered) bad("the rebind record's negative control was not fully caught");
  if (value.approval !== undefined) {
    const a = value.approval;
    if (!isObject(a) || !Number.isSafeInteger(a.journal) || (a.journal as number) < 1 || typeof a.record_sha256 !== "string" || !HEX.test(a.record_sha256)) bad("the approval is malformed");
  }
  return value as unknown as FeatureSetRebind;
}

export interface RebindQuery {
  feature_set: string;
  /** The hash the run config names (the old pin's). */
  named_hash: string;
  /** The hash this checkout computes. */
  found_hash: string;
  engine_commit: string;
  /** This checkout's identity of the set (`featureSetIdentity`): the part a pin does not change is held to the record. */
  identity: object;
}

/**
 * The approved record in `dir` that binds the named hash to the one this checkout computes, or why none does. A record is approved
 * when it is well formed, its content hashes to the approval's `record_sha256` (an edited one does not), and it names this set, both
 * hashes and this pin; its unchanged part must be the one of the identity this checkout computes. Records that name other hashes are
 * not candidates. A refusal states a rule, never a path.
 */
export function approvedFeatureSetRebind(dir: string, query: RebindQuery): { record: FeatureSetRebind } {
  const reasons: string[] = [];
  let names: string[] = [];
  try {
    names = readdirSync(dir).filter((n) => FEATURE_SET_REBIND_FILE.test(n)).sort();
  } catch {
    reasons.push("no rebind records");
  }
  for (const name of names) {
    let record: FeatureSetRebind;
    try {
      record = readFeatureSetRebind(JSON.parse(readFileSync(join(dir, name), "utf8")));
    } catch (error) {
      reasons.push(error instanceof FeatureSetRebindError ? error.message : "a rebind record is unreadable");
      continue;
    }
    if (record.feature_set !== query.feature_set || record.old.feature_set_hash !== query.named_hash || record.new.feature_set_hash !== query.found_hash || record.new.showdown_commit !== query.engine_commit) continue;
    try {
      if (record.approval === undefined) bad("the rebind record carries no approval");
      if (record.approval?.record_sha256 !== featureSetRebindSha256(record)) bad("the rebind record's approval names other content than the record holds");
      if (record.old.showdown_commit === record.new.showdown_commit && !record.identity.differing_fields.some((f) => f.startsWith("history_facts"))) bad("the rebind record changes neither the pin nor the history facts");
      if (unchangedHash(query.identity, record.identity.differing_fields) !== record.identity.unchanged_hash) bad("the rebind record's unchanged part is not the one of the feature set this checkout computes");
      if (record.verification.differences.length !== record.verification.differing) bad("the rebind record does not declare every differing decision");
      return { record };
    } catch (error) {
      reasons.push((error as Error).message);
    }
  }
  if (names.length === 0) reasons.push("no rebind records");
  throw new FeatureSetRebindError(`no approved feature-set rebind record binds this set (${[...new Set(reasons)].join("; ") || "none names these hashes"})`);
}
