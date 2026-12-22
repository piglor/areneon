// The limits a native campaign with a learned pair is held to: a reviewed, versioned record (config/differential/native-check-rule.v1.json),
// never constants here. A campaign that has used a version is never judged by an edited one: a change is a new file.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

/** The committed record. */
export const NATIVE_CHECK_RULE_FILE = fileURLToPath(new URL("../../../config/differential/native-check-rule.v1.json", import.meta.url));

export interface NativeCheckRule {
  readonly schema_version: 1;
  /** The share of a sheet-reading pair's blocks the belief may refuse, in parts per million: above it the pair played too often without its sheet. */
  readonly max_refused_block_ppm: number;
}

export class NativeCheckRuleError extends Error {
  override name = "NativeCheckRuleError";
}

/** Read the record: exactly its known keys, the version and an integer share. */
export function readNativeCheckRule(raw: unknown): NativeCheckRule {
  const r = raw as Partial<NativeCheckRule> | null;
  if (typeof r !== "object" || r === null || Object.keys(r).sort().join() !== "max_refused_block_ppm,schema_version" || r.schema_version !== 1) throw new NativeCheckRuleError("the native check rule is not a version 1 record of exactly its known keys");
  const ppm = r.max_refused_block_ppm;
  if (!Number.isSafeInteger(ppm) || (ppm as number) < 0 || (ppm as number) > 1_000_000) throw new NativeCheckRuleError("max_refused_block_ppm is an integer from 0 to 1000000");
  return r as NativeCheckRule;
}

export const loadNativeCheckRule = (path = NATIVE_CHECK_RULE_FILE): NativeCheckRule => readNativeCheckRule(JSON.parse(readFileSync(path, "utf8")));

/** The opponent sheet blocks a pair's seats read, and those of them the belief refused. */
export interface BlockCounts {
  requests: number;
  refused: number;
}

export const sumBlocks = (all: readonly BlockCounts[]): BlockCounts => all.reduce((sum, c) => ({ requests: sum.requests + c.requests, refused: sum.refused + c.refused }), { requests: 0, refused: 0 });

export interface BlockVerdict extends BlockCounts {
  /** Rounded down, for display; `valid` is decided on the integers. */
  refused_ppm: number;
  valid: boolean;
}

/** A pair that read no block at all did not play with its sheet: never valid. */
export function judgeBlocks(rule: NativeCheckRule, counts: BlockCounts): BlockVerdict {
  const { requests, refused } = counts;
  return { requests, refused, refused_ppm: requests === 0 ? 0 : Math.floor((refused * 1_000_000) / requests), valid: requests > 0 && refused * 1_000_000 <= rule.max_refused_block_ppm * requests };
}
