// The limits a native campaign with a learned pair is held to: a reviewed, versioned record (config/differential/native-check-rule.v1.json),
// never constants here. A campaign that has used a version is never judged by an edited one: a change is a new file.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

/** The committed record. */
export const NATIVE_CHECK_RULE_FILE = fileURLToPath(new URL("../../../config/differential/native-check-rule.v1.json", import.meta.url));

/** The floors of the campaign a run's native engine is admitted on before the run starts. */
export interface CheckOneRule {
  /** Compared fresh battles, those of the learned pair among them, and the compared steps of each part. */
  readonly min_battles: number;
  readonly min_pair_battles: number;
  readonly min_pair_steps: number;
  readonly min_scripted_steps: number;
  /** Steps of the rarest interaction class, over all battles and in the pair's battles alone. */
  readonly min_class_steps: number;
  readonly min_pair_class_steps: number;
  /** The attested audits, exactly. */
  readonly audits: number;
  readonly max_differences: number;
}

/** The floors of the later campaign the run's own model plays alone; steps may be added up to `max_extra_steps` for a rare class. */
export interface CheckTwoRule {
  readonly min_steps: number;
  readonly min_class_steps: number;
  readonly max_extra_steps: number;
  readonly max_differences: number;
}

/** What the learned pair must show before it may play the first campaign. */
export interface PairTestsRule {
  /** T2: games against its own generation 0, and the mark the one-sided 95% lower bound of its score must be above. */
  readonly t2_games: number;
  readonly t2_score_lower_bound_above_ppm: number;
  /** T3: steps per group, the least distance of its move use from random play, and the mark two scripted players must stay below. */
  readonly t3_steps_per_group: number;
  readonly t3_min_distance_ppm: number;
  readonly t3_scripted_distance_below_ppm: number;
}

export interface NativeCheckRule {
  readonly schema_version: 1;
  /** The share of a sheet-reading pair's blocks the belief may refuse, in parts per million: above it the pair played too often without its sheet. */
  readonly max_refused_block_ppm: number;
  readonly check_1: CheckOneRule;
  readonly check_2: CheckTwoRule;
  readonly pair_tests: PairTestsRule;
}

export class NativeCheckRuleError extends Error {
  override name = "NativeCheckRuleError";
}

const KEYS = {
  check_1: ["min_battles", "min_pair_battles", "min_pair_steps", "min_scripted_steps", "min_class_steps", "min_pair_class_steps", "audits", "max_differences"],
  check_2: ["min_steps", "min_class_steps", "max_extra_steps", "max_differences"],
  pair_tests: ["t2_games", "t2_score_lower_bound_above_ppm", "t3_steps_per_group", "t3_min_distance_ppm", "t3_scripted_distance_below_ppm"],
} as const;

/** An object of exactly these keys, each a whole number from 0, a share (`_ppm`) at most 1000000. */
function numbers(raw: unknown, name: string, keys: readonly string[]): void {
  const r = raw as Record<string, unknown> | null | undefined;
  if (typeof r !== "object" || r === null || Object.keys(r).sort().join() !== [...keys].sort().join()) throw new NativeCheckRuleError(`${name} does not have exactly its known keys`);
  for (const key of keys) {
    const n = r[key];
    if (!Number.isSafeInteger(n) || (n as number) < 0 || (key.endsWith("_ppm") && (n as number) > 1_000_000)) throw new NativeCheckRuleError(`${name}.${key} is not a whole number in its range`);
  }
}

/** Read the record: exactly its known keys, the version, and whole numbers. */
export function readNativeCheckRule(raw: unknown): NativeCheckRule {
  const r = raw as Partial<NativeCheckRule> | null;
  if (typeof r !== "object" || r === null || r.schema_version !== 1) throw new NativeCheckRuleError("the native check rule is not a version 1 record");
  const { schema_version: _version, check_1, check_2, pair_tests, ...own } = r;
  numbers(own, "the native check rule", ["max_refused_block_ppm"]);
  numbers(check_1, "check_1", KEYS.check_1);
  numbers(check_2, "check_2", KEYS.check_2);
  numbers(pair_tests, "pair_tests", KEYS.pair_tests);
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
