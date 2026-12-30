// The limits a native campaign with a learned pair is held to: a reviewed, versioned record (config/differential/native-check-rule.v3.json),
// never constants here. A campaign that has used a version is never judged by an edited one: a change is a new file.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

/** The committed record. */
export const NATIVE_CHECK_RULE_FILE = fileURLToPath(new URL("../../../config/differential/native-check-rule.v3.json", import.meta.url));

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
  /** The earliest generation whose checkpoint may play it, and the generation by whose end a pass must be recorded for native play to go on. */
  readonly min_generation: number;
  readonly deadline_generation: number;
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

/**
 * One pair that may play the campaign although it misses T3's distance, by a decision of its own. It fits no other pair and no other
 * figure, and the marks are the same for everybody: the pair's test stays not passed wherever it is reported.
 */
export interface PairExceptionRule {
  readonly policy_id: string;
  readonly test: "t3_distance_ppm";
  /** The very distance that was measured. */
  readonly found_ppm: number;
  readonly decision: string;
}

/** The first and the last index, both included, of the battles one purpose may play. */
export interface BattleRange {
  readonly first: number;
  readonly last: number;
}

/**
 * A battle's seed and teams follow from the engine commit and its index, so the purposes play disjoint ranges: no battle the pair is judged
 * on before the campaign is a battle of the campaign, and none of the second check is one of the first.
 */
export interface BattleRanges {
  readonly check_1: BattleRange;
  readonly check_2: BattleRange;
  readonly pair_tests: BattleRange;
}

export interface NativeCheckRule {
  readonly schema_version: 3;
  /**
   * The word that sets the draws of a pair campaign's scripted battles apart from those of a scripted corpus of the same engine commit. Without
   * it a third of them were that corpus's very battles, which the engine had already been seen to play right.
   */
  readonly scripted_draws: string;
  /** The share of a sheet-reading pair's blocks the belief may refuse, in parts per million: above it the pair played too often without its sheet. */
  readonly max_refused_block_ppm: number;
  readonly check_1: CheckOneRule;
  readonly check_2: CheckTwoRule;
  readonly pair_tests: PairTestsRule;
  readonly pair_exception: PairExceptionRule;
  readonly battle_ranges: BattleRanges;
}

export class NativeCheckRuleError extends Error {
  override name = "NativeCheckRuleError";
}

const KEYS = {
  check_1: ["min_battles", "min_pair_battles", "min_pair_steps", "min_scripted_steps", "min_class_steps", "min_pair_class_steps", "audits", "max_differences"],
  check_2: ["min_steps", "min_class_steps", "max_extra_steps", "max_differences", "min_generation", "deadline_generation"],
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

/** One pair by its policy id, the one test, its one figure (below the mark) and the decision that allows it. */
function exception(raw: unknown, mark: number): void {
  const e = raw as Record<string, unknown> | null | undefined;
  if (typeof e !== "object" || e === null || Object.keys(e).sort().join() !== "decision,found_ppm,policy_id,test") throw new NativeCheckRuleError("pair_exception does not have exactly its known keys");
  if (typeof e.policy_id !== "string" || !/^policy:[0-9a-f]{64}$/.test(e.policy_id) || e.test !== "t3_distance_ppm" || typeof e.decision !== "string" || !/^ADR-[0-9]{3} E[0-9]+\.[0-9]+$/.test(e.decision)) throw new NativeCheckRuleError("pair_exception does not name one pair, test and decision");
  numbers({ found_ppm: e.found_ppm }, "pair_exception", ["found_ppm"]);
  if ((e.found_ppm as number) >= mark) throw new NativeCheckRuleError("pair_exception.found_ppm is not below the mark it misses");
}

/** Read the record: exactly its known keys, the version, and whole numbers. */
export function readNativeCheckRule(raw: unknown): NativeCheckRule {
  const r = raw as Partial<NativeCheckRule> | null;
  if (typeof r !== "object" || r === null || r.schema_version !== 3) throw new NativeCheckRuleError("the native check rule is not a version 3 record");
  const { schema_version: _version, scripted_draws, check_1, check_2, pair_tests, pair_exception, battle_ranges, ...own } = r;
  numbers(own, "the native check rule", ["max_refused_block_ppm"]);
  if (typeof scripted_draws !== "string" || !/^[a-z]+(-[a-z]+)*$/.test(scripted_draws)) throw new NativeCheckRuleError("scripted_draws is not a word");
  numbers(check_1, "check_1", KEYS.check_1);
  numbers(check_2, "check_2", KEYS.check_2);
  if ((check_2 as CheckTwoRule).min_generation >= (check_2 as CheckTwoRule).deadline_generation) throw new NativeCheckRuleError("check_2.min_generation is not before its deadline_generation");
  numbers(pair_tests, "pair_tests", KEYS.pair_tests);
  exception(pair_exception, (pair_tests as PairTestsRule).t3_min_distance_ppm);
  if (typeof battle_ranges !== "object" || battle_ranges === null || Object.keys(battle_ranges).sort().join() !== "check_1,check_2,pair_tests") throw new NativeCheckRuleError("battle_ranges does not have exactly its known keys");
  for (const [name, range] of Object.entries(battle_ranges)) numbers(range, `battle_ranges.${name}`, ["first", "last"]);
  const ordered = Object.values(battle_ranges as BattleRanges).sort((a, b) => a.first - b.first);
  if (ordered.some((range, i) => range.last < range.first || (i > 0 && range.first <= (ordered[i - 1] as BattleRange).last))) throw new NativeCheckRuleError("battle_ranges are not disjoint ranges");
  return r as NativeCheckRule;
}

/** Whether battles `from` to `end - 1` all lie in the range. */
export const inRange = (range: BattleRange, from: number, end: number): boolean => from >= range.first && end - 1 <= range.last && from < end;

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
