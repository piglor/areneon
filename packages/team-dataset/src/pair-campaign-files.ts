// Closed readers of the two records of an ended pair campaign that no contract describes (`areneon_ml.loop.pair_campaign`): its state
// file and the health report its first test was judged by. They let through known keys with values of their kind and no free text, so a
// folder that holds them can be stored without anybody reading it. And the gate of the ledger step: what may be evidence is what the list
// of a campaign that PASSED names. Messages name the rule, never a value.

export class PairCampaignFileError extends Error {
  override name = "PairCampaignFileError";
}

type Check = (value: unknown) => boolean;
const count: Check = (v) => Number.isSafeInteger(v) && (v as number) >= 0;
const least1: Check = (v) => count(v) && (v as number) >= 1;
const flag: Check = (v) => typeof v === "boolean";
const share: Check = (v) => v === null || (typeof v === "number" && Number.isFinite(v));
const hex = (digits: number): Check => (v) => typeof v === "string" && new RegExp(`^[0-9a-f]{${digits}}$`).test(v);
const is = (...values: unknown[]): Check => (v) => values.includes(v);
const listOf = (check: Check): Check => (v) => Array.isArray(v) && v.every(check);
const orNull = (check: Check): Check => (v) => v === null || check(v);

/** An object of exactly these keys, each of its kind. */
const closed = (keys: Record<string, Check>): Check => (v) =>
  typeof v === "object" && v !== null && !Array.isArray(v) && Object.keys(v).sort().join() === Object.keys(keys).sort().join() && Object.entries(keys).every(([key, check]) => check((v as Record<string, unknown>)[key]));

/** An object of some of these keys, each of its kind. */
const optional = (keys: Record<string, Check>): Check => (v) =>
  typeof v === "object" && v !== null && !Array.isArray(v) && Object.entries(v).every(([key, value]) => Object.hasOwn(keys, key) && (keys[key] as Check)(value));

/** How a pair campaign can end. Only `passed` is evidence; `hours_used` and `stopped` can go on. */
export const PAIR_CAMPAIGN_ENDS = ["passed", "difference", "unplayable", "tests_failed", "rule_not_met", "hours_used", "stopped"] as const;
export type PairCampaignEnd = (typeof PAIR_CAMPAIGN_ENDS)[number];

const STATE = closed({
  format: is("pair-campaign/1"),
  settings: closed({
    policy_id: (v) => typeof v === "string" && /^policy:[0-9a-f]{64}$/.test(v),
    fork_commit: hex(40),
    dataset_hash: hex(64),
    rule_sha256: hex(64),
    native_sha256: hex(64),
    processes: least1,
  }),
  used_ms: count,
  sampled: flag,
  test_end: count,
  state: is(...PAIR_CAMPAIGN_ENDS),
  cause: is(null, "signal", "process_failed", "not_agreed", "not_measured", "t1", "t2", "t3", "too_few", "refused"),
  battle: orNull(count),
  tests: optional({
    t1: closed({ preview_alarm: flag, battle_alarm: flag, report_sha256: hex(64) }),
    t2: closed({ games: count, score_lower_bound_ppm: count, record_sha256: hex(64) }),
    t3: closed({ steps_per_group: count, distance_ppm: count, scripted_distance_ppm: count, shards_sha256: listOf(hex(64)) }),
  }),
});

const swap = orNull(closed({ total_variation: share, logit_share: share }));
/** An alarm is its fixed word alone: the file is written without its text. */
const alarm = is("non_finite", "state_spread", "state_spread_vs_start", "value_sd");
const role = closed({ decisions: count, state_spread: share, start_spread: share, start_skipped: flag, swap_left_out: count, value_sd: share, opponent_swap: swap, own_swap: swap, alarms: listOf(alarm) });
const HEALTH = closed({ generation: count, seed: count, warm_started: flag, status: is("ok", "warning", "alarm"), roles: closed({ preview: role, battle: role }) });

/** The state of an ended pair campaign. */
export interface PairCampaignState {
  readonly format: "pair-campaign/1";
  readonly settings: { readonly policy_id: string; readonly fork_commit: string; readonly dataset_hash: string; readonly rule_sha256: string; readonly native_sha256: string; readonly processes: number };
  readonly used_ms: number;
  readonly sampled: boolean;
  /** The index after the last battle the pair is tested on; 0 before that is known. */
  readonly test_end: number;
  readonly state: PairCampaignEnd;
  /** A fixed word for what ended it, where the state does not say it. */
  readonly cause: string | null;
  /** The battle that ended it: of a difference, or of one that could not be played. */
  readonly battle: number | null;
  /** The figures of the tests measured so far, passed or not. */
  readonly tests: { readonly t1?: object; readonly t2?: object; readonly t3?: object };
}

/** Read `campaign.json` of a campaign that has ended, however it did; one that is playing is refused. */
export function readPairCampaignState(raw: unknown): PairCampaignState {
  if (!STATE(raw)) throw new PairCampaignFileError("the campaign's state is not that of an ended pair-campaign/1 with exactly its fields");
  const found = raw as PairCampaignState;
  if ((found.battle !== null) !== (found.state === "difference" || found.state === "unplayable")) throw new PairCampaignFileError("the campaign's state names a battle exactly when one ended it");
  return found;
}

/** Check `pair-tests.health.json`: figures of both networks, and each alarm as its word. */
export function assertPairHealthReport(raw: unknown): void {
  if (!HEALTH(raw)) throw new PairCampaignFileError("the health report does not have exactly its fields");
}

/** What a file of the campaign's list is, by where it lies. */
export type PairCampaignPart = "shards" | "tests" | "results" | "health" | "evaluation" | "identity" | "state";
const PART: readonly [PairCampaignPart, RegExp][] = [
  ["shards", /^shards\/shard-\d+\.jsonl$/],
  ["tests", /^tests\/shard-\d+\.jsonl$/],
  ["results", /^pair-tests\.json$/],
  ["health", /^pair-tests\.health\.json$/],
  ["evaluation", /^progress\/g\d{6}\/progress\.json$/],
  ["identity", /^pair-identity\.json$/],
  ["state", /^campaign\.json$/],
];

/**
 * The hashes, by part, of the files a ledger may be built from: those the list (`files.json`) of a PASSED campaign names. A list of a campaign
 * that ended in any other way is refused, so nothing of a stopped or failed one becomes evidence.
 */
export function campaignEvidence(raw: unknown): Record<PairCampaignPart, ReadonlySet<string>> {
  const list = raw as { schema_version?: unknown; state?: unknown; files?: unknown } | null;
  const entry = closed({ path: (v) => typeof v === "string", size: count, sha256: hex(64) });
  if (typeof list !== "object" || list === null || list.schema_version !== 1 || !listOf(entry)(list.files)) throw new PairCampaignFileError("the pair campaign's list of files cannot be read");
  if (list.state !== "passed") throw new PairCampaignFileError("the pair's campaign did not pass: its files are no evidence for a ledger");
  const files = list.files as { path: string; sha256: string }[];
  return Object.fromEntries(PART.map(([part, where]) => [part, new Set(files.filter((f) => where.test(f.path)).map((f) => f.sha256))])) as unknown as Record<PairCampaignPart, ReadonlySet<string>>;
}
