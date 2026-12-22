// Closed readers of the two records of a finished pair campaign that no contract describes (`areneon_ml.loop.pair_campaign`): its state
// file and the health report its first test was judged by. They let through known keys with values of their kind and no free text, so a
// folder that holds them can be stored without anybody reading it. Messages name the rule, never a value.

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
const none: Check = (v) => Array.isArray(v) && v.length === 0;

/** An object of exactly these keys, each of its kind. */
const closed = (keys: Record<string, Check>): Check => (v) =>
  typeof v === "object" && v !== null && !Array.isArray(v) && Object.keys(v).sort().join() === Object.keys(keys).sort().join() && Object.entries(keys).every(([key, check]) => check((v as Record<string, unknown>)[key]));

const STATE = closed({
  format: is("pair-campaign/1"),
  settings: closed({
    policy_id: (v) => typeof v === "string" && /^policy:[0-9a-f]{64}$/.test(v),
    fork_commit: hex(40),
    dataset_hash: hex(64),
    rule_sha256: hex(64),
    processes: least1,
  }),
  used_ms: count,
  sampled: is(true),
  test_end: least1,
  complete: is(true),
});

const swap: Check = (v) => v === null || closed({ total_variation: share, logit_share: share })(v);
/** A pair with an alarm does not play the campaign: a report in a finished folder has none, and an alarm's text is not let through. */
const role = closed({ decisions: count, state_spread: share, start_spread: share, start_skipped: flag, swap_left_out: count, value_sd: share, opponent_swap: swap, own_swap: swap, alarms: none });
const HEALTH = closed({ generation: count, seed: count, warm_started: flag, status: is("ok"), roles: closed({ preview: role, battle: role }) });

/** The state of a finished pair campaign. */
export interface PairCampaignState {
  readonly format: "pair-campaign/1";
  readonly settings: { readonly policy_id: string; readonly fork_commit: string; readonly dataset_hash: string; readonly rule_sha256: string; readonly processes: number };
  readonly used_ms: number;
  readonly sampled: true;
  /** The index after the last battle the pair was tested on. */
  readonly test_end: number;
  readonly complete: true;
}

/** Read `campaign.json` of a campaign that is complete; one still running or stopped is refused. */
export function readPairCampaignState(raw: unknown): PairCampaignState {
  if (!STATE(raw)) throw new PairCampaignFileError("the campaign's state is not that of a finished pair-campaign/1 with exactly its fields");
  return raw as PairCampaignState;
}

/** Check `pair-tests.health.json`: figures of both networks, and no alarm. */
export function assertPairHealthReport(raw: unknown): void {
  if (!HEALTH(raw)) throw new PairCampaignFileError("the health report does not have exactly its fields, or it holds an alarm");
}
