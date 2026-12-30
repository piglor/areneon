// The closed readers of an ended pair campaign's own records.
import { describe, expect, it } from "vitest";
import { assertPairHealthReport, campaignEvidence, PAIR_CAMPAIGN_ENDS, PairCampaignFileError, readPairCampaignState } from "../src/pair-campaign-files.ts";

const settings = { policy_id: `policy:${"e".repeat(64)}`, fork_commit: "f".repeat(40), dataset_hash: "d".repeat(64), rule_sha256: "a".repeat(64), native_sha256: "b".repeat(64), processes: 8 };
const tests = { t1: { preview_alarm: false, battle_alarm: false, report_sha256: "1".repeat(64) }, t2: { games: 400, score_lower_bound_ppm: 1, record_sha256: "2".repeat(64) }, t3: { steps_per_group: 1, distance_ppm: 1, scripted_distance_ppm: 1, shards_sha256: ["3".repeat(64)] } };
const state = { format: "pair-campaign/1", settings, used_ms: 5, sampled: true, test_end: 912_000, state: "passed", cause: null, battle: null, tests };
const role = { decisions: 512, state_spread: 0.5, start_spread: null, start_skipped: true, swap_left_out: 0, value_sd: 0.1, opponent_swap: { total_variation: 0.2, logit_share: null }, own_swap: null, alarms: [] as unknown[] };
const health = { generation: 40, seed: 0, warm_started: false, status: "ok", roles: { preview: role, battle: role } };

describe("the records of an ended pair campaign", () => {
  it("are read as they are written, however it ended", () => {
    expect(readPairCampaignState(state)).toEqual(state);
    for (const over of [{ state: "difference", battle: 7 }, { state: "unplayable", battle: 0 }, { state: "tests_failed", cause: "t1", tests: { t1: tests.t1 } }, { state: "stopped", cause: "signal", sampled: false, test_end: 0, tests: {} }, { state: "hours_used" }, { state: "rule_not_met", cause: "refused" }]) {
      expect(readPairCampaignState({ ...state, ...over })).toMatchObject(over);
    }
    // A campaign started with --eval-dataset-dir names that dataset too.
    const other = { ...state, settings: { ...settings, evaluation_dataset_hash: "e".repeat(64) } };
    expect(readPairCampaignState(other)).toEqual(other);
    expect(() => assertPairHealthReport(health)).not.toThrow();
    const alarmed = { ...role, alarms: ["value_sd", "state_spread"] };
    expect(() => assertPairHealthReport({ ...health, status: "alarm", roles: { preview: role, battle: alarmed } })).not.toThrow();
  });

  it("refuse a campaign that is playing, and anything beside the known fields and words", () => {
    for (const over of [{ state: "running" }, { state: "fine" }, { cause: "a text" }, { format: "pair-campaign/2" }, { used_ms: 1.5 }, { used_ms: -1 }, { test_end: -1 }, { sampled: 1 }, { note: "x" }, { settings: { ...settings, path: "/x" } }, { settings: { ...settings, policy_id: "policy:x" } }, { settings: { ...settings, processes: 0 } }, { settings: { ...settings, evaluation_dataset_hash: "/x" } }, { settings: { ...settings, evaluation_dataset_hash: undefined } }, { settings: { ...settings, native_sha256: undefined } }, { settings: { policy_id: settings.policy_id } }, { settings: null }, { tests: { t4: {} } }, { tests: { t1: { ...tests.t1, note: "x" } } }, { tests: { t3: { ...tests.t3, shards_sha256: ["x"] } } }, { tests: null }, { tests: { constructor: 1 } }]) {
      expect(() => readPairCampaignState({ ...state, ...over }), JSON.stringify(over)).toThrow("exactly its fields");
    }
    for (const raw of [null, [], "x", { ...state, used_ms: undefined }]) expect(() => readPairCampaignState(raw)).toThrow(PairCampaignFileError);
    for (const over of [{ battle: 7 }, { state: "difference" }, { state: "stopped", battle: 1 }]) expect(() => readPairCampaignState({ ...state, ...over })).toThrow("names a battle exactly when one ended it");
  });

  it("refuse a health report whose alarm says anything but its word", () => {
    const alarm = (value: unknown) => ({ ...role, alarms: [value] });
    for (const over of [{ roles: { preview: role, battle: alarm("some text") } }, { roles: { preview: role, battle: alarm({ check: "value_sd", message: "some text" }) } }, { status: "bad" }, { roles: { preview: role } }, { roles: { preview: role, battle: { ...role, note: 1 } } }, { roles: { preview: role, battle: { ...role, value_sd: "0.1" } } }, { roles: { preview: role, battle: { ...role, own_swap: { total_variation: 1 } } } }, { note: "x" }]) {
      expect(() => assertPairHealthReport({ ...health, ...over }), JSON.stringify(over)).toThrow("exactly its fields");
    }
  });
});

describe("what a ledger may be built from", () => {
  const file = (path: string, digit: string) => ({ path, size: 1, sha256: digit.repeat(64) });
  const files = [file("campaign.json", "0"), file("pair-identity.json", "1"), file("pair-tests.health.json", "2"), file("pair-tests.json", "3"), file("progress/g000040/progress.json", "4"), file("shards/shard-003.jsonl", "5"), file("shards/shard-007.jsonl", "6"), file("tests/shard-000.jsonl", "7")];
  const list = { schema_version: 1, data_class: "synthetic", run_key: "r", run_config_hash: "c".repeat(64), generation: 40, state: "passed", dataset_hashes: ["d".repeat(64)], files };

  it("is what the list of a passed campaign names, each file as what it is", () => {
    const named = campaignEvidence(list);
    const digits = Object.fromEntries(Object.entries(named).map(([part, hashes]) => [part, [...hashes].map((h) => h[0]).join("")]));
    expect(digits).toEqual({ shards: "56", tests: "7", results: "3", health: "2", evaluation: "4", identity: "1", state: "0" });
  });

  it("is nothing of a campaign that ended in another way, or of a list that cannot be read", () => {
    for (const state of [...PAIR_CAMPAIGN_ENDS.filter((end) => end !== "passed")]) expect(() => campaignEvidence({ ...list, state }), state).toThrow("only a campaign that passed is evidence");
    // Everything the archive refuses is refused here as well: one reader.
    for (const raw of [null, 1, {}, { ...list, state: "running" }, { ...list, schema_version: 2 }, { ...list, run_key: undefined }, { ...list, files: [{ path: "x" }] }, { ...list, files: {} }]) expect(() => campaignEvidence(raw)).toThrow("invalid RunCampaignFiles");
    expect(() => campaignEvidence({ ...list, files: [...files].reverse() })).toThrow("sorted");
  });
});
