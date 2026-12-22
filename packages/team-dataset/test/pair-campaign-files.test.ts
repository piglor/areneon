// The closed readers of a finished pair campaign's own records.
import { describe, expect, it } from "vitest";
import { assertPairHealthReport, PairCampaignFileError, readPairCampaignState } from "../src/pair-campaign-files.ts";

const settings = { policy_id: `policy:${"e".repeat(64)}`, fork_commit: "f".repeat(40), dataset_hash: "d".repeat(64), rule_sha256: "a".repeat(64), processes: 8 };
const state = { format: "pair-campaign/1", settings, used_ms: 5, sampled: true, test_end: 912_000, complete: true };
const role = { decisions: 512, state_spread: 0.5, start_spread: null, start_skipped: true, swap_left_out: 0, value_sd: 0.1, opponent_swap: { total_variation: 0.2, logit_share: null }, own_swap: null, alarms: [] };
const health = { generation: 40, seed: 0, warm_started: false, status: "ok", roles: { preview: role, battle: role } };

describe("the records of a finished pair campaign", () => {
  it("are read as they are written", () => {
    expect(readPairCampaignState(state)).toEqual(state);
    expect(() => assertPairHealthReport(health)).not.toThrow();
  });

  it("refuse a campaign that is not finished, and anything beside the known fields", () => {
    for (const over of [{ complete: false }, { sampled: false }, { format: "pair-campaign/2" }, { used_ms: 1.5 }, { used_ms: -1 }, { test_end: 0 }, { note: "x" }, { settings: { ...settings, path: "/x" } }, { settings: { ...settings, policy_id: "policy:x" } }, { settings: { ...settings, processes: 0 } }, { settings: null }]) {
      expect(() => readPairCampaignState({ ...state, ...over }), JSON.stringify(over)).toThrow(PairCampaignFileError);
    }
    for (const raw of [null, [], "x", { ...state, used_ms: undefined }]) expect(() => readPairCampaignState(raw)).toThrow("exactly its fields");
  });

  it("refuse a health report with an alarm, whose text could say anything", () => {
    const alarm = { ...role, alarms: [{ check: "spread", message: "some text" }] };
    for (const over of [{ roles: { preview: role, battle: alarm } }, { status: "warning" }, { roles: { preview: role } }, { roles: { preview: role, battle: { ...role, note: 1 } } }, { roles: { preview: role, battle: { ...role, value_sd: "0.1" } } }, { roles: { preview: role, battle: { ...role, own_swap: { total_variation: 1 } } } }, { note: "x" }]) {
      expect(() => assertPairHealthReport({ ...health, ...over }), JSON.stringify(over)).toThrow("or it holds an alarm");
    }
  });
});
