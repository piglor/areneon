import { readFileSync } from "node:fs";
import { checkRouting, readRoutingForm, routingView } from "@areneon/differential";
import { PINNED_SHOWDOWN_COMMIT } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { PINNED_NINJASK_COMMIT } from "../../showdown-bridge/src/ninjask-pin.ts";
import { assetLocation } from "../src/native-campaign-ledger-asset.ts";

// Always runs (no engine, no build, no download): the committed routing form of the full-tier native-battle ledger (ADR-031 erratum
// E31-1, item 6) names the full ledger by the hash of its report. It is history of the pins it was built at (fork 7f8a2580, Showdown
// 7244fe8e): the Showdown pin moved to the fork 27c735b6 and the fork gitlink to 5f13edfd (#1636) and no ledger is rebuilt there (200,000
// battles are a campaign), so the reader refuses it at the live pin and no native backend is admitted from it until a new one is committed.
// The full ledger is a Release asset: `native-campaign-ledger-asset-cli.test.ts` holds the writer, the reader and the hash check.
const DIR = new URL("../../../config/backends/", import.meta.url);
const FORM = new URL("gen9championsvgc2026regmc.native-battle.routing.jsonl", DIR);
const REPORT = new URL("gen9championsvgc2026regmc.native-battle.admission-report.json", DIR);

describe("the committed routing form of the full-tier native-battle ledger", () => {
  const FORM_SHOWDOWN = "7244fe8e28fa8bc4d0809ae30d183c608b62bb2b";
  const FORM_FORK = "7f8a2580cd3d8233d65a7d6d66f533e5f2508f16";
  const form = readRoutingForm(readFileSync(FORM, "utf8"), { showdown_commit: FORM_SHOWDOWN });
  const report = JSON.parse(readFileSync(REPORT, "utf8")) as { admission_hash: string; tier: string; revoked: number; fresh: { differences: number; battles: number; first_differences: { battle_id: string }[] } };

  // The form is the 200,000-battle full-tier ledger's of the train-v1 pool (#1539, #1620), built at fork 7f8a2580 with the learned pair
  // among the actors.
  it("is refused at the live pins: history of the fork and Showdown commits before #1636", () => {
    expect(() => readRoutingForm(readFileSync(FORM, "utf8"), { showdown_commit: PINNED_SHOWDOWN_COMMIT })).toThrow("another pinned engine");
    expect(PINNED_SHOWDOWN_COMMIT).not.toBe(FORM_SHOWDOWN);
    expect(PINNED_NINJASK_COMMIT).not.toBe(FORM_FORK);
  });
  it("is for the fork commit it was built at, the report's ledger, at the full tier, from a corpus that a learned pair played", () => {
    expect(form.backend.backend_commit).toBe(FORM_FORK);
    expect(form.admission_hash).toBe(report.admission_hash);
    expect(form.tier).toBe(report.tier);
    expect(form.tier).toBe("full");
    // No difference at the fork commit that carries every fix the train-v1 campaigns called for (#1620), so nothing is revoked.
    expect(report.fresh.differences).toBe(0);
    expect(report.fresh.first_differences).toEqual([]);
    expect(report.revoked).toBe(0);
    expect(report.fresh.battles).toBe(200_000);
    const fresh = form.corpora.find((c) => c.kind === "fresh");
    expect(fresh?.battles).toBe(200_000);
    expect(fresh?.actor_mix).toHaveLength(4);
    expect(fresh?.actor_mix?.filter((id) => id.startsWith("policy:"))).toHaveLength(1);
    expect(fresh?.actor_mix?.filter((id) => !id.startsWith("policy:"))).toEqual(["pending-first", "random-legal", "uniform-all"]);
  });
  it("serves entity routing at the full tier, in an experiment arm or not", () => {
    checkRouting(form, { routing_format: 2, tier: "full", experiment_arm: true });
    checkRouting(form, { routing_format: 2, tier: "full", experiment_arm: false });
    expect(() => checkRouting(form, { routing_format: 2, tier: "provisional", experiment_arm: true })).toThrow("tier");
    const view = routingView(form);
    expect(view.admitted.size).toBe(1367);
    expect([...view.pairs.values()].reduce((n, bs) => n + bs.length, 0)).toBe(46_687);
  });
  it("is small enough to commit: the full ledger lives in a Release asset named by the same hash", () => {
    expect(readFileSync(FORM).length).toBeLessThan(2 * 1024 * 1024);
    expect(assetLocation("gen9championsvgc2026regmc", form.admission_hash).name).toContain(form.admission_hash.slice(0, 12));
  });
});
