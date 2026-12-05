import { readFileSync } from "node:fs";
import { checkRouting, readRoutingForm, routingView } from "@areneon/differential";
import { PINNED_SHOWDOWN_COMMIT } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { PINNED_NINJASK_COMMIT } from "../../showdown-bridge/src/ninjask-pin.ts";
import { assetLocation } from "../src/native-campaign-ledger-asset.ts";

// Always runs (no engine, no build, no download): the committed routing form of the full-tier native-battle ledger (ADR-031 erratum
// E31-1, item 6) is for the vendored fork's commit, names the full ledger by the hash of its report.
// The full ledger is a Release asset: `native-campaign-ledger-asset-cli.test.ts` holds the writer, the reader and the hash check.
const DIR = new URL("../../../config/backends/", import.meta.url);
const FORM = new URL("gen9championsvgc2026regmc.native-battle.routing.jsonl", DIR);
const REPORT = new URL("gen9championsvgc2026regmc.native-battle.admission-report.json", DIR);

describe("the committed routing form of the full-tier native-battle ledger", () => {
  const form = readRoutingForm(readFileSync(FORM, "utf8"), { showdown_commit: PINNED_SHOWDOWN_COMMIT });
  const report = JSON.parse(readFileSync(REPORT, "utf8")) as { admission_hash: string; tier: string; revoked: number; fresh: { differences: number; battles: number; first_differences: { battle_id: string }[] } };

  // The form is the 200,000-battle full-tier ledger's of the train-v1 pool (#1539, #1620), built at the vendored fork commit with the
  // learned pair among the actors.
  it("is for the vendored fork's commit, the report's ledger, at the full tier, from a corpus that a learned pair played", () => {
    expect(form.backend.backend_commit).toBe(PINNED_NINJASK_COMMIT);
    expect(form.admission_hash).toBe(report.admission_hash);
    expect(form.tier).toBe(report.tier);
    expect(form.tier).toBe("full");
    // Two differences, both the fork's Round-under-Mold-Breaker bug (#1620, fixed in the fork after this commit), at steps no interaction
    // class tagged: the entities present there are revoked and route to Showdown; the tier stands.
    expect(report.fresh.differences).toBe(2);
    expect(report.fresh.first_differences.map((d) => d.battle_id).sort()).toEqual(["fresh/pending-first/164422", "fresh/random-legal/162297"]);
    expect(report.revoked).toBe(143);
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
    expect(view.admitted.size).toBe(1226);
    expect([...view.pairs.values()].reduce((n, bs) => n + bs.length, 0)).toBe(40_527);
  });
  it("is small enough to commit: the full ledger lives in a Release asset named by the same hash", () => {
    expect(readFileSync(FORM).length).toBeLessThan(2 * 1024 * 1024);
    expect(assetLocation("gen9championsvgc2026regmc", form.admission_hash).name).toContain(form.admission_hash.slice(0, 12));
  });
});
