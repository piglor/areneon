import { readFileSync } from "node:fs";
import { checkRouting, readRoutingForm, routingView } from "@areneon/differential";
import { PINNED_SHOWDOWN_COMMIT } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { PINNED_NINJASK_COMMIT } from "../../showdown-bridge/src/ninjask-pin.ts";

// Always runs (no engine, no build, no download): the committed routing form of the live fork's provisional (scripted-only) native-battle
// ledger. A provisional form routes entities in an experiment arm only, and a run that declares the full tier refuses it.
const DIR = new URL("../../../config/backends/", import.meta.url);
const form = readRoutingForm(readFileSync(new URL("gen9championsvgc2026regmc.native-battle.routing.27c735b6-f1623a2d.jsonl", DIR), "utf8"), { showdown_commit: PINNED_SHOWDOWN_COMMIT });
const report = JSON.parse(readFileSync(new URL("gen9championsvgc2026regmc.native-battle.admission-report.27c735b6-f1623a2d.json", DIR), "utf8")) as { admission_hash: string; tier: string; revoked: number; fresh: { differences: number; battles: number } };

describe("the committed routing form of the provisional native-battle ledger of the live fork", () => {
  it("is for the live fork and the report's ledger, at the provisional tier, from scripted actors only", () => {
    expect(form.backend.backend_commit).toBe(PINNED_NINJASK_COMMIT);
    expect(form.admission_hash).toBe(report.admission_hash);
    expect(form.tier).toBe("provisional");
    expect(report.tier).toBe("provisional");
    expect(report.fresh.differences).toBe(0);
    expect(report.revoked).toBe(0);
    expect(report.fresh.battles).toBe(30_000);
    expect(form.corpora.find((c) => c.kind === "fresh")?.actor_mix ?? []).not.toEqual(expect.arrayContaining([expect.stringMatching(/^policy:/)]));
  });
  it("routes in an experiment arm only, and a full-tier run refuses it", () => {
    checkRouting(form, { routing_format: 2, tier: "provisional", experiment_arm: true });
    expect(() => checkRouting(form, { routing_format: 2, tier: "provisional", experiment_arm: false })).toThrow("experiment arm");
    expect(() => checkRouting(form, { routing_format: 2, tier: "full", experiment_arm: true })).toThrow("tier");
    expect(routingView(form).admitted.size).toBeGreaterThan(0);
  });
});
