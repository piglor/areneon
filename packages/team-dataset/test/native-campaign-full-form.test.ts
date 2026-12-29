import { readFileSync } from "node:fs";
import { checkRouting, readRoutingForm, routingView } from "@areneon/differential";
import { ACTIVE_FORMAT, NATIVE_LEDGER_SUFFIX, PINNED_SHOWDOWN_COMMIT } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { PINNED_NINJASK_COMMIT } from "../../showdown-bridge/src/ninjask-pin.ts";
import { loadNativeCheckRule } from "../src/native-check-rule.ts";

// Always runs (no engine, no build, no download): the committed routing form of the live fork's full-tier battle ledger, which a run
// outside an experiment names. Its learned pair missed one test and plays by the rule's exception, so the form has to say so.
const LEDGER = "d4a4fc6cf83a";
const file = (name: string, ext: string): string => readFileSync(new URL(`../../../config/backends/${ACTIVE_FORMAT}.native-battle.${name}.${NATIVE_LEDGER_SUFFIX}-${LEDGER}.${ext}`, import.meta.url), "utf8");
const form = readRoutingForm(file("routing", "jsonl"), { showdown_commit: PINNED_SHOWDOWN_COMMIT });
const report = JSON.parse(file("admission-report", "json")) as { admission_hash: string; tier: string; revoked: number; fresh: { differences: number; battles: number }; check_1: { met: boolean; floors: { id: string; met: boolean }[] } };

describe("the committed routing form of the full-tier battle ledger of the live fork", () => {
  it("is for the live fork and the report's ledger, at the full tier, with no difference", () => {
    expect(form.backend.backend_commit).toBe(PINNED_NINJASK_COMMIT);
    expect(form.admission_hash).toBe(report.admission_hash);
    expect(form.admission_hash.slice(0, 12)).toBe(LEDGER);
    expect([form.tier, report.tier]).toEqual(["full", "full"]);
    expect([report.fresh.differences, report.revoked]).toEqual([0, 0]);
    expect(report.fresh.battles).toBeGreaterThanOrEqual(200_000);
  });
  it("names the exception its pair played by, and the report calls that one test not met", () => {
    const { policy_id, found_ppm } = loadNativeCheckRule().pair_exception;
    expect(form.pair_exception).toMatchObject({ policy_id, found_ppm });
    expect(form.corpora.find((c) => c.kind === "fresh")?.actor_mix).toContain(policy_id);
    expect(report.check_1.met).toBe(false);
    expect(report.check_1.floors.filter((f) => !f.met).map((f) => f.id)).toEqual(["t3_distance_ppm"]);
  });
  it("routes games of a run that is no experiment", () => {
    checkRouting(form, { routing_format: 2, tier: "full", experiment_arm: false });
    expect(routingView(form).admitted.size).toBeGreaterThan(0);
  });
});
