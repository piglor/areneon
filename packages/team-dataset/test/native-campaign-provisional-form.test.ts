import { readFileSync } from "node:fs";
import { checkRouting, readRoutingForm, routingView } from "@areneon/differential";
import { ACTIVE_FORMAT, nativeLedgerPath, PINNED_SHOWDOWN_COMMIT } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { PINNED_NINJASK_COMMIT } from "../../showdown-bridge/src/ninjask-pin.ts";

// Always runs (no engine, no build, no download): the committed routing form of the live fork's provisional (scripted-only) native-battle
// ledger. A provisional form routes entities in an experiment arm only, and a run that declares the full tier refuses it.
const ROOT = new URL("../../../", import.meta.url);
const form = readRoutingForm(readFileSync(new URL(nativeLedgerPath(ACTIVE_FORMAT, "battle-form"), ROOT), "utf8"), { showdown_commit: PINNED_SHOWDOWN_COMMIT });
const report = JSON.parse(readFileSync(new URL(nativeLedgerPath(ACTIVE_FORMAT, "battle-report"), ROOT), "utf8")) as { admission_hash: string; tier: string; revoked: number; fresh: { differences: number; battles: number } };

describe("the committed routing form of the provisional native-battle ledger of the live fork", () => {
  it("is for the live fork and the report's ledger, at the provisional tier, from scripted actors only", () => {
    expect(form.backend.backend_commit).toBe(PINNED_NINJASK_COMMIT);
    expect(form.admission_hash).toBe(report.admission_hash);
    expect(form.tier).toBe("provisional");
    expect(report.tier).toBe("provisional");
    expect(report.fresh.differences).toBe(0);
    expect(report.revoked).toBe(0);
    expect(report.fresh.battles).toBe(400_000);
    expect(form.corpora.find((c) => c.kind === "fresh")?.actor_mix ?? []).not.toEqual(expect.arrayContaining([expect.stringMatching(/^policy:/)]));
  });
  it("routes in an experiment arm only, and a full-tier run refuses it", () => {
    checkRouting(form, { routing_format: 2, tier: "provisional", experiment_arm: true });
    expect(() => checkRouting(form, { routing_format: 2, tier: "provisional", experiment_arm: false })).toThrow("experiment arm");
    expect(() => checkRouting(form, { routing_format: 2, tier: "full", experiment_arm: true })).toThrow("tier");
    expect(routingView(form).admitted.size).toBeGreaterThan(0);
  });
  // Commander (Tatsugiri and Dondozo) plays natively: the ledger's fresh corpus exercised it with no difference, so a team that holds
  // Commander Tatsugiri is admitted at the live pins and is not sent to Showdown for it.
  // Shadow Tag and the hidden forme Greninja-Bond have their evidence in the 400,000 fresh battles. Unadmitted are the Illusion entities
  // and the two moves only Zoroark has (the pool leaves Illusion teams out) and two volatiles that came up too rarely: fallen3 (Supreme
  // Overlord with three fallen allies) in 15 steps, item in 1, where the rule asks for 20. No difference stands behind any of them.
  it("leaves only the Illusion entities, Zoroark's two moves and two rare volatiles unadmitted", () => {
    const admitted = routingView(form).admitted;
    for (const id of ["ability:shadowtag", "species:greninjabond"]) expect(admitted.has(id), id).toBe(true);
    const rows = readFileSync(new URL(nativeLedgerPath(ACTIVE_FORMAT, "battle-form"), ROOT), "utf8").split("\n").filter((l) => l.startsWith('{"entity"')).map((l) => (JSON.parse(l) as { entity: { id: string; admitted: boolean; exercised: number } }).entity);
    expect(rows.filter((e) => !e.admitted).map((e) => [e.id, e.exercised])).toEqual([
      ["ability:illusion", 0], ["move:bittermalice", 0], ["move:nightdaze", 0], ["species:zoroark", 0], ["species:zoroarkhisui", 0],
      ["volatile:fallen3", 15], ["volatile:illusion", 0], ["volatile:item", 1],
    ]);
  });
  it("admits Commander: the ability, Tatsugiri and Dondozo", () => {
    const admitted = routingView(form).admitted;
    for (const id of ["ability:commander", "species:tatsugiri", "species:dondozo"]) expect(admitted.has(id), id).toBe(true);
  });
});
