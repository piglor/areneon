import { readFileSync } from "node:fs";
import { checkRouting, readRoutingForm, routingView } from "@areneon/differential";
import { PINNED_SHOWDOWN_COMMIT } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { PINNED_NINJASK_COMMIT } from "../../showdown-bridge/src/ninjask-pin.ts";
import { assetLocation } from "../src/native-campaign-ledger-asset.ts";

// Always runs (no engine, no build, no download): the committed routing forms of the full-tier native-battle ledgers of Regulation M-C
// (fork b50684fa, Showdown 27c735b6) name the full ledger by the hash of their report. They stay in `config/backends/` unchanged as
// history, bound to their own pins, and the reader refuses them at the live pin; the form of the live pins is read by
// `native-campaign-provisional-form.test.ts`. The form built at the pins before (fork 10f88a12, Showdown 7244fe8e) is history too. The full ledger is a Release asset: `native-campaign-ledger-asset-cli.test.ts` holds the
// writer, the reader and the hash check.
const DIR = new URL("../../../config/backends/", import.meta.url);
const M_C_PIN = "27c735b68cf257c2c0c2d369c098d6a35ce7bdfa";
const FORM = new URL("gen9championsvgc2026regmc.native-battle.routing.27c735b6-b50684fa-c50d7fe32bcd.jsonl", DIR);
const PREVIOUS_FORM = new URL("gen9championsvgc2026regmc.native-battle.routing.27c735b6-b50684fa.jsonl", DIR);
const REPORT = new URL("gen9championsvgc2026regmc.native-battle.admission-report.27c735b6-b50684fa-c50d7fe32bcd.json", DIR);
const HISTORY_FORM = new URL("gen9championsvgc2026regmc.native-battle.routing.jsonl", DIR);

describe("the committed routing forms of the full-tier native-battle ledgers of Regulation M-C (history)", () => {
  const HISTORY_SHOWDOWN = "7244fe8e28fa8bc4d0809ae30d183c608b62bb2b";
  const HISTORY_FORK = "10f88a127830f30d96995f2f7cd431b4658529be";
  const form = readRoutingForm(readFileSync(FORM, "utf8"), { showdown_commit: M_C_PIN });
  const report = JSON.parse(readFileSync(REPORT, "utf8")) as { admission_hash: string; tier: string; revoked: number; fresh: { differences: number; battles: number; first_differences: { battle_id: string }[] } };

  // The form is the 400,000-battle full-tier ledger's of the train-v1 pool (#1539, #1620), built at the fork commit of the gitlink with the
  // learned pair among the actors.
  it("is refused at the live pin and at the pin before: the history form of the fork and Showdown commits before #1636 is refused at the live pin, and read at its own", () => {
    expect(() => readRoutingForm(readFileSync(FORM, "utf8"), { showdown_commit: HISTORY_SHOWDOWN })).toThrow("another pinned engine");
    expect(() => readRoutingForm(readFileSync(FORM, "utf8"), { showdown_commit: PINNED_SHOWDOWN_COMMIT })).toThrow("another pinned engine");
    expect(() => readRoutingForm(readFileSync(HISTORY_FORM, "utf8"), { showdown_commit: PINNED_SHOWDOWN_COMMIT })).toThrow("another pinned engine");
    expect(readRoutingForm(readFileSync(HISTORY_FORM, "utf8"), { showdown_commit: HISTORY_SHOWDOWN }).backend.backend_commit).toBe(HISTORY_FORK);
    expect(PINNED_SHOWDOWN_COMMIT).not.toBe(HISTORY_SHOWDOWN);
    expect(PINNED_NINJASK_COMMIT).not.toBe(HISTORY_FORK);
  });
  it("is for the fork commit it was built at, the report's ledger, at the full tier, from a corpus that a learned pair played", () => {
    // built at fork b50684fa; the live fork has moved on (open-sheet channels), so the form is history of that fork until a campaign at the live fork is committed
    expect(form.backend.backend_commit).toBe("b50684fa2cb9e9941bd5107bf05cdb96918be3c8");
    expect(form.backend.backend_commit).not.toBe(PINNED_NINJASK_COMMIT);
    expect(form.admission_hash).toBe(report.admission_hash);
    expect(form.tier).toBe(report.tier);
    expect(form.tier).toBe("full");
    // No difference at the fork commit that carries every fix the train-v1 campaigns called for (#1620, #1636), so nothing is revoked.
    expect(report.fresh.differences).toBe(0);
    expect(report.fresh.first_differences).toEqual([]);
    expect(report.revoked).toBe(0);
    // battle 368427 cannot be played by the pair (pair-actor-forfeit): recorded unplayable, counted nowhere
    expect(report.fresh.battles).toBe(399_999);
    const fresh = form.corpora.find((c) => c.kind === "fresh");
    expect(fresh?.battles).toBe(399_999);
    expect(fresh?.actor_mix).toHaveLength(4);
    expect(fresh?.actor_mix?.filter((id) => id.startsWith("policy:"))).toHaveLength(1);
    expect(fresh?.actor_mix?.filter((id) => !id.startsWith("policy:"))).toEqual(["pending-first", "random-legal", "uniform-all"]);
  });
  it("serves entity routing at the full tier, in an experiment arm or not", () => {
    checkRouting(form, { routing_format: 2, tier: "full", experiment_arm: true });
    checkRouting(form, { routing_format: 2, tier: "full", experiment_arm: false });
    expect(() => checkRouting(form, { routing_format: 2, tier: "provisional", experiment_arm: true })).toThrow("tier");
    const view = routingView(form);
    expect(view.admitted.size).toBe(1369);
    expect([...view.pairs.values()].reduce((n, bs) => n + bs.length, 0)).toBe(21_299);
  });
  it("leaves the earlier ledger of the same pins in place as history: its own hash, the same pins", () => {
    const previous = readRoutingForm(readFileSync(PREVIOUS_FORM, "utf8"), { showdown_commit: M_C_PIN });
    expect(previous.admission_hash).toBe("005a1dcbed88c4ed7e57ec7f3d2e4ce983baea016d60e906a9bb41fbc9271820");
    expect(previous.admission_hash).not.toBe(form.admission_hash);
    expect(previous.backend.backend_commit).toBe(form.backend.backend_commit);
  });
  it("is small enough to commit: the full ledger lives in a Release asset named by the same hash", () => {
    expect(readFileSync(FORM).length).toBeLessThan(2 * 1024 * 1024);
    expect(assetLocation("gen9championsvgc2026regmc", form.admission_hash).name).toContain(form.admission_hash.slice(0, 12));
  });
});
