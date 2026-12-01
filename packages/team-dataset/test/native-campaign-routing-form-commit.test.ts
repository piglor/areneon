import { readFileSync } from "node:fs";
import { checkRouting, readRoutingForm, routingView } from "@areneon/differential";
import { PINNED_SHOWDOWN_COMMIT } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { PINNED_NINJASK_COMMIT } from "../../showdown-bridge/src/ninjask-pin.ts";
import { assetLocation } from "../src/native-campaign-ledger-asset.ts";

// Always runs (no engine, no build, no download): the committed routing form of the provisional native-battle ledger (ADR-031 erratum
// E31-1, item 6) is for the vendored fork's commit, names the full ledger by the hash of its report, and routes as an experiment arm.
// The full ledger is a Release asset: `native-campaign-ledger-asset-cli.test.ts` holds the writer, the reader and the hash check.
const DIR = new URL("../../../config/backends/", import.meta.url);
const FORM = new URL("gen9championsvgc2026regmc.native-battle.routing.jsonl", DIR);
const REPORT = new URL("gen9championsvgc2026regmc.native-battle.admission-report.json", DIR);

describe("the committed routing form of the provisional native-battle ledger", () => {
  const form = readRoutingForm(readFileSync(FORM, "utf8"), { showdown_commit: PINNED_SHOWDOWN_COMMIT });
  const report = JSON.parse(readFileSync(REPORT, "utf8")) as { admission_hash: string; tier: string; fresh: { differences: number; battles: number } };

  // The form stays on its own ledger's fork commit (3b5315bc, the 20,000-battle provisional campaign) until the next ledger lands: a
  // ledger is evidence for the commit it was built at, and a bump of vendor/ninjask (7b5c35ef) does not make it evidence for the new
  // code. Nothing can use it for a run at another commit: the driver (`load_backend_ledger`) refuses a ledger whose backend commit is
  // not the run config's, and the run config names the pinned fork. The 200,000-battle full-tier ledger at the pinned commit replaces it.
  it("is for the fork commit its own campaign ran at, which is no longer the vendored one, and the report's ledger, at the provisional tier", () => {
    expect(form.backend.backend_commit).toBe("3b5315bc9193b0e66252a862395712b9dbdfd39a");
    expect(form.backend.backend_commit).not.toBe(PINNED_NINJASK_COMMIT);
    expect(form.admission_hash).toBe(report.admission_hash);
    expect(form.tier).toBe(report.tier);
    expect(form.tier).toBe("provisional");
    expect(report.fresh.differences).toBe(0);
    expect(report.fresh.battles).toBe(20_000);
  });
  it("serves entity routing in an experiment arm only", () => {
    checkRouting(form, { routing_format: 2, tier: "provisional", experiment_arm: true });
    expect(() => checkRouting(form, { routing_format: 2, tier: "provisional", experiment_arm: false })).toThrow("experiment arm");
    const view = routingView(form);
    expect(view.admitted.size).toBe(1112);
    expect([...view.pairs.values()].reduce((n, bs) => n + bs.length, 0)).toBe(163_558);
  });
  it("is small enough to commit: the full ledger lives in a Release asset named by the same hash", () => {
    expect(readFileSync(FORM).length).toBeLessThan(2 * 1024 * 1024);
    expect(assetLocation("gen9championsvgc2026regmc", form.admission_hash).name).toContain(form.admission_hash.slice(0, 12));
  });
});
