import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { AdmissionError, readAdmissionLines } from "@areneon/differential";
import { PINNED_SHOWDOWN_COMMIT } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { PINNED_NINJASK_COMMIT } from "../../showdown-bridge/src/ninjask-pin.ts";

// Always runs (no engine, no build): the committed ledger of the native probe is history of the pins it was built at (fork 10f88a12,
// Showdown 7244fe8e). The Showdown pin moved to the fork 27c735b6 and the fork gitlink to 0f453037 (#1636), and no ledger is rebuilt in that
// pull request (a fresh corpus of 200,000 battles is a campaign), so the readers must refuse it: every query routes to the engine, nothing is
// admitted. A new ledger names the commits of the gitlinks again and takes the place of this test's expectations.
const LEDGER = new URL("../../../config/backends/gen9championsvgc2026regmc.native-probe.admission.jsonl", import.meta.url);
const REPORT = new URL("../../../config/backends/gen9championsvgc2026regmc.native-probe.admission-report.json", import.meta.url);
const ROOT = new URL("../../../", import.meta.url).pathname;
const LEDGER_FORK = "10f88a127830f30d96995f2f7cd431b4658529be";
const LEDGER_SHOWDOWN = "7244fe8e28fa8bc4d0809ae30d183c608b62bb2b";

describe("the committed native-probe ledger", () => {
  const text = readFileSync(LEDGER, "utf8");
  const header = JSON.parse(text.split("\n")[0] as string) as { header: { backend: { backend_commit: string; backend_format: number; kind: string }; showdown_commit?: string } };
  const gitlink = (path: string): string | undefined => /^160000 commit ([0-9a-f]{40})\t/.exec(execFileSync("git", ["ls-tree", "HEAD", path], { cwd: ROOT, encoding: "utf8" }))?.[1];

  it("is history: for the fork commit and the Showdown pin before #1636, not the gitlinks'", () => {
    expect(header.header.backend.kind).toBe("native-probe");
    expect(header.header.backend.backend_commit).toBe(LEDGER_FORK);
    expect(gitlink("vendor/ninjask")).toBe(PINNED_NINJASK_COMMIT);
    expect(gitlink("vendor/pokemon-showdown")).toBe(PINNED_SHOWDOWN_COMMIT);
    expect(PINNED_NINJASK_COMMIT).not.toBe(LEDGER_FORK);
    expect(PINNED_SHOWDOWN_COMMIT).not.toBe(LEDGER_SHOWDOWN);
  });

  it("is refused at the live Showdown pin and read at its own, so a native run routes nothing to the native probe from it", () => {
    // `readProbeLedger` (the router's reader, native-probe-route.ts) reads through `readAdmissionLines` for the engine's pin first.
    expect(() => readAdmissionLines(text, { showdown_commit: PINNED_SHOWDOWN_COMMIT })).toThrow(AdmissionError);
    expect(() => readAdmissionLines(text, { showdown_commit: PINNED_SHOWDOWN_COMMIT })).toThrow("another pinned engine");
    const ledger = readAdmissionLines(text, { showdown_commit: LEDGER_SHOWDOWN });
    expect(ledger.backend.backend_commit).toBe(LEDGER_FORK);
    expect(ledger.backend.backend_commit).not.toBe(PINNED_NINJASK_COMMIT);
  });

  it("has a report for the same ledger, and no entity seen at a difference is admitted", () => {
    const report = JSON.parse(readFileSync(REPORT, "utf8")) as { revoked: number; fresh: { differences: number; count_mismatches: number; answered: number } };
    const lines = readFileSync(LEDGER, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l) as Record<string, unknown>);
    expect(report.fresh.count_mismatches).toBe(0);
    expect(report.fresh.answered).toBeGreaterThanOrEqual(200000);
    // A difference keeps the ledger valid but revokes every entity present at it (docs/architecture/differential.md): the
    // 10f88a12 ledger has 4, all Revival Blessing move_outcome queries (#1638), and 36 revoked entities.
    const entities = lines.flatMap((l) => (l.entity === undefined ? [] : [l.entity as { id: string; admitted: boolean; counts: { differing: number }[] }]));
    const differing = entities.filter((e) => e.counts.some((c) => c.differing > 0));
    for (const e of differing) expect(e.admitted, e.id).toBe(false);
    expect(report.fresh.differences === 0).toBe(report.revoked === 0);
    expect(report.fresh.differences).toBe(4);
    expect(report.revoked).toBe(36);
    expect(entities.find((e) => e.id === "move:revivalblessing")?.admitted).toBe(false);
  });
});
