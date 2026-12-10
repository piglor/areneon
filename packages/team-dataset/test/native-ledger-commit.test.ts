import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { PINNED_NINJASK_COMMIT } from "../../showdown-bridge/src/ninjask-pin.ts";

// Always runs (no engine, no build): the committed ledger of the native probe names the commit of the vendored fork, so a
// bump of `vendor/ninjask` without a new fresh corpus and ledger fails here instead of leaving an admission of other code.
const LEDGER = new URL("../../../config/backends/gen9championsvgc2026regmc.native-probe.admission.jsonl", import.meta.url);
const REPORT = new URL("../../../config/backends/gen9championsvgc2026regmc.native-probe.admission-report.json", import.meta.url);
const ROOT = new URL("../../../", import.meta.url).pathname;

describe("the committed native-probe ledger", () => {
  const header = JSON.parse(readFileSync(LEDGER, "utf8").split("\n")[0] as string) as { header: { backend: { backend_commit: string; kind: string } } };

  it("is for the vendored fork's commit", () => {
    const tree = execFileSync("git", ["ls-tree", "HEAD", "vendor/ninjask"], { cwd: ROOT, encoding: "utf8" });
    const gitlink = /^160000 commit ([0-9a-f]{40})\t/.exec(tree)?.[1];
    expect(gitlink).toMatch(/^[0-9a-f]{40}$/);
    expect(header.header.backend.kind).toBe("native-probe");
    expect(header.header.backend.backend_commit).toBe(gitlink);
    expect(PINNED_NINJASK_COMMIT).toBe(gitlink);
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
