import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { AdmissionError, admissionHash, readAdmissionLines } from "@areneon/differential";
import { PINNED_SHOWDOWN_COMMIT } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { PINNED_NINJASK_COMMIT } from "../../showdown-bridge/src/ninjask-pin.ts";

// Always runs (no engine, no build): the committed ledger of the native probe was built by a 600,000-answer campaign at the fork b50684fa and
// Showdown 27c735b6 (#1656). The live fork has moved on since (open-sheet channels), so the ledger is history of that fork: the router's reader
// refuses it at the live fork (`readProbeLedger` checks the fork commit) until a campaign at the live fork is committed beside it. The ledger of the pins before (fork 10f88a12, Showdown 7244fe8e) stays beside it
// unchanged as history, and the readers refuse it: every query routes to the engine, nothing is admitted from it.
const LEDGER = new URL("../../../config/backends/gen9championsvgc2026regmc.native-probe.admission.27c735b6-b50684fa.jsonl", import.meta.url);
const REPORT = new URL("../../../config/backends/gen9championsvgc2026regmc.native-probe.admission-report.27c735b6-b50684fa.json", import.meta.url);
const HISTORY = new URL("../../../config/backends/gen9championsvgc2026regmc.native-probe.admission.jsonl", import.meta.url);
const ROOT = new URL("../../../", import.meta.url).pathname;
const HISTORY_FORK = "10f88a127830f30d96995f2f7cd431b4658529be";
const BUILT_AT_FORK = "b50684fa2cb9e9941bd5107bf05cdb96918be3c8";
const HISTORY_SHOWDOWN = "7244fe8e28fa8bc4d0809ae30d183c608b62bb2b";

describe("the committed native-probe ledger", () => {
  const text = readFileSync(LEDGER, "utf8");
  const header = JSON.parse(text.split("\n")[0] as string) as { header: { backend: { backend_commit: string; backend_format: number; kind: string }; showdown_commit?: string } };
  const gitlink = (path: string): string | undefined => /^160000 commit ([0-9a-f]{40})\t/.exec(execFileSync("git", ["ls-tree", "HEAD", path], { cwd: ROOT, encoding: "utf8" }))?.[1];

  it("is for the fork commit it was built at and the Showdown pin of the gitlink; the fork gitlink has moved on", () => {
    expect(header.header.backend.kind).toBe("native-probe");
    expect(header.header.backend.backend_commit).toBe(BUILT_AT_FORK);
    expect(BUILT_AT_FORK).not.toBe(PINNED_NINJASK_COMMIT);
    expect(gitlink("vendor/ninjask")).toBe(PINNED_NINJASK_COMMIT);
    expect(gitlink("vendor/pokemon-showdown")).toBe(PINNED_SHOWDOWN_COMMIT);
    expect(header.header.showdown_commit).toBe(PINNED_SHOWDOWN_COMMIT);
  });

  it("is read at the live Showdown pin, and refused at the one before", () => {
    // `readProbeLedger` (the router's reader, native-probe-route.ts) reads through `readAdmissionLines` for the engine's pin first.
    const ledger = readAdmissionLines(text, { showdown_commit: PINNED_SHOWDOWN_COMMIT });
    expect(ledger.backend.backend_commit).toBe(BUILT_AT_FORK);
    expect(() => readAdmissionLines(text, { showdown_commit: HISTORY_SHOWDOWN })).toThrow("another pinned engine");
  });

  it("keeps the ledger of the pins before #1636 as history: refused at the live pin, read at its own", () => {
    const history = readFileSync(HISTORY, "utf8");
    expect(() => readAdmissionLines(history, { showdown_commit: PINNED_SHOWDOWN_COMMIT })).toThrow(AdmissionError);
    expect(() => readAdmissionLines(history, { showdown_commit: PINNED_SHOWDOWN_COMMIT })).toThrow("another pinned engine");
    expect(readAdmissionLines(history, { showdown_commit: HISTORY_SHOWDOWN }).backend.backend_commit).toBe(HISTORY_FORK);
    expect(PINNED_NINJASK_COMMIT).not.toBe(HISTORY_FORK);
  });

  it("has a report for the same ledger, and no entity seen at a difference is admitted", () => {
    const report = JSON.parse(readFileSync(REPORT, "utf8")) as { admission_hash: string; revoked: number; fresh: { differences: number; count_mismatches: number; answered: number } };
    const lines = text.split("\n").filter(Boolean).map((l) => JSON.parse(l) as Record<string, unknown>);
    expect(report.fresh.count_mismatches).toBe(0);
    expect(report.fresh.answered).toBe(600_000);
    expect(report.admission_hash).toBe(admissionHash(readAdmissionLines(text, { showdown_commit: PINNED_SHOWDOWN_COMMIT })));
    // A difference keeps the ledger valid but revokes every entity present at it (docs/architecture/differential.md). The ledger of the fork
    // before had 14 differences, all move_outcome (#1656), and 59 revoked entities; this one, at the fork with the fix (b50684fa), has none,
    // so nothing is revoked and `kind:move_outcome` is admitted.
    const entities = lines.flatMap((l) => (l.entity === undefined ? [] : [l.entity as { id: string; admitted: boolean; counts: { differing: number }[] }]));
    const revoked = lines.flatMap((l) => (l.revoked === undefined ? [] : [(l.revoked as { id: string }).id]));
    const differing = entities.filter((e) => e.counts.some((c) => c.differing > 0));
    for (const e of differing) expect(e.admitted, e.id).toBe(false);
    expect(report.fresh.differences === 0).toBe(report.revoked === 0);
    expect(report.fresh.differences).toBe(0);
    expect(differing).toHaveLength(0);
    expect(report.revoked).toBe(0);
    expect(revoked).toHaveLength(0);
    expect(entities.find((e) => e.id === "kind:move_outcome")?.admitted).toBe(true);
    expect(entities.find((e) => e.id === "move:revivalblessing")?.admitted).not.toBe(false);
  });
});
