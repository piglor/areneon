import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { AdmissionError, admissionHash, MIN_FRESH_ITEMS, readAdmissionLines } from "@areneon/differential";
import { ACTIVE_FORMAT, nativeLedgerPath, PINNED_SHOWDOWN_COMMIT } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { PINNED_NINJASK_COMMIT } from "../../showdown-bridge/src/ninjask-pin.ts";

// Always runs (no engine, no build): the committed ledger of the native probe was built by a campaign on Actions at the live fork (open-sheet channels)
// and the live Showdown pin. A fork bump needs a campaign at the new fork, committed beside this one: the router's reader refuses a ledger of another fork
// (`readProbeLedger` checks the fork commit). The ledger of the fork before (b50684fa) and of the pins before (fork 10f88a12, Showdown 7244fe8e) stay beside it
// unchanged as history, and the readers refuse it: every query routes to the engine, nothing is admitted from it.
const LEDGER = new URL(`../../../${nativeLedgerPath(ACTIVE_FORMAT, "probe-ledger")}`, import.meta.url);
const REPORT = new URL(`../../../${nativeLedgerPath(ACTIVE_FORMAT, "probe-report")}`, import.meta.url);
const HISTORY = new URL("../../../config/backends/gen9championsvgc2026regmc.native-probe.admission.jsonl", import.meta.url);
const ROOT = new URL("../../../", import.meta.url).pathname;
const HISTORY_FORK = "10f88a127830f30d96995f2f7cd431b4658529be";
const HISTORY_SHOWDOWN = "7244fe8e28fa8bc4d0809ae30d183c608b62bb2b";

describe("the committed native-probe ledger", () => {
  const text = readFileSync(LEDGER, "utf8");
  const header = JSON.parse(text.split("\n")[0] as string) as { header: { backend: { backend_commit: string; backend_format: number; kind: string }; showdown_commit?: string } };
  const gitlink = (path: string): string | undefined => /^160000 commit ([0-9a-f]{40})\t/.exec(execFileSync("git", ["ls-tree", "HEAD", path], { cwd: ROOT, encoding: "utf8" }))?.[1];

  it("is for the live fork commit and the Showdown pin of the gitlink", () => {
    expect(header.header.backend.kind).toBe("native-probe");
    expect(header.header.backend.backend_commit).toBe(PINNED_NINJASK_COMMIT);
    expect(gitlink("vendor/ninjask")).toBe(PINNED_NINJASK_COMMIT);
    expect(gitlink("vendor/pokemon-showdown")).toBe(PINNED_SHOWDOWN_COMMIT);
    expect(header.header.showdown_commit).toBe(PINNED_SHOWDOWN_COMMIT);
  });

  it("is read at the live Showdown pin, and refused at the one before", () => {
    // `readProbeLedger` (the router's reader, native-probe-route.ts) reads through `readAdmissionLines` for the engine's pin first.
    const ledger = readAdmissionLines(text, { showdown_commit: PINNED_SHOWDOWN_COMMIT });
    expect(ledger.backend.backend_commit).toBe(PINNED_NINJASK_COMMIT);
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
    const ledger = readAdmissionLines(text, { showdown_commit: PINNED_SHOWDOWN_COMMIT });
    expect(report.fresh.answered).toBe(ledger.corpora.find((c) => c.kind === "fresh")?.distinct_items);
    expect(report.fresh.answered).toBeGreaterThanOrEqual(MIN_FRESH_ITEMS["mechanics-query"]);
    expect(report.admission_hash).toBe(admissionHash(ledger));
    // A difference keeps the ledger valid but revokes every entity present at it (docs/architecture/differential.md). This one has none,
    // so nothing is revoked. It holds the kinds the damage feature sets ask, and no `move_outcome`: such a query goes to the pinned probe.
    const entities = lines.flatMap((l) => (l.entity === undefined ? [] : [l.entity as { id: string; admitted: boolean; counts: { differing: number }[] }]));
    const revoked = lines.flatMap((l) => (l.revoked === undefined ? [] : [(l.revoked as { id: string }).id]));
    const differing = entities.filter((e) => e.counts.some((c) => c.differing > 0));
    for (const e of differing) expect(e.admitted, e.id).toBe(false);
    expect(report.fresh.differences === 0).toBe(report.revoked === 0);
    expect(report.fresh.differences).toBe(0);
    expect(differing).toHaveLength(0);
    expect(report.revoked).toBe(0);
    expect(revoked).toHaveLength(0);
    for (const kind of ["kind:damage", "kind:speed_order", "kind:stats"]) expect(entities.find((e) => e.id === kind)?.admitted, kind).toBe(true);
    expect(entities.find((e) => e.id === "move:revivalblessing")?.admitted).not.toBe(false);
  });
});

describe("the committed probe ledger, for the damage features", () => {
  const report = JSON.parse(readFileSync(REPORT, "utf8")) as {
    admission_hash: string;
    corpus: { feature_sets: string[] };
    revoked: number;
    fresh: { differences: number; count_mismatches: number; answered: number };
  };
  const ledger = readAdmissionLines(readFileSync(LEDGER, "utf8"), { showdown_commit: PINNED_SHOWDOWN_COMMIT });

  it("is of the live fork, and its report is of it and of the damage feature sets", () => {
    expect(ledger.backend).toMatchObject({ kind: "native-probe", backend_commit: PINNED_NINJASK_COMMIT });
    expect(report.admission_hash).toBe(admissionHash(ledger));
    expect(report.corpus.feature_sets).toEqual(["probe-damage/2", "probe-damage/4", "probe-damage-sheet/1"]);
  });

  it("has 2,400,000 fresh queries without a difference, and nothing revoked", () => {
    expect(report.fresh).toMatchObject({ answered: 2_400_000, differences: 0, count_mismatches: 0 });
    expect(report.revoked).toBe(0);
    expect(ledger.revoked).toHaveLength(0);
  });

  it("admits the query kinds of the damage features and no other", () => {
    const kinds = ledger.entities.filter((e) => e.id.startsWith("kind:")).map((e) => [e.id, e.admitted]);
    expect(kinds.sort()).toEqual([["kind:damage", true], ["kind:damage_hit_steps", true], ["kind:speed_order", true], ["kind:stats", true]]);
  });
});
