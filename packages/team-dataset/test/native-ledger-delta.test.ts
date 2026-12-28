// The ledger in force after run-time revocations, as a delta from the root ledger (N7 S8): what a resumed run needs to rebuild the
// standing, since the event log holds only the hash of each revised ledger.
import { admissionHash, type BackendAdmission } from "@areneon/differential";
import { describe, expect, it } from "vitest";
import { BACKEND, ledgerOf, reportOf } from "../../native-engine-bridge/test/shadow-support.ts";
import { applyLedgerDelta, ledgerDelta } from "../src/native-ledger-delta.ts";
import { withCorpus } from "@areneon/differential";
import { newStanding } from "@areneon/native-engine-bridge";

describe("the ledger delta", () => {
  const root: BackendAdmission = ledgerOf([{ count: 60, entities: ["species:x", "ability:p"] }, { count: 60, entities: ["ability:q", "species:x"] }]);
  it("is null for the root itself", () => {
    expect(ledgerDelta(root, root)).toBeNull();
    expect(ledgerDelta(root, structuredClone(root))).toBeNull(); // an equal ledger that is another object
  });
  it("rebuilds a revised ledger exactly: the same admission hash", async () => {
    const report = await reportOf(root, 2, 1, "differs");
    const revised = withCorpus(root, report.tally);
    expect(admissionHash(revised)).not.toBe(admissionHash(root));
    const delta = ledgerDelta(root, revised);
    expect(delta).not.toBeNull();
    const rebuilt = applyLedgerDelta(root, JSON.parse(JSON.stringify(delta)));
    expect(admissionHash(rebuilt)).toBe(admissionHash(revised));
    expect(newStanding(rebuilt).ledger.revoked.length).toBeGreaterThan(0);
  });
  it("reports the pairs that fell out, and none when the pairs are as they were (the same list, a reordered one or a shorter one)", async () => {
    const report = await reportOf(root, 2, 1, "differs");
    const revised = withCorpus(root, report.tally);
    expect(ledgerDelta(root, { ...revised, pairs: [...root.pairs] })?.pairs_removed ?? []).toEqual([]);
    const reversed = { ...revised, pairs: [...root.pairs].reverse() };
    expect(ledgerDelta(root, reversed)?.pairs_removed ?? []).toEqual([]);
    expect(root.pairs.length).toBeGreaterThan(0);
    const dropped = { ...revised, pairs: root.pairs.slice(1) };
    expect(ledgerDelta(root, dropped)?.pairs_removed).toEqual([[root.pairs[0]?.a, root.pairs[0]?.b]]);
  });
  it("gives another ledger for another root, which the log's hash then refuses", async () => {
    const report = await reportOf(root, 2, 1, "differs");
    const revised = withCorpus(root, report.tally);
    const delta = JSON.parse(JSON.stringify(ledgerDelta(root, revised)));
    const other = ledgerOf([{ count: 61, entities: ["species:y"] }]);
    let rebuilt: BackendAdmission | null = null;
    try {
      rebuilt = applyLedgerDelta(other, delta);
    } catch {
      // the reader refused it
    }
    if (rebuilt !== null) expect(admissionHash(rebuilt)).not.toBe(admissionHash(revised));
    expect(BACKEND.kind).toBe("native-battle");
  });
});
