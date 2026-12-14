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
  it("is the same delta whether the unchanged entities are the root's own objects or equal copies of them", async () => {
    const report = await reportOf(root, 2, 1, "differs");
    const revised = withCorpus(root, report.tally);
    const shared = ledgerDelta(root, revised);
    const copied = ledgerDelta(root, structuredClone(revised));
    expect(shared).not.toBeNull();
    expect(JSON.stringify(copied)).toBe(JSON.stringify(shared));
  });
  it("finds an entity changed in any field, and takes a reordering of keys for no change", async () => {
    const report = await reportOf(root, 2, 1, "differs");
    const revised = withCorpus(root, report.tally);
    const reordered = structuredClone(revised);
    reordered.entities = reordered.entities.map((entity) => Object.fromEntries(Object.entries(entity).reverse()) as typeof entity);
    expect(ledgerDelta(root, reordered)?.entities.map((entity) => entity.id)).toEqual(ledgerDelta(root, revised)?.entities.map((entity) => entity.id));
    const touched = structuredClone(revised);
    const changed = new Set(ledgerDelta(root, revised)?.entities.map((entity) => entity.id));
    const untouched = touched.entities.find((entity) => !changed.has(entity.id)) as unknown as { [key: string]: unknown };
    untouched.note = [1, { deeper: true }];
    expect(ledgerDelta(root, touched)?.entities.length).toBe(changed.size + 1);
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
