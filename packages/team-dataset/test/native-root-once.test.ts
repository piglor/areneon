// The root ledger of a run is read, checked and canonicalised once by the process that plays all of the run's generations; a ledger that differs by one byte is read again in full.
import { admissionHash, AdmissionError, readBackendAdmission } from "@areneon/differential";
import { describe, expect, it } from "vitest";
import { entitiesOf, ledgerOf, traceNamed } from "../../native-engine-bridge/test/shadow-support.ts";
import { forgetRoot, readRootOnce } from "../src/native-run.ts";

const ledger = () => ledgerOf([{ count: 60, entities: entitiesOf(traceNamed("x")) }]);

describe("readRootOnce", () => {
  it("returns the same ledger a fresh read gives, and does not read the same text again", () => {
    forgetRoot();
    const root = ledger();
    const reads = readRootOnce.reads;
    const first = readRootOnce(structuredClone(root), root.showdown_commit);
    expect(first).toEqual(readBackendAdmission(structuredClone(root), { showdown_commit: root.showdown_commit }));
    expect(admissionHash(first)).toBe(admissionHash(root));
    const again = readRootOnce(structuredClone(root), root.showdown_commit);
    expect(again).toEqual(first);
    expect(readRootOnce.reads).toBe(reads + 1);
  });
  it("never hands out the held object itself: a caller that changes its copy changes nothing for the next generation", () => {
    forgetRoot();
    const root = ledger();
    const first = readRootOnce(structuredClone(root), root.showdown_commit);
    first.revoked.push({ id: "x", reason: "tampered" } as never);
    expect(readRootOnce(structuredClone(root), root.showdown_commit).revoked).toEqual(root.revoked);
  });
  it("refuses a ledger that differs by a byte or names another pin, with the reader's own error, and keeps nothing of it", () => {
    forgetRoot();
    const root = ledger();
    readRootOnce(structuredClone(root), root.showdown_commit);
    const changed = structuredClone(root);
    changed.showdown_commit = "f".repeat(40);
    expect(() => readRootOnce(changed, root.showdown_commit)).toThrow(AdmissionError);
    expect(() => readRootOnce(structuredClone(root), "e".repeat(40))).toThrow(AdmissionError);
    expect(readRootOnce(structuredClone(root), root.showdown_commit)).toEqual(root);
  });
  it("reads again after a restart: a new process holds nothing", () => {
    forgetRoot();
    const root = ledger();
    readRootOnce(structuredClone(root), root.showdown_commit);
    const reads = readRootOnce.reads;
    forgetRoot();
    readRootOnce(structuredClone(root), root.showdown_commit);
    expect(readRootOnce.reads).toBe(reads + 1);
  });
});
