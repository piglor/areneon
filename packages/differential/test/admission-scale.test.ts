// The ledger reader at the size of the provisional native-battle ledger (ADR-031 erratum E31-1, item 6): about 575,000 listed pairs,
// within the schema's maxItems and read in acceptable time (measured about 2 s on the real 70 MB ledger).
import { describe, expect, it } from "vitest";
import { AdmissionError, admissionHash, type BackendAdmission, freshSeed, readBackendAdmission } from "../src/admission.ts";
import { BACKEND, PIN } from "./support.ts";

function bigLedger(entities: number): BackendAdmission {
  const ids = Array.from({ length: entities }, (_, i) => `move:e${String(i).padStart(5, "0")}`);
  const fresh = { id: "fresh-x", kind: "fresh", seed: freshSeed(BACKEND), pool_hash: "9".repeat(64), content_hash: "8".repeat(64), tally_hash: "7".repeat(64), items: 200_000, distinct_items: 200_000, count_mismatches: 0, battles: 20_000 };
  const pairs: unknown[] = [];
  for (let i = 0; i < entities; i++) for (let j = i + 1; j < entities; j++) pairs.push({ a: ids[i], b: ids[j], co_present: 20, co_exercised: 10, co_equal: 10, admitted: true });
  return {
    schema_version: 1,
    data_class: "synthetic",
    rule: "admission/1",
    level: "battle-step",
    backend: BACKEND,
    showdown_commit: PIN,
    corpora: [fresh],
    entities: ids.map((id) => ({ id, admitted: true, counts: [{ corpus: "fresh-x", present: 100, exercised: 100, equal: 100, differing: 0 }], kinds: [] })),
    pairs,
    revoked: [],
    tier: "provisional",
    audits: ["1".repeat(64), "2".repeat(64), "3".repeat(64)],
  } as unknown as BackendAdmission;
}

describe("the reader at the provisional ledger's size", () => {
  it("reads and hashes a ledger of about 575,000 pairs in well under a minute", () => {
    const value = bigLedger(1073);
    expect(value.pairs.length).toBeGreaterThanOrEqual(575_000);
    const t0 = performance.now();
    const ledger = readBackendAdmission(value, { showdown_commit: PIN });
    const hash = admissionHash(ledger);
    expect(performance.now() - t0).toBeLessThan(30_000);
    expect(ledger.pairs.length).toBe(value.pairs.length);
    expect(hash).toMatch(/^[0-9a-f]{64}$/);
  }, 60_000);
});

describe("a ledger the reader returned", () => {
  it("is given back as it is, and is still refused for another pin", () => {
    const ledger = readBackendAdmission(bigLedger(3), { showdown_commit: PIN });
    expect(readBackendAdmission(ledger, { showdown_commit: PIN })).toBe(ledger);
    expect(() => readBackendAdmission(ledger, { showdown_commit: "e".repeat(40) })).toThrow(AdmissionError);
  });
  it("is copied and checked again when it is a copy: a changed copy is refused", () => {
    const ledger = readBackendAdmission(bigLedger(3), { showdown_commit: PIN });
    const copy = structuredClone(ledger);
    const again = readBackendAdmission(copy, { showdown_commit: PIN });
    expect(again).not.toBe(copy);
    expect(again).toEqual(ledger);
    (copy.entities[0] as { admitted: boolean }).admitted = false;
    expect(() => readBackendAdmission(copy, { showdown_commit: PIN })).toThrow(AdmissionError);
  });
  it("keeps its hash, and an object that can still change is hashed at every call", () => {
    const value = bigLedger(3);
    const ledger = readBackendAdmission(value, { showdown_commit: PIN });
    const hash = admissionHash(ledger);
    expect(admissionHash(ledger)).toBe(hash);
    expect(admissionHash(value)).toBe(hash);
    (value.corpora[0] as { seed: string }).seed = "another";
    expect(admissionHash(value)).not.toBe(hash);
  });
});
