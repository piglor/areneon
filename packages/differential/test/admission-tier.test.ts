/* eslint-disable @typescript-eslint/no-explicit-any */
// The tiers of a battle-step ledger (ADR-031 section 2, ADR-028 section 5 as ADR-031 amends it, #1544 item 6): `tier`, per-corpus
// `battles` and the three `audits`, all inside `admission_hash`.
import { describe, expect, it } from "vitest";
import { AdmissionError, admissionHash, admissionLines, buildLedger, FRESH_BATTLES, readAdmissionLines, readBackendAdmission, withCorpus, type BackendAdmission } from "../src/index.ts";
import { BACKEND, corpus, FRESH, PIN, REGRESSION, tallyOf } from "./support.ts";

const AUDITS = ["1".repeat(64), "2".repeat(64), "3".repeat(64)];
const groups = [{ count: 30, entities: ["move:a", "kind:step"] }];
const fresh = (battles: number) => tallyOf({ ...FRESH, battles }, groups);
const build = (over: { tier?: "provisional" | "full"; audits?: string[]; battles?: number; level?: BackendAdmission["level"] } = {}): BackendAdmission =>
  buildLedger({ level: over.level ?? "battle-step", backend: BACKEND, showdown_commit: PIN, tier: "tier" in over ? over.tier : "provisional", audits: "audits" in over ? over.audits : AUDITS, tallies: [fresh(over.battles ?? 20_000)] });
const read = (value: unknown) => readBackendAdmission(value, { showdown_commit: PIN });
const doctor = (ledger: BackendAdmission, change: (copy: any) => void): unknown => {
  const copy = structuredClone(ledger) as any;
  change(copy);
  return copy;
};

describe("the minimum fresh battles per tier", () => {
  it("are 20,000 for provisional and 200,000 for full", () => {
    expect(FRESH_BATTLES).toEqual({ provisional: 20_000, full: 200_000 });
  });
  it("admit at 20,000 battles and three audits for provisional", () => {
    const ledger = build();
    expect(ledger.tier).toBe("provisional");
    expect(ledger.audits).toEqual(AUDITS);
    expect(ledger.corpora[0]?.battles).toBe(20_000);
    expect(ledger.entities.find((e) => e.id === "move:a")?.admitted).toBe(true);
  });
  it("admit nothing at 19,999 battles", () => {
    expect(build({ battles: 19_999 }).entities.every((e) => !e.admitted)).toBe(true);
  });
  it("admit nothing for full below 200,000 battles, and everything at 200,000", () => {
    expect(build({ tier: "full" }).entities.every((e) => !e.admitted)).toBe(true);
    expect(build({ tier: "full", battles: 200_000 }).entities.some((e) => e.admitted)).toBe(true);
  });
  it("admit nothing with fewer or more than three audits", () => {
    expect(build({ audits: AUDITS.slice(0, 2) }).entities.every((e) => !e.admitted)).toBe(true);
    expect(build({ audits: [...AUDITS, "4".repeat(64)] }).entities.every((e) => !e.admitted)).toBe(true);
  });
});

describe("the fields are in the hash and in the lines form", () => {
  it("changes admission_hash with the tier, the audits and the battles", () => {
    const base = admissionHash(build());
    expect(admissionHash(build({ battles: 20_001 }))).not.toBe(base);
    expect(admissionHash(build({ audits: ["1".repeat(64), "2".repeat(64), "4".repeat(64)] }))).not.toBe(base);
    expect(admissionHash(build({ tier: "full" }))).not.toBe(base);
  });
  it("round-trips through the lines form", () => {
    const ledger = build();
    expect(readAdmissionLines(admissionLines(ledger), { showdown_commit: PIN })).toEqual(ledger);
  });
  it("survives withCorpus (a shadow tally keeps tier and audits)", () => {
    const next = withCorpus(build(), tallyOf({ ...corpus("shadow-1", "shadow", "b".repeat(64)), battles: 64 }, [{ count: 100, entities: ["move:a", "kind:step"] }], false));
    expect(next.tier).toBe("provisional");
    expect(next.audits).toEqual(AUDITS);
    expect(next.corpora.find((c) => c.id === "shadow-1")?.battles).toBe(64);
  });
});

describe("reader rules", () => {
  it("read a well-formed battle-step ledger back unchanged", () => {
    const ledger = build();
    expect(read(ledger)).toEqual(ledger);
  });
  it("require a tier at the battle-step level", () => {
    expect(() => read(doctor(build(), (c) => delete c.tier))).toThrow("names its tier");
  });
  it("require battles on every corpus at the battle-step level", () => {
    expect(() => read(doctor(build(), (c) => delete c.corpora[0].battles))).toThrow("counts its battles");
  });
  it("refuse more battles than items", () => {
    expect(() => read(doctor(build(), (c) => (c.corpora[0].battles = c.corpora[0].items + 1)))).toThrow("at most one battle per item");
  });
  it("refuse a claimed admission below the tier's battles or without three audits", () => {
    expect(() => read(doctor(build({ battles: 19_999 }), (c) => (c.entities.find((e: any) => e.id === "move:a").admitted = true)))).toThrow("the tier's battles");
    expect(() => read(doctor(build({ audits: AUDITS.slice(0, 2) }), (c) => (c.entities.find((e: any) => e.id === "move:a").admitted = true)))).toThrow("the tier's battles");
  });
  it("refuse unsorted or repeated audits", () => {
    expect(() => read(doctor(build(), (c) => c.audits.reverse()))).toThrow("audits must be sorted");
    expect(() => read(doctor(build(), (c) => (c.audits[1] = c.audits[0])))).toThrow("audits must be sorted");
  });
  it("refuse tier, audits and battles on a mechanics-query ledger", () => {
    const query = buildLedger({ level: "mechanics-query", backend: BACKEND, showdown_commit: PIN, tallies: [tallyOf(FRESH, groups)] });
    expect(query.tier).toBeUndefined();
    expect(() => read({ ...query, tier: "provisional" })).toThrow("only a battle-step ledger");
    expect(() => read({ ...query, audits: AUDITS })).toThrow("only a battle-step ledger");
    expect(() => read(doctor(query, (c) => (c.corpora[0].battles = 5)))).toThrow("only a battle-step ledger");
  });
  it("refuse a tier outside the closed set", () => {
    expect(() => read(doctor(build(), (c) => (c.tier = "gold")))).toThrow(AdmissionError);
  });
  it("leave a mechanics-query ledger's hash as it was (no new key)", () => {
    const query = buildLedger({ level: "mechanics-query", backend: BACKEND, showdown_commit: PIN, tallies: [tallyOf(FRESH, groups), tallyOf(REGRESSION, groups, false)] });
    expect(Object.keys(query)).not.toContain("tier");
    expect(Object.keys(query)).not.toContain("audits");
    expect(Object.keys(query.corpora[0] as object)).not.toContain("battles");
  });
});
