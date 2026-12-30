/* eslint-disable @typescript-eslint/no-explicit-any */
// The tiers of a battle-step ledger (ADR-031 section 2, ADR-028 section 5 as ADR-031 amends it, #1544 item 6): `tier`, per-corpus
// `battles` and the three `audits`, all inside `admission_hash`.
import { describe, expect, it } from "vitest";
import { AdmissionError, admissionHash, admissionLines, buildLedger, checkRouting, FRESH_BATTLES, readAdmissionLines, readBackendAdmission, checkRoutingForm, readRoutingForm, routingForm, routingFormLines, verifyLedger, withCorpus, type BackendAdmission, type CorpusSpec, type CorpusTally } from "../src/index.ts";
import { BACKEND, corpus, FRESH, PIN, REGRESSION, tallyOf } from "./support.ts";

const AUDITS = ["1".repeat(64), "2".repeat(64), "3".repeat(64)];
const groups = [{ count: 30, entities: ["move:a", "kind:step"] }];
// The ledgers here differ in the fresh corpus's fields, not in its 200,000 items: the items are counted once, and buildLedger only
// reads them.
const items = tallyOf(FRESH, groups);
const freshWith = (fields: Partial<CorpusSpec>): CorpusTally => ({ ...items, spec: { ...FRESH, ...fields } });
const fresh = (battles: number): CorpusTally => freshWith({ battles });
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

describe("what a ledger was made with", () => {
  const made_with = { sources_sha256: "6".repeat(64), builds: ["7".repeat(64), "8".repeat(64)] as [string, ...string[]] };
  const tallies = () => [freshWith({ battles: 20_000 })];
  const ledgerOf = (made?: typeof made_with) => buildLedger({ level: "battle-step", backend: BACKEND, showdown_commit: PIN, tier: "provisional", audits: AUDITS, tallies: tallies(), ...(made === undefined ? {} : { made_with: made }) });
  it("is in the ledger, its hash, its lines and its routing form; absent keeps the bytes", () => {
    const ledger = ledgerOf(made_with);
    expect(ledger.made_with).toEqual(made_with);
    expect(ledgerOf()).not.toHaveProperty("made_with");
    expect(routingForm(ledgerOf())).not.toHaveProperty("made_with");
    expect(admissionHash(ledger)).not.toBe(admissionHash(ledgerOf()));
    expect(readAdmissionLines(admissionLines(ledger), { showdown_commit: PIN })).toEqual(ledger);
    verifyLedger(ledger, tallies());
    const form = routingForm(ledger);
    expect(form.made_with).toEqual(made_with);
    expect(readRoutingForm(routingFormLines(form), { showdown_commit: PIN })).toEqual(form);
    const { made_with: _hidden, ...silent } = form;
    expect(() => checkRoutingForm(silent, ledger)).toThrow("not the one the ledger gives");
    for (const wrong of [null, { ...made_with, more: 1 }, { ...made_with, sources_sha256: "x" }, { ...made_with, builds: [] }, { ...made_with, builds: "x" }, { ...made_with, builds: [1] }, { ...made_with, builds: [...made_with.builds].reverse() }]) expect(() => readRoutingForm(routingFormLines({ ...form, made_with: wrong } as never), { showdown_commit: PIN })).toThrow("the header's made_with");
  });
  it("goes only with a battle-step ledger, its builds sorted and unique", () => {
    const ledger = ledgerOf(made_with);
    expect(() => read(doctor(ledger, (c) => c.made_with.builds.reverse()))).toThrow("builds must be sorted and unique");
    expect(() => read(doctor(ledger, (c) => (c.made_with.builds = [])))).toThrow("invalid BackendAdmission");
    expect(() => buildLedger({ level: "mechanics-query", backend: BACKEND, showdown_commit: PIN, tallies: [], made_with })).toThrow("only a battle-step ledger");
  });
});

describe("a pair that missed a mark and was allowed by name", () => {
  const POLICY = `policy:${"a".repeat(64)}`;
  const exception = { policy_id: POLICY, test: "t3_distance_ppm" as const, needed_ppm: 200_000, found_ppm: 190_000, rule_sha256: "5".repeat(64), decision: "ADR-000 E1.1" };
  const full = (pair_exception?: typeof exception) =>
    buildLedger({ level: "battle-step", backend: BACKEND, showdown_commit: PIN, tier: "full", audits: AUDITS, tallies: [freshWith({ battles: 200_000, actor_mix: [POLICY, "uniform-all"] })], ...(pair_exception === undefined ? {} : { pair_exception }) });
  it("is in the ledger, its hash and its lines; absent keeps the bytes", () => {
    const ledger = full(exception);
    expect(ledger.pair_exception).toEqual(exception);
    expect(full()).not.toHaveProperty("pair_exception");
    expect(admissionHash(ledger)).not.toBe(admissionHash(full()));
    expect(readAdmissionLines(admissionLines(ledger), { showdown_commit: PIN })).toEqual(ledger);
    verifyLedger(ledger, [freshWith({ battles: 200_000, actor_mix: [POLICY, "uniform-all"] })]);
    expect(withCorpus(ledger, tallyOf({ ...REGRESSION, battles: 1 }, groups)).pair_exception).toEqual(exception);
  });
  it("is in the routing form, which is held to it", () => {
    const ledger = full(exception);
    const form = routingForm(ledger);
    expect(form.pair_exception).toEqual(exception);
    expect(readRoutingForm(routingFormLines(form), { showdown_commit: PIN })).toEqual(form);
    const { pair_exception: _hidden, ...silent } = form;
    expect(() => checkRoutingForm(silent, ledger)).toThrow("not the one the ledger gives");
    for (const wrong of [null, { ...exception, more: 1 }, { ...exception, found_ppm: 200_000 }, { ...exception, needed_ppm: "x" }, { ...exception, policy_id: 1 }]) expect(() => readRoutingForm(routingFormLines({ ...form, pair_exception: wrong } as never), { showdown_commit: PIN })).toThrow("the header's pair_exception");
  });
  it("goes only with a full ledger whose fresh corpus that pair played, below the mark", () => {
    const ledger = full(exception);
    expect(() => read(doctor(ledger, (c) => (c.tier = "provisional")))).toThrow("only a full battle-step ledger");
    expect(() => read(doctor(ledger, (c) => (c.corpora[0].actor_mix = ["uniform-all"])))).toThrow("the pair that played the fresh corpus");
    expect(() => read(doctor(ledger, (c) => (c.pair_exception.found_ppm = 200_000)))).toThrow("below the mark");
    expect(() => read(doctor(ledger, (c) => (c.pair_exception.test = "t2_games")))).toThrow("invalid BackendAdmission");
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
    const query = buildLedger({ level: "mechanics-query", backend: BACKEND, showdown_commit: PIN, tallies: [items] });
    expect(query.tier).toBeUndefined();
    expect(() => read({ ...query, tier: "provisional" })).toThrow("only a battle-step ledger");
    expect(() => read({ ...query, audits: AUDITS })).toThrow("only a battle-step ledger");
    expect(() => read(doctor(query, (c) => (c.corpora[0].battles = 5)))).toThrow("only a battle-step ledger");
  });
  it("refuse a tier outside the closed set", () => {
    expect(() => read(doctor(build(), (c) => (c.tier = "gold")))).toThrow(AdmissionError);
  });
  it("leave a mechanics-query ledger's hash as it was (no new key)", () => {
    const query = buildLedger({ level: "mechanics-query", backend: BACKEND, showdown_commit: PIN, tallies: [items, tallyOf(REGRESSION, groups, false)] });
    expect(Object.keys(query)).not.toContain("tier");
    expect(Object.keys(query)).not.toContain("audits");
    expect(Object.keys(query.corpora[0] as object)).not.toContain("battles");
  });
});

describe("actor_mix (ADR-031 erratum E31.1)", () => {
  const withMix = (mix: string[] | undefined, battles = 20_000, tier: "provisional" | "full" = "provisional"): BackendAdmission =>
    buildLedger({ level: "battle-step", backend: BACKEND, showdown_commit: PIN, tier, audits: AUDITS, tallies: [freshWith({ battles, ...(mix === undefined ? {} : { actor_mix: mix }) })] });
  it("is part of the corpus and of admission_hash; absent keeps today's bytes", () => {
    expect(withMix(["policy:" + "a".repeat(64), "uniform-all"]).corpora[0]?.actor_mix).toEqual(["policy:" + "a".repeat(64), "uniform-all"]);
    const absent = withMix(undefined);
    expect(absent.corpora[0]).not.toHaveProperty("actor_mix");
    expect(admissionHash(withMix(["uniform-all"]))).not.toBe(admissionHash(absent));
    expect(admissionHash(absent)).toBe(admissionHash(build()));
  });
  it("round-trips through the lines form", () => {
    const ledger = withMix(["random-legal@v1", "uniform-all"]);
    expect(readAdmissionLines(admissionLines(ledger), { showdown_commit: PIN })).toEqual(ledger);
  });
  it("must be sorted and unique, and only a battle-step corpus carries it", () => {
    expect(() => read(doctor(withMix(["b", "a"]), (c) => c))).toThrow("actor_mix must be sorted and unique");
    expect(() => read(doctor(withMix(["a", "a"]), (c) => c))).toThrow("actor_mix must be sorted and unique");
    const query = buildLedger({ level: "mechanics-query", backend: BACKEND, showdown_commit: PIN, tallies: [items] });
    expect(() => read(doctor(query, (c) => (c.corpora[0].actor_mix = ["a"])))).toThrow("only a battle-step ledger");
  });
});

describe("unplayable battles (#1539)", () => {
  const withUnplayable = (indices: number[] | undefined, battles = 20_000): BackendAdmission =>
    buildLedger({ level: "battle-step", backend: BACKEND, showdown_commit: PIN, tier: "provisional", audits: AUDITS, tallies: [freshWith({ battles, ...(indices === undefined ? {} : { unplayable: indices }) })] });
  it("are listed in the fresh corpus and in admission_hash; absent keeps today's bytes", () => {
    expect(withUnplayable([3, 17]).corpora[0]?.unplayable).toEqual([3, 17]);
    const absent = withUnplayable(undefined);
    expect(absent.corpora[0]).not.toHaveProperty("unplayable");
    expect(withUnplayable([]).corpora[0]).not.toHaveProperty("unplayable");
    expect(admissionHash(withUnplayable([3]))).not.toBe(admissionHash(withUnplayable([4])));
    expect(admissionHash(absent)).toBe(admissionHash(build()));
  });
  it("round-trip through the lines form", () => {
    const ledger = withUnplayable([0, 9]);
    expect(readAdmissionLines(admissionLines(ledger), { showdown_commit: PIN })).toEqual(ledger);
  });
  it("must be sorted and unique, and only a battle-step fresh corpus carries them", () => {
    expect(() => read(doctor(withUnplayable([5, 2]), (c) => c))).toThrow("unplayable must be sorted and unique");
    expect(() => read(doctor(withUnplayable([2, 2]), (c) => c))).toThrow("unplayable must be sorted and unique");
    const query = buildLedger({ level: "mechanics-query", backend: BACKEND, showdown_commit: PIN, tallies: [items] });
    expect(() => read(doctor(query, (c) => (c.corpora[0].unplayable = [1])))).toThrow("only a battle-step ledger");
    const regression = buildLedger({ level: "battle-step", backend: BACKEND, showdown_commit: PIN, tier: "provisional", audits: AUDITS, tallies: [fresh(20_000), tallyOf({ ...REGRESSION, battles: 5 }, groups)] });
    expect(() => read(doctor(regression, (c) => (c.corpora.find((x: any) => x.kind !== "fresh").unplayable = [1])))).toThrow("only the fresh corpus");
  });
  it("do not lower the tier: the tier counts the compared battles the corpus holds", () => {
    expect(withUnplayable([1], 19_999).entities.every((e) => !e.admitted)).toBe(true);
    expect(withUnplayable([1], 20_000).entities.some((e) => e.admitted)).toBe(true);
  });
});

describe("checkRouting: the routing policy a run declares against its ledger", () => {
  const learned = ["policy:" + "a".repeat(64), "uniform-all"];
  const full = (mix?: string[]): BackendAdmission => withTier("full", mix);
  const withTier = (tier: "provisional" | "full", mix?: string[]): BackendAdmission =>
    buildLedger({ level: "battle-step", backend: BACKEND, showdown_commit: PIN, tier, audits: AUDITS, tallies: [freshWith({ battles: tier === "full" ? 200_000 : 20_000, ...(mix === undefined ? {} : { actor_mix: mix }) })] });
  it("refuses a declared tier that is not the ledger's", () => {
    expect(() => checkRouting(withTier("provisional"), { routing_format: 1, tier: "full", experiment_arm: false })).toThrow("declares tier full");
    expect(() => checkRouting(full(), { routing_format: 1, tier: "provisional", experiment_arm: true })).toThrow("declares tier provisional");
  });
  it("takes format 1 at either tier", () => {
    checkRouting(withTier("provisional"), { routing_format: 1, tier: "provisional", experiment_arm: false });
    checkRouting(full(), { routing_format: 1, tier: "full", experiment_arm: false });
  });
  it("takes format 2 on a provisional ledger only in an experiment arm", () => {
    checkRouting(withTier("provisional"), { routing_format: 2, tier: "provisional", experiment_arm: true });
    expect(() => checkRouting(withTier("provisional"), { routing_format: 2, tier: "provisional", experiment_arm: false })).toThrow("experiment arm");
  });
  it("takes format 2 on a full ledger outside an arm only with a learned pair in the fresh corpus's actor_mix", () => {
    checkRouting(full(learned), { routing_format: 2, tier: "full", experiment_arm: false });
    for (const mix of [undefined, ["random-legal@v1", "uniform-all"]]) {
      expect(() => checkRouting(full(mix), { routing_format: 2, tier: "full", experiment_arm: false })).toThrow("learned pair");
    }
    checkRouting(full(["uniform-all"]), { routing_format: 2, tier: "full", experiment_arm: true });
  });
  it("refuses a query-level ledger", () => {
    const query = buildLedger({ level: "mechanics-query", backend: BACKEND, showdown_commit: PIN, tallies: [items] });
    expect(() => checkRouting(query, { routing_format: 1, tier: "full", experiment_arm: false })).toThrow("battle-step");
  });
});
