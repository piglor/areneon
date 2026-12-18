// The feature-set rebind's comparison (#1636): two pins' facts become the record, or the rule that failed is named.
import { describe, expect, it } from "vitest";
import { ACTIVE_FORMAT, ALLOWED_DIFFERING_FIELDS, featureSetHash, featureSetRebindSha256, readFeatureSetRebind } from "@areneon/showdown-bridge";
import type { PinFacts } from "../src/feature-set-rebind-facts.ts";
import { approveForTest, checkCommitted, compareFacts, differingFields, FeatureSetRebindVerifyError, recordFileName } from "../src/feature-set-rebind-verify.ts";

const hex = (c: string): string => c.repeat(64);
const identity = (commit: string, facts: string, sha: string) => ({ feature_set: "probe-outcome/1", mechanics_config_hash: hex("a"), version_manifest: { format_id: "f", showdown_commit: commit.repeat(40) }, history_facts_format: facts, history_facts_sha256: sha });
const decisions = (n: number, revived: number[] = []) => Array.from({ length: n }, (_, i) => ({ id: `random|b0.json|p1|${i}`, digest: hex("1"), revive: revived.includes(i) }));
const OLD_IDENTITY = identity("1", "history-facts/2", hex("5"));
const NEW_IDENTITY = identity("2", "history-facts/3", hex("6"));
const OLD_HASH = featureSetHash(OLD_IDENTITY as never);
const NEW_HASH = featureSetHash(NEW_IDENTITY as never);
function facts(commit: string, id: Record<string, unknown>, over: Partial<PinFacts> = {}): PinFacts {
  return {
    schema_version: 1,
    showdown_commit: commit.repeat(40),
    engine_data_hash: hex(commit),
    feature_set: "probe-outcome/1",
    named_hash: OLD_HASH,
    computed_hash: featureSetHash(id as never),
    identity: id,
    corpus: [{ id: "random", decisions: 20 }],
    corpus_digest: hex("c"),
    decisions: decisions(20, [4, 5]),
    ...over,
  };
}
const old = (over: Partial<PinFacts> = {}) => facts("1", OLD_IDENTITY, over);
const now = (over: Partial<PinFacts> = {}) => facts("2", NEW_IDENTITY, over);
const refuses = (a: PinFacts, b: PinFacts, text: string): void => expect(() => compareFacts(a, b, ACTIVE_FORMAT)).toThrow(new RegExp(text));

describe("compareFacts", () => {
  it("writes the record two pins prove, which the gate's reader accepts, with every difference declared and the control caught", () => {
    const newer = now({ decisions: decisions(20, [4, 5]).map((d, i) => (i === 4 ? { ...d, digest: hex("2") } : d)) });
    const record = compareFacts(old(), newer, ACTIVE_FORMAT);
    expect(readFeatureSetRebind(record).feature_set).toBe("probe-outcome/1");
    expect(record.identity.differing_fields).toEqual([...ALLOWED_DIFFERING_FIELDS]);
    expect(record.verification).toMatchObject({ decisions: 20, differing: 1, differing_share_ppm: 50000, differences: [{ decision: "random|b0.json|p1|4", old_digest: hex("1"), new_digest: hex("2") }], negative_control: { tampered: 3, tampered_caught: 3 } });
    expect(record.old.feature_set_hash).toBe(OLD_HASH);
    expect(record.new.feature_set_hash).toBe(NEW_HASH);
    expect(recordFileName(record)).toBe(`feature-set-rebind-${OLD_HASH.slice(0, 12)}-${NEW_HASH.slice(0, 12)}.json`);
    expect(compareFacts(old(), newer, ACTIVE_FORMAT)).toEqual(record);
  });
  it("writes a record with no difference when the rows are equal", () => {
    expect(compareFacts(old(), now(), ACTIVE_FORMAT).verification.differences).toEqual([]);
  });
  it("refuses an identity that differs in a field a pin may not change, and names it", () => {
    refuses(old(), facts("2", { ...NEW_IDENTITY, mechanics_config_hash: hex("9") }), "may not change: mechanics_config_hash");
    refuses(old(), facts("2", { ...NEW_IDENTITY, version_manifest: { format_id: "g", showdown_commit: "2".repeat(40) } }), "may not change: version_manifest.format_id");
    refuses(old(), facts("2", OLD_IDENTITY, { named_hash: OLD_HASH }), "no rebind is needed");
  });
  it("refuses a decision that differs without a revive in its channel", () => {
    refuses(old(), now({ decisions: decisions(20, [4, 5]).map((d, i) => (i === 9 ? { ...d, digest: hex("2") } : d)) }), "without a revive in its channel differs");
  });
  it("refuses facts that are not of one run config, one corpus, one set and two pins, or whose old pin does not hold the name", () => {
    refuses(old(), old(), "same Showdown commit");
    refuses(old({ named_hash: hex("7") }), now(), "different run configs");
    refuses(old({ computed_hash: hex("7") }), now(), "does not hash to the hash its facts state");
    refuses(old(), now({ computed_hash: hex("7") }), "does not hash to the hash its facts state");
    refuses(old({ named_hash: NEW_HASH }), now({ named_hash: NEW_HASH }), "does not compute the hash the run config names");
    refuses(old(), facts("2", OLD_IDENTITY), "no rebind is needed");
    refuses(old(), now({ corpus_digest: hex("d") }), "different corpora");
    refuses(old(), now({ feature_set: "probe-damage/2" }), "different feature sets");
    refuses(old(), now({ decisions: decisions(19), corpus: [{ id: "random", decisions: 19 }] }), "different numbers of decisions");
    refuses(old(), now({ decisions: decisions(20).map((d, i) => (i === 3 ? { ...d, id: "random|b9.json|p1|3" } : d)) }), "read different decisions");
    refuses(old({ schema_version: 2 as 1 }), now(), "schema version 1");
  });
  it("refuses a corpus with too few equal decisions to run the negative control", () => {
    const all = decisions(4, [0, 1, 2, 3]).map((d) => ({ ...d, digest: hex("2") }));
    refuses(old({ decisions: decisions(4, [0, 1, 2, 3]), corpus: [{ id: "random", decisions: 4 }] }), now({ decisions: all, corpus: [{ id: "random", decisions: 4 }] }), "too few equal decisions");
  });
  it("lists the leaf paths that differ", () => {
    expect(differingFields({ a: 1, b: { c: 2, d: 3 } }, { a: 1, b: { c: 2, d: 4 }, e: 1 })).toEqual(["b.d", "e"]);
  });
});

describe("the committed record and the test approval", () => {
  it("equals the verified one in everything but its approval", () => {
    const record = compareFacts(old(), now(), ACTIVE_FORMAT);
    expect(() => checkCommitted(record, { ...record, approval: { journal: 5, record_sha256: hex("0") } })).not.toThrow();
    expect(() => checkCommitted(record, { ...record, format_id: "x" })).toThrow(FeatureSetRebindVerifyError);
  });
  it("approves for a test only, binding the content", () => {
    const record = compareFacts(old(), now(), ACTIVE_FORMAT);
    const approved = approveForTest(record);
    expect(approved.approval).toEqual({ journal: 1, record_sha256: featureSetRebindSha256(record) });
  });
});

describe("the committed record (#1636)", () => {
  it("is well formed, names l1's old hash and this pin's, and carries the owner's approval (journal 24261)", async () => {
    const { readFileSync } = await import("node:fs");
    const { fileURLToPath } = await import("node:url");
    const path = fileURLToPath(new URL("../../../config/identity/feature-set-rebind-c0ba6961fb75-c1d5275b76d6.json", import.meta.url));
    const record = readFeatureSetRebind(JSON.parse(readFileSync(path, "utf8")));
    expect(record.old.feature_set_hash.startsWith("c0ba6961fb75")).toBe(true);
    expect(record.new.feature_set_hash.startsWith("c1d5275b76d6")).toBe(true);
    expect(record.identity.differing_fields).toEqual([...ALLOWED_DIFFERING_FIELDS]);
    expect(record.approval?.journal).toBe(24261);
    expect(record.approval?.record_sha256).toBe(featureSetRebindSha256(record));
  });
});
