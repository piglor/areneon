// The opponent_sheet reader rules, one rule at a time (ADR-027 section 2). The corpus samples hold the rules the TS and Python
// readers share (`samples.test.ts`, `tests/contracts/test_opponent_sheet.py`); this table holds the rest, on copies of the committed samples.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { SAMPLES_DIR } from "../src/samples.ts";
import { opponentSheetProblem, readOpponentSheet } from "../src/index.ts";

type Json = Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any
const sample = (name: string): Json => JSON.parse(readFileSync(`${SAMPLES_DIR}/v1/opponent-sheet/valid/${name}.json`, "utf8")) as Json;
const lead = (b: Json): Json => b.slots[0];

describe("every rule has its message", () => {
  it.each<[string, string, (b: Json) => void, string]>([
    ["belief", "an unknown field with an other_ppm", (b) => (lead(b).nature = { source: "unknown", entries: [], other_ppm: 5 }), "slot 0 nature: a field of source unknown has other_ppm 0"],
    ["belief", "an unknown move field with slots_known", (b) => (lead(b).moves = { source: "unknown", entries: [], slots_known: 2 }), "slot 0 moves: a field of source unknown has slots_known 0"],
    ["belief", "a predicted field with no entries", (b) => (lead(b).item = { source: "predicted", entries: [], other_ppm: 0 }), "slot 0 item: a field with a source other than unknown has entries"],
    ["belief", "entries over a million", (b) => (lead(b).ability = { source: "predicted", entries: [{ id: "a1", ppm: 600000 }, { id: "a2", ppm: 600000 }], other_ppm: 0 }), "slot 0 ability: the entries sum to more than 1000000 plus one per entry"],
    ["belief", "a null item id sorts last among equals", (b) => (lead(b).item = { source: "predicted", entries: [{ id: null, ppm: 500000 }, { id: "ix", ppm: 500000 }], other_ppm: 0 }), "slot 0 item: the entries must be sorted by ppm descending then id, and unique"],
    ["belief", "a revealed move field with three moves", (b) => (lead(b).moves = { source: "revealed", entries: ["a", "b", "c"].map((id) => ({ id, inclusion_ppm: 1000000 })), slots_known: 3 }), "slot 0 moves: a revealed move field has all four moves known"],
    ["belief", "unsorted moves", (b) => (lead(b).moves.entries = lead(b).moves.entries.slice().reverse()), "slot 0 moves: the entries must be sorted by ppm descending then id, and unique"],
    ["engine-sheet", "an engine-sheet brought_ppm that is revealed", (b) => ((lead(b).brought_source = "revealed"), (lead(b).brought_ppm = 1000000)), "slot 0: an engine-sheet block takes brought_ppm from the belief or leaves it unknown"],
    ["belief", "revealed with a ppm below a million", (b) => ((lead(b).brought_source = "revealed"), (lead(b).brought_ppm = 999999)), "slot 0: brought_ppm does not fit brought_source"],
  ])("%s block, %s", (name, _what, change, message) => {
    const block = sample(name);
    expect(opponentSheetProblem(block as never)).toBeNull();
    change(block);
    expect(opponentSheetProblem(block as never)).toBe(message);
  });

  it("accepts a sum a few ppm above a million (each entry is rounded alone)", () => {
    const block = sample("belief");
    lead(block).ability = { source: "predicted", entries: [{ id: "a1", ppm: 500001 }, { id: "a2", ppm: 500001 }], other_ppm: 0 };
    expect(opponentSheetProblem(block as never)).toBeNull();
  });

  it("readOpponentSheet returns a copy, not the caller's object", () => {
    const block = sample("belief");
    const read = readOpponentSheet(block);
    expect(read).toEqual(block);
    expect(read).not.toBe(block);
  });
});

describe("old values keep their bytes (ADR-008 section 3)", () => {
  // The digests of every PolicyQuery and TrainingExample sample that existed before the field, as hashes.json had them on main.
  const BEFORE: Record<string, string> = {
    "v1/training-example/valid/preview.json": "695e414a893d5d7d68d9a67224199ff18661e0167b1f5b90eb3ecf7eb06b69ac",
    "v1/training-example/valid/battle.json": "81cebb1509ed7d6fc72f171a0e238ebb9afd5dfa045be2c3d692d67268e5177a",
    "v1/training-example/valid/legacy-battle.json": "4f5b928ec05f40b4727870d3bc213193c1a90fdcfdb29afa8cb820575e3c5530",
    "v1/policy-query/valid/battle.json": "c107bc5b34bb3f12c76953f8028747def24fe2b7acfc2d3253f0c8ebde18b537",
    "v1/policy-query/valid/preview.json": "10ab0b050d3a90b9f2119a88390d5ab854e7a1c03443e2d259ed017425a255b5",
    "v1/policy-query/valid/battle-a2.json": "aad92ac4ac83ea9e317766b3fa53a02424bb149b7b303e4875f70c22fd4233fd",
    "v1/policy-query/valid/battle-tempered.json": "b9bfc15847c08dca1d73a5c732218add1974a5fffa498d481f8840a70afcab22",
    "v1/policy-query/valid/battle-threshold.json": "161e845d1db2693bb0b9f2d3d5e66887592f9df0ad5f46eaa5c036d84a8939c9",
    "v1/policy-query/valid/battle-features.json": "b53e7fac97960532e64ade6140ffd09b11b816144d70a0eeeb3688f8f404bb2a",
    "v1/policy-query/valid/preview-features.json": "b5cb076bfc74fa343675124a1d84dfd65cbee3d69967e572c7597e1272651ff3",
    "v1/policy-query/valid/battle-features-2.json": "ac1faeff5b4c6fc1c9c927723c943c43509937af2f0a7094929f0cf54ceec9c7",
    "v1/policy-query/valid/preview-features-2.json": "e6db748084f5ed2b7b332f5eb7a863805e9222b885eaea33737322da7eb6fe83",
    "v1/training-example/valid/battle-features-2.json": "260559baedb739ee0697d3dd5fcff993f1d31b3570242f817ffd3e2a9c655407",
    "v1/training-example/valid/battle-features.json": "10326ca392d22369c5f10ed1c2fc78cf448e56ae8b204dd2607932eced065f75",
    "v1/policy-query/valid/battle-evaluate.json": "3eb40fcae3ed56824fd017f07e3e1ce7306c3eb49928c6e264bfafc1f7e8a408",
    "v1/policy-query/valid/preview-evaluate.json": "bfa6d307fd23352045bd1aa98dc39e7dc617b767fc8fdd90df13bb7b655d29ef",
    "v1/policy-query/valid/battle-features-evaluate.json": "9539cb95b7634e3184f87d449df3176cba0b3bb2d3ab7c334ebcb62d3cf6bf02",
  };
  it("pins the digests of the samples that predate opponent_sheet, and none of them carries it", () => {
    const hashes = JSON.parse(readFileSync(`${SAMPLES_DIR}/hashes.json`, "utf8")) as Record<string, string>;
    for (const [file, digest] of Object.entries(BEFORE)) {
      expect(hashes[file], file).toBe(digest);
      expect("opponent_sheet" in (JSON.parse(readFileSync(`${SAMPLES_DIR}/${file}`, "utf8")) as object), file).toBe(false);
    }
  });
});
