// The NativeCheckResult reader (ADR-031 erratum E31.2, Check 2) on the corpus samples: the Python reader refuses the same ones with the
// same words (tests/contracts/test_native_check_result.py).
import { readFileSync, readdirSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { sha256Jcs } from "../src/hash.ts";
import { MAX_LISTED_DIFFERENCES, type NativeCheckResult, NativeCheckResultError, nativeCheckResultText, readNativeCheckResult, readNativeCheckResultText } from "../src/native-check-result.ts";

const SAMPLES = new URL("../../../fixtures/contracts/", import.meta.url);
const DIR = "v1/native-check-result";
const load = (path: string): never => JSON.parse(readFileSync(new URL(path, SAMPLES), "utf8")) as never;
const hashes = load("hashes.json") as Record<string, string>;
const names = (kind: string): string[] => readdirSync(new URL(`${DIR}/${kind}`, SAMPLES)).sort();

const READER_INVALID: Record<string, string> = {
  "battles-without-steps": "at least one compared step",
  "blocks-without-a-sheet": "only a model with a sheet_hash",
  "class-above-all-steps": "none with more steps",
  "classes-unsorted": "classes must be sorted",
  "difference-of-an-unplayable-battle": "has no difference",
  "difference-outside-the-range": "in the index range",
  "differences-not-listed": "must list the differing battles",
  "differences-unsorted": "sorted by index",
  "differing-without-entities": "differing_entities must be sorted and unique",
  "entities-unsorted": "differing_entities must be sorted and unique",
  "entities-without-a-difference": "differing_entities must be sorted and unique",
  "entity-in-more-battles-than-are-left": "no more than there are",
  "entity-in-more-battles-than-differ": "names differing battles of the result",
  "entity-of-a-battle-that-does-not-differ": "names differing battles of the result",
  "extra-steps-in-the-declared-range": "above declared_last_index",
  "first-difference-without-an-entity": "the first differing battle has a differing entity",
  "more-blocks-refused-than-read": "refuses no more than it read",
  "open-battles-without-a-format": "open battles name open_format_id",
  "range-descends": "must not descend",
  "range-not-filled": "must fill the index range",
  "two-differences-of-one-battle": "sorted by index",
};

describe("the result of the check with the run's own model", () => {
  it.each(names("valid"))("reads %s, its text and the corpus's digest", (file) => {
    const result = readNativeCheckResult(load(`${DIR}/valid/${file}`));
    expect(readNativeCheckResultText(nativeCheckResultText(result))).toEqual(result);
    expect(sha256Jcs(result as never)).toBe(hashes[`${DIR}/valid/${file}`]);
  });
  it.each(names("invalid"))("refuses %s by the schema", (file) => {
    expect(() => readNativeCheckResult(load(`${DIR}/invalid/${file}`))).toThrow("invalid NativeCheckResult");
  });
  it("lists every reader-invalid sample", () => {
    expect(names("reader-invalid")).toEqual(Object.keys(READER_INVALID).map((n) => `${n}.json`));
  });
  it.each(Object.entries(READER_INVALID))("refuses %s: %s", (name, message) => {
    const read = () => readNativeCheckResult(load(`${DIR}/reader-invalid/${name}.json`));
    expect(read).toThrow(NativeCheckResultError);
    expect(read).toThrow(message);
  });
  it("lists the first thousand differences and counts them all", () => {
    const result = load(`${DIR}/valid/no-difference.json`) as NativeCheckResult;
    const battles = MAX_LISTED_DIFFERENCES + 200;
    const many = (listed: number): unknown => ({
      ...result,
      corpus: { ...result.corpus, first_index: 0, declared_last_index: battles - 1, last_index: battles - 1 },
      closed: { battles, steps: battles },
      open: { battles: 0, steps: 0 },
      classes: [{ id: "redirection", steps: 3 }],
      unplayable: [],
      differing_battles: battles,
      differing_entities: [
        { id: "ability:intimidate", battles: 1, first_index: battles - 1 },
        { id: "species:incineroar", battles, first_index: 0 },
      ],
      differences: Array.from({ length: listed }, (_, index) => ({ index, step: 0, mode: "natural", kind: "state", seat: null })),
    });
    expect(readNativeCheckResult(many(MAX_LISTED_DIFFERENCES)).differing_battles).toBe(battles);
    expect(() => readNativeCheckResult(many(MAX_LISTED_DIFFERENCES - 1))).toThrow("must list the differing battles");
  });
  it("takes an entity first seen above the listed differences only from a list that was cut", () => {
    const result = load(`${DIR}/valid/differences.json`) as NativeCheckResult;
    const [first, second] = result.differing_entities as NativeCheckResult["differing_entities"];
    const late = { ...result, differing_entities: [{ ...first, first_index: 400_012 }, second] };
    expect(() => readNativeCheckResult(late)).toThrow("names differing battles of the result");
  });
  it("reads a cut list over the widest range there is, at once", () => {
    const result = load(`${DIR}/valid/no-difference.json`) as NativeCheckResult;
    const last = 2_147_483_647;
    const huge = (first_index: number, battles: number): unknown => ({
      ...result,
      corpus: { ...result.corpus, first_index: 1, declared_last_index: last, last_index: last },
      closed: { battles: last - 1, steps: last },
      open: { battles: 0, steps: 0 },
      classes: [{ id: "redirection", steps: 3 }],
      unplayable: [{ index: last, word: "pair-actor-forfeit" }],
      differing_battles: MAX_LISTED_DIFFERENCES + 5,
      differing_entities: [
        { id: "ability:intimidate", battles, first_index },
        { id: "species:incineroar", battles: MAX_LISTED_DIFFERENCES + 5, first_index: 1 },
      ],
      differences: Array.from({ length: MAX_LISTED_DIFFERENCES }, (_, index) => ({ index: index + 1, step: 0, mode: "natural", kind: "state", seat: null })),
    });
    expect(readNativeCheckResult(huge(last - 1, 5)).differing_entities).toHaveLength(2);
    expect(readNativeCheckResult(huge(1_000, 6)).differing_entities).toHaveLength(2);
    for (const [first, battles] of [[last - 1, 6], [last, 1], [1_000, 7]] as const) expect(() => readNativeCheckResult(huge(first, battles))).toThrow("no more than there are");
  });
  it("reads one canonical line and nothing else", () => {
    const text = nativeCheckResultText(load(`${DIR}/valid/no-difference.json`));
    for (const other of [text.trimEnd(), `${text}\n`, text.replace(",", ", ")]) expect(() => readNativeCheckResultText(other)).toThrow("not canonical");
    expect(() => readNativeCheckResultText("no json")).toThrow("not JSON");
  });
});
