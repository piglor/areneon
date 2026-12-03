import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { ASSUMED_NAMES_FILE, AssumedNamesError, assumedSetNamesHash, exportAssumedSetNames } from "../src/assumed-set-names.ts";
import { loadEngine } from "../src/engine.ts";
import { GOLDEN_DIR, goldenTeamVocabulary } from "../src/golden.ts";
import { teamVocabularyHash } from "../src/team-vocabulary.ts";

describe("the assumed-set names table", () => {
  const vocabulary = goldenTeamVocabulary();
  const committed = JSON.parse(readFileSync(join(GOLDEN_DIR, ASSUMED_NAMES_FILE), "utf8")) as ReturnType<typeof exportAssumedSetNames>;

  it("is what the pinned engine exports (byte for byte)", () => {
    const fresh = exportAssumedSetNames(loadEngine(), vocabulary);
    expect(`${JSON.stringify(fresh)}\n`).toBe(readFileSync(join(GOLDEN_DIR, ASSUMED_NAMES_FILE), "utf8"));
  });

  it("names the vocabulary it was built against and is sorted by id", () => {
    expect(committed.vocabulary_hash).toBe(teamVocabularyHash(vocabulary));
    for (const table of [committed.species, committed.abilities, committed.moves, committed.items]) {
      const ids = table.map((e) => e.id);
      expect(ids).toEqual([...ids].sort());
      expect(new Set(ids).size).toBe(ids.length);
    }
    expect(committed.ivs).toEqual([31, 31, 31, 31, 31, 31]);
  });

  it("covers every roster species, ability and move", () => {
    const has = (table: { id: string }[]) => new Set(table.map((e) => e.id));
    const [species, abilities, moves] = [has(committed.species), has(committed.abilities), has(committed.moves)];
    for (const entry of vocabulary.roster) {
      expect(species.has(entry.id)).toBe(true);
      for (const id of entry.abilities) expect(abilities.has(id)).toBe(true);
      for (const id of entry.moves) expect(moves.has(id)).toBe(true);
    }
  });

  it("refuses an id the engine does not know, or knows under another id", () => {
    const engine = loadEngine();
    const [first] = vocabulary.roster;
    if (first === undefined) throw new Error("no roster");
    const unknown = { ...vocabulary, roster: [{ ...first, id: "notaspeciesatall" }] };
    expect(() => exportAssumedSetNames(engine, unknown)).toThrow(AssumedNamesError);
    const badMove = { ...vocabulary, roster: [{ ...first, moves: ["notamoveatall"] as [string, ...string[]] }] };
    expect(() => exportAssumedSetNames(engine, badMove)).toThrow(/does not know a moves id/);
    // A spelling the engine resolves to another id is refused too (the table keys by exact id).
    const respelled = { ...vocabulary, roster: [{ ...first, id: first.id.toUpperCase() }] };
    expect(() => exportAssumedSetNames(engine, respelled)).toThrow(AssumedNamesError);
  });

  it("hashes to a stable digest that changes with any name", () => {
    const hash = assumedSetNamesHash(committed);
    expect(hash).toMatch(/^[0-9a-f]{64}$/);
    expect(assumedSetNamesHash(committed)).toBe(hash);
    const [head, ...rest] = committed.species;
    if (head === undefined) throw new Error("no species");
    const changed = { ...committed, species: [{ ...head, name: "Other" }, ...rest] };
    expect(assumedSetNamesHash(changed)).not.toBe(hash);
  });
});
