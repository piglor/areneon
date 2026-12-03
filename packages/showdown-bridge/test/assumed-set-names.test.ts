import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { ASSUMED_NAMES_FILE, exportAssumedSetNames } from "../src/assumed-set-names.ts";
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
});
