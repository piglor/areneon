import { mkdtempSync, mkdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { exportEngineData } from "../src/engine-data.ts";
import { loadEngine } from "../src/engine.ts";
import { GOLDEN_DIR, GOLDEN_FORMAT } from "../src/golden.ts";
import { exportTeamVocabulary, TEAM_VOCABULARY_FILE, type TeamVocabulary, teamVocabularyHash } from "../src/team-vocabulary.ts";
import { loadUnsupportedSet, readUnsupportedSet, restrictVocabulary, UNSUPPORTED_SET_FILE, UnsupportedSetError, type UnsupportedSet } from "../src/unsupported-set.ts";

const golden = JSON.parse(readFileSync(join(GOLDEN_DIR, TEAM_VOCABULARY_FILE), "utf8")) as TeamVocabulary;
const none = { species: [], items: [], moves: [], abilities: [] };
const record = (patch: Partial<UnsupportedSet>): UnsupportedSet => ({ schema_version: 1, format_id: GOLDEN_FORMAT, ...none, ...patch });

const mega = golden.roster.find((r) => r.required_item !== undefined) as TeamVocabulary["roster"][number];
const plain = golden.roster.find((r) => r.required_item === undefined && r.abilities.length > 1) as TeamVocabulary["roster"][number];

describe("the unsupported-set record", () => {
  it("reads a sound record and refuses every other shape", () => {
    const ok = { schema_version: 1, format_id: GOLDEN_FORMAT, ...none, items: ["leftovers"] };
    expect(readUnsupportedSet(ok, GOLDEN_FORMAT).items).toEqual(["leftovers"]);
    const refused: unknown[] = [
      null,
      [],
      { ...ok, extra: 1 },
      { ...ok, schema_version: 2 },
      { ...ok, format_id: "other" },
      { ...ok, items: "leftovers" },
      { ...ok, items: ["Leftovers"] },
      { ...ok, items: ["lifeorb", "leftovers"] },
      { ...ok, items: ["leftovers", "leftovers"] },
    ];
    for (const value of refused) expect(() => readUnsupportedSet(value, GOLDEN_FORMAT)).toThrow(UnsupportedSetError);
  });

  it("loads a format's record from the config tree, and none for a format without one", () => {
    const root = mkdtempSync(join(tmpdir(), "unsupported-"));
    expect(loadUnsupportedSet(GOLDEN_FORMAT, root)).toBeUndefined();
    mkdirSync(join(root, GOLDEN_FORMAT));
    writeFileSync(join(root, GOLDEN_FORMAT, UNSUPPORTED_SET_FILE), JSON.stringify(record({ items: ["leftovers"] })));
    expect(loadUnsupportedSet(GOLDEN_FORMAT, root)?.items).toEqual(["leftovers"]);
  });
});

describe("restrictVocabulary", () => {
  it("an empty record keeps every byte", () => {
    expect(restrictVocabulary(golden, record({}))).toEqual(golden);
  });

  it("drops items, species, a Mega whose stone is listed, and the moves and abilities of each entry", () => {
    const stone = mega.required_item as string;
    const dropMove = plain.moves[0] as string;
    const dropAbility = plain.abilities[0] as string;
    const species = golden.roster.find((r) => r.id !== mega.id && r.id !== plain.id) as TeamVocabulary["roster"][number];
    const out = restrictVocabulary(golden, record({ items: [stone], species: [species.id], moves: [dropMove], abilities: [dropAbility] }));
    expect(out.items).not.toContain(stone);
    expect(out.roster.find((r) => r.id === mega.id)).toBeUndefined();
    expect(out.roster.find((r) => r.id === species.id)).toBeUndefined();
    const kept = out.roster.find((r) => r.id === plain.id);
    expect(kept?.moves).not.toContain(dropMove);
    expect(kept?.abilities).not.toContain(dropAbility);
    expect(teamVocabularyHash(out)).not.toBe(teamVocabularyHash(golden));
  });

  it("drops an entry left with no ability or no move", () => {
    const only = golden.roster.find((r) => r.abilities.length === 1 && r.required_item === undefined) as TeamVocabulary["roster"][number];
    const out = restrictVocabulary(golden, record({ abilities: [only.abilities[0] as string] }));
    expect(out.roster.find((r) => r.id === only.id)).toBeUndefined();
  });

  it("refuses a listed id the vocabulary does not hold", () => {
    for (const patch of [{ species: ["nosuchspecies"] }, { items: ["nosuchitem"] }, { moves: ["nosuchmove"] }, { abilities: ["nosuchability"] }]) {
      expect(() => restrictVocabulary(golden, record(patch))).toThrow(UnsupportedSetError);
    }
  });
});

describe("exportTeamVocabulary with a record", () => {
  // One export: the unrestricted export is pinned to the golden bytes by team-vocabulary.test.ts, and each export validates every species and move.
  it("exports the restricted vocabulary with the record given: the golden one without the listed ids", () => {
    const engine = loadEngine();
    const table = exportEngineData(engine, GOLDEN_FORMAT);
    const given = record({ items: ["leftovers"] });
    const restricted = exportTeamVocabulary(engine, GOLDEN_FORMAT, table, given);
    expect(restricted.items).not.toContain("leftovers");
    expect(restricted.roster).toEqual(golden.roster);
    expect(restricted).toEqual(restrictVocabulary(golden, given));
  });
});
