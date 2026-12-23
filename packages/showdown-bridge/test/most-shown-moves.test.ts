// The most moves an opponent can have seen of one Pokemon in the active formats, from the pinned format itself, and the
// training configs held to it: an encoder with fewer places refuses such a game.
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { ACTIVE_FORMAT, ACTIVE_OPEN_FORMAT } from "../src/active-regulation.ts";
import { loadEngine } from "../src/engine.ts";

const SLOTS = 4;
const TRAINING = join(import.meta.dirname, "../../../config/training");
/** Records runs have used: they keep their value, and a new run uses another file. */
const USED = ["colab-speed-test-inputs.json", "colab-speed-test.json", "public-gpu16-window.json", "public-gpu16.json"];

interface Species {
  id: string;
  name: string;
  num: number;
  abilities: Record<string, string>;
  requiredItem?: string;
}
interface Sim {
  Dex: {
    formats: { get(id: string): unknown; getRuleTable(format: unknown): { has(rule: string): boolean } };
    forFormat(format: unknown): { species: { all(): Species[] }; abilities: { get(id: string): { flags: Record<string, 1> } } };
  };
  TeamValidator: { get(format: string): { validateSet(set: object, teamHas: object): string[] | null } };
}
const sim = loadEngine(process.env.SHOWDOWN_DIR || undefined).sim as unknown as Sim;

/** The species the pinned validator takes with `move`, whatever the ability, or with `ability`. */
function takers(format: string, move: string, ability?: string): Species[] {
  const validator = sim.TeamValidator.get(format);
  const stats = { hp: 1, atk: 0, def: 0, spa: 0, spd: 0, spe: 0 };
  return sim.Dex.forFormat(sim.Dex.formats.get(format))
    .species.all()
    .filter((s) =>
      Object.values(s.abilities)
        .filter((a) => ability === undefined || a === ability)
        .some((a) => validator.validateSet({ name: "", species: s.name, item: s.requiredItem ?? "", ability: a, moves: [move], nature: "Serious", gender: "", evs: stats }, {}) === null),
    );
}

/**
 * Four moves of its own, four of each Pokemon that can be shown in its place, and Struggle. A called move is not counted as shown, and a
 * transformed Pokemon starts a new list, so neither adds to it. The species clause makes the holders of one number one team member.
 */
const mostShown = (format: string): number => SLOTS + SLOTS * new Set(takers(format, "Protect", "Illusion").map((s) => s.num)).size + 1;

describe.each([ACTIVE_FORMAT, ACTIVE_OPEN_FORMAT])("the moves one Pokemon can have shown in %s", (format) => {
  it("rest on rules the pinned format has: one of each species, and nothing that adds a move or hands Illusion on", () => {
    const found = sim.Dex.formats.get(format);
    expect(sim.Dex.formats.getRuleTable(found).has("speciesclause")).toBe(true);
    expect(takers(format, "Protect").length).toBeGreaterThan(100); // the probe does find what is allowed
    for (const move of ["Mimic", "Sketch"]) expect(takers(format, move), move).toEqual([]);
    expect(Object.keys(sim.Dex.forFormat(found).abilities.get("illusion").flags)).toEqual(expect.arrayContaining(["failroleplay", "failskillswap", "noentrain", "noreceiver", "notrace"]));
  });

  it("are nine: Zoroark and its Hisuian form are the only holders of Illusion, and one species", () => {
    expect(takers(format, "Protect", "Illusion").map((s) => s.id).sort()).toEqual(["zoroark", "zoroarkhisui"]);
    expect(mostShown(format)).toBe(9);
  });
});

// A config a command writes is tested with that command; when the number above changes, theirs changes with it.
describe("the training configs", () => {
  it("have a place for every move a Pokemon can have shown, but for the ones runs have used", () => {
    const most = Math.max(mostShown(ACTIVE_FORMAT), mostShown(ACTIVE_OPEN_FORMAT));
    const places = (name: string): number => (JSON.parse(readFileSync(join(TRAINING, name), "utf8")) as { model?: { encoder?: { max_moves?: number } } }).model?.encoder?.max_moves ?? 0;
    expect(readdirSync(TRAINING).filter((name) => name.endsWith(".json") && places(name) < most)).toEqual(USED);
  });
});
