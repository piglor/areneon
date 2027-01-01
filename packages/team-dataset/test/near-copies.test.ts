import { ACTIVE_FORMAT, loadEngine, type PokemonSet } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { lineUp, nearCopy, nearCopyGroups } from "../src/near-copies.ts";

const engine = loadEngine();
const { mod } = engine.sim.Dex.formats.get(ACTIVE_FORMAT);
const set = (species: string, item: string): PokemonSet => ({ species, item }) as PokemonSet;
const of = (...names: string[]): ReadonlySet<string> => new Set(names);

describe("near copies", () => {
  it("counts a Pokemon as the same one in every forme", () => {
    expect([...lineUp(engine, mod, [set("Charizard-Mega-Y", "Charizardite Y"), set("Rotom-Wash", "Leftovers")])]).toEqual(["Charizard", "Rotom"]);
    expect([...lineUp(engine, mod, [set("Charizard", "Charizardite Y"), set("Greninja-Bond", ""), set("Greninja", "")])]).toEqual(["Charizard", "Greninja"]);
  });

  it("sees the same Pokemon whether the validator has given it another forme name or not", () => {
    const validator = engine.sim.TeamValidator.get(ACTIVE_FORMAT);
    const dex = engine.sim.Dex.mod(mod) as unknown as { species: { all: () => { name: string; exists: boolean; abilities: Record<string, string> }[] } };
    const renamed: string[] = [];
    for (const { name, abilities, exists } of dex.species.all()) {
      if (!exists) continue;
      for (const ability of Object.values(abilities)) {
        const before = { ...set(name, "Leftovers"), ability, moves: ["Protect"] };
        const after = structuredClone(before);
        validator.validateSet(after, {});
        if (after.species !== name) renamed.push(`${name} ${ability}`);
        expect(lineUp(engine, mod, [after])).toEqual(lineUp(engine, mod, [before]));
      }
    }
    expect(renamed).toContain("Greninja Battle Bond");
  });

  it("needs the shared number of species, not fewer", () => {
    expect(nearCopy(of("a", "b", "c"), of("a", "b", "d"), 2)).toBe(true);
    expect(nearCopy(of("a", "b", "c"), of("a", "d", "e"), 2)).toBe(false);
  });

  it("joins a chain into one group and leaves the rest alone, in list order", () => {
    expect(nearCopyGroups([of("a", "b"), of("x", "y"), of("b", "c"), of("c", "d")], 1)).toEqual([[0, 2, 3], [1]]);
    expect(nearCopyGroups([], 1)).toEqual([]);
  });
});
