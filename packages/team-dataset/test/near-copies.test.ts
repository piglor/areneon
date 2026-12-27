import { ACTIVE_FORMAT, loadEngine, type PokemonSet } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { lineUp, nearCopy, nearCopyGroups } from "../src/near-copies.ts";

const of = (...names: string[]): ReadonlySet<string> => new Set(names);

describe("near copies", () => {
  it("counts a Mega forme as the Pokemon it comes from, and keeps other formes apart", () => {
    const engine = loadEngine();
    const { mod } = engine.sim.Dex.formats.get(ACTIVE_FORMAT);
    const set = (species: string, item: string): PokemonSet => ({ species, item }) as PokemonSet;
    expect([...lineUp(engine, mod, [set("Charizard-Mega-Y", "Charizardite Y"), set("Rotom-Wash", "Leftovers")])]).toEqual(["Charizard", "Rotom-Wash"]);
    expect([...lineUp(engine, mod, [set("Charizard", "Charizardite Y")])]).toEqual(["Charizard"]);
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
