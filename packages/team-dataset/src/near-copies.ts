// Which teams are nearly the same line-up: they share at least `shared` species. The one rule for
// "too similar", used by the split of public teams, the owner's team check and the training pool.

import type { Engine, PokemonSet } from "@areneon/showdown-bridge";

export type LineUp = ReadonlySet<string>;

/** The species of a team; a Mega forme counts as the Pokemon it comes from, because a paste may write either. */
export function lineUp(engine: Engine, mod: string, sets: readonly PokemonSet[]): LineUp {
  const { items, species } = engine.sim.Dex.mod(mod);
  return new Set(
    sets.map((set) => {
      const base = species.get(set.species).baseSpecies;
      const mega = items.get(set.item).megaStone?.[base];
      return mega === set.species ? base : set.species;
    }),
  );
}

export const nearCopy = (a: LineUp, b: LineUp, shared: number): boolean => [...a].filter((one) => b.has(one)).length >= shared;

/** Teams that are near copies are one group, and so is a chain of them. Each group's members are in list order, and so are the groups. */
export function nearCopyGroups(teams: readonly LineUp[], shared: number): number[][] {
  const parent = teams.map((_, i) => i);
  const root = (i: number): number => {
    let at = i;
    while (parent[at] !== at) at = parent[at] as number;
    return at;
  };
  teams.forEach((mine, i) => {
    for (let j = 0; j < i; j++) if (nearCopy(teams[j] as LineUp, mine, shared)) parent[root(i)] = root(j);
  });
  const groups = new Map<number, number[]>();
  teams.forEach((_, i) => groups.set(root(i), [...(groups.get(root(i)) ?? []), i]));
  return [...groups.values()];
}
