// Which teams are nearly the same line-up: they share at least `shared` species. The one rule for
// "too similar", used by the owner's team check, the side of their new teams and the training pool. The split of public teams groups with
// `nearCopyGroups` too, but over the species as written: a snapshot's reader makes that split again, so it stays as it was recorded.

import type { Engine, PokemonSet } from "@areneon/showdown-bridge";

export type LineUp = ReadonlySet<string>;

/**
 * The species of a team, each by its base species in the engine's data: a Pokemon is the same one in every forme. The forme a paste names is
 * no safe ground to compare on, because the validator changes some (by ability, or a Mega or battle-only forme back to its base), and others
 * differ only by an ability, an item or a colour. Regional formes count as the same Pokemon too, as in the species clause: rather a team too
 * many is called near than one too few.
 */
export function lineUp(engine: Engine, mod: string, sets: readonly PokemonSet[]): LineUp {
  const { species } = engine.sim.Dex.mod(mod);
  return new Set(sets.map((set) => species.get(set.species).baseSpecies));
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
