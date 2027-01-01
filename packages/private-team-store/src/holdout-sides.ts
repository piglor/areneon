// Which side of the split new teams take, training or test. Teams that are near copies, directly or through each other, are one group, and a
// group is kept back whole: a team near to a held-out one cannot train, so keeping teams back one by one costs most of a group for one test team.
//
//   - a team that is there already keeps its side, whatever joins its group;
//   - new teams follow a held-out team of their group, unless the group is larger than the share of all teams that may be kept back;
//   - otherwise new teams train when a team of their group trains already, or when the group is that large;
//   - the other groups are taken in the order of a draw, and each is kept back if the share is not passed by it.
//
// The side is then written into the new team's id, whose keyed hash is the held-out flag (`planImport`). So the snapshot's format and its reader's
// check of every flag stay as they are. Pure; it sees line-ups and gives flags and counts.

import { type LineUp, nearCopyGroups } from "@areneon/team-dataset";

export interface KnownTeam {
  readonly lineUp: LineUp;
  readonly holdout: boolean;
}

export interface SidesInput {
  /** The teams that are there already, those that were taken out too: they may come back. */
  readonly known: readonly KnownTeam[];
  readonly fresh: readonly LineUp[];
  /** Two teams that share this many species are near copies. */
  readonly shared: number;
  /** The share of all teams that may be kept back, in parts per million. */
  readonly ppm: number;
  /** A fresh random word; asked once per group that is free to take either side. */
  readonly draw: () => string;
}

export interface Sides {
  /** For each new team whether it is held out. */
  readonly holdout: readonly boolean[];
  /** Groups of near copies among all teams, the size of the largest, and how many are too large to be kept back. */
  readonly groups: number;
  readonly largest: number;
  readonly too_large: number;
}

export function sidesOf({ known, fresh, shared, ppm, draw }: SidesInput): Sides {
  const groups = nearCopyGroups([...known.map((team) => team.lineUp), ...fresh], shared);
  const most = Math.floor(((known.length + fresh.length) * ppm) / 1_000_000);
  const holdout = fresh.map(() => false);
  let held = known.filter((team) => team.holdout).length;
  const keepBack = (added: readonly number[]): void => {
    for (const i of added) holdout[i - known.length] = true;
    held += added.length;
  };
  const free: { group: readonly number[]; word: string }[] = [];
  for (const group of groups) {
    if (group.length > most) continue;
    const there = group.filter((i) => i < known.length);
    if (there.length === 0) free.push({ group, word: draw() });
    else if (there.some((i) => known[i]?.holdout)) keepBack(group.filter((i) => i >= known.length));
  }
  free.sort((a, b) => Number(a.word > b.word) - Number(a.word < b.word));
  for (const { group } of free) if (held + group.length <= most) keepBack(group);
  return { holdout, groups: groups.length, largest: Math.max(0, ...groups.map((group) => group.length)), too_large: groups.filter((group) => group.length > most).length };
}
