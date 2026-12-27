// A closed-format game's sheet counts split by the class of the opponent's team. Its own file, not part of `sheet-counts.ts`: the
// differential self-report's source hash follows the probe's imports, and this is a run statistic the probe never reaches.
import { privateCount } from "./private-component.ts";
import { type SheetCounts, sumSheetCounts } from "./sheet-counts.ts";

/**
 * A closed-format game's sheet counts split by the class of the team the counting seat faced: the seats facing a private team
 * summed under `private`, the others under `synthetic`. A class no seat faced is left out, so `private` present means "this game
 * had a seat facing a private team". Counts only: nothing here names a team, an index or a species.
 */
export interface SheetByOpponent {
  readonly private?: SheetCounts;
  readonly synthetic?: SheetCounts;
}

export function sheetCountsByOpponent(seats: readonly { readonly opponent_private: boolean; readonly counts: SheetCounts }[]): SheetByOpponent {
  const priv = seats.filter((s) => s.opponent_private).map((s) => s.counts);
  const synth = seats.filter((s) => !s.opponent_private).map((s) => s.counts);
  return { ...(priv.length === 0 ? {} : { private: sumSheetCounts(priv) }), ...(synth.length === 0 ? {} : { synthetic: sumSheetCounts(synth) }) };
}

/** Whether the pool team at `index` is a private one: the private components are the tail of the pool (`joinPrivateComponent`). */
export const teamIsPrivate = (shape: { readonly size: number; readonly private?: readonly { readonly count: number }[] }, index: number): boolean =>
  index >= shape.size - privateCount(shape);
