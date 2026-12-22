// What the label experiment plays and asks, as design files. The matchups of a label design and of a match design are listed in the file
// by the caller, from datasets named by hash. Pure: no engine, no network.

import { type BaseDesign, count, digest, fail, readBase } from "../preview-practice/design.ts";
import type { PlayedDesign } from "../preview-practice/setup.ts";

/** Games in which our Team Preview choice is set and the result is the label: one game per choice, eight choices per matchup. */
export interface LabelDesign extends BaseDesign {
  readonly choices: { readonly network: number; readonly random: number };
  /** Every so many matchups of a half, one is kept back from training. */
  readonly kept_back_every: number;
}

/** Team Preview queries of the pair for given matchups, some with another opponent's six in place of the real ones. */
export interface QueryDesign extends BaseDesign {
  readonly queries: readonly { readonly id: string; readonly matchup: number; readonly six?: readonly string[] }[];
}

/** Two pairs against each other: every matchup is played twice on one seed, with the pairs' seats exchanged. */
export type MatchDesign = PlayedDesign & Required<Pick<PlayedDesign, "opponent_pair">>;

export function readLabelDesign(value: unknown): LabelDesign {
  readBase(value);
  const design = value as LabelDesign;
  if (!count(design.choices.network, 1) || !count(design.choices.random, 1) || design.choices.network + design.choices.random > 90) fail("the design's choices are positive integers of at most 90 groups");
  if (!count(design.kept_back_every, 2)) fail("at least every second matchup is trained on");
  return design;
}

export function readQueryDesign(value: unknown): QueryDesign {
  readBase(value, true);
  const design = value as QueryDesign;
  if (design.queries.some((q) => design.matchups[q.matchup] === undefined)) fail("a query names no matchup of the design");
  if (new Set(design.queries.map((q) => q.id)).size !== design.queries.length) fail("two queries share an id");
  return design;
}

export function readMatchDesign(value: unknown): MatchDesign {
  readBase(value);
  const design = value as MatchDesign;
  if (design.opponent_pair === undefined) fail("a match needs an opponent pair");
  if (design.opponent_pair.sample_policy_id === design.pair.sample_policy_id) fail("a pair does not play a match against itself");
  return design;
}

/** Whether a matchup is kept back from training: by its place in its half, so all its games are on one side. */
export function keptBack(design: LabelDesign, matchup: number): boolean {
  const { half } = design.matchups[matchup] as LabelDesign["matchups"][number];
  const place = design.matchups.slice(0, matchup).filter((m) => m.half === half).length;
  return place % design.kept_back_every === design.kept_back_every - 1;
}

const seedOf = (value: unknown): string => `sodium,${digest(value).slice(0, 32)}`;
/** The one battle seed of a matchup's label games. */
export const labelSeed = (key: string, matchup: number): string => seedOf({ key, matchup, purpose: "label" });
/** The one battle seed of a matchup's two games in a match. */
export const matchSeed = (key: string, matchup: number): string => seedOf({ key, matchup, purpose: "match" });
