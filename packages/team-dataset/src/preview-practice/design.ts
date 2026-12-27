// What the Team Preview practice experiment plays, read from one reviewed file, and every seed it uses. Pure: no engine, no network.
//
// A MATCHUP is one own team against one opponent team, seen from one seat. For each matchup there is one DECISION: eight Team Preview
// choices, each played in `rounds` practice games against guessed opponents. The SCORING games are played against the real opponent
// and use other seeds. Every seed comes from the design's key and the matchup's number, never from a team.

import { createHash } from "node:crypto";
import { type Json, jcs } from "@areneon/showdown-bridge";

export class PracticeError extends Error {
  override name = "PracticeError";
}

export type Seat = "p1" | "p2";
export type PriorArm = "generator-matched" | "role-sets";

export interface Matchup {
  readonly half: string;
  /** Canonical team hashes of the half's dataset. */
  readonly own: string;
  readonly foe: string;
  readonly seat: Seat;
}

export interface PairIds {
  readonly preview: string;
  readonly battle: string;
  readonly sample_policy_id: string;
  readonly encoder_version: string;
}

/** What every experiment on frozen pairs states: the engine, the pair, the teams and who meets whom. */
export interface BaseDesign {
  readonly schema_version: 1;
  readonly key: string;
  readonly format_id: string;
  readonly showdown_commit: string;
  readonly pair: PairIds;
  /** One entry per half: its dataset, and the prior that matches the dataset's team generator. */
  readonly halves: readonly { readonly half: string; readonly dataset_id: string; readonly dataset_hash: string; readonly prior: PriorArm }[];
  /** Teams another part of the experiment, or an earlier one, played: none may be played again. */
  readonly earlier_teams: readonly string[];
  readonly matchups: readonly Matchup[];
}

/** Some practice rounds in a row, played by so many of the choices. */
export interface Stage {
  readonly rounds: number;
  readonly choices: number;
}

export interface PracticeDesign extends BaseDesign {
  readonly games: {
    readonly network_choices: number;
    readonly random_choices: number;
    readonly rounds: number;
    /** Without it every choice plays every round. With it, before each stage after the first, only the choices with the best practice
     * results so far stay in. The stages' rounds add up to `rounds`. */
    readonly schedule?: readonly Stage[];
    /** Scoring games of each choice. */
    readonly scoring: number;
    /** Scoring games of the network's own sampling: a multiple of `scoring`. */
    readonly network_scoring: number;
    /** Opponent draws tried for the rounds of one decision before it falls back. */
    readonly draw_limit: number;
  };
  /** The first decisions, taken alternately from the halves, run one at a time and are timed. */
  readonly timed_decisions: number;
  /** More fallbacks than this make the run invalid, so it stops there. */
  readonly fallback_limit: number;
}

export const fail = (message: string): never => {
  throw new PracticeError(message);
};
export const count = (value: unknown, least: number): boolean => Number.isInteger(value) && (value as number) >= least;

/** The rules of every design. A team is played in one matchup only, unless the design scores the same teams against several others. */
export function readBase(value: unknown, teamsRepeat = false): void {
  const design = value as BaseDesign;
  if (typeof design !== "object" || design === null || design.schema_version !== 1) fail("the design is not of schema version 1");
  const { matchups, halves } = design;
  if (typeof design.key !== "string" || design.key === "") fail("the design has no key");
  const names = new Set(halves.map((h) => h.half));
  if (names.size !== halves.length) fail("a half is named twice");
  const teams = matchups.flatMap((m) => [m.own, m.foe]);
  if (matchups.length === 0 || matchups.some((m) => !names.has(m.half) || (m.seat !== "p1" && m.seat !== "p2"))) fail("a matchup names an unknown half or seat");
  if (!teamsRepeat && new Set(teams).size !== teams.length) fail("a team is used twice");
  const earlier = new Set(design.earlier_teams);
  if (teams.some((team) => earlier.has(team))) fail("a team was played in an earlier test");
}

/** Holds a design file to the rules the driver relies on. */
export function readDesign(value: unknown): PracticeDesign {
  readBase(value);
  const design = value as PracticeDesign;
  const { games, matchups } = design;
  if (![games.network_choices, games.random_choices, games.rounds, games.scoring, games.network_scoring].every((n) => count(n, 1))) fail("the design's numbers of games are positive integers");
  if (games.network_choices + games.random_choices > 90) fail("there are 90 groups of choices");
  readSchedule(games);
  if (games.network_scoring % games.scoring !== 0) fail("the network's scoring games are a multiple of a choice's");
  if (!count(games.draw_limit, games.rounds)) fail("the draw limit is at least the number of rounds");
  if (!count(design.timed_decisions, 0) || design.timed_decisions > matchups.length) fail("more timed decisions than matchups");
  if (!count(design.fallback_limit, 0)) fail("the design has no limit on fallbacks");
  return design;
}

const choicesOf = (games: PracticeDesign["games"]): number => games.network_choices + games.random_choices;

/** The stages of every decision: the schedule, or one stage in which every choice plays every round. */
export const stagesOf = (games: PracticeDesign["games"]): readonly Stage[] => games.schedule ?? [{ rounds: games.rounds, choices: choicesOf(games) }];

function readSchedule(games: PracticeDesign["games"]): void {
  const stages = stagesOf(games);
  if (stages.some((s) => !count(s.rounds, 1) || !count(s.choices, 1)) || stages[0]?.choices !== choicesOf(games)) fail("the schedule starts with every choice, and its numbers are positive integers");
  if (stages.some((s, k) => k > 0 && s.choices >= (stages[k - 1] as Stage).choices)) fail("every stage of the schedule drops a choice");
  if (stages.reduce((sum, s) => sum + s.rounds, 0) !== games.rounds) fail("the schedule's rounds are not the design's");
}

export const digest = (value: unknown): string => createHash("sha256").update(jcs(value as Json)).digest("hex");

/** The random stream of one matchup's decision (32 bytes). It names the matchup by number: nothing of either team enters. */
export const decisionStream = (key: string, matchup: number): Uint8Array => Uint8Array.from(Buffer.from(digest({ key, matchup, purpose: "decision" }), "hex"));

const engineSeed = (value: unknown): string => `sodium,${digest(value).slice(0, 32)}`;

/** The battle that shows a matchup's Team Preview once, to read the genders the engine draws. */
export const viewSeed = (key: string, matchup: number): string => engineSeed({ key, matchup, purpose: "view" });

/** A practice game's battle seed: a function of the decision's stream and the round, the same for every choice of the round. */
export const practiceSeed = (stream: Uint8Array, round: number): string => engineSeed({ stream: Buffer.from(stream).toString("hex"), round, purpose: "practice" });

/** A scoring game's battle seed. */
export const scoringSeed = (key: string, matchup: number, game: number): string => engineSeed({ key, matchup, game, purpose: "scoring" });

/** The matchups in playing order: one of each half in turn, so that the timed decisions hold as many of each. */
export function playingOrder(design: BaseDesign): number[] {
  const byHalf = design.halves.map((h) => design.matchups.flatMap((m, i) => (m.half === h.half ? [i] : [])));
  const longest = Math.max(...byHalf.map((list) => list.length));
  return Array.from({ length: longest }, (_, k) => byHalf.flatMap((list) => list.slice(k, k + 1))).flat();
}
