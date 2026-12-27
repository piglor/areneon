// The native engine against the pinned Showdown on the real teams a run trains with (docs/public-teams.md). Each battle is recorded on Showdown
// with scripted players and replayed on the native engine with the same draws, compared at every request of both seats. Held-out teams are not
// in a training pool, so none is played here.
//
// What comes out is counts and battle numbers: a difference names no team, Pokemon or move.

import { sha256Jcs } from "@areneon/differential";
import type { BattleBackend, BattleTrace } from "@areneon/differential/battle";
import { ACTIVE_FORMAT, ACTIVE_OPEN_FORMAT, type Engine, type PokemonSet, privateCount, type TrainingPool, type TrainingRunConfig } from "@areneon/showdown-bridge";
import { compareTraces, FRESH_MIXES, freshSpec, loadInteractionClasses, newBattleCorpus, traceOf } from "./differential-battle.ts";
import { isPlayable } from "./mixed-pool-check.ts";
import { nativeStanding } from "./mixed-pool-command.ts";

/** A refusal in fixed words. */
export class ComparisonError extends Error {
  override name = "ComparisonError";
}

const CHUNK = 16;
/** The rules played: every three battles (one of each kind of player) the other sheet rule. */
const FORMATS = [ACTIVE_FORMAT, ACTIVE_OPEN_FORMAT] as const;
export const comparisonFormat = (index: number): string => FORMATS[Math.floor(index / FRESH_MIXES.length) % FORMATS.length] as string;

/** One process's part: the battles `first`, `first + step`, … below `battles`. */
export interface ComparisonTask {
  teams: PokemonSet[][];
  hashes: string[];
  seed: string;
  max_turns: number;
  battles: number;
  first: number;
  step: number;
}

export interface ComparisonCounts {
  battles: number;
  /** Requests compared. */
  steps: number;
  /** The first difference of each battle that has one. */
  differences: { battle: number; kind: string; step: number }[];
}

export interface ComparisonPlan {
  task: Omit<ComparisonTask, "battles" | "first" | "step">;
  /** Real training teams, and those the native engine never plays in this run: their games go to Showdown. */
  teams: { compared: number; not_admitted: number };
}

/** The real training teams of `pool` that the run's own ledger lets the native engine play. */
export function comparisonPlan(input: { config: TrainingRunConfig; pool: TrainingPool; ledger: string; engine: Engine }): ComparisonPlan {
  const { config, pool, engine } = input;
  if (config.format_id !== ACTIVE_FORMAT) throw new ComparisonError("the engines are compared in the active format only");
  const start = pool.teams.length - privateCount(pool);
  if (start === pool.teams.length) throw new ComparisonError("the run config names no real teams");
  const { standing, forms } = nativeStanding(config, input.ledger, engine);
  const real = pool.teams.slice(start).map((sets, i) => ({ sets: sets as PokemonSet[], hash: pool.hashes[start + i] as string }));
  const played = real.filter(({ sets }) => isPlayable(sets, standing, forms));
  if (played.length === 0) throw new ComparisonError("the native engine plays none of these teams");
  const hashes = played.map(({ hash }) => hash);
  // Of the teams alone: after a repair of the engine the same battles are played again.
  const seed = sha256Jcs({ purpose: "engine-comparison/1", hashes });
  return { task: { teams: played.map(({ sets }) => sets), hashes, seed, max_turns: config.generation.max_turns }, teams: { compared: played.length, not_admitted: real.length - played.length } };
}

/** Play one part. `open` gives the native engine for a format. */
export async function compareBattlesOf(engine: Engine, task: ComparisonTask, open: (formatId: string) => BattleBackend): Promise<ComparisonCounts> {
  const classes = loadInteractionClasses();
  const pool = { teams: task.teams };
  const total: ComparisonCounts = { battles: 0, steps: 0, differences: [] };
  for (const format of FORMATS) {
    const mine: number[] = [];
    for (let i = task.first; i < task.battles; i += task.step) if (comparisonFormat(i) === format) mine.push(i);
    if (mine.length === 0) continue;
    const backend = open(format);
    for (let at = 0; at < mine.length; at += CHUNK) {
      const traces: BattleTrace[] = [];
      for (const i of mine.slice(at, at + CHUNK)) traces.push(await traceOf(engine, freshSpec(task.seed, pool, i, format, task.max_turns)));
      const corpus = compareTraces(classes, traces, newBattleCorpus({ id: "engine-comparison", kind: "fresh", seed: task.seed, pool: sha256Jcs(task.hashes) }, classes), backend, CHUNK);
      total.battles += corpus.battles;
      total.steps += corpus.steps - corpus.unreached;
      for (const { battle_id, kind, step } of corpus.differences) total.differences.push({ battle: Number(battle_id.split("/").at(-1)), kind, step });
    }
  }
  return total;
}

export interface ComparisonReport {
  teams: ComparisonPlan["teams"];
  battles: number;
  steps: number;
  differing_battles: number;
  /** At most the first 20. */
  first_differences: ComparisonCounts["differences"];
}

/** All battles over `processes` parts, each played by `run`. A part that loses a battle fails the comparison. */
export async function compareEngines(plan: ComparisonPlan, battles: number, processes: number, run: (task: ComparisonTask) => Promise<ComparisonCounts>): Promise<ComparisonReport> {
  const parts = await Promise.all(Array.from({ length: Math.min(processes, battles) }, (_, first) => run({ ...plan.task, battles, first, step: Math.min(processes, battles) })));
  const played = parts.reduce((sum, part) => sum + part.battles, 0);
  if (played !== battles) throw new ComparisonError("not every battle was compared");
  const differences = parts.flatMap((part) => part.differences).sort((a, b) => a.battle - b.battle);
  return { teams: plan.teams, battles, steps: parts.reduce((sum, part) => sum + part.steps, 0), differing_battles: differences.length, first_differences: differences.slice(0, 20) };
}
