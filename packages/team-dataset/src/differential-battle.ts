// The composition root of the differential harness at level 2, the battle step (ADR-030 groundwork G2, ADR-028 section 5,
// #1462): it joins the engine-free core (`@areneon/differential`: the port, the comparison, the entity rule, the interaction
// classes, the tally) with the bridge's engine side (`recordBattleTrace` on the unmodified engine, `showdownBattleBackend`, the
// committed battles), which does not import the core. It also draws the fresh corpus: seeded battles on generator-pool teams
// (dev and training splits, never validation) across the `uniform-all`, `random-legal` and `pending-first` mixes, seeded by
// G1's fresh-corpus rule. Evaluation code never imports this module.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { freshSeed, sha256Jcs } from "@areneon/differential";
import {
  addBattles,
  type BattleBackend,
  type BattleCorpus,
  type BattleTrace,
  type InteractionClasses,
  newBattleCorpus,
  readBattleTrace,
  readInteractionClasses,
} from "@areneon/differential/battle";
import {
  type Actor,
  type Engine,
  type GenerationTeamPool,
  leagueGameStreams,
  type PokemonSet,
  recordBattleTrace,
  REPLAY_FORMAT,
  showdownBattleBackend,
  type TraceSpec,
} from "@areneon/showdown-bridge";

type Seat = "p1" | "p2";
import { type SweepMix, sweepActors } from "./reducer-sweep.ts";

const ROOT = fileURLToPath(new URL("../../..", import.meta.url));

/** The reviewed interaction classes (config/differential/battle-interaction-classes.v1.json). */
export const CLASSES_FILE = join(ROOT, "config", "differential", "battle-interaction-classes.v1.json");

export const loadInteractionClasses = (): InteractionClasses => readInteractionClasses(JSON.parse(readFileSync(CLASSES_FILE, "utf8")));

/** The pinned Showdown as a battle backend of the core's port (the bridge declares the same shape structurally). */
export const battleBackend = (engine: Engine): BattleBackend => showdownBattleBackend(engine);

/** Record a spec and read the trace back through the core's reader (schema and reader rules). */
export async function traceOf(engine: Engine, spec: TraceSpec, options?: { onProgress?: (progress: { turn: number; request_seq: number }) => void }): Promise<BattleTrace> {
  const { trace } = await recordBattleTrace(engine, spec, options);
  return readBattleTrace(JSON.parse(JSON.stringify(trace)));
}

/** The fresh corpus's actor mixes (ADR-028 section 5), in the order battle `i` takes them (`i mod 3`). */
export const FRESH_MIXES: readonly SweepMix[] = ["uniform-all", "random-legal", "pending-first"];

/** A fresh corpus's mix: the three scripted ones, or the learned pair's sampled play. */
export type FreshMix = SweepMix | "pair";

/** The seats of a pair battle: battle `index`, its seed, its teams and its format give the two actors. */
export type PairActors = (index: number, seed: string, teams: Record<Seat, PokemonSet[]>, formatId: string) => Record<Seat, Actor>;

/**
 * Whether battle `index` of a corpus whose pair also plays open-sheet games is one: exactly one of every two pair battles in a row
 * (`cycle` is the number of mixes, the pair's being the last), which of the two by the corpus's seed. A function of the seed and the index
 * alone, so every split into shards agrees.
 */
export function isOpenPairBattle(seed: string, index: number, cycle: number): boolean {
  if (index % cycle !== cycle - 1) return false;
  const nth = Math.floor(index / cycle);
  const first = (createHash("sha256").update(`${seed}/open-sheet/${Math.floor(nth / 2)}`).digest()[0] as number) & 1;
  return nth % 2 === first;
}

const noPair = (): Record<Seat, Actor> => {
  const refuse: Actor = () => {
    throw new Error("a pair battle needs the learned pair's actors (the corpus has the pair mix, but none was given)");
  };
  return { p1: refuse, p2: refuse };
};

/** The fresh seed of the Showdown battle backend at this engine (G1's rule: no fresh corpus before the backend version exists). */
export const battleFreshSeed = (engine: Engine): string => freshSeed({ backend_commit: engine.commit, backend_format: REPLAY_FORMAT });

/**
 * Battle `index` of the fresh corpus: its mix, then seed, teams and actor seeds from `leagueGameStreams(<fresh seed>/<mix>, 1,
 * index)` (the reducer sweep's draw), on `pool` (the loop's own pool function: dev and training splits only). With `openFormatId` half
 * of the pair's battles are played in that format (`isOpenPairBattle`); every other battle, and every seed and team, is the same without it. `draws` is the word of a pair campaign's rule for its scripted battles.
 */
export function freshSpec(seed: string, pool: Pick<GenerationTeamPool, "teams">, index: number, formatId: string, maxTurns: number, mixes: readonly FreshMix[] = FRESH_MIXES, pair?: PairActors, openFormatId?: string, draws?: string): TraceSpec {
  const mix = mixes[index % mixes.length] as FreshMix;
  // `draws` gives the scripted players seeds and teams of their own: without it a corpus of three mixes and one of four share every third battle.
  const streams = leagueGameStreams(draws === undefined || mix === "pair" ? `${seed}/${mix}` : `${seed}/${draws}/${mix}`, 1, index);
  const teams = {
    p1: pool.teams[streams.team_draws.p1 % pool.teams.length] as PokemonSet[],
    p2: pool.teams[streams.team_draws.p2 % pool.teams.length] as PokemonSet[],
  };
  if (mix === "pair") {
    // The learned pair's sampled play (ADR-031 section 2): its seats come from the caller, which owns the worker; the draw (seed, teams) does not need it.
    const format_id = openFormatId !== undefined && isOpenPairBattle(seed, index, mixes.length) ? openFormatId : formatId;
    const seats = pair?.(index, streams.seed, teams, format_id) ?? noPair();
    return { battle_id: `fresh/pair/${index}`, format_id, seed: streams.seed, teams, actors: seats, max_turns: maxTurns };
  }
  const actors = sweepActors(mix, { p1: streams.baseline_seed, p2: (streams.baseline_seed ^ 0x9e3779b9) >>> 0 });
  return { battle_id: `fresh/${mix}/${index}`, format_id: formatId, seed: streams.seed, teams, actors: { p1: actors.p1.actor, p2: actors.p2.actor }, max_turns: maxTurns };
}

/** The identity of a pool: SHA-256 over the JCS of its team hashes, in pool order. */
export const poolHash = (pool: GenerationTeamPool): string => sha256Jcs([...pool.hashes]);

/** Compare `traces` with `backend` into `corpus`, in batches of `batchSize` battles. */
export function compareTraces(classes: InteractionClasses, traces: readonly BattleTrace[], corpus: BattleCorpus, backend: BattleBackend, batchSize = 16): BattleCorpus {
  addBattles(corpus, classes, backend, traces, batchSize);
  return corpus;
}

export { newBattleCorpus };
