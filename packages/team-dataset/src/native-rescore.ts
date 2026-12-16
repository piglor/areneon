// The per-generation divergence tripwire of the native wave path. After an attempt has played, a fixed-size sample of its policy decisions is scored
// again on the policy worker at batch 1 (CPU, the generation's own checkpoints), each with the sampling draw the play used for it, and the answer is
// held to the action the play chose: any other action fails the attempt. What is scored is what the policy saw and nothing more: the seat's own
// channel and team (rebuilt from its written Episode), the candidates of its request and the rows it played with.
//
// The sample is the decisions with the smallest keys (the first 8 bytes of SHA-256 over the run key, the generation and the decision's game, seat and
// request), as many as the batched-inference measure takes (1% of the decisions, at least 256, all of them when fewer): the same decisions for the
// same generation and run, whatever the order the games finished in. The play records no probabilities, so the action is what is compared.
// The counts are integers; the time is in the summary only, outside every hash.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { decisionObservations, type EvaluateQueryInput, type EvaluationClient, jcs, type Json, type NativeAttemptResult, type PolicyClient, type PolicyQueryInput, readEpisodeObserved, readFeatureRows, sampleTarget, sampleU, type FeatureConfigs, type TrainingPool, type Engine } from "@areneon/showdown-bridge";
import { auditQuery } from "./native-audit-port.ts";

/** The batch-1 control worker: started when there is something to score, closed afterwards. */
export type RescoreWorker = PolicyClient & EvaluationClient & { start(): Promise<void>; close(): Promise<void> };

/** What a generation's re-score saw: decisions the policy seats played, the sample taken, the ones that chose another action, and the time it took (ms). */
export interface RescoreSeen {
  attempt: number;
  decisions: number;
  sampled: number;
  /** Sampled decisions whose action at batch 1 is not the played one. */
  differing: number;
  /** Those of them whose draw lies within the batch-1 priors' own rounding of the played action's interval: a flip the numbers cannot tell from noise. */
  tolerated: number;
  /** The rest of the differing ones: the attempt fails when there is any. */
  mismatches: number;
  /** The largest distance (ppm) of a differing decision's draw from the played action's interval in the batch-1 priors. */
  max_flip_distance_ppm: number;
  ms: number;
}

/** The sample chose another action than the play did beyond what the batch-1 priors' rounding explains, or the batch-1 worker could not score it. The message states the rule, never a value of a decision. */
export class NativeRescoreError extends Error {
  override name = "NativeRescoreError";
  readonly seen: RescoreSeen | undefined;
  constructor(message: string, seen?: RescoreSeen) {
    super(message);
    this.seen = seen;
  }
}

/** One policy decision of a written Episode: where to find it and the stream its draw is from. */
export interface DecisionRef {
  hash: string;
  game: number;
  seed: string;
  player: "p1" | "p2";
  policy_id: string;
  request_seq: number;
}

/** The domain of the sample's key. */
export const RESCORE_PURPOSE = "native-rescore/1";

/** The sampling key of a decision: the first 8 bytes of SHA-256 over the JCS of the run key, the generation and the decision's game, seat and request, big endian. */
export function rescoreKey(run_key: string, generation: number, ref: Pick<DecisionRef, "game" | "player" | "request_seq">): bigint {
  const label = { purpose: RESCORE_PURPOSE, run_key, generation, game: ref.game, player: ref.player, request_seq: ref.request_seq };
  return createHash("sha256").update(jcs(label as unknown as Json)).digest().readBigUInt64BE(0);
}

/** The decisions the re-score takes: `sampleTarget` of them, the smallest keys (ties by position), in key order. A pure function of the run key, the generation and the list. */
export function rescoreSample<T extends Pick<DecisionRef, "game" | "player" | "request_seq">>(refs: readonly T[], run_key: string, generation: number): T[] {
  const keyed = refs.map((ref, position) => ({ ref, position, key: rescoreKey(run_key, generation, ref) }));
  keyed.sort((a, b) => (a.key < b.key ? -1 : a.key > b.key ? 1 : a.position - b.position));
  return keyed.slice(0, sampleTarget(refs.length)).map((k) => k.ref);
}

export interface RescoreInput {
  attempt: number;
  generation: number;
  run_key: string;
  /** The attempt's partial directory: its `episodes/` and, with `features`, its `features/` sidecars. */
  dir: string;
  engine: Engine;
  pool: TrainingPool;
  /** The run's own policy: only its decisions are scored. */
  policy_id: string;
  /** The sampling temperature of the run's play (ppm), when it is not the default. */
  temperature_ppm?: number;
  /** The run's play truncation threshold (ppm), when it has one. */
  truncation_min_ppm?: number;
  features?: FeatureConfigs;
  written: NativeAttemptResult;
  /** The seed of each played game, by plan index. */
  seeds: ReadonlyMap<number, string>;
  worker: () => RescoreWorker;
  /** A clock in ms (a test seam). */
  clock?: () => number;
}

interface RawEpisode {
  player: "p1" | "p2";
  decisions: { identity: { request_seq: number }; choice: string; refused?: string; source_policy_id: string }[];
}

/** The decisions of the attempt's written Episodes that `policy_id` made and the engine did not refuse (a refused pick is drawn again, so it has no single draw). */
function decisionRefs(input: RescoreInput): DecisionRef[] {
  const refs: DecisionRef[] = [];
  for (const game of input.written.games) {
    const seed = input.seeds.get(game.plan_index);
    if (seed === undefined) throw new NativeRescoreError("a written game is not in the plan the re-score reads the draws of");
    for (const stored of game.stored) {
      if (stored.behaviour_policy_id !== input.policy_id) continue;
      const episode = JSON.parse(readFileSync(join(input.dir, "episodes", `${stored.hash}.json`), "utf8")) as RawEpisode;
      for (const decision of episode.decisions) {
        if (decision.refused === undefined && decision.source_policy_id === input.policy_id) refs.push({ hash: stored.hash, game: game.plan_index, seed, player: episode.player, policy_id: input.policy_id, request_seq: decision.identity.request_seq });
      }
    }
  }
  return refs;
}

/** The queries of the sampled decisions, as the play's seat asked them, with the action the play chose. */
async function queriesOf(input: RescoreInput, sample: readonly DecisionRef[]): Promise<{ query: PolicyQueryInput; choice: string }[]> {
  const byEpisode = new Map<string, DecisionRef[]>();
  for (const ref of sample) byEpisode.set(ref.hash, [...(byEpisode.get(ref.hash) ?? []), ref]);
  const rowsOf = input.features === undefined ? undefined : readFeatureRows(input.engine, input.features, join(input.dir, "features"));
  const found = new Map<DecisionRef, { query: PolicyQueryInput; choice: string }>();
  for (const [hash, refs] of byEpisode) {
    // The check of the Episode builds its observations; they are used as built (undefined only when the engine is not the one the Episode names).
    const checked = await readEpisodeObserved(JSON.parse(readFileSync(join(input.dir, "episodes", `${hash}.json`), "utf8")), { known_synthetic: input.pool.known_synthetic, engine: input.engine, owned: true });
    const episode = checked.episode;
    const observations = checked.observations ?? (await decisionObservations(episode));
    const seqs = episode.decisions.map((d) => d.identity.request_seq);
    const rows = rowsOf?.(hash, seqs);
    if (rowsOf !== undefined && rows === undefined) throw new NativeRescoreError("the rows a sampled decision was played with are missing");
    for (const ref of refs) {
      const at = seqs.indexOf(ref.request_seq);
      // The ref was read from this file: its request is among the Episode's decisions.
      const observation = observations[at] as (typeof observations)[number];
      const decision = episode.decisions[at] as (typeof episode.decisions)[number];
      const row = rows?.[at];
      found.set(ref, {
        choice: decision.choice,
        query: {
          schema_version: 1,
          identity: observation.identity,
          observation,
          candidates: auditQuery(observation).candidates,
          ...(row === undefined ? {} : { candidate_features: row }),
          sampling: { kind: "sample", u: sampleU({ seed: ref.seed, game: ref.game, player: ref.player, policy_id: ref.policy_id, request_seq: ref.request_seq }), ...(input.temperature_ppm === undefined ? {} : { temperature_ppm: input.temperature_ppm }), ...(input.truncation_min_ppm === undefined ? {} : { truncation: { kind: "threshold", min_ppm: input.truncation_min_ppm } }) },
          policy_id: ref.policy_id,
        } as PolicyQueryInput,
      });
    }
  }
  return sample.map((ref) => found.get(ref) as { query: PolicyQueryInput; choice: string });
}

const TWO_53 = 9_007_199_254_740_992;

/**
 * How far (ppm of the unit interval) the draw `u` lies from the interval the played candidate holds in the policy's distribution, which is the batch-1
 * prior at the play's temperature and truncation: 0 when `u` is inside it, null when the played action is not a candidate. The sampler's own rule:
 * the cumulative sum of the probabilities in canonical order, the first candidate whose sum exceeds `u / 2^53`.
 */
export function flipDistancePpm(prior_ppm: readonly number[], played: number, u: number, temperature_ppm?: number, truncation_min_ppm?: number): number | null {
  if (played < 0 || played >= prior_ppm.length) return null;
  let p = prior_ppm.map((ppm) => ppm / 1_000_000);
  if (temperature_ppm !== undefined) p = p.map((x) => x ** (1_000_000 / temperature_ppm));
  let total = p.reduce((a, b) => a + b, 0);
  if (truncation_min_ppm !== undefined) {
    const top = p.indexOf(Math.max(...p));
    p = p.map((x, i) => (i === top || x / total >= truncation_min_ppm / 1_000_000 ? x : 0));
    total = p.reduce((a, b) => a + b, 0);
  }
  const lo = p.slice(0, played).reduce((a, b) => a + b, 0) / total;
  const hi = lo + (p[played] as number) / total;
  const x = u / TWO_53;
  return Math.round((x < lo ? lo - x : x >= hi ? x - hi : 0) * 1_000_000);
}

/** Wrap what a worker's failure is in the rule it broke (its own words are not repeated). */
const workerFailure = (error: unknown): NativeRescoreError => (error instanceof NativeRescoreError ? error : new NativeRescoreError(`the batch-1 worker could not score the sample (${error instanceof Error ? error.name : "failure"})`));

/**
 * Score the attempt's sample again at batch 1. Nothing is started when the attempt has no policy decision. A sampled decision whose action differs
 * is told from float noise by its draw: when `u` lies within the rounding of the batch-1 priors (one ppm per candidate) of the played action's
 * interval the flip is tolerated, any other differing action fails with `NativeRescoreError`, after the whole sample is scored, with the counts on the error.
 */
export async function rescoreAttempt(input: RescoreInput): Promise<RescoreSeen> {
  const clock = input.clock ?? ((): number => performance.now());
  const t0 = clock();
  const refs = decisionRefs(input);
  const sample = rescoreSample(refs, input.run_key, input.generation);
  if (sample.length === 0) return { attempt: input.attempt, decisions: refs.length, sampled: 0, differing: 0, tolerated: 0, mismatches: 0, max_flip_distance_ppm: 0, ms: Math.round(clock() - t0) };
  const queries = await queriesOf(input, sample);
  const worker = input.worker();
  let differing = 0;
  let tolerated = 0;
  let largest = 0;
  try {
    await worker.start();
    for (const { query, choice } of queries) {
      if ((await worker.ask("rescore", query)).choice === choice) continue;
      differing += 1;
      const prior = await worker.evaluate("rescore", { ...query, sampling: { kind: "evaluate" } } as EvaluateQueryInput);
      const sampling = query.sampling as { u: number };
      const distance = flipDistancePpm(prior.prior_ppm, query.candidates.findIndex((c) => c.choice === choice), sampling.u, input.temperature_ppm, input.truncation_min_ppm);
      if (distance !== null) largest = Math.max(largest, distance);
      if (distance !== null && distance <= prior.prior_ppm.length) tolerated += 1;
    }
  } catch (error) {
    throw workerFailure(error);
  } finally {
    // A worker that cannot close does not hide why the sample was not scored.
    await worker.close().catch(() => undefined);
  }
  const mismatches = differing - tolerated;
  const seen: RescoreSeen = { attempt: input.attempt, decisions: refs.length, sampled: sample.length, differing, tolerated, mismatches, max_flip_distance_ppm: largest, ms: Math.round(clock() - t0) };
  if (mismatches > 0) throw new NativeRescoreError(`the batch-1 re-score chose another action than the native play for ${mismatches} of ${sample.length} sampled decisions, farther from the played action's interval than the priors' rounding explains: the generation's checkpoint answers differently at batch 1`, seen);
  return seen;
}
