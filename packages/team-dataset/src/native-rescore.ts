// The per-generation divergence tripwire of the native wave path. After an attempt has played, a fixed-size sample of its policy decisions is scored
// again on the policy worker at batch 1 (CPU, the generation's own checkpoints), each with the sampling draw the play used for it, in ONE forward per decision: the worker returns the temperature-1 prior and the action the draw takes from the same pass. What is scored is
// what the policy saw and nothing more: the seat's own channel and team (rebuilt from its written Episode), the candidates of its request and the rows it
// played with. The worker's probabilities are held to the ones the play answered with (the host's played-priors sidecar, `native-rescore-priors.ts`): the
// attempt fails when they differ by more than the bound of the reviewed record `config/native/rescore-bound.v1.json`. A sampled decision with no played
// priors fails closed. The chosen actions are compared too, as a diagnostic (a flip at a cumulative boundary is expected from float noise).
//
// The sample is the decisions with the smallest keys (the first 8 bytes of SHA-256 over the game's seed and the decision's game, seat and request), as many
// as the batched-inference measure takes (1% of the decisions, at least 256, all of them when fewer): the same decisions for the same generation, whatever
// the order the games finished in; the host keeps the priors of the smallest keys it has seen under the same key. The counts are integers; the time is in the
// summary only, outside every hash.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { join } from "node:path";
import { type AuditSheet, decisionObservations, episodeSheets, episodeWaiting, type SheetSetup, type EvaluateQueryInput, type EvaluationClient, jcs, type Json, type NativeAttemptResult, type PolicyClient, PolicyReplyError, type PolicyQueryInput, readEpisodeObserved, readFeatureRows, readSpool, sampleTarget, sampleU, type FeatureConfigs, type TrainingPool, type WrittenDecision, type Engine } from "@areneon/showdown-bridge";
import { type AuditQuery, auditQuery } from "./native-audit-port.ts";
import { priorsKey } from "./native-rescore-priors.ts";

/** The batch-1 control worker: started when there is something to score, closed afterwards. */
export type RescoreWorker = PolicyClient & EvaluationClient & { start(): Promise<void>; close(): Promise<void> };

/** What a generation's re-score saw: policy decisions played, the sample taken, those whose action at batch 1 is another (a diagnostic), the largest probability difference (ppm) and the bound it is held to, and the time it took (ms). */
export interface RescoreSeen {
  attempt: number;
  decisions: number;
  sampled: number;
  /** By inference graph (`battle:1024`): the policy decisions it answered and how many of them are in the sample. Only with `every_graph`. */
  graphs?: Record<string, { decisions: number; sampled: number }>;
  differing: number;
  max_prior_diff_ppm: number;
  bound_ppm: number;
  ms: number;
}

/** The re-score's probabilities differ from the play's by more than the reviewed bound, a sampled decision has no played priors, or the batch-1 worker could not score it. The message states the rule, never a value of a decision. */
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
  /** The inference graph that answered it (`graphOf`); only with `every_graph`. */
  graph?: string;
}

/** The candidate widths of the inference service's graphs: a decision is answered by the narrowest that holds its candidates. The wave host and the service have the same (`fixtures/native-loop/graph-widths.json` holds all three to it). */
export const GRAPH_WIDTHS: readonly number[] = [16, 32, 64, 128, 384, 1024];

/** With `every_graph`: the least decisions of each used graph that are scored again (all of them when it answered fewer). */
export const GRAPH_SAMPLE = 32;

/** The graph that answers a decision of `candidates` candidates, as `kind:width`. */
export function graphOf({ kind, candidates }: NonNullable<WrittenDecision["graph"]>): string {
  const width = GRAPH_WIDTHS.find((w) => candidates <= w);
  if (width === undefined) throw new NativeRescoreError("a decision has more candidates than the widest inference graph holds");
  return `${kind}:${width}`;
}

/** The domain of the sample's key. */
export const RESCORE_PURPOSE = "native-rescore/1";

/** The sampling key of a decision: the first 8 bytes of SHA-256 over the JCS of its game's seed, game, seat and request, big endian. The wave host computes the same. */
export function rescoreKey(ref: Pick<DecisionRef, "seed" | "game" | "player" | "request_seq">): bigint {
  const label = { purpose: RESCORE_PURPOSE, seed: ref.seed, game: ref.game, player: ref.player, request_seq: ref.request_seq };
  return createHash("sha256").update(jcs(label as unknown as Json)).digest().readBigUInt64BE(0);
}

/**
 * The decisions the re-score takes, in key order: the `sampleTarget` smallest keys (ties by position) and, for decisions that name their graph, those still
 * missing from the `GRAPH_SAMPLE` smallest keys of each graph, so that a rarely used graph is looked at in every generation. A pure function of the decision list.
 */
export function rescoreSample<T extends Pick<DecisionRef, "seed" | "game" | "player" | "request_seq" | "graph">>(refs: readonly T[]): T[] {
  const keyed = refs.map((ref, position) => ({ ref, position, key: rescoreKey(ref) }));
  keyed.sort((a, b) => (a.key < b.key ? -1 : a.key > b.key ? 1 : a.position - b.position));
  const target = sampleTarget(refs.length);
  const perGraph = new Map<string, number>();
  return keyed
    .filter(({ ref }, rank) => {
      if (ref.graph === undefined) return rank < target;
      const before = perGraph.get(ref.graph) ?? 0;
      perGraph.set(ref.graph, before + 1);
      return rank < target || before < GRAPH_SAMPLE;
    })
    .map((k) => k.ref);
}

/** The reviewed bound of the re-score. */
export interface RescoreBound {
  bound_ppm: number;
  /** SHA-256 of the record's JCS: the identity of the bound a run was held to. */
  hash: string;
}

export const RESCORE_BOUND_FILE = fileURLToPath(new URL("../../../config/native/rescore-bound.v1.json", import.meta.url));

/** Read the reviewed record (closed: format, bound_ppm and a source note); a record of another shape or a bound outside 1 to 1,000,000 is refused. */
export function loadRescoreBound(path: string = RESCORE_BOUND_FILE): RescoreBound {
  let record: Record<string, unknown>;
  try {
    record = JSON.parse(readFileSync(path, "utf8")) as Record<string, unknown>;
  } catch {
    throw new NativeRescoreError("the re-score bound record cannot be read");
  }
  if (record === null || typeof record !== "object" || Object.keys(record).sort().join() !== "bound_ppm,format,source" || record.format !== "native-rescore-bound/1" || typeof record.source !== "string" || !Number.isInteger(record.bound_ppm) || (record.bound_ppm as number) < 1 || (record.bound_ppm as number) > 1_000_000) {
    throw new NativeRescoreError("the re-score bound record is not a closed native-rescore-bound/1 record with an integer bound_ppm of 1 to 1000000");
  }
  return { bound_ppm: record.bound_ppm as number, hash: createHash("sha256").update(jcs(record as unknown as Json)).digest("hex") };
}

export interface RescoreInput {
  attempt: number;
  /** The attempt's partial directory: its `episodes/` and, with `features`, its `features/` sidecars. */
  dir: string;
  engine: Engine;
  pool: TrainingPool;
  /** The reviewed bound the probabilities are held to. */
  bound_ppm: number;
  /** The probabilities the play answered with, by decision (`priorsKey`): the host's sidecar, read by the caller. */
  played: (decisions: ScoredDecision[]) => ReadonlyMap<string, readonly number[]>;
  /** The run's own policy: only its decisions are scored. */
  policy_id: string;
  /** The sampling temperature of the run's play (ppm), when it is not the default. */
  temperature_ppm?: number;
  /** The run's play truncation threshold (ppm), when it has one. */
  truncation_min_ppm?: number;
  features?: FeatureConfigs;
  /** The opponent sheet the run's pair reads, and the run's formats when it has two: a sampled decision's query carries the block it was played with. */
  sheet?: { setup: SheetSetup; formats?: readonly string[] };
  written: NativeAttemptResult;
  /** Score at least `GRAPH_SAMPLE` decisions of each used inference graph again, on top of the 1% (default: the 1% alone). */
  every_graph?: boolean;
  /** The seed of each played game, by plan index. */
  seeds: ReadonlyMap<number, string>;
  worker: () => RescoreWorker;
  /** The batch-1 workers that score the sample beside each other (default 1): each takes every n-th decision of it. What is scored and what is compared do not depend on it. */
  processes?: number;
  /** The writers' spool (`<hash>.jsonl`): the training examples made from each trained Episode's one verification. A sampled decision's query is taken from its example there, so the Episode file is not read again. An Episode with no spool file is read and verified here. */
  spool?: string;
  /** A clock in ms (a test seam). */
  clock?: () => number;
}

type Verified = Awaited<ReturnType<typeof readEpisodeObserved>>;

/** Read an Episode's persisted bytes and verify them (`readEpisodeObserved`), once: a second ask for the same hash is answered from `seen`. */
async function verifiedFile(input: RescoreInput, hash: string, seen: Map<string, Verified>): Promise<Verified> {
  let found = seen.get(hash);
  if (found === undefined) {
    found = await readEpisodeObserved(JSON.parse(readFileSync(join(input.dir, "episodes", `${hash}.json`), "utf8")), { known_synthetic: input.pool.known_synthetic, engine: input.engine, owned: true });
    seen.set(hash, found);
  }
  return found;
}

/** The observations of a verified Episode, and the candidates of each as its seat saw them (without the slots its waiting switches take). */
async function candidatesOf(checked: Verified): Promise<{ observations: Awaited<ReturnType<typeof decisionObservations>>; candidates: AuditQuery["candidates"][] }> {
  // The check of the Episode builds its observations; they are used as built (undefined only when the engine is not the one the Episode names).
  const observations = checked.observations ?? (await decisionObservations(checked.episode));
  const waiting = episodeWaiting(checked.episode);
  const candidates = observations.map((observation) => {
    const waiting_switches = waiting.get(observation.identity.request_seq);
    return auditQuery(observation, waiting_switches === undefined ? {} : { waiting_switches }).candidates;
  });
  return { observations: [...observations], candidates };
}

type SpooledExample = { observation: Awaited<ReturnType<typeof decisionObservations>>[number]; choice: string; candidates: AuditQuery["candidates"]; opponent_sheet?: AuditSheet };

/** The examples the writers spooled of an Episode; none without a spool file, or when its own file was verified here already. */
function spooledOf(input: RescoreInput, hash: string, seen: Map<string, Verified>): SpooledExample[] | undefined {
  const spooled = input.spool === undefined || seen.has(hash) ? undefined : readSpool(join(input.spool, `${hash}.jsonl`), hash);
  return spooled?.map((line) => JSON.parse(line) as SpooledExample);
}

/** What `WrittenDecision.graph` says of a trained seat's decisions, counted from its spooled examples or its Episode, by request number. */
async function graphsOf(input: RescoreInput, hash: string, seen: Map<string, Verified>): Promise<Map<number, NonNullable<WrittenDecision["graph"]>>> {
  const examples = spooledOf(input, hash, seen);
  const { observations, candidates } = examples === undefined ? await candidatesOf(await verifiedFile(input, hash, seen)) : { observations: examples.map((e) => e.observation), candidates: examples.map((e) => e.candidates) };
  return new Map(observations.map(({ identity, kind }, at) => [identity.request_seq, { kind, candidates: (candidates[at] as AuditQuery["candidates"]).length }]));
}

/**
 * The decisions of the attempt's written Episodes that `policy_id` made and the engine did not refuse (a refused pick is drawn again, so it has
 * no single draw). They are listed from what the writer held of each seat when it wrote it (`seats`), so choosing the sample reads no file. A seat
 * that is not trained says no candidate counts, so they are counted from its spooled examples or its Episode; a result without `seats` (built by hand) is read and verified here, once: `seen` keeps what was verified for `decisionsOf`.
 */
async function decisionRefs(input: RescoreInput, seen: Map<string, Verified>): Promise<DecisionRef[]> {
  const refs: DecisionRef[] = [];
  for (const game of input.written.games) {
    const seed = input.seeds.get(game.plan_index);
    if (seed === undefined) throw new NativeRescoreError("a written game is not in the plan the re-score reads the draws of");
    for (const stored of game.stored) {
      if (stored.behaviour_policy_id !== input.policy_id) continue;
      const seat = game.seats?.find((s) => s.hash === stored.hash);
      const episode = seat ?? (await verifiedFile(input, stored.hash, seen)).episode;
      const decisions = seat === undefined ? (episode as Verified["episode"]).decisions.map((d): WrittenDecision => ({ request_seq: d.identity.request_seq, ...(d.refused === undefined ? {} : { refused: d.refused }), source_policy_id: d.source_policy_id })) : seat.decisions;
      const mine = decisions.filter((d) => d.refused === undefined && d.source_policy_id === input.policy_id);
      const counted = input.every_graph === true && mine.some((d) => d.graph === undefined) ? await graphsOf(input, stored.hash, seen) : undefined;
      for (const { request_seq, graph } of mine) {
        // The seat was written from this Episode: its request is among the Episode's decisions.
        const answered = graph ?? (counted?.get(request_seq) as NonNullable<WrittenDecision["graph"]>);
        refs.push({ hash: stored.hash, game: game.plan_index, seed, player: episode.player, policy_id: input.policy_id, request_seq, ...(input.every_graph === true ? { graph: graphOf(answered) } : {}) });
      }
    }
  }
  return refs;
}

/** A sampled decision: the query the play's seat asked, the action it chose and the key its played priors are looked up by. */
export interface ScoredDecision {
  key: string;
  query: PolicyQueryInput;
  choice: string;
}

/**
 * The request numbers, observations and choices of an Episode's decisions, in decision order, from its one verification: the example lines the writers
 * spooled when they verified its persisted bytes. An Episode with no spool file (a result built by hand) is read from its file and verified here.
 */
async function decisionsOf(input: RescoreInput, hash: string, seen: Map<string, Verified>): Promise<{ seqs: number[]; observations: Awaited<ReturnType<typeof decisionObservations>>; choices: string[]; candidates: AuditQuery["candidates"][]; sheets?: readonly (AuditSheet | undefined)[] }> {
  const examples = spooledOf(input, hash, seen);
  if (examples !== undefined) {
    return { seqs: examples.map((e) => e.observation.identity.request_seq), observations: examples.map((e) => e.observation), choices: examples.map((e) => e.choice), candidates: examples.map((e) => e.candidates), sheets: examples.map((e) => e.opponent_sheet) };
  }
  const checked = await verifiedFile(input, hash, seen);
  const { observations, candidates } = await candidatesOf(checked);
  return { seqs: checked.episode.decisions.map((d) => d.identity.request_seq), observations, choices: checked.episode.decisions.map((d) => d.choice), candidates, ...(input.sheet === undefined ? {} : { sheets: episodeSheets(checked.episode, hash, input.sheet.setup, input.sheet.formats, observations).blocks }) };
}

/** The queries of the sampled decisions, as the play's seat asked them, with the action the play chose. */
async function queriesOf(input: RescoreInput, sample: readonly DecisionRef[], seen: Map<string, Verified>): Promise<ScoredDecision[]> {
  const byEpisode = new Map<string, DecisionRef[]>();
  for (const ref of sample) byEpisode.set(ref.hash, [...(byEpisode.get(ref.hash) ?? []), ref]);
  const rowsOf = input.features === undefined ? undefined : readFeatureRows(input.engine, input.features, join(input.dir, "features"));
  const found = new Map<DecisionRef, ScoredDecision>();
  for (const [hash, refs] of byEpisode) {
    const { seqs, observations, choices, candidates, sheets } = await decisionsOf(input, hash, seen);
    const rows = rowsOf?.(hash, seqs);
    if (rowsOf !== undefined && rows === undefined) throw new NativeRescoreError("the rows a sampled decision was played with are missing");
    for (const ref of refs) {
      const at = seqs.indexOf(ref.request_seq);
      // The ref was read from this file: its request is among the Episode's decisions.
      const observation = observations[at] as (typeof observations)[number];
      const row = rows?.[at];
      const block = sheets?.[at];
      if (input.sheet !== undefined && block === undefined) throw new NativeRescoreError("the opponent sheet block a sampled decision was played with is missing");
      found.set(ref, {
        key: priorsKey(ref.game, ref.player, ref.request_seq),
        choice: choices[at] as string,
        query: {
          schema_version: 1,
          identity: observation.identity,
          observation,
          candidates: candidates[at],
          ...(row === undefined ? {} : { candidate_features: row }),
          ...(block === undefined ? {} : { opponent_sheet: block }),
          sampling: { kind: "sample", u: sampleU({ seed: ref.seed, game: ref.game, player: ref.player, policy_id: ref.policy_id, request_seq: ref.request_seq }), ...(input.temperature_ppm === undefined ? {} : { temperature_ppm: input.temperature_ppm }), ...(input.truncation_min_ppm === undefined ? {} : { truncation: { kind: "threshold", min_ppm: input.truncation_min_ppm } }) },
          policy_id: ref.policy_id,
        } as PolicyQueryInput,
      });
    }
  }
  return sample.map((ref) => found.get(ref) as ScoredDecision);
}

/** The draw of a sampled decision's query (its `u`, and the play's temperature and truncation when it has them): what a combined query asks the worker to pick with. */
function pickOf(query: PolicyQueryInput): { u: number; temperature_ppm?: number; truncation?: { kind: "threshold"; min_ppm: number } } {
  const { kind: _kind, ...pick } = query.sampling as { kind: "sample"; u: number; temperature_ppm?: number; truncation?: { kind: "threshold"; min_ppm: number } };
  return pick;
}

/** Wrap what a worker's failure is in the rule it broke (its own words are not repeated). */
const workerFailure = (error: unknown): NativeRescoreError => (error instanceof NativeRescoreError ? error : new NativeRescoreError(`the batch-1 worker could not score the sample (${error instanceof Error ? error.name : "failure"})`));

/** The probabilities at the play's temperature, in ppm: the played ones are tempered by the policy, the worker's prior is at temperature 1. */
export function temperedPpm(prior_ppm: readonly number[], temperature_ppm: number | undefined): number[] {
  if (temperature_ppm === undefined) return [...prior_ppm];
  const p = prior_ppm.map((ppm) => (ppm / 1_000_000) ** (1_000_000 / temperature_ppm));
  const total = p.reduce((a, b) => a + b, 0);
  return p.map((x) => Math.round((x / total) * 1_000_000));
}

function countGraphs(refs: readonly DecisionRef[], sample: readonly DecisionRef[]): NonNullable<RescoreSeen["graphs"]> {
  const of = (list: readonly DecisionRef[], graph: string): number => list.filter((ref) => ref.graph === graph).length;
  return Object.fromEntries([...new Set(refs.map((ref) => ref.graph as string))].sort().map((graph) => [graph, { decisions: of(refs, graph), sampled: of(sample, graph) }]));
}

interface PartScore {
  scored: number;
  differing: number;
  largest: number;
  unmatched: boolean;
}

/** Batch-1 workers that start before the sample is known (`early_checks`). */
export interface ReadyWorkers {
  /** The next worker for `rescoreAttempt`: one that has begun to start, or a new one when there is none left. */
  worker: () => RescoreWorker;
  /** Ends those that were not handed out. */
  close: () => Promise<void>;
}

/** Begins to start `count` workers now. One whose early start failed is replaced by a new one when it is used: only a start that fails then fails the re-score, as without this. */
export function readyWorkers(make: () => RescoreWorker, count: number): ReadyWorkers {
  const begin = (): { worker: RescoreWorker; started: Promise<boolean> } => {
    const worker = make();
    return { worker, started: worker.start().then(() => true, () => false) };
  };
  const waiting = Array.from({ length: count }, begin);
  return {
    worker: () => {
      const next = waiting.shift();
      if (next === undefined) return make();
      let used = next.worker;
      return {
        start: async () => {
          if (await next.started) return;
          await used.close().catch(() => undefined);
          used = make();
          await used.start();
        },
        ask: (battle, query) => used.ask(battle, query),
        evaluate: (battle, query) => used.evaluate(battle, query),
        close: () => used.close(),
      };
    },
    close: async () => {
      await Promise.all(waiting.splice(0).map(({ worker, started }) => worker.close().catch(() => undefined).then(() => started)));
    },
  };
}

/** Scores one part of the sample on a worker of its own. A part that fails asks the others to stop: the attempt is void. */
async function scorePart(input: RescoreInput, queries: readonly ScoredDecision[], played: ReadonlyMap<string, readonly number[]>, halt: { asked: boolean }): Promise<PartScore> {
  const worker = input.worker();
  const score: PartScore = { scored: 0, differing: 0, largest: 0, unmatched: false };
  try {
    await worker.start();
    for (const { key, query, choice } of queries) {
      if (halt.asked) break;
      // One forward answers both: the T=1 prior the gate compares and the action the play's own draw (`u`, temperature, truncation) takes from the same pass.
      const prior = await worker.evaluate("rescore", { ...query, sampling: { kind: "evaluate", pick: pickOf(query) } } as EvaluateQueryInput);
      if (prior.choice === undefined) throw new PolicyReplyError("a combined query was answered with no choice");
      if (prior.choice !== choice) score.differing += 1;
      const mine = temperedPpm(prior.prior_ppm, input.temperature_ppm);
      const theirs = played.get(key);
      if (theirs === undefined || theirs.length !== mine.length) score.unmatched = true;
      else for (const [i, ppm] of theirs.entries()) score.largest = Math.max(score.largest, Math.abs(ppm - (mine[i] as number)));
      score.scored += 1;
    }
  } catch (error) {
    halt.asked = true;
    throw workerFailure(error);
  } finally {
    // A worker that cannot close does not hide why the sample was not scored.
    await worker.close().catch(() => undefined);
  }
  return score;
}

/**
 * Score the attempt's sample again at batch 1. Nothing is started when the attempt has no policy decision. The worker's probabilities (at the play's
 * temperature) are held to the played ones: a difference above `bound_ppm`, a sampled decision with no played priors or a list of another length fails
 * with `NativeRescoreError`, after the whole sample is scored, with the figures on the error. A differing action alone is counted, not a failure.
 */
export async function rescoreAttempt(input: RescoreInput): Promise<RescoreSeen> {
  const clock = input.clock ?? ((): number => performance.now());
  const t0 = clock();
  const verified = new Map<string, Verified>();
  const refs = await decisionRefs(input, verified);
  const sample = rescoreSample(refs);
  const seen = (differing: number, largest: number): RescoreSeen => ({ attempt: input.attempt, decisions: refs.length, sampled: sample.length, ...(input.every_graph === true ? { graphs: countGraphs(refs, sample) } : {}), differing, max_prior_diff_ppm: largest, bound_ppm: input.bound_ppm, ms: Math.round(clock() - t0) });
  if (sample.length === 0) return seen(0, 0);
  const queries = await queriesOf(input, sample, verified);
  const played = input.played(queries);
  const count = Math.min(input.processes ?? 1, queries.length);
  const parts = Array.from({ length: count }, (_, part) => queries.filter((_query, at) => at % count === part));
  const halt = { asked: false };
  const ended = await Promise.allSettled(parts.map((part) => scorePart(input, part, played, halt)));
  for (const part of ended) if (part.status === "rejected") throw part.reason;
  const scores = ended.flatMap((part) => (part.status === "fulfilled" ? [part.value] : []));
  // Every part scored all it was given, or threw above: counted all the same, so that no part can be missing without a word.
  if (scores.reduce((sum, { scored }) => sum + scored, 0) !== queries.length) throw new NativeRescoreError("the re-score did not score every sampled decision");
  const differing = scores.reduce((sum, part) => sum + part.differing, 0);
  const largest = Math.max(...scores.map((part) => part.largest));
  const unmatched = scores.some((part) => part.unmatched);
  const result = seen(differing, largest);
  if (unmatched) throw new NativeRescoreError("a sampled decision has no played priors of its candidates' count: the host left none, or another list", result);
  if (largest > input.bound_ppm) throw new NativeRescoreError(`the batch-1 re-score's probabilities differ from the native play's by more than the reviewed bound (${largest} ppm over ${input.bound_ppm}): the generation's checkpoint answers differently at batch 1`, result);
  return result;
}
