// The training loader (ADR-009 §4): the one way an Episode becomes training
// data. It fails closed. It reads each Episode through `readEpisode` (the
// schema, the class and rights pair, the player's own channel and team, the
// collection rules) and then accepts only a synthetic `league` Episode that
// no EvaluationRunManifest lists. Every refusal is a TrainingLoaderError;
// nothing is skipped, so a breach of the evaluation/training split is visible.
// It writes a stream of TrainingExample lines (no provenance, so no seed or
// opponent id can reach a model) and the TrainingSet manifest that Python
// checks against the stream.

import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { ajvFor } from "@areneon/schema/ajv";
import evaluationRunManifestSchema from "@areneon/schema/contracts/v1/evaluation-run-manifest.schema.json" with { type: "json" };
import trainingExampleSchema from "@areneon/schema/contracts/v1/training-example.schema.json" with { type: "json" };
import trainingSetSchema from "@areneon/schema/contracts/v1/training-set.schema.json" with { type: "json" };
import type { EvaluationRunManifest } from "@areneon/schema/types/v1/evaluation-run-manifest.ts";
import type { TrainingExample } from "@areneon/schema/types/v1/training-example.ts";
import type { TrainingSet } from "@areneon/schema/types/v1/training-set.ts";
import { type FeatureConfigs, createFeatureMemo, FeatureBuildError } from "./candidate-features.ts";
import { buildFeatures, configuredSetHash } from "./feature-build.ts";
import { jcs, jcsFast, type Json } from "./canonical-json.ts";
import type { Engine } from "./engine.ts";
import { featureRowsProblem } from "./feature-rows.ts";
import { createSheetBuilder, sheetForChannel, type SheetSetup } from "./belief-features.ts";
import type { SheetClock } from "./sheet-clock.ts";
import type { SheetRegime } from "./sheet-regimes.ts";
import { opponentSheetProblem } from "./opponent-sheet.ts";
import type { SheetCounts } from "./sheet-counts.ts";
import { type ChunkLimits, ChunkedFileWriter, checkStringLength } from "./chunked-file.ts";
import { enumerateCandidates, EnumerationError } from "./choices.ts";
import { type Episode, episodeHash } from "./episode.ts";
import { decisionObservations, readEpisodeObserved } from "./episode-io.ts";
import type { Observation } from "./observation.ts";
import { nodeSha256, playerChannel } from "./player-channel.ts";
import { decodeRequest, RequestDecodeError } from "./request.ts";
import { decodeRequestShared } from "./request-shared.ts";
import type { SyntheticTeamHashes } from "./team-class.ts";
import { sheetRegimeOf } from "./team-sheet-binding.ts";
import { episodeWaiting, withTakenSlots } from "./waiting-switches.ts";

export type { EvaluationRunManifest, TrainingExample, TrainingSet };

export class TrainingLoaderError extends Error {
  override name = "TrainingLoaderError";
  /** A stable code for the refusals that have one (`class_floor`); absent for the others. */
  readonly code: string | undefined;
  constructor(message: string, options?: ErrorOptions & { code?: string }) {
    super(message, options);
    this.code = options?.code;
  }
}

const validManifest = ajvFor("contract").compile(evaluationRunManifestSchema);
const validSet = ajvFor("contract").compile(trainingSetSchema);
const validExample = ajvFor("contract").compile(trainingExampleSchema);

/** True when `hashes` is strictly ascending: sorted and without a repeat. */
const strictlyAscending = (hashes: readonly string[]): boolean => hashes.every((h, i) => i === 0 || (hashes[i - 1] as string) < h);

/**
 * Read an EvaluationRunManifest: the schema, then what the profile cannot
 * say (it has no uniqueItems): the hashes are sorted and unique.
 */
export function readEvaluationRunManifest(value: unknown): EvaluationRunManifest {
  if (!validManifest(value)) throw new TrainingLoaderError(`invalid EvaluationRunManifest: ${JSON.stringify(validManifest.errors)}`);
  const manifest = structuredClone(value) as unknown as EvaluationRunManifest;
  if (!strictlyAscending(manifest.episode_hashes)) {
    throw new TrainingLoaderError(`the EvaluationRunManifest of run ${manifest.run_id} must list its Episode hashes sorted and unique`);
  }
  return manifest;
}

/** The most candidates a search label covers (ADR-026 erratum E2 decision 4, `k_max`). The schema's `maxItems` says the same. */
export const SEARCH_K_MAX = 16;

/**
 * The `search_target` rules the profile cannot say (ADR-026 erratum E2 decision 4): the example carries candidates, `prior_ppm`
 * has one entry per candidate, and the entries are ascending by candidate index, unique, in range and non-pending. Null when it
 * holds. The words name no value of the example.
 */
export function searchTargetProblem(example: Pick<TrainingExample, "candidates" | "search_target">): string | null {
  const target = example.search_target;
  if (target === undefined) return null;
  const candidates = example.candidates;
  if (candidates === undefined) return "a search_target needs the example's candidates";
  if (target.prior_ppm.length !== candidates.length) return "the search_target prior_ppm must have one entry per candidate";
  if (target.entries.length > SEARCH_K_MAX) return `the search_target holds more than ${SEARCH_K_MAX} entries`;
  let previous = -1;
  let searched = 0;
  for (const entry of target.entries) {
    if (entry.candidate <= previous) return "the search_target entries must be ascending by candidate index and unique";
    previous = entry.candidate;
    const candidate = candidates[entry.candidate];
    if (candidate === undefined) return "a search_target entry names a candidate the example does not have";
    if (candidate.pending) return "a search_target entry names a pending candidate";
    searched += target.prior_ppm[entry.candidate] ?? 0;
  }
  if (searched < 1) return "the search_target prior_ppm of the searched entries must sum to at least 1";
  return null;
}

/**
 * Read a TrainingSet: the schema, then what the profile cannot say: sorted
 * and unique hash lists, and a learner_ready set names the policy it trains
 * (ADR-010 §5; the examples' own fields are checked by the stream check).
 */
export function readTrainingSet(value: unknown): TrainingSet {
  if (!validSet(value)) throw new TrainingLoaderError(`invalid TrainingSet: ${JSON.stringify(validSet.errors)}`);
  const set = structuredClone(value) as unknown as TrainingSet;
  for (const field of ["episode_hashes", "evaluation_manifest_hashes"] as const) {
    if (!strictlyAscending(set[field])) throw new TrainingLoaderError(`the TrainingSet's ${field} must be sorted and unique`);
  }
  if (set.learner_ready === true && set.behaviour_policy_id === undefined) {
    throw new TrainingLoaderError("a learner_ready TrainingSet must name its behaviour_policy_id");
  }
  if (set.routed_behaviour_policy_id !== undefined) {
    if (set.learner_ready !== true || set.behaviour_policy_id === undefined) throw new TrainingLoaderError("a TrainingSet's routed_behaviour_policy_id needs learner_ready and behaviour_policy_id");
    if (set.routed_behaviour_policy_id === set.behaviour_policy_id) throw new TrainingLoaderError("a TrainingSet's routed_behaviour_policy_id must differ from its behaviour_policy_id");
  }
  const labels = set.search_labels;
  if (labels !== undefined) {
    if (labels.labelled !== set.examples) throw new TrainingLoaderError("the TrainingSet's search_labels.labelled must equal its examples");
    const reasons = labels.refused.map((entry) => entry.reason);
    if (!strictlyAscending(reasons)) throw new TrainingLoaderError("the TrainingSet's search_labels.refused must be sorted by reason and unique");
  }
  return set;
}

/**
 * Read a TrainingExample: the schema, then what the profile cannot say: when
 * it carries `candidates`, its `choice` is one of them (ADR-010 §5). Whether
 * a stream's examples all carry them is the stream check's (learner_ready).
 */
export function readTrainingExample(value: unknown, owned = false): TrainingExample {
  if (!validExample(value)) throw new TrainingLoaderError(`invalid TrainingExample: ${JSON.stringify(validExample.errors)}`);
  // `owned`: the caller built `value` for this call and keeps no other reference, so it is returned as it is (the stream's examples, #1686).
  const example = (owned ? value : structuredClone(value)) as unknown as TrainingExample;
  if (example.candidate_features !== undefined) {
    const problem = featureRowsProblem(example.candidate_features);
    if (problem !== null) throw new TrainingLoaderError(`${problem} (${example.episode_hash} #${example.observation.identity.request_seq})`);
  }
  if (example.opponent_sheet !== undefined) {
    const problem = opponentSheetProblem(example.opponent_sheet);
    if (problem !== null) throw new TrainingLoaderError(`opponent_sheet: ${problem} (${example.episode_hash} #${example.observation.identity.request_seq})`);
  }
  const targetProblem = searchTargetProblem(example);
  if (targetProblem !== null) throw new TrainingLoaderError(`${targetProblem} (${example.episode_hash} #${example.observation.identity.request_seq})`);
  if (example.candidates !== undefined && !example.candidates.some((candidate) => candidate.choice === example.choice)) {
    throw new TrainingLoaderError(
      `the choice "${example.choice}" of ${example.episode_hash} #${example.observation.identity.request_seq} is not among its ${example.candidates.length} candidates`,
    );
  }
  return example;
}

export interface EvaluationRunInput {
  run_id: string;
  sealed: boolean;
  /** The run's Episodes. Each must be an `evaluation` Episode of this run and sealed flag. */
  episodes: readonly Episode[];
}

/**
 * The evaluation job's writer (ADR-009 §4, once per run after its last
 * Episode): the run's Episode hashes, sorted and unique, and nothing else,
 * so a sealed run's manifest is hash-only. An Episode that is not an
 * evaluation Episode of this run, or a repeated one, is refused.
 */
export async function evaluationRunManifest({ run_id, sealed, episodes }: EvaluationRunInput): Promise<EvaluationRunManifest> {
  const hashes = new Set<string>();
  for (const [index, episode] of episodes.entries()) {
    const collection = episode.provenance.collection;
    if (collection?.kind !== "evaluation" || collection.run_id !== run_id || collection.sealed !== sealed) {
      throw new TrainingLoaderError(`Episode ${index} is not an evaluation Episode of run ${run_id} with sealed ${sealed}`);
    }
    const hash = await episodeHash(episode, nodeSha256);
    if (hashes.has(hash)) throw new TrainingLoaderError(`Episode ${index} (${hash}) is given twice`);
    hashes.add(hash);
  }
  return readEvaluationRunManifest({ schema_version: 1, run_id, sealed, episode_hashes: [...hashes].sort() });
}

export interface TrainingInput {
  /** Stored Episodes, as read from JSON: each is checked, none is trusted. */
  episodes: readonly unknown[];
  /** Every EvaluationRunManifest there is (sealed ones are hash-only). */
  evaluation_manifests: readonly unknown[];
  /** The synthetic teams there are (hashes), as `readEpisode` requires. */
  known_synthetic: SyntheticTeamHashes;
  /**
   * The one policy whose own seats train (ADR-010 §1): an Episode whose
   * `provenance.behaviour_policy_id` differs is refused, so a frozen
   * opponent's or a baseline's decisions never enter the update. Recorded in
   * the TrainingSet.
   */
  behaviour_policy_id: string;
  /**
   * The pair's second behaviour id of a native generation (ADR-032 section 4): the routed Showdown games are played by the stdio worker
   * under the pair's other id, so an Episode of either id trains. Different from `behaviour_policy_id` (the caller derives that one as the
   * pair's `native-wave` id; a policy id is a digest, so this module cannot tell). Recorded in the TrainingSet only when given, so every
   * set without it keeps its bytes.
   */
  routed_behaviour_policy_id?: string;
  /**
   * The key of a private run (a run on public or own teams beside the generated ones). Then every Episode must be private, carry the stored
   * private class floor and belong to this very run, and the set is private. Absent, every private Episode is refused.
   */
  private_run?: string;
  /** The engine each Episode is read on (the own-team stat check); absent, the live pin. A contract sample names its frozen engine. */
  engine?: Engine;
  /**
   * The run's candidate feature set (ADR-022 section 3), when it names one: every example then carries
   * `candidate_features` recomputed here with the same builder the play-time actor used, from the Episode's own
   * channel prefix, its own team and the example's candidates (features are derived, never stored in an Episode).
   * Absent, no example has the field and every byte of the stream is as before. A decision the builder cannot
   * feature is a `TrainingLoaderError` (the game that played it forfeited, so no Episode should hold it).
   */
  features?: {
    engine: Engine;
    configs: FeatureConfigs;
    /**
     * The rows another process already recomputed for an Episode, by its hash (#1185; see `feature-recompute.ts`): used
     * only when they are one entry per decision, otherwise the rows are recomputed here. They are the same function
     * of the same Episode, so the stream's bytes do not depend on whether this is given or what it returns.
     */
    precomputed?: (hash: string, request_seqs: readonly number[]) => readonly NonNullable<TrainingExample["candidate_features"]>[] | undefined;
  };
  /**
   * The run's opponent sheet source (ADR-027 slice 4), when it names one: every example then carries `opponent_sheet`
   * recomputed here by `sheetForChannel`, the function the play-time seat called, from the Episode's own channel prefix and
   * own team (the block is derived, never stored in an Episode). One builder per Episode, as at play time (the counts are a
   * game's). A builder refusal is the `unknown` block, as it was sent; a defect of the run is thrown.
   */
  sheet?: SheetSetup & {
    /**
     * The blocks the play-time seats left for an Episode (`sheet-recompute.ts`, #1315), by its hash; used only when there is one per
     * decision, otherwise the blocks are recomputed here. The same function of the same Episode, so no stream byte depends on it.
     */
    precomputed?: (hash: string, request_seqs: readonly number[]) => readonly NonNullable<TrainingExample["opponent_sheet"]>[] | undefined;
    /** Times the reading or rebuilding of the blocks and counts the Episodes rebuilt. Observes only; never changes a byte. */
    clock?: SheetClock;
  };
  /**
   * The formats the run's games may have (ADR-027 5a, only a run with `sheet_regimes`: the closed format and the open one): the loader
   * reads each game's regime from its Episode's own version manifest and refuses an Episode of any other format. With `sheet`, the
   * block is recomputed by the regime of each Episode's format: the belief's block for a closed-format game, the engine sheet with
   * `brought_ppm` from the belief for an open-format one (ADR-027 section 3). Absent: no format check (a single-format run, every game closed).
   */
  formats?: readonly string[];
}

export interface TrainingStream {
  /** The stream's records, in order: Episodes by hash, each Episode's decisions in request order. */
  examples: TrainingExample[];
  /** The stream as stored: the JCS bytes of each example, each line ended by a newline. */
  stream: string;
  set: TrainingSet;
}

/**
 * Where a stream's lines go: a file written in chunks (`path`, the way a generation
 * is written: no string holds the whole stream), and the limits on string sizes.
 */
export interface StreamOptions extends ChunkLimits {
  path: string;
}

const sha256Text = (text: string): Promise<string> => nodeSha256(new TextEncoder().encode(text));

/** The game score from the player's view (ADR-010 §1). */
const outcomeOf = ({ player, result }: Episode): NonNullable<TrainingExample["outcome"]> =>
  result.winner === null ? "tie" : result.winner === player ? "win" : "loss";

/**
 * One decision as a learner-ready TrainingExample. The candidates are
 * `enumerateCandidates` on the observation's own request (the `|request|`
 * line that ends its log), in canonical order, with their pending flags,
 * without the slots the player's own waiting switches take (`waiting`);
 * no CloneJudge verdict is used. Refused: a request the enumerator or
 * decoder does not understand, a `choice` that is not among the candidates,
 * and an example the schema refuses (more candidates than N_max).
 */
export function trainingExample(
  { observation, choice, outcome, episode_hash, candidate_features, opponent_sheet, waiting }: Pick<TrainingExample, "observation" | "choice" | "episode_hash" | "candidate_features" | "opponent_sheet"> & { outcome: NonNullable<TrainingExample["outcome"]>; waiting?: readonly number[] | undefined },
  owned = false,
): TrainingExample {
  const line = observation.log.at(-1) as string;
  let candidates;
  try {
    candidates = enumerateCandidates(withTakenSlots(decodeRequestShared(line.slice("|request|".length)), waiting)).candidates;
  } catch (error) {
    if (!(error instanceof EnumerationError || error instanceof RequestDecodeError)) throw error;
    throw new TrainingLoaderError(`the request of ${episode_hash} #${observation.identity.request_seq} has no candidates: ${error.message}`, { cause: error });
  }
  return readTrainingExample({ schema_version: 1, episode_hash, observation, choice, candidates, ...(candidate_features === undefined ? {} : { candidate_features }), ...(opponent_sheet === undefined ? {} : { opponent_sheet }), outcome }, owned);
}

/** The Episode's TrainingExamples, one per decision (only those of `only`'s request numbers when given: the label stream, #1290). */
export async function examplesOf(episode: Episode, hash: string, features: TrainingInput["features"], sheet: TrainingInput["sheet"], only?: ReadonlySet<number>, known?: readonly Observation[], regime: SheetRegime = "closed"): Promise<TrainingExample[]> {
  // Contract (#1686): each example is the reader's own, not a copy: it holds the observation, candidate_features and opponent_sheet it was built from
  // (shared, read-only; the stream only prints them) and the examples are for printing or reading, never for editing.
  // `known` are the observations `readTrainingObserved` built while checking this very Episode: the same bytes, built once (#1192).
  const observations = known ?? (await decisionObservations(episode));
  const outcome = outcomeOf(episode);
  const waiting = episodeWaiting(episode);
  const memo = createFeatureMemo(); // one Episode is one game, as at play time; the memo never changes a byte
  const given = features?.precomputed?.(hash, observations.map((o) => o.identity.request_seq));
  const rows = given?.length === episode.decisions.length ? given : undefined;
  const clocked = <T>(work: () => T): T => (sheet?.clock === undefined ? work() : sheet.clock.load(work));
  const givenSheets = clocked(() => sheet?.precomputed?.(hash, observations.map((o) => o.identity.request_seq)));
  const sheets = givenSheets?.length === episode.decisions.length ? givenSheets : undefined;
  const builder = sheet === undefined || sheets !== undefined ? undefined : createSheetBuilder({ engine: sheet.engine, vocabulary: sheet.vocabulary, port: sheet.port, scenario_id: sheet.scenario_id }, regime);
  if (sheet !== undefined) sheet.clock?.loaded(sheets === undefined);
  return episode.decisions.flatMap(({ choice }, i) => {
    const observation = observations[i] as TrainingExample["observation"];
    if (only !== undefined && !only.has(observation.identity.request_seq)) return [];
    return [trainingExample({
      observation,
      choice,
      outcome,
      episode_hash: hash,
      waiting: waiting.get(observation.identity.request_seq),
      ...(features === undefined ? {} : { candidate_features: rows?.[i] ?? featuresOf(episode, observation, hash, features, memo, waiting.get(observation.identity.request_seq)) }),
      ...(sheets !== undefined ? { opponent_sheet: sheets[i] as NonNullable<TrainingExample["opponent_sheet"]> } : builder === undefined ? {} : { opponent_sheet: clocked(() => sheetOf(builder, observation, episode)) }),
    }, true)];
  });
}

/** The opponent sheet block of one decision, recomputed from the channel prefix and the own team; an oracle block is never training data. */
function sheetOf(builder: ReturnType<typeof createSheetBuilder>, observation: TrainingExample["observation"], episode: Episode): NonNullable<TrainingExample["opponent_sheet"]> {
  return trainingSheet(sheetForChannel(builder, { player: observation.player, lines: observation.log, team: episode.team.team }));
}

function trainingSheet(block: ReturnType<typeof sheetForChannel>): NonNullable<TrainingExample["opponent_sheet"]> {
  if (block.source.kind === "oracle-diagnostic") throw new TrainingLoaderError("an oracle-diagnostic opponent sheet is never training data");
  return block as NonNullable<TrainingExample["opponent_sheet"]>;
}

/**
 * The opponent sheet block of every decision of an Episode, in decision order, with the builder's counts: what `examplesOf` puts in the
 * stream, for a caller that needs the blocks beside it (the native writer audits the played tensors over them). `observations` are the
 * Episode's own, one per decision.
 */
export function episodeSheets(episode: Episode, hash: string, sheet: SheetSetup, formats: readonly string[] | undefined, observations: readonly Observation[]): EpisodeSheets {
  return buildSheets(sheet, sheetTask(episode, hash, formats, observations));
}

/** The opponent sheet blocks of one Episode, in decision order, with the builder's counts. */
export interface EpisodeSheets {
  blocks: NonNullable<TrainingExample["opponent_sheet"]>[];
  counts: SheetCounts;
}

/**
 * What the blocks of one Episode are built from: the seat's own channel up to its last decision, how many of its lines each decision saw, its own
 * team and the regime of the Episode's format. Plain data, so another thread can build them (`buildSheets`).
 */
export interface SheetTask {
  player: Observation["player"];
  lines: readonly string[];
  ends: readonly number[];
  team: Episode["team"]["team"];
  regime: SheetRegime;
}

export function sheetTask(episode: Episode, hash: string, formats: readonly string[] | undefined, observations: readonly Observation[]): SheetTask {
  const lines = observations.at(-1)?.log ?? [];
  for (const { player, log } of observations) {
    if (player !== episode.player || !log.every((line, at) => line === lines[at])) throw new TrainingLoaderError(`the observations of ${hash} are not of one growing channel`);
  }
  return { player: episode.player, lines, ends: observations.map(({ log }) => log.length), team: episode.team.team, regime: checkRegime(episode, hash, formats) };
}

/** The blocks of a task, by one builder over the growing channel: a pure function of the task and the setup. */
export function buildSheets(sheet: SheetSetup, { player, lines, ends, team, regime }: SheetTask): EpisodeSheets {
  const builder = createSheetBuilder(sheet, regime);
  const blocks = ends.map((end) => trainingSheet(sheetForChannel(builder, { player, lines: lines.slice(0, end), team })));
  return { blocks, counts: builder.counts() };
}

/**
 * A mixed-format run's Episode (ADR-027 5a): its manifest's format is one of the run's. Returns the Episode's sheet regime, the
 * one its block is recomputed under (`closed` for a run without `formats`, whose games are all of the one closed format).
 */
function checkRegime(episode: Episode, hash: string, formats: readonly string[] | undefined): SheetRegime {
  if (formats === undefined) return "closed";
  const { showdown_commit, format_id } = episode.provenance.manifest;
  if (!formats.includes(format_id)) throw new TrainingLoaderError(`Episode ${hash} was played in ${format_id}, which is none of the run's formats`);
  return sheetRegimeOf(showdown_commit, format_id);
}

/** The recomputed rows of every decision of an Episode, in decision order: what the stream carries, computed on their own (#1185). */
export async function episodeFeatureRows(episode: Episode, hash: string, features: NonNullable<TrainingInput["features"]>): Promise<NonNullable<TrainingExample["candidate_features"]>[]> {
  const observations = await decisionObservations(episode);
  const memo = createFeatureMemo();
  const waiting = episodeWaiting(episode);
  return observations.map((observation) => featuresOf(episode, observation, hash, features, memo, waiting.get(observation.identity.request_seq)));
}

/** The rows of one decision, recomputed from what the play-time actor had: the channel up to the request, the own team, the candidates. */
function featuresOf(
  episode: Episode,
  observation: TrainingExample["observation"],
  hash: string,
  { engine, configs }: NonNullable<TrainingInput["features"]>,
  memo: ReturnType<typeof createFeatureMemo>,
  waiting: readonly number[] | undefined,
): NonNullable<TrainingExample["candidate_features"]> {
  const line = observation.log.at(-1) as string;
  try {
    const candidates = enumerateCandidates(withTakenSlots(decodeRequest(line.slice("|request|".length)), waiting)).candidates;
    const channel = playerChannel({ schema_version: 1, data_class: observation.data_class, player: observation.player, lines: observation.log }, sheetRegimeOf(episode.provenance.manifest.showdown_commit, episode.provenance.manifest.format_id));
    return buildFeatures(engine, configs, channel, episode.team.team, candidates, memo);
  } catch (error) {
    if (!(error instanceof FeatureBuildError || error instanceof EnumerationError || error instanceof RequestDecodeError)) throw error;
    throw new TrainingLoaderError(`the candidate features of ${hash} #${observation.identity.request_seq} cannot be built: ${error.message}`, { cause: error });
  }
}

/**
 * Build the training stream and its TrainingSet from stored Episodes.
 * Refused, each as a TrainingLoaderError:
 * - an Episode `readEpisode` refuses (its message is kept);
 * - one that is not synthetic with cc0-synthetic rights: private data is
 *   never loaded (it would make the stream private, which is not built yet);
 * - one with no `collection` record, or of kind `evaluation` or `sparring`:
 *   only `league` trains (C4);
 * - one whose hash an EvaluationRunManifest lists, which catches an
 *   evaluation Episode written under a wrong label;
 * - one played by another policy than `behaviour_policy_id` (ADR-010 §1);
 * - a decision whose `choice` is not among the candidates `enumerateCandidates`
 *   returns for its request (ADR-010 §5);
 * - the same Episode or manifest twice, an invalid manifest, or no Episode.
 * Every example carries `candidates` and `outcome`, so the set is `learner_ready`.
 * A relabelled copy of an evaluation Episode has other bytes and so another
 * hash: only the storage partition catches it, not this check.
 */
export async function loadTrainingSet(input: TrainingInput, limits: ChunkLimits = {}): Promise<TrainingStream> {
  const examples: TrainingExample[] = [];
  const pieces: string[] = [];
  let chars = 0;
  const set = await streamTraining(input, memoryFeed(input), limits, (example, line) => {
    examples.push(example as TrainingExample);
    pieces.push(line);
    chars += line.length;
    // The stream as one string must fit one: a larger one is written with `writeTrainingStream`.
    if (limits.max_string_chars !== undefined && chars > limits.max_string_chars) {
      throw new TrainingLoaderError(`the stream is over ${limits.max_string_chars} characters: write it with writeTrainingStream, not as one string`);
    }
  }, setClass(input));
  return { examples, stream: pieces.join(""), set };
}

/**
 * The same checks and the same bytes as `loadTrainingSet`, with the stream written
 * to `options.path` in chunks as the examples are made and none kept: neither the
 * stream nor the examples are ever held whole, so a stream over Node's string limit
 * (about 512 MB) is no problem (#998). The file is flushed to disk; the TrainingSet
 * (its `stream_sha256` is the file's digest) is returned. The file is left behind
 * when a check refuses: the caller discards the directory it wrote into.
 */
export async function writeTrainingStream(input: TrainingInput, options: StreamOptions): Promise<TrainingSet> {
  const writer = new ChunkedFileWriter(options.path, options);
  try {
    const set = await streamTraining(input, memoryFeed(input), options, (_example, line) => writer.write(line), setClass(input));
    writer.finish();
    return set;
  } finally {
    writer.close();
  }
}

/** An Episode stored as JSON under the hash it is addressed by (`episodes/<hash>.json` of a generation). */
export interface StoredEpisode {
  hash: string;
  path: string;
}

/** `TrainingInput` for Episodes that are on disk: they are read one at a time and none is kept (#1069). */
export interface StoredTrainingInput extends Omit<TrainingInput, "episodes"> {
  /** In any order; the stream lists them by hash. */
  episodes: readonly StoredEpisode[];
  /**
   * The directory a native writer left each trained seat's training examples in (`spoolExamples`), as `<hash>.jsonl`: the lines the stream holds
   * for that Episode, made from the Episode's one verification (of its persisted bytes). An Episode with a spool file is not read here; one
   * without is read and checked as always.
   */
  spool?: string;
  /**
   * The bodies a native writer kept in memory (`NativeWriterOptions.train.memory`), by Episode hash: the same lines its spool file holds, as the writer
   * made them from the verified Episode. An Episode listed here is taken from it, before its spool file is looked for.
   */
  spooled?: ReadonlyMap<string, Spooled>;
}

/**
 * `writeTrainingStream` for Episodes stored as files: the same checks, the same stream bytes and
 * the same TrainingSet as with the Episodes in memory, but only one Episode is held at a time, so
 * a generation's memory does not grow with its size (#1069). Each file must hold the Episode its
 * name addresses (its recomputed hash is compared), and a repeated hash is refused before any
 * file is read. Episodes are checked as their turn comes in hash order, so a bad Episode is found
 * after the stream is partly written, never before; the caller discards the file on a refusal.
 */
export async function writeStoredTrainingStream(input: StoredTrainingInput, options: StreamOptions): Promise<TrainingSet> {
  const writer = new ChunkedFileWriter(options.path, options);
  try {
    const set = await streamTraining(input, fileFeed(input), options, (_example, line) => writer.write(line), setClass(input));
    writer.finish();
    return set;
  } finally {
    writer.close();
  }
}

/** Every Episode as `[hash, Episode]`, validated, in the order the stream lists them (hash order). */
export type EpisodeFeed = (evaluated: ReadonlySet<string>) => AsyncGenerator<[string, Episode] | [string, Episode, readonly Observation[] | undefined] | [string, Spooled]>;

/** The stream lines of one Episode (all of them, each ended by its newline, as one text) that were made when its persisted bytes were verified (`spoolExamples`). */
export class Spooled {
  readonly text: string;
  readonly lines: number;
  /** How many candidates each line's decision had, for the lines just made (a copy read back holds none). */
  readonly candidates: readonly number[];
  constructor(text: string, lines: number, candidates: readonly number[] = []) {
    this.text = text;
    this.lines = lines;
    this.candidates = candidates;
  }
}

// /2: the header counts the body's lines and characters, so a truncated or extended file is refused without reading it line by line.
const SPOOL_FORMAT = "training-spool/2";

/** What a spool file is made for besides its Episode: the trained policies, the formats, the run's feature set and sheet source, and the spool and example formats. */
export function spoolSetupDigest(setup: {
  behaviour_policy_id: string;
  routed_behaviour_policy_id?: string | undefined;
  features?: TrainSetup["features"] | undefined;
  sheet?: TrainSetup["sheet"] | undefined;
  formats?: readonly string[] | undefined;
  private_run?: string | undefined;
}): string {
  const identity = {
    format: SPOOL_FORMAT,
    example_schema_version: 1,
    behaviour_policy_id: setup.behaviour_policy_id,
    routed_behaviour_policy_id: setup.routed_behaviour_policy_id ?? null,
    formats: setup.formats ?? null,
    features: setup.features === undefined ? null : configuredSetHash(setup.features.engine, setup.features.configs),
    sheet: setup.sheet === undefined ? null : { features_hash: setup.sheet.port.features_hash, scenario_id: setup.sheet.scenario_id },
    ...(setup.private_run === undefined ? {} : { private_run: setup.private_run }),
  };
  return createHash("sha256").update(jcs(identity as unknown as Json), "utf8").digest("hex");
}

/**
 * The body of a spool file (its example lines, each ended by its newline, as one text) and their count, or undefined when there is no
 * file. A file is trusted only for what it says it is for: its header names the Episode hash (and, when `setup` is given, the digest of
 * the run's training setup) and the body's exact length and line count. The file is written whole by `spoolExamples` (written aside, then
 * renamed), so a header that matches and a body of the length it names is the file that was written; a stale file, another Episode's or
 * another run's, one of an older format, and a truncated or extended one are refused.
 */
export function readSpoolBody(path: string, hash: string, setup?: string): { text: string; lines: number } | undefined {
  if (!existsSync(path)) return undefined;
  const file = readFileSync(path, "utf8");
  const end = file.indexOf("\n");
  let head: { format?: unknown; episode_hash?: unknown; setup?: unknown; lines?: unknown; chars?: unknown } = {};
  try {
    head = JSON.parse(end < 0 ? file : file.slice(0, end)) as typeof head;
  } catch {
    // the refusal below
  }
  const body = end < 0 ? "" : file.slice(end + 1);
  const { lines, chars } = head;
  if (
    head.format !== SPOOL_FORMAT ||
    head.episode_hash !== hash ||
    (setup !== undefined && head.setup !== setup) ||
    typeof lines !== "number" ||
    !Number.isSafeInteger(lines) ||
    lines < 0 ||
    chars !== body.length ||
    (body !== "") !== (lines > 0) ||
    (body !== "" && !body.endsWith("\n"))
  ) {
    throw new TrainingLoaderError("a spooled Episode is not the one its name addresses, or was made for another training setup");
  }
  return { text: body, lines };
}

/** The example lines (each ended by its newline) of a spool file, or undefined when there is none; refused as `readSpoolBody` refuses. */
export function readSpool(path: string, hash: string, setup?: string): string[] | undefined {
  const body = readSpoolBody(path, hash, setup);
  if (body === undefined) return undefined;
  const lines = body.text.split("\n");
  lines.pop();
  return lines.map((line) => `${line}\n`);
}

/** What a trained seat's examples are made from (the training input without its Episodes). */
export type TrainSetup = Pick<TrainingInput, "known_synthetic" | "behaviour_policy_id" | "routed_behaviour_policy_id" | "private_run" | "features" | "sheet" | "formats">;

/**
 * The training examples of one Episode, written as `path` (the lines of its part of the stream), from the Episode's one verification
 * (`verified`: what `readEpisodeObserved` built from its persisted bytes). The per-Episode checks of the training pass are made here, before
 * anything is written; the generation-wide ones stay in the pass. The file appears whole or not at all.
 */
export async function spoolExamples(verified: { episode: Episode; observations: readonly Observation[] | undefined }, hash: string, setup: TrainSetup, limits: ChunkLimits, path: string): Promise<Spooled> {
  const { episode, observations } = verified;
  checkTrainingEpisode(episode, hash, setup.behaviour_policy_id, setup.routed_behaviour_policy_id, setup.private_run);
  const regime = checkRegime(episode, hash, setup.formats);
  const lines: string[] = [];
  const candidates: number[] = [];
  for (const example of await examplesOf(episode, hash, setup.features, setup.sheet, undefined, observations, regime)) {
    const line = `${jcsFast(example as unknown as Json)}\n`;
    checkStringLength(line, limits, "a stream line");
    lines.push(line);
    candidates.push((example.candidates as NonNullable<TrainingExample["candidates"]>).length);
  }
  const body = lines.join("");
  const tmp = `${path}.tmp`;
  writeFileSync(tmp, `${jcs({ format: SPOOL_FORMAT, episode_hash: hash, setup: spoolSetupDigest(setup), lines: lines.length, chars: body.length } as unknown as Json)}\n${body}`);
  renameSync(tmp, path);
  return new Spooled(body, lines.length, candidates);
}

function memoryFeed({ episodes, known_synthetic, behaviour_policy_id, routed_behaviour_policy_id, private_run, engine }: TrainingInput): EpisodeFeed {
  return async function* (evaluated) {
    const accepted = new Map<string, { episode: Episode; observations: readonly Observation[] | undefined }>();
    for (const [index, value] of episodes.entries()) {
      const { episode, observations } = await readTrainingObserved(value, index, known_synthetic, behaviour_policy_id, routed_behaviour_policy_id, false, engine, private_run);
      const hash = await episodeHash(episode, nodeSha256);
      if (evaluated.has(hash)) throw new TrainingLoaderError(`Episode ${index} (${hash}) is listed in an EvaluationRunManifest: evaluation games never train`);
      if (accepted.has(hash)) throw new TrainingLoaderError(`Episode ${index} (${hash}) is given twice`);
      accepted.set(hash, { episode, observations });
    }
    if (accepted.size === 0) throw new TrainingLoaderError("no Episode to load");
    for (const hash of [...accepted.keys()].sort()) {
      const kept = accepted.get(hash) as { episode: Episode; observations: readonly Observation[] | undefined };
      yield [hash, kept.episode, kept.observations];
    }
  };
}

/** One stored Episode, read from its file and verified. */
async function readStored({ hash, path, index }: StoredEpisode & { index: number }, { known_synthetic, behaviour_policy_id, routed_behaviour_policy_id, private_run, engine }: StoredTrainingInput): Promise<{ episode: Episode; observations: readonly Observation[] | undefined }> {
  let stored: unknown;
  try {
    stored = JSON.parse(readFileSync(path, "utf8")) as unknown;
  } catch (error) {
    throw new TrainingLoaderError(`Episode ${index} cannot be read from its file: ${(error as Error).name}`, { cause: error });
  }
  // The file is the parse of its own bytes and nobody else holds it: the reader need not copy it (#1686).
  const verified = await readTrainingObserved(stored, index, known_synthetic, behaviour_policy_id, routed_behaviour_policy_id, true, engine, private_run);
  if ((await episodeHash(verified.episode, nodeSha256)) !== hash) throw new TrainingLoaderError(`Episode ${index} is stored under a hash that is not its own`);
  return verified;
}

/**
 * Leaves in `spool` the examples of every Episode the writers left none of (a game played on Showdown), made as the stream pass
 * would make them, so that all Episodes of the stream can be read there before it is written. The stream pass then takes them from there.
 */
export async function spoolTheRest(input: StoredTrainingInput & { spool: string }, limits: ChunkLimits): Promise<void> {
  mkdirSync(input.spool, { recursive: true });
  for (const [index, stored] of input.episodes.entries()) {
    const path = join(input.spool, `${stored.hash}.jsonl`);
    if (!existsSync(path)) await spoolExamples(await readStored({ ...stored, index }, input), stored.hash, input, limits, path);
  }
}

function fileFeed(input: StoredTrainingInput): EpisodeFeed {
  const { episodes, behaviour_policy_id, routed_behaviour_policy_id, private_run, spool, spooled: inMemory, features, sheet, formats } = input;
  const digest = spoolSetupDigest({ behaviour_policy_id, routed_behaviour_policy_id, private_run, features, sheet, formats });
  return async function* (evaluated) {
    const seen = new Set<string>();
    for (const [index, { hash }] of episodes.entries()) {
      if (evaluated.has(hash)) throw new TrainingLoaderError(`Episode ${index} (${hash}) is listed in an EvaluationRunManifest: evaluation games never train`);
      if (seen.has(hash)) throw new TrainingLoaderError(`Episode ${index} (${hash}) is given twice`);
      seen.add(hash);
    }
    if (seen.size === 0) throw new TrainingLoaderError("no Episode to load");
    const order = episodes.map((stored, index) => ({ ...stored, index })).sort((a, b) => (a.hash < b.hash ? -1 : 1));
    for (const { hash, path, index } of order) {
      const held = inMemory?.get(hash);
      if (held !== undefined) {
        yield [hash, held];
        continue;
      }
      const spooled = spool === undefined ? undefined : readSpoolBody(join(spool, `${hash}.jsonl`), hash, digest);
      if (spooled !== undefined) {
        yield [hash, new Spooled(spooled.text, spooled.lines)];
        continue;
      }
      const { episode, observations } = await readStored({ hash, path, index }, input);
      yield [hash, episode, observations];
    }
  };
}

const setClass = ({ private_run }: Pick<TrainingInput, "private_run">): TrainingSet["data_class"] => (private_run === undefined ? "synthetic" : "private");

/** The checks, the examples in stream order and the TrainingSet; `each` gets every example and its line. */
export async function streamTraining(
  { evaluation_manifests, behaviour_policy_id, routed_behaviour_policy_id, features, sheet, formats }: Pick<TrainingInput, "evaluation_manifests" | "behaviour_policy_id" | "routed_behaviour_policy_id" | "features" | "sheet" | "formats">,
  feed: EpisodeFeed,
  limits: ChunkLimits,
  each: (example: TrainingExample | null, line: string) => void,
  data_class: TrainingSet["data_class"] = "synthetic",
): Promise<TrainingSet> {
  if (routed_behaviour_policy_id === "") throw new TrainingLoaderError("a TrainingSet's routed_behaviour_policy_id must not be empty");
  if (routed_behaviour_policy_id === behaviour_policy_id) throw new TrainingLoaderError("a TrainingSet's routed_behaviour_policy_id must differ from its behaviour_policy_id");
  const manifestHashes = new Set<string>();
  const evaluated = new Set<string>();
  for (const value of evaluation_manifests) {
    const manifest = readEvaluationRunManifest(value);
    const hash = await sha256Text(jcs(manifest as unknown as Json));
    if (manifestHashes.has(hash)) throw new TrainingLoaderError(`the EvaluationRunManifest of run ${manifest.run_id} is given twice`);
    manifestHashes.add(hash);
    for (const listed of manifest.episode_hashes) evaluated.add(listed);
  }

  const hashes: string[] = [];
  const digest = createHash("sha256");
  let count = 0;
  for await (const [hash, episode, observed] of feed(evaluated)) {
    hashes.push(hash);
    if (episode instanceof Spooled) {
      // The per-Episode checks and the examples were made when its persisted bytes were verified; the lines are the stream's own.
      // Without a string limit the body goes on whole (one hash update, one write piece); with one, line by line as before.
      count += episode.lines;
      if (limits.max_string_chars === undefined) {
        digest.update(episode.text, "utf8");
        each(null, episode.text);
        continue;
      }
      for (let at = 0; at < episode.text.length; ) {
        const next = episode.text.indexOf("\n", at) + 1;
        const line = episode.text.slice(at, next);
        at = next;
        digest.update(line, "utf8");
        each(null, line);
      }
      continue;
    }
    const regime = checkRegime(episode, hash, formats);
    for (const example of await examplesOf(episode, hash, features, sheet, undefined, observed, regime)) {
      const line = `${jcsFast(example as unknown as Json)}\n`;
      checkStringLength(line, limits, "a stream line");
      digest.update(line, "utf8");
      count++;
      each(example, line);
    }
  }
  return {
    schema_version: 1,
    // The highest class of the Episodes: without `private_run` every private Episode is refused, so the set is synthetic; with it, as in
    // the private loader (`private-training-loader.ts`), nothing else is accepted, so it is private.
    data_class,
    episode_hashes: hashes as TrainingSet["episode_hashes"],
    evaluation_manifest_hashes: [...manifestHashes].sort(),
    learner_ready: true,
    behaviour_policy_id,
    ...(routed_behaviour_policy_id === undefined ? {} : { routed_behaviour_policy_id }),
    examples: count,
    stream_sha256: digest.digest("hex"),
  };
}

export async function readTraining(value: unknown, index: number, known_synthetic: SyntheticTeamHashes, behaviour_policy_id: string, routed_behaviour_policy_id?: string): Promise<Episode> {
  return (await readTrainingObserved(value, index, known_synthetic, behaviour_policy_id, routed_behaviour_policy_id)).episode;
}

/** `readTraining`, with the decision observations its `readEpisode` check built (`undefined` when they are not `decisionObservations`' regime, #1192). */
export async function readTrainingObserved(
  value: unknown,
  index: number,
  known_synthetic: SyntheticTeamHashes,
  behaviour_policy_id: string,
  routed_behaviour_policy_id?: string,
  owned = false,
  engine?: Engine,
  private_run?: string,
): Promise<{ episode: Episode; observations: Observation[] | undefined }> {
  const { episode, observations } = await readEpisodeObserved(value, { known_synthetic, owned, ...(engine === undefined ? {} : { engine }) }).catch((error: Error) => {
    throw new TrainingLoaderError(`Episode ${index} is refused: ${error.message}`, { cause: error });
  });
  checkTrainingEpisode(episode, index, behaviour_policy_id, routed_behaviour_policy_id, private_run);
  return { episode, observations };
}

/**
 * What makes a checked Episode training data: a league Episode of the trained policy's own seats, synthetic with cc0-synthetic rights, and no
 * class floor; for a private run (`private_run`) a private one with the stored floor, of that run.
 */
function checkTrainingEpisode(episode: Episode, index: number | string, behaviour_policy_id: string, routed_behaviour_policy_id?: string, private_run?: string): void {
  const collection = episode.provenance.collection;
  if (collection === undefined) throw new TrainingLoaderError(`Episode ${index} has no collection record: it is not known to be training data`);
  if (collection.kind !== "league") {
    throw new TrainingLoaderError(`Episode ${index} was collected as ${collection.kind}: only a league Episode trains`);
  }
  if (private_run !== undefined) {
    if (episode.data_class !== "private" || collection.class_floor !== "private" || collection.run_id !== private_run) {
      throw new TrainingLoaderError(`Episode ${index} is not a private Episode of this run: a private run trains on nothing else`, { code: "class_floor" });
    }
  } else if (collection.class_floor !== undefined) {
    throw new TrainingLoaderError(`Episode ${index} carries a class floor: it belongs to a private run and never trains a public one`, { code: "class_floor" });
  }
  if (private_run === undefined && (episode.data_class !== "synthetic" || episode.rights !== "cc0-synthetic")) {
    throw new TrainingLoaderError(`Episode ${index} is ${episode.data_class} with ${episode.rights} rights: only synthetic, cc0-synthetic data is loaded`);
  }
  const played = episode.provenance.behaviour_policy_id;
  if (played !== behaviour_policy_id && played !== routed_behaviour_policy_id) {
    const wanted = routed_behaviour_policy_id === undefined ? behaviour_policy_id : `${behaviour_policy_id} or ${routed_behaviour_policy_id}`;
    throw new TrainingLoaderError(`Episode ${index} was played by ${played}, not ${wanted}: only the trained policy's own seats train`);
  }
}
