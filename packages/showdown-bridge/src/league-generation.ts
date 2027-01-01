// One generation of the training loop's A1 play (ADR-010 §1): the frozen pair
// plays its match plan, every seat's Episode is written (a league collection
// record, the seed the battle ran with), and only the Episodes of the pair's
// own seats go through the training loader, which refuses any other policy.
// The plan is a pure function of the run config, the generation and the team
// pool, so a generation that was killed is replayed from the same plan.
//
// Teams are drawn from the committed synthetic fixtures (the golden team, the
// legal paste fixtures and the random-play corpus): the ADR-013 team
// generator is not built yet, and this pool is the interim. Every team drawn
// is reported by its hash, which becomes the team-set manifest of the run.

import type { UnpricedCause } from "./shown-state.ts";
import { closeSync, fsyncSync, mkdirSync, openSync, readFileSync, rmSync, writeSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import type { Engine, PokemonSet } from "./engine.ts";
import { jcs, type Json } from "./canonical-json.ts";
import { type DamageAwareActor, type DamageAwareOptions, damageAwareActor } from "./damage-aware-actor.ts";
import { featureSetIdentity, type BeliefFeatureCounts, type BeliefFeatureSetup, createFeatureMemo, BELIEF_THREATS_PER_FOE, type BeliefThreatsSetup, type FeatureConfigs, type FeatureMemo, FEATURE_SET_3, FEATURE_SET_BELIEF, FEATURE_SET_OUTCOME } from "./candidate-features.ts";
import { configuredSetHash, featureSetOf } from "./feature-build.ts";
import { approvedFeatureSetRebind, FeatureSetRebindError, REBIND_DIR } from "./feature-set-rebind.ts";
import { BELIEF_EVIDENCE_MODES, type BeliefEvidenceMode, type BeliefFeaturesFactory, type BeliefFeaturesPort, createSheetBuilder, type SheetSetup, sheetStatement } from "./belief-features.ts";
import { type SheetCounts, sumSheetCounts } from "./sheet-counts.ts";
import { checkNativeTeams, checkPrivateComponents, classFloor, privateCount, privateRun } from "./private-component.ts";
import { type SheetByOpponent, sheetCountsByOpponent, teamIsPrivate } from "./sheet-by-opponent.ts";
import { checkScenario } from "./mechanics-scenario.ts";
import { activeClosedSheetBelief } from "./closed-sheet-prior.ts";
import { loadDamageAwareConfig, loadDamageAwareConfigV2 } from "./damage-aware-config.ts";
import type { BeliefWorldsFactory } from "./damage-aware-worlds.ts";
import { damageAwarePolicyId } from "./damage-aware-identity.ts";
import { type BaselineGameReport, buildLeagueRunRecord, type LeagueRunRecord } from "./league-run-record.ts";
import { loadMechanicsConfig, withMoveOutcome } from "./mechanics-config.ts";
import { loadOutcomeConfig } from "./outcome-config.ts";
import { loadRulesSnapshot } from "./rules-load.ts";
import { leagueGameStreams, privateTeamSource } from "./league-seed.ts";
import { checkPlanRegimes, planFormats, regimeCounts, resolveRegimes, type SheetRegime } from "./sheet-regimes.ts";
import { episodeFromRecord } from "./episode-io.ts";
import { episodeHash } from "./episode.ts";
import { phasedAsync } from "./phase-log.ts";
import { addSince, countDecisions, profiling, startTimer, timedAsync } from "./profile.ts";
import { guardActor, type LatencyBudget, type PlayedGame } from "./evaluation-harness.ts";
import { firstLegal, GOLDEN_FORMAT, goldenTeamVocabulary, syntheticTeam, TEAMS_DIR, teamFixtureManifest } from "./golden.ts";
import { goldenWorldFactsData } from "./world-facts-data.ts";
import type { AttemptTask, RecordTask, RecordWriter } from "./native-record-task.ts";
import { type NativeAttemptResult, type NativeWriterOptions, type SheetBuild, writeNativeAttempt } from "./native-writer.ts";
import { type HeldRecord, isHeld, type NativeForfeit, type NativeGameRecord, NativeRecordError, type NativeSkip, SKIP_REFUSED_CHOICE, SKIP_READER_CAPACITY, type SkipCause, skipCap } from "./native-episode.ts";
import { resolveFormat, type VersionManifest } from "./formats.ts";
import { nodeSha256 } from "./player-channel.ts";
import { type PolicyClient } from "./policy-worker.ts";
import type { PolicyQueryInput } from "./policy-protocol.ts";
import { type PolicyGameOptions, policyActors, policyGame, type PolicySeat } from "./policy-actor.ts";
import { batchRunnerOf } from "./candidate-features.ts";
import { type BatchRunner, type SeamStats, WaveSeam } from "./probe-batch.ts";
import { readerSha256 } from "@areneon/public-state";
import { loadRandomCorpus } from "./random-corpus.ts";
import { randomLegalActor } from "./random-legal.ts";
import type { Actor, BattleRecord, ForfeitCause, Player } from "./runner.ts";
import { importPaste } from "./teams.ts";
import { stampTeam, type SyntheticTeamHashes, teamHash } from "./team-class.ts";
import { loadTrainingSet, type Spooled, type StoredEpisode, type StoredTrainingInput, spoolTheRest, type TrainSetup, type TrainingSet, writeStoredTrainingStream, writeTrainingStream } from "./training-loader.ts";
import { type ChunkLimits } from "./chunked-file.ts";
import { readFeatureRows, writeFeatureRows, writePlayRows } from "./feature-recompute.ts";
import type { OpponentSheet } from "@areneon/schema/types/v1/opponent-sheet.ts";
import type { SheetClock } from "./sheet-clock.ts";
import { readSheetBlocks, writePlaySheets } from "./sheet-recompute.ts";
import type { AnyCandidateFeatures } from "./feature-build.ts";
import { gamesKey, type TrainingRunConfig } from "./training-run-config.ts";
import type { Episode } from "./episode.ts";
import { loadSearchConfig, type SearchConfig, searchConfigHash } from "./search-config.ts";
import type { SearchSetup } from "./search-actor.ts";
import { type LabelContext, type LabelEpisodeRef, LabelError, labelCounts, labelPolicy, type LabelSetup, type LabelTotals, writeLabelFiles, writeLabelStream } from "./search-labeller.ts";

/** The teams a run may draw: synthetic by source, in a fixed order. */
export interface TrainingPool {
  /** Sorted by team hash, so an index names the same team on every machine. */
  teams: readonly PokemonSet[][];
  hashes: readonly string[];
  /** Every team of the pool, proven synthetic by where it was read from. */
  known_synthetic: SyntheticTeamHashes;
  /**
   * The private components (ADR-015 erratum E1 item 3), in the order of their teams, which are the LAST entries of `teams` and `hashes`: the
   * owner's, or published by others (`public_teams`), none of them in `known_synthetic`, so `stampTeam` makes each of them `private`. Absent: every team is synthetic and the plan is the old one.
   */
  private?: readonly PrivateComponent[];
}

/** One private part of a pool: whose teams, their number, the share of seats that draw from it and the hold-out flag of each team. */
export interface PrivateComponent {
  /** `owner`: the owner's own teams (`private_pool`). `public`: teams other players published (`public_teams`). */
  source: "owner" | "public";
  /** The snapshot the teams were read from, as the run config names it. */
  snapshot_hash: string;
  count: number;
  /** A seat draws from this component when its `league-team-source/1` draw is below this many permille, counted on from the components before it. */
  share_permille: number;
  /** One flag per private team, in the pool's order. */
  holdout: readonly boolean[];
  /** How often each team is drawn against the others, a whole number from 1. Absent: every team equally often. */
  weights?: readonly number[];
  /** How many of its training teams were left out because they are nearly a held-out team, or are in another component. A report only. */
  left_out?: number;
}

/** What a plan needs of a pool: its size and its private components, if any. */
export interface PoolShape {
  size: number;
  private?: readonly Pick<PrivateComponent, "count" | "share_permille" | "weights">[];
}

export function poolShape(pool: TrainingPool): PoolShape {
  if (pool.private === undefined) return { size: pool.teams.length };
  return { size: pool.teams.length, private: pool.private.map(({ count, share_permille, weights }) => ({ count, share_permille, ...(weights === undefined ? {} : { weights }) })) };
}

/**
 * The interim team pool (the team generator is ADR-013, not built): the golden
 * team, every legal paste fixture and every team of the random-play corpus.
 * All three are committed under `fixtures/` as CC0 synthetic data. A team with
 * a set whose ability is in `excludedAbilities` (the run config's list) is left out.
 */
export function trainingTeamPool(engine: Engine, excludedAbilities: readonly string[] = []): TrainingPool {
  const byHash = new Map<string, PokemonSet[]>();
  const add = (team: PokemonSet[]): void => void byHash.set(teamHash(team), team);
  add(syntheticTeam());
  const manifest = teamFixtureManifest();
  for (const [file, fixture] of Object.entries(manifest.fixtures)) {
    if (fixture.expect === "legal") add(importPaste(engine, readFileSync(join(TEAMS_DIR, file), "utf8")));
  }
  for (const battle of loadRandomCorpus()) {
    add(battle.teams.p1);
    add(battle.teams.p2);
  }
  const excluded = new Set(excludedAbilities);
  const hashes = [...byHash.keys()].filter((hash) => !(byHash.get(hash) as PokemonSet[]).some((set) => excluded.has(set.ability))).sort();
  if (hashes.length === 0) throw new GenerationError("the team pool is empty after the excluded abilities");
  return { teams: hashes.map((hash) => byHash.get(hash) as PokemonSet[]), hashes, known_synthetic: new Set(hashes) };
}

/** The sorted hashes of the synthetic teams a plan draws (the cumulative team set): a private team's hash is never in it. */
export function syntheticDrawnHashes(plan: readonly GamePlan[], pool: TrainingPool): string[] {
  const syntheticCount = pool.teams.length - privateCount(pool);
  const drawn = new Set<string>();
  for (const entry of plan) for (const player of ["p1", "p2"] as const) if (entry.teams[player] < syntheticCount) drawn.add(pool.hashes[entry.teams[player]] as string);
  return [...drawn].sort();
}

/** What a team pool is built from: the part of a run config (or a teacher run) that names the format, the dataset and the abilities left out. */
export interface PoolRequest {
  format_id: string;
  team_dataset?: { path: string; dataset_hash: string };
  /** The snapshot of public teams drawn beside the dataset; only the source of a training generation reads it. */
  public_teams?: NonNullable<TrainingRunConfig["public_teams"]>;
  /** The owner's teams a private run names; only the private run's own source reads it. */
  private_pool?: NonNullable<TrainingRunConfig["private_pool"]>;
  generation: { excluded_abilities: readonly string[] };
}

/** The scripted opponent of a baseline game; the policy takes the other seat. */
export interface BaselineOpponent {
  actor: "actor-rule" | "random-legal" | "damage-aware";
  policy_id: string;
}

/** What a damage-aware baseline seat is built from (everything of `DamageAwareOptions` but the engine and the per-game seed). */
export type DamageAwareSetup = Omit<DamageAwareOptions, "engine" | "seed" | "commit" | "data_class">;

/**
 * The reviewed records a damage-aware baseline reads, against the golden team vocabulary (the committed
 * export of the one supported format; another format is refused, never given another vocabulary).
 * `version` "v3" is the v1 scorer with the engine's choice-location convention (#1180); "v4" is v3 plus the two situational
 * actions (#1329), which also read the world facts' engine data (the stall moves) from the pinned checkout; "v5" is v4 with every
 * part scaled by the engine's success chance (#1344), which also reads the `probe-outcome/1` record and a mechanics config that lists `move_outcome`; "v6" is v5 plus the failure charge of a stalling move (#1380); "v7" is v6 plus the stall tie break (#1392).
 */
export function damageAwareSetup(engine: Engine, formatId: string, version: "v1" | "v3" | "v4" | "v5" | "v6" | "v7" = "v1"): DamageAwareSetup {
  if (formatId !== GOLDEN_FORMAT) throw new GenerationError(`the damage-aware baseline has a vocabulary for ${GOLDEN_FORMAT} only, not ${formatId}`);
  const vocabulary = goldenTeamVocabulary();
  const config = loadDamageAwareConfig(version, vocabulary);
  return {
    vocabulary,
    config,
    mechanics: config.success_scaling === undefined ? loadMechanicsConfig(formatId) : withMoveOutcome(loadMechanicsConfig(formatId)),
    snapshot: loadRulesSnapshot(engine.commit),
    ...(config.situational === undefined ? {} : { facts_data: goldenWorldFactsData() }),
    ...(config.success_scaling === undefined ? {} : { outcome: { config: loadOutcomeConfig(formatId) } }),
  };
}

/** The feature set a run reads and the records its rows are built from (ADR-022 section 3). */
export interface FeatureSetup {
  configs: FeatureConfigs;
  /** What the policy worker is expected to state at the handshake (and the rows must be of). */
  statement: { feature_set: string; feature_set_hash: string };
}

/**
 * The candidate feature set a run config names (`model.encoder.options.candidate_features`), set up from the
 * reviewed records of this checkout, or undefined when the config names none (then nothing about the run changes).
 * Fails closed: the hash this checkout computes (pin, mechanics and assumed-set configs, probe adapter, reader) must be
 * the one the config names, so a run never plays or trains on rows of another set than its checkpoints were made for.
 * `probe-damage-belief/1` (ADR-025 slice 5) also needs the belief port of the composition root (`beliefWorlds`; the bridge does
 * not import the opponent model); its world count and belief come from the committed `damage-aware.v2.a2eddd7d.json` record.
 */
export function computedFeatureSetup(engine: Engine, config: TrainingRunConfig, beliefWorlds?: BeliefWorldsFactory, beliefFeatures?: BeliefFeaturesFactory): ComputedFeatureSetup | undefined {
  const named = config.model.encoder.options?.candidate_features;
  if (named === undefined) return undefined;
  if (config.format_id !== GOLDEN_FORMAT) throw new GenerationError(`the candidate features have a vocabulary for ${GOLDEN_FORMAT} only, not ${config.format_id}`);
  const vocabulary = goldenTeamVocabulary();
  const build = (evidence?: BeliefEvidenceMode): FeatureConfigs => ({
    vocabulary,
    config: loadDamageAwareConfig("v1", vocabulary),
    // `probe-outcome/1` also asks the probe's move_outcome kind (the set's identity names it) and reads its reviewed record (E-22.5).
    mechanics: named.feature_set === FEATURE_SET_OUTCOME ? withMoveOutcome(loadMechanicsConfig(config.format_id)) : loadMechanicsConfig(config.format_id),
    ...(named.feature_set === FEATURE_SET_OUTCOME ? { outcome: { config: loadOutcomeConfig(config.format_id) } } : {}),
    snapshot: loadRulesSnapshot(engine.commit),
    data_class: "synthetic",
    feature_set: named.feature_set,
    ...(named.feature_set === FEATURE_SET_BELIEF ? { belief: beliefSetup(engine, vocabulary, config.format_id, beliefWorlds) } : {}),
    ...(named.feature_set === FEATURE_SET_3 ? { belief_threats: beliefThreatsSetup(engine, vocabulary, config.format_id, beliefFeatures, evidence) } : {}),
  });
  // Only `probe-damage/3` has a belief mode to choose; the named hash selects it (the informative belief first, else the prior alone, #1309).
  const modes = named.feature_set === FEATURE_SET_3 ? BELIEF_EVIDENCE_MODES : [undefined];
  let configs = build();
  let found = configuredSetHash(engine, configs);
  const tried = [found];
  for (const evidence of modes.slice(1)) {
    if (found === named.feature_set_hash) break;
    configs = build(evidence);
    found = configuredSetHash(engine, configs);
    tried.push(found);
  }
  return { configs, named, found, tried };
}

/** What this checkout computes for the set a run config names: its configs, the named hash, the computed one, and every mode's. */
export interface ComputedFeatureSetup {
  configs: FeatureConfigs;
  named: { feature_set: string; feature_set_hash: string };
  found: string;
  tried: string[];
}

/**
 * The feature set of a run config, held to its hash, or refused (`computedFeatureSetup` is the unchecked read). The hash this checkout
 * computes must be the one the config names, except through a declared-change rebind of the pin (#1636): an approved record in
 * `rebindDir` (default config/identity) that names both hashes and binds this checkout's identity. The statement and the rows
 * (`FeatureConfigs.rebound`) then carry the hash the run names, so its checkpoints, its worker and its stored examples keep one identity.
 */
export function featureSetup(engine: Engine, config: TrainingRunConfig, beliefWorlds?: BeliefWorldsFactory, beliefFeatures?: BeliefFeaturesFactory, rebindDir: string = REBIND_DIR): FeatureSetup | undefined {
  const computed = computedFeatureSetup(engine, config, beliefWorlds, beliefFeatures);
  if (computed === undefined) return undefined;
  const { configs, named, found, tried } = computed;
  if (found !== named.feature_set_hash) {
    const others = tried.length > 1 ? `; the other mode computes ${tried.slice(1).join(", ")}` : "";
    const refusal = `the run config names the candidate feature set ${named.feature_set} ${named.feature_set_hash}, which this checkout computes as ${tried[0]}${others}`;
    try {
      approvedFeatureSetRebind(rebindDir, { feature_set: named.feature_set, named_hash: named.feature_set_hash, found_hash: found, engine_commit: engine.commit, identity: featureSetIdentity(engine, configs, featureSetOf(configs)) });
    } catch (error) {
      if (error instanceof FeatureSetRebindError) throw new GenerationError(`${refusal}; ${error.message}`);
      throw error;
    }
    return { configs: { ...configs, rebound: { from: found, to: named.feature_set_hash } }, statement: { feature_set: named.feature_set, feature_set_hash: named.feature_set_hash } };
  }
  return { configs, statement: { feature_set: named.feature_set, feature_set_hash: found } };
}

/** The factory of the composition root (`packages/team-dataset`) that joins the search's records and the opponent model for a search config. */
export type SearchSetupFactory = (engine: Engine, formatId: string, config: SearchConfig) => SearchSetup;

/** The name of the label search config (`config/search/rerank-1-label.v3.a2eddd7d.json`) every run's `generation.search_labels` names. */
export const LABEL_CONFIG_NAME = "rerank-1-label.v3.a2eddd7d";

/**
 * The labelling a run config asks for (`generation.search_labels`, ADR-026 erratum E2), set up through the composition root. None when
 * the config has no block (nothing below changes). Refused (`GenerationError`) when there is no factory, or when the config's hash is
 * not the one this checkout computes for the committed label config.
 */
export function labelSetup(engine: Engine, config: TrainingRunConfig, pair: { preview: string; battle: string }, factory?: SearchSetupFactory, features?: FeatureConfigs): LabelSetup | undefined {
  const named = config.generation.search_labels;
  if (named === undefined) return undefined;
  const distill = config.ppo.search_distill;
  if (distill === undefined) throw new GenerationError("generation.search_labels comes with ppo.search_distill");
  if (config.format_id !== GOLDEN_FORMAT) throw new GenerationError(`the search labels have a vocabulary for ${GOLDEN_FORMAT} only, not ${config.format_id}`);
  if (factory === undefined) throw new GenerationError("the run config asks for search labels, and this script has no search setup factory");
  const searchConfig = loadSearchConfig(config.format_id, LABEL_CONFIG_NAME);
  const found = searchConfigHash(searchConfig);
  if (found !== named.search_config_hash) throw new GenerationError(`the run config names the label search config ${named.search_config_hash}, which this checkout computes as ${found}`);
  const temperature = config.generation.play?.temperature_ppm;
  return {
    setup: factory(engine, config.format_id, searchConfig),
    search_config_hash: found,
    share_ppm: named.label_share_ppm,
    start_generation: named.start_generation,
    min_spread_ppm: distill.min_spread_ppm,
    pair,
    manifest: resolveFormat(engine, config.format_id).manifest,
    ...(features === undefined ? {} : { features }),
    ...(temperature === undefined ? {} : { play: { temperature_ppm: temperature } }),
  };
}

/** The opponent sheet source a run reads and what builds its blocks (ADR-027 slice 4). */
export interface RunSheetSetup {
  setup: SheetSetup;
  /** What the policy worker is expected to state at the handshake (and the blocks must be of). */
  statement: { feature_set: string; feature_set_hash: string };
}

/**
 * The opponent sheet source a run config names (`model.encoder.options.opponent_sheet`), set up through the composition root's
 * factory (the bridge does not import the opponent model), or undefined when the config names none. Fails closed: the hash the
 * port computes (belief identity, k values, rounding, builder format) must be the one the config names, so a run never plays or
 * trains on blocks of another source than its checkpoints were made for; a config that names a source with no factory is refused.
 */
export function sheetSetup(engine: Engine, config: TrainingRunConfig, factory?: BeliefFeaturesFactory): RunSheetSetup | undefined {
  const named = config.model.encoder.options?.opponent_sheet;
  if (named === undefined) return undefined;
  if (config.format_id !== GOLDEN_FORMAT) throw new GenerationError(`the opponent sheet has a vocabulary for ${GOLDEN_FORMAT} only, not ${config.format_id}`);
  if (factory === undefined) throw new GenerationError("the run config names an opponent sheet source, and this script has no belief features factory");
  const vocabulary = goldenTeamVocabulary();
  const manifest = resolveFormat(engine, config.format_id).manifest;
  // The named hash selects the mode: the informative belief, else the uninformative one (#1309), each with its own source hash.
  let port: BeliefFeaturesPort | undefined;
  const tried: string[] = [];
  for (const evidence of BELIEF_EVIDENCE_MODES) {
    const candidate = factory({ engine, vocabulary, reader_sha256: readerSha256(), manifest, ...(evidence === undefined ? {} : { evidence }) });
    tried.push(candidate.features_hash);
    if (candidate.features_hash === named.feature_set_hash) {
      port = candidate;
      break;
    }
  }
  if (port === undefined) {
    throw new GenerationError(`the run config names the opponent sheet source ${named.feature_set} ${named.feature_set_hash}, which this checkout computes as ${tried[0]} (informative belief); the other mode computes ${tried.slice(1).join(", ")}`);
  }
  const setup: SheetSetup = { engine, vocabulary, port, scenario_id: checkScenario(engine, loadMechanicsConfig(config.format_id)) };
  return { setup, statement: sheetStatement(setup) };
}

/**
 * The belief a `probe-damage-belief/1` run samples its worlds from: the v2 record's belief config and world count over the closed-sheet
 * belief record's prior (the one the learner trains against), through the composition root's factory. The scripted v2 baseline keeps the
 * prior its own record names.
 */
function beliefSetup(engine: Engine, vocabulary: ReturnType<typeof goldenTeamVocabulary>, formatId: string, beliefWorlds: BeliefWorldsFactory | undefined): BeliefFeatureSetup {
  if (beliefWorlds === undefined) throw new GenerationError(`the candidate feature set ${FEATURE_SET_BELIEF} needs the belief port of the composition root (packages/team-dataset)`);
  const record = loadDamageAwareConfigV2(vocabulary);
  const config = { ...record, assumed_set: { ...record.assumed_set, prior_hash: activeClosedSheetBelief(formatId).prior_hash } };
  const manifest = resolveFormat(engine, formatId, loadRulesSnapshot(engine.commit)).manifest;
  return { port: beliefWorlds({ engine, vocabulary, config, reader_sha256: readerSha256(), manifest }), worlds: config.assumed_set.worlds };
}

/**
 * The belief a `probe-damage/3` run reads its move inclusions from: the committed prior and belief config through the composition
 * root's factory (the same port the opponent sheet reads), cut to `BELIEF_THREATS_PER_FOE` damaging moves a foe.
 */
function beliefThreatsSetup(engine: Engine, vocabulary: ReturnType<typeof goldenTeamVocabulary>, formatId: string, factory: BeliefFeaturesFactory | undefined, evidence?: BeliefEvidenceMode): BeliefThreatsSetup {
  if (factory === undefined) throw new GenerationError(`the candidate feature set ${FEATURE_SET_3} needs the belief features factory of the composition root (packages/team-dataset)`);
  const port = factory({ engine, vocabulary, reader_sha256: readerSha256(), manifest: resolveFormat(engine, formatId, loadRulesSnapshot(engine.commit)).manifest, ...(evidence === undefined ? {} : { evidence }) });
  const inclusions = port.moveInclusions;
  if (inclusions === undefined) throw new GenerationError(`the belief features port has no move inclusions, which ${FEATURE_SET_3} reads`);
  return { port: { identity_hash: port.identity_hash, moveInclusions: (input) => inclusions.call(port, input) }, per_foe: BELIEF_THREATS_PER_FOE };
}

/** The policy id of `damage-aware@v2`, the baseline that plays on sampled belief worlds (ADR-025 section 6). */
export const DAMAGE_AWARE_V2_POLICY_ID = damageAwarePolicyId("v2");

/** The policy id of `damage-aware@v3`, the v1 scorer with the engine's choice-location convention (#1180, #1183). */
export const DAMAGE_AWARE_V3_POLICY_ID = damageAwarePolicyId("v3");

/** The policy id of `damage-aware@v4`, v3 plus the switch and Protect values (#1329). */
export const DAMAGE_AWARE_V4_POLICY_ID = damageAwarePolicyId("v4");

/** The policy id of `damage-aware@v5`, v4 with every part scaled by the engine's success chance (#1344). */
export const DAMAGE_AWARE_V5_POLICY_ID = damageAwarePolicyId("v5");

/** The policy id of `damage-aware@v6`, v5 with a stalling move charged its failure branch (#1380). */
export const DAMAGE_AWARE_V6_POLICY_ID = damageAwarePolicyId("v6");

/** The policy id of `damage-aware@v7`, v6 with a failing-chance stall never chosen in a tie or the all-zero fallback (#1392). */
export const DAMAGE_AWARE_V7_POLICY_ID = damageAwarePolicyId("v7");

/**
 * The records `damage-aware@v2` reads: its config (which names the usage prior and the belief config by hash) and
 * the belief port the composition root builds from them. The bridge does not import the opponent model, so the
 * root supplies `beliefWorlds`; the actor refuses a port that is not the one the record names, or whose prior is
 * for another format.
 */
export function damageAwareSetupV2(engine: Engine, formatId: string, beliefWorlds: BeliefWorldsFactory): DamageAwareSetup {
  if (formatId !== GOLDEN_FORMAT) throw new GenerationError(`the damage-aware baseline has a vocabulary for ${GOLDEN_FORMAT} only, not ${formatId}`);
  const vocabulary = goldenTeamVocabulary();
  const config = loadDamageAwareConfigV2(vocabulary);
  const snapshot = loadRulesSnapshot(engine.commit);
  const manifest = resolveFormat(engine, formatId, snapshot).manifest;
  return {
    vocabulary,
    config,
    mechanics: loadMechanicsConfig(formatId),
    snapshot,
    worlds: beliefWorlds({ engine, vocabulary, config, reader_sha256: readerSha256(), manifest }),
  };
}

export interface GamePlan {
  /** The game's index within the generation, the sampler's `game`. */
  game: number;
  seed: string;
  /** Indices into the pool. */
  teams: Record<Player, number>;
  /** `self`: the pair plays both seats. Otherwise the pair takes `policy_seat` and a baseline the other. */
  opponent: "self" | BaselineOpponent;
  policy_seat: Player | "both";
  /** Seeds a baseline's stream: random-legal's, or damage-aware's epsilon draws (an unsigned 32-bit integer). */
  baseline_seed: number;
  /**
   * Only a run with `sheet_regimes` (ADR-027 5a): the format this game is played and validated under, the closed `format_id` or the
   * open format; both seats share it. Absent in every other run, so those plans keep their bytes.
   */
  format_id?: string;
}

/**
 * The generation's match plan: `generation.games` self-play games, then each
 * listed baseline's games. Every number comes from `leagueGameStreams` (league-seed/1: SHA-256
 * of the JCS of the run key, the generation and the game index), so the plan
 * is reproducible from the config alone. A baseline game alternates the policy's seat.
 * With `sheet_regimes` each entry also names its game's format (`sheet-regime/1`, see `sheet-regimes.ts`).
 */
export function planGeneration(config: TrainingRunConfig, generation: number, poolSize: number | PoolShape): GamePlan[] {
  const { games, baseline_games } = config.generation;
  const opponents: GamePlan["opponent"][] = [];
  for (let i = 0; i < games; i++) opponents.push("self");
  for (const baseline of baseline_games) {
    for (let i = 0; i < baseline.games; i++) opponents.push({ actor: baseline.actor, policy_id: baseline.policy_id });
  }
  const plan = planGames(gamesKey(config), generation, poolSize, opponents);
  const sheet = config.sheet_regimes;
  if (sheet === undefined) return plan;
  const formats = planFormats(config, sheet, generation);
  return plan.map((entry) => ({ ...entry, format_id: formats[entry.game] as string }));
}

/** The team of a component a draw names: `draw % count`, or with weights as if each team stood in the list as often as its weight says. */
function weightedIndex({ count, weights }: NonNullable<PoolShape["private"]>[number]): (draw: number) => number {
  if (weights === undefined) return (draw) => draw % count;
  if (weights.length !== count || !weights.every((weight) => Number.isSafeInteger(weight) && weight > 0)) throw new RangeError("the private component needs one whole weight from 1 per team");
  const places = weights.flatMap((weight, index) => Array.from({ length: weight }, () => index));
  return (draw) => places[draw % places.length] as number;
}

/**
 * The plan of one run of games from its run key, a generation number and the opponent of each
 * game, in game order (`league-seed/1`; a game's streams depend on those three alone). The pair
 * takes seat p1 of an even game and p2 of an odd one when a baseline is the other seat.
 */
export function planGames(run_key: string, generation: number, pool: number | PoolShape, opponents: readonly GamePlan["opponent"][]): GamePlan[] {
  if (!Number.isInteger(generation) || generation < 1) throw new RangeError("a generation is numbered from 1");
  const shape: PoolShape = typeof pool === "number" ? { size: pool } : pool;
  if (!Number.isInteger(shape.size) || shape.size < 1) throw new RangeError("the team pool is empty");
  const components = shape.private ?? [];
  const synthetic = shape.size - privateCount(shape);
  if (synthetic < 1 || components.some(({ count }) => !Number.isInteger(count) || count < 1)) throw new RangeError("a private component is empty or the synthetic one is");
  // Each component takes the permille after the ones before it, so one draw decides and a single component draws as it always did.
  let first = synthetic;
  let below = 0;
  const parts = components.map((component) => {
    const part = { first, below: below + component.share_permille, index: weightedIndex(component) };
    first += component.count;
    below = part.below;
    return part;
  });
  // The index of a seat's team: within its component, by the existing league-seed/1 draw. Without a private component no further draw is made.
  const pick = (draw: number, game: number, seat: Player): number => {
    const part = parts.find((one) => privateTeamSource(run_key, generation, game, seat, one.below));
    return part === undefined ? draw % synthetic : part.first + part.index(draw);
  };
  return opponents.map((opponent, game) => {
    const streams = leagueGameStreams(run_key, generation, game);
    return {
      game,
      seed: streams.seed,
      teams: { p1: pick(streams.team_draws.p1, game, "p1"), p2: pick(streams.team_draws.p2, game, "p2") },
      opponent,
      policy_seat: opponent === "self" ? "both" : game % 2 === 0 ? "p1" : "p2",
      baseline_seed: streams.baseline_seed,
    };
  });
}

export interface GenerationOptions {
  engine: Engine;
  config: TrainingRunConfig;
  generation: number;
  /** The frozen pair's `behaviour_policy_id` (`policy:` + SHA-256). */
  policy_id: string;
  /**
   * The pair's second behaviour id of a native generation (ADR-032 section 4, #1584): the routed Showdown games are played by the stdio worker
   * under the pair's other id. Both sets of seats stay in the stream, so the seat filter accepts either id and the TrainingSet records this one.
   * Absent for every other run, which keeps every byte.
   */
  routed_policy_id?: string;
  /**
   * The native play seam (ADR-032 section 7, N7). Absent: every game is played as always, byte for byte. Present: `route` names the games
   * of this process's share that the native backend plays (`play` yields their records, `writers` Episode writers consume them under
   * the pair's own `policy_id`); every other game is played by the Showdown path under `routed_policy_id`, which is then required.
   * Needs the spilled path (`episodes_dir` ending in `episodes`); a run with labels is refused. A run with `sheet` reads a block in every game: the native
   * seats' blocks are recomputed from their written Episodes for the audit and the stream. Candidate `features` are played
   * (a one-game `WaveSeam` per native game, `probe_batch` or the pinned probe) and, with `features_dir`, leave the play-time rows sidecar of every native Episode.
   */
  native?: NativePlay;
  /** A started worker client; `beginGame` (when it has one) runs before each wave, as the client's overrun rule asks. */
  client: PolicyClient & { beginGame?: () => Promise<void> };
  /**
   * Further workers of the same frozen pair (#957). A game stays on one worker, and
   * every worker answers a query the same way (it is deterministic and the sampling
   * draw is the harness's), so the Episodes do not depend on how many workers there
   * are or which serves a game. Waves grow with the workers so each keeps
   * `n_parallel` games in flight.
   */
  peers?: readonly (PolicyClient & { beginGame?: () => Promise<void> })[];
  /** The games this process plays (default all). The rest come from `others`. */
  shard?: Shard;
  /**
   * The games the cap on skipped games is a share of, when this process plays a part of a generation: all its games, and all its native ones.
   * Absent, the games this process plays. A part cannot see the other parts' skips, so whoever joins them counts all of them again.
   */
  skips_of?: { planned: number; native: number };
  /** Every game's entry, when all of them were played elsewhere and their files are already in this generation's directories: nothing is played here. */
  played?: readonly PlayedEntry[];
  /** The entries of the games of the other shards, played by other game processes. */
  others?: Promise<readonly PlayedEntry[]>;
  pool: TrainingPool;
  /** The damage-aware baseline's records; read from `config/` when a plan game needs them and this is absent (a test seam). */
  damage_aware?: DamageAwareSetup;
  /** `damage-aware@v3`'s records, likewise (#1183). */
  damage_aware_v3?: DamageAwareSetup;
  /** `damage-aware@v4`'s records, likewise (#1329). */
  damage_aware_v4?: DamageAwareSetup;
  /** `damage-aware@v5`'s records, likewise (#1344). */
  damage_aware_v5?: DamageAwareSetup;
  /** `damage-aware@v6`'s records, likewise (#1380). */
  damage_aware_v6?: DamageAwareSetup;
  /** `damage-aware@v7`'s records, likewise (#1392). */
  damage_aware_v7?: DamageAwareSetup;
  /** `damage-aware@v2`'s records, likewise (built from `belief_worlds` when a plan game needs them and this is absent). */
  damage_aware_v2?: DamageAwareSetup;
  /**
   * The candidate features the run's pair reads (`featureSetup`): given to the pair's seats, which attach rows to a query
   * only for a worker that stated the set, and to the training loader, which recomputes them for every example.
   */
  features?: FeatureConfigs;
  /**
   * Operational (never a config field, no hash moves): the mechanics batch of the wave, in place of the pinned probe's. The native
   * rows path (`nativeBatchRunnerOf`, which answers natively where the layer answers and by the pinned probe elsewhere) is made
   * by a composition root; the rows are byte-equal to the reference's either way.
   */
  probe_batch?: (engine: Engine, configs: FeatureConfigs) => { configs: FeatureConfigs; batch: BatchRunner };
  /**
   * The opponent sheet the run's pair reads (`sheetSetup`): given to the pair's seats, which attach a block to a query only for a
   * worker that stated the source, and to the training loader, which recomputes it for every example.
   */
  sheet?: SheetSetup;
  /**
   * Called with each decision the pair's own seats play: its query and the answered choice (batched-inference divergence, #1195;
   * `inference-divergence.ts`). Observes only; never changes a byte.
   */
  on_answer?: (query: PolicyQueryInput, choice: string) => void;
  /**
   * The batch seam (ADR-030 step 1, operational: no config field, no hash moves): each wave of games advances in lockstep, its
   * pending feature builds answered through ONE batched mechanics call and its policy queries issued together. Every file the generation
   * writes is the same with it and without it. Absent: each decision calls the probe and the worker by itself, as before.
   */
  batch_seam?: boolean;
  /** Called with each wave's seam statistics (batch sizes; counts only) when `batch_seam` is on. */
  on_seam_stats?: (stats: SeamStats) => void;
  /** The wave's seam, made by `playEntries` for the games of one wave (internal). */
  seam?: WaveSeam;
  /** Called after each game with the counts of each of the pair's seats' sheet builders (blocks built, refusals by code). */
  on_sheet_counts?: (game: number, counts: readonly SheetCounts[]) => void;
  /** Times the sheet blocks of the games played on Showdown and those of the training stream (a diagnostic; never changes a byte). */
  sheet_clock?: SheetClock;
  /** The belief port factory of the composition root (`packages/team-dataset`); without it a plan that names `damage-aware@v2` is refused. */
  belief_worlds?: BeliefWorldsFactory | undefined;
  /**
   * Write the training stream to this file as the examples are made (in chunks; the stream
   * is never one string: a generation of 800 games is over Node's string limit, #998), and
   * keep none of it in the result. Without it the stream is built in memory, which is only
   * for streams under the limit (tests). `writeGeneration` expects it at `<dir>/stream.jsonl`.
   */
  stream_path?: string;
  /**
   * With `episodes_dir` and `native.spool`: called with the hashes of the Episodes of the stream, in the stream's order, once
   * every game is finished, the examples of all of them are in the spool (those of the Showdown games too) and before the stream
   * is written. A driver can start on them; the stream does not depend on it.
   */
  on_finished?: ((episodes: string[]) => void) | undefined;
  /** Chunk size and the string-size limit (a test injects a small one). */
  stream_limits?: ChunkLimits;
  /**
   * Write each Episode to `<episodes_dir>/<hash>.json` (flushed) as its game finishes and keep none of
   * them, so a generation's memory does not grow with its games (#1069). The training loader then
   * reads them back one at a time in hash order. The files and the stream are the bytes of the
   * in-memory path; `writeGeneration` expects the directory to be `<dir>/episodes` and writes nothing
   * more there. Needs `stream_path`.
   */
  episodes_dir?: string;
  /**
   * With `episodes_dir` and `features`: a scratch directory the game processes leave the recomputed candidate feature
   * rows of their Episodes in once their games are done (`feature-recompute.ts`, #1185), so the rows of the stream are
   * recomputed by every process in parallel instead of serially by the one that writes the stream. The files are
   * never part of the generation, and the stream's bytes do not depend on whether they exist.
   */
  features_dir?: string | undefined;
  /**
   * The search labelling of the run (`generation.search_labels`, ADR-026 erratum E2, #1290): from `start_generation` the pair's own
   * seats' Battle move decisions are labelled by the search after the game, from the stored Episode. Needs `episodes_dir` and
   * `stream_path`. The labels go to `labels_path` (the generation's `labels.jsonl`) with their manifest in the result; nothing
   * about the PPO stream, the Episodes or any other file changes.
   */
  labels?: LabelSetup;
  /** The scratch directory the game processes leave their label files in; required with `labels` (at or after its start generation). */
  labels_dir?: string | undefined;
  /** Where the label stream is written; `writeGeneration` expects `<dir>/labels.jsonl`. */
  labels_path?: string;
  /**
   * Ends this process's own games (#1100): checked before each wave and after each worker
   * restart, so a process whose generation has failed finishes its current wave and plays no further one and starts no
   * further worker. `playGeneration` aborts it when a game process fails.
   */
  signal?: AbortSignal;
  /** The number of waves (and worker restarts) in progress, for the idle watchdog (#1100). */
  activity?: { busy: number };
  /** How many further game processes are still running; `playGeneration`'s idle watchdog reads it. */
  live_children?: () => number;
  /** How long a generation may have no live game process and no game in flight before it fails (default 60 s; a test injects a short one). */
  idle_grace_ms?: number;
}

export interface GameRow {
  game: number;
  seed: string;
  opponent: string;
  /**
   * `skipped` is a game left out within the generation's cap (`SKIP_CAUSES`; on Showdown only for the encoder's capacity): it has no winner, no turns and no Episode,
   * and is neither played nor forfeited. Absent from every run that skipped no game, so those keep their bytes.
   */
  outcome: "played" | "forfeit" | "skipped";
  /** Why a game was skipped, written for a refused choice only: a skipped game without it met the capacity of the reader or the encoder. */
  skip_cause?: typeof SKIP_REFUSED_CHOICE;
  winner: Player | null;
  turns: number;
  /** Only on a forfeited game: the seat that lost, why, at which request of its channel, and the harness's detail (#912). */
  forfeit?: { loser: Player; cause: ForfeitCause; request_seq: number; detail: string };
  /**
   * Only a game of a pair that reads `probe-damage-belief/1` (#1271): what the belief did for the pair's seats in this game
   * (requests, worlds, legality redraws, worlds dropped, requests that fell back to the v1 assumed sets by cause).
   * Absent for every other run, so those keep their bytes.
   */
  feature_belief?: BeliefRowCounts;
  /**
   * Only a game of a pair that reads `probe-damage/4` or `probe-damage-sheet/1`: the damage rows its seats were given in this game, and how many
   * of them have no number because of a Pokemon's state, by cause (`shown-state.ts`). Absent for every other run, so those keep their bytes.
   */
  feature_state?: StateRowCounts;
  /** Only a generation with the native play seam (ADR-031 section 4): the engine that played this game. Absent for every other run, so those keep their bytes. */
  engine?: "showdown" | "native";
  /**
   * Only a game of a pair that reads `opponent_sheet` (ADR-025 erratum E4 point 5): the blocks its seats' builders built in this game
   * and the refusals by code, summed over the seats. Absent for every other run, so those keep their bytes.
   */
  sheet?: SheetCounts;
  /**
   * Only a closed-format game of a pool with a private component whose pair reads `opponent_sheet`: the same counts split by the
   * class of the team the counting seat faced (`private`, `synthetic`; a class no seat faced is absent). Counts only, no team,
   * index or hash. Absent for every other run, so those keep their bytes.
   */
  sheet_by_opponent?: SheetByOpponent;
}

/** `BeliefFeatureCounts` as a game row holds it: integers, the fallback causes sorted. */
export type BeliefRowCounts = BeliefFeatureCounts;

/** The belief counts of the pair's seats summed, with the fallback causes sorted (the memo's insertion order is not part of a row). */
export function beliefRowCounts(memos: readonly FeatureMemo[]): BeliefRowCounts | undefined {
  const all = memos.flatMap((memo) => (memo.belief === undefined ? [] : [memo.belief]));
  if (all.length === 0) return undefined;
  const fallbacks: Record<string, number> = {};
  for (const counts of all) for (const [cause, count] of Object.entries(counts.fallbacks)) fallbacks[cause] = (fallbacks[cause] ?? 0) + count;
  return {
    decisions: all.reduce((sum, c) => sum + c.decisions, 0),
    worlds_sampled: all.reduce((sum, c) => sum + c.worlds_sampled, 0),
    redraws: all.reduce((sum, c) => sum + c.redraws, 0),
    contradicted_worlds: all.reduce((sum, c) => sum + c.contradicted_worlds, 0),
    fallbacks: Object.fromEntries(Object.entries(fallbacks).sort(([a], [b]) => (a < b ? -1 : 1))),
  };
}

/** What `FeatureMemo.state_rows` and `unpriced` say of a game: the rows, and those without a number by cause, the causes sorted. */
export interface StateRowCounts {
  rows: number;
  unpriced: Partial<Record<UnpricedCause, number>>;
}

/** The state counts of the pair's seats summed. */
export function stateRowCounts(memos: readonly FeatureMemo[]): StateRowCounts | undefined {
  if (memos.every((memo) => memo.state_rows === undefined)) return undefined;
  const unpriced: Record<string, number> = {};
  for (const memo of memos) for (const [cause, count] of Object.entries(memo.unpriced ?? {})) unpriced[cause] = (unpriced[cause] ?? 0) + count;
  return { rows: memos.reduce((sum, memo) => sum + (memo.state_rows ?? 0), 0), unpriced: Object.fromEntries(Object.entries(unpriced).sort(([a], [b]) => (a < b ? -1 : 1))) };
}

/** The forfeits of a generation by cause, sorted by cause; empty when none. */
export function forfeitCauses(games: readonly GameRow[]): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const game of games) if (game.forfeit !== undefined) counts[game.forfeit.cause] = (counts[game.forfeit.cause] ?? 0) + 1;
  return Object.fromEntries(Object.entries(counts).sort(([a], [b]) => (a < b ? -1 : 1)));
}

export interface GenerationResult {
  generation: number;
  plan: GamePlan[];
  games: GameRow[];
  /** The Episodes of every seat that was played (the league record), as stored. Empty when they were written to `episodes_dir`. */
  episodes: Episode[];
  /** The directory the Episodes were written to as their games finished (`GenerationOptions.episodes_dir`), else null. */
  episodes_dir: string | null;
  /** Episode hashes, in `episodes` order. */
  episode_hashes: string[];
  /** The stream's bytes, only when it was built in memory (no `stream_path`); else null. */
  stream: string | null;
  /** The file the stream was written to (`GenerationOptions.stream_path`), else null. */
  stream_path: string | null;
  set: TrainingSet;
  /** What the generation played, tied to the run config and the seed derivation (`league-run.json`). */
  run_record: LeagueRunRecord;
  /** SHA-256 of the TrainingSet's JCS bytes: what `CheckpointRecord.training_set_hashes` holds. */
  training_set_hash: string;
  manifest: VersionManifest;
  /** Only a run with `sheet_regimes` (ADR-027 5a): the manifests of the run's two formats, sorted by their JCS bytes; `manifest` is the closed one. */
  game_manifests?: VersionManifest[];
  /** Hashes of the teams the plan drew, sorted and unique. */
  team_hashes: string[];
  /** Only a labelled generation (`GenerationOptions.labels`, at or after its start): the label stream's manifest (null: nothing was labelled, no label file) and counts. */
  labels?: { search_config_hash: string; search_identity_hash: string; set: TrainingSet | null; path: string; totals: LabelTotals };
}

/** A game that could not be played: a harness incident, which fails the generation. */
export class GenerationError extends Error {
  override name = "GenerationError";
}

type StampSets = Parameters<typeof stampTeam>[0];

const rival = (player: Player): Player => (player === "p1" ? "p2" : "p1");

/** What a baseline game reads of the options: the engine and the damage-aware records. */
export type BaselineRecordOptions = Pick<GenerationOptions, "engine" | "damage_aware" | "damage_aware_v2" | "damage_aware_v3" | "damage_aware_v4" | "damage_aware_v5" | "damage_aware_v6" | "damage_aware_v7" | "belief_worlds">;

/**
 * The damage-aware records the config's baselines need and `options` lacks, read once from `config/`
 * (v2 through the composition root's belief port). Refused when the plan names `damage-aware@v2` and there is no port.
 */
export function baselineRecords(options: BaselineRecordOptions, config: Pick<TrainingRunConfig, "format_id" | "generation">): Partial<GenerationOptions> {
  const named = config.generation.baseline_games.filter((baseline) => baseline.actor === "damage-aware");
  const needsV1 = named.some((baseline) => baseline.policy_id !== DAMAGE_AWARE_V2_POLICY_ID && baseline.policy_id !== DAMAGE_AWARE_V3_POLICY_ID && baseline.policy_id !== DAMAGE_AWARE_V4_POLICY_ID && baseline.policy_id !== DAMAGE_AWARE_V5_POLICY_ID && baseline.policy_id !== DAMAGE_AWARE_V6_POLICY_ID && baseline.policy_id !== DAMAGE_AWARE_V7_POLICY_ID);
  const needsV3 = named.some((baseline) => baseline.policy_id === DAMAGE_AWARE_V3_POLICY_ID);
  const needsV4 = named.some((baseline) => baseline.policy_id === DAMAGE_AWARE_V4_POLICY_ID);
  const needsV5 = named.some((baseline) => baseline.policy_id === DAMAGE_AWARE_V5_POLICY_ID);
  const needsV6 = named.some((baseline) => baseline.policy_id === DAMAGE_AWARE_V6_POLICY_ID);
  const needsV7 = named.some((baseline) => baseline.policy_id === DAMAGE_AWARE_V7_POLICY_ID);
  const needsV2 = named.some((baseline) => baseline.policy_id === DAMAGE_AWARE_V2_POLICY_ID);
  if (needsV2 && options.damage_aware_v2 === undefined && options.belief_worlds === undefined) throw new GenerationError(`the plan names ${DAMAGE_AWARE_V2_POLICY_ID}: its script needs the belief port of the composition root (packages/team-dataset)`);
  return {
    ...(needsV1 && options.damage_aware === undefined ? { damage_aware: damageAwareSetup(options.engine, config.format_id) } : {}),
    ...(needsV3 && options.damage_aware_v3 === undefined ? { damage_aware_v3: damageAwareSetup(options.engine, config.format_id, "v3") } : {}),
    ...(needsV4 && options.damage_aware_v4 === undefined ? { damage_aware_v4: damageAwareSetup(options.engine, config.format_id, "v4") } : {}),
    ...(needsV5 && options.damage_aware_v5 === undefined ? { damage_aware_v5: damageAwareSetup(options.engine, config.format_id, "v5") } : {}),
    ...(needsV6 && options.damage_aware_v6 === undefined ? { damage_aware_v6: damageAwareSetup(options.engine, config.format_id, "v6") } : {}),
    ...(needsV7 && options.damage_aware_v7 === undefined ? { damage_aware_v7: damageAwareSetup(options.engine, config.format_id, "v7") } : {}),
    ...(needsV2 && options.damage_aware_v2 === undefined ? { damage_aware_v2: damageAwareSetupV2(options.engine, config.format_id, options.belief_worlds as BeliefWorldsFactory) } : {}),
  };
}

export interface BaselineSeat {
  actor: Actor;
  /** The damage-aware baseline's report once the game is over; absent for the other baselines. */
  report?: () => BaselineGameReport;
}

export function baselineActor(options: BaselineRecordOptions, opponent: BaselineOpponent, plan: Pick<GamePlan, "baseline_seed">, budget: LatencyBudget): BaselineSeat {
  // Scripted baseline actors are E_probe in the generation profile (ADR-028 section 1): the wrapper only reads the clock.
  const guarded = (actor: Actor): Actor => {
    const inner = guardActor(actor, { role: "scripted", latency_budget: budget });
    return profiling() ? (request, context) => timedAsync("e_probe", async () => inner(request, context)) : inner;
  };
  if (opponent.actor !== "damage-aware") return { actor: guarded(opponent.actor === "actor-rule" ? firstLegal : randomLegalActor(plan.baseline_seed)) };
  const setup = opponent.policy_id === DAMAGE_AWARE_V2_POLICY_ID ? options.damage_aware_v2 : opponent.policy_id === DAMAGE_AWARE_V3_POLICY_ID ? options.damage_aware_v3 : opponent.policy_id === DAMAGE_AWARE_V4_POLICY_ID ? options.damage_aware_v4 : opponent.policy_id === DAMAGE_AWARE_V5_POLICY_ID ? options.damage_aware_v5 : opponent.policy_id === DAMAGE_AWARE_V6_POLICY_ID ? options.damage_aware_v6 : opponent.policy_id === DAMAGE_AWARE_V7_POLICY_ID ? options.damage_aware_v7 : options.damage_aware;
  if (setup === undefined) throw new GenerationError("a damage-aware baseline game needs the baseline's records");
  // A fresh actor per game: it keeps the reader's state, the game's memo and counts. The seed is drawn from only when epsilon_ppm is above 0.
  const damage: DamageAwareActor = damageAwareActor({
    ...setup,
    engine: options.engine,
    data_class: "synthetic",
    commit: opponent.policy_id.slice(opponent.policy_id.indexOf("@") + 1),
    seed: plan.baseline_seed,
  });
  return {
    actor: guarded(damage),
    report: () => {
      const { policy_id, identity_hash, counts } = damage.report();
      if (policy_id !== opponent.policy_id) throw new GenerationError(`the config names the baseline ${opponent.policy_id}, which plays as ${policy_id}`);
      return { policy_id, identity_hash, counts };
    },
  };
}

interface PlayedOne extends PlayedGame {
  baseline?: BaselineGameReport;
  /** The pair's seats' rows as they were attached to the queries (with `features_dir`), per seat. */
  play_rows?: Partial<Record<Player, ReadonlyMap<number, AnyCandidateFeatures>>>;
  /** The pair's seats' belief counts, when the pair reads `probe-damage-belief/1`. */
  feature_belief?: BeliefRowCounts;
  /** As `GameRow.feature_state`. */
  feature_state?: StateRowCounts;
  /** The pair's seats' sheet block counts, when the pair reads `opponent_sheet`. */
  sheet?: SheetCounts;
  /** The same counts by the class of the opponent's team, for a closed-format game of a pool with a private component. */
  sheet_by_opponent?: SheetByOpponent;
  /** The pair's seats' sheet blocks as they were attached to the queries (with `features_dir`), per seat. */
  play_sheets?: Partial<Record<Player, ReadonlyMap<number, OpponentSheet>>>;
}

async function playOne(options: GenerationOptions, plan: GamePlan, client: PolicyClient): Promise<PlayedOne> {
  const { engine, config, policy_id, pool } = options;
  const { generation: settings } = config;
  const budget = { preview_ms: settings.latency_budget_ms.preview_ms, battle_ms: settings.latency_budget_ms.battle_ms };
  const play = settings.play?.temperature_ppm === undefined ? undefined : { temperature_ppm: settings.play.temperature_ppm };
  // Each of the pair's seats keeps its own memo and, with a rows directory, the rows it attaches to its queries (the play-time sidecar, #1271).
  const memos: Partial<Record<Player, FeatureMemo>> = {};
  const rows: Partial<Record<Player, Map<number, AnyCandidateFeatures>>> = {};
  const keepRows = options.features !== undefined && options.features_dir !== undefined && options.episodes_dir !== undefined;
  const builders: ReturnType<typeof createSheetBuilder>[] = [];
  const builderSeats: Player[] = [];
  const keepSheets = options.sheet !== undefined && options.features_dir !== undefined && options.episodes_dir !== undefined;
  // The game's sheet regime (ADR-027 section 3): a plan entry of another format than the run's closed one is an open-format game
  // (`checkRegimes` has proved the plan names the config's two formats), whose block is the engine sheet with the belief's brought share.
  const sheetRegime = regimeOfGame(plan, config);
  const sheets: Partial<Record<Player, Map<number, OpponentSheet>>> = {};
  const sheetFor = (player: Player): Pick<PolicySeat, "sheet"> => {
    if (options.sheet === undefined) return {};
    const builder = createSheetBuilder(options.sheet, sheetRegime);
    builders.push(builder);
    builderSeats.push(player);
    const clock = options.sheet_clock === undefined ? {} : { clock: options.sheet_clock };
    if (!keepSheets) return { sheet: { builder, ...clock } };
    const kept = new Map<number, OpponentSheet>();
    sheets[player] = kept;
    return { sheet: { builder, record: (seq: number, block: OpponentSheet) => void kept.set(seq, block), ...clock } };
  };
  const observed = { ...(options.on_answer === undefined ? {} : { on_answer: options.on_answer }), ...(options.seam === undefined ? {} : { seam: options.seam }) };
  const seatFor = (player: Player): PolicySeat => {
    if (options.features === undefined) return { client, policy_id, sampling: "sample", ...(play === undefined ? {} : { play }), ...observed, ...sheetFor(player) };
    const memo = createFeatureMemo();
    memos[player] = memo;
    const kept = new Map<number, AnyCandidateFeatures>();
    rows[player] = kept;
    return { client, policy_id, sampling: "sample", ...(play === undefined ? {} : { play }), features: { configs: options.features, memo, ...(keepRows ? { record: (seq: number, found: AnyCandidateFeatures) => void kept.set(seq, found) } : {}) }, ...observed, ...sheetFor(player) };
  };
  const baseline = plan.opponent === "self" ? undefined : baselineActor(options, plan.opponent, plan, budget);
  const seats: PolicyGameOptions["seats"] =
    baseline === undefined ? { p1: seatFor("p1"), p2: seatFor("p2") } : plan.policy_seat === "p1" ? { p1: seatFor("p1"), p2: baseline.actor } : { p1: baseline.actor, p2: seatFor("p2") };
  const played = await policyGame({
    engine,
    formatId: plan.format_id ?? config.format_id,
    seed: plan.seed,
    game: plan.game,
    teams: { p1: pool.teams[plan.teams.p1] as PokemonSet[], p2: pool.teams[plan.teams.p2] as PokemonSet[] },
    known_synthetic: pool.known_synthetic,
    seats,
    latency_budget: budget,
    maxTurns: settings.max_turns,
    // Training self-play: a seat that does not read the legal set is not judged on a clone (ADR-028 F4).
    skip_unread_judge: true,
  });
  const sheetCounts = builders.length === 0 ? undefined : sumSheetCounts(builders.map((b) => b.counts()));
  options.on_sheet_counts?.(plan.game, builders.map((b) => b.counts()));
  const byOpponent = gameSheetByOpponent(plan, poolShape(pool), sheetRegime, builderSeats.map((player, i) => ({ player, counts: (builders[i] as (typeof builders)[number]).counts() })));
  const belief = beliefRowCounts(Object.values(memos));
  const stateRows = stateRowCounts(Object.values(memos));
  return {
    ...played,
    ...(baseline?.report === undefined ? {} : { baseline: baseline.report() }),
    ...(keepRows ? { play_rows: rows } : {}),
    ...(keepSheets ? { play_sheets: sheets } : {}),
    ...(belief === undefined ? {} : { feature_belief: belief }),
    ...(stateRows === undefined ? {} : { feature_state: stateRows }),
    ...(sheetCounts === undefined ? {} : { sheet: sheetCounts }),
    ...(byOpponent === undefined ? {} : { sheet_by_opponent: byOpponent }),
  };
}

/**
 * The counts of a closed-format game's reading seats split by the class of the team each faced (a seat faces the other seat's team).
 * Undefined for an open-format game (the question is about closed sheets), a pool with no private component or a game with no
 * reading seat, so a run without private teams keeps every byte of its rows.
 */
export function gameSheetByOpponent(plan: Pick<GamePlan, "teams">, shape: PoolShape, regime: SheetRegime, seats: readonly { player: Player; counts: SheetCounts }[]): SheetByOpponent | undefined {
  if (regime !== "closed" || shape.private === undefined || seats.length === 0) return undefined;
  return sheetCountsByOpponent(seats.map(({ player, counts }) => ({ opponent_private: teamIsPrivate(shape, plan.teams[player === "p1" ? "p2" : "p1"]), counts })));
}

const idOf = (opponent: GamePlan["opponent"], policy_id: string): string => (opponent === "self" ? policy_id : opponent.policy_id);

/** The seam of one wave: its mechanics batch is the probe of the run's feature configs (none without a feature set: only the policy queries are batched). */
function waveSeam(options: GenerationOptions): { seam: WaveSeam; features?: GenerationOptions["features"] } {
  if (options.features === undefined) return { seam: new WaveSeam() };
  const { configs, batch } = (options.probe_batch ?? batchRunnerOf)(options.engine, options.features);
  return { seam: new WaveSeam({ batch }), features: configs };
}

/** A slice of the plan for one game process: games `g` with `g mod of = index`. */
export interface Shard {
  index: number;
  of: number;
}

/** One played game: its row and the Episodes of its seats (none for a forfeit). */
export interface PlayedEntry {
  game: number;
  row: GameRow;
  episodes: Episode[];
  /** With `episodes_dir`: the Episodes already written to it, in seat order, instead of `episodes`. */
  stored?: StoredRef[];
  /** Only a game against the damage-aware baseline: its identity hash and this game's counts (ADR-018 §5). */
  baseline?: BaselineGameReport;
}

/** An Episode written to disk: the hash its file is named by and the policy that played the seat. */
export interface StoredRef {
  hash: string;
  behaviour_policy_id: string;
}

export function checkShard(shard: Shard): void {
  if (!Number.isInteger(shard.of) || shard.of < 1 || !Number.isInteger(shard.index) || shard.index < 0 || shard.index >= shard.of) {
    throw new RangeError("a shard is an index below a positive count");
  }
}

/**
 * One Episode per seat of a played game (a league collection record: `run_id`, the seed the battle ran
 * with and the other seat's policy id), each classified by both teams. `sides` names each seat's policy.
 */
export async function seatEpisodes(record: BattleRecord, teams: Record<Player, number>, pool: TrainingPool, run_id: string, sides: Record<Player, string>): Promise<Episode[]> {
  const episodes: Episode[] = [];
  for (const player of ["p1", "p2"] as const) {
    episodes.push(
      await episodeFromRecord(record, player, {
        team: stampTeam(pool.teams[teams[player]] as StampSets, pool.known_synthetic),
        opponent_team: stampTeam(pool.teams[teams[rival(player)]] as StampSets, pool.known_synthetic),
        known_synthetic: pool.known_synthetic,
        behaviour_policy_id: sides[player],
        collection: { kind: "league", run_id, seed: record.seed, opponent_policy_id: sides[rival(player)] },
        ...classFloor(pool),
      }),
    );
  }
  countDecisions(episodes.reduce((total, episode) => total + episode.decisions.length, 0)); // the profile's decision count: both seats, baseline seats included
  return episodes;
}

/** The sheet regime of a plan entry: open when it names another format than the run's closed one (`checkRegimes` proves a plan names the run's two formats only). */
const regimeOfGame = (plan: Pick<GamePlan, "format_id">, config: TrainingRunConfig): SheetRegime => (plan.format_id !== undefined && plan.format_id !== config.format_id ? "open" : "closed");

/** What the examples of an Episode are made from beyond the Episode itself: the run's feature set, sheet source and formats, with the sidecars its play left. */
function trainSetupParts(options: GenerationOptions, config: TrainingRunConfig, engine: Engine): Pick<TrainSetup, "features" | "sheet" | "formats"> {
  return {
    ...(options.features === undefined ? {} : { features: { engine, configs: options.features, ...(options.features_dir === undefined ? {} : { precomputed: readFeatureRows(engine, options.features, options.features_dir) }) } }),
    ...(options.sheet === undefined ? {} : { sheet: { ...options.sheet, ...(options.features_dir === undefined ? {} : { precomputed: readSheetBlocks(options.sheet.port.features_hash, options.features_dir) }) } }),
    ...formatsOf(config),
  };
}

/** The stream pass's setup with the run's sheet clock: only this pass loads blocks, the native writers build theirs and are timed apart. */
const clockedSetup = (setup: ReturnType<typeof trainSetupParts>, clock: SheetClock | undefined): ReturnType<typeof trainSetupParts> =>
  setup.sheet === undefined || clock === undefined ? setup : { ...setup, sheet: { ...setup.sheet, clock } };

/** The loader's `formats` for a run with `sheet_regimes`: its two formats (nothing for any other run). */
const formatsOf = (config: TrainingRunConfig): { formats?: string[] } => (config.sheet_regimes === undefined ? {} : { formats: [config.format_id, config.sheet_regimes.open_format] });

/**
 * A run with `sheet_regimes`: the plan follows the quota, and both formats are resolved once and checked against the engine
 * (closed record, open record, sheet-variant check). Returns their manifests; undefined for every other run.
 */
function checkRegimes(options: GenerationOptions, plan: readonly GamePlan[]): ReturnType<typeof resolveRegimes> | undefined {
  checkPlanRegimes(plan, options.config, options.generation);
  return options.config.sheet_regimes === undefined ? undefined : resolveRegimes(options.engine, options.config);
}

/**
 * Play the games of `shard` (all of them without one) against `options.client` and
 * `options.peers` (started, with the frozen pair loaded) in waves, and write an
 * Episode for every played seat. A wave holds `n_parallel` games for each worker.
 * A game's result depends on its plan entry alone, never on its worker, its wave
 * or the other games, so any split of the plan gives the same entries.
 *
 * Refused: a harness incident in any game (nothing is retried), but for the encoder's capacity, which leaves out that game within the cap.
 */
export async function playEntries(options: GenerationOptions, shard: Shard = { index: 0, of: 1 }): Promise<PlayedEntry[]> {
  checkShard(shard);
  checkPrivateComponents(options.pool, options.config);
  checkRoutedId(options);
  const { config, generation, policy_id, client } = options;
  const plan = planGeneration(config, generation, poolShape(options.pool));
  checkRegimes(options, plan);
  const { pool } = options;
  const workers = [client, ...(options.peers ?? [])];
  const shardGames = plan.filter((entry) => entry.game % shard.of === shard.index);
  const entries: PlayedEntry[] = [];
  let mine = shardGames;
  let showdownId = policy_id;
  let natives: GamePlan[] = [];
  if (options.native !== undefined) {
    if (options.routed_policy_id === undefined) throw new GenerationError("the native play seam needs routed_policy_id: the games it routes to Showdown are played under it");
    checkNativeTeams(pool);
    if (options.labels !== undefined) throw new GenerationError("the native play seam does not support search labels yet");
    checkNativeEpisodesDir(options.episodes_dir);
    const routed = options.native.route(shardGames);
    const known = new Set(shardGames.map((entry) => entry.game));
    for (const game of routed) if (!known.has(game)) throw new GenerationError(`the route names a game (${game}) outside this process's share`);
    showdownId = options.routed_policy_id;
    mine = shardGames.filter((entry) => !routed.has(entry.game));
    natives = shardGames.filter((entry) => routed.has(entry.game));
  }
  // The damage-aware records are read once, and only when a game of this process needs them. With the native seam the games played here are the routed ones, under the routed id.
  const withRecords: GenerationOptions = { ...options, ...baselineRecords(options, config), policy_id: showdownId };

  const activity = options.activity ?? { busy: 0 };
  // One failure ends the rest at once: the routed games stop taking games and the native backend stops yielding.
  const abort = new AbortController();
  const onStop = (): void => abort.abort();
  options.signal?.addEventListener("abort", onStop, { once: true });
  if (options.signal?.aborted === true) abort.abort();
  let failure: { error: unknown } | undefined;
  const fail = (error: unknown): never => {
    failure ??= { error };
    abort.abort();
    throw error;
  };
  // The native wave and writer start first (the writer clears the episodes directory before any routed game writes to it), and the routed
  // games play beside them: both end before this returns, and a failure of either discards the attempt's Episodes.
  const rowsWritten = new Set<string>();
  const nativeRun: Promise<PlayedEntry[]> = natives.length === 0 || options.native === undefined ? Promise.resolve([]) : playNative(options, options.native, natives, abort.signal, rowsWritten).catch(fail);
  const routedRun = playRouted({ options: withRecords, original: options, mine, planned: options.skips_of?.planned ?? shardGames.length, workers, showdownId, activity, abort: abort.signal, stopped: () => options.signal?.aborted === true }).catch(fail);
  const settled = await Promise.allSettled([nativeRun, routedRun]);
  // The caller's signal outlives this generation (a run reuses one for every generation): nothing of this one stays attached to it.
  options.signal?.removeEventListener("abort", onStop);
  if (failure !== undefined) {
    // The writer discards its own attempt; a failed routed game leaves the native Episodes it was written beside, discarded here too.
    if (options.native !== undefined && options.episodes_dir !== undefined) rmSync(options.episodes_dir, { recursive: true, force: true });
    throw failure.error;
  }
  entries.push(...settled.flatMap((result) => (result.status === "fulfilled" ? result.value : [])));
  try {
    checkSkips(entries, options.skips_of?.planned ?? shardGames.length);
  } catch (error) {
    if (options.native !== undefined && options.episodes_dir !== undefined) rmSync(options.episodes_dir, { recursive: true, force: true });
    throw error;
  }
  if (options.features_dir !== undefined && options.features !== undefined && options.episodes_dir !== undefined) {
    const { episodes_dir: dir, features: configs, features_dir } = options;
    // The native writer has just made the rows files of these Episodes from their verified bytes: reading them all again would only find them good. Whoever reads one later checks it.
    const own = entries.flatMap((entry) => entry.stored ?? []).filter((ref) => ownSeat(ref.behaviour_policy_id, policy_id, options.routed_policy_id) && !rowsWritten.has(ref.hash));
    await phasedAsync("play", "rows_missing", () => writeFeatureRows({ engine: options.engine, configs, known_synthetic: pool.known_synthetic }, own.map(({ hash }) => ({ hash, path: join(dir, `${hash}.json`) })), features_dir, () => options.signal?.aborted === true));
  }
  if (labelsActive(options) && options.labels_dir !== undefined && options.episodes_dir !== undefined) {
    const dir = options.episodes_dir;
    const own = labelRefs(entries, policy_id, dir);
    // All of this process's workers label (Episodes spread over them); the idle watchdog sees the process busy meanwhile.
    activity.busy++;
    try {
      await writeLabelFiles(labelContext(withRecords, client), own, options.labels_dir, () => options.signal?.aborted === true, workers as LabelContext["client"][]);
    } finally {
      activity.busy--;
    }
  }
  return entries.sort((a, b) => a.game - b.game);
}

/** The cap on skipped games, shared by both engines and every cause: more than `skipCap` of `planned` games is a defect, not an unusual game. */
function checkSkips(entries: readonly PlayedEntry[], planned: number): void {
  const skipped = entries.filter((entry) => entry.row.outcome === "skipped").length;
  if (skipped > skipCap(planned)) throw new GenerationError(`${skipped} games were skipped, over the generation's cap of ${skipCap(planned)}`);
}

/** One played game as its entry: its row and, on the spilled path, its Episodes written to the episodes directory (a harness incident is refused). */
async function settleGame(options: GenerationOptions, showdownId: string, entry: GamePlan, game: PlayedOne): Promise<PlayedEntry> {
  const { config, policy_id, pool } = options;
  const { outcome, record, baseline } = game;
  const reported = baseline === undefined ? {} : { baseline };
  if (outcome.kind === "incident" && outcome.incident !== "encoder_capacity") throw new GenerationError(`game ${entry.game} (${entry.seed}): ${outcome.incident}: ${outcome.message}`);
  const row = { game: entry.game, seed: entry.seed, opponent: idOf(entry.opponent, showdownId), ...(options.native === undefined ? {} : { engine: "showdown" as const }), ...(game.feature_belief === undefined ? {} : { feature_belief: game.feature_belief }), ...(game.feature_state === undefined ? {} : { feature_state: game.feature_state }), ...(game.sheet === undefined ? {} : { sheet: game.sheet }), ...(game.sheet_by_opponent === undefined ? {} : { sheet_by_opponent: game.sheet_by_opponent }) };
  if (outcome.kind === "incident") {
    // As a native game the reader has no place for (`SKIP_READER_CAPACITY`): this game is left out and named, the others go on.
    process.stderr.write(`game ${entry.game} (${entry.seed}) skipped: ${SKIP_READER_CAPACITY}: ${outcome.message}\n`);
    return { game: entry.game, row: { ...row, outcome: "skipped", winner: null, turns: 0 }, episodes: [], ...(options.episodes_dir === undefined ? {} : { stored: [] }), ...reported };
  }
  if (outcome.kind === "forfeit" || record === null) {
    // A forfeit has no Episode, but it is kept the way its generation keeps them: an empty list of references on the spilled path (#1184).
    const kept = options.episodes_dir === undefined ? {} : { stored: [] };
    if (outcome.kind !== "forfeit") {
      return { game: entry.game, row: { ...row, outcome: "forfeit", winner: null, turns: 0 }, episodes: [], ...kept, ...reported };
    } else {
      const { loser, cause, request_seq, detail } = outcome;
      return { game: entry.game, row: { ...row, outcome: "forfeit", winner: outcome.winner, turns: outcome.turns, forfeit: { loser, cause, request_seq, detail } }, episodes: [], ...kept, ...reported };
    }
  }
  const sides: Record<Player, string> = {
    p1: entry.opponent !== "self" && entry.policy_seat !== "p1" ? entry.opponent.policy_id : showdownId,
    p2: entry.opponent !== "self" && entry.policy_seat !== "p2" ? entry.opponent.policy_id : showdownId,
  };
  const episodes = await seatEpisodes(record, entry.teams, pool, config.seeds.run_key, sides);
  const base = { game: entry.game, row: { ...row, outcome: "played" as const, winner: record.winner, turns: record.turns }, ...reported };
  if (options.episodes_dir === undefined) {
    return { ...base, episodes };
  }
  {
    // Written now and dropped: the next waves do not carry this game's Episodes (#1069).
    const stored: StoredRef[] = [];
    for (const [seat, episode] of episodes.entries()) {
      const hash = await episodeHash(episode, nodeSha256);
      // Not renamed into place: the directory is the generation's partial one, discarded whole on a restart, and the loader checks each file against its name.
      writeDurable(join(options.episodes_dir, `${hash}.json`), `${jcs(episode as unknown as Json)}\n`);
      stored.push({ hash, behaviour_policy_id: episode.provenance.behaviour_policy_id });
      // The sheet sidecar (#1315), the same way: the blocks the seat built at play time; a gap or a failure leaves the stream writer to recompute.
      const playedSheets = game.play_sheets?.[seat === 0 ? "p1" : "p2"];
      if (playedSheets !== undefined && options.sheet !== undefined && options.features_dir !== undefined && ownSeat(episode.provenance.behaviour_policy_id, policy_id, options.routed_policy_id)) {
        try {
          await writePlaySheets(options.sheet.port.features_hash, episode, hash, playedSheets, options.features_dir);
        } catch (error) {
          process.stderr.write(`sheet sidecar skipped for game ${entry.game}: ${(error as Error).name}\n`);
        }
      }
      // The play-time sidecar: the pair's own seat leaves the rows it attached to its queries (a gap leaves nothing: the post-game pass builds them).
      const played = game.play_rows?.[seat === 0 ? "p1" : "p2"];
      if (played !== undefined && options.features !== undefined && options.features_dir !== undefined && ownSeat(episode.provenance.behaviour_policy_id, policy_id, options.routed_policy_id)) {
        // A failure here skips the sidecar (the post-game pass builds the rows) and never fails the generation; it is logged without any content.
        try {
          await writePlayRows({ engine: options.engine, configs: options.features }, episode, hash, played, options.features_dir);
        } catch (error) {
          process.stderr.write(`rows sidecar skipped for game ${entry.game}: ${(error as Error).name}\n`);
        }
      }
    }
    return { ...base, episodes: [], stored };
  }
}

/** What the routed games need beside the generation's options. */
interface RoutedRun {
  /** The options the games are played with (the baseline records read, the routed id as the pair's). */
  options: GenerationOptions;
  mine: readonly GamePlan[];
  /** The games of this process's share on either engine: what the cap on skipped games is a share of. */
  planned: number;
  workers: readonly (PolicyClient & { beginGame?: () => Promise<void> })[];
  showdownId: string;
  activity: { busy: number };
  /** Raised when the attempt fails: no further game starts. */
  abort: AbortSignal;
  /** Whether the caller stopped the generation (a stop is an error, a failure elsewhere is not). */
  stopped: () => boolean;
}

const STOPPED = "the generation was stopped: this process plays no further game";

/**
 * Play `mine` as one continuous queue: each worker keeps `n_parallel` games in flight and takes the next game of the plan the moment
 * one ends, so no worker waits for the slowest game of a wave. A game's result depends on its plan entry alone, so the entries are the
 * ones waves give. A worker is restarted by `beginGame` only while none of its games runs; after a forfeit (the overrun rule) it takes
 * no further game until its running ones have ended. With the batch seam the games play in waves, as that seam is built for them.
 */
async function playRouted(run: RoutedRun & { original: GenerationOptions }): Promise<PlayedEntry[]> {
  const { options, original, mine, workers, showdownId, activity } = run;
  const entries: PlayedEntry[] = [];
  if (mine.length === 0) return entries;
  const lanes = original.config.generation.n_parallel;
  let broken: { error: unknown } | undefined; // the first failure of this queue: the other lanes take no further game
  // A lane that finds the attempt ended throws the stop; the error of the failure that ended it is the one reported.
  const check = (): void => {
    if (broken !== undefined || run.abort.aborted || run.stopped()) throw new GenerationError(STOPPED);
  };
  activity.busy++;
  try {
    if (original.batch_seam === true) {
      const waveSize = lanes * workers.length;
      for (let start = 0; start < mine.length; start += waveSize) {
        check();
        const wave = mine.slice(start, start + waveSize);
        await Promise.all(workers.map((worker) => worker.beginGame?.()));
        check();
        // A game stays on one worker, chosen by its place in the wave.
        const seam = waveSeam(options);
        const inWave = { ...options, seam: seam.seam, ...(seam.features === undefined ? {} : { features: seam.features }) };
        const played = await Promise.all(wave.map((entry, place) => playOne(inWave, entry, workers[place % workers.length] as PolicyClient)));
        original.on_seam_stats?.(seam.seam.stats());
        check();
        for (const [index, game] of played.entries()) entries.push(await settleGame(original, showdownId, wave[index] as GamePlan, game));
        checkSkips(entries, run.planned);
      }
      return entries;
    }
    const state = workers.map(() => ({ running: 0, dirty: false, beginning: undefined as Promise<void> | undefined, waiting: [] as (() => void)[] }));
    let next = 0;
    const lane = async (place: number): Promise<void> => {
      const worker = workers[place] as (typeof workers)[number];
      const mark = state[place] as (typeof state)[number];
      for (;;) {
        check();
        // A worker that forfeited a game is restarted once its running games have ended; until then it takes no game.
        while (mark.dirty) {
          await new Promise<void>((resolve) => mark.waiting.push(resolve));
          check();
        }
        const entry = mine[next++];
        if (entry === undefined) return;
        // `beginGame` is called while no game runs on this worker; the lanes that start beside it wait for it.
        if (mark.running === 0 && mark.beginning === undefined) mark.beginning = Promise.resolve(worker.beginGame?.());
        mark.running++;
        try {
          await mark.beginning;
          check();
          const game = await playOne(options, entry, worker);
          // Marked before the game settles: a sibling lane that ends its game meanwhile must not start one on a worker with an abandoned query.
          if (game.outcome.kind !== "played") mark.dirty = true;
          entries.push(await settleGame(original, showdownId, entry, game));
          checkSkips(entries, run.planned);
        } catch (error) {
          broken ??= { error };
          throw error;
        } finally {
          mark.running--;
          if (mark.running === 0) {
            mark.beginning = undefined;
            mark.dirty = false;
            for (const resume of mark.waiting.splice(0)) resume();
          }
        }
      }
    };
    // Lanes start round-robin over the workers, so the first games spread over all of them.
    const results = await Promise.allSettled(Array.from({ length: lanes }, () => workers.map((_worker, place) => lane(place))).flat());
    if (broken !== undefined) throw broken.error;
    const rejected = results.find((result) => result.status === "rejected");
    if (rejected !== undefined) throw (rejected as PromiseRejectedResult).reason;
    return entries;
  } finally {
    activity.busy--;
  }
}

/** Whether this generation is labelled: the run asks for it and the generation is at or after its start. */
const labelsActive = (options: Pick<GenerationOptions, "labels" | "generation">): boolean => options.labels !== undefined && options.generation >= options.labels.start_generation;

/** The native backend as a generation sees it: a route over its games and a source of their records. */
export interface NativePlay {
  route: (plan: readonly GamePlan[]) => ReadonlySet<number>;
  /** Yields the records of the games it is given; `tools` builds the guarded actors of a game, as a Showdown game's are built. */
  play: (plan: readonly GamePlan[], tools: NativeTools) => AsyncIterable<NativeGameRecord | HeldRecord | NativeForfeit | NativeSkip>;
  writers: number;
  /** The counts of a game's native damage-aware seat, readable once `play` has ended (a wave host reports them in its done line). Absent for a host that seats none: a damage-aware game it plays then has no baseline report. */
  seat_counts?: (plan_index: number) => Readonly<Record<string, number>> | undefined;
  /** With `audit`: the writers recompute each audited seat's tensor digest (an audit mismatch is a `NativeAuditError`). `game` narrows it to some plan indices (a sampled audit). */
  audit?: { digest: NonNullable<NativeWriterOptions["audit"]>; seat?: (side: string) => boolean; game?: (plan_index: number) => boolean };
  /** The records name the opponent sheet block of every decision by its hash (a native loop): the writers hold every recomputed block to it. */
  sheet_hashes?: boolean;
  /** Builds the writers' opponent sheet blocks elsewhere (worker threads); absent, this thread builds them. */
  sheet_build?: SheetBuild;
  /** Writes each finished game elsewhere (worker threads), with the same files and errors; absent, this thread writes them. Not for a run that reads opponent sheet blocks. */
  record_writer?: RecordWriter;
  /** Called with the writers' result once the attempt's Episodes are written (the audit's count). */
  on_written?: (result: NativeAttemptResult) => void;
  /**
   * The attempt's scratch directory for the training examples of the Episodes the writers verify (`<hash>.jsonl`, `spoolExamples`): each
   * Episode's persisted bytes are verified once, by the writer, and the training pass makes the stream from what was spooled. The owner of
   * the directory removes it (a host that scores a sample again reads it first).
   */
  spool?: string;
  /**
   * With `spool`: the most characters of spooled training examples the writers also keep in memory for the stream pass, which then does not read those
   * files back (the rest are read from the spool as before). Default 64 million (about 64 MB of text); 0 keeps none.
   */
  spool_memory_chars?: number;
}

/** What the writers of a native generation kept of its spooled examples, by the `NativePlay` that made them (the stream pass takes them from here). */
const spooledInMemory = new WeakMap<NativePlay, Map<string, Spooled>>();
const SPOOL_MEMORY_CHARS = 64_000_000;

/** What a native host needs from the generation to play a game: the game's guarded actors. */
export interface NativeTools {
  actors: (entry: GamePlan) => Promise<Record<Player, Actor>>;
  /**
   * Called once per game the host is done with (played to an end or forfeited): hands back the rows the pair's seats attached to their queries
   * (with `features` and `features_dir`; nothing otherwise) and reports the game's seam statistics.
   */
  finish: (game: number) => NativeKept;
}

/** The play-time rows of a finished native game, per seat, by request number. */
export type NativeKept = Partial<Record<Player, ReadonlyMap<number, AnyCandidateFeatures>>>;

/**
 * The actors of a native game: the pair's seats (the stdio worker answers them) and a native-capable scripted baseline, as `playOne` builds them.
 * With a feature set the pair's seats attach candidate rows to their queries as a Showdown game's do; each game has a seam of its own (its two seats'
 * mechanics queries of one round are one batch), whose batch is the configured `probe_batch` or the pinned probe, one rules snapshot for the attempt.
 */
function nativeTools(options: GenerationOptions): NativeTools {
  const { engine, config, policy_id, pool } = options;
  const { generation: settings } = config;
  const budget = { preview_ms: settings.latency_budget_ms.preview_ms, battle_ms: settings.latency_budget_ms.battle_ms };
  const play = settings.play?.temperature_ppm === undefined ? undefined : { temperature_ppm: settings.play.temperature_ppm };
  const probe = options.features === undefined ? undefined : (options.probe_batch ?? batchRunnerOf)(engine, options.features);
  const keepRows = probe !== undefined && options.features_dir !== undefined;
  const kept = new Map<number, { rows: Partial<Record<Player, Map<number, AnyCandidateFeatures>>>; seam?: WaveSeam }>();
  return {
    async actors(entry) {
      await options.client.beginGame?.();
      const rows: Partial<Record<Player, Map<number, AnyCandidateFeatures>>> = {};
      const seam = probe === undefined ? undefined : new WaveSeam({ batch: probe.batch });
      kept.set(entry.game, { rows, ...(seam === undefined ? {} : { seam }) });
      const seatFor = (player: Player): PolicySeat => {
        const seat: PolicySeat = { client: options.client, policy_id, sampling: "sample", ...(play === undefined ? {} : { play }), ...(options.sheet === undefined ? {} : { sheet: { builder: createSheetBuilder(options.sheet, regimeOfGame(entry, config)) } }) };
        if (probe === undefined || seam === undefined) return seat;
        const found = new Map<number, AnyCandidateFeatures>();
        rows[player] = found;
        return { ...seat, seam, features: { configs: probe.configs, memo: createFeatureMemo(), ...(keepRows ? { record: (seq: number, row: AnyCandidateFeatures) => void found.set(seq, row) } : {}) } };
      };
      const baseline = entry.opponent === "self" ? undefined : baselineActor(options, entry.opponent, entry, budget).actor;
      const seats: PolicyGameOptions["seats"] = baseline === undefined ? { p1: seatFor("p1"), p2: seatFor("p2") } : entry.policy_seat === "p1" ? { p1: seatFor("p1"), p2: baseline } : { p1: baseline, p2: seatFor("p2") };
      return policyActors({ engine, formatId: entry.format_id ?? config.format_id, seed: entry.seed, game: entry.game, teams: { p1: pool.teams[entry.teams.p1] as PokemonSet[], p2: pool.teams[entry.teams.p2] as PokemonSet[] }, known_synthetic: pool.known_synthetic, seats, latency_budget: budget });
    },
    finish(game) {
      const found = kept.get(game);
      kept.delete(game);
      if (found?.seam !== undefined) options.on_seam_stats?.(found.seam.stats());
      return found?.rows ?? {};
    },
  };
}

/**
 * The decisions of a native game's record that carry the pair's play-time rows (the writer leaves them as the rows sidecar): one per
 * submitted choice of a pair seat. Rows of a query whose answer was never submitted (the game ended first) are not a decision.
 */
function decisionsWithRows(record: NativeGameRecord, kept: NativeKept): NativeGameRecord["decisions"] {
  const decisions: NativeGameRecord["decisions"] = [];
  for (const player of ["p1", "p2"] as const) {
    const submitted = new Set(record.choices.filter((choice) => choice.player === player).map((choice) => choice.request_seq));
    for (const [request_seq, rows] of [...(kept[player] ?? [])].filter(([seq]) => submitted.has(seq)).sort(([a], [b]) => a - b)) {
      // No tensor is recorded here (the audit's encoder is not wired to this process): a tensor audit of these decisions fails closed.
      decisions.push({ player, request_seq, rows: rows as unknown as Json, tensor_sha256: "" });
    }
  }
  return decisions;
}

/** The native seam writes into the generation's own episodes directory, whether or not it routes a game. */
function checkNativeEpisodesDir(episodes_dir: string | undefined): asserts episodes_dir is string {
  if (episodes_dir === undefined || basename(episodes_dir) !== "episodes") throw new GenerationError("the native play seam needs episodes_dir to be the generation's episodes directory");
}

/**
 * The baseline report of a game a native host played against the damage-aware seat: the identity of the baseline (from a fresh actor, which plays nothing)
 * and the counts the host reported for its seat, so the run record lists every damage-aware game whichever engine played it. Nothing for any other game.
 */
function nativeBaseline(options: GenerationOptions, native: NativePlay, entry: GamePlan, finished = true): { baseline?: BaselineGameReport } {
  if (native.seat_counts === undefined || entry.opponent === "self" || entry.opponent.actor !== "damage-aware") return {};
  const reported = native.seat_counts(entry.game);
  if (reported === undefined && finished) throw new GenerationError(`the native host reported no damage-aware seat for game ${entry.game}`);
  const { preview_ms, battle_ms } = options.config.generation.latency_budget_ms;
  const fresh = baselineActor(options, entry.opponent, entry, { preview_ms, battle_ms }).report?.();
  if (fresh === undefined) throw new GenerationError("a damage-aware baseline has a report");
  // A game that did not end may have no report: it still counts as a game of the baseline (the record names every one), with nothing counted in it.
  if (reported === undefined) return { baseline: { policy_id: fresh.policy_id, identity_hash: fresh.identity_hash, counts: fresh.counts } };
  const counts = { ...fresh.counts };
  for (const key of Object.keys(counts) as (keyof typeof counts)[]) {
    const value = reported[key];
    if (!Number.isSafeInteger(value) || (value as number) < 0) throw new GenerationError(`the native damage-aware seat's report has no whole number for ${key}`);
    counts[key] = value as number;
  }
  if (Number.isSafeInteger(reported.probe_refusals) && (reported.probe_refusals as number) > 0) counts.probe_refusals = reported.probe_refusals as number;
  return { baseline: { policy_id: fresh.policy_id, identity_hash: fresh.identity_hash, counts } };
}

/** What names a record's game. */
type OfGame = Pick<NativeGameRecord, "plan_index">;

/** The writer's `elsewhere` over a `RecordWriter`: each record with what the plan and the pool say of its game and what the attempt is written with. */
function recordsElsewhere(options: GenerationOptions, native: NativePlay, write: RecordWriter, manifestOf: (record: OfGame) => VersionManifest, sidesOf: (record: OfGame) => Record<Player, string>): NonNullable<NativeWriterOptions["elsewhere"]> {
  const { config, policy_id, routed_policy_id, pool, episodes_dir, features_dir } = options;
  if (options.sheet !== undefined) throw new GenerationError("a run that reads opponent sheet blocks writes its native games in the play process's own thread");
  const attempt: AttemptTask = {
    dir: dirname(episodes_dir as string),
    run_id: config.seeds.run_key,
    private_pool: pool.private !== undefined,
    own: { policy_id, ...(routed_policy_id === undefined ? {} : { routed_policy_id }) },
    ...(options.features === undefined || features_dir === undefined ? {} : { features_dir }),
    ...(native.spool === undefined ? {} : { train: { spool_dir: native.spool, ...privateRun(pool, config.seeds.run_key), ...formatsOf(config), limits: options.stream_limits ?? {} } }),
  };
  const team = (index: number): RecordTask["teams"]["p1"] => {
    const found = pool.teams[index];
    if (found === undefined) throw new NativeRecordError("bad_team_index");
    return found;
  };
  const { audit } = native;
  return async (record, keep) => {
    const sides = sidesOf(record);
    const audited = audit === undefined || audit.game?.(record.plan_index) === false ? [] : [sides.p1, sides.p2].filter((side) => audit.seat?.(side) ?? true);
    return write({ attempt, record, manifest: manifestOf(record), sides, teams: { p1: team(record.team_indices.p1), p2: team(record.team_indices.p2) }, audited, keep });
  };
}

/** Play the routed games natively and write their Episodes; returns their entries by game. */
async function playNative(options: GenerationOptions, native: NativePlay, plan: readonly GamePlan[], signal: AbortSignal, rowsWritten: Set<string>): Promise<PlayedEntry[]> {
  const { config, policy_id, pool, episodes_dir } = options;
  checkNativeEpisodesDir(episodes_dir);
  const byGame = new Map(plan.map((entry) => [entry.game, entry]));
  const finished = new Map<number, Pick<NativeGameRecord, "winner" | "turns" | "feature_state">>();
  const sidesOf = (record: OfGame): Record<Player, string> => {
    const entry = byGame.get(record.plan_index) as GamePlan;
    return {
      p1: entry.opponent !== "self" && entry.policy_seat !== "p1" ? entry.opponent.policy_id : policy_id,
      p2: entry.opponent !== "self" && entry.policy_seat !== "p2" ? entry.opponent.policy_id : policy_id,
    };
  };
  // A run with `sheet_regimes` writes each game's Episodes under its own format's manifest (the open format's channels carry the sheets).
  const regimes = config.sheet_regimes === undefined ? undefined : resolveRegimes(options.engine, config);
  const closedManifest = regimes?.closed ?? resolveFormat(options.engine, config.format_id).manifest;
  const manifestOf = (record: OfGame): VersionManifest =>
    regimes !== undefined && (byGame.get(record.plan_index) as GamePlan).format_id === config.sheet_regimes?.open_format ? regimes.open : closedManifest;
  const forfeited = new Map<number, NativeForfeit>();
  const skipped = new Map<number, SkipCause>();
  async function* seen(): AsyncGenerator<NativeGameRecord | HeldRecord> {
    const tools = nativeTools(options);
    for await (const record of native.play(plan, tools)) {
      // The attempt failed elsewhere (a routed game) or was stopped: the writer discards what it wrote.
      if (signal.aborted) throw new GenerationError(STOPPED);
      if (!byGame.has(record.plan_index) || finished.has(record.plan_index) || forfeited.has(record.plan_index) || skipped.has(record.plan_index)) throw new GenerationError(`the native backend returned game ${record.plan_index}, which this process did not ask it to play, or returned it twice`);
      const rows = tools.finish(record.plan_index);
      // A skipped game has no Episode and no result: it is listed as skipped and counted, and never reaches the Episode writer.
      if ("skipped" in record) {
        skipped.set(record.plan_index, record.skipped);
        continue;
      }
      // A forfeit has no Episode: it is a scored loss with its cause, and never reaches the Episode writer.
      if ("loser" in record) {
        forfeited.set(record.plan_index, record);
        continue;
      }
      finished.set(record.plan_index, record);
      if (isHeld(record)) {
        if (Object.values(rows).some((seat) => seat.size > 0)) throw new GenerationError(`the rows of game ${record.plan_index} were made in this process, and its record is held by the thread that writes it`);
        yield record;
        continue;
      }
      yield Object.keys(rows).length === 0 ? record : { ...record, decisions: [...record.decisions, ...decisionsWithRows(record, rows)] };
    }
    // Inside the attempt, so the writer discards the Episodes already written when the backend ended early without throwing.
    if (skipped.size > skipCap(options.skips_of?.native ?? plan.length)) throw new GenerationError("the native backend skipped more games than the attempt's cap allows");
    if (finished.size + forfeited.size + skipped.size !== plan.length) throw new GenerationError(`the native backend played ${finished.size + forfeited.size + skipped.size} of the ${plan.length} games it was given`);
  }
  // The damage-aware records a baseline report needs, read once (the Showdown games of the generation read them after this).
  const withRecords: GenerationOptions = { ...options, ...baselineRecords(options, config) };
  const spool_memory = native.spool === undefined ? undefined : { into: spooledInMemory.set(native, new Map()).get(native) as Map<string, Spooled>, max_chars: native.spool_memory_chars ?? SPOOL_MEMORY_CHARS };
  const elsewhere = native.record_writer === undefined ? undefined : recordsElsewhere(options, native, native.record_writer, manifestOf, sidesOf);
  const result = await writeNativeAttempt(seen(), { ...(elsewhere === undefined ? {} : { elsewhere }), dir: dirname(episodes_dir), pool, run_id: config.seeds.run_key, manifest: manifestOf, sides: sidesOf, concurrency: native.writers, ...(options.features === undefined || options.features_dir === undefined ? {} : { features: { engine: options.engine, configs: options.features, dir: options.features_dir, written: rowsWritten }, rowsSeat: (side: string) => ownSeat(side, policy_id, options.routed_policy_id) }),
    ...(options.sheet === undefined ? {} : { sheet: { setup: options.sheet, ...formatsOf(config), seat: (side: string) => ownSeat(side, policy_id, options.routed_policy_id), hashed: native.sheet_hashes === true, ...(native.sheet_build === undefined ? {} : { build: native.sheet_build }) } }),
    ...(native.spool === undefined ? {} : { train: { setup: { known_synthetic: pool.known_synthetic, behaviour_policy_id: policy_id, ...(options.routed_policy_id === undefined ? {} : { routed_behaviour_policy_id: options.routed_policy_id }), ...privateRun(pool, config.seeds.run_key), ...trainSetupParts(options, config, options.engine) }, spool_dir: native.spool, seat: (side: string) => ownSeat(side, policy_id, options.routed_policy_id), limits: options.stream_limits ?? {}, memory: spool_memory as NonNullable<typeof spool_memory> } }), ...(native.audit === undefined ? {} : { audit: native.audit.digest, auditSeat: native.audit.seat ?? (() => true), ...(native.audit.game === undefined ? {} : { auditGame: native.audit.game }) }) });
  native.on_written?.(result);
  const played = result.games.map(({ plan_index, stored, seats }) => {
    const entry = byGame.get(plan_index) as GamePlan;
    // The same counts a Showdown game's seats give: the validity rule on refused blocks reads every game of the pair.
    const counts = (seats ?? []).flatMap((seat) => (seat.sheet === undefined ? [] : [seat.sheet]));
    if (counts.length > 0) options.on_sheet_counts?.(plan_index, counts);
    const record = finished.get(plan_index) as NonNullable<ReturnType<typeof finished.get>>;
    return { game: plan_index, row: { game: plan_index, seed: entry.seed, opponent: idOf(entry.opponent, policy_id), outcome: "played" as const, winner: record.winner, turns: record.turns, engine: "native" as const, ...(record.feature_state === undefined ? {} : { feature_state: record.feature_state }), ...(counts.length === 0 ? {} : { sheet: sumSheetCounts(counts) }) }, episodes: [], stored, ...nativeBaseline(withRecords, native, entry) };
  });
  const lost = [...forfeited.values()].map(({ plan_index, loser, winner, cause, request_seq, detail, turns, feature_state }) => {
    const entry = byGame.get(plan_index) as GamePlan;
    return { game: plan_index, row: { game: plan_index, seed: entry.seed, opponent: idOf(entry.opponent, policy_id), outcome: "forfeit" as const, winner, turns, forfeit: { loser, cause, request_seq, detail }, ...(feature_state === undefined ? {} : { feature_state }) }, episodes: [], stored: [], ...nativeBaseline(withRecords, native, entry, false) };
  });
  // A skipped game keeps its place in the plan's order, with no winner, no turns and no Episode.
  const left = [...skipped].map(([plan_index, cause]) => {
    const entry = byGame.get(plan_index) as GamePlan;
    return { game: plan_index, row: { game: plan_index, seed: entry.seed, opponent: idOf(entry.opponent, policy_id), outcome: "skipped" as const, ...(cause === SKIP_REFUSED_CHOICE ? { skip_cause: cause } : {}), winner: null, turns: 0, engine: "native" as const }, episodes: [], stored: [], ...nativeBaseline(withRecords, native, entry, false) };
  });
  return [...played, ...lost, ...left].sort((a, b) => a.game - b.game);
}

/** The routed id of a native generation must name another policy than the pair's own and than any configured baseline (ADR-032 section 4). */
export function checkRoutedId(options: Pick<GenerationOptions, "config" | "policy_id" | "routed_policy_id">): void {
  const { routed_policy_id } = options;
  if (routed_policy_id === undefined) return;
  if (routed_policy_id === "") throw new GenerationError("routed_policy_id must not be empty");
  if (routed_policy_id === options.policy_id) throw new GenerationError("routed_policy_id must differ from policy_id");
  if (options.config.generation.baseline_games.some((baseline) => baseline.policy_id === routed_policy_id)) throw new GenerationError("routed_policy_id must not be a baseline's policy id");
}

/** Whether a seat's behaviour id is the frozen pair's own: its primary id or, in a native generation, its routed one (ADR-032 section 4). */
export const ownSeat = (id: string, policy_id: string, routed_policy_id?: string): boolean => id === policy_id || (routed_policy_id !== undefined && id === routed_policy_id);

/** The pair's own stored Episodes of played entries, with the game that played each. */
function labelRefs(entries: readonly PlayedEntry[], policy_id: string, dir: string): LabelEpisodeRef[] {
  return entries.flatMap((entry) => (entry.stored ?? []).filter((ref) => ref.behaviour_policy_id === policy_id).map(({ hash }) => ({ hash, path: join(dir, `${hash}.json`), game: entry.game })));
}

function labelContext(options: GenerationOptions, client: PolicyClient): LabelContext & { known_synthetic: TrainingPool["known_synthetic"]; behaviour_policy_id: string } {
  return {
    engine: options.engine,
    labels: options.labels as LabelSetup,
    client: client as LabelContext["client"],
    run_key: options.config.seeds.run_key,
    generation: options.generation,
    known_synthetic: options.pool.known_synthetic,
    behaviour_policy_id: options.policy_id,
  };
}

/** How long a generation may stand with no live game process and no game in flight (#1100). */
export const IDLE_GRACE_MS = 60_000;

/**
 * The idle watchdog (#1100): while the other game processes' entries are still awaited, a
 * generation with none of them alive and none of this process's games or worker restarts in
 * progress is not going to finish. `tripped` rejects after `graceMs` of that state; it never
 * resolves. Without a `live` probe (one game process) there is nothing to watch.
 */
export function watchIdle(live: (() => number) | undefined, activity: { busy: number }, graceMs: number, awaited: Promise<unknown>): { tripped: Promise<never>; stop: () => void } {
  let timer: ReturnType<typeof setInterval> | undefined;
  let settled = false;
  awaited.then(() => (settled = true), () => (settled = true));
  const tripped = new Promise<never>((_, reject) => {
    if (live === undefined) return;
    let since: number | undefined;
    timer = setInterval(() => {
      const idle = !settled && live() === 0 && activity.busy === 0;
      if (!idle) {
        since = undefined;
        return;
      }
      since ??= Date.now();
      if (Date.now() - since >= graceMs) reject(new GenerationError(`the generation is idle: no game process is running and no game is in flight for ${graceMs} ms, yet the other game processes' games have not been reported`));
    }, Math.max(1, Math.min(1000, Math.floor(graceMs / 4))));
    timer.unref();
  });
  tripped.catch(() => undefined);
  return { tripped, stop: () => clearInterval(timer) };
}

/**
 * Play the generation's plan: `options.shard`'s games here, the rest through
 * `options.others` (entries played by other game processes), then write nothing
 * yet and load the pair's own seats through the training loader. The entries are
 * put in plan order, so the result is the one a single process gives.
 *
 * Refused: a harness incident in any game (the generation fails, nothing is
 * retried); a game missing or played twice; no Episode of the pair at all (every
 * game forfeited). A game that a policy forfeited is not an Episode (it is not
 * training data) and is reported in `games`.
 */
export async function playGeneration(options: GenerationOptions): Promise<GenerationResult> {
  const { engine, config, generation, policy_id, pool } = options;
  checkPrivateComponents(pool, config);
  checkRoutedId(options);
  const plan = planGeneration(config, generation, poolShape(pool));
  const regimes = checkRegimes(options, plan);
  const stop = new AbortController();
  const activity = options.activity ?? { busy: 0 };
  const here = options.played === undefined ? playEntries({ ...options, signal: stop.signal, activity }, options.shard) : Promise.resolve([...options.played]);
  const there = options.others ?? Promise.resolve([]);
  here.catch(() => stop.abort()); // a failure of either side ends the other's games at once (#1100)
  there.catch(() => stop.abort());
  let entries: PlayedEntry[];
  const idle = watchIdle(options.live_children, activity, options.idle_grace_ms ?? IDLE_GRACE_MS, there);
  try {
    entries = (await Promise.race([Promise.all([here, there]), idle.tripped])).flat().sort((a, b) => a.game - b.game);
  } catch (error) {
    stop.abort();
    throw error;
  } finally {
    idle.stop();
  }
  if (entries.length !== plan.length || entries.some((entry, index) => entry.game !== index)) {
    throw new GenerationError("the played games are not the plan's games, each once");
  }
  checkSkips(entries, plan.length);
  const mergeStart = startTimer();
  const rows = entries.map((entry) => entry.row);
  const spilled = options.episodes_dir !== undefined;
  if (entries.some((entry) => (entry.stored !== undefined) !== spilled || (spilled && entry.episodes.length > 0))) {
    throw new GenerationError("the played games are not all kept the way this generation keeps its Episodes");
  }
  const episodes = entries.flatMap((entry) => entry.episodes);
  const refs: StoredRef[] = entries.flatMap((entry) => entry.stored ?? []);
  const limits = options.stream_limits ?? {};
  let stream: string | null = null;
  let set: TrainingSet;
  let episodeHashes: string[];
  let labelled: GenerationResult["labels"];
  if (labelsActive(options) && options.episodes_dir === undefined) throw new GenerationError("labels need episodes_dir");
  if (labelsActive(options) && options.labels_dir === undefined) throw new GenerationError("labels need labels_dir: the scratch directory the game processes leave their label files in");
  if (options.episodes_dir !== undefined) {
    if (options.stream_path === undefined) throw new GenerationError("episodes_dir needs stream_path");
    const dir = options.episodes_dir;
    const streamPath = options.stream_path;
    const ownRefs = refs.filter((ref) => ownSeat(ref.behaviour_policy_id, policy_id, options.routed_policy_id));
    if (ownRefs.length === 0) throw new GenerationError("no Episode of the frozen pair: every game was forfeited");
    const stored: StoredEpisode[] = ownRefs.map(({ hash }) => ({ hash, path: join(dir, `${hash}.json`) }));
    const training: StoredTrainingInput = { episodes: stored, ...(options.native?.spool === undefined ? {} : { spool: options.native.spool, spooled: spooledInMemory.get(options.native) ?? new Map() }), evaluation_manifests: [], known_synthetic: pool.known_synthetic, behaviour_policy_id: policy_id, ...(options.routed_policy_id === undefined ? {} : { routed_behaviour_policy_id: options.routed_policy_id }), ...privateRun(pool, config.seeds.run_key), ...clockedSetup(trainSetupParts(options, config, engine), options.sheet_clock) };
    const { on_finished } = options;
    if (on_finished !== undefined && training.spool !== undefined) {
      const spooled = { ...training, spool: training.spool };
      await phasedAsync("play", "spool_rest", () => spoolTheRest(spooled, limits));
      on_finished(stored.map(({ hash }) => hash).sort());
    }
    set = await phasedAsync("play", "stream", () => writeStoredTrainingStream(training, { ...limits, path: streamPath }));
    episodeHashes = refs.map((ref) => ref.hash);
    if (labelsActive(options)) {
      if (options.labels_path === undefined) throw new GenerationError("labels need labels_path");
      const labels = options.labels as LabelSetup;
      try {
        const written = await writeLabelStream({
          context: labelContext(options, options.client),
          clients: [options.client, ...(options.peers ?? [])] as LabelContext["client"][],
          episodes: labelRefs(entries, policy_id, dir),
          dir: options.labels_dir as string,
          path: options.labels_path,
          limits,
          ...(options.features === undefined ? {} : { features: { engine, configs: options.features, ...(options.features_dir === undefined ? {} : { precomputed: readFeatureRows(engine, options.features, options.features_dir) }) } }),
        });
        labelled = { search_config_hash: labels.search_config_hash, search_identity_hash: labelPolicy(labels, options.client).identity_hash, set: written.set, path: options.labels_path, totals: written.totals };
      } catch (error) {
        if (error instanceof LabelError) throw new GenerationError(error.message);
        throw error;
      }
    }
  } else {
    const own = episodes.filter((episode) => ownSeat(episode.provenance.behaviour_policy_id, policy_id, options.routed_policy_id));
    if (own.length === 0) throw new GenerationError("no Episode of the frozen pair: every game was forfeited");
    const input = { episodes: own, evaluation_manifests: [], known_synthetic: pool.known_synthetic, behaviour_policy_id: policy_id, ...(options.routed_policy_id === undefined ? {} : { routed_behaviour_policy_id: options.routed_policy_id }), ...(options.features === undefined ? {} : { features: { engine, configs: options.features } }), ...(options.sheet === undefined ? {} : { sheet: options.sheet }), ...formatsOf(config), ...privateRun(pool, config.seeds.run_key) };
    if (options.stream_path === undefined) {
      ({ stream, set } = await loadTrainingSet(input, limits));
    } else {
      set = await writeTrainingStream(input, { ...limits, path: options.stream_path });
    }
    episodeHashes = await Promise.all(episodes.map((episode) => episodeHash(episode, nodeSha256)));
  }
  const drawn = syntheticDrawnHashes(plan, pool);
  const result: GenerationResult = {
    generation,
    plan,
    games: rows,
    episodes,
    episodes_dir: options.episodes_dir ?? null,
    episode_hashes: episodeHashes,
    stream,
    stream_path: options.stream_path ?? null,
    set,
    run_record: await buildLeagueRunRecord({ config, generation, pair_policy_id: policy_id, plan, games: rows, ...(regimes === undefined ? {} : { regimes: regimeCounts(plan, config), game_manifests: regimes.sorted }), baseline_reports: entries.flatMap((entry) => (entry.baseline === undefined ? [] : [entry.baseline])) }),
    training_set_hash: await nodeSha256(new TextEncoder().encode(jcs(set as unknown as Json))),
    manifest: resolveFormat(engine, config.format_id).manifest,
    team_hashes: drawn,
    ...(regimes === undefined ? {} : { game_manifests: regimes.sorted }),
    ...(labelled === undefined ? {} : { labels: labelled }),
  };
  addSince("merge", mergeStart); // the serial tail after the games: stream, hashing, run record
  return result;
}

/**
 * Write a generation's files under `dir` (created if needed), all canonical JSON
 * except the stream, which is the loader's own bytes:
 * `episodes/<episode hash>.json` (every played seat), `stream.jsonl` (already on disk when the
 * generation was played with a `stream_path`, written in chunks),
 * `training-set.json`, `plan.json`, `league-run.json` (the LeagueRunRecord) and `generation.json` (the per-game rows and
 * the hashes the Python driver records). Nothing in them depends on the clock.
 */
export function writeGeneration(dir: string, result: GenerationResult): void {
  const episodes = join(dir, "episodes");
  mkdirSync(episodes, { recursive: true });
  const put = (name: string, value: unknown): void => writeDurable(join(dir, name), `${jcs(value as Json)}\n`);
  if (result.episodes_dir === null) {
    result.episodes.forEach((episode, index) => put(`episodes/${result.episode_hashes[index]}.json`, episode));
  } else if (result.episodes_dir !== episodes) {
    throw new GenerationError(`the Episodes were written to ${result.episodes_dir}, not to ${episodes}`);
  }
  const streamPath = join(dir, "stream.jsonl");
  if (result.stream_path === null) {
    writeDurable(streamPath, result.stream as string);
  } else if (result.stream_path !== streamPath) {
    throw new GenerationError(`the stream was written to ${result.stream_path}, not to ${streamPath}`);
  }
  put("training-set.json", result.set);
  if (result.labels !== undefined) {
    if (result.labels.path !== join(dir, "labels.jsonl")) throw new GenerationError(`the label stream was written to ${result.labels.path}, not to ${join(dir, "labels.jsonl")}`);
    if (result.labels.set !== null) put("label-set.json", result.labels.set);
  }
  put("plan.json", result.plan);
  put("league-run.json", result.run_record);
  // generation.json last: it is the file that says the rest is whole.
  put("generation.json", {
    schema_version: 1,
    generation: result.generation,
    games: result.games,
    forfeits: result.games.filter((game) => game.outcome === "forfeit").length,
    // Present only when a game was forfeited, so a run without forfeits writes the bytes it always did.
    ...(result.games.some((game) => game.outcome === "forfeit") ? { forfeit_causes: forfeitCauses(result.games) } : {}),
    episode_hashes: [...result.episode_hashes].sort(),
    training_set_hash: result.training_set_hash,
    examples: result.set.examples,
    manifest: result.manifest,
    team_hashes: result.team_hashes,
    // Present only in a mixed-format run, so every other run writes the bytes it always did.
    ...(result.game_manifests === undefined ? {} : { game_manifests: result.game_manifests }),
    // Present only in a labelled generation, so every other run writes the bytes it always did.
    ...(result.labels === undefined ? {} : { search_labels: { search_config_hash: result.labels.search_config_hash, search_identity_hash: result.labels.search_identity_hash, ...labelCounts(result.labels.totals) } }),
  });
  syncDir(episodes);
  syncDir(dir);
}

/** Write a file and flush it to disk before returning. */
export function writeDurable(path: string, data: string): void {
  const descriptor = openSync(path, "w");
  try {
    writeSync(descriptor, data);
    fsyncSync(descriptor);
  } finally {
    closeSync(descriptor);
  }
}

/** Flush a directory's entries to disk. */
export function syncDir(path: string): void {
  const descriptor = openSync(path, "r");
  try {
    fsyncSync(descriptor);
  } finally {
    closeSync(descriptor);
  }
}
