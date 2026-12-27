// The candidate feature set a run reads, and the builder for it (ADR-022 erratum E-22.3). The play-time actor, the training
// loader and the row recomputation of the game processes all build rows through this one dispatch, so a set's rows are the
// same bytes wherever they are made. `probe-damage/1` is `candidateFeatures`, `probe-damage/2` is `candidateFeatures2`, `probe-damage/3` is `candidateFeatures3`,
// `probe-damage-belief/1` is `candidateFeaturesBelief`, `probe-outcome/1` is `candidateFeaturesOutcome`. The wire carries `probe-outcome/1` since E-22.5 slice H4 and the run config enums name it since the encoder
// that reads it (slice H5).
import { candidateFeatures, candidateFeaturesG, type CandidateFeatures, type FeatureConfigs, type FeatureMemo, featureSetHash, featureSetIdentity, type FeatureSetId, FEATURE_SET, FEATURE_SET_3, FEATURE_SET_BELIEF, FEATURE_SET_OUTCOME, FEATURE_SET_4, FEATURE_SET_SHEET } from "./candidate-features.ts";
import { type CandidateFeatures4, candidateFeatures4, candidateFeatures4G } from "./candidate-features-4.ts";
import { candidateFeaturesBelief, type CandidateFeaturesBelief } from "./candidate-features-belief.ts";
import { candidateFeatures2, candidateFeatures2G, type CandidateFeatures2 } from "./candidate-features-2.ts";
import { candidateFeatures3, candidateFeatures3G, type CandidateFeatures3 } from "./candidate-features-3.ts";
import { type CandidateFeaturesSheet, candidateFeaturesSheet, candidateFeaturesSheetG } from "./candidate-features-sheet.ts";
import { candidateFeaturesOutcome, candidateFeaturesOutcomeG, type CandidateFeaturesOutcome } from "./candidate-features-outcome.ts";
import type { Candidate } from "./choices.ts";
import type { Engine, PokemonSet } from "./engine.ts";
import type { PlayerChannel } from "./observation.ts";
import type { Gen } from "./probe-batch.ts";

/** The object a decision carries under either set. */
export type AnyCandidateFeatures = CandidateFeatures | CandidateFeatures2 | CandidateFeatures3 | CandidateFeaturesBelief | CandidateFeaturesOutcome | CandidateFeatures4 | CandidateFeaturesSheet;

/** The set a run reads: the configs' own, `probe-damage/1` when they name none (so every earlier caller is unchanged). */
export const featureSetOf = (configs: Pick<FeatureConfigs, "feature_set">): FeatureSetId => configs.feature_set ?? FEATURE_SET;

/** Whether `name` is a feature set this side can build. */
export const isFeatureSetId = (name: string): name is FeatureSetId => name === FEATURE_SET || name === "probe-damage/2" || name === FEATURE_SET_3 || name === FEATURE_SET_BELIEF || name === FEATURE_SET_OUTCOME || name === FEATURE_SET_4 || name === FEATURE_SET_SHEET;

/** `feature_set_hash` of the set the configs name; under a rebind (`FeatureConfigs.rebound`) the hash the run names, as its rows carry it. */
export function configuredSetHash(engine: Engine, configs: FeatureConfigs): string {
  const computed = featureSetHash(featureSetIdentity(engine, configs, featureSetOf(configs)));
  return configs.rebound !== undefined && computed === configs.rebound.from ? configs.rebound.to : computed;
}

/** The rows of a run under a rebind carry the hash the run names (`FeatureConfigs.rebound`); every other run's rows are returned as built. */
function relabelled<T extends AnyCandidateFeatures>(configs: Pick<FeatureConfigs, "rebound">, features: T): T {
  const { rebound } = configs;
  return rebound !== undefined && features.feature_set_hash === rebound.from ? { ...features, feature_set_hash: rebound.to } : features;
}

/** The features of one decision under `set` (default: the configs' own). Throws `FeatureBuildError` as the builders do. */
export function buildFeatures(
  engine: Engine,
  configs: FeatureConfigs,
  channel: PlayerChannel,
  team: readonly Readonly<PokemonSet>[],
  candidates: readonly Pick<Candidate, "choice" | "pending">[],
  memo: FeatureMemo,
  set: FeatureSetId = featureSetOf(configs),
): AnyCandidateFeatures {
  return relabelled(configs, buildUnlabelled(engine, configs, channel, team, candidates, memo, set));
}

function buildUnlabelled(
  engine: Engine,
  configs: FeatureConfigs,
  channel: PlayerChannel,
  team: readonly Readonly<PokemonSet>[],
  candidates: readonly Pick<Candidate, "choice" | "pending">[],
  memo: FeatureMemo,
  set: FeatureSetId,
): AnyCandidateFeatures {
  if (set === "probe-damage/2") return candidateFeatures2(engine, configs, channel, team, candidates, memo);
  if (set === FEATURE_SET_3) return candidateFeatures3(engine, configs, channel, team, candidates, memo);
  if (set === FEATURE_SET_OUTCOME) return candidateFeaturesOutcome(engine, configs, channel, team, candidates, memo);
  if (set === FEATURE_SET_BELIEF) return candidateFeaturesBelief(engine, configs, channel, team, candidates, memo);
  if (set === FEATURE_SET_4) return candidateFeatures4(engine, configs, channel, team, candidates, memo);
  if (set === FEATURE_SET_SHEET) return candidateFeaturesSheet(engine, configs, channel, team, candidates, memo);
  return candidateFeatures(engine, configs, channel, team, candidates, memo);
}

/**
 * `buildFeatures` as a generator: the same builders, with their mechanics queries yielded to the batch seam (`probe-batch.ts`)
 * instead of asked in line. The belief-world set (`probe-damage-belief/1`) asks the probe inside closures of its own and runs inline:
 * the wave's batch has no query of it. `configs` should be the ones `batchRunnerOf` returned, so every query uses one rules snapshot.
 */
export function* buildFeaturesG(
  engine: Engine,
  configs: FeatureConfigs,
  channel: PlayerChannel,
  team: readonly Readonly<PokemonSet>[],
  candidates: readonly Pick<Candidate, "choice" | "pending">[],
  memo: FeatureMemo,
  set: FeatureSetId = featureSetOf(configs),
): Gen<AnyCandidateFeatures> {
  return relabelled(configs, yield* buildUnlabelledG(engine, configs, channel, team, candidates, memo, set));
}

function* buildUnlabelledG(
  engine: Engine,
  configs: FeatureConfigs,
  channel: PlayerChannel,
  team: readonly Readonly<PokemonSet>[],
  candidates: readonly Pick<Candidate, "choice" | "pending">[],
  memo: FeatureMemo,
  set: FeatureSetId,
): Gen<AnyCandidateFeatures> {
  if (set === "probe-damage/2") return yield* candidateFeatures2G(engine, configs, channel, team, candidates, memo);
  if (set === FEATURE_SET_3) return yield* candidateFeatures3G(engine, configs, channel, team, candidates, memo);
  if (set === FEATURE_SET_OUTCOME) return yield* candidateFeaturesOutcomeG(engine, configs, channel, team, candidates, memo);
  if (set === FEATURE_SET_BELIEF) return candidateFeaturesBelief(engine, configs, channel, team, candidates, memo);
  if (set === FEATURE_SET_4) return yield* candidateFeatures4G(engine, configs, channel, team, candidates, memo);
  if (set === FEATURE_SET_SHEET) return yield* candidateFeaturesSheetG(engine, configs, channel, team, candidates, memo);
  return yield* candidateFeaturesG(engine, configs, channel, team, candidates, memo);
}
