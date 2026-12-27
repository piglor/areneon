// The hashes a run config holds of this checkout's own sources: the opponent sheet's belief and the damage rows' feature set. Both move with the
// code, so a config that is written once holds a placeholder (64 zeros), and it is filled in at the commit the run plays at.
import { computedFeatureSetup, type Engine, readTrainingRunConfig, type TrainingRunConfig } from "@areneon/showdown-bridge";
import { opponentSheetSource } from "./opponent-sheet-source.ts";

export const PLACEHOLDER_HASH = "0".repeat(64);

/** `raw` with every placeholder filled in. A hash that is written out is left as it is: the run refuses a wrong one. */
export function withSourceHashes(engine: Engine, raw: unknown): TrainingRunConfig {
  const config = readTrainingRunConfig(structuredClone(raw));
  const options = config.model.encoder.options;
  if (options?.opponent_sheet?.feature_set_hash === PLACEHOLDER_HASH) options.opponent_sheet = opponentSheetSource(engine);
  const features = options?.candidate_features;
  if (features?.feature_set_hash === PLACEHOLDER_HASH) features.feature_set_hash = (computedFeatureSetup(engine, config) as { found: string }).found;
  return config;
}
