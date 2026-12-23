// The `opponent_sheet` encoder option of a run at this checkout: the feature set and the hash of the belief its blocks are built from. The hash
// moves with the channel reader, the usage prior and the belief config, so a run config that is written once cannot hold it for later commits.
import { ACTIVE_FORMAT, type Engine, goldenTeamVocabulary, resolveFormat, type TrainingRunConfig } from "@areneon/showdown-bridge";
import { readerSha256 } from "../../public-state/src/index.ts";
import { createBeliefFeatures } from "./belief-features.ts";

export type OpponentSheetOption = NonNullable<NonNullable<TrainingRunConfig["model"]["encoder"]["options"]>["opponent_sheet"]>;

/** The option that names the closed-sheet belief of the active format, as this checkout computes it. */
export function opponentSheetSource(engine: Engine): OpponentSheetOption {
  const { features_hash } = createBeliefFeatures({ engine, vocabulary: goldenTeamVocabulary(), reader_sha256: readerSha256(), manifest: resolveFormat(engine, ACTIVE_FORMAT).manifest });
  return { feature_set: "opponent-sheet/1", feature_set_hash: features_hash };
}
