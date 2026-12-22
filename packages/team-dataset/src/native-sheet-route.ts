// What the generation router screens an `opponent_sheet` run's games with (`routePlan`'s `sheet`): the belief's prior and the team
// vocabulary of the run's format, read from the same committed files the run's belief reads. Absent for a run whose encoder options do not name
// `opponent_sheet`.
import { readFileSync } from "node:fs";
import type { SheetRouteData } from "@areneon/native-engine-bridge";
import { goldenTeamVocabulary, readUsagePrior, type TrainingRunConfig } from "@areneon/showdown-bridge";
import { searchWorldsFiles } from "./search-worlds.ts";

export function sheetRouteData(config: TrainingRunConfig): SheetRouteData | undefined {
  if (config.model.encoder.options?.opponent_sheet === undefined) return undefined;
  const vocabulary = goldenTeamVocabulary();
  const files = searchWorldsFiles(config.format_id);
  return { prior: readUsagePrior(JSON.parse(readFileSync(files.generator_prior_file, "utf8")), vocabulary), vocabulary };
}
