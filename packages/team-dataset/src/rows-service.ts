// The damage row check of written Episodes, done by one thread that owns the engine and the feature set (`rows-check.ts` runs one per worker thread). A task is one
// Episode: the thread reads it and its rows file, builds the rows again with the pinned probe and compares them, all by `compareSidecarRows`, the function the play
// process runs without threads. The feature set is the run's own (`featureSetup` of its config); a thread that computes another hash than the play process compares nothing.
import { compareSidecarRows, configuredSetHash, type Engine, featureSetup, loadEngine, type RowsEpisode, type SidecarRowsReport, syntheticTeamHashes, type TrainingRunConfig } from "@areneon/showdown-bridge";
import { createBeliefFeatures } from "./belief-features.ts";
import type { ThreadService } from "./check-threads.ts";
import { beliefWorldsFactory } from "./damage-aware-worlds.ts";

/** What a thread is started with. */
export interface RowsServiceSpec {
  config: TrainingRunConfig;
  /** The pinned engine and the feature set of the play process. */
  showdown_commit: string;
  feature_set_hash: string;
  /** The hashes of the known synthetic teams. */
  known_synthetic: readonly string[];
}

export interface RowsTask {
  episode: RowsEpisode;
  /** The directory of the rows files. */
  dir: string;
}

/** One Episode's report, or the failure's name and message: the play process throws the same words. */
export type RowsAnswer = { report: SidecarRowsReport } | { failure: { name: string; message: string } };

/** `engine`: test seam. */
export function createRowsService({ config, showdown_commit, feature_set_hash, known_synthetic }: RowsServiceSpec, engine: Engine = loadEngine(process.env.SHOWDOWN_DIR || undefined)): ThreadService<RowsTask, RowsAnswer> {
  if (engine.commit !== showdown_commit) throw new Error("a thread that checks the damage rows loaded another Showdown than the play process");
  const configs = featureSetup(engine, config, beliefWorldsFactory, (context) => createBeliefFeatures(context))?.configs;
  if (configs === undefined) throw new Error("the run config names no candidate feature set");
  if (configuredSetHash(engine, configs) !== feature_set_hash) throw new Error("a thread that checks the damage rows has another feature set than the play process");
  const context = { engine, configs, known_synthetic: syntheticTeamHashes(known_synthetic) };
  return {
    async answer({ episode, dir }) {
      try {
        return { report: await compareSidecarRows(context, [episode], dir) };
      } catch (error) {
        const { name, message } = error as Error;
        return { failure: { name, message } };
      }
    },
    close: () => Promise.resolve(),
  };
}
