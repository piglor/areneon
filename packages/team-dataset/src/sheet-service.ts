// The opponent sheet blocks of written Episodes, built by one thread that owns the engine and the belief (`sheet-pool.ts` runs one per worker thread). A task holds
// what `episodeSheets` reads of an Episode: the seat's own channel, its own team and the regime of the game's format. Nothing here sees the opponent's team, the seed or
// a hash the play recorded: the writer compares the blocks with it. The setup is the run's own (`sheetSetup` of its config), so the blocks are the bytes the writer
// would build itself.
import { type BeliefFeaturesFactory, buildSheets, type Engine, type EpisodeSheets, loadEngine, sheetSetup, type SheetTask, type TrainingRunConfig } from "@areneon/showdown-bridge";
import { writeFileSync } from "node:fs";
import { threadId } from "node:worker_threads";
import { trial } from "@areneon/showdown-bridge";
import { createBeliefFeatures } from "./belief-features.ts";

export interface SheetServiceSpec {
  config: TrainingRunConfig;
}

/** One Episode to build the blocks of. No generation shares the belief's kept work with another, so each `generation` gets a setup of its own. */
export interface SheetRequest {
  id: number;
  generation: number;
  task: SheetTask;
}

export type SheetAnswer = { id: number; built: EpisodeSheets & { ms: number } } | { id: number; defect: string };

export interface SheetService {
  answer(request: SheetRequest): SheetAnswer;
}

const factory: BeliefFeaturesFactory = (context) => createBeliefFeatures(context);

export function createSheetService({ config }: SheetServiceSpec, engine: Engine = loadEngine()): SheetService {
  let kept: { generation: number; setup: NonNullable<ReturnType<typeof sheetSetup>>["setup"] } | undefined;
  const setupOf = (generation: number): NonNullable<typeof kept>["setup"] => {
    if (kept?.generation !== generation) {
      const made = sheetSetup(engine, config, factory);
      if (made === undefined) throw new Error("the run config names no opponent sheet");
      kept = { generation, setup: made.setup };
    }
    return kept.setup;
  };
  return {
    answer({ id, generation, task }) {
      try {
        const setup = setupOf(generation);
        const began = performance.now();
        const made = { id, built: { ...buildSheets(setup, task), ms: performance.now() - began } };
        const t = trial(); // THROWAWAY
        t.episodes = (t.episodes ?? 0) + 1;
        t.total_ms = (t.total_ms ?? 0) + performance.now() - began;
        t.memo_generations = generation;
        if (process.env.TRIAL_STATS) writeFileSync(`${process.env.TRIAL_STATS}/${process.pid}-${threadId}.json`, JSON.stringify(t));
        return made;
      } catch (error) {
        // The class of what went wrong only: a message can quote the channel.
        return { id, defect: `the opponent sheet blocks of an Episode could not be built (${(error as Error).name})` };
      }
    },
  };
}
