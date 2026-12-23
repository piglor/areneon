// The opponent sheet blocks of written Episodes, built by one thread that owns the engine and the belief (`sheet-pool.ts` runs one per worker thread). A task holds
// what `episodeSheets` reads of an Episode: the seat's own channel, its own team and the regime of the game's format. Nothing here sees the opponent's team, the seed or
// a hash the play recorded: the writer compares the blocks with it. The setup is the run's own (`sheetSetup` of its config), so the blocks are the bytes the writer
// would build itself.
import { type BeliefFeaturesFactory, buildSheets, type Engine, type EpisodeSheets, loadEngine, sheetSetup, type SheetTask, type TrainingRunConfig } from "@areneon/showdown-bridge";
import { appendFileSync } from "node:fs";
import { threadId } from "node:worker_threads";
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

let dumped = 0;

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
        const cpu = (): number => { const t = process.threadCpuUsage(); return (t.user + t.system) / 1000; }; // THROWAWAY: thread CPU time
        const file = process.env.TRIAL_TASKS === undefined ? undefined : `${process.env.TRIAL_TASKS}/${process.pid}-${threadId}.jsonl`;
        if (file !== undefined && dumped++ < 500) appendFileSync(file, `${dumped === 1 ? `${JSON.stringify(config)}\n` : ""}${JSON.stringify({ id, generation, task })}\n`);
        const began = cpu();
        const made = { id, built: { ...buildSheets(setup, task), ms: cpu() - began } };
        return made;
      } catch (error) {
        // The class of what went wrong only: a message can quote the channel.
        return { id, defect: `the opponent sheet blocks of an Episode could not be built (${(error as Error).name})` };
      }
    },
  };
}
