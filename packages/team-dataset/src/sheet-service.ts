// The opponent sheet blocks of written Episodes, built by one thread that owns the engine and the belief (`sheet-pool.ts` runs one per worker thread). A task holds
// what `episodeSheets` reads of an Episode: the seat's own channel, its own team and the regime of the game's format. Nothing here sees the opponent's team, the seed or
// a hash the play recorded: the writer compares the blocks with it. The setup is the run's own (`sheetSetup` of its config), so the blocks are the bytes the writer
// would build itself.
import { writeFileSync } from "node:fs";
import { type BeliefFeaturesFactory, buildSheets, type BuiltSheets, type Engine, type LeaveOut, leaveOutOf, loadEngine, sheetSetup, type SheetTask, type TrainingRunConfig, TrapEffectsError } from "@areneon/showdown-bridge";
import { createBeliefFeatures } from "./belief-features.ts";

export interface SheetServiceSpec {
  config: TrainingRunConfig;
  /** `needed` leaves out the trapping scenarios that the engine's own data rule out (`trap-effects.ts`); absent or `all`, every one is played. No block differs. */
  scenarios?: TrapScenarios;
}
export type TrapScenarios = "all" | "needed";

/** One Episode to build the blocks of. No generation shares the belief's kept work with another, so each `generation` gets a setup of its own. */
export interface SheetRequest {
  id: number;
  generation: number;
  task: SheetTask;
}

export type SheetAnswer = { id: number; built: BuiltSheets } | { id: number; defect: string };

export interface SheetService {
  answer(request: SheetRequest): SheetAnswer;
}

/** Where the watchdog looks for a contradiction (`ml/areneon_ml/loop/watchdog.py`); it sets the variable for the run it starts. */
export const CONTRADICTION_ENV = "ARENEON_CONTRADICTION_MARK";
/** The engine's data were wrong about a scenario: the run must end, whatever becomes of this process and of the error on its way. The mark says nothing else. */
function markContradiction(): void {
  const path = process.env[CONTRADICTION_ENV];
  if (path !== undefined) writeFileSync(path, "trap_contradiction\n");
}

const factory: BeliefFeaturesFactory = (context) => createBeliefFeatures(context);

export function createSheetService({ config, scenarios }: SheetServiceSpec, engine: Engine = loadEngine(), ruleOf: typeof leaveOutOf = leaveOutOf): SheetService {
  // One rule for as long as the thread lives: a candidate's first scenario is played once in it.
  const rule: LeaveOut | undefined = scenarios === "needed" ? ruleOf(engine, config.format_id) : undefined;
  let kept: { generation: number; setup: NonNullable<ReturnType<typeof sheetSetup>>["setup"] } | undefined;
  const setupOf = (generation: number): NonNullable<typeof kept>["setup"] => {
    if (kept?.generation !== generation) {
      const made = sheetSetup(engine, config, factory);
      if (made === undefined) throw new Error("the run config names no opponent sheet");
      kept = { generation, setup: { ...made.setup, leave_out: rule } };
    }
    return kept.setup;
  };
  return {
    answer({ id, generation, task }) {
      try {
        const setup = setupOf(generation);
        const before = { skipped: 0, replayed: 0, ...rule?.counts };
        const began = performance.now();
        const built = { ...buildSheets(setup, task), ms: performance.now() - began };
        if (scenarios !== "needed") return { id, built };
        // Asked for and not possible (another engine than the table's) is said too: nothing left out, nothing replayed.
        const { skipped, replayed } = rule?.counts ?? before;
        return { id, built: { ...built, scenarios: { skipped: skipped - before.skipped, replayed: replayed - before.replayed } } };
      } catch (error) {
        if (error instanceof TrapEffectsError) markContradiction();
        // The class of what went wrong only: a message can quote the channel.
        return { id, defect: `the opponent sheet blocks of an Episode could not be built (${(error as Error).name})` };
      }
    },
  };
}
