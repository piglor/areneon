// The engine call that settles the faint queue after `Pokemon.faint()`: `Battle.resolveFaints` at the pinned engine, and
// `Battle.faintMessages` at the frozen sample engine (the contract samples are captured at an older commit, see
// `make sample-engine`). A battle with neither is refused, never skipped.

import { EngineError } from "./engine.ts";

/** The slice of a `Battle` that settles faints, whichever name the engine gives it. */
export interface FaintSettler {
  resolveFaints?: () => unknown;
  faintMessages?: () => unknown;
}

/** Settle the faint queue of `battle` with the engine's own method. */
export function settleFaints(battle: FaintSettler): void {
  if (typeof battle.resolveFaints === "function") battle.resolveFaints();
  else if (typeof battle.faintMessages === "function") battle.faintMessages();
  else throw new EngineError("the engine's Battle has neither resolveFaints nor faintMessages");
}
