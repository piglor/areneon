// One `move_outcome` answer of the pinned probe under one resolved history. Kept apart from `mechanics-probe.ts`, which is a
// damage-kernel input (its bytes are frozen with the kernel's admission ledger).
import { MechanicsProbeError } from "./mechanics-error.ts";
import type { ResolvedHistory } from "./mechanics-history.ts";
import { probeMoveOutcome } from "./mechanics-outcome.ts";
import { type MechanicsContext, probeEnvelope } from "./mechanics-probe.ts";
import type { ParsedMechanicsQuery } from "./mechanics-query.ts";
import type { Outcome } from "./mechanics-result.ts";
import { statePlan } from "./world-state.ts";
import { loadWorldWriters } from "./world-writers.ts";

/**
 * The pinned probe's answer to a `move_outcome` query under ONE resolved history (one variant of the two ends rule), without the
 * combination of the variants: what the native layer's fixtures (`nativeOutcomeCases`) state per case. Throws a
 * `MechanicsProbeError` for a declared state or action the engine refuses, as `probeMechanics` does. The stall counter's condition
 * is the one `probeMechanics` writes (the reviewed world writers' Protect counter).
 */
export function probeOutcomeVariant(context: MechanicsContext, query: ParsedMechanicsQuery, resolved: ResolvedHistory | null): Outcome {
  const envelope = probeEnvelope(context, query);
  if (envelope.kind === "done") throw new MechanicsProbeError("the envelope answers this query");
  const asked = query.query;
  if (asked.kind !== "move_outcome") throw new MechanicsProbeError("not a move outcome query");
  const stall = resolved === null ? "" : statePlan(loadWorldWriters(context.engine, query.format_id)).conditionOf("protect_counter");
  return probeMoveOutcome(context.engine, envelope.scenario_id, asked, envelope.sets, resolved === null ? null : { resolved, stall });
}
