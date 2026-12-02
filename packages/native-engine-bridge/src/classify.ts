// Forced draws classify a difference (ADR-031 section 3): a game whose natural-seed native play differs from the pinned engine's replay
// is replayed natively with the reference's draws forced, from the plan entry. The forced replay is a port (the loop supplies it).
//  - `draw_stream`: forced, the game is equal: the rules agree and only the natural draw stream (seed use, draw order) differs;
//  - `logic`: it still differs with every draw forced: the native rules differ;
//  - `reference_limit`: the pinned reference cannot replay the game (or the forced replay), so nothing can be compared.
// A class is DIAGNOSTIC DETAIL, never a milder verdict for `draw_stream`: ADR-031's per-request equality includes the draw requests
// (kind, arguments, order), so a difference that vanishes under forced draws is still a failed comparison (the native engine asked for
// other draws: the omitted-handler class, Gravity and Ripen, which only forced draws catch). `draw_stream` and `logic` therefore have
// the same consequence; only `reference_limit` is milder: ADR-031 section 3, "a reference_limit does (1) and (2) only" (revoke, re-run).
// Pure classification: what the standing does with a class (revocation, taint) is `standing.ts`'s, wired by the driver.
import { REFERENCE_LIMIT, ShadowError, type ShadowReport } from "./shadow.ts";

export type ForcedOutcome = "equal" | "differs" | typeof REFERENCE_LIMIT;
export type DifferenceClass = "draw_stream" | "logic" | "reference_limit";

const CLASS: Record<ForcedOutcome, DifferenceClass> = { equal: "draw_stream", differs: "logic", [REFERENCE_LIMIT]: "reference_limit" };

/** The class of each differing or reference-limit game of a shadow report, in the report's sample order; `forced` is asked once per differing game. */
export async function classifyDifferences(report: ShadowReport, forced: (game: string) => Promise<ForcedOutcome>): Promise<{ game: string; class: DifferenceClass }[]> {
  const order = new Map(report.sample.map((id, i) => [id, i]));
  const rank = (id: string): number => {
    const found = order.get(id);
    if (found === undefined) throw new ShadowError("a difference names a game outside the shadow sample");
    return found;
  };
  const differing = [...new Set(report.differences.map((d) => d.battle_id))];
  for (const id of differing) rank(id);
  const classes = new Map<string, DifferenceClass>();
  for (const id of report.reference_limit) classes.set(id, "reference_limit");
  for (const id of differing.sort((a, b) => rank(a) - rank(b))) classes.set(id, CLASS[await forced(id)]);
  return [...classes].map(([game, c]) => ({ game, class: c })).sort((a, b) => rank(a.game) - rank(b.game));
}

/** What a class does to the run (ADR-031 section 3): revoke the entities, taint the earlier generations, count for the two-generation fallback. */
export interface Consequence {
  revoke: boolean;
  taint: boolean;
  counts_for_fallback: boolean;
}

const DIFFERENCE: Consequence = { revoke: true, taint: true, counts_for_fallback: true };
const LIMIT: Consequence = { revoke: true, taint: false, counts_for_fallback: false };

export const consequenceOf = (cls: DifferenceClass): Consequence => ({ ...(cls === "reference_limit" ? LIMIT : DIFFERENCE) });
