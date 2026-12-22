// The block sources of a progress evaluation (ADR-027 sections 5 and 5a): which block a seat's worker is given in each regime,
// and how a match names it. An open match gets `engine-sheet/1` (the engine's sheet, the belief's share brought); a closed match
// the run's closed source: `belief` (the opponent belief's marginals) or `revealed-only/1` (what the battle has shown). The
// oracle diagnostic is built elsewhere (`oracle-sheet.ts`) and named here by kind only.
import type { OpponentSheet } from "@areneon/schema/types/v1/opponent-sheet.ts";
import type { SheetBuilder, SheetInput } from "./belief-features.ts";
import { engineSheetHashOf, REVEALED_ONLY_HASH, revealedOnlySheet } from "./sheet-builders.ts";

/** The closed-format source of a run's blocks. */
export type ClosedSheetSource = "belief" | "revealed-only";

/** A match's block source as the record names it. */
export interface SheetSource {
  readonly kind: OpponentSheet["source"]["kind"];
  readonly hash: string;
}

/**
 * The source of the blocks of one regime: `engine-sheet` (open), else the closed source's. `belief_features_hash` is the one
 * the worker states; the belief's block names it, the open block derives from it, a revealed-only block has its own.
 */
export function sheetSourceOf(regime: "open" | "closed", closed: ClosedSheetSource, belief_features_hash: string): SheetSource {
  if (regime === "open") return { kind: "engine-sheet", hash: engineSheetHashOf(belief_features_hash) };
  return closed === "belief" ? { kind: "belief", hash: belief_features_hash } : { kind: "revealed-only", hash: REVEALED_ONLY_HASH };
}

/** The `revealed-only/1` builder of one game: what the reader shows of the opponent, no belief. Fails closed on a flagged channel. */
export function createRevealedOnlyBuilder(): SheetBuilder {
  let requests = 0;
  // The ability each opponent Pokemon showed as its own, last seen before it Mega Evolved (a builder is made per game and sees its requests in order).
  const before_mega = new Map<number, string>();
  return {
    build({ state, flags }: SheetInput): OpponentSheet {
      requests += 1;
      state.opponent.roster.forEach((mon, index) => {
        if (mon.mega) return;
        if (mon.ability !== null && !mon.ability_received) before_mega.set(index, mon.ability);
        else before_mega.delete(index);
      });
      return revealedOnlySheet(state.opponent, flags, before_mega);
    },
    counts: () => ({ requests, refused: 0, refusals: [] }),
  };
}
