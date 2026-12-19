// The oracle sheet: a diagnostic block that holds the TRUE opponent sheet in a closed-format game (ADR-027 section 7, owner
// question 4). It is hidden information and exists for one purpose: the progress evaluation's labelled E2 diagnostic, which
// asks how much a perfect sheet would be worth. It is never a result and never training data.
//
// What keeps it out of training (each is a test):
//  - It is a branded wrapper, not an `OpponentSheet`: the brand key is not exported, so nothing outside this module can make
//    one, and no function that takes a block (the training loader, the Episode and sidecar writers, the policy query writer)
//    accepts it.
//  - Only the progress evaluation imports this module (a source scan). It builds the block from the plan's team given to it,
//    never from a channel, and unwraps it only into the seat of the diagnostic game it plays.
//  - Its games are `policyGame`s of the evaluation: no Episode, no sidecar, no stream line is written for them.
//  - The loader and the sidecar reader refuse a block of kind `oracle-diagnostic` as well (belt and braces).

import type { OpponentSheet } from "@areneon/schema/types/v1/opponent-sheet.ts";
import type { PokemonSet } from "./engine.ts";
import type { SheetBuilder, SheetInput } from "./belief-features.ts";
import { ORACLE_NOTICE, ORACLE_PREFIX } from "./progress-records.ts";
import type { ActorSheet } from "./policy-actor.ts";

export { ORACLE_NOTICE, ORACLE_PREFIX };

declare const brand: unique symbol;

/** An oracle block, wrapped: it is not an `OpponentSheet` (nothing that takes a block takes it). */
export interface OracleSheet {
  readonly [brand]: true;
  readonly notice: typeof ORACLE_NOTICE;
  /** Read only by `oracleSeatSheet`. */
  readonly block: OpponentSheet;
}

/** A team this builder cannot make a block of; the message names a rule and quotes no value. */
export class OracleSheetError extends Error {
  override name = "OracleSheetError";
}

const FULL = 1_000_000;
const toId = (text: string): string => text.toLowerCase().replace(/[^a-z0-9]+/g, "");
const byId = (a: string, b: string): number => (a < b ? -1 : a > b ? 1 : 0);

/**
 * The oracle block of an opponent's true team. `roster` is the preview's own public species labels, in preview order (the
 * slot's name and count; no hidden field comes from it); every item, ability, nature and move field comes from `team` at
 * source `sheet`, `brought_ppm` is unknown. `source_hash` is the hash the worker states (the block's source names the run's source).
 */
export function oracleSheetOf(team: readonly Readonly<PokemonSet>[], roster: readonly { readonly base_species: string }[], source_hash: string): OracleSheet {
  if (team.length !== roster.length) throw new OracleSheetError("the oracle team and the preview list a different number of Pokemon");
  const slots = team.map((mon, i): OpponentSheet["slots"][number] => {
    const species = (roster[i] as { base_species: string }).base_species;
    if (species === "" || !toId(mon.species).startsWith(species)) throw new OracleSheetError("an oracle team Pokemon is not the preview's slot");
    const moves = [...new Set(mon.moves.map(toId))].sort(byId);
    if (moves.length !== mon.moves.length || moves.length < 1 || moves.length > 4) throw new OracleSheetError("an oracle team Pokemon holds one to four distinct moves");
    if (mon.nature === "") throw new OracleSheetError("an oracle team Pokemon has no nature");
    return {
      species,
      brought_ppm: 0,
      brought_source: "unknown",
      item: { source: "sheet", entries: [{ id: mon.item === "" ? null : toId(mon.item), ppm: FULL }], other_ppm: 0 },
      ability: { source: "sheet", entries: [{ id: toId(mon.ability), ppm: FULL }], other_ppm: 0 },
      nature: { source: "sheet", entries: [{ id: toId(mon.nature), ppm: FULL }], other_ppm: 0 },
      moves: { source: "sheet", entries: moves.map((id) => ({ id, inclusion_ppm: FULL })), slots_known: moves.length },
    };
  });
  const block: OpponentSheet = { source: { kind: "oracle-diagnostic", hash: source_hash }, slots: slots as OpponentSheet["slots"] };
  return { notice: ORACLE_NOTICE, block } as unknown as OracleSheet;
}

/**
 * The seat's sheet of a diagnostic game: its builder ignores the game's channel and gives the oracle block of the opponent's
 * true team (the plan's) at every request. The only place an oracle block becomes a plain block, and it is handed to the one
 * seat of the one diagnostic game the progress evaluation plays.
 */
export function oracleSeatSheet(opponent_team: readonly Readonly<PokemonSet>[], source_hash: string): { readonly sheet: ActorSheet; readonly builder: SheetBuilder } {
  let requests = 0;
  const builder: SheetBuilder = {
    build(input: SheetInput): OpponentSheet {
      requests += 1;
      // The roster is the preview's public labels; the hidden fields are the plan's team's.
      return oracleSheetOf(opponent_team, input.state.opponent.roster, source_hash).block;
    },
    counts: () => ({ requests, refused: 0, refusals: [] }),
  };
  return { sheet: { builder }, builder };
}
