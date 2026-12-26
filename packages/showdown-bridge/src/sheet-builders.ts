// The two opponent_sheet builders that need no belief (ADR-027 section 2, section 5, #1151).
//
//  - `sheetFromChannel(channel, record)` is the only constructor of an `engine-sheet/1` block (the open regime): the
//    opponent's engine-sent `|showteam|` sheet, read by the shared reader from the player's OWN channel, becomes the
//    block with every item, ability, nature and move field at source `sheet`. `brought_ppm` is unknown until the
//    belief fills it (slice 6). It refuses a closed-format record and a channel without both sheets.
//  - `revealedOnlySheet(opponent)` is the closed regime's `revealed-only/1` block: what the battle has shown at
//    probability 1 (source `revealed`), everything else unknown. There is no predicted field and no brought share.
//
//  - `sheetWithBrought(block, belief, features_hash)` is the open regime's block with the belief as the source of
//    `brought_ppm` (ADR-027 section 3): every item, ability, nature and move field stays the sheet's, the share brought
//    comes from the belief given the sheet as hard evidence, and the block's source hash names the belief.
//
// Both are pure functions of the reader's state (the player's own view): no team, omniscient log, hidden verdict,
// battle record or seed has a parameter (a type test), and the module imports no engine, runner or Node module but
// the SHA-256 for the block's source hash. The shape and reader rules are `opponent-sheet.ts`'s.

import { createHash } from "node:crypto";
import { HELD_FACTS_FORMAT, interpretChannel, type PublicFlag, type PublicSide } from "@areneon/public-state";
import type { OpponentSheet } from "@areneon/schema/types/v1/opponent-sheet.ts";
import { jcs } from "./canonical-json.ts";
import type { PlayerChannel } from "./observation.ts";
import { teamSheetsOf } from "./rules.ts";

/** The block's source ids (`source.hash` is the SHA-256 of the JCS of `{feature_set, sheet_builders_format}`). */
export const ENGINE_SHEET_FEATURE_SET = "engine-sheet/1";
export const REVEALED_ONLY_FEATURE_SET = "revealed-only/1";
/** Bump when either builder computes a value differently for the same input. */
export const SHEET_BUILDERS_FORMAT = "sheet-builders/1";

const FULL = 1_000_000;
const MAX_MOVES = 4;

/**
 * Bump when the revealed-only builder alone computes a value differently for the same input. It names only the revealed-only
 * block's source hash, so the engine-sheet hash (which the native loop and the worker state as a literal) stays as it was.
 * `revealed-only-builder/2`: an evolved Mega's own ability is not stated as the set's. `/3`: it reads the held facts (`setFactsSide`), so
 * Struggle, a copied move and an item or ability from elsewhere are not stated as the set's, and an own one is once it is gone too. `/4`: the held facts after a Fling that failed (`held-facts/2`).
 */
export const REVEALED_ONLY_FORMAT = "revealed-only-builder/4";

const hashOf = (feature_set: string, extra: Record<string, string> = {}): string => createHash("sha256").update(jcs({ feature_set, sheet_builders_format: SHEET_BUILDERS_FORMAT, ...extra })).digest("hex");
export const ENGINE_SHEET_HASH = hashOf(ENGINE_SHEET_FEATURE_SET);
export const REVEALED_ONLY_HASH = hashOf(REVEALED_ONLY_FEATURE_SET, { revealed_only_format: REVEALED_ONLY_FORMAT });

/** A channel or record this builder cannot give a block for; the message names a rule and quotes no value. */
export class SheetBuildError extends Error {
  override name = "SheetBuildError";
}

type Slot = OpponentSheet["slots"][number];
const unknownField = { source: "unknown" as const, entries: [], other_ppm: 0 };
const byId = (a: string, b: string): number => (a < b ? -1 : a > b ? 1 : 0);

/**
 * The `engine-sheet/1` block of the reader's opponent half: the engine-sent sheet, every field at source `sheet`, `brought_ppm`
 * unknown. `flags` are the reader's flags of the channel; a flagged channel has no block (fail closed, as the belief refuses it).
 */
export function engineSheetOf(opponent: Pick<PublicSide, "roster" | "sheet">, flags: readonly PublicFlag[]): OpponentSheet {
  if (flags.length > 0) throw new SheetBuildError("the reader flagged a line of the channel");
  const { roster, sheet } = opponent;
  if (sheet === undefined) throw new SheetBuildError("the channel holds no opponent team sheet");
  // The reader flags a sheet that is not the team preview's (a different count included), which is refused above.
  if (roster.length !== sheet.length) throw new SheetBuildError("the opponent sheet does not list one Pokemon per preview slot");
  const slots = sheet.map((mon, i): Slot => {
    const base = roster[i]?.base_species;
    if (base === undefined || base === "") throw new SheetBuildError("a sheet Pokemon has no preview entry");
    if (mon.nature === null) throw new SheetBuildError("a sheet Pokemon has no nature");
    const moves = [...new Set(mon.moves)].sort(byId);
    if (moves.length !== mon.moves.length || moves.length < 1 || moves.length > MAX_MOVES) throw new SheetBuildError("a sheet Pokemon holds one to four distinct moves");
    return {
      species: base,
      brought_ppm: 0,
      brought_source: "unknown",
      item: { source: "sheet", entries: [{ id: mon.item, ppm: FULL }], other_ppm: 0 },
      ability: { source: "sheet", entries: [{ id: mon.ability, ppm: FULL }], other_ppm: 0 },
      nature: { source: "sheet", entries: [{ id: mon.nature, ppm: FULL }], other_ppm: 0 },
      moves: { source: "sheet", entries: moves.map((id) => ({ id, inclusion_ppm: FULL })), slots_known: moves.length },
    };
  });
  return { source: { kind: "engine-sheet", hash: ENGINE_SHEET_HASH }, slots: slots as OpponentSheet["slots"] };
}

/**
 * The `engine-sheet/1` block at the request a player's own channel ends in. `record` is the format's rules record
 * (only `team_sheets` is read): the open regime alone has an engine sheet.
 */
export function sheetFromChannel(channel: PlayerChannel, record: { readonly team_sheets?: "closed" | "open" }): OpponentSheet {
  // The regime comes from the format's rules record, never from the channel: a channel cannot say which format it is.
  if (teamSheetsOf(record) !== "open") throw new SheetBuildError("an engine sheet exists in an open-sheet format only");
  const run = interpretChannel(channel.player, channel.lines);
  const frame = run.frames[run.frames.length - 1];
  if (frame === undefined || frame.kind !== "request") throw new SheetBuildError("the channel does not end in a request");
  return engineSheetOf(frame.state.opponent, run.flags);
}

/**
 * The source hash of an open-regime block whose `brought_ppm` comes from the belief: the SHA-256 of the JCS of the feature
 * set, the builders format and the belief's feature set hash (which names its identity, `k` values and rounding). The Python
 * worker derives the same value from the source it states, so a run names one belief source and both regimes follow from it.
 */
export function engineSheetHashOf(belief_features_hash: string): string {
  if (!/^[0-9a-f]{64}$/.test(belief_features_hash)) throw new RangeError("the belief feature set hash is a SHA-256 in lower-case hexadecimal");
  return createHash("sha256").update(jcs({ belief_features_hash, feature_set: ENGINE_SHEET_FEATURE_SET, sheet_builders_format: SHEET_BUILDERS_FORMAT })).digest("hex");
}

/**
 * The open regime's block with the belief's share brought (ADR-027 section 3): `block` is the `engine-sheet/1` block of the
 * request and `belief` the belief's block of the same request (computed with the sheet as hard evidence, so it agrees with the
 * sheet on every field the sheet fixes). Only `brought_ppm` is taken from it; a settled share (source `revealed`) is stated as
 * `predicted` at 1000000 ppm because an engine-sheet block never has a brought share of source `revealed`; a refused belief
 * leaves every share `unknown`. The source names the belief (`engineSheetHashOf`) in either case, so a run's blocks have one source.
 */
export function sheetWithBrought(block: OpponentSheet, belief: OpponentSheet, belief_features_hash: string): OpponentSheet {
  const hash = engineSheetHashOf(belief_features_hash);
  const refused = belief.source.refusal !== undefined;
  if (!refused && (belief.slots.length !== block.slots.length || belief.slots.some((slot, i) => slot.species !== block.slots[i]?.species))) {
    throw new SheetBuildError("the belief block lists other preview slots than the sheet");
  }
  const slots = block.slots.map((slot, i): Slot => {
    const found = refused ? undefined : belief.slots[i];
    if (found === undefined || found.brought_source === "unknown") return { ...slot, brought_ppm: 0, brought_source: "unknown" };
    return { ...slot, brought_ppm: found.brought_ppm, brought_source: "predicted" };
  });
  return { source: { kind: "engine-sheet", hash }, slots: slots as OpponentSheet["slots"] };
}

/** Whether a block is of the source a worker stated (the belief feature set hash): an open-regime block carries the derived hash. */
export const sheetSourceFits = (block: Pick<OpponentSheet, "source">, stated_hash: string): boolean => block.source.hash === (block.source.kind === "engine-sheet" ? engineSheetHashOf(stated_hash) : stated_hash);

/**
 * The `revealed-only/1` block of the reader's opponent half with what is known of the sets (`setFactsSide`), the same evidence the
 * belief reads: revealed facts at 1,000,000 ppm, all else unknown. `before_mega` is
 * the ability, by roster index, that a Pokemon showed as its own before it Mega Evolved (the state alone cannot tell it from the
 * Mega forme's); without it an evolved Mega's ability is unknown.
 */
export function revealedOnlySheet(opponent: Pick<PublicSide, "roster" | "set_facts">, flags: readonly PublicFlag[] = [], before_mega: ReadonlyMap<number, string> = new Map()): OpponentSheet {
  // Fail closed, as the belief does (`reader_flagged`): a line the reader could not take, or an Illusion twin it could not
  // reconcile, leaves a state that is not the facts. Slots are then exactly the non-phantom roster.
  if (flags.length > 0 || opponent.roster.some((mon) => mon.phantom === true)) throw new SheetBuildError("reader_flagged");
  if (opponent.set_facts !== HELD_FACTS_FORMAT && opponent.roster.some((mon) => mon.brought === true)) throw new TypeError("the opponent's half does not say what the sets hold (setFactsSide)");
  const slots = opponent.roster.map((mon, index): Slot => {
    const item = mon.item ?? (mon.mega ? mon.mega_stone : null);
    // An evolved Mega's ability is the Mega forme's, not its set's: it counts only as the set's when it was shown before the evolution.
    const ability = mon.mega ? (before_mega.get(index) ?? null) : mon.ability;
    const moves = [...new Set(mon.moves_revealed)].sort(byId);
    return {
      species: mon.base_species,
      brought_ppm: 0,
      brought_source: "unknown",
      item: item === null ? { ...unknownField } : { source: "revealed", entries: [{ id: item, ppm: FULL }], other_ppm: 0 },
      ability: ability === null ? { ...unknownField } : { source: "revealed", entries: [{ id: ability, ppm: FULL }], other_ppm: 0 },
      nature: { ...unknownField },
      // The contract's revealed move field is a complete one (all four known); a partial list is left unknown,
      // since revealed-only has no predicted source. The revealed moves stay in the observation's log.
      moves:
        moves.length === MAX_MOVES
          ? { source: "revealed", entries: moves.map((id) => ({ id, inclusion_ppm: FULL })), slots_known: MAX_MOVES }
          : { source: "unknown", entries: [], slots_known: 0 },
    };
  });
  return { source: { kind: "revealed-only", hash: REVEALED_ONLY_HASH }, slots: slots as OpponentSheet["slots"] };
}
