// A finished game's line of the wave host that is not read by the play process but by the thread that writes the game (`writer-service.ts`): the line as bytes, what the
// thread says of it, and the same line read here for the few games a check looks at again.
//
// The bytes lie in shared memory, so handing them to a thread copies nothing. Whoever reads the line makes the same checks (`recordOf`): a line that is no record, or a
// malformed one, is refused with the words the play process uses.
import type { HeldRecord, NativeGameRecord } from "@areneon/showdown-bridge";
import { parseWaveEvent, WaveHostError } from "./native-wave-host.ts";
import type { RecordWithLists } from "./offered-lists.ts";
import { compareLists, type SeenGame } from "./refused-games.ts";

/** What the play process decides from: the record's own words of its game, without what only its Episodes need. */
export type RecordHead = Omit<HeldRecord, "whole"> & {
  /** What `compareLists` found: null when every forced switch was offered the pinned enumerator's list. */
  lists: Omit<SeenGame, "game"> | null;
};

/** A record a thread has read and holds. */
export interface ReadRecord extends HeldRecord, RecordHead {
  /** The game is not written: its thread is free for another one. */
  drop(): void;
}

/** Reads a record's line elsewhere. It rejects with a `WaveHostError` for a line that is refused, and with any other error when the reader itself is lost. */
export type RecordReader = (line: Uint8Array) => Promise<ReadRecord>;

/** The record of a line. A record that carries its steps is refused: the thread would lose them. */
export function recordOf(line: Uint8Array): RecordWithLists {
  let value: unknown;
  try {
    value = JSON.parse(Buffer.from(line.buffer, line.byteOffset, line.byteLength).toString("utf8"));
  } catch {
    throw new WaveHostError("a wave host line is not JSON");
  }
  const event = parseWaveEvent(value);
  if (event.kind !== "record" || event.steps !== undefined) throw new WaveHostError("a wave host line that is read where its game is written is a record without steps");
  return event.record as RecordWithLists;
}

export function headOf(record: RecordWithLists): RecordHead {
  const { plan_index, seed, attempt, ledger_hash, team_indices, winner, turns, feature_state, decisions } = record;
  return { plan_index, seed, attempt, ledger_hash, team_indices, winner, turns, ...(feature_state === undefined ? {} : { feature_state }), decided: decisions.length, lists: compareLists(record) };
}

export function readRecord(line: Uint8Array, head: RecordHead, drop: () => void): ReadRecord {
  let whole: NativeGameRecord | undefined;
  return { ...head, drop, whole: () => (whole ??= recordOf(line)) };
}
