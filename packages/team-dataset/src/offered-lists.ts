// What a native loop hands over of the lists its engine offered: the list of every forced switch of a finished game, and what is left of a
// game that ended because the engine refused a choice from its own list. Neither is part of an Episode, an observation or a training row.
//
// The two have a file of their own because only the wave host's reader and what looks for faults need them.
import type { NativeGameRecord } from "@areneon/showdown-bridge";

/** The choices a seat was offered at one request, in the order of the engine's list. */
export interface OfferedList {
  player: "p1" | "p2";
  /** 1-based position of the request among the seat's own requests. */
  request_seq: number;
  offered: string[];
}

/** A finished game's record with the list of each forced switch; absent when the game had none, or when the loop does not hand them over. */
export type RecordWithLists = NativeGameRecord & { forced_lists?: OfferedList[] };

/** What is left of a game skipped as `refused_choice`: with its plan entry, enough to play it again up to the refused choice. */
export interface RefusedGame {
  /** The turn the game was in; 0 before the first. */
  turn: number;
  /** The choices the engine took, in the order they were made. */
  choices: NativeGameRecord["choices"];
  /** The refused choice with the list it was on; one of each seat when both were refused at once. */
  refusals: (OfferedList & { choice: string })[];
  forced_lists?: OfferedList[];
}

const isObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
const isText = (value: unknown): value is string => typeof value === "string";
const isSeq = (value: unknown): boolean => Number.isSafeInteger(value) && (value as number) >= 1;
/** An object with the keys `needed` and no other than those and `optional`. */
const closed = (value: unknown, needed: readonly string[], optional: readonly string[] = []): value is Record<string, unknown> =>
  isObject(value) && needed.every((key) => key in value) && Object.keys(value).every((key) => needed.includes(key) || optional.includes(key));
const answerOk = (value: Record<string, unknown>): boolean => (value.player === "p1" || value.player === "p2") && isSeq(value.request_seq);

const LIST = ["player", "request_seq", "offered"] as const;
const offeredOk = (value: Record<string, unknown>): boolean => answerOk(value) && Array.isArray(value.offered) && value.offered.length > 0 && value.offered.every(isText);
const choiceOk = (value: unknown): boolean => closed(value, ["player", "request_seq", "choice"], ["refused"]) && answerOk(value) && isText(value.choice) && (value.refused === undefined || isText(value.refused));

/** Whether `value`, a record's or a refused game's `forced_lists`, is absent or a list with at least one entry. */
export const forcedListsOk = (value: unknown): boolean => value === undefined || (Array.isArray(value) && value.length > 0 && value.every((list) => closed(list, LIST) && offeredOk(list)));

/** Whether `value` is a `RefusedGame`: every refused choice is on its own list, or it was not refused from it. */
export const refusedGameOk = (value: unknown): value is RefusedGame =>
  closed(value, ["turn", "choices", "refusals"], ["forced_lists"]) &&
  Number.isSafeInteger(value.turn) &&
  (value.turn as number) >= 0 &&
  Array.isArray(value.choices) &&
  value.choices.every(choiceOk) &&
  Array.isArray(value.refusals) &&
  value.refusals.length > 0 &&
  value.refusals.every((refusal) => closed(refusal, [...LIST, "choice"]) && offeredOk(refusal) && (refusal.offered as unknown[]).includes(refusal.choice)) &&
  forcedListsOk(value.forced_lists);
