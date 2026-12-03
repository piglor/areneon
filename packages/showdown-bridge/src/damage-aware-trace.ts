// A recording seam of the damage-aware actor (ADR-032 L4b): what the scorer was given and what every probe answered, per decision.
// It exists so the native port (the native loop crate's `damage_aware` module) can be held to this actor's choices and counts on a
// recorded corpus. It is absent in every real run (an actor built without `trace` calls nothing of it and changes no byte), reads
// nothing the actor does not already hold and never feeds back into a choice.

import type { DamageAwareCounts } from "./damage-aware-actor.ts";

/** One probe answer as the scorer saw it. `limit` is a speed order the probe cannot queue; `refused` aborts the request. */
export type TraceReply = { k: "computed"; answer: unknown } | { k: "unsupported" } | { k: "limit" } | { k: "refused" };

export interface TraceAsk {
  /** `d:o<slot>:<mega>><f<loc>:<move>` (own attacker), `d:f<loc>>o<slot>:<move>` (foe attacker) or `s:o<slot>:<mega>:<move>|f<loc>:<threat>` (speed order). */
  key: string;
  reply: TraceReply;
  /** True when the probe was actually run (not answered from the game's memo). */
  ran: boolean;
}

export interface TraceMove {
  id: string;
  /** The request's target type of the move; null when the request names none (a locked move). */
  target: string | null;
  /** The engine knows the move and it is not a Status move. */
  damaging: boolean;
}

export interface TraceFoe {
  loc: number;
  /** The assumed set's revealed moves, in order, each with whether it is a Status move. */
  revealed: { id: string; status: boolean }[];
}

/** The counts one piece of work added to the view's counters. */
export interface TraceDelta {
  queries: number;
  probe_runs: number;
  unsupported_queries: number;
}

export type TraceFoes = { ok: true; foes: TraceFoe[]; delta: TraceDelta } | { ok: false; fail: "assumed_set" | "probe_refusal" | "reader_gap"; delta: TraceDelta };

/** One answered request. */
export interface TraceDecision {
  request_seq: number;
  phase: string;
  choices: string[];
  pending: string[];
  /** The reader flagged a line fed with this request. */
  flagged: boolean;
  /** The request reached the scorer (a move request, two or more candidates, no flag, no epsilon play). */
  scored: boolean;
  /** Scoring ended at once because the reader does not show an own Pokemon the request lists (a reader fallback). */
  own_gap: boolean;
  /** Own actives' moves, by request slot (scored requests only). */
  active: TraceMove[][] | null;
  /** Set when the foes were first built during scoring (they are built on first use); null when scoring never needed them. */
  foes: TraceFoes | null;
  asks: TraceAsk[];
  choice: string;
  counts: DamageAwareCounts;
}

export interface DamageAwareTrace {
  decision(record: TraceDecision): void;
}
