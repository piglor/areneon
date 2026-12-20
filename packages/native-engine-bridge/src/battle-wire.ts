// The wire form of the native battle server (`python/battle_server.py`, ADR-031 N2): what a start or a step sends and what
// comes back. The server holds no Areneon rule; this module only reads its answers, closed and fail-closed (an unknown shape is
// a `NativeBattleError`, never a guess).
import type { Action, Draw } from "@areneon/differential/battle";

export class NativeBattleError extends Error {
  override name = "NativeBattleError";
}

export type Mode = "natural" | "forced";
export type Judge = "all" | "pending" | "none";

export interface WireStart {
  battle_id: string;
  seed: string;
  teams: { p1: string; p2: string };
  draws: Draw[];
  mode: Mode;
  judge: Judge;
}

export interface WireStep {
  handle: string;
  actions: Action[];
  draws: Draw[];
}

/** One candidate of a seat's current request with the engine's verdict on it (`legal`: a copy of the battle took it). */
export interface WireCandidate {
  choice: string;
  pending: boolean;
  legal: boolean;
}

/** What one call gave, as the server writes it. `request_hash` is the identity of each seat's current request. */
export interface WireOutput {
  channels: { p1: string[]; p2: string[] };
  draws: Draw[];
  ended: boolean;
  winner: "p1" | "p2" | null;
  turns: number;
  candidates: { p1?: WireCandidate[] | null | undefined; p2?: WireCandidate[] | null | undefined };
  request_hash: { p1?: string | null | undefined; p2?: string | null | undefined };
}

export type WireItem = { ok: true; handle?: string; output: WireOutput } | { ok: false; error: string; refusal?: string };

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
const strings = (v: unknown): v is string[] => Array.isArray(v) && v.every((x) => typeof x === "string");

function readDraws(v: unknown): Draw[] {
  if (!Array.isArray(v)) throw new NativeBattleError("the server's draws are a list");
  return v.map((d) => {
    if (!isObject(d) || typeof d.method !== "string" || !strings(d.args) || !strings(d.result)) throw new NativeBattleError("a draw of the server is {method, args, result}");
    return { method: d.method, args: d.args, result: d.result };
  });
}

function readCandidates(v: unknown): WireCandidate[] | null | undefined {
  if (v === undefined || v === null) return v;
  if (!Array.isArray(v)) throw new NativeBattleError("the server's candidates are a list");
  return v.map((c) => {
    if (!isObject(c) || typeof c.choice !== "string" || typeof c.pending !== "boolean" || typeof c.legal !== "boolean") throw new NativeBattleError("a candidate of the server is {choice, pending, legal}");
    return { choice: c.choice, pending: c.pending, legal: c.legal };
  });
}

function readOutput(v: unknown): WireOutput {
  if (!isObject(v) || !isObject(v.channels) || !strings(v.channels.p1) || !strings(v.channels.p2)) throw new NativeBattleError("the server's output has two channels");
  if (typeof v.ended !== "boolean" || !Number.isSafeInteger(v.turns) || (v.winner !== null && v.winner !== "p1" && v.winner !== "p2")) throw new NativeBattleError("the server's output has an outcome");
  const candidates = isObject(v.candidates) ? v.candidates : {};
  const hashes = isObject(v.request_hash) ? v.request_hash : {};
  const hash = (x: unknown): string | null | undefined => {
    if (x === undefined || x === null) return x;
    if (typeof x !== "string") throw new NativeBattleError("a request hash of the server is a string");
    return x;
  };
  return {
    channels: { p1: v.channels.p1, p2: v.channels.p2 },
    draws: readDraws(v.draws),
    ended: v.ended,
    winner: v.winner as "p1" | "p2" | null,
    turns: v.turns as number,
    candidates: { p1: readCandidates(candidates.p1), p2: readCandidates(candidates.p2) },
    request_hash: { p1: hash(hashes.p1), p2: hash(hashes.p2) },
  };
}

/** The items of a response, in request order. */
export function readItems(frame: unknown, count: number): WireItem[] {
  if (!isObject(frame) || !Array.isArray(frame.items) || frame.items.length !== count) throw new NativeBattleError("the server answered another number of items than it was sent");
  return frame.items.map((item): WireItem => {
    if (!isObject(item) || typeof item.ok !== "boolean") throw new NativeBattleError("a response item says whether it is ok");
    if (!item.ok) return { ok: false, error: typeof item.error === "string" ? item.error : "unknown", ...(typeof item.refusal === "string" ? { refusal: item.refusal } : {}) };
    if (item.handle !== undefined && typeof item.handle !== "string") throw new NativeBattleError("a handle is a string");
    return { ok: true, ...(item.handle === undefined ? {} : { handle: item.handle }), output: readOutput(item.output) };
  });
}
