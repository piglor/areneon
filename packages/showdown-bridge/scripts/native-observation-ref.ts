// The TypeScript reference driver of the native observation bit-equality harness (ADR-033 sections 3, 5, 6 and 8).
//
// Reads one job as a JSON line on stdin and writes JSON Lines records on stdout (the contract of
// crates/areneon-observe/src/harness.rs):
//   {"index": <line index>, "value": <the view at that point>}
//   {"index": <line index>, "refusal": {"class": "...", "message": "...", "line": <line index or null>}}
// Job: {"view", "root", "corpus", "file", "seat"}. Views answered here: `public` (the interpreter's frame and flags at
// each request line), `world-facts` and `history-facts` (the facts before each request line), `assumed-sets`
// (`buildAssumedSet` for each opposing active at each request) and `rows` (the feature builders `probe-damage/1` and
// `/2` at each move request). A stream ends at its first refusal, as a reader stops. This file decides nothing.
import { withoutTurnChoice } from "../src/waiting-switches.ts";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { interpretChannel, INTERPRETER_PATH, HistoryFactsError, HistoryFactsReader, ownChannel, ownHistoryChannel, WorldFactsError, WorldFactsReader, type PublicDex, type PublicMon, type PublicRun, type PublicState } from "@areneon/public-state";
import { goldenHistoryFactsData } from "../src/history-facts-data.ts";
import { goldenWorldFactsData } from "../src/world-facts-data.ts";

export interface Job {
  view: string;
  root: string;
  corpus: string;
  file: string;
  seat: string;
}

export type Record = { index: number; value: unknown } | { index: number; refusal: { class: string; message: string; line: number | null } };

const REQUEST = "|request|";

export const record = (index: number, value: unknown): Record => ({ index, value });

export const refusal = (index: number, error: unknown, line: number | null): Record => ({
  index,
  refusal: { class: error instanceof Error ? error.name : "Error", message: error instanceof Error ? error.message : String(error), line },
});

interface Battle {
  lines: string[];
  team: unknown[];
}

export function readBattle(job: Job): Battle {
  const document = JSON.parse(readFileSync(join(job.root, job.file), "utf8")) as { channels: Record_<{ lines: string[] }>; teams: Record_<unknown[]> };
  const channel = document.channels[job.seat];
  const team = document.teams[job.seat];
  if (channel === undefined || team === undefined) throw new Error(`no channel or team for seat ${job.seat}`);
  return { lines: channel.lines, team };
}
type Record_<T> = { [key: string]: T | undefined };

/** The raw interpreter (`interpreter.cjs`), which adds nothing to a dex: the committed volatile-copy table is the wrapper's. */
const rawInterpreter = (): { interpretChannel(player: string, lines: readonly string[], dex?: PublicDex, omniscient?: boolean): PublicRun } => createRequire(import.meta.url)(INTERPRETER_PATH);

/** The own property names of `Object.prototype`: the reference's plain objects would find them (the Rust side is given this list). */
export const OBJECT_PROTOTYPE_NAMES: readonly string[] = Object.getOwnPropertyNames(Object.prototype).sort();
const PROTOTYPE_NAMES = new Set(OBJECT_PROTOTYPE_NAMES);

/** The messages of the refusals the native reader and this gate agree on (the Rust driver has the same strings). */
export const PUBLIC_REFUSALS = {
  prototype: "public: a name of Object.prototype is outside the supported subset",
  swap: "public: a swap position of 65536 or more is outside the supported subset",
  body: "public: request JSON outside the supported subset",
  shape: "public: request shape the reference cannot take",
} as const;

/** A request body the two JSON readers (`JSON.parse` and `serde_json`) could take differently: a surrogate escape, nesting over 128, an integer literal of more than 15 digits, a fraction or an exponent. */
function bodyOutsideSubset(body: string): boolean {
  if (/\\u[dD][89a-fA-F][0-9a-fA-F]{2}/.test(body)) return true;
  let inString = false;
  let escaped = false;
  let depth = 0;
  let run = 0;
  for (const ch of body) {
    if (inString) {
      if (escaped) escaped = false;
      else if (ch === "\\") escaped = true;
      else if (ch === '"') inString = false;
      continue;
    }
    if (ch === '"') inString = true;
    else if (ch === "[" || ch === "{") {
      depth += 1;
      if (depth > 128) return true;
    } else if (ch === "]" || ch === "}") depth = Math.max(0, depth - 1);
    if (ch === "." || ((ch === "e" || ch === "E") && run > 0)) return true;
    if (ch >= "0" && ch <= "9") {
      run += 1;
      if (run > 15) return true;
    } else run = 0;
  }
  return false;
}

const truthy = (value: unknown): boolean => !(value === undefined || value === null || value === false || value === 0 || value === "" || Number.isNaN(value));
const isObject = (value: unknown): value is { [key: string]: unknown } => typeof value === "object" && value !== null && !Array.isArray(value);
/** The list at `key`: `[]` when falsy, null for any other non-list (the Rust driver refuses it). */
const listAt = (parent: { [key: string]: unknown }, key: string): unknown[] | null => {
  const value = parent[key];
  if (Array.isArray(value)) return value;
  return truthy(value) ? null : [];
};
/** A truthy value must be a string. */
const textOrFalsy = (value: unknown): boolean => typeof value === "string" || !truthy(value);

/**
 * Whether the Rust driver refuses a request body's shape: the shapes the reference crashes on or cannot hand to the native
 * reader (an entry that is not an object, a stat that is not an integer, a text field of another type, ...). It follows the
 * checks of the Rust `with_request` in the same order, after the cases the reader flags itself (not JSON, no side, another
 * player, no phase).
 */
export function requestShapeRefused(seat: string, body: string): boolean {
  let value: unknown;
  try {
    value = JSON.parse(body);
  } catch {
    return false;
  }
  if (!isObject(value)) return false;
  const side = value.side;
  if (typeof side !== "object" || side === null || (side as { id?: unknown }).id !== seat) return false;
  if (!(truthy(value.wait) || truthy(value.teamPreview) || "forceSwitch" in value || "active" in value)) return false;
  const pokemon = listAt(side as { [key: string]: unknown }, "pokemon");
  if (pokemon === null) return true;
  for (const entry of pokemon) {
    if (!isObject(entry)) return true;
    const stats = entry.stats;
    if (isObject(stats)) {
      if (!Object.values(stats).every((n) => typeof n === "number" && Number.isInteger(n))) return true;
    } else if (truthy(stats)) return true;
    const moves = listAt(entry, "moves");
    if (moves === null || !moves.every((m) => typeof m === "string")) return true;
    if ("ident" in entry && typeof entry.ident !== "string") return true;
    if (typeof entry.details !== "string" || typeof entry.condition !== "string") return true;
    if (!textOrFalsy(entry.item) || !textOrFalsy(entry.ability) || !textOrFalsy(entry.baseAbility)) return true;
  }
  const actives = listAt(value, "active");
  if (actives === null) return true;
  for (const active of actives) {
    if (!isObject(active)) return true;
    const moves = listAt(active, "moves");
    if (moves === null) return true;
    for (const move of moves) {
      if (!isObject(move)) return true;
      if (typeof move.pp === "number" && !Number.isInteger(move.pp)) return true;
      if ("id" in move && typeof move.id !== "string") return true;
    }
  }
  return false;
}

/** Why a line is refused before the reader sees it (the order the Rust driver checks in), or null. */
export function refusedBeforeReading(line: string): string | null {
  for (const token of line.split(/[^A-Za-z0-9_]+/)) {
    if (token !== "" && (PROTOTYPE_NAMES.has(token) || PROTOTYPE_NAMES.has(token.toLowerCase()))) return PUBLIC_REFUSALS.prototype;
  }
  const fields = line.split("|");
  if (fields[1] === "swap" && /^[0-9]+$/.test(fields[3] ?? "") && BigInt(fields[3] as string) >= 65536n) return PUBLIC_REFUSALS.swap;
  if (line.startsWith(REQUEST) && bodyOutsideSubset(line.slice(REQUEST.length))) return PUBLIC_REFUSALS.body;
  return null;
}

/** The shape refusal of a request line, which depends on the seat (the request's `side.id` must be it). */
function shapeRefusal(seat: string, line: string): string | null {
  return line.startsWith(REQUEST) && requestShapeRefused(seat, line.slice(REQUEST.length)) ? PUBLIC_REFUSALS.shape : null;
}

const unsupported = (index: number, message: string): Record => ({ index, refusal: { class: "Unsupported", message, line: index } });

/**
 * The public view: the interpreter's whole frame and its flags at each `|request|` line (after the line) and at the end.
 * A line the native reader refuses up front (`refusedBeforeReading`) never reaches the reference, and a line the reference
 * crashes on (a request shape the Rust driver refuses) is found by the first prefix that throws: either ends the stream with
 * an `Unsupported` refusal at that line, after the records before it, as the Rust driver does.
 * `options` (hand-written cases only): a `dex` over the committed one, `raw` for the interpreter without the wrapper, and
 * `everyLine` for a record after each line (the captions and flags of the lines the harness's record points do not reach).
 */
export function* publicRecords(seat: string, lines: readonly string[], options: { dex?: PublicDex; raw?: boolean; everyLine?: boolean } = {}): Generator<Record> {
  const interpret = (upTo: readonly string[]): PublicRun => (options.raw === true ? rawInterpreter().interpretChannel(seat, upTo, options.dex, false) : interpretChannel(seat, upTo, options.dex));
  let cut = lines.length;
  let message: string | null = null;
  for (const [index, line] of lines.entries()) {
    const why = refusedBeforeReading(line) ?? shapeRefusal(seat, line);
    if (why !== null) {
      cut = index;
      message = why;
      break;
    }
  }
  let run: PublicRun;
  try {
    run = interpret(lines.slice(0, cut));
  } catch {
    // The reference throws on a line it cannot take: the first prefix that throws ends at that line.
    let low = 0;
    let high = cut;
    while (low + 1 < high) {
      const mid = (low + high) >> 1;
      try {
        interpret(lines.slice(0, mid));
        low = mid;
      } catch {
        high = mid;
      }
    }
    cut = high - 1;
    message = PUBLIC_REFUSALS.shape;
    run = interpret(lines.slice(0, cut));
  }
  const at = (frame: number, upTo: number): Record => record(upTo, { frame: run.frames[frame], flags: run.flags.filter((f) => f.index < frame) });
  for (let index = 0; index < cut; index += 1) if (options.everyLine === true || (lines[index] as string).startsWith(REQUEST)) yield at(index + 1, index);
  yield message === null ? at(lines.length, lines.length) : unsupported(cut, message);
}

/** The world facts before each request line, up to the first refusal. */
export function* worldRecords(seat: string, lines: readonly string[]): Generator<Record> {
  let reader: WorldFactsReader;
  try {
    reader = new WorldFactsReader(ownChannel(seat, lines).player, goldenWorldFactsData());
  } catch (error) {
    yield refusal(error instanceof WorldFactsError && error.line !== null ? error.line : 0, error, error instanceof WorldFactsError ? error.line : null);
    return;
  }
  for (const [index, line] of lines.entries()) {
    if (line.startsWith(REQUEST)) {
      try {
        yield record(index, reader.facts());
      } catch (error) {
        yield refusal(index, error, error instanceof WorldFactsError ? error.line : null);
        return;
      }
    }
    reader.feed(line);
  }
}

/** The history facts before each request line, up to the first refusal. */
export function* historyRecords(seat: string, lines: readonly string[]): Generator<Record> {
  let reader: HistoryFactsReader;
  try {
    reader = new HistoryFactsReader(ownHistoryChannel(seat, lines).player, goldenHistoryFactsData());
  } catch (error) {
    yield refusal(error instanceof HistoryFactsError && error.line !== null ? error.line : 0, error, error instanceof HistoryFactsError ? error.line : null);
    return;
  }
  for (const [index, line] of lines.entries()) {
    if (line.startsWith(REQUEST)) {
      try {
        yield record(index, reader.facts());
      } catch (error) {
        yield refusal(index, error, error instanceof HistoryFactsError ? error.line : null);
        return;
      }
    }
    reader.feed(line);
  }
}

export interface Setup {
  assume(mon: PublicMon): unknown;
  rows(seat: string, lines: string[], team: unknown[]): unknown;
}

/** The assumed sets of the opposing actives at each request, from the interpreter's state at the request. */
export function* assumedRecords(seat: string, lines: readonly string[], setup: Setup): Generator<Record> {
  const run = interpretChannel(seat, lines);
  for (const [index, line] of lines.entries()) {
    if (!line.startsWith(REQUEST)) continue;
    const state = (run.frames[index + 1] as { state: PublicState }).state;
    const actives = state.opponent.roster.filter((mon) => mon.active_slot !== null);
    yield record(index, actives.map((mon) => ({ slot: mon.active_slot, name: mon.name, assumed: setup.assume(mon) })));
  }
}

/** The feature rows at each request that asks for a move, up to the first refusal. */
export function* rowRecords(seat: string, lines: string[], team: unknown[], setup: Setup): Generator<Record> {
  for (const [index, line] of lines.entries()) {
    if (!line.startsWith(REQUEST)) continue;
    try {
      const rows = setup.rows(seat, lines.slice(0, index + 1), team);
      if (rows !== null) yield record(index, rows);
    } catch (error) {
      yield refusal(index, error, null);
      return;
    }
  }
}

async function engineSetup(): Promise<Setup> {
  const [{ loadEngine }, { goldenTeamVocabulary, GOLDEN_FORMAT }, { loadDamageAwareConfig }, { loadMechanicsConfig }, { loadRulesSnapshot }, features, { buildAssumedSet, AssumedSetError }, { playerChannel }, { enumerateCandidates }, { decodeRequest }, { sheetRegimeOf }] = await Promise.all([
    import("../src/engine.ts"),
    import("../src/golden.ts"),
    import("../src/damage-aware-config.ts"),
    import("../src/mechanics-config.ts"),
    import("../src/rules-load.ts"),
    import("../src/feature-build.ts"),
    import("../src/damage-aware-assumed-set.ts"),
    import("../src/player-channel.ts"),
    import("../src/choices.ts"),
    import("../src/request.ts"),
    import("../src/team-sheet-binding.ts"),
  ]);
  const { createFeatureMemo } = await import("../src/candidate-features.ts");
  const engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
  const vocabulary = goldenTeamVocabulary();
  const config = loadDamageAwareConfig("v1", vocabulary);
  const mechanics = loadMechanicsConfig(GOLDEN_FORMAT);
  const snapshot = loadRulesSnapshot(engine.commit);
  const configs = { vocabulary, config, mechanics, snapshot, data_class: "synthetic" as const };
  const memo = createFeatureMemo();
  return {
    assume(mon) {
      try {
        return buildAssumedSet({ engine, vocabulary, config }, mon);
      } catch (error) {
        if (error instanceof AssumedSetError) return { refusal: { class: error.name, message: error.message } };
        throw error;
      }
    },
    rows(seat, lines, team) {
      const last = lines[lines.length - 1] as string;
      const decoded = decodeRequest(last.slice(REQUEST.length));
      if (decoded.phase !== "move") return null;
      const candidates = enumerateCandidates(withoutTurnChoice(decoded)).candidates.map(({ choice, pending }) => ({ choice, pending }));
      const channel = playerChannel({ schema_version: 1, data_class: "synthetic", player: seat, lines }, sheetRegimeOf(engine.commit, GOLDEN_FORMAT));
      const out: { [set: string]: unknown } = {};
      for (const set of ["probe-damage/1", "probe-damage/2"] as const) out[set] = features.buildFeatures(engine, configs, channel, team as never, candidates, memo, set);
      return out;
    },
  };
}

export async function answer(job: Job): Promise<Record[]> {
  const { lines, team } = readBattle(job);
  switch (job.view) {
    case "public":
      return [...publicRecords(job.seat, lines)];
    case "world-facts":
      return [...worldRecords(job.seat, lines)];
    case "history-facts":
      return [...historyRecords(job.seat, lines)];
    case "assumed-sets":
      return [...assumedRecords(job.seat, lines, await engineSetup())];
    case "rows":
      return [...rowRecords(job.seat, lines, team, await engineSetup())];
    default:
      throw new Error(`the TypeScript reference does not answer ${job.view}`);
  }
}

export function jcsLine(value: unknown): string {
  return JSON.stringify(value);
}

/**
 * Answer every job line in one process (`--serve`): a sweep has thousands of jobs. A job's records are followed by
 * `{"done":true}`; a job this reference cannot answer gives one `{"error":...}` line instead, and the next job goes on.
 */
export async function serve(lines: AsyncIterable<string>, write: (text: string) => void): Promise<void> {
  for await (const line of lines) {
    if (line.trim() === "") continue;
    try {
      const records = await answer(JSON.parse(line) as Job);
      write(`${records.map((r) => `${jcsLine(r)}\n`).join("")}{"done":true}\n`);
    } catch (error) {
      write(`${JSON.stringify({ error: error instanceof Error ? error.message : String(error) })}\n`);
    }
  }
}

if (import.meta.url === `file://${process.argv[1]}` && process.argv.includes("--serve")) {
  await serve(createInterface({ input: process.stdin }), (text) => void process.stdout.write(text));
} else if (import.meta.url === `file://${process.argv[1]}`) {
  const text = readFileSync(0, "utf8");
  answer(JSON.parse(text.split("\n")[0] as string) as Job).then(
    (records) => {
      for (const r of records) process.stdout.write(`${jcsLine(r)}\n`);
    },
    (error: unknown) => {
      process.stderr.write(`native-observation-ref: ${error instanceof Error ? error.message : String(error)}\n`);
      process.exit(2);
    },
  );
}
