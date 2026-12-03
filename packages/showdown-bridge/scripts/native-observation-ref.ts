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
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";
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

/**
 * The public view: the interpreter's whole frame and its flags at each `|request|` line (after the line) and at the end.
 * `options` (hand-written cases only): a `dex` over the committed one, `raw` for the interpreter without the wrapper, and
 * `everyLine` for a record after each line (the captions and flags of the lines the harness's record points do not reach).
 */
export function* publicRecords(seat: string, lines: readonly string[], options: { dex?: PublicDex; raw?: boolean; everyLine?: boolean } = {}): Generator<Record> {
  const run = options.raw === true ? rawInterpreter().interpretChannel(seat, lines, options.dex, false) : interpretChannel(seat, lines, options.dex);
  const at = (frame: number, upTo: number): Record => record(upTo, { frame: run.frames[frame], flags: run.flags.filter((f) => f.index < frame) });
  for (const [index, line] of lines.entries()) if (options.everyLine === true || line.startsWith(REQUEST)) yield at(index + 1, index);
  yield at(lines.length, lines.length);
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
      const candidates = enumerateCandidates(decoded).candidates.map(({ choice, pending }) => ({ choice, pending }));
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

if (import.meta.url === `file://${process.argv[1]}`) {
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
