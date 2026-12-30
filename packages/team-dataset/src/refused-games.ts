// Native games that must not go into training as the native engine played them, and the record kept of each.
//
// A native loop hands over the list its engine offered at every forced switch (`offered-lists.ts`). `compareLists` holds each one to the pinned
// enumerator's list for the same request. A list that is longer by nothing but the Pokemon an own waiting switch brings in has the cause
// `candidate_list`: Showdown plays the game instead. A list that differs in another way has the cause `other_list` and ends native play. A choice the
// engine refused from its own list has the cause `refused_choice`: the game is skipped.
//
// The record of such a game is enough to play it again without the run (`scripts/compare-refused-game.ts`). It is on disk before anything is played
// again, so a record that cannot be written stops the attempt. It holds both teams: it is for finding faults, and nothing that a policy, a training row,
// a checkpoint or an Episode is made from may read it. Error messages here state a rule, never a value.
import { createHash } from "node:crypto";
import { closeSync, fsyncSync, mkdirSync, openSync, renameSync, writeSync } from "node:fs";
import { dirname, join } from "node:path";
import { type BattleBackend, type BattleComparison, type BattleTrace, compareBattles } from "@areneon/differential/battle";
import { type Actor, decodeRequestShared, type Engine, enumerateCandidates, jcs, type Json, type ListedRequest, NATIVE_CANDIDATE_RULE, type NativeGameRecord, type PokemonSet, recordBattleTrace, teamHash, withWaitingSwitches } from "@areneon/showdown-bridge";
import type { RecordWithLists, RefusedGame } from "./offered-lists.ts";

/** The directory of a generation that holds the records, one file a game. */
export const REFUSED_GAMES = "refused-games";

export const REFUSED_GAME_CAUSES = ["candidate_list", "refused_choice", "other_list"] as const;
export type RefusedGameCause = (typeof REFUSED_GAME_CAUSES)[number];
type Seat = "p1" | "p2";
const SEATS = ["p1", "p2"] as const;

/** One request at which the native engine's list was wrong, or at which it refused a choice from it. */
export interface ListAt {
  player: Seat;
  /** The turn the game was in; 0 before the first, and when the engine kept no lines to read it from. */
  turn: number;
  request_seq: number;
  /** The list the native engine offered; empty when it handed over none for a forced switch. */
  native: string[];
  /** The refused choice; only for `refused_choice`. */
  choice?: string;
}

/** What the wave host's reader found out about a game, before it is given a place in a run. */
export interface SeenGame {
  game: number;
  cause: RefusedGameCause;
  at: ListAt[];
  choices: NativeGameRecord["choices"];
}

/** The kept record of one game. Closed: a reader refuses a field it does not know. */
export interface RefusedGameRecord {
  schema_version: 1;
  /** `private` in a run on other people's or the owner's teams, whichever teams played this game. */
  data_class: "synthetic" | "private";
  cause: RefusedGameCause;
  run_key: string;
  generation: number;
  attempt: number;
  game: number;
  showdown_commit: string;
  backend_commit: string;
  /** SHA-256 of the program that played; null when the host's command names none. */
  module_sha256: string | null;
  /** The ids of the two networks: SHA-256 of their files. */
  networks: { preview: string; battle: string };
  format_id: string;
  max_turns: number;
  seed: string;
  /** Who sat where: the policy ids. */
  seats: Record<Seat, string>;
  teams: Record<Seat, PokemonSet[]>;
  team_hashes: Record<Seat, string>;
  /** Every choice the engine took, in the order they were made. */
  choices: NativeGameRecord["choices"];
  /** `showdown` is the list for the same request on the pinned Showdown; null when Showdown does not come to it with the same choices. */
  at: (ListAt & { showdown: string[] | null })[];
}

export class RefusedGameError extends Error {
  override name = "RefusedGameError";
}

/** An attempt with games that are Showdown's to play: their lists were wrong, and each has its record, or the host could not build their feature rows. */
export class RerouteError extends Error {
  override name = "RerouteError";
  readonly games: ReadonlySet<number>;
  /** How many games the same attempt skipped. */
  readonly skipped: number;
  /** Those of `games` without feature rows, each with the rule that failed. */
  readonly unfeatured: ReadonlyMap<number, string>;
  constructor(games: ReadonlySet<number>, skipped: number, unfeatured: ReadonlyMap<number, string> = new Map()) {
    const [why] = unfeatured.values();
    super(`the native engine offered a wrong list, or its host could not build the feature rows, in ${games.size} games: Showdown plays them${why === undefined ? "" : ` (${why})`}`);
    this.unfeatured = unfeatured;
    this.games = games;
    this.skipped = skipped;
  }
}

/** The games of an attempt that the cap on skipped games counts, by what happened to them: the end of the error that stops the generation. */
export function countedGames(rerouted: number, unfeatured: ReadonlyMap<number, string>, skipped: number): string {
  const rules = [...new Set(unfeatured.values())];
  const without = unfeatured.size === 0 ? "" : ` (${rules.slice(0, 3).join("; ")}${rules.length > 3 ? "; ..." : ""})`;
  return `${unfeatured.size} without feature rows${without}, ${rerouted - unfeatured.size} with a wrong list, ${skipped} skipped`;
}

/** A list that differs from the pinned enumerator's in a way no rule explains: native play ends, as for a tensor that differs. */
export class OfferedListError extends Error {
  override name = "OfferedListError";
  readonly seen: { comparison: "offered_list"; plan_index: number; player: Seat; request_seqs: number[] };
  constructor(game: number, at: readonly ListAt[]) {
    super("a list the native engine offered is not the pinned enumerator's: the attempt fails");
    const { player } = at[0] as ListAt;
    this.seen = { comparison: "offered_list", plan_index: game, player, request_seqs: at.filter((one) => one.player === player).map(({ request_seq }) => request_seq) };
  }
}

const REQUEST = "|request|";
const TURN = "|turn|";
const listOf = (request: ListedRequest): string[] => enumerateCandidates(request).candidates.map(({ choice }) => choice);
const same = (a: readonly string[], b: readonly string[]): boolean => a.length === b.length && a.every((x, i) => x === b[i]);

/** The forced switches a seat answered in a finished game, by request number. */
function answeredSwitches({ channels, choices }: NativeGameRecord, player: Seat): number[] {
  const answered = new Set(choices.filter((c) => c.player === player).map(({ request_seq }) => request_seq));
  const requests = channels[player].filter((line) => line.startsWith(REQUEST));
  return requests.flatMap((line, at) => (answered.has(at + 1) && line.includes('"forceSwitch"') && decodeRequestShared(line.slice(REQUEST.length)).phase === "forceSwitch" ? [at + 1] : []));
}

/**
 * The lists of a finished game that are not the enumerator's; null when there is none. A forced switch without its list is one of them, as an empty list: the
 * native loop hands over none when a choice on it is no switch. A record without any list is of a loop that does not hand them over. That is only allowed as long
 * as the engine is not said to follow the rule of the waiting switches (`rule`): the Episode writer then refuses every game in which the rule matters.
 */
export function compareLists(record: RecordWithLists, rule: string | null = NATIVE_CANDIDATE_RULE): Omit<SeenGame, "game"> | null {
  const at: ListAt[] = [];
  let cause: RefusedGameCause = "candidate_list";
  const lists = [...(record.forced_lists ?? [])];
  if (lists.length > 0 || rule !== null) {
    const listed = new Set(lists.map(({ player, request_seq }) => `${player}:${request_seq}`));
    for (const player of SEATS) {
      for (const request_seq of answeredSwitches(record, player)) if (!listed.has(`${player}:${request_seq}`)) lists.push({ player, request_seq, offered: [] });
    }
  }
  for (const { player, request_seq, offered } of lists) {
    const lines = record.channels[player];
    let seq = 0;
    const line = lines.findIndex((text) => text.startsWith(REQUEST) && (seq += 1) === request_seq);
    const upTo = lines.slice(0, line + 1);
    const asked = line < 0 ? undefined : withWaitingSwitches(decodeRequestShared((lines[line] as string).slice(REQUEST.length)), upTo, record.choices.filter((c) => c.player === player));
    const allowed = asked?.phase === "forceSwitch" ? listOf(asked) : [];
    if (same(offered, allowed)) continue;
    const waiting = new Set((asked?.waiting_switches ?? []).map((slot) => `switch ${slot}`));
    const kept = offered.filter((choice) => !choice.split(", ").some((part) => waiting.has(part)));
    if (!same(kept, allowed) || allowed.length === 0) cause = "other_list";
    at.push({ player, turn: Number(upTo.findLast((text) => text.startsWith(TURN))?.slice(TURN.length) ?? 0), request_seq, native: offered });
  }
  return at.length === 0 ? null : { cause, at, choices: record.choices };
}

/** What is known of a game whose choice the native engine refused. */
export const refusedChoice = (game: number, refused: RefusedGame): SeenGame => ({
  game,
  cause: "refused_choice",
  at: refused.refusals.map(({ player, request_seq, offered, choice }) => ({ player, turn: refused.turn, request_seq, native: offered, choice })),
  choices: refused.choices,
});

type Playable = Pick<RefusedGameRecord, "format_id" | "max_turns" | "seed" | "teams" | "choices">;

/**
 * The game on the pinned Showdown: the recorded choices as long as Showdown offers them, then the first of each list to the end. `lists` holds the list at
 * every request that was reached with recorded choices only, by seat and request number.
 */
export async function onShowdown(engine: Engine, game: Playable, battle_id = "refused-game"): Promise<{ trace: BattleTrace; lists: Map<string, string[]> }> {
  const lists = new Map<string, string[]>();
  let recorded = true;
  const actor = (player: Seat): Actor => {
    const choices = new Map(game.choices.filter((c) => c.player === player).map((c) => [c.request_seq, c.choice]));
    return (request) => {
      const list = listOf(request);
      if (recorded) lists.set(`${player}:${request.request_seq}`, list);
      const choice = choices.get(request.request_seq);
      if (choice !== undefined && list.includes(choice)) return choice;
      // The other seat may still be asked at this same moment: its list belongs to the recorded game too.
      setImmediate(() => (recorded = false));
      return new Promise((resolve) => setImmediate(resolve, list[0] as string));
    };
  };
  const { trace } = await recordBattleTrace(engine, { battle_id, format_id: game.format_id, seed: game.seed, teams: game.teams, actors: { p1: actor("p1"), p2: actor("p2") }, max_turns: game.max_turns });
  return { trace: trace as unknown as BattleTrace, lists };
}

/** The first difference between the two engines over the game of a record, as the shadow check finds it; null when there is none. */
export async function replayRefusedGame(engine: Engine, record: RefusedGameRecord, native: BattleBackend): Promise<BattleComparison["difference"]> {
  if (record.showdown_commit !== engine.commit) throw new RefusedGameError("the record was made with another Showdown pin than the one that is checked out");
  if (record.backend_commit !== native.backend_commit) throw new RefusedGameError("the record was made with another native engine than the one that is installed");
  const { trace } = await onShowdown(engine, record);
  return (compareBattles(native, [trace])[0] as BattleComparison).difference;
}

/** Where and by what the games of a generation are played. */
export interface RefusedGamesPlace {
  dir: string;
  engine: Engine;
  run: Pick<RefusedGameRecord, "run_key" | "generation" | "backend_commit" | "networks" | "max_turns"> & { module_sha256: () => string | null };
  /** The hashes of the teams known to be synthetic. */
  known_synthetic: ReadonlySet<string>;
  /** The hashes of the run's other teams, when it names any: its records are private. A team in neither set is not written down. */
  others?: ReadonlySet<string>;
  /** Where the alert goes. */
  log: (line: string) => void;
  /** Told the file of every record that was written. */
  kept?: (file: string) => void;
}

/** What a game was planned as. */
export type PlannedGame = Pick<RefusedGameRecord, "attempt" | "format_id" | "seed" | "seats" | "teams">;

/** Writes the record of a game, flushed to disk with its name, and says so. */
export async function keepRefusedGame(place: RefusedGamesPlace, planned: PlannedGame, seen: SeenGame): Promise<RefusedGameRecord> {
  const { run, engine } = place;
  const team_hashes = { p1: teamHash(planned.teams.p1), p2: teamHash(planned.teams.p2) };
  if (!SEATS.every((seat) => place.known_synthetic.has(team_hashes[seat]) || place.others?.has(team_hashes[seat]) === true)) throw new RefusedGameError("a refused game is only kept when both teams are the run's own");
  // Showdown may not follow the game: then its list is not known, and the record says so.
  const lists = await onShowdown(engine, { ...planned, max_turns: run.max_turns, choices: seen.choices }).then((played) => played.lists, () => new Map<string, string[]>());
  const record: RefusedGameRecord = {
    schema_version: 1,
    data_class: place.others === undefined ? "synthetic" : "private",
    cause: seen.cause,
    ...run,
    module_sha256: run.module_sha256(),
    game: seen.game,
    showdown_commit: engine.commit,
    attempt: planned.attempt,
    format_id: planned.format_id,
    seed: planned.seed,
    seats: planned.seats,
    teams: planned.teams,
    team_hashes,
    choices: seen.choices,
    at: seen.at.map((one) => ({ ...one, showdown: lists.get(`${one.player}:${one.request_seq}`) ?? null })),
  };
  const text = `${jcs(record as unknown as Json)}\n`;
  const name = `game-${seen.game}-${createHash("sha256").update(text).digest("hex").slice(0, 12)}.json`;
  try {
    writeDurably(place.dir, name, text);
  } catch (error) {
    throw new RefusedGameError("the record of a refused game cannot be written: the attempt stops", { cause: error });
  }
  place.kept?.(join(place.dir, name));
  for (const { player, turn, request_seq } of seen.at) place.log(`ALERT native play: ${seen.cause} in generation ${run.generation}, attempt ${planned.attempt}, game ${seen.game}, ${player}, turn ${turn}, request ${request_seq}: kept as ${REFUSED_GAMES}/${name}`);
  return record;
}

function writeDurably(dir: string, name: string, text: string): void {
  mkdirSync(dir, { recursive: true });
  const partial = join(dir, `.${name}.partial`);
  const file = openSync(partial, "w");
  try {
    writeSync(file, text);
    fsyncSync(file);
  } finally {
    closeSync(file);
  }
  renameSync(partial, join(dir, name));
  // A name is on disk once its directory is, and that directory's once its parent's is.
  for (const path of [dir, dirname(dir)]) {
    const entry = openSync(path, "r");
    try {
      fsyncSync(entry);
    } finally {
      closeSync(entry);
    }
  }
}

const FIELDS = ["schema_version", "data_class", "cause", "run_key", "generation", "attempt", "game", "showdown_commit", "backend_commit", "module_sha256", "networks", "format_id", "max_turns", "seed", "seats", "teams", "team_hashes", "choices", "at"];

/** A kept record's text, read: its own canonical bytes, every field and no other, and teams that are the ones it names. */
export function readRefusedGame(text: string): RefusedGameRecord {
  const bad = (): never => {
    throw new RefusedGameError("the file is not the record of a refused game");
  };
  let record: RefusedGameRecord;
  try {
    record = JSON.parse(text) as RefusedGameRecord;
    if (`${jcs(record as unknown as Json)}\n` !== text) return bad();
    const closed = Object.keys(record).length === FIELDS.length && FIELDS.every((field) => field in record);
    if (!closed || record.schema_version !== 1 || !["synthetic", "private"].includes(record.data_class) || !REFUSED_GAME_CAUSES.includes(record.cause) || record.at.length === 0) return bad();
    if (!SEATS.every((seat) => teamHash(record.teams[seat]) === record.team_hashes[seat])) return bad();
  } catch {
    return bad();
  }
  return record;
}
