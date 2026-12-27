// Games that may not go into training as the native engine played them: what is found, what is kept of them, and playing a kept one again. The pinned
// Showdown stands in for the native engine; the game is a real one in which a forced switch comes while the partner's own switch waits.
import { mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { BattleBackend } from "@areneon/differential/battle";
import { playBackendGame } from "@areneon/native-engine-bridge";
import { decodeRequestShared, enumerateCandidates, type GamePlan, jcs, type Json, loadEngine, type OwnerSession, type PokemonSet, showdownBattleBackend, teamHash, withoutTurnChoice, withWaitingSwitches } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { type WaveEvent, waveBackend } from "../src/native-wave-host.ts";
import type { OfferedList, RecordWithLists } from "../src/offered-lists.ts";
import { replayCommand } from "../src/refused-game-cli.ts";
import { compareLists, keepRefusedGame, OfferedListError, onShowdown, type PlannedGame, readRefusedGame, refusedChoice, type RefusedGameRecord, type RefusedGamesPlace, replayRefusedGame, RerouteError } from "../src/refused-games.ts";
import { scriptedHost } from "./support/fake-wave-host.ts";
import { SAMPLING } from "./support/wave-pool.ts";

const engine = loadEngine();
const showdown = showdownBattleBackend(engine) as unknown as BattleBackend;
const fixture = JSON.parse(readFileSync(new URL("../../../fixtures/waiting-switch/trace.json", import.meta.url), "utf8")) as { format: string; seed: string; teams: Record<"p1" | "p2", string>; choices: { player: "p1" | "p2"; choice: string }[]; accepted: string[] };
const teams = { p1: engine.sim.Teams.unpack(fixture.teams.p1) as PokemonSet[], p2: engine.sim.Teams.unpack(fixture.teams.p2) as PokemonSet[] };
const MAX_TURNS = 20;

let record: RecordWithLists;
/** The forced switch at which the partner's switch waits, and the list an engine without the rule offers there. */
let waiting: OfferedList;
let longer: string[];
let dir: string;
beforeAll(async () => {
  dir = mkdtempSync(join(tmpdir(), "areneon-refused-"));
  const actor = (player: "p1" | "p2") => {
    const script = [...fixture.choices.filter((c) => c.player === player).map((c) => c.choice), ...(player === "p1" ? fixture.accepted : [])];
    return (request: { legal?: { choices: string[] } }): string => script.shift() ?? (request.legal?.choices[0] as string);
  };
  const played = await playBackendGame({ engine, backend: showdown, battle_id: "g", format_id: fixture.format, seed: fixture.seed, teams, actors: { p1: actor("p1"), p2: actor("p2") } as never, plan_index: 7, team_indices: { p1: 0, p2: 1 }, attempt: 2, ledger_hash: "l", max_turns: MAX_TURNS });
  const game = played.record as RecordWithLists;
  const forced_lists: OfferedList[] = [];
  for (const player of ["p1", "p2"] as const) {
    let request_seq = 0;
    for (const [at, line] of game.channels[player].entries()) {
      if (!line.startsWith("|request|")) continue;
      request_seq += 1;
      const asked = decodeRequestShared(line.slice("|request|".length));
      if (asked.phase !== "forceSwitch") continue;
      const listed = withWaitingSwitches(asked, game.channels[player].slice(0, at + 1), game.choices.filter((c) => c.player === player));
      const list = { player, request_seq, offered: enumerateCandidates(listed).candidates.map((c) => c.choice) };
      if (listed.waiting_switches !== undefined && waiting === undefined) {
        waiting = list;
        longer = enumerateCandidates(withoutTurnChoice(asked)).candidates.map((c) => c.choice);
      }
      forced_lists.push(list);
    }
  }
  record = { ...game, forced_lists };
});
afterAll(() => rmSync(dir, { recursive: true, force: true }));

/** The record with another list at the forced switch. */
const offering = (offered: string[]): RecordWithLists => ({ ...record, forced_lists: (record.forced_lists as OfferedList[]).map((list) => (list === waiting ? { ...list, offered } : list)) });
const found = (): NonNullable<ReturnType<typeof compareLists>> => compareLists(offering(longer)) as NonNullable<ReturnType<typeof compareLists>>;
const planned = (): PlannedGame => ({ attempt: 2, format_id: fixture.format, seed: fixture.seed, seats: { p1: "policy:a", p2: "policy:b" }, teams });
const place = (name: string, change: Partial<RefusedGamesPlace> = {}): RefusedGamesPlace & { lines: string[] } => {
  const lines: string[] = [];
  return { lines, dir: join(dir, name), engine, run: { run_key: "run-1", generation: 5, backend_commit: showdown.backend_commit, networks: { preview: "a".repeat(64), battle: "b".repeat(64) }, max_turns: MAX_TURNS, module_sha256: () => "c".repeat(64) }, known_synthetic: new Set([teamHash(teams.p1), teamHash(teams.p2)]), log: (line) => void lines.push(line), ...change };
};
const only = (folder: string): RefusedGameRecord => {
  const [name, ...more] = readdirSync(folder);
  expect(more).toEqual([]);
  return readRefusedGame(readFileSync(join(folder, name as string), "utf8"));
};

describe("the lists of a finished game", () => {
  it("are the pinned enumerator's, or the game is found with the place, and the causes are told apart", () => {
    expect(longer.length).toBeGreaterThan(waiting.offered.length);
    expect(compareLists(record)).toBeNull();
    const at = { player: "p1", turn: expect.any(Number) as number, request_seq: waiting.request_seq };
    expect(found()).toEqual({ cause: "candidate_list", at: [{ ...at, native: longer }], choices: record.choices });
    expect(found().at[0]?.turn).toBeGreaterThan(0);
    // A choice twice, no choice at all of the right ones, one that nobody waits for, and a request that asked for no forced switch or was never made.
    for (const offered of [[...waiting.offered, ...waiting.offered], longer.filter((choice) => !waiting.offered.includes(choice)), [...waiting.offered, "pass, pass"]]) {
      expect(compareLists(offering(offered))?.cause, offered.join("; ")).toBe("other_list");
    }
    for (const request_seq of [1, 999]) expect(compareLists({ ...record, forced_lists: [{ ...waiting, request_seq }] })?.cause).toBe("other_list");
  });

  it("must be there for every forced switch that was answered: a missing one is a wrong one", () => {
    const all = record.forced_lists as OfferedList[];
    for (const left of all) {
      const seen = compareLists({ ...record, forced_lists: all.filter((list) => list !== left) });
      expect(seen).toMatchObject({ cause: "other_list", at: [{ player: left.player, request_seq: left.request_seq, native: [] }] });
    }
    // A loop that hands over no list at all is only allowed while the engine is not said to follow the rule.
    const { forced_lists: _none, ...silent } = record;
    expect(compareLists(silent, null)).toBeNull();
    expect(compareLists(silent, "own-waiting-switches/1")).toMatchObject({ cause: "other_list" });
    // Without a named rule, the pin's own rule holds.
    expect(compareLists(silent)?.cause).toBe("other_list");
    expect(compareLists(silent, "own-waiting-switches/1")?.at).toHaveLength(all.length);
    expect(compareLists(record, "own-waiting-switches/1")).toBeNull();
  });
});

describe("the kept record", () => {
  it("is on disk with all that playing the game again needs, and an alert names it without a value of the game", async () => {
    const to = place("kept");
    const kept = await keepRefusedGame(to, planned(), { game: 7, ...found() });
    expect(only(to.dir)).toEqual(kept);
    const turn = found().at[0]?.turn as number;
    expect(kept).toMatchObject({ data_class: "synthetic", cause: "candidate_list", run_key: "run-1", generation: 5, attempt: 2, game: 7, showdown_commit: engine.commit, module_sha256: "c".repeat(64), seats: { p1: "policy:a", p2: "policy:b" }, choices: record.choices, at: [{ player: "p1", turn, request_seq: waiting.request_seq, native: longer, showdown: waiting.offered }] });
    expect(to.lines).toEqual([`ALERT native play: candidate_list in generation 5, attempt 2, game 7, p1, turn ${turn}, request ${waiting.request_seq}: kept as refused-games/${readdirSync(to.dir)[0] as string}`]);
    // The same game again is the same file; another attempt's is another one.
    await keepRefusedGame(to, planned(), { game: 7, ...found() });
    expect(readdirSync(to.dir)).toHaveLength(1);
    await keepRefusedGame(to, { ...planned(), attempt: 3 }, { game: 7, ...found() });
    expect(readdirSync(to.dir)).toHaveLength(2);
  });

  it("of a refused choice ends where the engine refused it", async () => {
    const until = record.choices.findIndex((c) => c.player === "p1" && c.request_seq === waiting.request_seq);
    const wrong = longer.find((choice) => !waiting.offered.includes(choice)) as string;
    const seen = refusedChoice(7, { turn: 3, choices: record.choices.slice(0, until), refusals: [{ player: "p1", request_seq: waiting.request_seq, offered: longer, choice: wrong }] });
    const to = place("choice");
    await keepRefusedGame(to, planned(), seen);
    const kept = only(to.dir);
    expect(kept).toMatchObject({ cause: "refused_choice", at: [{ choice: wrong, native: longer, showdown: waiting.offered }] });
    // It ends before the game does: the rest is played with the first choice of every list, on both engines the same.
    expect(await replayRefusedGame(engine, kept, showdown)).toBeNull();
  });

  it("says that Showdown's list is not known when Showdown does not come to the request, or cannot play the game", async () => {
    const at = [{ player: "p1" as const, turn: 3, request_seq: waiting.request_seq, native: longer }];
    const other = record.choices.map((c, i) => (i === 2 ? { ...c, choice: "move 9, pass" } : c));
    const strayed = await keepRefusedGame(place("strayed"), planned(), { game: 7, cause: "candidate_list", at, choices: other });
    expect(strayed.at[0]?.showdown).toBeNull();
    const none = await keepRefusedGame(place("unplayable"), { ...planned(), format_id: "no-format" }, { game: 7, cause: "candidate_list", at, choices: record.choices });
    expect(none.at[0]?.showdown).toBeNull();
  });

  it("is private in a run with other teams, and played again in the owner's terminal only", async () => {
    const mixed = place("others", { known_synthetic: new Set([teamHash(teams.p1)]), others: new Set([teamHash(teams.p2)]) });
    const kept = await keepRefusedGame(mixed, planned(), { game: 7, ...found() });
    expect(kept.data_class).toBe("private");
    expect(only(mixed.dir)).toEqual(kept);
    const file = join(mixed.dir, readdirSync(mixed.dir)[0] as string);
    const session = (env: Record<string, string>): OwnerSession => ({ env, isTerminal: { stdin: true, stdout: true, stderr: true }, openTerminal: () => ({ write: () => undefined, close: () => undefined }) });
    await expect(replayCommand([file], { engine, open: () => showdown, session: session({ CLAUDECODE: "1" }) })).rejects.toThrow("an agent session is running this");
    expect(await replayCommand([file], { engine, open: () => showdown, session: session({}) })).toContain("first difference: none");
  });

  it("is refused for a team that is not known to be synthetic, and when it cannot be written; no message holds a value", async () => {
    await expect(keepRefusedGame(place("private", { known_synthetic: new Set([teamHash(teams.p1)]) }), planned(), { game: 7, ...found() })).rejects.toThrow(/^a refused game is only kept when both teams are the run's own$/);
    writeFileSync(join(dir, "a-file"), "");
    const blocked = place("a-file/below");
    await expect(keepRefusedGame(blocked, planned(), { game: 7, ...found() })).rejects.toThrow(/^the record of a refused game cannot be written: the attempt stops$/);
    expect(blocked.lines).toEqual([]);
  });

  it("is read back closed and canonical, or not at all", async () => {
    const kept = await keepRefusedGame(place("closed"), planned(), { game: 7, ...found() });
    const text = (value: unknown): string => `${jcs(value as Json)}\n`;
    expect(readRefusedGame(text(kept))).toEqual(kept);
    const { seed: _seed, ...short } = kept;
    for (const bad of ["", "{}\n", text(null), JSON.stringify(kept), text(short), text({ ...kept, extra: 1 }), text({ ...kept, data_class: "other" }), text({ ...kept, cause: "x" }), text({ ...kept, at: [] }), text({ ...kept, schema_version: 2 }), text({ ...kept, teams: { p1: teams.p2, p2: teams.p2 } })]) {
      expect(() => readRefusedGame(bad)).toThrow(/^the file is not the record of a refused game$/);
    }
  });
});

describe("playing a kept game again", () => {
  /** An engine whose list at the forced switch still offers the waiting Pokemon. */
  const faulty = (): BattleBackend => ({
    ...showdown,
    step: (batch) => showdown.step(batch).map((out) => {
      if (!out.ok) return out;
      const requests = out.result.requests.p1.map((r) => (r.request_seq === waiting.request_seq && r.mask !== undefined ? { ...r, mask: longer.map((choice) => ({ choice, verdict: "legal" as const })) } : r));
      return { ...out, result: { ...out.result, requests: { ...out.result.requests, p1: requests } } };
    }),
  }) as BattleBackend;

  it("shows the first difference of the two engines, or none, and refuses other engines than the record names", async () => {
    const to = place("again");
    await keepRefusedGame(to, planned(), { game: 7, ...found() });
    const kept = only(to.dir);
    expect(await replayRefusedGame(engine, kept, faulty())).toMatchObject({ kind: "mask", seat: "p1" });
    expect(await replayRefusedGame(engine, kept, showdown)).toBeNull();
    await expect(replayRefusedGame(engine, { ...kept, showdown_commit: "0" }, showdown)).rejects.toThrow(/another Showdown pin/);
    await expect(replayRefusedGame(engine, { ...kept, backend_commit: "0" }, showdown)).rejects.toThrow(/another native engine/);
    const file = join(to.dir, readdirSync(to.dir)[0] as string);
    expect(await replayCommand([file], { engine, open: faulty })).toMatch(/^game 7 of generation 5, attempt 2: candidate_list\n {2}p1, turn \d+, request \d+: the native engine offered \d+ choices, Showdown \d+\n {4}only native: .*switch.*\nfirst difference: mask at step \d+, p1: /);
    expect(await replayCommand([file], { engine, open: () => showdown })).toMatch(/\nfirst difference: none: the installed engine plays this game as Showdown does$/);
    await expect(replayCommand([], { engine, open: faulty })).rejects.toThrow(/usage/);
    // A refused choice is named; a list Showdown did not come to is said to be missing.
    const at = [{ ...(kept.at[0] as RefusedGameRecord["at"][number]), showdown: null, choice: "switch 9" }];
    writeFileSync(file, `${jcs({ ...kept, cause: "refused_choice", at } as unknown as Json)}\n`);
    expect(await replayCommand([file], { engine, open: () => showdown })).toMatch(/offered \d+ choices, Showdown did not come to this request\n {4}refused: switch 9\nfirst difference: none/);
  });

  it("plays the recorded choices only as long as Showdown offers them", async () => {
    const whole = await onShowdown(engine, { format_id: fixture.format, max_turns: MAX_TURNS, seed: fixture.seed, teams, choices: record.choices });
    expect(whole.trace.outcome).toEqual({ winner: record.winner, turns: record.turns });
    const none = await onShowdown(engine, { format_id: fixture.format, max_turns: MAX_TURNS, seed: fixture.seed, teams, choices: [] });
    // Both seats are asked for their team at once, before either has left the recorded choices.
    expect([...none.lists.keys()].sort()).toEqual(["p1:1", "p2:1"]);
  });
});

describe("a wave host's games with a wrong list", () => {
  const CTX = { generation: 5, attempt: 2, ledger_hash: "l" };
  const entry = (game: number): GamePlan => ({ game, seed: fixture.seed, teams: { p1: 0, p2: 1 }, opponent: "self", policy_seat: "both", baseline_seed: 0 });
  const line = (game: number, of: RecordWithLists): WaveEvent => ({ kind: "record", record: { ...of, plan_index: game } });
  const play = async (events: WaveEvent[], keep?: (seen: { game: number; cause: string }, entry: GamePlan, attempt: number) => Promise<unknown>): Promise<number[]> => {
    const backend = waveBackend({ host: scriptedHost([...events, { kind: "done", games: events.length }]), engine, format_id: fixture.format, teams: [teams.p1, teams.p2], team_hashes: [teamHash(teams.p1), teamHash(teams.p2)], sampling: SAMPLING, inference_env_path: "x", max_turns: MAX_TURNS, backend_commit: "c".repeat(40), policy_id: "policy:x", threads: 1, forced: () => null as never, ...(keep === undefined ? {} : { keep }) });
    const out: number[] = [];
    for await (const item of backend.play(events.map((_, game) => entry(game)), null as never, CTX)) out.push(item.plan_index);
    return out;
  };

  it("are all kept before the attempt ends, and named; a refused choice is kept too and stays a skipped game", async () => {
    const kept: string[] = [];
    const keep = (seen: { game: number; cause: string }, as: GamePlan, attempt: number): Promise<void> => (kept.push(`${seen.game}=${as.game} ${seen.cause} ${attempt}`), Promise.resolve());
    const refused = { turn: 3, choices: [], refusals: [{ player: "p1" as const, request_seq: 4, offered: longer, choice: longer[0] as string }] };
    const skip = (game: number): WaveEvent => ({ kind: "skipped", skipped: { plan_index: game, cause: "refused_choice", refused } });
    const error = await play([line(0, offering(longer)), line(1, record), skip(2), line(3, offering(longer))], keep).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(RerouteError);
    expect([[...(error as RerouteError).games], (error as RerouteError).skipped]).toEqual([[0, 3], 1]);
    expect(kept).toEqual(["0=0 candidate_list 2", "2=2 refused_choice 2", "3=3 candidate_list 2"]);
    expect(await play([line(0, record), skip(1)], keep)).toEqual([0, 1]);
  });

  it("end the attempt for good when the list differs in another way, when nothing can be kept, or when there is no place to keep it", async () => {
    const kept: string[] = [];
    const keep = (seen: { cause: string }): Promise<void> => (kept.push(seen.cause), Promise.resolve());
    const wrong = await play([line(0, offering(["pass, pass"])), line(1, offering(longer))], keep).catch((e: unknown) => e);
    expect(wrong).toBeInstanceOf(OfferedListError);
    expect((wrong as OfferedListError).seen).toEqual({ comparison: "offered_list", plan_index: 0, player: "p1", request_seqs: [waiting.request_seq] });
    expect(kept).toEqual(["other_list", "candidate_list"]);
    await expect(play([line(0, offering(longer))], () => Promise.reject(new Error("no space")))).rejects.toThrow("no space");
    await expect(play([line(0, offering(longer))])).rejects.toThrow(/no place to keep/);
    await expect(play([{ kind: "skipped", skipped: { plan_index: 0, cause: "refused_choice" } }], keep)).rejects.toThrow(/nothing to keep/);
  });
});
