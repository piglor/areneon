// What reads a list again, or makes one outside the runner, agrees with the runner about the own switch that still waits.
import { withoutTurnChoice } from "../src/waiting-switches.ts";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { beforeAll, describe, expect, it } from "vitest";
import {
  type Actor,
  type BattleRecord,
  CANDIDATE_RULE,
  decodeRequest,
  type Engine,
  enumerateCandidates,
  type Episode,
  episodeFromRecord,
  evaluateHypothetical,
  type HypotheticalTurn,
  hypotheticalCandidates,
  loadEngine,
  NATIVE_CANDIDATE_RULE,
  type NativeGameRecord,
  NativeRecordError,
  nativeSeatEpisodes,
  type Player,
  type PokemonSet,
  readEpisode,
  resolveFormat,
  runBattle,
  stampTeam,
  type StampedTeam,
  startHypothetical,
  teamHash,
  type TrainingPool,
  turnChoiceKnown,
  withRecordedSwitches,
  withTurnChoice,
  withWaitingSwitches,
} from "../src/index.ts";
import { showdownBattleBackend } from "../src/battle-replay.ts";
import { recordBattleTrace } from "../src/battle-trace.ts";
import { ajvFor } from "@areneon/schema/ajv";
import episodeSchema from "@areneon/schema/contracts/v1/episode.schema.json" with { type: "json" };
import { searchDecision, type SearchDecisionDeps } from "../src/search-decision.ts";
import { activeRequest, cloneWorld, foeSwitchChoice, playChoices, type TurnBattle } from "../src/search-turn.ts";
import { examplesOf } from "../src/training-loader.ts";
import { validateTeam } from "../src/teams.ts";

const DIR = join(import.meta.dirname, "../../../fixtures/waiting-switch");
interface Recording {
  format: string;
  seed: string;
  teams: Record<Player, string>;
  choices: { player: Player; choice: string }[];
  at?: number;
}
const recording = (name: string): Recording => JSON.parse(readFileSync(join(DIR, `${name}.json`), "utf8")) as Recording;

let engine: Engine;
beforeAll(() => {
  engine = loadEngine();
});
/** The teams with the validator's defaults filled in, as the generator hands them out and an Episode stores them. */
function teamsOf(r: Recording): Record<Player, PokemonSet[]> {
  const of = (packed: string): PokemonSet[] => {
    const team = (engine.sim.Teams.unpack(packed) as PokemonSet[]).map((set) => ({ ...set, gender: set.gender || "" }));
    if (!validateTeam(engine, resolveFormat(engine, r.format), team).valid) throw new Error("not a legal team");
    return JSON.parse(JSON.stringify(team)) as PokemonSet[];
  };
  return { p1: of(r.teams.p1), p2: of(r.teams.p2) };
}
const scripted = (r: Recording) => (player: Player) => {
  const left = r.choices.filter((c) => c.player === player);
  return () => (left.shift() as { choice: string }).choice;
};

describe("battle 17975 as Episodes", () => {
  const r = recording("targeted-17975");
  let record: BattleRecord;
  let known: Set<string>;
  let teams: Record<Player, StampedTeam>;
  const episodeOf = (player: Player): Promise<Episode> =>
    episodeFromRecord(record, player, { team: teams[player], opponent_team: teams[player === "p1" ? "p2" : "p1"], known_synthetic: known, behaviour_policy_id: "script@test", engine });
  const forced = (episode: Episode): number => episode.decisions.findIndex((d) => d.choice === "pass, switch 3");
  const listOf = async (episode: Episode): Promise<string[]> => (await examplesOf(episode, "0".repeat(64), undefined, undefined))[forced(episode)]?.candidates?.map((c) => c.choice) ?? [];

  beforeAll(async () => {
    const played = teamsOf(r);
    const script = scripted(r);
    record = await runBattle({ engine, formatId: r.format, seed: r.seed, teams: played, actors: { p1: script("p1"), p2: script("p2") } });
    known = new Set([teamHash(played.p1), teamHash(played.p2)]);
    teams = { p1: stampTeam(played.p1 as StampedTeam["team"], known), p2: stampTeam(played.p2 as StampedTeam["team"], known) };
  }, 60_000);

  it("names the rule in the Episode of the player whose list it changed, and only there", async () => {
    expect((await episodeOf("p1")).provenance.candidate_rule).toBe(CANDIDATE_RULE);
    expect((await episodeOf("p2")).provenance).not.toHaveProperty("candidate_rule");
  });

  it("gives training the list the decision was made from", async () => {
    const episode = await episodeOf("p1");
    expect(await listOf(episode)).toEqual(["pass, switch 3"]);
    expect(record.requests.p1.find((q) => q.waiting_switches !== undefined)?.legal?.choices).toEqual(["pass, switch 3"]);
  });

  it("refuses a native game played by an engine whose lists lack the rule, and takes it from one that applies it", async () => {
    const played = teamsOf(r);
    const native: NativeGameRecord = {
      plan_index: 0,
      seed: record.seed,
      attempt: 0,
      ledger_hash: "0".repeat(64),
      team_indices: { p1: 0, p2: 1 },
      channels: record.channels,
      team_hashes: { ...record.team_hashes },
      request_hashes: { p1: record.requests.p1.map((q) => q.request_hash), p2: record.requests.p2.map((q) => q.request_hash) },
      choices: record.choices,
      decisions: [],
      winner: record.winner,
      turns: record.turns,
    };
    const pool = { teams: [played.p1, played.p2], known_synthetic: known } as unknown as TrainingPool;
    const convert = (options?: Parameters<typeof nativeSeatEpisodes>[5]) => nativeSeatEpisodes(native, pool, "run", { p1: "a@test", p2: "b@test" }, record.manifest, options);
    await expect(convert({ candidate_rule: null })).rejects.toMatchObject({ code: "older_candidate_list" });
    if (NATIVE_CANDIDATE_RULE === null) await expect(convert()).rejects.toThrow(NativeRecordError);
    const [p1, p2] = await convert({ candidate_rule: CANDIDATE_RULE });
    expect(p1?.provenance.candidate_rule).toBe(CANDIDATE_RULE);
    expect(p2?.provenance).not.toHaveProperty("candidate_rule");
  });

  it("keeps the older list of an Episode that lacks the field", async () => {
    const older = structuredClone(await episodeOf("p1"));
    delete older.provenance.candidate_rule;
    const read = await readEpisode(older, { known_synthetic: known, engine });
    expect(await listOf(read)).toEqual(["pass, switch 3", "pass, switch 4"]);
  });

  it("refuses the field where no list needs it, and any other rule", async () => {
    const other = structuredClone(await episodeOf("p2"));
    other.provenance.candidate_rule = CANDIDATE_RULE;
    await expect(readEpisode(other, { known_synthetic: known, engine })).rejects.toThrow("changes none of its lists");
    (other.provenance as { candidate_rule: string }).candidate_rule = "own-waiting-switches/2";
    expect(ajvFor("contract").compile(episodeSchema)(other)).toBe(false);
  });

  it("does not name the rule for a forced switch that was never answered", async () => {
    const episode = await episodeOf("p1");
    const cut = { ...record, choices: record.choices.filter((c) => c.player !== "p1" || c.request_seq < (episode.decisions[forced(episode)] as Episode["decisions"][number]).identity.request_seq) };
    const short = await episodeFromRecord(cut, "p1", { team: teams.p1, opponent_team: teams.p2, known_synthetic: known, behaviour_policy_id: "script@test", engine });
    expect(short.provenance).not.toHaveProperty("candidate_rule");
  });

  it("records and replays the same masks", async () => {
    const script = scripted(r);
    const { trace } = await recordBattleTrace(engine, { battle_id: "waiting", format_id: r.format, seed: r.seed, teams: teamsOf(r), actors: { p1: script("p1"), p2: script("p2") }, max_turns: 200 });
    const backend = showdownBattleBackend(engine);
    const first = trace.steps[0] as (typeof trace.steps)[number];
    const started = backend.start([{ battle_id: "waiting", format_id: r.format, seed: r.seed, teams: teamsOf(r), draws: first.draws }])[0];
    if (started?.ok !== true) throw new Error("not started");
    const masks = [started.result.output.requests];
    for (const step of trace.steps.slice(1)) {
      const settled = backend.step([{ handle: started.result.handle, actions: step.actions, draws: step.draws }])[0];
      if (settled?.ok !== true) throw new Error("not stepped");
      masks.push(settled.result.requests);
    }
    expect(masks).toEqual(trace.steps.map((s) => s.requests));
    expect(masks.flatMap((m) => m.p1).filter((q) => q.mask?.length === 1).map((q) => q.mask?.[0]?.choice)).toContain("pass, switch 3");
  }, 60_000);
});

/** The battle of `r` before its last pair of choices, as the search holds a world. */
function world(r: Recording): { battle: TurnBattle; last: Record<Player, string> } {
  const teams = teamsOf(r);
  const battle = new engine.sim.Battle({ formatid: r.format, seed: r.seed, send: () => undefined }) as TurnBattle;
  for (const player of ["p1", "p2"] as const) battle.setPlayer(player, { name: player, team: engine.sim.Teams.pack(teams[player]) });
  for (const { player, choice } of r.choices.slice(0, -2)) if (!battle.choose(player, choice)) throw new Error(`refused ${choice}`);
  const [a, b] = r.choices.slice(-2) as [Recording["choices"][number], Recording["choices"][number]];
  return { battle, last: { [a.player]: a.choice, [b.player]: b.choice } as Record<Player, string> };
}

describe("the search", () => {
  it("asks for the value of a forced switch with the seat's own simulated switch taken off the list", async () => {
    const r = recording("trace");
    const { battle, last } = world(r);
    const asked: string[][] = [];
    const counts = { turns: 0, leaf_queries: 0, leaf_memo_hits: 0, leaf_game_end: 0, wait_continuations: 0, worlds_scored: 0, replies_max_damage: 0, replies_all_zero: 0, replies_uniform: 0, worlds_dropped: {} };
    const channel = await channelOf(r);
    const deps = {
      engine,
      config: { replies: { max_damage_ppm: 1_000_000, uniform_draws: 0 }, leaf: { kind: "value" }, min_valid_worlds: 1 },
      sampler: { sample: () => ({ kind: "sampled", searched: true, valid: [{ world: 0, built: { battle } }] }) },
      replyModel: { reply: () => ({ kind: "max_damage", choice: last.p2 }) },
      client: {
        evaluate: async (_: string, query: { candidates: { choice: string }[] }) => {
          asked.push(query.candidates.map((c) => c.choice));
          return { value_ppm: 500_000 };
        },
      },
      battle: "b",
      player: "p1",
      team: { schema_version: 1, data_class: "synthetic", team: teamsOf(r).p1 },
      manifest: resolveFormat(engine, r.format).manifest,
      channel_class: "synthetic",
      regime: "closed",
      policy_id: "p",
      valueOnly: false,
      counts,
    } as unknown as SearchDecisionDeps;
    // A world draws its own rolls: over these streams some reach the forced switch.
    for (let fill = 0; fill < 12; fill += 1) {
      const result = await searchDecision({ world: {} as never, channel, top: [{ choice: last.p1, pending: false }], stream: new Uint8Array(32).fill(fill) }, deps);
      expect(result).toMatchObject({ kind: "choice", worlds_scored: 1 });
    }
    const forced = asked.filter((list) => list.every((choice) => choice.startsWith("pass, ")));
    expect(forced.length).toBeGreaterThan(0);
    expect(new Set(forced.map((list) => list.join("; ")))).toEqual(new Set(["pass, switch 3"]));
  });

  it("does not answer for the opponent with a Pokémon its simulated switch brings in", () => {
    const r = recording("both-sides");
    // One own switch only: nothing waits, and both benched Pokémon may come in.
    const { battle, last } = world({ ...r, choices: [...r.choices, { player: "p1", choice: "move 1 1, switch 3" }, { player: "p2", choice: "move 1 1, move 1 1" }] });
    const clone = cloneWorld(engine, JSON.stringify(battle.toJSON()), "sodium,00000000000000000000000000000000");
    playChoices(clone, "p2", { own: last.p2, foe: last.p1 });
    const open = enumerateCandidates(withoutTurnChoice(decodeRequest(JSON.stringify(activeRequest(clone, "p1"))))).candidates.map((c) => c.choice);
    expect(open).toEqual(["pass, switch 3", "pass, switch 4"]);
    expect(foeSwitchChoice(clone, "p2", { lines: [], foe: "move 1, move 1" })).toBe("pass, switch 3");
    expect(foeSwitchChoice(clone, "p2", { lines: [], foe: "switch 3, move 1" })).toBe("pass, switch 4");
  });

  /** p1's channel up to its last move request of the recording. */
  async function channelOf(r: Recording): Promise<readonly string[]> {
    let lines: readonly string[] = [];
    const left = { p1: r.choices.filter((c) => c.player === "p1"), p2: r.choices.filter((c) => c.player === "p2") };
    const actor = (player: Player) => (_: unknown, context?: { channel: readonly string[] }) => {
      if (player === "p1" && left.p1.length === 1) {
        lines = [...(context?.channel ?? [])];
        throw new Error("reached");
      }
      return (left[player].shift() as { choice: string }).choice;
    };
    await expect(runBattle({ engine, formatId: r.format, seed: r.seed, teams: teamsOf(r), actors: { p1: actor("p1") as never, p2: actor("p2") as never } })).rejects.toThrow("reached");
    return lines;
  }
});

describe("a hypothetical battle", () => {
  it("carries each seat's own turn choice to its forced switch", async () => {
    const r = recording("trace");
    const teams = teamsOf(r);
    const script = { p1: r.choices.filter((c) => c.player === "p1").map((c) => c.choice), p2: r.choices.filter((c) => c.player === "p2").map((c) => c.choice) };
    const lists: Partial<Record<Player, string[]>> = {};
    const play = async (index: number, steps: number): Promise<HypotheticalTurn> => {
      const preview = startHypothetical({ engine, format_id: r.format, seat: "p1", own_team: teams.p1, world_team: teams.p2, stream: new Uint8Array(32).fill(3), world: index, data_class: "synthetic" });
      const left = { p1: script.p1.slice(1), p2: script.p2.slice(1) };
      return preview.rollout(
        script.p1[0] as string,
        script.p2[0] as string,
        9,
        async (observation, _request, player) => {
          const { candidates } = await evaluateHypothetical({ evaluate: async () => ({}) } as never, "b", observation, "p");
          lists[player] = candidates.map((c) => c.order);
          return left[player].shift() ?? (candidates[0] as { order: string }).order;
        },
        steps,
      );
    };
    // The hypothetical battle draws its own rolls: take the first world in which the same choices lead to the forced switch.
    let found: { index: number; turn: Extract<HypotheticalTurn, { kind: "request" }> } | undefined;
    for (let index = 0; index < 40 && found === undefined; index += 1) {
      const turn = await play(index, 3);
      if (turn.kind === "request" && turn.request.phase === "forceSwitch") found = { index, turn };
    }
    if (found === undefined) throw new Error("no world reaches the forced switch");
    expect(hypotheticalCandidates(found.turn.channel).map((c) => c.order)).toEqual(["pass, switch 3"]);
    await play(found.index, 4);
    expect(lists.p1).toEqual(["pass, switch 3"]);
  }, 60_000);
});

describe("the own turn choice", () => {
  const MOVE = '|request|{"active":[{},{}]}';
  const FORCED = '|request|{"forceSwitch":[false,true]}';
  it("is known only when the last move request was answered with a choice that says what it is", () => {
    expect(turnChoiceKnown([MOVE, FORCED], [{ request_seq: 1, choice: "move 1, move 1" }])).toBe(true);
    expect(turnChoiceKnown([MOVE, FORCED], [{ request_seq: 1, choice: "default" }])).toBe(false);
    expect(turnChoiceKnown([MOVE, FORCED], [{ request_seq: 1, choice: "move 1, move 1", refused: "[Invalid choice]" }])).toBe(false);
    expect(turnChoiceKnown([MOVE, MOVE, FORCED], [{ request_seq: 1, choice: "move 1, move 1" }])).toBe(false);
    expect(turnChoiceKnown([FORCED], [])).toBe(false);
  });

  it("changes nothing where it is not known, and at a request that is no forced switch", () => {
    const forced = { phase: "forceSwitch", player: "p1" } as never;
    const move = { phase: "move", player: "p1" } as never;
    expect(withTurnChoice(forced, [], undefined)).toBe(forced);
    expect(withTurnChoice(move, [], "switch 3, switch 4")).toBe(move);
    expect(withWaitingSwitches(move, [], [])).toBe(move);
    expect(withWaitingSwitches(forced, [MOVE, FORCED], [])).toBe(forced);
  });
});

describe("a recording that keeps no choices", () => {
  it("shows which own switch waited, as the choices do", async () => {
    const r = recording("both-sides") as Recording & { turns: Record<Player, string>[] };
    const seen = { waiting: 0, none: 0 };
    for (const turn of r.turns) {
      const actor = (player: Player): Actor => {
        const left = [...r.choices.filter((c) => c.player === player).map((c) => c.choice), turn[player]];
        return (request) => left.shift() ?? (request.legal?.choices[0] as string);
      };
      const record = await runBattle({ engine, formatId: r.format, seed: r.seed, teams: teamsOf(r), actors: { p1: actor("p1"), p2: actor("p2") }, maxTurns: 6 });
      for (const player of ["p1", "p2"] as const) {
        const lines = record.channels[player];
        const at = lines.flatMap((line, i) => (line.startsWith("|request|") ? [i] : []));
        for (const request of record.requests[player]) {
          const line = at[request.request_seq - 1] as number;
          const decoded = decodeRequest((lines[line] as string).slice("|request|".length));
          expect(withRecordedSwitches(decoded, lines, line).waiting_switches).toEqual(request.waiting_switches);
          if (request.phase === "forceSwitch") seen[request.waiting_switches === undefined ? "none" : "waiting"] += 1;
        }
      }
    }
    expect(seen.waiting).toBe(3);
    expect(seen.none).toBeGreaterThan(3);
  }, 120_000);

  it("finds nothing when the recording ends at the forced switch", async () => {
    const r = recording("targeted-17975");
    const script = scripted(r);
    const record = await runBattle({ engine, formatId: r.format, seed: r.seed, teams: teamsOf(r), actors: { p1: script("p1"), p2: script("p2") } });
    const waited = record.requests.p1.find((q) => q.waiting_switches !== undefined) as (typeof record.requests.p1)[number];
    const lines = record.channels.p1;
    const at = lines.flatMap((line, i) => (line.startsWith("|request|") ? [i] : []))[waited.request_seq - 1] as number;
    const decoded = decodeRequest((lines[at] as string).slice("|request|".length));
    expect(withRecordedSwitches(decoded, lines, at).waiting_switches).toEqual(waited.waiting_switches);
    expect(withRecordedSwitches(decoded, lines.slice(0, at + 1), at)).not.toHaveProperty("waiting_switches");
    const next = lines.findIndex((line, i) => i > at && line.startsWith("|request|") && !line.includes('"wait":true'));
    for (const moved of ["|drag|p1a: Other|Other, L50|100/100", "|swap|p1a: Other|1|"]) {
      expect(() => withRecordedSwitches(decoded, lines.toSpliced(next, 0, moved), at)).toThrow("does not say which own switch waited");
    }
    expect(withRecordedSwitches(decoded, lines.toSpliced(next, 0, "|drag|p2a: Other|Other, L50|100/100"), at).waiting_switches).toEqual(waited.waiting_switches);
    const renamed = lines.map((line, i) => (i === next ? line.replaceAll('"ident":"p1: ', '"ident":"p1: Other ') : line));
    expect(() => withRecordedSwitches(decoded, renamed, at)).toThrow("not of a benched");
    const entered = lines.findIndex((line, i) => i > at && line.startsWith("|switch|p1a: "));
    expect(entered).toBeGreaterThan(at);
    expect(withRecordedSwitches(decoded, lines.slice(0, entered + 1), at)).not.toHaveProperty("waiting_switches");
  }, 60_000);
});
