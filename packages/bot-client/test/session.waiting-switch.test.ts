import { withoutTurnChoice } from "@areneon/showdown-bridge";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { type Actor, type BattleRecord, decodeRequest, legalChoiceSet, type LegalChoiceSet, loadEngine, loadRulesSnapshot, type Player, type PokemonSet, resolveFormat, runBattle, stampTeam, type StampedTeam, teamHash, validateTeam } from "@areneon/showdown-bridge";
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { type A2BattleRecord, a2Episode, type A2EpisodeOptions, classifyRefusal, type DecisionRecord, type MemoryTransport, memoryTransport, runA2Bot, type SessionLog, timerRulesOf } from "../src/index.ts";

// A real battle in which the bot's own switch still waits at a forced switch, pushed to the session as the server sends it.
// The bot's policy is replaced by the battle's recorded choices, so the session reaches the state the recording holds.
const script = vi.hoisted(() => ({ choices: [] as string[] }));
vi.mock("@areneon/showdown-bridge", async (original) => {
  const real = await original<typeof import("@areneon/showdown-bridge")>();
  return { ...real, actorRule: (legal: LegalChoiceSet) => script.choices.shift() ?? real.actorRule(legal) };
});

const r = JSON.parse(readFileSync(join(import.meta.dirname, "../../../fixtures/waiting-switch/targeted-17975.json"), "utf8")) as {
  format: string;
  seed: string;
  teams: Record<Player, string>;
  choices: { player: Player; choice: string }[];
};
const engine = loadEngine();
const snapshot = loadRulesSnapshot(engine.commit);
const BOT = "p1";
const ROOM = `battle-${r.format}-1`;
const REQUEST = "|request|";
const TAKEN = "|error|[Invalid choice] Can't switch: The Pokémon in slot 4 can only switch in once";
const room = (...lines: string[]): string => `>${ROOM}\n${lines.join("\n")}`;
/** A team with the validator's defaults filled in: what an Episode stores. */
function teamOf(packed: string): PokemonSet[] {
  const team = (engine.sim.Teams.unpack(packed) as PokemonSet[]).map((set) => ({ ...set, gender: set.gender || "" }));
  if (!validateTeam(engine, resolveFormat(engine, r.format, snapshot), team).valid) throw new Error("not a legal team");
  return JSON.parse(JSON.stringify(team)) as PokemonSet[];
}
const teams: Record<Player, PokemonSet[]> = { p1: teamOf(r.teams.p1), p2: teamOf(r.teams.p2) };
const own = r.choices.filter((c) => c.player === BOT).map((c) => c.choice);

let record: BattleRecord;
/** The forced switch, counted from 0 among the bot's requests (a wait request counts) and among its decisions. */
let FORCED: number;
const DECISION = own.indexOf("pass, switch 3");
/** The bot's frames up to and with its n-th request (from 0); the last holds the end of the battle. */
let frames: string[];

beforeAll(async () => {
  const actor = (player: Player): Actor => {
    const left = r.choices.filter((c) => c.player === player);
    return () => (left.shift() as { choice: string }).choice;
  };
  record = await runBattle({ engine, formatId: r.format, seed: r.seed, teams, actors: { p1: actor("p1"), p2: actor("p2") } });
  FORCED = (record.choices.find((c) => c.player === BOT && c.choice === "pass, switch 3") as { request_seq: number }).request_seq - 1;
  frames = [""];
  let rqid = 0;
  for (const line of record.channels.p1) {
    if (!line.startsWith(REQUEST)) frames[frames.length - 1] += `${line}\n`;
    else {
      frames[frames.length - 1] += `${REQUEST}${JSON.stringify({ ...(JSON.parse(line.slice(REQUEST.length)) as object), rqid: (rqid += 1) })}`;
      frames.push("");
    }
  }
}, 60_000);
beforeEach(() => {
  script.choices = [];
});

interface Run {
  result: ReturnType<typeof runA2Bot>;
  t: () => MemoryTransport;
  transports: MemoryTransport[];
  logs: SessionLog[];
  decisions: () => DecisionRecord[];
}
async function start(): Promise<Run> {
  const transports: MemoryTransport[] = [];
  const logs: SessionLog[] = [];
  const result = runA2Bot({
    engine,
    snapshot,
    url: "ws://127.0.0.1:8000/showdown/websocket",
    name: BOT,
    challenger: "p2",
    format: r.format,
    team: structuredClone(teams.p1),
    known_synthetic: new Set([teamHash(teams.p1), teamHash(teams.p2)]),
    opponent_team: structuredClone(teams.p2),
    mode: "harness",
    battles: 1,
    clock: () => 0,
    reconnect: { attempts: 2, delayMs: 5 },
    connect: async () => {
      const transport = memoryTransport();
      transports.push(transport);
      return transport;
    },
    onLog: (entry) => logs.push(entry),
  });
  result.catch(() => {});
  await Promise.race([result, vi.waitFor(() => expect(transports).toHaveLength(1))]);
  return { result, transports, logs, t: () => transports.at(-1) as MemoryTransport, decisions: () => logs.flatMap((e) => (e.event === "decision" ? [e.decision] : [])) };
}
function join_(t: MemoryTransport): void {
  t.push("|challstr|4|0123abcd");
  t.push(`|updateuser| ${BOT}|1|1|{"blockChallenges":false}`);
  t.push(room("|init|battle", "|title|p1 vs. p2", "|inactiveoff|Battle timer is now OFF."));
}
const push = (t: MemoryTransport, frame: string): void => t.push(room(frame.replace(/\n$/, "")));
/** Everything the server sent up to the forced switch, the bot answering as it did. */
function toForced(t: MemoryTransport): void {
  frames.slice(0, FORCED + 1).forEach((frame, i) => {
    push(t, frame);
    if (i === 0) t.push(room(`${BOT} rejected open team sheets.`));
  });
}
const sent = (t: MemoryTransport): string | undefined => t.sent.filter((line) => line.startsWith(`${ROOM}|/choose `)).at(-1);

describe("a forced switch while the bot's own switch waits", () => {
  it("offers only what the engine accepts, and writes an Episode that says so", async () => {
    const run = await start();
    script.choices = [...own];
    join_(run.t());
    toForced(run.t());
    expect(run.decisions()).toHaveLength(DECISION + 1);
    expect(run.decisions()[DECISION]?.legal.choices).toEqual(["pass, switch 3"]);
    frames.slice(FORCED + 1).forEach((frame) => push(run.t(), frame));
    const { battles } = await run.result;
    expect(battles[0]).toMatchObject({ result: "loss", defect: false });
    expect(battles[0]).not.toHaveProperty("own_switch_unknown");
    // The scripted server ran with its timer off: the Episode needs a snapshot for each decision.
    const timed = structuredClone(battles[0]) as A2BattleRecord;
    for (const d of timed.decisions) d.timer = { timer_source: "server", turn_seconds_left: 55, bank_seconds_left: 400, grace_seconds_left: 0 } as DecisionRecord["timer"];
    expect((await a2Episode(timed, options())).provenance.candidate_rule).toBe("own-waiting-switches/1");
  });

  it("still knows its choice after a reconnect in the same process", async () => {
    const run = await start();
    script.choices = [...own];
    join_(run.t());
    frames.slice(0, FORCED).forEach((frame, i) => {
      push(run.t(), frame);
      if (i === 0) run.t().push(room(`${BOT} rejected open team sheets.`));
    });
    run.t().end(1006);
    await vi.waitFor(() => expect(run.transports).toHaveLength(2));
    join_(run.t());
    // The server replays the room log, without the earlier requests, then the open one.
    push(run.t(), replayed());
    expect(run.decisions().at(-1)?.legal.choices).toEqual(["pass, switch 3"]);
    expect(run.logs.filter((e) => e.event === "refusal")).toEqual([]);
  });

  it("in a new process sends the next choice after the refusal, as an incident that is no defect and never an Episode", async () => {
    const run = await start();
    script.choices = ["pass, switch 4"];
    join_(run.t());
    push(run.t(), replayed());
    expect(run.decisions()[0]?.legal.choices).toEqual(["pass, switch 3", "pass, switch 4"]);
    run.t().push(room(TAKEN));
    expect(sent(run.t())).toBe(`${ROOM}|/choose pass, switch 3|${FORCED + 1}`);
    expect(run.logs.filter((e) => e.event === "incident")).toEqual([{ event: "incident", room: ROOM, kind: "own_switch_unknown", request_seq: 1 }]);
    run.t().push(room("|win|p1"));
    const { battles } = await run.result;
    expect(battles[0]).toMatchObject({ result: "win", defect: false, own_switch_unknown: true });
    await expect(a2Episode({ ...(battles[0] as A2BattleRecord), ots: "confirmed", ots_failure: null }, options())).rejects.toMatchObject({ code: "own_switch_unknown" });
  });

  /** The room log up to the forced switch with that one request. */
  const replayed = (): string => {
    const lines = frames.slice(0, FORCED + 1).join("\n").split("\n");
    return lines.filter((line, i) => !line.startsWith(REQUEST) || i === lines.length - 1).join("\n");
  };
  const options = (): A2EpisodeOptions => {
    const known = new Set([teamHash(teams.p1), teamHash(teams.p2)]);
    return {
      team: stampTeam(teams.p1 as StampedTeam["team"], known),
      opponent_team: stampTeam(teams.p2 as StampedTeam["team"], known),
      known_synthetic: known,
      manifest: resolveFormat(engine, r.format, snapshot).manifest,
      timer_rules: timerRulesOf(engine, r.format, 5),
      behaviour_policy_id: "script@test",
      collection: { kind: "league", run_id: "run-1", seed: null, opponent_policy_id: "script@test" },
    };
  };
});

describe("the refusal of a Pokémon that already switches in", () => {
  const request = () => ({ ...decodeRequest((record.channels.p1.filter((line) => line.startsWith(REQUEST))[FORCED] as string).slice(REQUEST.length)), request_seq: 1 });
  const at = (own_turn_unknown?: true) => ({ request_seq: 1, legal: legalChoiceSet({ request: withoutTurnChoice(request()), showdown_commit: engine.commit, judge: null }), ...(own_turn_unknown === undefined ? {} : { own_turn_unknown }) });
  const input = { error: TAKEN.slice("|error|".length), submission: { request_seq: 1, choice: "pass, switch 4" }, mode: "harness" as const };

  it("is a defect where the bot knows its own turn choice, and for any other refusal", () => {
    expect(() => classifyRefusal({ ...input, current: at() })).toThrow("switch 4");
    expect(() => classifyRefusal({ ...input, error: "[Invalid choice] Can't switch: something else", current: at(true) })).toThrow("switch 4");
  });

  it("goes to the next candidate not yet refused, and to `default` when none is left", () => {
    expect(classifyRefusal({ ...input, current: at(true) })).toEqual({ kind: "own_switch_waiting", choice: "pass, switch 4", next: { choice: "pass, switch 3" } });
    expect(classifyRefusal({ ...input, current: at(true), refused: ["pass, switch 3"] })).toMatchObject({ next: { choice: "default" } });
  });
});
