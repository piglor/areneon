// The attempt state machine of a native generation (ADR-031 section 3, ADR-032 section 7, N7 S7c): play an attempt, run the shadow
// check, classify any difference with forced draws, let the standing decide (one reading of the classes decides the fallback count,
// the taints and the revocations), and either commit or discard the attempt and play the generation again as attempt k+1 under the
// revised ledger. A canary failure halts native play at once. Whatever stops a generation leaves nothing of the attempt behind and
// hands the standing back. A resumed run rebuilds its standing from the log and its committed generations.
import { admissionHash, type BackendAdmission, backendEventHead } from "@areneon/differential";
import { type BattleStepOutput, type BattleTrace } from "@areneon/differential/battle";
import { beforeAll, describe, expect, it } from "vitest";
import {
  type AttemptPlay,
  clearTaint,
  DEFAULT_MAX_ATTEMPTS,
  type ForcedOutcome,
  GenerationAbort,
  type GenerationPorts,
  newStanding,
  nextAttempt,
  REFERENCE_LIMIT,
  resumeStanding,
  routeGame,
  runGeneration,
  runShadow,
  type ShadowReport,
  setMode,
  type Standing,
  StandingError,
} from "../src/index.ts";
import { BACKEND, classes, echo, entitiesOf, ledgerOf, traceNamed } from "./shadow-support.ts";

const TEAM = entitiesOf(traceNamed("x"));
/** A trace sharing no entity with `traceNamed`'s: every species, ability, item and move gets a suffix. */
const otherTrace = (id: string, tag = "z"): BattleTrace => {
  const trace = traceNamed(id);
  for (const seat of ["p1", "p2"] as const) {
    trace.teams[seat] = trace.teams[seat].map((set) => ({ ...set, species: `${set.species}${tag}`, name: "", ability: set.ability === "" ? "" : `${set.ability}${tag}`, item: set.item === "" ? "" : `${set.item}${tag}`, moves: set.moves.map((m) => `${m}${tag}`) })) as never;
  }
  return trace;
};
const TEAM2 = entitiesOf(otherTrace("x"));
const TEAM3 = entitiesOf(otherTrace("x", "y"));
let ledger: BackendAdmission;
beforeAll(() => {
  ledger = ledgerOf([
    { count: 60, entities: TEAM },
    { count: 60, entities: TEAM2 },
    { count: 60, entities: TEAM3 },
    { count: 22, entities: ["ability:p", "ability:q"], exercised: ["ability:p"] },
    { count: 25, entities: ["ability:p"] },
    { count: 25, entities: ["ability:q"] },
  ]);
});

type Kind = "equal" | "differs" | "limit" | "none";
interface Game {
  id: string;
  kind: Kind;
  trace: BattleTrace;
}
type Script = Kind | "canary" | "host" | "throws" | { games: Game[] };
interface Log {
  events: string[];
  calls: { generation: number; attempt: number; mode: string; ledger: string; native: number }[];
}
const outcome: { value: ForcedOutcome } = { value: "equal" };

/** Ports whose play routes every game through `routeGame` (a revoked team is played on Showdown), as the real driver's does. */
function tracks(script: (attempt: number, generation: number, standing: Standing) => Script, log: Log = { events: [], calls: [] }, variant: (generation: number) => "team" | "other" | "third" = () => "team") {
  const ports: GenerationPorts & { shadow?: (input: never) => Promise<ShadowReport | null> } = {
    now: () => 1_800_000_000,
    async play({ generation, attempt, standing }): Promise<AttemptPlay> {
      log.events.push(`play${attempt}`);
      const kind = script(attempt, generation, standing);
      if (kind === "throws") throw new Error("the native process died");
      const id = `g${generation}`;
      const which = variant(generation);
      const trace = which === "team" ? traceNamed(id) : which === "other" ? otherTrace(id) : otherTrace(id, "y");
      const wanted: Game[] = typeof kind === "object" ? kind.games : kind === "none" || kind === "canary" || kind === "host" ? [] : [{ id, kind, trace }];
      const games = wanted.filter((g) => routeGame(standing, entitiesOf(g.trace)).route === "native");
      log.calls.push({ generation, attempt, mode: standing.mode, ledger: admissionHash(standing.ledger), native: games.length });
      const byId = new Map(games.map((g) => [g.id, g]));
      return {
        plan_hash: "8".repeat(64),
        games: games.map((g) => ({ id: g.id, entities: entitiesOf(g.trace) })),
        classes,
        backend_commit: BACKEND.backend_commit,
        replay: async (gameId: string) => ((byId.get(gameId) as Game).kind === "limit" ? REFERENCE_LIMIT : (byId.get(gameId) as Game).trace),
        recorded: (gameId: string) => {
          const game = byId.get(gameId) as Game;
          const steps: BattleStepOutput[] = echo(game.trace);
          if (game.kind === "differs") steps[0] = { ...(steps[0] as BattleStepOutput), draws: [] };
          return steps;
        },
        canary_failed: kind === "canary",
        host_failed: kind === "host",
      };
    },
    async forced(game) {
      log.events.push(`forced:${game}`);
      return outcome.value;
    },
    async discard(_generation, attempt) {
      log.events.push(`discard${attempt}`);
    },
  };
  return ports;
}
const trail = (log: Log): string[] => log.events;

/** The failure of a promise, for checks of its type and message. */
async function failure(promise: Promise<unknown>): Promise<Error> {
  try {
    await promise;
  } catch (error) {
    return error as Error;
  }
  throw new Error("expected a failure");
}

const mixedGames = (generation: number): Game[] => {
  const a = traceNamed(`g${generation}a`);
  const b = otherTrace(`g${generation}b`);
  return [
    { id: `g${generation}a`, kind: "differs", trace: a },
    { id: `g${generation}b`, kind: "limit", trace: b },
  ];
};

describe("a generation whose shadow passes", () => {
  it("commits attempt 1, discards nothing and writes no event", async () => {
    const log: Log = { events: [], calls: [] };
    const out = await runGeneration(newStanding(ledger), 4, tracks(() => "equal", log));
    expect(out.committed_attempt).toBe(1);
    expect(out.attempts).toEqual([{ attempt: 1, classes: [], decision: { kind: "commit" }, canary_failed: false }]);
    expect(trail(log)).toEqual(["play1"]);
    expect(out.standing.events).toEqual([]);
    expect(out.standing.history).toEqual([{ generation: 4, entities: [...TEAM].sort() }]);
  });
  it("commits a generation with no native games and remembers nothing", async () => {
    const out = await runGeneration(newStanding(ledger), 4, tracks(() => "none"));
    expect(out.committed_attempt).toBe(1);
    expect(out.standing.history).toEqual([]);
  });
});

describe("a difference", () => {
  it("discards the attempt BEFORE the next play, re-plays the generation as attempt 2 with the revoked team on Showdown, and commits", async () => {
    outcome.value = "equal";
    const log: Log = { events: [], calls: [] };
    const out = await runGeneration(newStanding(ledger), 4, tracks((attempt) => (attempt === 1 ? "differs" : "equal"), log));
    expect(out.committed_attempt).toBe(2);
    expect(trail(log)).toEqual(["play1", "forced:g4", "discard1", "play2"]);
    expect(log.calls.map((c) => c.native)).toEqual([1, 0]);
    expect(out.attempts.map((a) => [a.attempt, a.decision.kind, a.classes])).toEqual([
      [1, "rerun", [{ game: "g4", class: "draw_stream" }]],
      [2, "commit", []],
    ]);
    expect(log.calls[1]?.ledger).not.toBe(log.calls[0]?.ledger);
    expect(log.calls[1]?.ledger).toBe(admissionHash(out.standing.ledger));
    expect(out.standing.events.map((e) => [e.kind, e.attempt])).toEqual([["ledger", 1]]);
  });
  it("treats draw_stream and logic alike: both revoke and count towards the fallback", async () => {
    for (const forced of ["equal", "differs"] as const) {
      outcome.value = forced;
      const out = await runGeneration(newStanding(ledger), 4, tracks((attempt) => (attempt === 1 ? "differs" : "equal")));
      expect(out.standing.differing).toEqual([4]);
      expect(out.standing.ledger.revoked.length).toBeGreaterThan(0);
    }
  });
  it("a reference limit revokes and re-runs but taints nothing and does not count towards the fallback", async () => {
    const out = await runGeneration(newStanding(ledger), 4, tracks((attempt) => (attempt === 1 ? "limit" : "equal")));
    expect(out.attempts[0]?.classes).toEqual([{ game: "g4", class: "reference_limit" }]);
    expect(out.committed_attempt).toBe(2);
    expect(out.standing.differing).toEqual([]);
    expect(out.standing.tainted).toEqual([]);
  });
  it("a differing game whose forced replay is itself a reference limit revokes only: no fallback count, no taint, nothing leaks", async () => {
    outcome.value = REFERENCE_LIMIT;
    try {
      const log: Log = { events: [], calls: [] };
      const earlier = await runGeneration(newStanding(ledger), 3, tracks(() => "equal"));
      const out = await runGeneration(earlier.standing, 4, tracks((attempt) => (attempt === 1 ? "differs" : "equal"), log));
      expect(out.attempts[0]?.classes).toEqual([{ game: "g4", class: "reference_limit" }]);
      expect(out.standing.differing).toEqual([]);
      expect(out.standing.tainted).toEqual([]);
      expect(out.standing.events.map((e) => [e.kind, e.cause])).toEqual([["ledger", "reference_limit"]]);
      expect(trail(log)).toEqual(["play1", "forced:g4", "discard1", "play2"]);
    } finally {
      outcome.value = "equal";
    }
  });
  it("in a mixed report only the game that differed taints: a reference-limit game revokes without tainting its earlier generations", async () => {
    outcome.value = "equal";
    // generation 2 held only the reference-limit game's entities, generation 3 the differing game's.
    let s = (await runGeneration(newStanding(ledger), 2, tracks(() => "equal", undefined, () => "other"))).standing;
    s = (await runGeneration(s, 3, tracks(() => "equal"))).standing;
    const out = await runGeneration(s, 4, tracks((attempt) => (attempt === 1 ? { games: mixedGames(4) } : "equal")));
    expect(out.attempts[0]?.classes).toEqual([
      { game: "g4a", class: "draw_stream" },
      { game: "g4b", class: "reference_limit" },
    ]);
    expect(out.standing.tainted).toEqual([3]);
    expect(out.standing.differing).toEqual([4]);
    expect(out.standing.ledger.revoked.map((r) => r.id)).toEqual(expect.arrayContaining([...TEAM, ...TEAM2]));
  });
  it("asks the forced replay for differing games only, never for a reference limit or a passing generation", async () => {
    const log: Log = { events: [], calls: [] };
    await runGeneration(newStanding(ledger), 4, tracks((attempt) => (attempt === 1 ? "limit" : "equal"), log));
    await runGeneration(newStanding(ledger), 5, tracks(() => "equal", log));
    expect(log.events.filter((e) => e.startsWith("forced"))).toEqual([]);
  });
  it("a count mismatch is a difference like any other: the whole backend is revoked and the generation re-run on Showdown", async () => {
    const ports = tracks((attempt) => (attempt === 1 ? "equal" : "equal"));
    ports.shadow = async (input) => {
      const report = (await runShadow(input)) as ShadowReport;
      if ((input as { attempt: number }).attempt === 1) report.tally.count_mismatches = 1;
      return report;
    };
    const out = await runGeneration(newStanding(ledger), 4, ports);
    expect(out.committed_attempt).toBe(2);
    expect(out.attempts[0]).toMatchObject({ classes: [], decision: { kind: "rerun", attempt: 2 } });
    expect(out.standing.differing).toEqual([4]);
    expect(out.standing.ledger.entities.every((e) => !e.admitted)).toBe(true);
  });
  it("in an experiment arm at the provisional tier the first difference sets Showdown at once (arm_single_difference)", async () => {
    const arm = newStanding(ledger, "native", { routing_format: 2, tier: ledger.tier as NonNullable<BackendAdmission["tier"]>, experiment_arm: true });
    const log: Log = { events: [], calls: [] };
    const out = await runGeneration(arm, 4, tracks((attempt) => (attempt === 1 ? "differs" : "equal"), log));
    expect(out.standing.mode).toBe("showdown");
    expect(out.standing.events.map((e) => e.cause)).toEqual(["shadow_difference", "arm_single_difference"]);
    expect(log.calls.map((c) => c.mode)).toEqual(["native", "showdown"]);
  });
  it("two consecutive differing generations switch to Showdown: the re-run is played in showdown mode", async () => {
    outcome.value = "equal";
    const first = await runGeneration(newStanding(ledger), 3, tracks((attempt) => (attempt === 1 ? "differs" : "equal")));
    const log: Log = { events: [], calls: [] };
    const second = await runGeneration(first.standing, 4, tracks((attempt) => (attempt === 1 ? "differs" : "equal"), log, () => "other"));
    expect(second.standing.mode).toBe("showdown");
    expect(log.calls.map((c) => c.mode)).toEqual(["native", "showdown"]);
    expect(second.committed_attempt).toBe(2);
    expect(second.standing.events.map((e) => e.cause)).toContain("consecutive_differences");
  });
});

describe("a generation that does not commit", () => {
  it("gives up after max_attempts with every attempt discarded, and hands the standing's events back on the error", async () => {
    const log: Log = { events: [], calls: [] };
    const error = (await failure(runGeneration(newStanding(ledger), 4, tracks(() => "canary", log), { max_attempts: 2 }))) as GenerationAbort;
    expect(error).toBeInstanceOf(GenerationAbort);
    expect(error).toBeInstanceOf(StandingError);
    expect(error.message).toBe("the generation was not committed within 2 attempts");
    expect(trail(log)).toEqual(["play1", "discard1", "play2", "discard2"]);
    expect(error.standing.events.map((e) => [e.kind, e.cause, e.attempt])).toEqual([["mode", "canary_failure", 1], ["mode", "canary_failure", 2]]);
    expect(error.attempts.map((a) => a.attempt)).toEqual([1, 2]);
  });
  it("runs DEFAULT_MAX_ATTEMPTS attempts when no bound is given", async () => {
    expect(DEFAULT_MAX_ATTEMPTS).toBe(8);
    const log: Log = { events: [], calls: [] };
    const abort = new Set<number>();
    const ports = tracks(() => "canary", log);
    ports.discard = async (_g, attempt) => {
      abort.add(attempt);
    };
    const error = await failure(runGeneration(newStanding(ledger), 4, ports));
    expect(error.message).toBe("the generation was not committed within 8 attempts");
    expect([...abort]).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
  });
  it("discards the attempt when play, the shadow check, the forced replay or the standing throws, and keeps the earlier attempts' events", async () => {
    outcome.value = "equal";
    const cases: { where: "play" | "shadow" | "forced"; message: string; discarded: string[]; kinds: string[] }[] = [
      { where: "play", message: "the native process died", discarded: ["discard1", "discard2"], kinds: ["ledger"] },
      { where: "shadow", message: "shadow died", discarded: ["discard1", "discard2"], kinds: ["ledger"] },
      { where: "forced", message: "forced died", discarded: ["discard1"], kinds: [] },
    ];
    for (const { where, message, discarded, kinds } of cases) {
      const log: Log = { events: [], calls: [] };
      const ports = tracks((attempt) => (attempt === 1 ? "differs" : where === "play" ? "throws" : "equal"), log);
      if (where === "shadow") {
        ports.shadow = async (input) => ((input as { attempt: number }).attempt === 2 ? Promise.reject(new Error("shadow died")) : runShadow(input));
        const play = ports.play;
        ports.play = async (input) => (input.attempt === 2 ? { ...(await play({ ...input, standing: { ...input.standing } })), games: [] } : play(input));
      }
      if (where === "forced") ports.forced = async () => Promise.reject(new Error("forced died"));
      const error = (await failure(runGeneration(newStanding(ledger), 4, ports))) as GenerationAbort;
      expect(error.message).toBe(message);
      expect(error).toBeInstanceOf(GenerationAbort);
      expect(log.events.filter((e) => e.startsWith("discard"))).toEqual(discarded);
      expect(error.standing.events.map((e) => e.kind)).toEqual(kinds);
    }
  });
  it("hands back the canary failure's event too when a later attempt dies", async () => {
    const error = (await failure(runGeneration(newStanding(ledger), 4, tracks((attempt) => (attempt === 1 ? "canary" : "throws"))))) as GenerationAbort;
    expect(error.standing.events.map((e) => [e.kind, e.cause])).toEqual([["mode", "canary_failure"]]);
    expect(error.standing.mode).toBe("showdown");
  });
  it("a failing discard stops the generation, with its own message", async () => {
    const ports = tracks((attempt) => (attempt === 1 ? "differs" : "equal"));
    ports.discard = async () => {
      throw new Error("disk");
    };
    const error = await failure(runGeneration(newStanding(ledger), 4, ports));
    expect(error.message).toBe("disk");
    expect(error).toBeInstanceOf(GenerationAbort);
  });
});

describe("what the machine refuses", () => {
  it("a max_attempts that is not an integer of at least 1", async () => {
    for (const bad of [0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
      const error = await failure(runGeneration(newStanding(ledger), 4, tracks(() => "equal"), { max_attempts: bad }));
      expect(error).toBeInstanceOf(StandingError);
      expect(error.message).toBe("max_attempts is an integer of at least 1");
    }
  });
  it("a generation that is not an integer after the last committed one", async () => {
    const done = (await runGeneration(newStanding(ledger), 4, tracks(() => "equal"))).standing;
    for (const bad of [4, 3, 0, -2, 5.5, Number.NaN]) {
      const error = await failure(runGeneration(done, bad, tracks(() => "equal")));
      expect(error).toBeInstanceOf(StandingError);
      expect(error.message).toBe("the generation is an integer after the last committed generation");
    }
  });
  it("native games played in showdown mode", async () => {
    const off = setMode(newStanding(ledger), { generation: 3, attempt: 1, at: 1 }, "showdown", "operator_off");
    const ports = tracks(() => "equal");
    const play = ports.play;
    ports.play = async (input) => ({ ...(await play(input)), games: [{ id: "g4", entities: TEAM }] });
    const error = await failure(runGeneration(off, 4, ports));
    expect(error).toBeInstanceOf(StandingError);
    expect(error.message).toBe("the attempt played native games in showdown mode");
  });
});

describe("time", () => {
  it("is read when each event is written; a clock that is not a non-negative integer or goes back is refused, never clamped", async () => {
    const ports = tracks((attempt) => (attempt === 1 ? "differs" : "equal"));
    for (const bad of [-1, 1.5, Number.NaN]) {
      const error = await failure(runGeneration(newStanding(ledger), 3, { ...ports, now: () => bad }));
      expect(error).toBeInstanceOf(StandingError);
      expect(error.message).toBe("the clock reads a non-negative integer of seconds");
    }
    let clock = 1_800_000_100;
    const first = await runGeneration(newStanding(ledger), 3, { ...ports, now: () => clock });
    clock = 1_800_000_050; // the clock went back
    const error = await failure(runGeneration(first.standing, 4, { ...tracks((attempt) => (attempt === 1 ? "differs" : "equal"), undefined, () => "other"), now: () => clock }));
    expect(error).toBeInstanceOf(StandingError);
    expect(error.message).toBe("the clock went back before the log's last event");
  });
});

describe("a privacy canary failure", () => {
  it("halts native play at once: the attempt is discarded and the generation is re-played on Showdown", async () => {
    const log: Log = { events: [], calls: [] };
    const out = await runGeneration(newStanding(ledger), 4, tracks((attempt) => (attempt === 1 ? "canary" : "equal"), log));
    expect(trail(log)).toEqual(["play1", "discard1", "play2"]);
    expect(log.calls.map((c) => c.mode)).toEqual(["native", "showdown"]);
    expect(out.committed_attempt).toBe(2);
    expect(out.attempts[0]).toMatchObject({ attempt: 1, canary_failed: true, decision: { kind: "rerun", attempt: 2 } });
    expect(out.standing.events.map((e) => [e.kind, e.cause, e.attempt])).toEqual([["mode", "canary_failure", 1]]);
    expect(out.standing.mode).toBe("showdown");
  });
  it("is logged even when the run is already on Showdown, and does not run a shadow check for the discarded attempt", async () => {
    const off = setMode(newStanding(ledger), { generation: 3, attempt: 1, at: 1 }, "showdown", "operator_off");
    const out = await runGeneration(off, 4, tracks((attempt) => (attempt === 1 ? "canary" : "equal")));
    expect(out.standing.events.map((e) => e.cause)).toEqual(["operator_off", "canary_failure"]);
    expect(out.committed_attempt).toBe(2);
  });
});

describe("a native host that failed", () => {
  it("voids the attempt with an event of its own and plays the generation again on Showdown, where the run stays", async () => {
    const log: Log = { events: [], calls: [] };
    const out = await runGeneration(newStanding(ledger), 4, tracks((attempt) => (attempt === 1 ? "host" : "equal"), log));
    expect(trail(log)).toEqual(["play1", "discard1", "play2"]);
    expect(log.calls.map((c) => c.mode)).toEqual(["native", "showdown"]);
    expect(out.attempts[0]).toEqual({ attempt: 1, classes: [], canary_failed: false, host_failed: true, decision: { kind: "rerun", attempt: 2 } });
    expect(out.standing.events.map((e) => [e.kind, e.cause, e.attempt])).toEqual([["mode", "host_failure", 1]]);
    expect(out.standing.tainted).toEqual([]);
    const next = await runGeneration(out.standing, 5, tracks(() => "equal", log));
    expect(log.calls.at(-1)?.mode).toBe("showdown");
    expect(next.standing.events).toHaveLength(1);
    expect(resumeStanding({ ledger: next.standing.ledger, routing: next.standing.routing, events: next.standing.events, committed: next.standing.history, journaled: [] }).mode).toBe("showdown");
  });
});

describe("resuming a run", () => {
  const input = (s: Standing, journaled: readonly { seq: number; hash: string }[] = []) => ({ ledger: s.ledger, routing: s.routing, events: s.events, committed: s.history, journaled });

  it("rebuilds mode, taints and differing generations from the log and the history from the committed generations", async () => {
    outcome.value = "equal";
    let s = (await runGeneration(newStanding(ledger), 2, tracks(() => "equal"))).standing;
    s = (await runGeneration(s, 3, tracks(() => "equal"))).standing;
    s = (await runGeneration(s, 4, tracks((attempt) => (attempt === 1 ? "differs" : "equal")))).standing;
    expect(resumeStanding(input(s))).toEqual(s);
  });
  it("rebuilds a log with reference_limit, canary_failure and consecutive_differences events", async () => {
    outcome.value = "equal";
    const once = (kind: Kind | "canary"): (() => Script) => {
      let first = true;
      return () => (first ? ((first = false), kind) : "equal");
    };
    let s = (await runGeneration(newStanding(ledger), 2, tracks(once("limit"), undefined, () => "third"))).standing;
    expect(s.events.map((e) => e.cause)).toEqual(["reference_limit"]);
    s = (await runGeneration(s, 3, tracks(once("differs")))).standing;
    s = (await runGeneration(s, 4, tracks(once("differs"), undefined, () => "other"))).standing;
    expect(s.events.map((e) => e.cause)).toContain("consecutive_differences");
    s = setMode(s, { generation: 5, attempt: 1, at: 1_800_000_000 }, "native", "owner_decision");
    s = (await runGeneration(s, 5, tracks(once("canary")), { last_committed: 4 })).standing;
    expect(s.events.map((e) => e.cause)).toEqual(expect.arrayContaining(["reference_limit", "shadow_difference", "consecutive_differences", "owner_decision", "canary_failure"]));
    expect(resumeStanding(input(s))).toEqual(s);
  });
  it("resumes in the middle of a generation: the next attempt follows the last logged one under the revised ledger", async () => {
    outcome.value = "equal";
    const error = (await failure(runGeneration(newStanding(ledger), 4, tracks((attempt) => (attempt === 1 ? "differs" : "throws"))))) as GenerationAbort;
    const resumed = resumeStanding(input(error.standing));
    expect(nextAttempt(resumed, 4)).toBe(2);
    expect(admissionHash(resumed.ledger)).toBe(admissionHash(error.standing.ledger));
    const out = await runGeneration(resumed, 4, tracks(() => "equal"), { last_committed: 3 });
    expect(out.committed_attempt).toBe(2);
  });
  it("rebuilds the taints a clear left standing, with the clear's chain head journaled, and starts in the mode it is told", async () => {
    outcome.value = "equal";
    let s = (await runGeneration(newStanding(ledger), 2, tracks(() => "equal"))).standing;
    s = (await runGeneration(s, 3, tracks((attempt) => (attempt === 1 ? "differs" : "equal")))).standing;
    expect(s.tainted).toEqual([2]);
    const head = backendEventHead(s.events) as { seq: number; hash: string };
    const cleared = clearTaint(s, { generation: 4, attempt: 1, at: 1_800_000_001 }, [2], [head]);
    expect(cleared.tainted).toEqual([]);
    const clearHead = backendEventHead(cleared.events) as { seq: number; hash: string };
    expect(resumeStanding(input(cleared, [clearHead]))).toEqual(cleared);
    const refused = await failure(Promise.resolve().then(() => resumeStanding(input(cleared))));
    expect(refused).toBeInstanceOf(StandingError);
    expect(refused.message).toBe("a clear needs its chain head journaled");
    expect(resumeStanding({ ledger, routing: newStanding(ledger).routing, events: [], committed: [], journaled: [], initial_mode: "showdown" }).mode).toBe("showdown");
  });
  it("refuses a journaled head that is not on the log (a rollback or a fork)", async () => {
    const s = (await runGeneration(newStanding(ledger), 4, tracks((attempt) => (attempt === 1 ? "differs" : "equal")))).standing;
    const error = await failure(Promise.resolve().then(() => resumeStanding(input(s, [{ seq: 0, hash: "f".repeat(64) }]))));
    expect(error).toBeInstanceOf(StandingError);
    expect(error.message).toBe("a journaled head does not match the log (rollback or fork)");
  });
  it("refuses a log whose last ledger event is not the ledger in force, with one error class", async () => {
    const s = (await runGeneration(newStanding(ledger), 4, tracks((attempt) => (attempt === 1 ? "differs" : "equal")))).standing;
    const error = await failure(Promise.resolve().then(() => resumeStanding({ ...input(s), ledger })));
    expect(error).toBeInstanceOf(StandingError);
    expect(error.message).toBe("the log's last ledger event is not the ledger in force");
  });
  it("refuses a log that does not read as a chain, and a ledger that is not a ledger, as a StandingError", async () => {
    const s = (await runGeneration(newStanding(ledger), 4, tracks((attempt) => (attempt === 1 ? "differs" : "equal")))).standing;
    const chain = await failure(Promise.resolve().then(() => resumeStanding({ ...input(s), events: [{ ...(s.events[0] as object), seq: 5 } as never] })));
    expect(chain).toBeInstanceOf(StandingError);
    const bogus = await failure(Promise.resolve().then(() => resumeStanding({ ...input(newStanding(ledger)), ledger: { ...ledger, level: "nonsense" } as never })));
    expect(bogus).toBeInstanceOf(StandingError);
  });
  it("does not alias the caller's events", async () => {
    const s = (await runGeneration(newStanding(ledger), 4, tracks((attempt) => (attempt === 1 ? "differs" : "equal")))).standing;
    const events = structuredClone([...s.events]);
    const resumed = resumeStanding({ ...input(s), events });
    expect(resumed.events[0]).not.toBe(events[0]);
  });
});

describe("the generation is after every committed one, and a failed discard is not swallowed", () => {
  it("refuses a generation at or before one named by the log's events or by last_committed, before any play", async () => {
    const touched = await runGeneration(newStanding(ledger), 5, tracks((attempt) => (attempt === 1 ? "differs" : "equal")));
    const log: Log = { events: [], calls: [] };
    for (const bad of [5, 4]) {
      const error = await failure(runGeneration(touched.standing, bad, tracks(() => "equal", log)));
      expect(error).toBeInstanceOf(StandingError);
      expect(error.message).toBe("the generation is an integer after the last committed generation");
    }
    // A generation played on Showdown leaves no history: the caller names it.
    const error = await failure(runGeneration(newStanding(ledger), 7, tracks(() => "equal", log), { last_committed: 7 }));
    expect(error.message).toBe("the generation is an integer after the last committed generation");
    expect(log.calls).toEqual([]);
    expect((await runGeneration(newStanding(ledger), 8, tracks(() => "equal"), { last_committed: 7 })).committed_attempt).toBe(1);
  });
  it("puts a discard that fails during error cleanup on the abort", async () => {
    const ports = tracks(() => "throws");
    ports.discard = async () => {
      throw new Error("the disk is gone");
    };
    const error = (await failure(runGeneration(newStanding(ledger), 4, ports))) as GenerationAbort;
    expect(error).toBeInstanceOf(GenerationAbort);
    expect(error.discard_failed).toBe(true);
    expect(error.message).toContain("the native process died");
    expect(error.message).toContain("the disk is gone");
  });
});

describe("resuming checks more", () => {
  it("reads the ledger as a ledger even when a ledger event exists, and checks the initial mode and the routing format", async () => {
    const s = (await runGeneration(newStanding(ledger), 4, tracks((attempt) => (attempt === 1 ? "differs" : "equal")))).standing;
    const base = { ledger: s.ledger, routing: s.routing, events: s.events, committed: s.history, journaled: [] };
    expect(() => resumeStanding({ ...base, ledger: { ...s.ledger, tier: "bogus" } as never })).toThrow(StandingError);
    expect(() => resumeStanding({ ...base, events: [], initial_mode: "elsewhere" as never })).toThrow(StandingError);
    expect(() => resumeStanding({ ...base, routing: { ...s.routing, routing_format: 3 } as never })).toThrow(StandingError);
  });
});

describe("last_committed is validated and never lowers what the log shows", () => {
  /** A run on Showdown: generation 3 committed after a canary event, generation 4 started (a canary event) and aborted. */
  const aborted = async (): Promise<Standing> => {
    const first = await runGeneration(newStanding(ledger), 3, tracks((attempt) => (attempt === 1 ? "canary" : "equal")));
    const ports = tracks((attempt) => (attempt === 1 ? "canary" : "throws"));
    const error = (await failure(runGeneration(first.standing, 4, ports, { last_committed: 3 }))) as GenerationAbort;
    expect(error.standing.events.map((e) => e.generation)).toEqual([3, 4]);
    return error.standing;
  };
  it("resumes the uncommitted generation 4 with last_committed 3 and refuses replaying 3", async () => {
    const s = await aborted();
    expect((await runGeneration(s, 4, tracks(() => "equal"), { last_committed: 3 })).committed_attempt).toBe(2);
    const error = await failure(runGeneration(s, 3, tracks(() => "equal"), { last_committed: 3 }));
    expect(error.message).toBe("the generation is an integer after the last committed generation");
  });
  it("refuses a last_committed below what the log's events show committed, or below the history", async () => {
    const s = await aborted();
    for (const low of [0, 2]) {
      const error = await failure(runGeneration(s, 4, tracks(() => "equal"), { last_committed: low }));
      expect(error).toBeInstanceOf(StandingError);
      expect(error.message).toBe("last_committed is below a generation the log shows committed");
    }
    const withHistory = (await runGeneration(newStanding(ledger), 5, tracks(() => "equal"))).standing;
    const error = await failure(runGeneration(withHistory, 7, tracks(() => "equal"), { last_committed: 4 }));
    expect(error.message).toBe("last_committed is below a generation the log shows committed");
  });
  it("refuses NaN, negative and fractional values", async () => {
    for (const bad of [Number.NaN, -1, 2.5, Number.POSITIVE_INFINITY]) {
      const error = await failure(runGeneration(newStanding(ledger), 4, tracks(() => "equal"), { last_committed: bad }));
      expect(error).toBeInstanceOf(StandingError);
      expect(error.message).toBe("last_committed is a non-negative safe integer");
    }
  });
});

describe("a failing port is always reported with the standing and the attempts", () => {
  it("turns a non-Error rejection (null, undefined, a primitive) of play and of discard into messages", async () => {
    for (const reason of [null, undefined, "boom", 7]) {
      const ports = tracks(() => "equal");
      ports.play = async () => Promise.reject(reason);
      const error = (await failure(runGeneration(newStanding(ledger), 4, ports))) as GenerationAbort;
      expect(error).toBeInstanceOf(GenerationAbort);
      expect(error.message).toBe(String(reason));
      expect(error.standing).toBeDefined();
      expect(error.attempts).toEqual([]);
      expect(error.discard_failed).toBe(false);
      ports.discard = async () => Promise.reject(reason);
      const both = (await failure(runGeneration(newStanding(ledger), 4, ports))) as GenerationAbort;
      expect(both).toBeInstanceOf(GenerationAbort);
      expect(both.discard_failed).toBe(true);
      expect(both.message).toBe(`${String(reason)} (and discarding the attempt failed: ${String(reason)})`);
    }
  });
  it("reports a discard that throws synchronously in the error path", async () => {
    const ports = tracks(() => "throws");
    ports.discard = (() => {
      throw new Error("sync disk failure");
    }) as never;
    const error = (await failure(runGeneration(newStanding(ledger), 4, ports))) as GenerationAbort;
    expect(error).toBeInstanceOf(GenerationAbort);
    expect(error.discard_failed).toBe(true);
    expect(error.message).toContain("the native process died");
    expect(error.message).toContain("sync disk failure");
  });
  it("reports a discard of a finished attempt that rejects with null", async () => {
    const ports = tracks((attempt) => (attempt === 1 ? "differs" : "equal"));
    ports.discard = async () => Promise.reject(null);
    const error = (await failure(runGeneration(newStanding(ledger), 4, ports))) as GenerationAbort;
    expect(error).toBeInstanceOf(GenerationAbort);
    expect(error.discard_failed).toBe(true);
    expect(error.message).toBe("null");
  });
});

describe("the clock", () => {
  it("is not read by a passing attempt", async () => {
    const ports = tracks(() => "equal");
    const out = await runGeneration(newStanding(ledger), 4, {
      ...ports,
      now: () => {
        throw new Error("the clock was read");
      },
    });
    expect(out.committed_attempt).toBe(1);
  });
});

describe("resuming validates the routing policy", () => {
  it("refuses an experiment_arm that is not a boolean", () => {
    const s = newStanding(ledger);
    for (const bad of ["yes", 1, null, undefined]) {
      expect(() => resumeStanding({ ledger, routing: { ...s.routing, experiment_arm: bad } as never, events: [], committed: [], journaled: [] })).toThrow(StandingError);
    }
  });
  it("takes a ledger the reader returned as it is, and copies one its caller could still change", () => {
    const s = newStanding(ledger);
    const resume = (given: typeof ledger) => resumeStanding({ ledger: given, routing: s.routing, events: [], committed: [], journaled: [] }).ledger;
    const held = resume(structuredClone(ledger));
    expect(resume(held)).toBe(held);
    const open = structuredClone(ledger);
    const kept = resume(open);
    open.entities.pop();
    expect(kept).toEqual(held);
  });
  it("keeps the frozen ledger the reader returns", () => {
    const s = newStanding(ledger);
    expect(Object.isFrozen(resumeStanding({ ledger, routing: s.routing, events: [], committed: [], journaled: [] }).ledger)).toBe(true);
  });
});
