// The native backend's standing (ADR-031 sections 3, 4, 8): routing, and what a shadow result does to the ledger, the taints, the
// mode and the event log; every state the log reaches is a log `readBackendEvents` accepts.
import { admissionHash, type BackendAdmission, backendEventHead, readBackendEvents } from "@areneon/differential";
import { beforeAll, describe, expect, it } from "vitest";
import { adoptionBlockers, afterShadow, clearTaint, haltOnCanary, haltOnRowsDifference, newStanding, nextAttempt, routeGame, setMode, type Standing, StandingError } from "../src/index.ts";
import type { BattleStepOutput, BattleTrace } from "@areneon/differential/battle";
import { REFERENCE_LIMIT, runShadow, type ShadowReport } from "../src/index.ts";
import { BACKEND, classes, echo, entitiesOf, ledgerOf, reportOf, traceNamed } from "./shadow-support.ts";

const TEAM = entitiesOf(traceNamed("x"));
let ledger: BackendAdmission;
beforeAll(() => {
  // Every entity of the sample trace is admitted (60 exercising items), plus a listed pair that is not.
  ledger = ledgerOf([
    { count: 60, entities: TEAM },
    { count: 22, entities: ["ability:p", "ability:q"], exercised: ["ability:p"] },
    { count: 25, entities: ["ability:p"] },
    { count: 25, entities: ["ability:q"] },
  ]);
});

const at = (generation: number, attempt = 1, seconds = 1_800_000_000 + generation * 100 + attempt) => ({ generation, attempt, at: seconds });
const history = (s: Standing, generation: number, entities: string[] = TEAM): Standing => afterShadow(s, { ...at(generation), report: null, entities }).standing;

describe("routing", () => {
  it("plays a game natively only if every entity is admitted and no listed pair is blocked", () => {
    const standing = newStanding(ledger);
    expect(routeGame(standing, TEAM)).toEqual({ route: "native" });
    expect(routeGame(standing, [...TEAM, "move:new"])).toEqual({ route: "showdown", reason: { entity: "move:new" } });
    expect(routeGame(standing, ["ability:p", "ability:q"])).toEqual({ route: "showdown", reason: { pair: ["ability:p", "ability:q"] } });
    expect(routeGame(standing, ["ability:p"])).toEqual({ route: "native" });
  });
  it("routes everything to Showdown when the mode is showdown", () => {
    expect(routeGame(newStanding(ledger, "showdown"), TEAM)).toEqual({ route: "showdown", reason: "mode" });
  });
});

describe("a passing shadow", () => {
  it("commits and writes no event, remembering the generation's entities", async () => {
    const out = afterShadow(newStanding(ledger), { ...at(3), report: await reportOf(ledger, 3, 1, "equal"), entities: TEAM });
    expect(out.decision).toEqual({ kind: "commit" });
    expect(out.standing.events).toEqual([]);
    expect(out.standing.history).toEqual([{ generation: 3, entities: [...TEAM].sort() }]);
    expect(out.standing.ledger).toBe(ledger);
  });
  it("commits a generation with no native games and remembers nothing", () => {
    const out = afterShadow(newStanding(ledger), { ...at(3), report: null, entities: [] });
    expect(out).toEqual({ standing: newStanding(ledger), decision: { kind: "commit" } });
  });
  it("replaces the entities of a generation it saw before (a re-run's)", () => {
    const s = history(history(newStanding(ledger), 4, ["a:x"]), 4, ["b:y"]);
    expect(s.history).toEqual([{ generation: 4, entities: ["b:y"] }]);
  });
});

describe("a difference", () => {
  it("revokes the entities of the differing item, taints the earlier generations that held one and re-runs the generation", async () => {
    const s = history(history(newStanding(ledger), 2, TEAM), 3, ["move:other"]);
    const report = await reportOf(ledger, 4, 1, "differs");
    const out = afterShadow(s, { ...at(4), report, entities: TEAM });
    expect(out.decision).toEqual({ kind: "rerun", attempt: 2 });
    expect(out.standing.events.map((e) => [e.kind, e.cause])).toEqual([["ledger", "shadow_difference"], ["taint", "shadow_difference"]]);
    expect(out.standing.events[0]).toMatchObject({ generation: 4, attempt: 1, admission_hash: admissionHash(out.standing.ledger) });
    expect(out.standing.events[1]).toMatchObject({ generations: [2] });
    expect(out.standing.tainted).toEqual([2]);
    expect(adoptionBlockers(out.standing)).toEqual([2]);
    expect(out.standing.ledger.entities.filter((e) => TEAM.includes(e.id)).every((e) => !e.admitted)).toBe(true);
    expect(out.standing.ledger.revoked.length).toBeGreaterThan(0);
    expect(routeGame(out.standing, TEAM)).toMatchObject({ route: "showdown", reason: { entity: expect.any(String) } });
    readBackendEvents([...out.standing.events]);
  });
  it("commits the re-run only after its own shadow passes, and the next generation starts clean", async () => {
    const first = afterShadow(newStanding(ledger), { ...at(4), report: await reportOf(ledger, 4, 1, "differs"), entities: TEAM });
    const second = afterShadow(first.standing, { ...at(4, 2), report: await reportOf(first.standing.ledger, 4, 2, "equal"), entities: ["move:other"] });
    expect(second.decision).toEqual({ kind: "commit" });
    expect(second.standing.history.map((h) => h.generation)).toEqual([4]);
    expect(second.standing.mode).toBe("native");
  });
  it("does not taint a generation twice, nor one at or after the current generation", async () => {
    let s = history(history(newStanding(ledger), 1), 5);
    const first = afterShadow(s, { ...at(5), report: await reportOf(ledger, 5, 1, "differs", "a"), entities: TEAM });
    expect(first.standing.tainted).toEqual([1]);
    s = first.standing;
    const again = afterShadow(s, { ...at(5, 2), report: await reportOf(s.ledger, 5, 2, "differs", "b"), entities: TEAM });
    expect(again.standing.events.filter((e) => e.kind === "taint")).toHaveLength(1);
    expect(again.standing.tainted).toEqual([1]);
  });
  it("writes no taint when nothing earlier held a revoked entity", async () => {
    const out = afterShadow(history(newStanding(ledger), 1, ["move:unrelated"]), { ...at(2), report: await reportOf(ledger, 2, 1, "differs"), entities: TEAM });
    expect(out.standing.events.map((e) => e.kind)).toEqual(["ledger"]);
    expect(out.standing.tainted).toEqual([]);
  });
});

describe("differences in two consecutive generations", () => {
  it("set the mode to showdown, once, and the run continues there", async () => {
    const one = afterShadow(newStanding(ledger), { ...at(4), report: await reportOf(ledger, 4, 1, "differs", "a"), entities: TEAM });
    expect(one.standing.mode).toBe("native");
    const committed = afterShadow(one.standing, { ...at(4, 2), report: null, entities: [] }).standing;
    const two = afterShadow(committed, { ...at(5), report: await reportOf(committed.ledger, 5, 1, "differs", "b"), entities: ["move:other"] });
    expect(two.standing.mode).toBe("showdown");
    expect(two.standing.events.at(-1)).toMatchObject({ kind: "mode", cause: "consecutive_differences", backend_mode: "showdown", generation: 5 });
    expect(two.decision).toEqual({ kind: "rerun", attempt: 2 });
    expect(routeGame(two.standing, TEAM)).toEqual({ route: "showdown", reason: "mode" });
    readBackendEvents([...two.standing.events]);
  });
  it("need generations that follow one another", async () => {
    const one = afterShadow(newStanding(ledger), { ...at(4), report: await reportOf(ledger, 4, 1, "differs", "a"), entities: TEAM });
    const gap = afterShadow(one.standing, { ...at(6), report: await reportOf(one.standing.ledger, 6, 1, "differs", "b"), entities: TEAM });
    expect(gap.standing.mode).toBe("native");
  });
});

describe("a recording that is not one answer per step", () => {
  it("is a difference that revokes the whole backend through the ledger, taints, re-runs and counts for the fallback", async () => {
    const report = await reportOf(ledger, 5, 1, "equal");
    report.tally.count_mismatches = 1;
    const s = history(newStanding(ledger), 2);
    const out = afterShadow(s, { ...at(5), report, entities: TEAM });
    expect(out.decision).toEqual({ kind: "rerun", attempt: 2 });
    expect(out.standing.events.map((e) => [e.kind, e.cause])).toEqual([["ledger", "shadow_difference"], ["taint", "shadow_difference"]]);
    expect(out.standing.ledger.entities.every((e) => !e.admitted)).toBe(true);
    expect(out.standing.ledger.corpora.find((c) => c.kind === "shadow")?.count_mismatches).toBe(1);
    expect(out.standing.differing).toEqual([5]);
    expect(routeGame(out.standing, TEAM)).toMatchObject({ route: "showdown" });
    expect(routeGame(out.standing, ["ability:p"]).route).toBe("showdown");
    readBackendEvents([...out.standing.events]);
  });
});

describe("a reference limit", () => {
  it("revokes and re-runs but taints nothing and does not count towards the fallback", async () => {
    let s = history(newStanding(ledger), 1);
    const limit = afterShadow(s, { ...at(2), report: await reportOf(ledger, 2, 1, "limit"), entities: TEAM, classes: [{ game: "g2", class: "reference_limit" }] });
    expect(limit.decision).toEqual({ kind: "rerun", attempt: 2 });
    expect(limit.standing.events.map((e) => [e.kind, e.cause])).toEqual([["ledger", "reference_limit"]]);
    expect(limit.standing.tainted).toEqual([]);
    expect(limit.standing.differing).toEqual([]);
    s = afterShadow(limit.standing, { ...at(2, 2), report: null, entities: [] }).standing;
    const next = afterShadow(s, { ...at(3), report: await reportOf(s.ledger, 3, 1, "differs", "z"), entities: TEAM });
    expect(next.standing.mode).toBe("native");
  });
});

describe("the attempt number", () => {
  it("is 1 for a generation with no logged event and one more than the last logged attempt after a re-run", async () => {
    const s0 = newStanding(ledger);
    expect(nextAttempt(s0, 4)).toBe(1);
    const rerun = afterShadow(s0, { ...at(4, 1), report: await reportOf(ledger, 4, 1, "differs"), entities: TEAM });
    expect(nextAttempt(rerun.standing, 4)).toBe(2);
    expect(nextAttempt(rerun.standing, 5)).toBe(1);
    expect(rerun.decision).toEqual({ kind: "rerun", attempt: 2 });
  });
  it("refuses a shadow result whose attempt is not the next one (a repeat, a skip, or a first attempt other than 1)", async () => {
    const s0 = newStanding(ledger);
    expect(() => afterShadow(s0, { ...at(4, 2), report: null, entities: TEAM })).toThrow(StandingError);
    expect(() => afterShadow(s0, { ...at(4, 0), report: null, entities: TEAM })).toThrow(StandingError);
    const rerun = afterShadow(s0, { ...at(4, 1), report: await reportOf(ledger, 4, 1, "differs"), entities: TEAM }).standing;
    expect(() => afterShadow(rerun, { ...at(4, 1), report: null, entities: TEAM })).toThrow(StandingError);
    expect(() => afterShadow(rerun, { ...at(4, 3), report: null, entities: TEAM })).toThrow(StandingError);
    expect(afterShadow(rerun, { ...at(4, 2), report: null, entities: TEAM }).decision).toEqual({ kind: "commit" });
  });
});

describe("a privacy canary failure", () => {
  it("stops native play at once: a mode event with its own cause, every game then routed to Showdown", () => {
    const s = haltOnCanary(newStanding(ledger), at(3));
    expect(s.mode).toBe("showdown");
    expect(s.events.at(-1)).toMatchObject({ kind: "mode", cause: "canary_failure", backend_mode: "showdown" });
    expect(routeGame(s, TEAM)).toEqual({ route: "showdown", reason: "mode" });
    readBackendEvents([...s.events]);
  });
  it("is logged again when the run is already on Showdown (the owner must see it), and survives a later difference", async () => {
    const off = setMode(newStanding(ledger), at(2), "showdown", "operator_off");
    expect(haltOnCanary(off, at(3)).events.map((e) => e.cause)).toEqual(["operator_off", "canary_failure"]);
    const halted = haltOnCanary(newStanding(ledger), at(3));
    const after = afterShadow(halted, { ...at(4), report: await reportOf(ledger, 4, 1, "differs"), entities: TEAM });
    expect(after.standing.mode).toBe("showdown");
  });
  it("of a feature row also taints every earlier native generation, once, and the pair of the run is no longer adoptable", () => {
    const played = history(history(newStanding(ledger), 1), 3);
    const s = haltOnRowsDifference(played, at(5));
    expect(s.events.map((e) => [e.kind, e.cause, e.generations ?? e.backend_mode])).toEqual([["taint", "shadow_difference", [1, 3]], ["mode", "canary_failure", "showdown"]]);
    expect([s.mode, s.tainted, adoptionBlockers(s).length > 0]).toEqual(["showdown", [1, 3], true]);
    readBackendEvents([...s.events]);
    // Tainted already, or nothing played natively before: the halt alone.
    expect(haltOnRowsDifference(s, at(6)).events.slice(2).map((e) => e.kind)).toEqual(["mode"]);
    expect(haltOnRowsDifference(newStanding(ledger), at(1)).events.map((e) => e.kind)).toEqual(["mode"]);
  });
  it("lifts only by the owner's decision", () => {
    const halted = haltOnCanary(newStanding(ledger), at(3));
    expect(() => setMode(halted, at(4), "native", "operator_off")).toThrow(StandingError);
    expect(setMode(halted, at(4), "native", "owner_decision").mode).toBe("native");
  });
});

describe("the owner and the operator", () => {
  const tainted = async () => afterShadow(history(newStanding(ledger), 1), { ...at(2), report: await reportOf(ledger, 2, 1, "differs"), entities: TEAM }).standing;
  it("clear a taint, never one that is not there", async () => {
    const s = await tainted();
    const cleared = clearTaint(s, at(3), [1], [backendEventHead(s.events) as { seq: number; hash: string }]);
    expect(cleared.tainted).toEqual([]);
    expect(adoptionBlockers(cleared)).toEqual([]);
    expect(cleared.events.at(-1)).toMatchObject({ kind: "clear", cause: "owner_decision", generations: [1] });
    expect(() => clearTaint(cleared, at(4), [1], [backendEventHead(cleared.events) as { seq: number; hash: string }])).toThrow(StandingError);
    expect(() => clearTaint(s, at(3), [], [backendEventHead(s.events) as { seq: number; hash: string }])).toThrow(StandingError);
    readBackendEvents([...cleared.events]);
  });
  it("refuse a clear whose chain head the owner did not journal, or that disagrees with the log", async () => {
    const s = await tainted();
    const head = backendEventHead(s.events) as { seq: number; hash: string };
    expect(() => clearTaint(s, at(3), [1], [])).toThrow("journaled");
    expect(() => clearTaint(s, at(3), [1], [{ seq: head.seq - 1, hash: head.hash }])).toThrow(StandingError);
    expect(() => clearTaint(s, at(3), [1], [{ seq: head.seq, hash: "0".repeat(64) }])).toThrow("rollback or fork");
    // A journaled head older than the current one is not the head of the chain being extended.
    const first = backendEventHead(s.events.slice(0, 1)) as { seq: number; hash: string };
    expect(() => clearTaint(s, at(3), [1], [first])).toThrow("current chain head");
    // The cleared log's own head must be journaled before the next clear: a second clear needs the new head.
    const cleared = clearTaint(s, at(3), [1], [head]);
    expect(() => readBackendEvents([...cleared.events])).not.toThrow();
  });
  it("switch the mode: the owner either way, the operator only off", () => {
    const s = newStanding(ledger);
    const off = setMode(s, at(2), "showdown", "operator_off");
    expect(off.mode).toBe("showdown");
    const on = setMode(off, at(3), "native", "owner_decision");
    expect(on.mode).toBe("native");
    expect(on.events.map((e) => e.cause)).toEqual(["operator_off", "owner_decision"]);
    expect(() => setMode(s, at(2), "native", "operator_off")).toThrow(StandingError);
    readBackendEvents([...on.events]);
  });
  it("a run that fell back to Showdown stays there until the owner decides", async () => {
    const fallen = afterShadow(afterShadow(newStanding(ledger), { ...at(4), report: await reportOf(ledger, 4, 1, "differs", "a"), entities: TEAM }).standing, { ...at(4, 2), report: null, entities: [] }).standing;
    const down = afterShadow(fallen, { ...at(5), report: await reportOf(fallen.ledger, 5, 1, "differs", "b"), entities: TEAM }).standing;
    expect(routeGame(down, ["ability:p"])).toEqual({ route: "showdown", reason: "mode" });
    expect(routeGame(setMode(down, at(6), "native", "owner_decision"), ["ability:p"]).route).toBe("native");
  });
});

describe("one reading of the classes", () => {
  const withGames = async (generation: number, games: { id: string; kind: "differs" | "limit"; entities: string[] }[]) => {
    const traces = new Map(games.map((g) => [g.id, traceNamed(g.id)]));
    const recorded = (id: string) => {
      const steps = echo(traces.get(id) as BattleTrace);
      steps[0] = { ...(steps[0] as BattleStepOutput), draws: [] };
      return steps;
    };
    return (await runShadow({ generation, attempt: 1, plan_hash: "8".repeat(64), games: games.map((g) => ({ id: g.id, entities: g.entities })), ledger, classes, replay: async (id) => (games.find((g) => g.id === id)?.kind === "limit" ? REFERENCE_LIMIT : (traces.get(id) as BattleTrace)), recorded, backend_commit: BACKEND.backend_commit })) as ShadowReport;
  };
  it("a natural difference taints only through the entities it revoked, not through the entities its game can reach", async () => {
    // As in a real run, the game's entities hold "move:struggle" and the reachable formes, which no step of it exercised.
    const report = await withGames(4, [{ id: "a", kind: "differs", entities: [...TEAM, "move:struggle", "species:reachable"] }]);
    const s = history(newStanding(ledger), 2, ["move:struggle", "species:reachable"]);
    const out = afterShadow(s, { ...at(4), report, entities: TEAM, classes: [{ game: "a", class: "logic" }] });
    expect(out.standing.tainted).toEqual([]);
    const touched = afterShadow(history(newStanding(ledger), 2, TEAM), { ...at(4), report, entities: TEAM, classes: [{ game: "a", class: "logic" }] });
    expect(touched.standing.tainted).toEqual([2]);
  });
  it("a reference-limit game beside a natural one revokes its entities and never taints", async () => {
    const report = await withGames(4, [
      { id: "a", kind: "differs", entities: TEAM },
      { id: "b", kind: "limit", entities: ["move:struggle", "species:reachable"] },
    ]);
    const s = history(newStanding(ledger), 2, ["move:struggle"]);
    const out = afterShadow(s, { ...at(4), report, entities: TEAM, classes: [{ game: "a", class: "logic" }, { game: "b", class: "reference_limit" }] });
    expect(out.standing.tainted).toEqual([]);
  });
  it("refuses a report with reference-limit games and no classes", async () => {
    const report = await withGames(4, [{ id: "b", kind: "limit", entities: TEAM }]);
    expect(() => afterShadow(newStanding(ledger), { ...at(4), report, entities: TEAM })).toThrow(new StandingError("classes are required when the report holds reference-limit games"));
  });
  it("refuses a tally whose differences do not line up with the report's", async () => {
    const report = await withGames(4, [{ id: "a", kind: "differs", entities: TEAM }]);
    const classesOf = [{ game: "a", class: "logic" as const }];
    const short = { ...report, tally: { ...report.tally, differences: [] } };
    expect(() => afterShadow(newStanding(ledger), { ...at(4), report: short, entities: TEAM, classes: classesOf })).toThrow(StandingError);
    const longer = { ...report, tally: { ...report.tally, differences: [...report.tally.differences, ...report.tally.differences] } };
    expect(() => afterShadow(newStanding(ledger), { ...at(4), report: longer, entities: TEAM, classes: classesOf })).toThrow(StandingError);
    const swapped = await withGames(4, [{ id: "a", kind: "differs", entities: TEAM }, { id: "b", kind: "limit", entities: TEAM }]);
    const tally = { ...swapped.tally, differences: [...swapped.tally.differences].reverse() };
    expect(() => afterShadow(newStanding(ledger), { ...at(4), report: { ...swapped, tally }, entities: TEAM, classes: [{ game: "a", class: "logic" }, { game: "b", class: "reference_limit" }] })).toThrow(StandingError);
  });
  it("refuses classes that do not cover exactly the differing and reference-limit games, each once, in their own class", async () => {
    const report = await withGames(4, [{ id: "a", kind: "differs", entities: TEAM }, { id: "b", kind: "limit", entities: TEAM }]);
    const bad: { game: string; class: "logic" | "draw_stream" | "reference_limit" }[][] = [
      [{ game: "a", class: "logic" }],
      [{ game: "b", class: "reference_limit" }],
      [{ game: "a", class: "logic" }, { game: "a", class: "logic" }, { game: "b", class: "reference_limit" }],
      [{ game: "a", class: "logic" }, { game: "b", class: "logic" }],
      [{ game: "a", class: "logic" }, { game: "b", class: "reference_limit" }, { game: "c", class: "logic" }],
    ];
    for (const classes of bad) expect(() => afterShadow(newStanding(ledger), { ...at(4), report, entities: TEAM, classes })).toThrow(StandingError);
    const ok = afterShadow(newStanding(ledger), { ...at(4), report, entities: TEAM, classes: [{ game: "b", class: "reference_limit" }, { game: "a", class: "logic" }] });
    expect(ok.decision.kind).toBe("rerun");
  });
});
