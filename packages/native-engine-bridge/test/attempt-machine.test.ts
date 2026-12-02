// The attempt state machine of a native generation (ADR-031 section 3, ADR-032 section 7, N7 S7c): play an attempt, run the shadow
// check, classify any difference with forced draws, let the standing decide, and either commit or discard the attempt and play the
// generation again as attempt k+1 under the revised ledger. A canary failure halts native play at once. A resumed run rebuilds its
// standing from the log and its committed generations.
import { admissionHash, type BackendAdmission } from "@areneon/differential";
import { type BattleStepOutput, type BattleTrace } from "@areneon/differential/battle";
import { beforeAll, describe, expect, it } from "vitest";
import { backendEventHead } from "@areneon/differential";
import {
  type AttemptPlay,
  clearTaint,
  type ForcedOutcome,
  type GenerationPorts,
  newStanding,
  REFERENCE_LIMIT,
  resumeStanding,
  runGeneration,
  setMode,
  type Standing,
  StandingError,
} from "../src/index.ts";
import { BACKEND, classes, echo, entitiesOf, ledgerOf, traceNamed } from "./shadow-support.ts";

const TEAM = entitiesOf(traceNamed("x"));
let ledger: BackendAdmission;
beforeAll(() => {
  ledger = ledgerOf([
    { count: 60, entities: TEAM },
    { count: 22, entities: ["ability:p", "ability:q"], exercised: ["ability:p"] },
    { count: 25, entities: ["ability:p"] },
    { count: 25, entities: ["ability:q"] },
  ]);
});

type Script = "equal" | "differs" | "limit" | "canary" | "none";
const tracks = (script: (attempt: number, standing: Standing) => Script, calls: { attempt: number; mode: string; ledger: string }[] = [], discarded: number[] = [], forcedAsked: string[] = []) => {
  const ports: GenerationPorts = {
    now: () => 1_800_000_000,
    async play({ generation, attempt, standing }): Promise<AttemptPlay> {
      calls.push({ attempt, mode: standing.mode, ledger: admissionHash(standing.ledger) });
      const kind = script(attempt, standing);
      const id = `g${generation}`;
      const trace: BattleTrace = traceNamed(id);
      const recorded: BattleStepOutput[] = echo(trace);
      if (kind === "differs") recorded[0] = { ...(recorded[0] as BattleStepOutput), draws: [] };
      const native = kind !== "none" && kind !== "canary" && standing.mode === "native";
      return {
        plan_hash: "8".repeat(64),
        games: native ? [{ id, entities: entitiesOf(trace) }] : [],
        entities: native ? TEAM : [],
        classes,
        backend_commit: BACKEND.backend_commit,
        replay: async () => (kind === "limit" ? REFERENCE_LIMIT : trace),
        recorded: () => recorded,
        canary_failed: kind === "canary",
      };
    },
    async forced(game) {
      forcedAsked.push(game);
      return outcome.value;
    },
    async discard(_generation, attempt) {
      discarded.push(attempt);
    },
  };
  return ports;
};
const outcome: { value: ForcedOutcome } = { value: "equal" };

describe("a generation whose shadow passes", () => {
  it("commits attempt 1, discards nothing and writes no event", async () => {
    const calls: { attempt: number; mode: string; ledger: string }[] = [];
    const discarded: number[] = [];
    const out = await runGeneration(newStanding(ledger), 4, tracks(() => "equal", calls, discarded));
    expect(out.committed_attempt).toBe(1);
    expect(out.attempts).toEqual([{ attempt: 1, classes: [], decision: { kind: "commit" }, canary_failed: false }]);
    expect(calls).toHaveLength(1);
    expect(discarded).toEqual([]);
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
  it("discards the attempt, re-plays the generation as attempt 2 under the revised ledger, and commits when that passes", async () => {
    outcome.value = "equal";
    const calls: { attempt: number; mode: string; ledger: string }[] = [];
    const discarded: number[] = [];
    const asked: string[] = [];
    const start = newStanding(ledger);
    const out = await runGeneration(start, 4, tracks((attempt) => (attempt === 1 ? "differs" : "equal"), calls, discarded, asked));
    expect(out.committed_attempt).toBe(2);
    expect(discarded).toEqual([1]);
    expect(asked).toEqual(["g4"]);
    expect(out.attempts.map((a) => [a.attempt, a.decision.kind, a.classes])).toEqual([
      [1, "rerun", [{ game: "g4", class: "draw_stream" }]],
      [2, "commit", []],
    ]);
    expect(calls[1]?.ledger).not.toBe(calls[0]?.ledger);
    expect(calls[1]?.ledger).toBe(admissionHash(out.standing.ledger));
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
  it("asks the forced replay for differing games only, never for a reference limit or a passing generation", async () => {
    const asked: string[] = [];
    await runGeneration(newStanding(ledger), 4, tracks((attempt) => (attempt === 1 ? "limit" : "equal"), [], [], asked));
    await runGeneration(newStanding(ledger), 5, tracks(() => "equal", [], [], asked));
    expect(asked).toEqual([]);
  });
  it("two consecutive differing generations switch to Showdown: the re-run is played in showdown mode", async () => {
    outcome.value = "equal";
    const first = await runGeneration(newStanding(ledger), 3, tracks((attempt) => (attempt === 1 ? "differs" : "equal")));
    const calls: { attempt: number; mode: string; ledger: string }[] = [];
    const second = await runGeneration(first.standing, 4, tracks((attempt) => (attempt === 1 ? "differs" : "equal"), calls));
    expect(second.standing.mode).toBe("showdown");
    expect(calls.map((c) => c.mode)).toEqual(["native", "showdown"]);
    expect(second.committed_attempt).toBe(2);
    expect(second.standing.events.map((e) => e.cause)).toContain("consecutive_differences");
  });
  it("gives up with a StandingError, discarding the last attempt too, when attempts run out", async () => {
    const discarded: number[] = [];
    await expect(runGeneration(newStanding(ledger), 4, tracks(() => "differs", [], discarded), { max_attempts: 2 })).rejects.toThrow(StandingError);
    expect(discarded).toEqual([1, 2]);
  });
  it("discards before re-playing, and a failing discard stops the generation", async () => {
    const ports = tracks((attempt) => (attempt === 1 ? "differs" : "equal"));
    ports.discard = async () => {
      throw new Error("disk");
    };
    await expect(runGeneration(newStanding(ledger), 4, ports)).rejects.toThrow("disk");
  });
});

describe("a privacy canary failure", () => {
  it("halts native play at once: the attempt is discarded and the generation is re-played on Showdown", async () => {
    const calls: { attempt: number; mode: string; ledger: string }[] = [];
    const discarded: number[] = [];
    const out = await runGeneration(newStanding(ledger), 4, tracks((attempt) => (attempt === 1 ? "canary" : "equal"), calls, discarded));
    expect(discarded).toEqual([1]);
    expect(calls.map((c) => c.mode)).toEqual(["native", "showdown"]);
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

describe("resuming a run", () => {
  it("rebuilds mode, taints and differing generations from the log and the history from the committed generations", async () => {
    outcome.value = "equal";
    let s = (await runGeneration(newStanding(ledger), 2, tracks(() => "equal"))).standing;
    s = (await runGeneration(s, 3, tracks(() => "equal"))).standing;
    s = (await runGeneration(s, 4, tracks((attempt) => (attempt === 1 ? "differs" : "equal")))).standing;
    const resumed = resumeStanding({ ledger: s.ledger, routing: s.routing, events: s.events, committed: s.history });
    expect(resumed).toEqual(s);
  });
  it("rebuilds the taints a clear left standing, and starts in the mode it is told when the log holds no mode event", async () => {
    outcome.value = "equal";
    let s = (await runGeneration(newStanding(ledger), 2, tracks(() => "equal"))).standing;
    s = (await runGeneration(s, 3, tracks((attempt) => (attempt === 1 ? "differs" : "equal")))).standing;
    expect(s.tainted).toEqual([2]);
    const head = backendEventHead(s.events) as { seq: number; hash: string };
    const cleared = clearTaint(s, { generation: 4, attempt: 1, at: 1_800_000_001 }, [2], [head]);
    expect(cleared.tainted).toEqual([]);
    expect(resumeStanding({ ledger: cleared.ledger, routing: cleared.routing, events: cleared.events, committed: cleared.history })).toEqual(cleared);
    expect(resumeStanding({ ledger, routing: newStanding(ledger).routing, events: [], committed: [], initial_mode: "showdown" }).mode).toBe("showdown");
  });
  it("refuses a log whose last ledger event is not the ledger in force", async () => {
    const s = (await runGeneration(newStanding(ledger), 4, tracks((attempt) => (attempt === 1 ? "differs" : "equal")))).standing;
    expect(() => resumeStanding({ ledger, routing: s.routing, events: s.events, committed: s.history })).toThrow(StandingError);
  });
  it("refuses a log that does not read as a chain", async () => {
    const s = (await runGeneration(newStanding(ledger), 4, tracks((attempt) => (attempt === 1 ? "differs" : "equal")))).standing;
    expect(() => resumeStanding({ ledger: s.ledger, routing: s.routing, events: [{ ...(s.events[0] as object), seq: 5 } as never], committed: s.history })).toThrow();
  });
});
