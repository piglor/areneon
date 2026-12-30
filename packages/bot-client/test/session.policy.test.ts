import { loadEngine, loadRulesSnapshot } from "@areneon/showdown-bridge";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  type A2BotOptions,
  type A2SessionResult,
  type DecisionRecord,
  type MemoryTransport,
  memoryTransport,
  type PolicyQuestion,
  runA2Bot,
  type SessionLog,
} from "../src/index.ts";
import { battle, serverFrame } from "./frames.ts";
import { fixtureTeam, FORMAT } from "./local-battle.ts";

// A policy that decides asynchronously, in the session loop: on the in-memory transport and a fake clock. The policy here is
// a stub the test answers by hand, so "slow", "failed" and "late" are exact.

const engine = loadEngine();
const snapshot = loadRulesSnapshot(engine.commit);
const ROOM = battle.room;
const BOT = "Areneon-bot-0000";
const at = (i: number): string => battle.frames[i] as string;
const room = (...lines: string[]): string => `>${ROOM}\n${lines.join("\n")}`;
const INIT = room("|init|battle", "|title|p1 vs. p2", "|inactive|Battle timer is ON: inactive players will automatically lose when time's up.", `|j| ${BOT}`);
const time = (turn: number, bank: number): string => room(`|inactive|Time left: ${turn} sec this turn | ${bank} sec total`);
const CONFIRM = room(`${BOT} rejected open team sheets.`);

let now = 0;
afterEach(() => {
  now = 0;
  vi.useRealTimers();
});

interface Asked {
  question: PolicyQuestion;
  answer(choice: string): Promise<void>;
  fail(error: unknown): Promise<void>;
}

/** A request's candidates: the pending ones too (a Pokémon that may be trapped or disabled). */
const candidates = ({ question }: Asked): string[] => [...question.legal.choices, ...question.legal.pending];

const flush = async (): Promise<void> => {
  for (let i = 0; i < 10; i += 1) await Promise.resolve();
};

/** Moves both clocks. */
const pass = (ms: number): void => {
  now += ms;
  vi.advanceTimersByTime(ms);
};

async function start(options: Partial<A2BotOptions> = {}) {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
  const transports: MemoryTransport[] = [];
  const logs: SessionLog[] = [];
  const asked: Asked[] = [];
  const result: Promise<A2SessionResult> = runA2Bot({
    engine,
    snapshot,
    url: "ws://127.0.0.1:8000/showdown/websocket",
    name: BOT,
    challenger: "Sparring Human",
    format: FORMAT,
    team: fixtureTeam("legal-synthetic.txt"),
    battles: 1,
    clock: () => now,
    reconnect: { attempts: 2, delayMs: 5 },
    connect: async () => {
      const transport = memoryTransport();
      transports.push(transport);
      return transport;
    },
    onLog: (entry) => logs.push(entry),
    policy: {
      policy_id: "policy:test",
      decide: (question) => {
        const { promise, resolve, reject } = Promise.withResolvers<{ choice: string }>();
        asked.push({
          question,
          answer: (choice) => (resolve({ choice }), flush()),
          fail: (error) => (reject(error), flush()),
        });
        return promise;
      },
    },
    ...options,
  });
  result.catch(() => {});
  await vi.waitFor(() => expect(transports).toHaveLength(1));
  return {
    result,
    transports,
    logs,
    asked,
    last: () => asked.at(-1) as Asked,
    t: () => transports.at(-1) as MemoryTransport,
    events: (event: SessionLog["event"]) => logs.filter((entry) => entry.event === event),
    decisions: (): DecisionRecord[] => logs.flatMap((entry) => (entry.event === "decision" ? [entry.decision] : [])),
  };
}
type Run = Awaited<ReturnType<typeof start>>;

const login = (t: MemoryTransport): void => {
  t.push("|challstr|4|0123abcd");
  t.push(`|updateuser| ${BOT}|1|1|{"blockChallenges":false}`);
  t.push(INIT);
};
const chooses = (t: MemoryTransport, rqid?: number): string[] =>
  t.sent.filter((line) => line.startsWith(`${ROOM}|/choose `) && (rqid === undefined || line.endsWith(`|${rqid}`)));

/** Team Preview answered by the policy, then the first move request with its snapshot: the policy is asked for it. */
async function atMove(run: Run, turn = 55, bank = 400): Promise<void> {
  const t = run.t();
  login(t);
  t.push(at(0));
  t.push(at(1));
  t.push(time(90, 420));
  t.push(CONFIRM);
  await run.last().answer(run.last().question.legal.choices[1] as string);
  t.push(at(2));
  t.push(at(3));
  t.push(time(turn, bank));
}

describe("a policy that answers in time", () => {
  it("plays the policy's choice, asked with the channel up to the request and the budget left", async () => {
    const run = await start();
    await atMove(run);
    expect(run.asked).toHaveLength(2);
    const { question } = run.last();
    expect(question.room).toBe(ROOM);
    expect(question.channel.lines.at(-1)).toMatch(/^\|request\|/);
    expect(question.request.request_seq).toBe(question.channel.lines.filter((line) => line.startsWith("|request|")).length);
    expect(question.own_choices).toEqual([{ request_seq: 1, choice: run.decisions()[0]?.choice }]);
    expect(chooses(run.t(), 3)).toEqual([]);
    const choice = question.legal.choices[2] as string;
    pass(100);
    await run.last().answer(choice);
    expect(chooses(run.t(), 3)).toEqual([`${ROOM}|/choose ${choice}|3`]);
    const decision = run.decisions()[1] as DecisionRecord;
    expect(decision).toMatchObject({ choice, elapsed_ms: 100, policy: { policy_id: "policy:test", outcome: "answered" }, timer: { turn_seconds_left: 55 } });
    expect(question.budget_ms).toBe(decision.budget.policy_budget_ms);
    expect(decision).not.toHaveProperty("watchdog");
    pass(120_000);
    expect(chooses(run.t(), 3)).toHaveLength(1);
    expect(run.events("watchdog")).toEqual([]);
  });

  it("declines the team sheets at once, before the policy has answered Team Preview", async () => {
    const run = await start();
    const t = run.t();
    login(t);
    t.push(at(0));
    t.push(at(1));
    t.push(time(90, 420));
    expect(t.sent.at(-1)).toBe(`${ROOM}|/rejectopenteamsheets`);
    t.push(CONFIRM);
    expect(chooses(t)).toEqual([]);
    const choice = run.last().question.legal.choices[3] as string;
    await run.last().answer(choice);
    expect(chooses(t)).toEqual([`${ROOM}|/choose ${choice}|${run.last().question.request.rqid}`]);
  });
});

describe("a policy that is late", () => {
  it("is cut off at its budget: the first legal choice goes out once, with the real timer and budget", async () => {
    const run = await start();
    await atMove(run);
    const budget = run.last().question.budget_ms;
    pass(budget - 1);
    expect(chooses(run.t(), 3)).toEqual([]);
    pass(1);
    const decision = run.decisions()[1] as DecisionRecord;
    expect(decision).toMatchObject({
      choice: decision.legal.choices[0],
      watchdog: "overrun",
      timer: { turn_seconds_left: 55, bank_seconds_left: 400 },
      elapsed_ms: budget,
      policy: { outcome: "late" },
    });
    expect(decision.budget.policy_budget_ms).toBe(budget);
    expect(run.events("watchdog")).toMatchObject([{ rqid: 3, reason: "overrun" }]);
    // The answer comes after all: no second choice.
    await run.last().answer(decision.legal.choices[4] as string);
    pass(60_000);
    expect(chooses(run.t(), 3)).toHaveLength(1);
    expect(run.decisions()).toHaveLength(2);
  });

  it("counts an answer that arrives past the budget as late even if the timer has not run yet", async () => {
    const run = await start();
    await atMove(run);
    const { question } = run.last();
    now += question.budget_ms; // the event loop was blocked: the clock moved, the timer did not run
    await run.last().answer(question.legal.choices[3] as string);
    expect(chooses(run.t(), 3)).toEqual([]);
    vi.advanceTimersByTime(question.budget_ms);
    expect(run.decisions()[1]).toMatchObject({ choice: question.legal.choices[0], watchdog: "overrun", policy: { outcome: "late" } });
    expect(chooses(run.t(), 3)).toHaveLength(1);
  });

  it("is not asked at all when there is no time state", async () => {
    const run = await start();
    await atMove(run);
    await run.last().answer(candidates(run.last())[0] as string);
    run.t().push(at(4));
    run.t().push(at(5));
    pass(1_000); // the snapshot never comes
    expect(run.asked).toHaveLength(2);
    expect(run.decisions()[2]).toMatchObject({ watchdog: "snapshot_missing", policy: { outcome: "no_time" } });
  });
});

describe("a policy that fails", () => {
  it.each([
    ["an Error", new TypeError("no such thing"), "TypeError: no such thing"],
    ["anything else", "odd", "odd"],
  ])("plays the first legal choice at once and says so (%s)", async (_name, thrown, detail) => {
    const run = await start();
    await atMove(run);
    await run.last().fail(thrown);
    const decision = run.decisions()[1] as DecisionRecord;
    expect(decision).toMatchObject({ choice: decision.legal.choices[0], policy: { outcome: "failed" } });
    expect(run.events("policy_fallback")).toEqual([{ event: "policy_fallback", room: ROOM, rqid: 3, request_seq: decision.request_seq, reason: "failed", detail }]);
    pass(60_000);
    expect(chooses(run.t(), 3)).toHaveLength(1);
    expect(run.events("watchdog")).toEqual([]);
  });

  it("treats a policy that throws before it returns a promise the same way", async () => {
    const run = await start({ policy: { policy_id: "policy:test", decide: () => { throw new Error("at once"); } } });
    const t = run.t();
    login(t);
    t.push(at(0));
    t.push(at(1));
    t.push(time(90, 420));
    await flush();
    expect(run.decisions()[0]).toMatchObject({ policy: { outcome: "failed" } });
  });

  it("never sends a choice that is not among the candidates", async () => {
    const run = await start();
    await atMove(run);
    await run.last().answer("move 9 9");
    const decision = run.decisions()[1] as DecisionRecord;
    expect(decision).toMatchObject({ choice: decision.legal.choices[0], policy: { outcome: "not_a_candidate" } });
    expect(run.events("policy_fallback")).toMatchObject([{ reason: "not_a_candidate" }]);
  });
});

describe("a request that is gone when the policy answers", () => {
  it("does not answer a stale request: a newer one came", async () => {
    const run = await start();
    await atMove(run);
    const stale = run.last();
    run.t().push(at(4));
    run.t().push(at(5));
    await stale.answer(stale.question.legal.choices[0] as string);
    expect(chooses(run.t())).toHaveLength(1);
    run.t().push(time(50, 380));
    const fresh = run.last();
    expect(fresh).not.toBe(stale);
    await fresh.answer(fresh.question.legal.choices[1] as string);
    expect(chooses(run.t(), 3)).toEqual([]);
    expect(chooses(run.t(), 5)).toHaveLength(1);
  });

  it("does not answer a withdrawn request, nor fall back for it", async () => {
    const run = await start();
    await atMove(run);
    run.t().push(serverFrame("request_null"));
    await run.last().answer(candidates(run.last())[0] as string);
    pass(120_000);
    expect(chooses(run.t(), 3)).toEqual([]);
    expect(run.decisions()).toHaveLength(1);
  });

  it.each(["answer", "fail"] as const)("sends nothing after the battle ended (%s)", async (how) => {
    const run = await start();
    await atMove(run);
    run.t().push(room(`|win|${BOT}`));
    await run.last()[how](candidates(run.last())[0] as string);
    pass(120_000);
    await run.result;
    expect(chooses(run.t(), 3)).toEqual([]);
    expect(vi.getTimerCount()).toBe(0);
  });

  it("sends nothing after the session failed", async () => {
    const run = await start();
    await atMove(run);
    run.t().push(room("|error|not a choice refusal"));
    await expect(run.result).rejects.toThrow();
    await run.last().answer(candidates(run.last())[0] as string);
    expect(chooses(run.t(), 3)).toEqual([]);
    expect(vi.getTimerCount()).toBe(0);
  });
});

describe("the update after an [Unavailable choice]", () => {
  /** The first move answered after `spent` ms, refused, and the update request given `gap` ms later. */
  async function refused(run: Run, spent: number, gap: number): Promise<DecisionRecord> {
    await atMove(run);
    await run.last().answer(candidates(run.last())[0] as string);
    const t = run.t();
    t.push(at(4));
    const request = JSON.parse(at(5).split("\n")[1]?.slice("|request|".length) ?? "") as Record<string, unknown>;
    (request.active as Record<string, unknown>[])[1] = { ...(request.active as object[])[1], maybeDisabled: true };
    t.push(room(`|request|${JSON.stringify(request)}`));
    t.push(time(55, 400));
    pass(spent);
    await run.last().answer(candidates(run.last())[0] as string);
    pass(gap);
    t.push(room("|error|[Unavailable choice] Can't switch: The active Pokémon is trapped"));
    t.push(at(7));
    return run.decisions()[2] as DecisionRecord;
  }

  it("asks the policy again with only the time the first deadline left", async () => {
    const run = await start();
    const first = await refused(run, 2_000, 500);
    const { question } = run.last();
    expect(question.request.rqid).toBe(7);
    expect(question.budget_ms).toBe(first.budget.policy_budget_ms - 2_500);
    pass(question.budget_ms - 1);
    expect(chooses(run.t(), 7)).toEqual([]);
    pass(1);
    expect(run.decisions()[3]).toMatchObject({ rqid: 7, inherited: true, watchdog: "overrun", elapsed_ms: first.budget.policy_budget_ms, budget: first.budget });
    expect(chooses(run.t(), 7)).toHaveLength(1);
  });

  it("takes the policy's choice of a pending candidate as its own", async () => {
    const run = await start();
    expect(await refused(run, 0, 0)).toMatchObject({ legal: { choices: [] }, policy: { outcome: "answered" } });
    expect(run.events("policy_fallback")).toEqual([]);
  });

  it("does not ask when the first deadline is already past: the fallback goes out at once", async () => {
    const run = await start();
    await refused(run, 2_000, 30_000);
    const asked = run.asked.length;
    pass(0);
    expect(run.asked).toHaveLength(asked);
    expect(run.last().question.request.rqid).not.toBe(7);
    expect(run.decisions()[3]).toMatchObject({ rqid: 7, inherited: true, watchdog: "overrun", policy: { outcome: "late" } });
  });

  it("does not ask after a decision that already overran", async () => {
    const run = await start();
    await atMove(run);
    pass(run.last().question.budget_ms);
    const asked = run.asked.length;
    const t = run.t();
    const update = JSON.parse(at(7).split("\n")[1]?.slice("|request|".length) ?? "") as Record<string, unknown>;
    t.push(room(`|request|${JSON.stringify(update)}`));
    expect(run.asked).toHaveLength(asked);
    expect(run.decisions()[2]).toMatchObject({ inherited: true, watchdog: "overrun", policy: { outcome: "late" } });
  });
});

describe("a lost connection while the policy thinks", () => {
  /** Drops the connection, logs in again and gets the room log up to the open request, which the server sends again. */
  async function rejoin(run: Run, between: () => Promise<void> = async () => {}): Promise<void> {
    run.t().end(1006);
    await between();
    await vi.advanceTimersByTimeAsync(10);
    expect(run.transports).toHaveLength(2);
    login(run.t());
    run.t().push(at(0));
    run.t().push(at(2));
    run.t().push(at(3));
  }

  it("goes on under the same deadline, and answers on the new connection", async () => {
    const run = await start();
    await atMove(run);
    const { question } = run.last();
    await rejoin(run);
    expect(run.asked).toHaveLength(2);
    expect(chooses(run.t(), 3)).toEqual([]);
    const choice = question.legal.choices[2] as string;
    await run.last().answer(choice);
    expect(chooses(run.t(), 3)).toEqual([`${ROOM}|/choose ${choice}|3`]);
    expect(run.decisions()[1]).toMatchObject({ choice, timer: { turn_seconds_left: 55 }, policy: { outcome: "answered" } });
    expect(run.events("incident")).toEqual([]);
  });

  it("holds an answer that comes while the connection is down", async () => {
    const run = await start();
    await atMove(run);
    const choice = run.last().question.legal.choices[2] as string;
    await rejoin(run, () => run.last().answer(choice));
    await flush();
    expect(chooses(run.t(), 3)).toEqual([`${ROOM}|/choose ${choice}|3`]);
    expect(run.decisions()).toHaveLength(2);
  });

  it("falls back on the new connection when the deadline passed meanwhile", async () => {
    const run = await start();
    await atMove(run);
    const { budget_ms } = run.last().question;
    await rejoin(run, async () => {
      now += budget_ms + 1;
    });
    pass(0);
    expect(run.decisions()[1]).toMatchObject({ watchdog: "overrun", timer: { turn_seconds_left: 55 } });
    expect(chooses(run.t(), 3)).toHaveLength(1);
  });
});
