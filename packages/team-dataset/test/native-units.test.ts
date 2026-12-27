// Play units as real processes on one machine: a generation they play is the generation of one process, byte for byte, whatever happens to them. The native
// engine is a stand-in (the pinned Showdown).
import { closeSync, existsSync, mkdirSync, mkdtempSync, openSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { newStanding, type Standing } from "@areneon/native-engine-bridge";
import type { ShareOrder } from "@areneon/showdown-bridge";
import { afterAll, afterEach, beforeAll, describe, expect, it } from "vitest";
import { type NativeGenerationAborted, type NativeGenerationInput, playNativeGeneration } from "../src/native-generation.ts";
import { type PlayUnits, playUnits } from "../src/native-units.ts";
import { allowedProcessors } from "../src/processors.ts";
import { code_commit, common, digest, ledger, pair, POLICY, ROUTED, standIn } from "./native-share-support.ts";
import type { UnitFault } from "./support/unit-process.ts";

const SCRIPT = fileURLToPath(new URL("./support/unit-process.ts", import.meta.url));
const CANARY = "canary-0f8b4c1d";
const audit = { mode: "sampled", stride: 4, digest } as const;
/** What says how a generation was played; the stand-in for one process writes none. */
const NOTES = ["inference-env.json", "served-weights.json"];
let dir: string;
let made = 0;
const hosts: PlayUnits[] = [];
beforeAll(() => {
  dir = mkdtempSync(join(tmpdir(), "areneon-units-"));
});
afterEach(async () => {
  for (const host of hosts.splice(0)) await host.close();
});
afterAll(() => rmSync(dir, { recursive: true, force: true }));

interface Asked {
  pid: number;
  kind: string;
  attempt: number;
  share: number;
  n: number;
  device: string;
}
const fresh = (name: string): string => {
  const path = join(dir, `${name}-${made++}`);
  mkdirSync(path);
  return path;
};
const alive = (pid: number): boolean => {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
};
const filesOf = (path: string): Map<string, string> =>
  new Map(readdirSync(path, { recursive: true, withFileTypes: true }).filter((entry) => entry.isFile()).map((entry) => join(entry.parentPath, entry.name)).sort().map((name) => [name.slice(path.length + 1), readFileSync(name, "utf8")]));

/** The launcher of `units` stand-in units; `command` puts another program in their place. */
function start(units: number, faults: UnitFault[] = [], more: { command?: string[]; processors?: number[][]; grace?: number } = {}) {
  const home = fresh("host");
  const [log, errors] = [join(home, "asked.jsonl"), join(home, "stderr")];
  const stderr = openSync(errors, "a");
  const said: string[] = [];
  const host = playUnits({
    units, command: (kind) => more.command ?? [process.execPath, SCRIPT, kind, log], devices: Array.from({ length: units }, (_, unit) => `card-${unit}`), worker_python: "python3", processors: more.processors,
    env: { ...process.env, UNIT_FAULTS: JSON.stringify(faults), SECRET_FOR_A_TEST: CANARY }, stderr, log: (line) => void said.push(line), stop_grace_ms: more.grace ?? 3000,
  });
  hosts.push({ ...host, close: () => host.close().finally(() => closeSync(stderr)) });
  const asked = (): Asked[] => (existsSync(log) ? readFileSync(log, "utf8").trim().split("\n").map((line) => JSON.parse(line) as Asked) : []);
  return { host, asked, said, errors: () => readFileSync(errors, "utf8") };
}
type Started = ReturnType<typeof start>;

type Change = Partial<NativeGenerationInput> & { alone?: Parameters<typeof standIn>[0]; stored?: (order: ShareOrder) => ShareOrder; keep?: boolean };
async function generation(started: Started | null, { alone, stored, keep = false, out = fresh("generation"), ...more }: Change = {}) {
  const shares = started?.host.generation({ generation: 1, out, pair, policy_id: POLICY, routed_policy_id: ROUTED, code_commit, state: { last_committed: 0 } });
  const orders: ShareOrder[] = [];
  if (shares !== undefined) {
    const { order } = shares;
    shares.order = async (proposed) => {
      const kept = await order(stored?.(proposed) ?? proposed);
      orders.push(kept);
      return kept;
    };
  }
  const run = await playNativeGeneration({ ...common(standIn(alone)), out, now: () => 1_800_000_000, audit, ...more, ...(shares === undefined ? {} : { shares }) });
  if (!keep) shares?.finish();
  return { out, ...run, shares, orders };
}
type Played = Awaited<ReturnType<typeof generation>>;
const same = (units: Played, whole: Played): void => {
  const files = filesOf(units.out);
  for (const name of NOTES) expect(files.delete(name), name).toBe(true);
  expect([...files.keys()]).toEqual([...filesOf(whole.out).keys()]);
  for (const [name, text] of filesOf(whole.out)) expect(files.get(name), name).toBe(text);
  expect(units.standing).toEqual(whole.standing);
};
const causes = (events: readonly { kind: string; cause: string; attempt: number }[]): unknown[] => events.map(({ kind, cause, attempt }) => [kind, cause, attempt]);

describe("play units on one machine", () => {
  let whole: Played;
  beforeAll(async () => {
    whole = await generation(null);
  }, 300_000);

  it("give the bytes of one process for 1, 2 and 3 units, each on its own device and kept from one generation to the next", async () => {
    for (const units of [1, 2, 3]) {
      const started = start(units);
      const first = await generation(started);
      same(first, whole);
      expect(first.shares?.reports.map(({ share, issued, summary }) => [share, issued, summary]).sort()).toEqual(Array.from({ length: units }, (_, share) => [share, 1, { wave: share }]));
      same(await generation(started), whole);
      const asked = started.asked();
      expect(new Set(asked.map(({ pid }) => pid)).size).toBe(units);
      expect(new Set(asked.map(({ device }) => device))).toEqual(new Set(Array.from({ length: units }, (_, unit) => `card-${unit}`)));
      await started.host.close();
      expect(asked.filter(({ pid }) => alive(pid))).toEqual([]);
    }
  }, 600_000);

  it("give the same bytes when a unit is killed while it plays: its share is given out again, natively, in the same attempt", async () => {
    // The native games of two shares are all in share 0.
    const started = start(2, [{ share: 0, n: 0, fault: "lost" }, { share: 0, n: 1, fault: "silent" }]);
    const run = await generation(started, { keep: true });
    expect(run.shares?.reports.find(({ share }) => share === 0)).toMatchObject({ issued: 3, attempt: 1 });
    expect(started.said).toHaveLength(2);
    expect(started.said[0]).toMatch(/^play units: unit \d ended without share 0 of attempt 1: it is given out again$/);
    const issues = filesOf(join(run.out, "units", "exchange", "issues", "1", "1", "0"));
    expect([...issues.values()].map((text) => (JSON.parse(text) as { reason: string }).reason)).toEqual(["first", "lost", "lost"]);
    run.shares?.finish();
    same(run, whole);
  }, 600_000);

  it("stop at the fifth loss of a share", async () => {
    await expect(generation(start(1, [], { command: ["/nonexistent/program"] }))).rejects.toThrow("a share was lost 5 times in one attempt");
  }, 600_000);

  it("stop the generation when the native host of one of them fails, and the next start plays it natively", async () => {
    await expect(generation(start(2, [{ share: 0, fault: "crash" }]))).rejects.toThrow("the native host failed: the host of one share crashed");
    same(await generation(start(2, [])), whole);
  }, 600_000);

  it("complete the generation on Showdown, in new processes, after a canary_failure in one of them", async () => {
    const started = start(2, [{ share: 0, fault: "wrong" }]);
    const run = await generation(started);
    expect(causes(run.summary.events)).toEqual([["mode", "canary_failure", 1]]);
    expect(run.summary.committed_attempt).toBe(2);
    const { games } = JSON.parse(readFileSync(join(run.out, "generation.json"), "utf8")) as { games: { engine: string }[] };
    expect(new Set(games.map(({ engine }) => engine))).toEqual(new Set(["showdown"]));
    expect(started.asked().map(({ attempt, kind }) => [attempt, kind]).sort()).toEqual([[1, "native"], [1, "native"], [2, "showdown"], [2, "showdown"]]);
    const showdown = await generation(null, { standing: { ...newStanding(ledger), mode: "showdown" } as Standing });
    expect(filesOf(run.out).get("stream.jsonl")).toBe(filesOf(showdown.out).get("stream.jsonl"));
  }, 600_000);

  it("find the revised ledger of one process after a shadow difference, for 1, 2 and 3 units", async () => {
    const aborted = (run: Promise<unknown>): Promise<NativeGenerationAborted["summary"]> => run.then(() => expect.unreachable("one attempt is allowed"), (error: NativeGenerationAborted) => error.summary);
    // For 1, 2 and 3 units the share with game 4 holds the native games 0, 2 and 4; the same; game 4 alone.
    for (const [units, differs] of [[1, [0, 2, 4]], [2, [0, 2, 4]], [3, [4]]] as const) {
      const alone = await aborted(generation(null, { alone: { differs }, max_attempts: 1 }));
      expect(causes(alone.events)).toEqual([["ledger", "shadow_difference", 1]]);
      const split = await aborted(generation(start(units, [{ share: 4 % units, fault: "differs" }]), { max_attempts: 1 }));
      expect(split.events).toEqual(alone.events);
      expect(split.ledger_delta).toEqual(alone.ledger_delta);
    }
  }, 600_000);

  it("play the next attempt under the revised ledger in the same processes", async () => {
    const started = start(3, [{ share: 1, fault: "differs" }]);
    const run = await generation(started);
    expect(run.summary.committed_attempt).toBe(2);
    expect(run.orders.map(({ play }) => play.kind)).toEqual(["native", "native"]);
    expect(new Set(started.asked().map(({ pid }) => pid)).size).toBe(3);
  }, 600_000);

  it("replay a game of a finished share for the shadow, also after a loss, and say when the replay fails", async () => {
    const started = start(2, [{ share: 0, n: 1, fault: "lost" }, { share: 0, n: 3, fault: "wrong" }]);
    const run = await generation(started, { keep: true });
    const [order] = run.orders as [ShareOrder];
    const { replay, failures } = run.shares as NonNullable<Played["shares"]>;
    const [found, ...others] = await replay(order, [2]);
    expect([found?.evidence.game, others]).toEqual(["game-2", []]);
    for (const hash of found?.episodes as string[]) expect(existsSync(join(run.out, "episodes", `${hash}.json`))).toBe(true);
    expect(await failures(1)).toEqual([]);
    expect(await replay(order, [2])).toEqual([]);
    expect(await failures(1)).toMatchObject([{ rule: "tensor_difference", share: 0 }]);
  }, 600_000);

  it("play the shares of a stored order one after the other when there are fewer units", async () => {
    const started = start(1);
    same(await generation(started, { stored: (order) => ({ ...order, shares: 3 }) }), whole);
    expect(started.asked().map(({ share }) => share)).toEqual([0, 1, 2]);
    expect(new Set(started.asked().map(({ pid }) => pid)).size).toBe(1);
  }, 600_000);

  it("stop when they served different weights, and say nothing about the machine before a share is finished", async () => {
    const started = start(2, [{ share: 1, fault: "weights" }]);
    const early = started.host.generation({ generation: 1, out: fresh("early"), pair, policy_id: POLICY, routed_policy_id: ROUTED, code_commit, state: { last_committed: 0 } });
    expect(() => early.environment).toThrow("no share is finished yet");
    await expect(generation(started)).rejects.toThrow("the play units served different weights");
  }, 600_000);

  it("leave no secret of the environment in any file or log, and run on the processors they are given", async () => {
    const [first] = allowedProcessors() as [number];
    const started = start(2, [{ share: 0, fault: "crash" }], { processors: [[first], [first]] });
    const out = fresh("crashed");
    await expect(generation(started, { keep: true, out })).rejects.toThrow("the native host failed");
    const written = filesOf(out);
    expect([...written.keys()].filter((name) => /exchange\/(orders|issues|shares|failed)\//.test(name)).length).toBeGreaterThan(5);
    for (const [name, text] of written) expect(text.includes(CANARY), name).toBe(false);
    expect(started.errors()).toContain("the wave host exited");
    expect(started.errors() + started.said.join()).not.toContain(CANARY);
  }, 600_000);

  it("end when the run does, also in the middle of a share", async () => {
    const started = start(2);
    const refused = expect(generation(started)).rejects.toThrow("the play units were ended");
    while (started.asked().length < 2) await new Promise((resolve) => setTimeout(resolve, 20));
    await started.host.close();
    await refused;
    expect(started.asked().filter(({ pid }) => alive(pid))).toEqual([]);
  }, 600_000);

  it("kill a unit that does not end when it is told to, and read nothing into what else it prints", async () => {
    const pid = join(fresh("stubborn"), "pid");
    const script = 'process.on("SIGTERM", () => undefined); console.log("noise"); console.log("3"); setInterval(() => undefined, 1000); require("node:fs").writeFileSync(process.argv[1], String(process.pid));';
    const started = start(1, [], { command: [process.execPath, "-e", script, pid], grace: 200 });
    const refused = expect(generation(started)).rejects.toThrow("the play units were ended");
    while (!existsSync(pid) || readFileSync(pid, "utf8") === "") await new Promise((resolve) => setTimeout(resolve, 20));
    await started.host.close();
    await refused;
    expect(alive(Number(readFileSync(pid, "utf8")))).toBe(false);
  }, 600_000);
});
