// The run-lifetime wave host over a fake control-mode service and fake session workers: one service and its workers for a whole run, a reload between generations,
// the same records as a service started for each generation, and every way the service, a reload or a worker can end, none of which leaves an object behind.
import { randomBytes, createHash } from "node:crypto";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { spawn } from "node:child_process";
import { PassThrough } from "node:stream";
import { runInNewContext } from "node:vm";
import { setFlagsFromString } from "node:v8";
import { startWhole } from "@areneon/showdown-bridge";
import { afterEach, describe, expect, it, vi } from "vitest";
import { type WaveEvent, WaveHostError, type WaveRequest } from "../src/native-wave-host.ts";
import { ringWaveHost } from "../src/native-wave-ring.ts";
import type { ReadRecord, RecordReader } from "../src/held-record.ts";
import { asBytes, RunHostError, runRingHost } from "../src/native-wave-run-ring.ts";
import { requestOf, selfEntry } from "./support/wave-pool.ts";

const SIGNALLED = fileURLToPath(new URL("./support/run-ring-signal-script.ts", import.meta.url));
const SCRIPT = fileURLToPath(new URL("./support/fake-run-ring-service.ts", import.meta.url));
const dirs: string[] = [];
const hosts: { close(): Promise<void> }[] = [];
afterEach(async () => {
  for (const host of hosts.splice(0)) await host.close();
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});
const scratch = (): string => {
  const dir = mkdtempSync(join(tmpdir(), "run-ring-test-"));
  dirs.push(dir);
  return dir;
};
const id = (name: string): string => createHash("sha256").update(name).digest("hex");
const digest = (role: string, checkpoint: string): string => createHash("sha256").update(`${role}:${checkpoint}`).digest("hex");
const request = (count: number, generation = 1): WaveRequest => requestOf(Array.from({ length: count }, (_, game) => selfEntry(game)), { generation, attempt: 1, ledger_hash: "ledger" }, 4);
const pair = (generation: number): { preview: string; battle: string } => ({ preview: id(`preview-${generation}`), battle: id(`battle-${generation}`) });

interface Made {
  host: ReturnType<typeof runRingHost>;
  argvLog: string;
  controlLog: string;
  pids: number[];
  runId: string;
  stderr: string[];
}
const made = (mode: string, workers = 3, extra: { env?: Record<string, string>; run_id?: () => string; stderr_drain_ms?: number } = {}): Made => {
  const dir = scratch();
  const runId = randomBytes(6).toString("hex");
  const pids: number[] = [];
  const stderr: string[] = [];
  const argvLog = join(dir, "argv.jsonl");
  const controlLog = join(dir, "control.jsonl");
  const host = runRingHost({
    command: process.execPath,
    args: [SCRIPT, "--fixed", "x"],
    workers,
    run_dir: "/the/run",
    env: { ...process.env, MODE: mode, ARGV_LOG: argvLog, CONTROL_LOG: controlLog, ...extra.env },
    run_id: extra.run_id ?? ((): string => runId),
    ...(extra.stderr_drain_ms === undefined ? {} : { stderr_drain_ms: extra.stderr_drain_ms }),
    onStderr: (line) => {
      stderr.push(line);
      if (line.startsWith("pid ")) pids.push(Number(line.slice(4)));
    },
  });
  hosts.push(host);
  return { host, argvLog, controlLog, pids, runId, stderr };
};
const lines = (path: string): string[] => (existsSync(path) ? readFileSync(path, "utf8").split("\n").filter((line) => line !== "") : []);
const events = async (host: { wave: { play(request: WaveRequest): AsyncIterable<WaveEvent> } }, wave: WaveRequest): Promise<WaveEvent[]> => {
  const got: WaveEvent[] = [];
  for await (const event of host.wave.play(wave)) got.push(event);
  return got;
};
/** The records come as their games end: put in plan order, with `done` last, two waves compare byte for byte. */
const inPlanOrder = (got: WaveEvent[]): WaveEvent[] => {
  const at = (event: WaveEvent): number => (event.kind === "record" ? event.record.plan_index : Number.MAX_SAFE_INTEGER);
  expect(got[got.length - 1]?.kind).toBe("done");
  return [...got].sort((a, b) => at(a) - at(b));
};
const alive = (pid: number): boolean => {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
};
/** The ring objects of a run that have a name in /dev/shm: the rings are anonymous memfds, so a run leaves none, whatever happens to its processes. */
const rings = (made_: Made): string[] => readdirSync("/dev/shm").filter((name) => name.startsWith(`areneon-ring-${made_.runId}-`));
const codeOf = async (promise: Promise<unknown>): Promise<RunHostError> => {
  const error = await promise.then(() => undefined, (caught: unknown) => caught);
  expect(error).toBeInstanceOf(RunHostError);
  return error as RunHostError;
};
const gone = async (m: Made): Promise<void> => {
  for (const pid of m.pids) await vi.waitFor(() => expect(alive(pid)).toBe(false));
  await vi.waitFor(() => expect(rings(m)).toEqual([]));
};

/** A full collection: the flag is set from here (the test process is not started with it), and a macrotask is awaited so no frame still holds what the caller dropped. */
const collect = async (): Promise<void> => {
  setFlagsFromString("--expose-gc");
  const gc = runInNewContext("gc") as () => void;
  for (let round = 0; round < 3; round++) {
    await new Promise((resolve) => setTimeout(resolve, 10));
    gc();
  }
};

describe("runRingHost", () => {
  it("keeps nothing of a finished wave reachable: a long session does not grow the heap with every generation", async () => {
    const m = made("ok");
    const played = async (generation: number): Promise<WeakRef<object>[]> => {
      await m.host.begin({ generation, ...pair(generation) });
      return (await events(m.host, request(6, generation))).map((event) => new WeakRef(event));
    };
    const refs = [...(await played(1)), ...(await played(2))];
    expect(refs.length).toBeGreaterThan(10);
    await collect();
    expect(refs.filter((ref) => ref.deref() !== undefined)).toHaveLength(0);
  });

  it("starts one service for the whole run, in control mode with the first pair, and reloads it between the generations", async () => {
    const m = made("ok");
    expect(m.host.wave.environment?.()).toBeUndefined();
    for (const generation of [1, 2, 3]) {
      const served = await m.host.begin({ generation, ...pair(generation) });
      expect(served).toEqual({ preview: digest("preview", pair(generation).preview), battle: digest("battle", pair(generation).battle) });
      expect((await events(m.host, request(4, generation))).map((event) => event.kind)).toEqual(["record", "record", "record", "record", "done"]);
    }
    const starts = lines(m.argvLog).map((line) => JSON.parse(line) as string[]);
    expect(starts).toHaveLength(1);
    const argv = starts[0] as string[];
    const named = (name: string): string => argv[argv.indexOf(name) + 1] as string;
    expect(argv.slice(0, 2)).toEqual(["--fixed", "x"]);
    expect([named("--run-id"), named("--workers"), named("--stdio-base"), named("--run-dir"), named("--parent-pid")]).toEqual([m.runId, "3", "3", "/the/run", String(process.pid)]);
    expect([named("--preview"), named("--battle")]).toEqual([pair(1).preview, pair(1).battle]);
    expect(argv).toContain("--control");
    expect(m.host.wave.environment?.()).toEqual({ workers: 3 });
    expect(lines(m.controlLog).map((line) => JSON.parse(line))).toEqual([1, 2, 3].map((generation) => ({ kind: "reload", generation, ...pair(generation) })));
    await m.host.close();
    expect(lines(m.controlLog).pop()).toBe('{"kind":"stop"}');
    await gone(m);
    expect(existsSync(named("--environment-dir"))).toBe(false);
  });

  it("times each wave to its slowest and to its fastest worker, when a phase log is named", async () => {
    const path = join(scratch(), "phases.jsonl");
    vi.stubEnv("ARENEON_PHASE_LOG", path);
    try {
      const m = made("ok");
      await m.host.begin({ generation: 1, ...pair(1) });
      await events(m.host, request(4));
    } finally {
      vi.unstubAllEnvs();
    }
    const phases = lines(path).map((line) => JSON.parse(line) as { phase: string; process: string; wall_ms: number });
    expect(phases.map((p) => `${p.process} ${p.phase}`)).toEqual(["play wave_first_worker", "play wave"]);
    expect(phases[1]?.wall_ms as number).toBeGreaterThanOrEqual(phases[0]?.wall_ms as number);
  });

  it("ends its phases when the wave fails, so that what comes after it counts as unnamed", async () => {
    const path = join(scratch(), "phases.jsonl");
    vi.stubEnv("ARENEON_PHASE_LOG", path);
    try {
      const m = made("die-at-1");
      await m.host.begin({ generation: 1, ...pair(1) });
      const generationEnded = startWhole("play", "generation");
      await expect(events(m.host, request(4))).rejects.toThrow();
      await new Promise((resolve) => setTimeout(resolve, 400));
      generationEnded();
    } finally {
      vi.unstubAllEnvs();
    }
    const phases = lines(path).map((line) => JSON.parse(line) as { phase: string; wall_ms: number });
    expect(phases.map((p) => p.phase).sort()).toEqual(["generation", "generation_unnamed", "wave", "wave_first_worker"]);
    expect(phases.find((p) => p.phase === "generation_unnamed")?.wall_ms).toBeGreaterThanOrEqual(390);
  });

  it("hands on a record while its worker still plays, and says done last", async () => {
    const m = made("slow-tail");
    await m.host.begin({ generation: 1, ...pair(1) });
    const at: { kind: string; ms: number }[] = [];
    for await (const event of m.host.wave.play(request(6))) at.push({ kind: event.kind, ms: performance.now() });
    expect(at.map((event) => event.kind)).toEqual(["record", "record", "record", "record", "record", "record", "done"]);
    expect((at[6]?.ms as number) - (at[0]?.ms as number)).toBeGreaterThan(300);
  });

  it("lets the workers finish when the caller stops reading, so the next wave has only its own records", async () => {
    const m = made("slow-tail");
    await m.host.begin({ generation: 1, ...pair(1) });
    for await (const event of m.host.wave.play(request(6))) {
      expect(event.kind).toBe("record");
      break;
    }
    await m.host.begin({ generation: 2, ...pair(2) });
    const got = await events(m.host, request(6, 2));
    expect(got.map((event) => (event.kind === "record" ? event.record.plan_index : event.kind)).sort()).toEqual([0, 1, 2, 3, 4, 5, "done"]);
    expect(JSON.stringify(got)).not.toContain('"fake_generation":1');
  });

  /** A reader that holds a line's record as a writer thread does; the fake workers' records are not those of a real game, so nothing is checked. */
  const reading: RecordReader = (line) => {
    const { record } = JSON.parse(Buffer.from(line).toString("utf8")) as { record: ReadRecord };
    return Promise.resolve({ ...record, decided: 0, lists: null, drop: () => undefined, whole: () => record as never });
  };
  const readBy = async (m: Made, wave: WaveRequest, read: RecordReader): Promise<WaveEvent[]> => {
    const got: WaveEvent[] = [];
    for await (const event of m.host.wave.play(wave, read)) got.push(event);
    return got;
  };

  it("hands each record's line to a reader, in memory a thread can share, and says done when the last one is read", async () => {
    const m = made("ok");
    await m.host.begin({ generation: 1, ...pair(1) });
    const here = inPlanOrder(await events(m.host, request(7)));
    let shared = 0;
    const got = await readBy(m, request(7), async (line) => {
      if (line.buffer instanceof SharedArrayBuffer) shared++;
      await new Promise((resolve) => setTimeout(resolve, 30));
      return reading(line);
    });
    expect(shared).toBe(7);
    expect(got.map(({ kind }) => kind)).toEqual([...Array.from({ length: 7 }, () => "read"), "done"]);
    expect(inPlanOrder(got.map((event) => (event.kind === "read" ? { kind: "record", record: event.record.whole() } : event)))).toEqual(here);
  });

  it("ends the run with the rule a line breaks when its reader refuses it, as for a line it reads itself", async () => {
    const m = made("ok");
    await m.host.begin({ generation: 1, ...pair(1) });
    const error = await codeOf(readBy(m, request(6), () => Promise.reject(new WaveHostError("a wave host record is malformed"))));
    expect([error.code, error.message.startsWith("a wave host record is malformed")]).toEqual(["protocol", true]);
    expect(() => m.host.check()).toThrow(RunHostError);
  });

  it("fails the wave and not the run when the reader is lost: the service plays the next wave", async () => {
    const m = made("ok");
    await m.host.begin({ generation: 1, ...pair(1) });
    const lost = new Error("the readers ended");
    let asked = 0;
    await expect(readBy(m, request(6), () => (asked++, Promise.reject(lost)))).rejects.toBe(lost);
    expect(asked).toBeGreaterThan(0);
    m.host.check();
    expect(m.host.lost_in_play).toBe(false);
    await m.host.begin({ generation: 2, ...pair(2) });
    expect(await readBy(m, request(6, 2), reading)).toHaveLength(7);
  });

  it("does not wait for a reader when the caller has stopped reading", async () => {
    const m = made("ok");
    await m.host.begin({ generation: 1, ...pair(1) });
    let first = true;
    for await (const event of m.host.wave.play(request(6), (line) => (first ? ((first = false), reading(line)) : new Promise(() => undefined)))) {
      expect(event.kind).toBe("read");
      break;
    }
    await m.host.begin({ generation: 2, ...pair(2) });
    expect(await readBy(m, request(6, 2), reading)).toHaveLength(7);
  });

  it("cuts lines at any byte, and hands over a last one that was cut off", async () => {
    const text = '{"a":"\u00e9\u2028"}\n\nthird\ncut off';
    const bytes = Buffer.from(text);
    for (const size of [1, 2, 5, bytes.length]) {
      const input = new PassThrough();
      const got: (string | null)[] = [];
      asBytes(input, (line) => void got.push(line === null ? null : Buffer.from(line).toString("utf8")));
      for (let at = 0; at < bytes.length; at += size) input.write(bytes.subarray(at, at + size));
      input.end();
      await new Promise((resolve) => input.once("close", resolve));
      expect(got).toEqual([...text.split("\n"), null]);
    }
  });

  it("plays generations 2 and 3 on the one service as a service started for each generation plays them: the same records, byte for byte", async () => {
    const persistent = made("ok");
    const got: Record<number, WaveEvent[]> = {};
    for (const generation of [1, 2, 3]) {
      await persistent.host.begin({ generation, ...pair(generation) });
      got[generation] = inPlanOrder(await events(persistent.host, request(7, generation)));
    }
    for (const generation of [2, 3]) {
      const dir = scratch();
      const fresh = ringWaveHost({ command: process.execPath, args: [SCRIPT, "--preview", pair(generation).preview, "--battle", pair(generation).battle], workers: 3, env: { ...process.env, MODE: "ok", ARGV_LOG: join(dir, "a") } });
      const reference: WaveEvent[] = [];
      for await (const event of fresh.play(request(7, generation))) reference.push(event);
      expect(JSON.stringify(got[generation])).toBe(JSON.stringify(inPlanOrder(reference)));
      expect(JSON.stringify(got[generation])).toContain(digest("battle", pair(generation).battle).slice(0, 8)); // the records were played with the reloaded weights
    }
    expect(JSON.stringify(got[3])).not.toContain(digest("battle", pair(2).battle));
  });

  it("plays a plan with fewer games than workers on as many workers as it has games, and goes on with all of them", async () => {
    const m = made("ok");
    await m.host.begin({ generation: 1, ...pair(1) });
    // The records are the ones a service started for that plan alone writes, which has a worker per game.
    for (const count of [0, 1, 2]) {
      const got = await events(m.host, request(count));
      const fresh = ringWaveHost({ command: process.execPath, args: [SCRIPT, "--preview", pair(1).preview, "--battle", pair(1).battle], workers: 3, env: { ...process.env, MODE: "ok" } });
      expect(inPlanOrder(got)).toEqual(inPlanOrder(await events({ wave: fresh }, request(count))));
      expect(got.map((event) => event.kind)).toEqual([...Array.from({ length: count }, () => "record"), "done"]);
      await fresh.close();
    }
    expect((await events(m.host, request(3))).map((event) => event.kind)).toEqual(["record", "record", "record", "done"]);
    expect((await events(m.host, request(5))).filter((event) => event.kind === "record")).toHaveLength(5);
  });

  it("fails the run at once when a worker speaks or ends between waves, not at the next wave", async () => {
    for (const [mode, code] of [["stray-at-1", "protocol"], ["worker-exit-at-1", "worker_died"]] as const) {
      const m = made(mode);
      await m.host.begin({ generation: 1, ...pair(1) });
      await events(m.host, request(3, 1));
      await gone(m); // nothing was asked of the host since
      expect((await codeOf(m.host.begin({ generation: 2, ...pair(2) }))).code, mode).toBe(code);
    }
  });

  it("ends the run with a typed error and leaves nothing behind when a reload is refused", async () => {
    const m = made("refuse-at-2");
    await m.host.begin({ generation: 1, ...pair(1) });
    await events(m.host, request(3, 1));
    const error = await codeOf(m.host.begin({ generation: 2, ...pair(2) }));
    expect(error.code).toBe("reload_refused");
    expect(error.message).toContain("an id is refused");
    expect(error).toBeInstanceOf(WaveHostError);
    await gone(m);
    expect((await codeOf(m.host.begin({ generation: 3, ...pair(3) }))).code).toBe("reload_refused"); // the run is over: the same error, no new service
    expect((await codeOf(events(m.host, request(1, 2)))).code).toBe("reload_refused");
    expect(lines(m.argvLog)).toHaveLength(1);
  });

  it("ends the run when the gate of a reload fails and the service exits", async () => {
    const m = made("gate-fails-at-2");
    await m.host.begin({ generation: 1, ...pair(1) });
    const error = await codeOf(m.host.begin({ generation: 2, ...pair(2) }));
    expect(error.code).toBe("reload_refused");
    expect(error.message).toContain("the gate failed");
    await gone(m);
  });

  it("ends the run when the service answers a reload with something it cannot read, or with the wrong generation or digests", async () => {
    const garbage = made("garbage-at-1");
    expect((await codeOf(garbage.host.begin({ generation: 1, ...pair(1) }))).code).toBe("protocol");
    await gone(garbage);
    for (const [mode, reply] of [["wrong-generation", { kind: "reloaded", generation: 9, gate: "full", passed: true, served: { preview: "a".repeat(64), battle: "b".repeat(64) } }], ["not-passed", { kind: "reloaded", generation: 1, gate: "full", passed: false, served: { preview: "a".repeat(64), battle: "b".repeat(64) } }], ["short-digest", { kind: "reloaded", generation: 1, gate: "full", passed: true, served: { preview: "a", battle: "b" } }], ["unknown-kind", { kind: "banana" }], ["not-an-object", 7]] as const) {
      const m = made("ok", 1, { env: { FIXED_REPLY: JSON.stringify(reply) } });
      expect((await codeOf(m.host.begin({ generation: 1, ...pair(1) }))).code, mode).toBe("protocol");
      await gone(m);
    }
  });

  it("fails closed when the service says it failed without being asked, and when it dies between generations or in a wave", async () => {
    const failed = made("unasked-failed-at-1");
    await failed.host.begin({ generation: 1, ...pair(1) });
    expect(failed.host.lost_in_play).toBe(false); // nobody was playing on it
    expect(failed.host.wave.started?.()).toBe(false); // one reload says nothing of the workers
    await vi.waitFor(async () => expect((await codeOf(events(failed.host, request(2)))).code).toBe("service_failed"));
    expect(failed.host.lost_in_play).toBe(true); // but this wave was
    expect((await codeOf(events(failed.host, request(2)))).message).toContain("a forward failed");
    await gone(failed);

    const died = made("die-at-2");
    await died.host.begin({ generation: 1, ...pair(1) });
    await died.host.begin({ generation: 2, ...pair(2) });
    const got: WaveEvent[] = [];
    const error = await codeOf((async () => { for await (const event of died.host.wave.play(request(4, 2))) got.push(event); })());
    expect(error.code).toBe("service_died");
    expect(got).toEqual([]);
    expect(died.host.lost_in_play).toBe(true);
    expect(died.host.wave.started?.()).toBe(true); // it had answered two reloads
    await gone(died);
  });

  it("says that its service ended after a reload it had passed, before a wave is asked for: nothing was in play", async () => {
    const m = made("");
    expect(() => m.host.check()).not.toThrow(); // it has not started one yet
    await m.host.begin({ generation: 1, ...pair(1) });
    expect(() => m.host.check()).not.toThrow();
    process.kill(m.pids[0] as number, "SIGKILL");
    await vi.waitFor(() => expect(() => m.host.check()).toThrow(RunHostError));
    expect(m.host.lost_in_play).toBe(false);
    expect((await codeOf(Promise.resolve().then(() => m.host.check()))).code).toMatch(/service_died|worker_died/);
    await gone(m);
  });

  it("carries the service's stderr tail in the error when the service writes a traceback and exits 1", async () => {
    // The service writes its traceback a moment after its control channel ends. The drain is long, so the test waits for stderr to close, not for a margin of time.
    const m = made("traceback-die-at-1", 3, { stderr_drain_ms: 60_000 });
    const error = await codeOf(m.host.begin({ generation: 1, ...pair(1) }));
    expect(error.code).toBe("service_died");
    expect(error.message).toContain("RuntimeError: CUDA out of memory");
    await gone(m);
  });

  it("carries the service's stderr tail when its exit is seen before the rest of what it wrote", async () => {
    // The drain is long: the host ends it when the left-behind process closes stderr, so the test waits for that event, not for a margin of time.
    const m = made("late-traceback-die-at-1", 3, { stderr_drain_ms: 60_000 });
    const error = await codeOf(m.host.begin({ generation: 1, ...pair(1) }));
    expect(error.code).toBe("service_died");
    expect(error.message).toContain("RuntimeError: CUDA out of memory");
    await gone(m);
  });

  it("still quotes, without any setting, a service that writes its last words most of a second after its end", async () => {
    const m = made("late-traceback-die-at-1", 3, { env: { LATE_S: "0.8" } });
    const error = await codeOf(m.host.begin({ generation: 1, ...pair(1) }));
    expect(error.code).toBe("service_died");
    expect(error.message).toContain("RuntimeError: CUDA out of memory");
    await gone(m);
  });

  it("does not wait longer than the limit for a stderr that never closes", async () => {
    const m = made("held-stderr-die-at-1", 1, { stderr_drain_ms: 300 });
    const began = performance.now();
    const error = await codeOf(m.host.begin({ generation: 1, ...pair(1) }));
    const waited = performance.now() - began;
    const holder = m.pids.at(-1) as number;
    expect(() => process.kill(holder, 0)).not.toThrow(); // it still holds stderr
    process.kill(holder, "SIGKILL");
    expect(error.code).toBe("service_died");
    expect(waited).toBeGreaterThan(290);
    expect(waited).toBeLessThan(30_000); // far below the 600 s the holder lives, far above a slow start
    await gone(m);
  });

  it("leaves no timer behind when the service ends as it was told to: the wait would keep the process alive", async () => {
    const limit = 54_321;
    const set = vi.spyOn(globalThis, "setTimeout");
    const cleared = vi.spyOn(globalThis, "clearTimeout");
    try {
      const m = made("ok", 1, { stderr_drain_ms: limit });
      await m.host.begin({ generation: 1, ...pair(1) });
      await m.host.close();
      await gone(m);
      const waits = (): unknown[] => set.mock.results.filter((_, index) => set.mock.calls[index]?.[1] === limit).map((result) => result.value as unknown);
      await vi.waitFor(() => expect(waits().length).toBeGreaterThan(0));
      await vi.waitFor(() => expect(cleared.mock.calls.map(([timer]) => timer as unknown)).toEqual(expect.arrayContaining(waits())));
    } finally {
      set.mockRestore();
      cleared.mockRestore();
    }
  });

  it("refuses a call at once while it waits for the rest of what a dead service wrote", async () => {
    // The drain is long: the host ends it when the left-behind process closes stderr, so the test waits for that event, not for a margin of time.
    const m = made("late-traceback-die-at-1", 3, { stderr_drain_ms: 60_000 });
    const first = codeOf(m.host.begin({ generation: 1, ...pair(1) }));
    // The service is gone, its traceback is not yet written: a call fails at once, for the run has no service.
    const refused = await vi.waitFor(async () => {
      const error = await codeOf((async () => { for await (const _ of m.host.wave.play(request(4, 2))) void _; })());
      expect(error.code).toBe("service_died");
      return error;
    }, { timeout: 5000, interval: 20 });
    expect(refused.code).toBe("service_died");
    expect(m.host.lost_in_play).toBe(true); // the attempt that asked for that wave fails
    expect((await first).message).toContain("RuntimeError: CUDA out of memory");
    expect(m.host.lost_in_play).toBe(true); // and the end of the wait takes none of it back
    await gone(m);
  });

  it("fails closed when a worker dies in a wave, before it was asked and between generations", async () => {
    const m = made("worker-crash-at-2");
    await m.host.begin({ generation: 1, ...pair(1) });
    await events(m.host, request(6, 1));
    await m.host.begin({ generation: 2, ...pair(2) });
    const got: WaveEvent[] = [];
    const error = await codeOf((async () => { for await (const event of m.host.wave.play(request(6, 2))) got.push(event); })());
    expect(error.code).toBe("worker_died");
    // Records of the failed wave may have been handed on, but never its done line: the caller discards them.
    expect(got.every((event) => event.kind === "record")).toBe(true);
    await gone(m);
    expect((await codeOf(m.host.begin({ generation: 3, ...pair(3) }))).code).toBe("worker_died");
  });

  it("never writes the control channel while a wave is playing or a reload is waiting, and ends a wave in play without a stop", async () => {
    const m = made("ok", 2, { env: { DELAY_MS: "600" } });
    await m.host.begin({ generation: 1, ...pair(1) });
    const playing = events(m.host, request(4, 1));
    await vi.waitFor(() => undefined);
    expect((await codeOf(m.host.begin({ generation: 2, ...pair(2) }))).code).toBe("busy");
    expect((await codeOf(events(m.host, request(1, 1)))).code).toBe("busy"); // a second wave on the same workers
    expect((await playing).map((event) => event.kind)).toEqual(["record", "record", "record", "record", "done"]);
    expect(lines(m.controlLog)).toHaveLength(1); // only the reload of generation 1
    const again = codeOf(events(m.host, request(4, 1)));
    await new Promise((resolve) => setTimeout(resolve, 100));
    await m.host.close();
    expect((await again).code).toMatch(/service_died|closed/);
    expect(lines(m.controlLog).some((line) => line.includes("stop"))).toBe(false); // killed, not told to stop, while a wave was in play
    await gone(m);

    const waiting = made("hang", 1);
    const reload = codeOf(waiting.host.begin({ generation: 1, ...pair(1) }));
    await vi.waitFor(() => expect(lines(waiting.controlLog)).toHaveLength(1));
    expect((await codeOf(waiting.host.begin({ generation: 2, ...pair(2) }))).code).toBe("busy");
    expect((await codeOf(events(waiting.host, request(1)))).code).toBe("busy");
    expect(lines(waiting.controlLog)).toHaveLength(1);
    await waiting.host.close();
    expect((await reload).code).toBe("closed");
    await gone(waiting);
  });

  it("refuses work after close, closes twice harmlessly and removes a service it started early when no generation takes it", async () => {
    const m = made("ok");
    m.host.warm({ preview: pair(1).preview, battle: pair(1).battle });
    m.host.warm({ preview: pair(1).preview, battle: pair(1).battle }); // a second warm starts nothing more
    await vi.waitFor(() => expect(m.pids).toHaveLength(1));
    expect(lines(m.argvLog)).toHaveLength(1);
    await m.host.close();
    await m.host.close();
    await gone(m);
    expect((await codeOf(m.host.begin({ generation: 1, ...pair(1) }))).code).toBe("closed");
    expect((await codeOf(events(m.host, request(1)))).code).toBe("closed");
    m.host.warm({ preview: pair(1).preview, battle: pair(1).battle }); // nothing starts after the end
    expect(lines(m.argvLog)).toHaveLength(1);
  });

  it("takes the service started early for the first generation", async () => {
    const m = made("ok");
    m.host.warm({ preview: pair(1).preview, battle: pair(1).battle });
    await m.host.begin({ generation: 1, ...pair(1) });
    expect((await events(m.host, request(3))).map((event) => event.kind)).toEqual(["record", "record", "record", "done"]);
    expect(lines(m.argvLog)).toHaveLength(1);
  });

  it("names a service that cannot be started, a bad run id and a bad worker count", async () => {
    const missing = runRingHost({ command: "/nonexistent/areneon-inference-service", workers: 2, run_dir: "/r" });
    hosts.push(missing);
    expect((await codeOf(missing.begin({ generation: 1, ...pair(1) }))).code).toBe("start");
    missing.warm({ preview: pair(1).preview, battle: pair(1).battle }); // a failed early start is left to the first generation
    const refused = runRingHost({ command: "bad\0command", workers: 1, run_dir: "/r" });
    refused.warm({ preview: pair(1).preview, battle: pair(1).battle });
    expect((await codeOf(refused.begin({ generation: 1, ...pair(1) }))).code).toBe("start");
    const badId = made("ok", 1, { run_id: () => "NOT HEX" });
    expect((await codeOf(badId.host.begin({ generation: 1, ...pair(1) }))).message).toMatch(/lowercase hex/);
    for (const workers of [0, 1.5, -2]) expect(() => runRingHost({ command: "x", workers, run_dir: "/r" })).toThrow(/at least one worker/);
    const crashed = made("crash", 2, { stderr_drain_ms: 60_000 }); // as above: its last words are read whole, however slow the machine
    const error = await codeOf(crashed.host.begin({ generation: 1, ...pair(1) }));
    expect(error.code).toBe("service_died");
    expect(error.message).toContain("a worker could not map its ring"); // the service's last words
  });

  it("starts with the process environment and directory when none are given", async () => {
    const dir = scratch();
    const host = runRingHost({ command: process.execPath, args: [SCRIPT], workers: 1, run_dir: "/r", cwd: process.cwd(), env: { ...process.env, MODE: "ok", ARGV_LOG: join(dir, "a") } });
    hosts.push(host);
    await host.begin({ generation: 1, ...pair(1) });
    expect((await events(host, request(1))).map((event) => event.kind)).toEqual(["record", "done"]);
  });

  it("leaves no service, ring object or scratch directory when the process holding the host is signalled in a wave", async () => {
    for (const [name, number] of [["SIGTERM", 15], ["SIGINT", 2], ["SIGHUP", 1]] as const) {
      const runId = randomBytes(6).toString("hex");
      const child = spawn(process.execPath, [SIGNALLED], { stdio: ["ignore", "pipe", "inherit"], env: { ...process.env, RUN_ID: runId } });
      let out = "";
      child.stdout.on("data", (chunk: Buffer) => (out += chunk.toString()));
      const exited = new Promise<number | null>((resolve) => child.on("exit", resolve));
      await vi.waitFor(() => expect(out).toContain("ready"), { timeout: 30_000 });
      const pid = Number(/pid (\d+)/.exec(out)?.[1]);
      const scratchDir = /dir (\S+)/.exec(out)?.[1] as string;
      expect(existsSync(scratchDir)).toBe(true);
      child.kill(name);
      expect(await exited, name).toBe(128 + number);
      await vi.waitFor(() => expect(alive(pid)).toBe(false));
      expect(existsSync(scratchDir)).toBe(false);
      expect(readdirSync("/dev/shm").filter((name) => name.startsWith(`areneon-ring-${runId}-`))).toEqual([]);
    }
  }, 120_000);
});
