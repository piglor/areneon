// The ADR-034 wave host over fake service and worker scripts: the arguments the service is started with, the request each worker is dealt, the merged answer,
// and every way the service or a worker can end, none of which lets a record out.
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it, vi } from "vitest";
import { WaveHostError, type WaveEvent, type WaveRequest } from "../src/native-wave-host.ts";
import { ringWaveHost } from "../src/native-wave-ring.ts";
import { splitWaveRequest } from "../src/native-wave-request.ts";
import { requestOf, selfEntry } from "./support/wave-pool.ts";

const SCRIPT = fileURLToPath(new URL("./support/fake-ring-service.ts", import.meta.url));
const dirs: string[] = [];
afterEach(() => {
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});
const request = (count: number, threads = 4): WaveRequest => requestOf(Array.from({ length: count }, (_, game) => selfEntry(game)), undefined, threads);
const logFile = (): string => {
  const dir = mkdtempSync(join(tmpdir(), "ring-host-test-"));
  dirs.push(dir);
  return join(dir, "argv.jsonl");
};
const hostFor = (mode: string, workers: number, extra: { log?: string; onStderr?: (line: string) => void; run_id?: () => string } = {}) =>
  ringWaveHost({ command: process.execPath, args: [SCRIPT, "--fixed", "x"], workers, env: { ...process.env, MODE: mode, ...(extra.log === undefined ? {} : { ARGV_LOG: extra.log }) }, ...(extra.onStderr === undefined ? {} : { onStderr: extra.onStderr }), ...(extra.run_id === undefined ? {} : { run_id: extra.run_id }) });
const events = async (host: ReturnType<typeof ringWaveHost>, wave: WaveRequest = request(5)): Promise<WaveEvent[]> => {
  const got: WaveEvent[] = [];
  for await (const event of host.play(wave)) got.push(event);
  return got;
};
const alive = (pid: number): boolean => {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
};

describe("splitWaveRequest", () => {
  it("deals the entries round-robin in plan order, each share with the teams it uses and its part of the threads", () => {
    const shares = splitWaveRequest(request(5, 7), 2);
    expect(shares.map((share) => share.entries.map((e) => e.game))).toEqual([[0, 2, 4], [1, 3]]);
    expect(shares.map((share) => share.threads)).toEqual([3, 3]);
    for (const share of shares) expect(share.teams.map((t) => t.index)).toEqual([...new Set(share.entries.flatMap((e) => [e.teams.p1, e.teams.p2]))].sort((a, b) => a - b));
    expect(shares[0]?.attempt).toBe(1);
    const limited = splitWaveRequest({ ...request(4), max_turns: 60 }, 2);
    expect(limited.map((share) => share.max_turns)).toEqual([60, 60]);
    expect(shares.map((share) => share.max_turns)).toEqual([undefined, undefined]);
    expect(splitWaveRequest(request(3, 1), 3).map((share) => share.threads)).toEqual([1, 1, 1]);
  });

  it("is the request itself for one shard, an empty request for its one shard, and refuses any other count", () => {
    const whole = request(3);
    expect(splitWaveRequest(whole, 1)).toEqual([whole]);
    const empty = request(0);
    expect(splitWaveRequest(empty, 1)).toEqual([empty]);
    for (const bad of [0, -1, 1.5, 4]) expect(() => splitWaveRequest(whole, bad)).toThrow(/shards/);
    expect(() => splitWaveRequest(empty, 2)).toThrow(/shards/);
  });
});

describe("ringWaveHost", () => {
  it("starts the service with the fixed arguments, a ring run id, the workers and the driver's pipes, and answers the merged wave", async () => {
    const log = logFile();
    const got = await events(hostFor("stages", 2, { log, run_id: () => "ab12" }));
    const argv = JSON.parse(readFileSync(log, "utf8").trim()) as string[];
    expect(argv.slice(0, 2)).toEqual(["--fixed", "x"]);
    const named = (name: string): string => argv[argv.indexOf(name) + 1] as string;
    expect(named("--run-id")).toBe("ab12");
    expect(named("--workers")).toBe("2");
    expect(named("--stdio-base")).toBe("3");
    expect(existsSync(named("--environment-dir"))).toBe(false); // removed at the end
    const games = got.filter((e): e is Extract<WaveEvent, { kind: "record" }> => e.kind === "record").map((e) => e.record.plan_index);
    expect([...games].sort()).toEqual([0, 1, 2, 3, 4]);
    expect(games.slice(0, 3)).toEqual([0, 2, 4]); // worker 0's share first
    const done = got[got.length - 1] as Extract<WaveEvent, { kind: "done" }>;
    expect(done).toEqual({ kind: "done", games: 5, stats: { cycles: 4 }, stages: { engine_ns: 2, reducer_encoder_ns: 4, policy_ns: 6, sampler_ns: 8 } });
    expect(got.filter((e) => e.kind === "done")).toHaveLength(1);
  });

  it("merges the workers' seat reports into the one done line", async () => {
    const got = await events(hostFor("reports", 2));
    expect(got[got.length - 1]).toEqual({ kind: "done", games: 5, seat_reports: [] });
  });

  it("uses one worker per game when the plan is shorter than the workers, and none beyond that without a stage report", async () => {
    const log = logFile();
    const got = await events(hostFor("ok", 8, { log }), request(2));
    expect(JSON.parse(readFileSync(log, "utf8").trim())).toContain("2");
    expect(got.map((e) => e.kind)).toEqual(["record", "record", "done"]);
    expect(got[2]).toEqual({ kind: "done", games: 2 });
    expect((await events(hostFor("ok", 1), request(0))).map((e) => e.kind)).toEqual(["done"]);
  });

  it("gives the service's stderr to onStderr and refuses a bad run id or worker count", async () => {
    const lines: string[] = [];
    await events(hostFor("ok", 1, { onStderr: (line) => lines.push(line) }), request(1));
    expect(lines).toEqual([]);
    await expect(events(hostFor("ok", 1, { run_id: () => "NOT-HEX" }))).rejects.toThrow(/run id/);
    for (const workers of [0, 1.5, -2]) expect(() => hostFor("ok", workers)).toThrow(/at least one worker/);
  });

  it("ends with a rule and no record when a worker dies, the service fails, or either is killed", async () => {
    const got: WaveEvent[] = [];
    await expect(
      (async () => {
        for await (const event of hostFor("worker-one-crashes", 2).play(request(4))) got.push(event);
      })(),
    ).rejects.toThrow(WaveHostError);
    expect(got).toEqual([]); // worker 0 finished, worker 1 did not: nothing of the wave left the host
    await expect(events(hostFor("crash", 2))).rejects.toThrow(/without its done line/);
    await expect(events(hostFor("service-fail", 2))).rejects.toThrow(/inference service exited with code 1/);
    await expect(events(hostFor("service-crash", 2))).rejects.toThrow(/without its done line[\s\S]*stderr of the service and its workers[\s\S]*a worker could not map its ring/);
    await expect(events(hostFor("service-signal", 2))).rejects.toThrow(WaveHostError);
    await expect(events(hostFor("signal", 2))).rejects.toThrow(WaveHostError);
  });

  it("ends with a rule when a worker speaks after its done line, miscounts, or the service dies after a clean wave", async () => {
    await expect(events(hostFor("afterdone", 1), request(2))).rejects.toThrow(/after its done line/);
    await expect(events(hostFor("wrongcount", 2))).rejects.toThrow(/game count is not its share/);
    await expect(events(hostFor("service-late-signal", 2))).rejects.toThrow(/stopped by signal SIGKILL/);
  });

  it("starts the service in the given directory with the process environment when none is given, and refuses an argument the system cannot pass", async () => {
    const lines: string[] = [];
    const plain = ringWaveHost({ command: process.execPath, args: [SCRIPT], workers: 1, cwd: process.cwd(), onStderr: (line) => lines.push(line) });
    expect((await events(plain, request(1))).map((e) => e.kind)).toEqual(["record", "done"]);
    await expect(events(ringWaveHost({ command: "bad\0command", workers: 1 }))).rejects.toThrow();
  });

  it("kills a service that outlives its failed workers, after giving it a moment to say why", async () => {
    const pids: number[] = [];
    await expect(events(hostFor("linger", 2, { onStderr: (line) => pids.push(Number(line.replace("pid ", ""))) }))).rejects.toThrow(WaveHostError);
    await vi.waitFor(() => expect(pids.length).toBe(1), { timeout: 3000 });
    for (const pid of pids) await vi.waitFor(() => expect(alive(pid)).toBe(false), { timeout: 3000 });
  });

  it("ends with a rule when a worker's line is unreadable or its count is not its share", async () => {
    await expect(events(hostFor("garbage", 2))).rejects.toThrow(/not JSON/);
    await expect(events(hostFor("unknown", 2))).rejects.toThrow(/unknown kind/);
  });

  it("ends with a rule when the service cannot be started", async () => {
    await expect(events(ringWaveHost({ command: "/nonexistent/areneon-inference-service", workers: 2 }))).rejects.toThrow(/could not be started/);
  });

  it("kills the service on close and when its consumer leaves", async () => {
    const pids: number[] = [];
    const host = hostFor("service-hang", 2, { onStderr: (line) => pids.push(Number(line.replace("pid ", ""))) });
    const pending = events(host);
    await vi.waitFor(() => expect(pids.length).toBe(1), { timeout: 3000 });
    await host.close();
    await expect(pending).rejects.toThrow(WaveHostError);
    for (const pid of pids) await vi.waitFor(() => expect(alive(pid)).toBe(false), { timeout: 3000 });
    const early = hostFor("ok", 2).play(request(4))[Symbol.asyncIterator]();
    expect(((await early.next()).value as WaveEvent).kind).toBe("record");
    await early.return?.();
  });

  describe("warm", () => {
    const launches = (log: string): string[][] => (existsSync(log) ? readFileSync(log, "utf8").trim().split("\n").filter((line) => line !== "").map((line) => JSON.parse(line) as string[]) : []);
    const directoryOf = (argv: string[]): string => argv[argv.indexOf("--environment-dir") + 1] as string;

    it("starts the service before the plan arrives and plays on that one service", async () => {
      const log = logFile();
      const host = hostFor("ok", 2, { log });
      host.warm?.();
      await vi.waitFor(() => expect(launches(log).length).toBe(1));
      host.warm?.(); // a second warm starts nothing more
      expect((await events(host, request(5))).map((e) => e.kind)).toEqual(["record", "record", "record", "record", "record", "done"]);
      expect(launches(log).length).toBe(1);
      expect(launches(log)[0]).toContain("2");
      expect(existsSync(directoryOf(launches(log)[0] as string[]))).toBe(false);
    });

    it("replaces a service whose size the plan cannot use, and starts one when none was warmed", async () => {
      const log = logFile();
      const host = hostFor("ok", 3, { log });
      host.warm?.();
      await vi.waitFor(() => expect(launches(log).length).toBe(1));
      expect((await events(host, request(2))).map((e) => e.kind)).toEqual(["record", "record", "done"]);
      const runs = launches(log);
      expect(runs.map((argv) => argv[argv.indexOf("--workers") + 1])).toEqual(["3", "2"]);
      for (const argv of runs) await vi.waitFor(() => expect(existsSync(directoryOf(argv))).toBe(false));
    });

    it("kills a warmed service and removes its directory when no play takes it", async () => {
      const log = logFile();
      const pids: number[] = [];
      const host = hostFor("service-hang", 2, { log, onStderr: (line) => pids.push(Number(line.replace("pid ", ""))) });
      host.warm?.();
      await vi.waitFor(() => expect(pids.length).toBe(1));
      const directory = directoryOf(launches(log)[0] as string[]);
      expect(existsSync(directory)).toBe(true);
      await host.close();
      for (const pid of pids) await vi.waitFor(() => expect(alive(pid)).toBe(false));
      expect(existsSync(directory)).toBe(false);
      await host.close(); // closing twice is harmless
    });

    it("fails the play with the service's own message and leaves nothing behind", async () => {
      const log = logFile();
      const host = hostFor("service-crash", 2, { log });
      host.warm?.();
      await expect(events(host)).rejects.toThrow(/ended without its done line; stderr of the service and its workers[^]*could not map its ring/);
      await vi.waitFor(() => expect(existsSync(directoryOf(launches(log)[0] as string[]))).toBe(false));
    });

    it("leaves a service that cannot be started to the play, which names it", async () => {
      const bad = ringWaveHost({ command: "/nonexistent/areneon-inference-service", workers: 2 });
      bad.warm?.();
      await expect(events(bad)).rejects.toThrow(/could not be started/);
      const refused = ringWaveHost({ command: "bad\0command", workers: 1 });
      refused.warm?.();
      await expect(events(refused)).rejects.toThrow();
      const id = ringWaveHost({ command: process.execPath, args: [SCRIPT], workers: 1, run_id: () => "NOT HEX" });
      id.warm?.();
      await expect(events(id)).rejects.toThrow(/lowercase hex/);
    });
  });
});
