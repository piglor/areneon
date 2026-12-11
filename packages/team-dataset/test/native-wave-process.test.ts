// The wave host as a child process (ADR-032 section 1): the request on stdin, JSON lines on stdout, and every way the child can end.
import { fileURLToPath } from "node:url";
import type { GamePlan } from "@areneon/showdown-bridge";
import { describe, expect, it, vi } from "vitest";
import { WaveHostError, type WaveEvent, type WaveRequest } from "../src/native-wave-host.ts";
import { processWaveHost } from "../src/native-wave-process.ts";
import { recordFor } from "./support/fake-wave-host.ts";

const SCRIPT = fileURLToPath(new URL("./support/fake-wave-process.ts", import.meta.url));
const request = (count: number): WaveRequest => ({
  generation: 1,
  attempt: 1,
  ledger_hash: "ledger",
  policy_id: "policy:x",
  threads: 2,
  entries: Array.from({ length: count }, (_, game) => ({ game, seed: `sodium,${String(game).padStart(32, "0")}`, teams: { p1: 0, p2: 1 } }) as unknown as GamePlan),
});
const hostFor = (mode: string, extra: { onStderr?: (line: string) => void } = {}) =>
  processWaveHost({ command: process.execPath, args: [SCRIPT], env: { ...process.env, MODE: mode }, cwd: process.cwd(), ...(extra.onStderr === undefined ? {} : { onStderr: extra.onStderr }) });
const alive = (pid: number): boolean => {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
};
const events = async (host: ReturnType<typeof processWaveHost>, count = 2): Promise<WaveEvent[]> => {
  const got: WaveEvent[] = [];
  for await (const event of host.play(request(count))) got.push(event);
  return got;
};

describe("processWaveHost", () => {
  it("sends the request and reads the answer line by line", async () => {
    const got = await events(hostFor("ok"));
    expect(got.map((e) => e.kind)).toEqual(["record", "record", "done"]);
    const first = got[0] as Extract<WaveEvent, { kind: "record" }>;
    expect(first.record).toEqual(recordFor((request(2).entries[0] as GamePlan), { attempt: 1, ledger_hash: "ledger" }));
  });

  it("gives the child's stderr to onStderr, and drops it when there is none", async () => {
    const lines: string[] = [];
    await events(hostFor("stderr", { onStderr: (line) => lines.push(line) }));
    expect(lines).toEqual(["a line on stderr"]);
    expect((await events(hostFor("stderr"))).length).toBe(3);
  });

  it("ends with a rule when the child exits with a code or a signal", async () => {
    const got: WaveEvent[] = [];
    await expect(
      (async () => {
        for await (const event of hostFor("crash").play(request(2))) got.push(event);
      })(),
    ).rejects.toThrow(/exited with code 3/);
    expect(got.map((e) => e.kind)).toEqual(["record"]);
    await expect(events(hostFor("signal"))).rejects.toThrow(/stopped by signal SIGKILL/);
  });

  it("ends with a rule when a line is not JSON or not a wave event", async () => {
    await expect(events(hostFor("garbage"))).rejects.toThrow(/not JSON/);
    await expect(events(hostFor("unknown"))).rejects.toThrow(/unknown kind/);
  });

  it("ends with a rule when the child cannot be started", async () => {
    await expect(events(processWaveHost({ command: "/nonexistent/areneon-wave-host" }))).rejects.toThrow(/could not be started/);
  });

  it("kills the child when its consumer stops early, and on close", async () => {
    const pids: number[] = [];
    const host = hostFor("hang", { onStderr: (line) => pids.push(Number(line.replace("pid ", ""))) });
    const first = host.play(request(2))[Symbol.asyncIterator]();
    expect(((await first.next()).value as WaveEvent).kind).toBe("record");
    await first.return?.();
    const again = host.play(request(2))[Symbol.asyncIterator]();
    await again.next();
    const pending = again.next();
    await host.close();
    await expect(pending).rejects.toThrow(WaveHostError);
    await vi.waitFor(() => expect(pids.length).toBe(2));
    for (const pid of pids) await vi.waitFor(() => expect(alive(pid)).toBe(false));
  });

  it("starts the child with the environment of the caller when none is given", async () => {
    expect((await events(processWaveHost({ command: process.execPath, args: [SCRIPT] }))).map((e) => e.kind)).toEqual(["record", "record", "done"]);
  });
});
