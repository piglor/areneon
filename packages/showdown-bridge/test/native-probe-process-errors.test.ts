import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it, vi } from "vitest";

// Reading fails with something other than "nothing yet": the process is closed and the error is the transport's.
vi.mock("node:fs", async (original) => {
  const fs = await original<typeof import("node:fs")>();
  return { ...fs, readSync: vi.fn(fs.readSync) };
});
vi.mock("node:child_process", async (original) => {
  const processes = await original<typeof import("node:child_process")>();
  return { ...processes, spawn: vi.fn(processes.spawn) };
});
const { spawn } = await import("node:child_process");
const { readSync } = await import("node:fs");
const { NativeProbeError, NativeProbeProcess } = await import("../src/native-probe-process.ts");

const FAKE = fileURLToPath(new URL("./support/fake-native-probe.mjs", import.meta.url));
afterEach(() => vi.mocked(readSync).mockClear());

describe("what the child writes to stderr", () => {
  it("goes to this process's, and is dropped for a quiet command", () => {
    process.env.FAKE_MODE = "plain";
    for (const [command, stderr] of [[{}, "inherit"], [{ quiet: true }, "ignore"]] as const) {
      const p = new NativeProbeProcess({ bin: FAKE, dex: "unused", ...command });
      p.request(Buffer.from(JSON.stringify({ op: "counts" })));
      p.close();
      expect(vi.mocked(spawn).mock.lastCall?.[2]).toMatchObject({ stdio: ["ignore", "ignore", stderr] });
    }
    delete process.env.FAKE_MODE;
  });
});

describe("a read that fails", () => {
  it("ends the request with the pipe's error code", () => {
    process.env.FAKE_MODE = "plain";
    const p = new NativeProbeProcess({ bin: FAKE, dex: "unused" });
    vi.mocked(readSync).mockImplementationOnce(() => {
      throw Object.assign(new Error("io"), { code: "EIO" });
    });
    expect(() => p.request(Buffer.from(JSON.stringify({ op: "counts" })))).toThrow(NativeProbeError);
    expect(p.alive).toBe(false);
    delete process.env.FAKE_MODE;
  });
});
