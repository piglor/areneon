import { describe, expect, it } from "vitest";
import { DEFAULT_NATIVE_THREADS, NativeCommandError, nativeServerCommand } from "../src/index.ts";

const input = { repoRoot: "/repo", python: "/py/python3", module: "/m", data: "/d", format: "gen9x" };

describe("the native server command", () => {
  it("always sets RAYON_NUM_THREADS, to one thread unless a run says otherwise, and names only the module path besides", () => {
    expect(DEFAULT_NATIVE_THREADS).toBe(1);
    const command = nativeServerCommand(input);
    expect(command).toEqual({ bin: "/py/python3", prefix: ["/repo/packages/native-engine-bridge/python/battle_server.py"], dex: "/d/format/gen9x.json", env: { PYTHONPATH: "/m", RAYON_NUM_THREADS: "1" } });
    expect(nativeServerCommand({ ...input, threads: 3 }).env).toEqual({ PYTHONPATH: "/m", RAYON_NUM_THREADS: "3" });
    expect(nativeServerCommand({ ...input, threads: undefined }).env?.RAYON_NUM_THREADS).toBe("1");
  });
  it("refuses a thread count that is not a whole number of at least one", () => {
    for (const threads of [0, -1, 1.5, Number.NaN]) expect(() => nativeServerCommand({ ...input, threads })).toThrow(NativeCommandError);
  });
});
