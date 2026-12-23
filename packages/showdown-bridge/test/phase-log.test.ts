// Start-up phase marks of a Node process: one JSON line per phase in the file ARENEON_PHASE_LOG names, nothing at all when it names none.
import { mkdtempSync, readFileSync, existsSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { PHASE_LOG_ENV, phased, phasedAsync, recordPhase, recordStarted, startPhase } from "../src/phase-log.ts";

const lines = (path: string): Record<string, unknown>[] => readFileSync(path, "utf8").trim().split("\n").map((l) => JSON.parse(l) as Record<string, unknown>);

describe("phase marks", () => {
  it("append one line per phase, whole milliseconds, and return what the phase returns", () => {
    const path = join(mkdtempSync(join(tmpdir(), "phase-")), "phases.jsonl");
    const env = { [PHASE_LOG_ENV]: path };
    expect(phased("play", "pool_load", () => 42, env)).toBe(42);
    recordPhase("play", "extra", 3.7, -2, env);
    recordStarted("play", "start", env);
    recordStarted("play", undefined, env);
    const got = lines(path);
    expect(got.map((l) => [l.process, l.phase])).toEqual([["play", "pool_load"], ["play", "extra"], ["play", "start"], ["play", "start"]]);
    expect(got[1]).toEqual({ cpu_ms: 3, phase: "extra", process: "play", wall_ms: 0 });
    expect(got.every((l) => Object.keys(l).join(",") === "cpu_ms,phase,process,wall_ms" && Number.isInteger(l.cpu_ms) && Number.isInteger(l.wall_ms))).toBe(true);
    expect(got[2]?.cpu_ms as number).toBeGreaterThan(0);
  });

  it("write the line when the phase throws, and never throw for a file that cannot be written", () => {
    const path = join(mkdtempSync(join(tmpdir(), "phase-")), "phases.jsonl");
    expect(() => phased("play", "boom", () => { throw new Error("x"); }, { [PHASE_LOG_ENV]: path })).toThrow("x");
    expect(lines(path)[0]?.phase).toBe("boom");
    expect(() => recordPhase("play", "lost", 1, 1, { [PHASE_LOG_ENV]: join(path, "not-a-dir", "f") })).not.toThrow();
  });

  it("time awaited work, also when phases overlap or the work fails, one line each", async () => {
    const path = join(mkdtempSync(join(tmpdir(), "phase-")), "phases.jsonl");
    const env = { [PHASE_LOG_ENV]: path };
    const end = startPhase("play", "wave", env);
    expect(await phasedAsync("play", "writing", async () => { await new Promise((resolve) => setTimeout(resolve, 20)); return 7; }, env)).toBe(7);
    await expect(phasedAsync("play", "shadow", () => Promise.reject(new Error("x")), env)).rejects.toThrow("x");
    end();
    end();
    const got = lines(path);
    expect(got.map((l) => l.phase)).toEqual(["writing", "shadow", "wave"]);
    expect(got[2]?.wall_ms as number).toBeGreaterThanOrEqual(got[0]?.wall_ms as number);
    expect(got[0]?.wall_ms as number).toBeGreaterThanOrEqual(15);
    startPhase("play", "off", {})();
    expect(lines(path)).toHaveLength(3);
  });

  it("are off when the variable is unset or empty: the function runs and nothing is written", () => {
    const dir = mkdtempSync(join(tmpdir(), "phase-"));
    expect(phased("play", "x", () => "ran", {})).toBe("ran");
    expect(phased("play", "x", () => "ran", { [PHASE_LOG_ENV]: "" })).toBe("ran");
    recordPhase("play", "x", 1, 1, {});
    recordStarted("play", "start", {});
    expect(existsSync(join(dir, "phases.jsonl"))).toBe(false);
    expect(phased("play", "x", () => "default env")).toBe("default env");
  });
});
