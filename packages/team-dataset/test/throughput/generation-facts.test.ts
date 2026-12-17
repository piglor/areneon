// The facts and checks of a window of generations: read from files and the environment, one check each, a refusal that names every failed rule.
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { argAfter, GenerationRefusal, generationChecks, readCheckpointPair, readGenerationFacts, readLastCommitted, requireGenerationFacts } from "../../src/throughput/generation-facts.ts";
import { readWindowPlan, type WindowPlanV4 } from "../../src/throughput/mc-window.ts";
import { writeGeneration, windowDir } from "./generation-fixture.ts";

const repo = new URL("../../../../", import.meta.url).pathname;
const plan = readWindowPlan(readFileSync(join(repo, "config/throughput/mc-window-generations.json"), "utf8")) as WindowPlanV4;
const facts = (w: ReturnType<typeof windowDir>, env: Record<string, string>, over: { a?: number; b?: number; runDir?: string | undefined; plan?: WindowPlanV4 } = {}) =>
  readGenerationFacts({ plan: over.plan ?? plan, config: w.config, repoRoot: repo, env, runDir: "runDir" in over ? over.runDir : w.runDir, a: over.a ?? 1, b: over.b ?? 2 });

describe("argAfter", () => {
  it("reads a flag's value, spaced or with =", () => {
    expect(argAfter(["x", "--f", "v"], "--f")).toBe("v");
    expect(argAfter(["x", "--f=v"], "--f")).toBe("v");
    expect(argAfter(["x"], "--f")).toBeUndefined();
  });
});

describe("readGenerationFacts", () => {
  it("reads the checkpoint records, the command in force and the seat configuration it names", () => {
    const w = windowDir();
    const f = facts(w, { ARENEON_WAVE_SERVICE_COMMAND: w.service });
    expect(f.a?.preview).toMatchObject({ role: "preview", lineage_id: "lineage-1", stored: true });
    expect(f.command).toContain("areneon_ml.native_play.service");
    expect(f.seat_config).toMatchObject({ shadow_rate_ppm: 100000 });
    expect(generationChecks(plan, f).every((c) => c.ok)).toBe(true);
    expect(() => requireGenerationFacts(plan, f)).not.toThrow();
  });
  it("takes the wave host's command for a plan with no workers, and is null for a command that is unset, not JSON or not a list of strings", () => {
    const w = windowDir();
    const none = { ...plan, native_workers: 0 };
    expect(facts(w, { ARENEON_WAVE_HOST_COMMAND: w.host, ARENEON_WAVE_SERVICE_COMMAND: "[]" }, { plan: none }).command?.[0]).toBe(process.execPath);
    for (const value of [undefined, "nope", "[]", "[1]", "{}"]) expect(facts(w, value === undefined ? {} : { ARENEON_WAVE_SERVICE_COMMAND: value }).command, String(value)).toBeNull();
  });
  it("has no seat configuration when the command names none or the file is not JSON, and no pair without a run directory", () => {
    const w = windowDir();
    expect(facts(w, { ARENEON_WAVE_SERVICE_COMMAND: JSON.stringify(["a", "areneon_ml.native_play.service"]) }).seat_config).toBeNull();
    writeFileSync(w.seat, "not json");
    expect(facts(w, { ARENEON_WAVE_SERVICE_COMMAND: w.service }).seat_config).toBeNull();
    const f = facts(w, { ARENEON_WAVE_SERVICE_COMMAND: w.service }, { runDir: undefined });
    expect([f.a, f.b]).toEqual([null, null]);
  });
  it("reads a record that is not an object or has no fields as missing", () => {
    const w = windowDir();
    writeFileSync(join(w.runDir, "generations", "g000001", "records", "preview.json"), "[]");
    writeFileSync(join(w.runDir, "generations", "g000001", "records", "battle.json"), JSON.stringify({ checkpoint_id: 1 }));
    expect(readCheckpointPair(w.runDir, 1)).toEqual({ generation: 1, preview: null, battle: null });
  });
});

describe("the config the checkpoints were made under", () => {
  it("is held to the hash of the --config given: a config of another hash, or none, fails the checkpoints rule", () => {
    const w = windowDir();
    const env = { ARENEON_WAVE_SERVICE_COMMAND: w.service };
    expect(generationChecks(plan, facts(w, env))[0]?.ok).toBe(true);
    writeFileSync(w.config, JSON.stringify({ generation: { games: 1501 } }));
    expect(generationChecks(plan, facts(w, env))[0]?.detail).toMatch(/run_config_hash is not the hash of the --config/);
    rmSync(w.config);
    expect(facts(w, env).config_hash).toBeNull();
    expect(generationChecks(plan, facts(w, env))[0]?.detail).toMatch(/give --config/);
    expect(readLastCommitted(w.runDir)).toBe(2);
    mkdirSync(join(w.runDir, "generations", ".g000009.partial"));
    mkdirSync(join(w.runDir, "generations", "g000005"));
    expect(readLastCommitted(w.runDir)).toBe(5);
    expect(readLastCommitted(join(w.dir, "nothing"))).toBe(0);
  });
});

describe("generationChecks", () => {
  const failing = (w: ReturnType<typeof windowDir>, env: Record<string, string>, over = {}): Record<string, string> =>
    Object.fromEntries(generationChecks(plan, facts(w, env, over)).filter((c) => !c.ok).map((c) => [c.name, c.detail]));
  it("names the missing facts when none were collected", () => {
    const failed = generationChecks(plan, undefined).filter((c) => !c.ok).map((c) => c.name);
    expect(failed).toEqual(["checkpoints", "seat shadow", "service slots", "service command"]);
    const w = windowDir();
    expect(failing(w, {})["seat shadow"]).toMatch(/inference service command is not set/);
    expect(generationChecks({ ...plan, native_workers: 0 }, undefined)[1]?.detail).toMatch(/wave host command is not set/);
  });
  it("refuses a record of another role, a malformed checkpoint id and two generations that are one", () => {
    const w = windowDir();
    const env = { ARENEON_WAVE_SERVICE_COMMAND: w.service };
    writeGeneration(w.runDir, 2, { preview: "c".repeat(64), battle: "d".repeat(64) }, { role: "battle" });
    expect(failing(w, env).checkpoints).toMatch(/another role/);
    writeGeneration(w.runDir, 2, { preview: "xyz", battle: "d".repeat(64) });
    expect(failing(w, env).checkpoints).toMatch(/64 lowercase hex/);
    expect(failing(w, env, { b: 1 }).checkpoints).toMatch(/one generation/);
  });
  it("refuses a different run config and a missing record", () => {
    const w = windowDir();
    const env = { ARENEON_WAVE_SERVICE_COMMAND: w.service };
    writeGeneration(w.runDir, 2, { preview: "c".repeat(64), battle: "d".repeat(64) }, { configHash: "f".repeat(64) });
    expect(failing(w, env).checkpoints).toMatch(/not of one lineage and run config/);
    writeGeneration(w.runDir, 2, { preview: "c".repeat(64), battle: "d".repeat(64) });
    rmSync(join(w.runDir, "generations", "g000002", "records", "battle.json"));
    expect(failing(w, env).checkpoints).toMatch(/no readable battle checkpoint record/);
  });
  it("holds the service command's --slots to the plan's service_slots: absent, another count, repeated or unreadable is refused", () => {
    const w = windowDir();
    expect(plan.service_slots).toBe(512);
    const command = (...slots: string[]): Record<string, string> => ({ ARENEON_WAVE_SERVICE_COMMAND: JSON.stringify(["a", "areneon_ml.native_play.service", ...slots, "--damage-aware-config", w.seat]) });
    expect(failing(w, { ARENEON_WAVE_SERVICE_COMMAND: w.service })["service slots"]).toBeUndefined();
    expect(failing(w, command("--slots", "512"))["service slots"]).toBeUndefined();
    expect(failing(w, command("--slots=512"))["service slots"]).toBeUndefined();
    expect(failing(w, command())["service slots"]).toMatch(/no --slots.*512/);
    expect(failing(w, command("--slots", "64"))["service slots"]).toMatch(/--slots 64.*512/);
    expect(failing(w, command("--slots=256"))["service slots"]).toMatch(/--slots 256.*512/);
    expect(failing(w, command("--slots", "512", "--slots", "64"))["service slots"]).toMatch(/more than once/);
    expect(failing(w, command("--slots", "many"))["service slots"]).toMatch(/--slots many/);
    expect(failing(w, {})["service slots"]).toMatch(/not set/);
    expect(() => requireGenerationFacts(plan, facts(w, command("--slots", "64")))).toThrow(/service slots: .*512/);
  });
  it("needs no --slots from a plan without workers: the wave host has no service", () => {
    const w = windowDir();
    const none = { ...plan, native_workers: 0 };
    expect(generationChecks(none, facts(w, { ARENEON_WAVE_HOST_COMMAND: w.host }, { plan: none })).find((c) => c.name === "service slots")).toMatchObject({ ok: true });
  });
  it("refuses a command that names a checkpoint by flag, by =, or by a bare id; and the refusal lists every failed rule", () => {
    const w = windowDir();
    for (const arg of ["--preview", "--battle=x"]) {
      expect(failing(w, { ARENEON_WAVE_SERVICE_COMMAND: JSON.stringify(["a", arg, "--damage-aware-config", w.seat]) })["service command"], arg).toMatch(/names a checkpoint/);
    }
    expect(failing(w, { ARENEON_WAVE_SERVICE_COMMAND: JSON.stringify(["a", "--run-id", "f".repeat(64), "--damage-aware-config", w.seat]) })["service command"]).toBeUndefined();
    writeFileSync(w.seat, JSON.stringify({}));
    const refusal = ((): Error => {
      try {
        requireGenerationFacts(plan, facts(w, { ARENEON_WAVE_SERVICE_COMMAND: JSON.stringify(["a", "--preview", "x", "--damage-aware-config", w.seat]) }, { b: 1 }));
      } catch (error) {
        return error as Error;
      }
      throw new Error("not refused");
    })();
    expect(refusal).toBeInstanceOf(GenerationRefusal);
    expect(refusal.message).toMatch(/checkpoints: .*; seat shadow: .*; service command: /);
  });
});
