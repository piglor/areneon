// The phase split per decision (M-C slice 8, #1539): stages to the five phases, microseconds per decision, `other` as the rest of the host CPU.
import { readFileSync } from "node:fs";
import { type ThroughputRecord, ratesOf, voidReasonsOf } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { microsPerDecision, PHASES, renderPhaseSplit, splitOf, STAGE_PHASE } from "../../src/throughput/phase-split.ts";

const VALID = new URL("../../../../fixtures/contracts/v1/throughput-record/valid/", import.meta.url);
const load = (name: string): ThroughputRecord => JSON.parse(readFileSync(new URL(name, VALID), "utf8")) as ThroughputRecord;
const finish = (record: ThroughputRecord): ThroughputRecord => {
  record.void_reasons = voidReasonsOf(record);
  record.valid = record.void_reasons.length === 0;
  record.rates = ratesOf(record);
  return record;
};
const variant = (run: string, change: (r: ThroughputRecord) => void): ThroughputRecord => {
  const copy = structuredClone(load("showdown-idle-4-processes.json"));
  copy.run_id = run;
  change(copy);
  return finish(copy);
};

describe("microsPerDecision", () => {
  it("is the truncated microseconds per decision, and 0 for no decision", () => {
    expect(microsPerDecision(300_000, 10_800)).toBe(27_777);
    expect(microsPerDecision(5, 0)).toBe(0);
  });
});

describe("STAGE_PHASE", () => {
  it("maps only to the five phases", () => {
    expect(PHASES).toEqual(["engine", "probes", "reducer_encoder", "policy", "sampler"]);
    for (const phase of Object.values(STAGE_PHASE)) expect(PHASES).toContain(phase);
  });
});

describe("splitOf", () => {
  it("sums the stages into their phases, leaves a phase without a stage null and puts the rest of the host CPU in other", () => {
    const split = splitOf(load("showdown-idle-4-processes.json"));
    expect(split.decisions).toBe(10_800);
    expect(split.total_ms).toBe(1_520_000);
    expect(split.phases).toEqual([
      { phase: "engine", ms: 300_000 }, // engine_step + legal_mask
      { phase: "probes", ms: 520_000 },
      { phase: "reducer_encoder", ms: 130_000 }, // observation + policy_encode
      { phase: "policy", ms: 110_000 },
      { phase: "sampler", ms: null },
    ]);
    expect(split.other_ms).toBe(460_000);
    expect(split.unmapped).toEqual([]);
  });

  it("names a stage no phase takes and counts its time in other; other never goes below 0", () => {
    const odd = variant("odd", (r) => {
      r.report.stages = [{ name: "mystery", ms: 7 }, { name: "policy", ms: 9_999_999 }];
    });
    const split = splitOf(odd);
    expect(split.unmapped).toEqual(["mystery"]);
    expect(split.other_ms).toBe(0);
  });
});

describe("renderPhaseSplit", () => {
  it("says so when no record is valid", () => {
    expect(renderPhaseSplit([])).toContain("no valid records");
    expect(renderPhaseSplit([variant("v", (r) => { r.cpu.total_ms = 0; })])).toContain("no valid records");
  });

  it("lists microseconds per decision per phase and the CPU by role, with n/a for a phase the arm does not report", () => {
    const text = renderPhaseSplit([load("showdown-idle-4-processes.json")]);
    expect(text).toContain("| arm | valid runs | decisions per host-core-hour | engine | probes | reducer and encoder | policy | sampler | other | total |");
    expect(text).toContain("| 27,777 | 48,148 | 12,037 | 10,185 | n/a | 42,592 | 140,740 |");
    expect(text).toContain("| arm | game_process | policy_worker |");
    expect(text).toContain("| showdown game_processes=4,policy_workers=1 | 111,111 | 27,777 |");
    expect(text).not.toContain("NON-IDLE");
  });

  it("takes the median over the valid runs of an arm, leaves void runs out, lists unmapped stages and labels a non-idle profile", () => {
    const a = variant("a", () => undefined);
    const b = variant("b", (r) => { r.report.stages = [...r.report.stages, { name: "zeta", ms: 1 }]; r.conditions.mode = "non-idle"; });
    const c = variant("c", (r) => { r.report.stages = r.report.stages.map((s) => (s.name === "features" ? { ...s, ms: 1_040_000 } : s)); });
    const void_ = variant("d", (r) => { r.window.exit_code = 3; });
    const text = renderPhaseSplit([a, b, c, void_]);
    expect(void_.valid).toBe(false);
    expect(text).toContain("| 3 |"); // three valid runs of the arm
    expect(text).toContain("| 48,148 |"); // the median of 48,148 (a, b) and 96,296 (c)
    expect(text).toContain("Stages no phase takes (their time is in other): showdown game_processes=4,policy_workers=1: zeta.");
    expect(text).toContain("**NON-IDLE**");
  });

  it("shows an arm's roles as n/a for the arm that has none of them", () => {
    const gpu = load("gpu-arm-with-steady-rate.json");
    const text = renderPhaseSplit([load("showdown-idle-4-processes.json"), gpu]);
    expect(text).toContain("| arm | game_process | host | policy_worker |");
    expect(text).toContain("| gpu games_in_flight=4096 | n/a | 89 | n/a |");
  });
});
