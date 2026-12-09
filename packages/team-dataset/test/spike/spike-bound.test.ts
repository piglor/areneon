// Spike S1 (#1629): the K-A bound calculator and the frozen gate file. Spike branch only, never merged to main.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { BoundError, boundOf, GateError, gateHash, parseGate, parseInputs, renderReport } from "../../scripts/spike-bound.ts";

const REPO = new URL("../../../..", import.meta.url).pathname;
const gateJson = (): Record<string, unknown> => JSON.parse(readFileSync(`${REPO}config/spike/gate.json`, "utf8"));
const gate = parseGate(gateJson());

type L = { value: number; source: string; basis: string };
const m = (value: number, source = "P-Rust"): L => ({ value, source, basis: "measured" });
const est = (value: number, source = "N-bound"): L => ({ value, source, basis: "estimated" });
// All measured: arm N from P-Rust, t_q from slice zero, t_step from M0.
const measured = (r: number, fp: number, fs: number, fo: number, tq: number, ts: number) => ({
  schema_version: 1,
  r_n_per_s: m(r),
  f_probe_ppm: m(fp),
  f_step_ppm: m(fs),
  f_obs_ppm: m(fo),
  t_q_ns: m(tq, "slice-zero"),
  t_step_ns: m(ts, "M0"),
});

describe("fixed vectors (hand computed, t_fwd = 39,820 ns from the 25,113/s pipeline cap)", () => {
  it("device-bound: both ceilings equal D_S / R_N and the branch is stop", () => {
    const out = boundOf(parseInputs(measured(8000, 400000, 100000, 200000, 10000, 20000)), gate);
    expect(out.device_ns_per_decision).toBe(69820);
    expect(out.device_bound_per_s).toBe(14322);
    expect(out.host_bound_narrow_per_s).toBe(16000);
    expect(out.host_bound_w_per_s).toBe(26666);
    expect(out.narrow_ceiling_ppm).toBe(1_790_250);
    expect(out.w_ceiling_ppm).toBe(1_790_250);
    expect(out.final).toBe(true);
    expect(out.branch).toBe("stop");
  });
  it("host-bound narrow passes at 2.5x: branch narrow", () => {
    const out = boundOf(parseInputs(measured(6000, 450000, 150000, 250000, 8000, 12000)), gate);
    expect(out.device_bound_per_s).toBe(16716);
    expect(out.host_bound_narrow_per_s).toBe(15000);
    expect(out.narrow_ceiling_ppm).toBe(2_500_000);
    expect(out.branch).toBe("narrow");
  });
  it("only W reaches 2x: branch W", () => {
    const out = boundOf(parseInputs(measured(6000, 300000, 100000, 400000, 8000, 12000)), gate);
    expect(out.narrow_ceiling_ppm).toBe(1_666_666);
    expect(out.host_bound_w_per_s).toBe(30000);
    expect(out.w_ceiling_ppm).toBe(2_786_000);
    expect(out.branch).toBe("W");
  });
  it("probes-only variant uses t_fwd + t_q and the f_probe share alone", () => {
    const out = boundOf(parseInputs(measured(6000, 600000, 100000, 100000, 8000, 12000)), gate);
    // H = 6000e6 / 400000 = 15000; D = 1e9 / (39820 + 8000) = 20912 -> 2_500_000
    expect(out.probes_only_ceiling_ppm).toBe(2_500_000);
    expect(out.probes_only_candidate).toBe(true);
  });
});

describe("negative control: a split that must kill", () => {
  it("R_N above half the shared cap (14,000/s) kills even with a host share of 95%", () => {
    const out = boundOf(parseInputs(measured(14000, 600000, 300000, 50000, 1000, 1000)), gate);
    expect(out.host_bound_narrow_per_s).toBe(140000);
    expect(out.device_bound_per_s).toBe(23912);
    expect(out.narrow_ceiling_ppm).toBe(1_708_000);
    expect(out.w_ceiling_ppm).toBe(1_708_000);
    expect(out.branch).toBe("stop");
    expect(out.final).toBe(true);
  });
  it("the same split is not kept alive by raising f: the device cap binds", () => {
    const out = boundOf(parseInputs(measured(14000, 700000, 250000, 40000, 1000, 1000)), gate);
    expect(out.branch).toBe("stop");
  });
});

describe("estimated inputs", () => {
  const estimated = {
    schema_version: 1,
    r_n_per_s: est(6000),
    f_probe_ppm: est(450000),
    f_step_ppm: est(150000),
    f_obs_ppm: est(250000),
    t_q_ns: est(8000, "estimate"),
    t_step_ns: est(12000, "estimate"),
  };
  it("computes an indicative branch but pauses and states every estimate", () => {
    const out = boundOf(parseInputs(estimated), gate);
    expect(out.final).toBe(false);
    expect(out.branch).toBe("pause");
    expect(out.indicative_branch).toBe("narrow");
    expect(out.estimated_inputs).toEqual(["r_n_per_s", "f_probe_ppm", "f_step_ppm", "f_obs_ppm", "t_q_ns", "t_step_ns"]);
    expect(out.verdict).toMatch(/^none: estimate/);
  });
  it("refuses a final verdict on estimated f", () => {
    expect(() => boundOf(parseInputs(estimated), gate, { requireFinal: true })).toThrow(BoundError);
    expect(() => boundOf(parseInputs(estimated), gate, { requireFinal: true })).toThrow(/f_probe_ppm.*estimated/);
  });
  it("refuses a final verdict when only f_step is estimated", () => {
    const input = { ...measured(6000, 450000, 150000, 250000, 8000, 12000), f_step_ppm: est(150000) };
    expect(() => boundOf(parseInputs(input), gate, { requireFinal: true })).toThrow(/f_step_ppm/);
  });
  it("refuses a final verdict on f measured only on P-MB (interim, NOT arm N)", () => {
    const input = { ...measured(6000, 450000, 150000, 250000, 8000, 12000), f_probe_ppm: m(450000, "P-MB") };
    const out = boundOf(parseInputs(input), gate);
    expect(out.final).toBe(false);
    expect(out.branch).toBe("pause");
    expect(() => boundOf(parseInputs(input), gate, { requireFinal: true })).toThrow(/P-MB/);
  });
  it("needs a measured t_q, and an estimated t_step only at the pessimistic bound", () => {
    const tq = { ...measured(6000, 450000, 150000, 250000, 8000, 12000), t_q_ns: est(8000, "estimate") };
    expect(() => boundOf(parseInputs(tq), gate, { requireFinal: true })).toThrow(/t_q_ns/);
    const lo = { ...measured(6000, 450000, 150000, 250000, 8000, 12000), t_step_ns: est(12000, "estimate") };
    expect(() => boundOf(parseInputs(lo), gate, { requireFinal: true })).toThrow(/t_step_ns/);
    const hi = { ...measured(6000, 450000, 150000, 250000, 8000, 12000), t_step_ns: est(30000, "estimate") };
    const out = boundOf(parseInputs(hi), gate, { requireFinal: true });
    expect(out.final).toBe(true);
    expect(out.estimated_inputs).toEqual(["t_step_ns"]);
  });
  it("refuses a final verdict on an estimated R_N", () => {
    const input = { ...measured(6000, 450000, 150000, 250000, 8000, 12000), r_n_per_s: est(6000) };
    expect(() => boundOf(parseInputs(input), gate, { requireFinal: true })).toThrow(/r_n_per_s/);
  });
  it("the report names the label on every input and the estimate warning", () => {
    const text = renderReport(boundOf(parseInputs(estimated), gate));
    expect(text).toContain("f_probe_ppm = 450000 [N-bound, estimated]");
    expect(text).toContain("ESTIMATE");
  });
  it("the report of a final verdict carries no estimate warning", () => {
    const text = renderReport(boundOf(parseInputs(measured(6000, 450000, 150000, 250000, 8000, 12000)), gate, { requireFinal: true }));
    expect(text).toContain("FINAL");
    expect(text).not.toContain("ESTIMATE");
  });
});

describe("input refusal", () => {
  const base = () => measured(8000, 400000, 100000, 200000, 10000, 20000);
  it("refuses a non-integer value", () => {
    expect(() => parseInputs({ ...base(), r_n_per_s: m(8000.5) })).toThrow(/integer/);
    expect(() => parseInputs({ ...base(), f_probe_ppm: m(0.4) })).toThrow(/integer/);
  });
  it("refuses an unknown field, at the top and inside an input", () => {
    expect(() => parseInputs({ ...base(), extra: 1 })).toThrow(/unknown field/);
    expect(() => parseInputs({ ...base(), t_q_ns: { ...m(1, "slice-zero"), note: "x" } })).toThrow(/unknown field/);
  });
  it("refuses a missing field, an unknown source and a wrong schema_version", () => {
    const { t_q_ns: _drop, ...rest } = base();
    expect(() => parseInputs(rest)).toThrow(/missing/);
    expect(() => parseInputs({ ...base(), r_n_per_s: m(8000, "guess") })).toThrow(/source/);
    expect(() => parseInputs({ ...base(), schema_version: 2 })).toThrow(/schema_version/);
    expect(() => parseInputs(7)).toThrow(/object/);
  });
  it("refuses a bad basis, a measured N-bound and an estimated measurement source", () => {
    expect(() => parseInputs({ ...base(), r_n_per_s: { value: 1, source: "P-Rust", basis: "guessed" } })).toThrow(/basis/);
    expect(() => parseInputs({ ...base(), f_probe_ppm: m(1, "N-bound") })).toThrow(/N-bound.*estimated/);
    expect(() => parseInputs({ ...base(), t_q_ns: m(1, "estimate") })).toThrow(/estimate.*estimated/);
  });
  it("refuses ppm outside 0..1,000,000, a zero rate, a zero time and a host share of 100%", () => {
    expect(() => parseInputs({ ...base(), f_probe_ppm: m(1_000_001) })).toThrow(/ppm/);
    expect(() => parseInputs({ ...base(), f_step_ppm: m(-1) })).toThrow(/ppm/);
    expect(() => parseInputs({ ...base(), r_n_per_s: m(0) })).toThrow(/positive/);
    expect(() => parseInputs({ ...base(), t_step_ns: m(0, "M0") })).toThrow(/positive/);
    expect(() => boundOf(parseInputs(measured(8000, 600000, 400000, 0, 1, 1)), gate)).toThrow(/host share/);
    expect(() => boundOf(parseInputs(measured(8000, 300000, 300000, 400000, 1, 1)), gate)).toThrow(/host share/);
  });
});

describe("the frozen gate file", () => {
  it("parses, and holds the rule of the design", () => {
    expect(gate.throughput.min_ratio_ppm).toBe(2_000_000);
    expect(gate.throughput.rounds_per_arm).toBe(3);
    expect(gate.throughput.worst_slice_over_best_n_ppm).toBe(1_800_000);
    expect(gate.caps.thread_cap).toBe(24);
    expect(gate.caps.t_fwd_ns).toBe(Math.round(1e9 / gate.caps.shared_pipeline_decisions_per_s));
    expect(gate.fidelity.min_steps_per_interaction_class).toBe(200);
    expect(gate.kill_criteria.map((k) => k.id)).toEqual(["K-A", "K-B", "K-C", "K-D", "K-E", "K-F", "K-G", "K-H"]);
    expect(gate.result_classes.map((r) => r.id)).toEqual(["fail", "candidate", "candidate_extrapolated", "candidate_not_extrapolable"]);
  });
  it("leaves every slot frozen before M0 null until frozen", () => {
    const f = gate.frozen_before_m0;
    expect([f.e_hash, f.slice_v1_dataset_hash, f.slice_v1_pool_hash, f.plan_hash]).toEqual([null, null, null, null]);
    expect(Object.values(f.arm_n)).toEqual([null, null, null, null]);
    expect(Object.values(f.arm_s)).toEqual([null, null, null, null]);
  });
  it("pins the RFC 8785 JCS SHA-256 (a change is a new gate revision)", () => {
    expect(gateHash(gateJson())).toBe("2240a443942e3f264b4654bdac66ede37ce0ef576abb3b2d26672003bbbde5de");
  });
  it("hashes the JCS bytes, so key order and whitespace do not matter, and a frozen slot changes the hash", () => {
    const g = gateJson();
    const reordered = Object.fromEntries(Object.entries(g).reverse());
    expect(gateHash(reordered)).toBe(gateHash(g));
    const frozen = JSON.parse(JSON.stringify(g));
    frozen.frozen_before_m0.e_hash = "ab".repeat(32);
    expect(parseGate(frozen).frozen_before_m0.e_hash).toBe("ab".repeat(32));
    expect(gateHash(frozen)).not.toBe(gateHash(g));
  });
  it("refuses an unknown field, at the top, nested and inside a list entry", () => {
    expect(() => parseGate({ ...gateJson(), extra: 1 })).toThrow(GateError);
    const nested = gateJson() as { caps: Record<string, unknown> };
    nested.caps.extra = 1;
    expect(() => parseGate(nested)).toThrow(/unknown field/);
    const listed = gateJson() as { kill_criteria: Record<string, unknown>[] };
    Object.assign(listed.kill_criteria[0] ?? {}, { surprise: 1 });
    expect(() => parseGate(listed)).toThrow(/unknown field/);
  });
  it("refuses a non-integer number, a float ratio and a missing field", () => {
    const f = gateJson() as { throughput: Record<string, unknown> };
    f.throughput.min_ratio_ppm = 2.0000001;
    expect(() => parseGate(f)).toThrow(/integer/);
    const g = gateJson() as { throughput: Record<string, unknown> };
    delete g.throughput.rounds_per_arm;
    expect(() => parseGate(g)).toThrow(/missing/);
  });
  it("refuses null outside a frozen slot, a wrong type and a bad hash slot", () => {
    const a = gateJson() as { caps: Record<string, unknown> };
    a.caps.thread_cap = null;
    expect(() => parseGate(a)).toThrow(/integer/);
    const b = gateJson() as { caps: Record<string, unknown> };
    b.caps.tf32 = "no";
    expect(() => parseGate(b)).toThrow(/boolean/);
    const c = gateJson() as { frozen_before_m0: Record<string, unknown> };
    c.frozen_before_m0.e_hash = "not-a-hash";
    expect(() => parseGate(c)).toThrow(/sha256/);
    const d = gateJson() as { frozen_before_m0: { arm_n: Record<string, unknown> } };
    d.frozen_before_m0.arm_n.threads = 1.5;
    expect(() => parseGate(d)).toThrow(/integer/);
    expect(() => parseGate([])).toThrow(/object/);
  });
});
