// Spike S, ticket S1 (#1629, parent #1505): the K-A bound calculator and the loader of the frozen gate `config/spike/gate.json`
// (SPIKE-S r4 sections 1, 2.8, 3 and 3.5). SPIKE BRANCH ONLY: this file is never merged to main (AGENTS.md).
//
//   node packages/team-dataset/scripts/spike-bound.ts --current                  the estimates of design section 6.1, three cases, labelled
//   node packages/team-dataset/scripts/spike-bound.ts --inputs FILE [--final] [--json]
//   node packages/team-dataset/scripts/spike-bound.ts --hash                     RFC 8785 JCS SHA-256 of the gate file
//        [--gate FILE]
//
// K-A: host bound of the narrow slice H_S = R_N / (1 - f_probe - f_step); device bound D_S = 1 / (t_fwd + t_step + t_q), with the
// shared fp32 forward t_fwd = 1 / 25,113 s (the #1585 pipeline figure, the full device cost and not the forward alone). The narrow
// ceiling is min(H_S, D_S) / R_N; option W's is min(H_W, D_S) / R_N where W also moves the observation off the host (f_obs).
// Every input carries its provenance (P-MB, P-Rust, M-C, N-bound; slice-zero or M0 for the device times) and a basis (measured or
// estimated). The calculator states every estimate and REFUSES a final verdict on an estimated f (design section 3.5: S3 and S5 do
// not start on an estimated f). Integers only (rates per second, ppm, nanoseconds); an unknown or non-integer field is refused.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { type Json, jcs } from "@areneon/differential";

export class BoundError extends Error {
  override name = "BoundError";
}
export class GateError extends Error {
  override name = "GateError";
}

const PPM = 1_000_000;
const NS = 1_000_000_000;

// ---------------------------------------------------------------------------------------------------------------------------------
// A tiny closed-shape checker: every key is known, every number is a safe integer, null only where the shape says so.
// A list is a one-element array; a function picks the shape from the value (the kill criteria carry thresholds by id).
type Shape = "int" | "int?" | "str" | "bool" | "hash?" | [Shape] | ((value: unknown) => Shape) | { [key: string]: Shape };

function check(value: unknown, shape: Shape, path: string, fail: (message: string) => Error): void {
  if (typeof shape === "function") return check(value, shape(value), path, fail);
  if (shape === "int") {
    if (typeof value !== "number" || !Number.isSafeInteger(value)) throw fail(`${path}: must be an integer`);
  } else if (shape === "int?") {
    if (value !== null && (typeof value !== "number" || !Number.isSafeInteger(value))) throw fail(`${path}: must be an integer or null`);
  } else if (shape === "str") {
    if (typeof value !== "string") throw fail(`${path}: must be a string`);
  } else if (shape === "bool") {
    if (typeof value !== "boolean") throw fail(`${path}: must be a boolean`);
  } else if (shape === "hash?") {
    if (value !== null && (typeof value !== "string" || !/^[0-9a-f]{64}$/.test(value))) throw fail(`${path}: must be a sha256 hex or null`);
  } else if (Array.isArray(shape)) {
    if (!Array.isArray(value)) throw fail(`${path}: must be a list`);
    value.forEach((item, i) => check(item, shape[0], `${path}[${i}]`, fail));
  } else {
    if (value === null || typeof value !== "object" || Array.isArray(value)) throw fail(`${path}: must be an object`);
    const keys = shape as { [key: string]: Shape };
    for (const key of Object.keys(value)) if (!(key in keys)) throw fail(`${path}.${key}: unknown field`);
    for (const key of Object.keys(keys)) {
      if (!(key in value)) throw fail(`${path}.${key}: missing`);
      check((value as Record<string, unknown>)[key], keys[key] as Shape, `${path}.${key}`, fail);
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// The gate file.
export interface Gate {
  schema_version: number;
  gate_revision: number;
  spike: string;
  parent_issue: number;
  design: string;
  data_class: string;
  throughput: { unit: string; window: string; min_ratio_ppm: number; rounds_per_arm: number; aggregate: string; interleaved: boolean; worst_slice_over_best_n_ppm: number; plan_games: number; seats: string; full_decisions_only: boolean };
  caps: { thread_cap: number; thread_cap_source: string; precision: string; tf32: boolean; policy_bucket_rows: number; shared_pipeline_decisions_per_s: number; t_fwd_ns: number; shared_cap_source: string };
  bound: { t_step_pessimistic_ns: number; min_ceiling_ppm: number };
  fidelity: Record<string, number | string | string[]>;
  audit: Record<string, number | boolean>;
  privacy: Record<string, boolean>;
  kill_criteria: { id: string }[];
  result_classes: { id: string; condition: string }[];
  frozen_before_m0: { arm_n: ArmSlots; arm_s: ArmSlots; e_hash: string | null; slice_v1_dataset_hash: string | null; slice_v1_pool_hash: string | null; plan_hash: string | null };
}
interface ArmSlots {
  games_in_flight: number | null;
  wave_size: number | null;
  threads: number | null;
  shards: number | null;
}

const ARM: Shape = { games_in_flight: "int?", wave_size: "int?", threads: "int?", shards: "int?" };
const CRITERION_EXTRAS: Record<string, { [key: string]: Shape }> = {
  "K-D": { min_distinct_teams: "int", draws: "int", max_bespoke_entities: "int" },
  "K-E": { max_footprint_mib: "int" },
  "K-G": { max_fix_days: "int" },
  "K-H": { max_abstention_ppm: "int" },
};
const CRITERION_BASE: { [key: string]: Shape } = { id: "str", when: "str", trigger: "str", action: "str" };
const CRITERION: Shape = (value) => {
  const id = (value as { id?: unknown } | null)?.id;
  return typeof id === "string" && id in CRITERION_EXTRAS ? { ...CRITERION_BASE, ...CRITERION_EXTRAS[id] } : CRITERION_BASE;
};
const GATE_SHAPE: Shape = {
  schema_version: "int",
  gate_revision: "int",
  spike: "str",
  parent_issue: "int",
  design: "str",
  data_class: "str",
  throughput: { unit: "str", window: "str", min_ratio_ppm: "int", rounds_per_arm: "int", aggregate: "str", interleaved: "bool", worst_slice_over_best_n_ppm: "int", plan_games: "int", seats: "str", full_decisions_only: "bool" },
  caps: { thread_cap: "int", thread_cap_source: "str", precision: "str", tf32: "bool", policy_bucket_rows: "int", shared_pipeline_decisions_per_s: "int", t_fwd_ns: "int", shared_cap_source: "str" },
  bound: { t_step_pessimistic_ns: "int", min_ceiling_ppm: "int" },
  fidelity: {
    tier: "str", battles: "int", max_differences: "int", min_steps_per_entity: "int", min_steps_per_pair: "int", pair_min_rate_per_turn_ppm: "int",
    min_steps_per_interaction_class: "int", interaction_classes: ["str"], probe_min_distinct_answered_queries: "int", probe_min_move_outcome_answers: "int",
    probe_min_per_entity: "int", probe_min_per_pair: "int", max_fix_rounds: "int", full_tier_battles: "int", rule_of_three_bound_ppm: "int",
  },
  audit: { shadow_sample_fraction_ppm: "int", shadow_sample_min_games: "int", divergence_voids_round: "bool", timed: "bool" },
  privacy: { canary_required: "bool", invariance_required: "bool", negative_controls_required: "bool" },
  kill_criteria: [CRITERION],
  result_classes: [{ id: "str", condition: "str" }],
  frozen_before_m0: { arm_n: ARM, arm_s: ARM, e_hash: "hash?", slice_v1_dataset_hash: "hash?", slice_v1_pool_hash: "hash?", plan_hash: "hash?" },
};

/** Validate the gate file against the closed shape and return it typed. */
export function parseGate(raw: unknown): Gate {
  check(raw, GATE_SHAPE, "gate", (message) => new GateError(`gate: ${message}`));
  return raw as Gate;
}

/** Hex SHA-256 of the RFC 8785 JCS bytes of the gate (key order and whitespace do not matter). Validates first. */
export function gateHash(raw: unknown): string {
  parseGate(raw);
  return createHash("sha256").update(jcs(raw as Json)).digest("hex");
}

// ---------------------------------------------------------------------------------------------------------------------------------
// The inputs: each a value with its provenance and basis.
export type Source = "P-MB" | "P-Rust" | "M-C" | "N-bound" | "slice-zero" | "M0" | "estimate";
export type Basis = "measured" | "estimated";
export interface Labelled {
  value: number;
  source: Source;
  basis: Basis;
}
export interface Inputs {
  r_n_per_s: Labelled;
  f_probe_ppm: Labelled;
  f_step_ppm: Labelled;
  f_obs_ppm: Labelled;
  t_q_ns: Labelled;
  t_step_ns: Labelled;
}
type Field = keyof Inputs;
const FIELDS: Field[] = ["r_n_per_s", "f_probe_ppm", "f_step_ppm", "f_obs_ppm", "t_q_ns", "t_step_ns"];
const ARM_SOURCES: Source[] = ["P-MB", "P-Rust", "M-C", "N-bound"];
const ALLOWED: Record<Field, Source[]> = {
  r_n_per_s: ARM_SOURCES,
  f_probe_ppm: ARM_SOURCES,
  f_step_ppm: ARM_SOURCES,
  f_obs_ppm: ARM_SOURCES,
  t_q_ns: ["slice-zero", "estimate"],
  t_step_ns: ["M0", "estimate"],
};
const ESTIMATE_ONLY: Source[] = ["N-bound", "estimate"];

/** Validate the input file: closed, integers only, every provenance consistent with its basis. */
export function parseInputs(raw: unknown): Inputs {
  const fail = (message: string) => new BoundError(`inputs: ${message}`);
  const labelled: Shape = { value: "int", source: "str", basis: "str" };
  check(raw, { schema_version: "int", ...Object.fromEntries(FIELDS.map((f) => [f, labelled])) }, "inputs", fail);
  const doc = raw as Record<string, unknown>;
  if (doc.schema_version !== 1) throw fail("schema_version must be 1");
  for (const field of FIELDS) {
    const item = doc[field] as Labelled;
    if (!ALLOWED[field].includes(item.source)) throw fail(`${field}: source must be one of ${ALLOWED[field].join(", ")}`);
    if (item.basis !== "measured" && item.basis !== "estimated") throw fail(`${field}: basis must be measured or estimated`);
    if (ESTIMATE_ONLY.includes(item.source) && item.basis !== "estimated") throw fail(`${field}: source ${item.source} is an estimate and must be labelled estimated`);
    if (field.endsWith("_ppm") && (item.value < 0 || item.value > PPM)) throw fail(`${field}: ppm must be within 0 and ${PPM}`);
    if (!field.endsWith("_ppm") && item.value <= 0) throw fail(`${field}: must be positive`);
  }
  return doc as unknown as Inputs;
}

// ---------------------------------------------------------------------------------------------------------------------------------
export type Branch = "pause" | "narrow" | "W" | "stop";
export interface Bound {
  inputs: Inputs;
  t_fwd_ns: number;
  device_ns_per_decision: number;
  device_bound_per_s: number;
  host_bound_narrow_per_s: number;
  host_bound_w_per_s: number;
  narrow_ceiling_ppm: number;
  w_ceiling_ppm: number;
  probes_only_ceiling_ppm: number;
  probes_only_candidate: boolean;
  estimated_inputs: Field[];
  blockers: string[];
  final: boolean;
  indicative_branch: Exclude<Branch, "pause">;
  branch: Branch;
  verdict: string;
}

/** Why an input cannot carry a final verdict (empty: it can). */
function blockersOf(inputs: Inputs, gate: Gate): string[] {
  const out: string[] = [];
  for (const field of ["r_n_per_s", "f_probe_ppm", "f_step_ppm", "f_obs_ppm"] as const) {
    const item = inputs[field];
    if (item.basis === "estimated") out.push(`${field} is estimated (${item.source}); it must be measured on P-Rust or M-C`);
    else if (item.source === "P-MB") out.push(`${field} comes from P-MB, interim and NOT arm N (worker-bound TS host); it must be measured on P-Rust or M-C`);
  }
  if (inputs.t_q_ns.basis === "estimated") out.push("t_q_ns is estimated; slice zero must measure it");
  const step = inputs.t_step_ns;
  if (step.basis === "estimated" && step.value < gate.bound.t_step_pessimistic_ns) {
    out.push(`t_step_ns is estimated below the pessimistic bound of ${gate.bound.t_step_pessimistic_ns} ns; measure it at M0 or use the bound`);
  }
  return out;
}

/** K-A with the full device cost per decision. With `requireFinal`, an input that cannot carry a final verdict is an error. */
export function boundOf(inputs: Inputs, gate: Gate, options: { requireFinal?: boolean } = {}): Bound {
  const r = inputs.r_n_per_s.value;
  const fProbe = inputs.f_probe_ppm.value;
  const fNarrow = fProbe + inputs.f_step_ppm.value;
  const fW = fNarrow + inputs.f_obs_ppm.value;
  if (fNarrow >= PPM || fW >= PPM) throw new BoundError("inputs: host share (f_probe + f_step [+ f_obs]) must stay below 1,000,000 ppm");
  const tFwd = gate.caps.t_fwd_ns;
  const deviceNs = tFwd + inputs.t_step_ns.value + inputs.t_q_ns.value;
  const device = Math.floor(NS / deviceNs);
  const hostNarrow = Math.floor((r * PPM) / (PPM - fNarrow));
  const hostW = Math.floor((r * PPM) / (PPM - fW));
  const ceiling = (rate: number) => Math.floor((rate * PPM) / r);
  const narrow = ceiling(Math.min(hostNarrow, device));
  const w = ceiling(Math.min(hostW, device));
  const probesOnly = ceiling(Math.min(Math.floor((r * PPM) / (PPM - fProbe)), Math.floor(NS / (tFwd + inputs.t_q_ns.value))));
  const min = gate.bound.min_ceiling_ppm;
  const indicative = narrow >= min ? "narrow" : w >= min ? "W" : "stop";
  const blockers = blockersOf(inputs, gate);
  if (options.requireFinal && blockers.length > 0) throw new BoundError(`no final verdict: ${blockers.join("; ")}`);
  const final = blockers.length === 0;
  const estimated = FIELDS.filter((f) => inputs[f].basis === "estimated");
  return {
    inputs,
    t_fwd_ns: tFwd,
    device_ns_per_decision: deviceNs,
    device_bound_per_s: device,
    host_bound_narrow_per_s: hostNarrow,
    host_bound_w_per_s: hostW,
    narrow_ceiling_ppm: narrow,
    w_ceiling_ppm: w,
    probes_only_ceiling_ppm: probesOnly,
    probes_only_candidate: probesOnly >= min,
    estimated_inputs: estimated,
    blockers,
    final,
    indicative_branch: indicative,
    branch: final ? indicative : "pause",
    verdict: final ? `final: ${indicative}` : `none: estimate, not a verdict (${blockers.length} blocker${blockers.length === 1 ? "" : "s"})`,
  };
}

const ratio = (ppm: number) => `${Math.floor(ppm / PPM)}.${String(Math.floor((ppm % PPM) / 1000)).padStart(3, "0")}x`;

/** A plain-text report: every input with its label, the bounds, the ceilings, the branch. */
export function renderReport(bound: Bound): string {
  const lines = [bound.final ? "K-A (FINAL verdict)" : "K-A (ESTIMATE: not a verdict; the spike pauses until f is measured)"];
  for (const field of FIELDS) {
    const item = bound.inputs[field];
    lines.push(`  ${field} = ${item.value} [${item.source}, ${item.basis}]`);
  }
  lines.push(
    `  t_fwd = ${bound.t_fwd_ns} ns (25,113/s pipeline cap, measured #1585); device cost = ${bound.device_ns_per_decision} ns/decision`,
    `  device bound D_S = ${bound.device_bound_per_s}/s; host bound narrow = ${bound.host_bound_narrow_per_s}/s; host bound W = ${bound.host_bound_w_per_s}/s`,
    `  narrow ceiling = ${ratio(bound.narrow_ceiling_ppm)}; W ceiling = ${ratio(bound.w_ceiling_ppm)}; probes-only = ${ratio(bound.probes_only_ceiling_ppm)}${bound.probes_only_candidate ? " (>= 2x: owner decision, deviation from the named step)" : ""}`,
    `  branch = ${bound.branch}${bound.final ? "" : ` (indicative if the estimates held: ${bound.indicative_branch})`}`,
    `  verdict = ${bound.verdict}`,
  );
  for (const blocker of bound.blockers) lines.push(`  blocker: ${blocker}`);
  return lines.join("\n");
}

// ---------------------------------------------------------------------------------------------------------------------------------
// The estimates of design section 6.1, as three labelled cases (all N-bound / estimate; nothing here is measured except t_fwd).
const e = (value: number, source: Source = "N-bound"): Labelled => ({ value, source, basis: "estimated" });
export const CURRENT_ESTIMATES: Record<string, Inputs> = {
  favourable: { r_n_per_s: e(4300), f_probe_ppm: e(353000), f_step_ppm: e(153000), f_obs_ppm: e(294000), t_q_ns: e(4000, "estimate"), t_step_ns: e(5000, "estimate") },
  centre: { r_n_per_s: e(8000), f_probe_ppm: e(346000), f_step_ppm: e(131000), f_obs_ppm: e(231000), t_q_ns: e(12000, "estimate"), t_step_ns: e(17500, "estimate") },
  unfavourable: { r_n_per_s: e(14000), f_probe_ppm: e(176000), f_step_ppm: e(47000), f_obs_ppm: e(176000), t_q_ns: e(20000, "estimate"), t_step_ns: e(30000, "estimate") },
};

const GATE_PATH = new URL("../../../config/spike/gate.json", import.meta.url);

export function main(argv: string[], out: (line: string) => void = console.log): number {
  const flag = (name: string) => argv.includes(name);
  const value = (name: string) => (argv.includes(name) ? argv[argv.indexOf(name) + 1] : undefined);
  const gateRaw = JSON.parse(readFileSync(value("--gate") ?? GATE_PATH, "utf8")) as unknown;
  const gate = parseGate(gateRaw);
  if (flag("--hash")) {
    out(gateHash(gateRaw));
    return 0;
  }
  const requireFinal = flag("--final");
  const cases: [string, Inputs][] = flag("--current")
    ? Object.entries(CURRENT_ESTIMATES)
    : [["inputs", parseInputs(JSON.parse(readFileSync(value("--inputs") ?? "", "utf8")))]];
  for (const [name, inputs] of cases) {
    const bound = boundOf(inputs, gate, { requireFinal });
    out(flag("--json") ? JSON.stringify({ case: name, ...bound }) : `[${name}] ${renderReport(bound)}`);
  }
  return 0;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  try {
    process.exitCode = main(process.argv.slice(2));
  } catch (error) {
    console.error(error instanceof Error ? error.message : String(error));
    process.exitCode = 1;
  }
}
