// The phase split of a decision (M-C slice 8, #1539): where the host CPU of one decision goes, in the five phases the owner asks for:
// engine, probes, reducer and encoder, policy and sampler. An arm reports its pipeline stages (process-milliseconds, ArmReport.stages);
// this maps them to the phases, divides by the decisions and puts everything the stages do not name (start-up, IPC, writers, the shadow
// replays) in `other`, so the phases and `other` add up to the host CPU of the tree. Nothing here measures; it only reads records.
import type { ThroughputRecord } from "@areneon/showdown-bridge";
import { medianInt } from "./summary.ts";

export const PHASES = ["engine", "probes", "reducer_encoder", "policy", "sampler"] as const;
export type Phase = (typeof PHASES)[number];

/** The stages each arm reports, by phase: the loop-play arms' (play-generation.ts --profile) and the wave arm's own names. */
export const STAGE_PHASE: Readonly<Record<string, Phase>> = {
  engine: "engine", engine_step: "engine", legal_mask: "engine",
  probes: "probes", features: "probes",
  reducer_encoder: "reducer_encoder", observation: "reducer_encoder", policy_encode: "reducer_encoder",
  policy: "policy", policy_forward: "policy",
  sampler: "sampler",
};

export interface PhaseSplit {
  decisions: number;
  total_ms: number;
  /** Per phase: the process-milliseconds of its stages, or null when the arm reports none for it. */
  phases: { phase: Phase; ms: number | null }[];
  /** The host CPU no stage names (total minus the mapped stages, never below 0). */
  other_ms: number;
  /** The stages of the record no phase takes (their time is in `other_ms`). */
  unmapped: string[];
}

export function splitOf(record: ThroughputRecord): PhaseSplit {
  const sums = new Map<Phase, number>();
  const unmapped: string[] = [];
  for (const stage of record.report.stages) {
    const phase = STAGE_PHASE[stage.name];
    if (phase === undefined) unmapped.push(stage.name);
    else sums.set(phase, (sums.get(phase) ?? 0) + stage.ms);
  }
  const attributed = [...sums.values()].reduce((a, b) => a + b, 0);
  return {
    decisions: record.report.counts.decisions,
    total_ms: record.cpu.total_ms,
    phases: PHASES.map((phase) => ({ phase, ms: sums.get(phase) ?? null })),
    other_ms: Math.max(0, record.cpu.total_ms - attributed),
    unmapped,
  };
}

/** Microseconds of host CPU per decision, truncated (0 for a run with no decision). */
export const microsPerDecision = (ms: number, decisions: number): number => (decisions === 0 ? 0 : Math.floor((ms * 1000) / decisions));

const num = (value: number): string => value.toLocaleString("en-US");
const orNa = (value: number | null): string => (value === null ? "n/a" : num(value));
const table = (header: readonly string[], rows: readonly (readonly string[])[]): string[] => [`| ${header.join(" | ")} |`, `| ${header.map(() => "---").join(" | ")} |`, ...rows.map((row) => `| ${row.join(" | ")} |`)];
const armKey = (record: ThroughputRecord): string => `${record.report.arm.id} ${record.report.arm.parameters.map((p) => `${p.name}=${p.value}`).join(",")}`.trim();

/**
 * The phase split per arm (median over its valid runs, microseconds of host CPU per decision) and the CPU per decision by role. Void runs are
 * left out; a non-idle run is labelled, since the figures are then relative and never gate values.
 */
export function renderPhaseSplit(records: readonly ThroughputRecord[]): string {
  const groups = new Map<string, ThroughputRecord[]>();
  for (const record of records.filter((r) => r.valid)) groups.set(armKey(record), [...(groups.get(armKey(record)) ?? []), record]);
  const lines = ["# Phase split per decision", ""];
  if (groups.size === 0) return `${lines.join("\n")}no valid records.\n`;
  const ordered = [...groups].sort(([a], [b]) => (a < b ? -1 : 1));
  const phaseRows: string[][] = [];
  const roleNames = new Set<string>();
  const unmapped = new Set<string>();
  for (const [key, group] of ordered) {
    const splits = group.map((record) => splitOf(record));
    for (const split of splits) for (const name of split.unmapped) unmapped.add(`${key}: ${name}`);
    for (const record of group) for (const role of record.cpu.by_role) roleNames.add(role.role);
    const per = (pick: (split: PhaseSplit) => number | null): number | null => medianInt(splits.flatMap((split) => { const ms = pick(split); return ms === null ? [] : [microsPerDecision(ms, split.decisions)]; }));
    phaseRows.push([
      key, String(group.length), orNa(medianInt(group.map((r) => r.rates.decisions_per_core_hour))),
      ...PHASES.map((phase) => orNa(per((split) => (split.phases.find((p) => p.phase === phase) as PhaseSplit["phases"][number]).ms))),
      orNa(per((split) => split.other_ms)), orNa(per((split) => split.total_ms)),
    ]);
  }
  lines.push("Microseconds of host CPU per decision (the stages are process-milliseconds summed over the arm's processes; the median over the valid runs of the arm). `n/a`: the arm reports no stage for the phase. `other`: the host CPU no stage names (start-up, IPC, writers, shadow replays); the phases and `other` add up to `total`.", "");
  lines.push(...table(["arm", "valid runs", "decisions per host-core-hour", "engine", "probes", "reducer and encoder", "policy", "sampler", "other", "total"], phaseRows));
  const roles = [...roleNames].sort();
  lines.push("", "## Host CPU by role (microseconds per decision)", "");
  lines.push(...table(["arm", ...roles], ordered.map(([key, group]) => [key, ...roles.map((role) => orNa(medianInt(group.flatMap((r) => { const found = r.cpu.by_role.find((x) => x.role === role); return found === undefined ? [] : [microsPerDecision(found.cpu_ms, r.report.counts.decisions)]; }))))])));
  if (unmapped.size > 0) lines.push("", `Stages no phase takes (their time is in other): ${[...unmapped].sort().join("; ")}.`);
  if (ordered.some(([, group]) => group.some((r) => r.conditions.mode === "non-idle"))) lines.push("", "**NON-IDLE**: a relative profile beside other work, not an ADR-028 section 1 measurement; never a gate value.");
  return `${lines.join("\n")}\n`;
}
