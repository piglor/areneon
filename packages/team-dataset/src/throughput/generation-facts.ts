// What a window of generations (plan format `mc-window/4`) needs to hold before it starts, as facts read from files and the environment and one check each:
// the two checkpoints the loop alternates are lineage checkpoints of different generations of one run, the damage-aware seat's configuration sets the seat
// shadow's rate and seed as the plan says, the inference service (or wave host) command names no checkpoint, and nothing here starts a process.
// `mc-window.ts preconditions` prints the checks; the generation launcher refuses to start on any that fails (`GenerationRefusal`, naming the rule).
import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { jcs, type Json } from "@areneon/showdown-bridge";
import type { Check, WindowPlanV4 } from "./mc-window.ts";

/** A window of generations that does not hold its rules: the message names each failed rule. */
export class GenerationRefusal extends Error {
  override name = "GenerationRefusal";
}

/** One checkpoint record of a generation (`generations/gNNNNNN/records/<role>.json`) and whether its weights are in the run's store. */
export interface CheckpointFact {
  checkpoint_id: string;
  role: string;
  lineage_id: string;
  run_config_hash: string;
  stored: boolean;
}

/** The Preview and Battle records a generation of the run committed; `null` for a record that is missing or unreadable. */
export interface CheckpointPairFact {
  generation: number;
  preview: CheckpointFact | null;
  battle: CheckpointFact | null;
}

export interface GenerationFacts {
  a: CheckpointPairFact | null;
  b: CheckpointPairFact | null;
  /** The command in force for the plan's native play: the inference service's (`ARENEON_WAVE_SERVICE_COMMAND`) with Rust workers, the wave host's (`ARENEON_WAVE_HOST_COMMAND`) without; null when unset or not a JSON list of strings. */
  command: string[] | null;
  /** The damage-aware seat's configuration file the command names (`--damage-aware-config`), parsed; null when the command names none or the file is not JSON. */
  seat_config: unknown;
  /** The SHA-256 of the JCS bytes of the `--config` file (what a checkpoint record's `run_config_hash` holds); null when it is not readable JSON. */
  config_hash: string | null;
}

const isObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
const HEX64 = /^[0-9a-f]{64}$/;

/** The directory name of a generation of a run directory: `g` and six digits. */
export const generationDirName = (generation: number): string => `g${String(generation).padStart(6, "0")}`;

function recordOf(runDir: string, generation: number, role: "preview" | "battle"): CheckpointFact | null {
  try {
    const value: unknown = JSON.parse(readFileSync(join(runDir, "generations", generationDirName(generation), "records", `${role}.json`), "utf8"));
    if (!isObject(value) || typeof value.checkpoint_id !== "string" || typeof value.role !== "string" || typeof value.lineage_id !== "string" || typeof value.run_config_hash !== "string") return null;
    return { checkpoint_id: value.checkpoint_id, role: value.role, lineage_id: value.lineage_id, run_config_hash: value.run_config_hash, stored: HEX64.test(value.checkpoint_id) && existsSync(join(runDir, "checkpoints", `${value.checkpoint_id}.safetensors`)) };
  } catch {
    return null;
  }
}

/** The checkpoint records generation `generation` of the run directory committed, read only. */
export const readCheckpointPair = (runDir: string, generation: number): CheckpointPairFact => ({ generation, preview: recordOf(runDir, generation, "preview"), battle: recordOf(runDir, generation, "battle") });

/** The last committed generation of a run directory (the highest `gNNNNNN` directory; a `.partial` one is not committed), 0 when there is none. */
export function readLastCommitted(runDir: string): number {
  try {
    return readdirSync(join(runDir, "generations")).reduce((last, name) => (/^g[0-9]{6}$/.test(name) ? Math.max(last, Number(name.slice(1))) : last), 0);
  } catch {
    return 0;
  }
}

function configHashOf(path: string | undefined): string | null {
  if (path === undefined) return null;
  try {
    return createHash("sha256").update(jcs(JSON.parse(readFileSync(path, "utf8")) as Json)).digest("hex");
  } catch {
    return null;
  }
}

/** The argument after `flag` in a command (or the value of `flag=value`), or undefined. */
export function argAfter(command: readonly string[], flag: string): string | undefined {
  const at = command.indexOf(flag);
  if (at >= 0) return command[at + 1];
  return command.find((arg) => arg.startsWith(`${flag}=`))?.slice(flag.length + 1);
}

/** The facts of a window of generations: the two generations' records, the command the plan's native play is started with and the seat configuration it names. */
export function readGenerationFacts(input: { plan: WindowPlanV4; config: string | undefined; repoRoot: string; env: Readonly<Record<string, string | undefined>>; runDir: string | undefined; a: number | undefined; b: number | undefined }): GenerationFacts {
  const { plan, env } = input;
  let command: string[] | null = null;
  try {
    const list: unknown = JSON.parse(env[plan.native_workers > 0 ? "ARENEON_WAVE_SERVICE_COMMAND" : "ARENEON_WAVE_HOST_COMMAND"] ?? "");
    if (Array.isArray(list) && list.length > 0 && list.every((item) => typeof item === "string")) command = list as string[];
  } catch {
    command = null;
  }
  const named = command === null ? undefined : argAfter(command, "--damage-aware-config");
  let seat: unknown = null;
  if (named !== undefined) {
    try {
      seat = JSON.parse(readFileSync(resolve(input.repoRoot, named), "utf8"));
    } catch {
      seat = null;
    }
  }
  const pair = (generation: number | undefined): CheckpointPairFact | null => (input.runDir === undefined || generation === undefined ? null : readCheckpointPair(input.runDir, generation));
  return { a: pair(input.a), b: pair(input.b), command, seat_config: seat, config_hash: configHashOf(input.config) };
}

const check = (name: string, body: () => string): Check => {
  try {
    return { name, ok: true, detail: body() };
  } catch (error) {
    return { name, ok: false, detail: (error as Error).message };
  }
};

function roleOf(pair: CheckpointPairFact, role: "preview" | "battle"): CheckpointFact {
  const record = pair[role];
  if (record === null) throw new Error(`generation ${pair.generation} has no readable ${role} checkpoint record under the run directory's generations/<generation>/records`);
  if (record.role !== role) throw new Error(`generation ${pair.generation}'s ${role} record is of another role`);
  if (!HEX64.test(record.checkpoint_id)) throw new Error(`generation ${pair.generation}'s ${role} checkpoint id is 64 lowercase hex digits`);
  if (!record.stored) throw new Error(`generation ${pair.generation}'s ${role} checkpoint is not in the run's checkpoint store`);
  return record;
}

/** The checks of a window of generations, in the runbook's order. */
export function generationChecks(plan: WindowPlanV4, facts: GenerationFacts | undefined): Check[] {
  return [
    check("checkpoints", () => {
      if (facts === undefined || facts.a === null || facts.b === null) throw new Error("give --run-dir, --checkpoint-a and --checkpoint-b: the two generations of the run whose pairs the loop alternates");
      if (facts.a.generation === facts.b.generation) throw new Error("the two checkpoints are of one generation: they are lineage checkpoints of two different generations");
      const records = [roleOf(facts.a, "preview"), roleOf(facts.a, "battle"), roleOf(facts.b, "preview"), roleOf(facts.b, "battle")];
      const first = records[0] as CheckpointFact;
      if (!records.every((r) => r.lineage_id === first.lineage_id && r.run_config_hash === first.run_config_hash)) throw new Error("the checkpoints are not of one lineage and run config");
      if (facts.config_hash === null) throw new Error("give --config, a readable JSON file: the checkpoints' run config hash is held to its hash");
      if (first.run_config_hash !== facts.config_hash) throw new Error("the checkpoints' run_config_hash is not the hash of the --config given");
      if (records[0]?.checkpoint_id === records[2]?.checkpoint_id && records[1]?.checkpoint_id === records[3]?.checkpoint_id) throw new Error("the two generations hold the same pair of checkpoints: alternating them would measure nothing");
      return `generations ${facts.a.generation} (A, odd requests) and ${facts.b.generation} (B, even) are checkpoints of lineage ${first.lineage_id}, both stored`;
    }),
    check("seat shadow", () => {
      if (facts === undefined || facts.command === null) throw new Error(`the ${plan.native_workers > 0 ? "inference service" : "wave host"} command is not set, so the damage-aware seat's configuration is unknown`);
      if (!isObject(facts.seat_config)) throw new Error("the command names no readable --damage-aware-config file of JSON");
      const { rate_ppm, seed } = plan.seat_shadow;
      if (facts.seat_config.shadow_rate_ppm !== rate_ppm) throw new Error(`the damage-aware config's shadow_rate_ppm is not set explicitly to the plan's ${rate_ppm}`);
      // the seat maker reads the seed as a string of lower-case hexadecimal digits (a number is refused), so the plan's seed is written in hex
      const seedText = seed.toString(16);
      if (facts.seat_config.shadow_seed !== seedText) throw new Error(`the damage-aware config's shadow_seed is not set explicitly to the plan's ${seed} as the string "${seedText}"`);
      return `the damage-aware config sets shadow_rate_ppm ${rate_ppm} and shadow_seed "${seedText}", the plan's`;
    }),
    check("service slots", () => {
      if (plan.native_workers === 0) return "not used: the in-process wave host has no inference service";
      if (facts === undefined || facts.command === null) throw new Error("the inference service command is not set to a JSON list of strings");
      const given = facts.command.filter((arg) => arg === "--slots" || arg.startsWith("--slots="));
      if (given.length === 0) throw new Error(`the inference service command has no --slots: the plan's service_slots is ${plan.service_slots}, and the worker's own default would play instead`);
      if (given.length > 1) throw new Error("the inference service command names --slots more than once");
      const value = argAfter(facts.command, "--slots");
      if (value !== String(plan.service_slots)) throw new Error(`the inference service command has --slots ${value ?? "with no value"}, not the plan's service_slots ${plan.service_slots}`);
      return `the inference service command carries --slots ${plan.service_slots}, the plan's`;
    }),
    check("service command", () => {
      if (facts === undefined || facts.command === null) throw new Error(`the ${plan.native_workers > 0 ? "inference service" : "wave host"} command is not set to a JSON list of strings`);
      if (facts.command.some((arg) => /^--(preview|battle)(=|$)/.test(arg))) throw new Error("the command names a checkpoint (--preview or --battle): each generation's request carries its own pair");
      return "the command carries no checkpoint id";
    }),
  ];
}

/** Throws a `GenerationRefusal` naming every failed rule of a window of generations; returns when every check holds. */
export function requireGenerationFacts(plan: WindowPlanV4, facts: GenerationFacts): void {
  const failed = generationChecks(plan, facts).filter((c) => !c.ok);
  if (failed.length > 0) throw new GenerationRefusal(failed.map((c) => `${c.name}: ${c.detail}`).join("; "));
}
