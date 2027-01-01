// The settings a native run plays with, in one named file per kind of machine (`config/native-play/<name>.json`): the throughput launcher's reader. The training
// loop reads the same files (`ml/areneon_ml/loop/native_profile.py`), so what is measured is what trains; both readers are held to
// `fixtures/native-loop/native-profile-cases.json`. A file a run has used is never edited: other settings are a new file.
import { createHash } from "node:crypto";
import { readFileSync, statSync } from "node:fs";
import { availableParallelism, homedir, userInfo } from "node:os";
import { resolve } from "node:path";
import { jcs, type Json } from "@areneon/showdown-bridge";

export class NativeProfileError extends Error {
  override name = "NativeProfileError";
}

/** `/2` adds `writers`: how many finished games are written at once, each with a thread that rebuilds its opponent sheet blocks. A file of `/1` leaves it to the play script (2).
 * `/3` adds `service_rows`: the rows of every inference graph. An older file leaves them to the service (512, and 128 for the widest graph).
 * `/4` has the fields of `/3`. The workers, the threads and the writers may be `auto` in it: the training loop works them out from the machine a run starts on. Its `machine` may be `any`. */
export const PROFILE_FORMATS = ["native-play-profile/1", "native-play-profile/2", "native-play-profile/3", "native-play-profile/4"] as const;
const GENERAL = PROFILE_FORMATS[3];
const MACHINE_SIZES: readonly string[] = ["native_workers", "native_threads", "writers"];
const ADDED: Readonly<Record<string, readonly string[]>> = { "native-play-profile/2": ["writers"], "native-play-profile/3": ["service_rows", "writers"], "native-play-profile/4": ["service_rows", "writers"] };
/** The one audit rule there is: a profile states it and cannot weaken it. The part after the comma is the steady state a window measures. */
export const PROFILE_AUDIT = "full:5,sampled:13";

export interface NativeProfile {
  name: string;
  sha256: string;
  status: "provisional" | "measured";
  native_workers: number | "auto";
  native_threads: number | "auto";
  service_slots: number;
  policy_workers: number;
  /** The writers of finished games; absent: the file is older than the setting. */
  writers?: number | "auto";
  /** The rows of every inference graph; absent: the service's own. */
  service_rows?: number;
  /** How often the damage-aware seat replays its own decisions, and with which seed. */
  seat_shadow: { rate_ppm: number; seed: number };
  /** What it was made for. */
  machine: { logical_cpus: number; gpu_name: string; gpu_memory_mib: number } | "any";
}

const COUNTS = { native_workers: 999, native_threads: 1024, service_slots: 1024, policy_workers: 6 } as const;
/** At most as many as the play script takes. */
const MOST_WRITERS = 64;
/** Two rows are the fewest that hold two workers, and no graph is larger than the service's own. */
const ROWS = { least: 2, most: 512 } as const;
const FIELDS = ["audit", "basis", "format", "machine", "name", "seat_shadow", "status", ...Object.keys(COUNTS)].sort();
const isObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
const isCount = (value: unknown, most: number): boolean => Number.isSafeInteger(value) && (value as number) >= 1 && (value as number) <= most;
const isText = (value: unknown): boolean => typeof value === "string" && value.trim() !== "";

/** The profile, or a `NativeProfileError` that names the field at fault. */
export function parseNativeProfile(raw: unknown): NativeProfile {
  const rule = (held: boolean, name: string, text: string): void => {
    if (!held) throw new NativeProfileError(`a native play profile's ${name} ${text}`);
  };
  const known = isObject(raw) && (PROFILE_FORMATS as readonly unknown[]).includes(raw.format);
  const fields = [...FIELDS, ...(known ? (ADDED[raw.format as string] ?? []) : [])].sort();
  if (!isObject(raw) || Object.keys(raw).sort().join() !== fields.join()) throw new NativeProfileError(`a native play profile's fields are exactly ${fields.join(", ")}`);
  rule(known, "format", `is one of ${PROFILE_FORMATS.join(", ")}`);
  rule(typeof raw.name === "string" && /^[a-z0-9][a-z0-9.-]{0,63}$/.test(raw.name), "name", "is lowercase letters, digits, dots and dashes");
  rule(raw.status === "provisional" || raw.status === "measured", "status", "is provisional or measured");
  rule(isText(raw.basis), "basis", "says where its settings come from");
  const general = raw.format === GENERAL;
  for (const [name, most] of Object.entries({ ...COUNTS, writers: MOST_WRITERS })) {
    const auto = general && MACHINE_SIZES.includes(name);
    rule(!(name in raw) || isCount(raw[name], most) || (auto && raw[name] === "auto"), name, `is a whole number from 1 to ${most}${auto ? " or auto" : ""}`);
  }
  if ("service_rows" in raw) rule(isCount(raw.service_rows, ROWS.most) && (raw.service_rows as number) >= ROWS.least, "service_rows", `is a whole number from ${ROWS.least} to ${ROWS.most}`);
  rule(raw.audit === PROFILE_AUDIT, "audit", `is ${PROFILE_AUDIT}: a profile cannot weaken the audit`);
  const machine = isObject(raw.machine) ? raw.machine : {};
  rule((general && raw.machine === "any") || (Object.keys(machine).sort().join() === "gpu_memory_mib,gpu_name,logical_cpus" && isCount(machine.logical_cpus, 4096) && isCount(machine.gpu_memory_mib, 2 ** 24) && isText(machine.gpu_name)), "machine", `names its logical_cpus, gpu_name and gpu_memory_mib${general ? " or is any" : ""}`);
  const shadow = isObject(raw.seat_shadow) ? raw.seat_shadow : {};
  rule(Object.keys(shadow).sort().join() === "rate_ppm,seed" && isCount(shadow.rate_ppm, 1_000_000) && isCount(shadow.seed, 2 ** 31), "seat_shadow", "names its rate_ppm and seed");
  const { name, status, native_workers, native_threads, service_slots, policy_workers, writers, service_rows, seat_shadow, machine: made } = raw as unknown as NativeProfile;
  return { name, sha256: createHash("sha256").update(jcs(raw as Json)).digest("hex"), status, native_workers, native_threads, service_slots, policy_workers, ...(writers === undefined ? {} : { writers }), ...(service_rows === undefined ? {} : { service_rows }), seat_shadow, machine: made };
}

/** What a launch would play with. */
export interface AskedSettings {
  native_workers: number;
  native_threads: number;
  service_slots: number;
  policy_workers: number;
  audit_mode: string;
  seat_shadow: { rate_ppm: number; seed: number };
}

/** Every setting of a launch that is not the profile's, as rule sentences: empty when the launch measures the profile. Any number is one that `auto` may stand for. */
export function profileDifferences(profile: NativeProfile, asked: AskedSettings): string[] {
  const counts = (["native_workers", "native_threads", "service_slots", "policy_workers"] as const).filter((name) => profile[name] !== "auto" && asked[name] !== profile[name]).map((name) => `${name} is ${asked[name]}, not the profile's ${profile[name]}`);
  const steady = PROFILE_AUDIT.split(",")[1] as string;
  const shadow = ({ rate_ppm, seed }: AskedSettings["seat_shadow"]): string => `${rate_ppm} ppm with seed ${seed}`;
  return [
    ...counts,
    ...(profile.service_rows === undefined ? [] : [`service_rows is the service's own, not the profile's ${profile.service_rows}`]),
    ...(asked.audit_mode === steady ? [] : [`the audit mode is ${asked.audit_mode}, not the profile's steady state ${steady}`]),
    ...(shadow(asked.seat_shadow) === shadow(profile.seat_shadow) ? [] : [`the seat shadow is ${shadow(asked.seat_shadow)}, not the profile's ${shadow(profile.seat_shadow)}`]),
  ];
}

const SERVICE_MODULE = "areneon_ml.native_play.service";
/** What a service command may give beside a profile: files, and the slots the profile itself names. */
const PROFILED_FLAGS = new Set(["--worker-bin", "--dex", "--open-dex", "--root", "--engine-data", "--damage-aware-config", "--sheet-config", "--features-config", "--rinv-cache", "--slots"]);

/**
 * The flags of a service command; one that holds anything but files beside a profile is refused. Every other flag can change the speed without a word, so only the known ones are let
 * through, whole and once, after `[env PYTHONPATH=...] INTERPRETER -m` and the module (`fixtures/native-loop/profiled-command-cases.json`; the training loop's twin
 * is `profiled_flags` of `native_service.py`).
 */
export function checkProfiledCommand(command: readonly string[]): Map<string, string> {
  const refuse = (what: string): never => {
    throw new NativeProfileError(`the inference service command gives ${what}: with a native profile it holds only the interpreter, its PYTHONPATH, the service's files and the profile's slots`);
  };
  const at = command.indexOf(SERVICE_MODULE);
  if (at < 0) throw new NativeProfileError(`the inference service command does not run ${SERVICE_MODULE}`);
  let before = command.slice(0, at);
  if (before[0] === "env") {
    before = before.slice(1);
    while (before[0]?.includes("=") === true) {
      if (!before[0].startsWith("PYTHONPATH=")) refuse(before[0].split("=")[0] as string);
      before = before.slice(1);
    }
  }
  if (before.length !== 2 || before[1] !== "-m") refuse(before.join(" "));
  const seen = new Map<string, string>();
  for (let rest = command.slice(at + 1); rest.length > 0; ) {
    const item = rest[0] as string;
    const name = item.split("=")[0] as string;
    const joined = item.includes("=");
    if (!PROFILED_FLAGS.has(name) || seen.has(name) || (!joined && rest.length < 2)) refuse(name);
    seen.set(name, joined ? item.slice(name.length + 1) : (rest[1] as string));
    rest = rest.slice(joined ? 1 : 2);
  }
  return seen;
}

/** What a run is on: the CPUs this process may use and the first GPU `nvidia-smi` lists (null where there is none). The training loop asks the same way. */
export interface ReadMachine {
  logical_cpus: number;
  gpu_name: string | null;
  gpu_memory_mib: number | null;
}

export function readMachine(run: (command: string, args: readonly string[]) => string, cpus: number = availableParallelism()): ReadMachine {
  try {
    const found = /^(.+),\s*(\d+)\s*$/.exec(run("nvidia-smi", ["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]).split("\n")[0] as string);
    if (found !== null) return { logical_cpus: cpus, gpu_name: (found[1] as string).trim(), gpu_memory_mib: Number(found[2]) };
  } catch {
    // no GPU, or no nvidia-smi
  }
  return { logical_cpus: cpus, gpu_name: null, gpu_memory_mib: null };
}

/** How the machine differs from the one the profile was made for: recorded, never a refusal. The sentences are the training loop's (`machine_differences`). */
export function machineDifferences(profile: NativeProfile, machine: ReadMachine): string[] {
  const made = profile.machine;
  if (made === "any") return [];
  const cpus = machine.logical_cpus === made.logical_cpus ? [] : [`${machine.logical_cpus} logical CPUs, not ${made.logical_cpus}`];
  if (machine.gpu_name === null || machine.gpu_memory_mib === null) return [...cpus, `no visible GPU, not a ${made.gpu_name}`];
  return [
    ...cpus,
    ...(machine.gpu_name.toLowerCase().includes(made.gpu_name.toLowerCase()) ? [] : [`the GPU ${machine.gpu_name}, not a ${made.gpu_name}`]),
    ...(Math.abs(machine.gpu_memory_mib - made.gpu_memory_mib) * 100 > made.gpu_memory_mib * 10 ? [`${machine.gpu_memory_mib} MiB of GPU memory, not ${made.gpu_memory_mib}`] : []),
  ];
}

/** Variables of the environment that change how fast a run plays: recorded, not refused (the training loop's `SPEED_VARIABLES`). */
export const SPEED_VARIABLES = ["ARENEON_NATIVE_REGIMES", "ARENEON_RINV_CACHE", "ARENEON_TRAP_SCENARIOS", "CUBLAS_WORKSPACE_CONFIG", "CUDA_VISIBLE_DEVICES", "MALLOC_ARENA_MAX", "MKL_NUM_THREADS", "NODE_OPTIONS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "RAYON_NUM_THREADS", "UV_THREADPOOL_SIZE"] as const;
export const speedEnvironment = (env: Readonly<Record<string, string | undefined>>, root: string): Record<string, string> =>
  Object.fromEntries(SPEED_VARIABLES.flatMap((name) => (env[name] === undefined ? [] : [[name, keptText(env[name], root)]])));

/** A home directory of anybody, with whatever stands before it (a drive, a mount). */
const HOME = /(?:\/[^/:\s"'=,]+)*(?:(?<![A-Za-z0-9])[A-Za-z]:)?[/\\](?:home|Users)[/\\](?:[^/\\:"'=,\s]+(?: [^/\\:"'=,\s-][^/\\:"'=,\s]*(?=[/\\]))*)/g;

const escaped = (text: string): string => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/** A user's home directory and name, each empty where the machine has none. */
export interface MachineUser {
  home: string;
  name: string;
}

export function machineUser(read: () => { username: string } = userInfo): MachineUser {
  let name = "";
  try {
    name = read().username;
  } catch {
    // the machine knows no user of this id
  }
  return { home: homedir(), name };
}

/** An absolute path, or one below the `~` that took a home directory's place. */
const ABSOLUTE = /(?<![A-Za-z0-9_.~/\\-])(?:[A-Za-z]:|~)?[/\\][^\s:"'=,]*/g;
/** The system's own directories: what stands in them is named by the system, not after a user. */
const SYSTEM = /^(?:[A-Za-z]:)?\/(?:usr|bin|sbin|lib|lib64|opt|etc)(?:\/|$)/;

/**
 * Text for the record, without a user's name: a path in the repository is relative to it, one in a home directory begins with `~`, and a directory or file
 * named as `user` (by default this machine's) is `<user>` in any other absolute path outside the system's directories
 * (`fixtures/native-loop/kept-text-cases.json`; the training loop's twin is `kept_text` of `native_profile.py`).
 */
export function keptText(text: string, root: string, user: MachineUser = machineUser()): string {
  const here = `(?<![\\w.~/-])${escaped(root)}`;
  let kept = text.replace(new RegExp(`${here}/(?=[^\\s:/])`, "g"), "").replace(new RegExp(`${here}/?(?=$|[\\s:])`, "g"), ".");
  const home = user.home.replace(/\/+$/, "");
  if (home !== "" && SYSTEM.exec(home)?.[0] !== home) kept = kept.replace(new RegExp(`(?<![A-Za-z0-9_.~/-])${escaped(home)}(?=$|[/\\\\:\\s"'=,])`, "g"), "~");
  kept = kept.replace(HOME, "~");
  if (user.name === "" || user.name === "root") return kept; // no person's name
  const segment = new RegExp(`(?<=[/\\\\])${escaped(user.name)}(?=$|[/\\\\])`, "g");
  return kept.replace(ABSOLUTE, (path) => (SYSTEM.test(path) ? path : path.replace(segment, "<user>")));
}

/** What the service command names beside files it reads as they are: a directory, a cache that grows, a number. */
const NO_CONTENTS = new Set(["--root", "--rinv-cache", "--slots"]);

/** The inference service as started: its command, and the SHA-256 of each file it names (`null` where there is no such file). `command`: one that `checkProfiledCommand` accepts. */
export function serviceRecord(command: readonly string[], root: string): { command: string[]; files: Record<string, string | null> } {
  const named: [string, string][] = [["interpreter", command[command.indexOf("-m") - 1] as string]];
  for (const [flag, path] of checkProfiledCommand(command)) if (!NO_CONTENTS.has(flag)) named.push([flag, path]);
  const hash = (path: string): string | null => {
    const file = resolve(root, path);
    return statSync(file, { throwIfNoEntry: false })?.isFile() === true ? createHash("sha256").update(readFileSync(file)).digest("hex") : null;
  };
  return { command: command.map((item) => keptText(item, root)), files: Object.fromEntries(named.map(([flag, path]) => [flag, hash(path)])) };
}
