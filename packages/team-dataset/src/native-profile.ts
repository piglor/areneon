// The settings a native run plays with, in one named file per kind of machine (`config/native-play/<name>.json`): the throughput launcher's reader. The training
// loop reads the same files (`ml/areneon_ml/loop/native_profile.py`), so what is measured is what trains; both readers are held to
// `fixtures/native-loop/native-profile-cases.json`. A file a run has used is never edited: other settings are a new file.
import { createHash } from "node:crypto";
import { jcs, type Json } from "@areneon/showdown-bridge";

export class NativeProfileError extends Error {
  override name = "NativeProfileError";
}

export const PROFILE_FORMAT = "native-play-profile/1";
/** The one audit rule there is: a profile states it and cannot weaken it. The part after the comma is the steady state a window measures. */
export const PROFILE_AUDIT = "full:5,sampled:13";

export interface NativeProfile {
  name: string;
  sha256: string;
  status: "provisional" | "measured";
  native_workers: number;
  native_threads: number;
  service_slots: number;
  policy_workers: number;
}

const COUNTS = { native_workers: 999, native_threads: 1024, service_slots: 1024, policy_workers: 6 } as const;
const FIELDS = ["audit", "basis", "format", "machine", "name", "status", ...Object.keys(COUNTS)].sort();
const isObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
const isCount = (value: unknown, most: number): boolean => Number.isSafeInteger(value) && (value as number) >= 1 && (value as number) <= most;
const isText = (value: unknown): boolean => typeof value === "string" && value.trim() !== "";

/** The profile, or a `NativeProfileError` that names the field at fault. */
export function parseNativeProfile(raw: unknown): NativeProfile {
  const rule = (held: boolean, name: string, text: string): void => {
    if (!held) throw new NativeProfileError(`a native play profile's ${name} ${text}`);
  };
  if (!isObject(raw) || Object.keys(raw).sort().join() !== FIELDS.join()) throw new NativeProfileError(`a native play profile's fields are exactly ${FIELDS.join(", ")}`);
  rule(raw.format === PROFILE_FORMAT, "format", `is ${PROFILE_FORMAT}`);
  rule(typeof raw.name === "string" && /^[a-z0-9][a-z0-9.-]{0,63}$/.test(raw.name), "name", "is lowercase letters, digits, dots and dashes");
  rule(raw.status === "provisional" || raw.status === "measured", "status", "is provisional or measured");
  rule(isText(raw.basis), "basis", "says where its settings come from");
  for (const [name, most] of Object.entries(COUNTS)) rule(isCount(raw[name], most), name, `is a whole number from 1 to ${most}`);
  rule(raw.audit === PROFILE_AUDIT, "audit", `is ${PROFILE_AUDIT}: a profile cannot weaken the audit`);
  const machine = isObject(raw.machine) ? raw.machine : {};
  rule(Object.keys(machine).sort().join() === "gpu_memory_mib,gpu_name,logical_cpus" && isCount(machine.logical_cpus, 4096) && isCount(machine.gpu_memory_mib, 2 ** 24) && isText(machine.gpu_name), "machine", "names its logical_cpus, gpu_name and gpu_memory_mib");
  const { name, status, native_workers, native_threads, service_slots, policy_workers } = raw as unknown as NativeProfile;
  return { name, sha256: createHash("sha256").update(jcs(raw as Json)).digest("hex"), status, native_workers, native_threads, service_slots, policy_workers };
}

/** What a launch would play with. */
export interface AskedSettings {
  native_workers: number;
  native_threads: number;
  service_slots: number;
  policy_workers: number;
  audit_mode: string;
}

/** Every setting of a launch that is not the profile's, as rule sentences: empty when the launch measures the profile. */
export function profileDifferences(profile: NativeProfile, asked: AskedSettings): string[] {
  const counts = (["native_workers", "native_threads", "service_slots", "policy_workers"] as const).filter((name) => asked[name] !== profile[name]).map((name) => `${name} is ${asked[name]}, not the profile's ${profile[name]}`);
  const steady = PROFILE_AUDIT.split(",")[1] as string;
  return asked.audit_mode === steady ? counts : [...counts, `the audit mode is ${asked.audit_mode}, not the profile's steady state ${steady}`];
}
