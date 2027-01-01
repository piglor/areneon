import { createHash } from "node:crypto";
import { readdirSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { type AskedSettings, checkProfiledCommand, machineDifferences, NativeProfileError, parseNativeProfile, profileDifferences, keptText, type MachineUser, machineUser, type NativeProfile, readMachine, serviceRecord, SPEED_VARIABLES, speedEnvironment } from "../src/native-profile.ts";

const read = (path: string): unknown => JSON.parse(readFileSync(new URL(`../../../${path}`, import.meta.url), "utf8"));
const { cases } = read("fixtures/native-loop/native-profile-cases.json") as { cases: { case: string; rule: string; profile: unknown }[] };

describe("the native play profile", () => {
  it("accepts and refuses what the training loop's reader does", () => {
    for (const { case: name, rule, profile } of cases) {
      if (rule === "") expect(parseNativeProfile(profile).native_workers, name).toBe((profile as NativeProfile).native_workers);
      else {
        expect(() => parseNativeProfile(profile), name).toThrow(NativeProfileError);
        expect(() => parseNativeProfile(profile), name).toThrow(`native play profile's ${rule} `);
      }
    }
  });

  it("names every setting of a launch that is not the profile's", () => {
    const profile = parseNativeProfile(read("config/native-play/colab-l4-v1.json"));
    expect(readdirSync(new URL("../../../config/native-play", import.meta.url))).toContain(`${profile.name}.json`);
    const asked: AskedSettings = { native_workers: 3, native_threads: 2, service_slots: 512, policy_workers: 1, audit_mode: "sampled:13", seat_shadow: { rate_ppm: 100000, seed: 1 } };
    expect(profileDifferences(profile, asked)).toEqual([]);
    expect(profileDifferences(profile, { native_workers: 2, native_threads: 4, service_slots: 64, policy_workers: 6, audit_mode: "full", seat_shadow: { rate_ppm: 1, seed: 1 } })).toEqual([
      "native_workers is 2, not the profile's 3",
      "native_threads is 4, not the profile's 2",
      "service_slots is 64, not the profile's 512",
      "policy_workers is 6, not the profile's 1",
      "the audit mode is full, not the profile's steady state sampled:13",
      "the seat shadow is 1 ppm with seed 1, not the profile's 100000 ppm with seed 1",
    ]);
    // the launcher gives the service no rows, so it cannot measure a profile that names them
    const rows = parseNativeProfile(read("config/native-play/colab-l4-6-writers-6-threads-v4.json"));
    expect(rows.service_rows).toBe(128);
    expect(profileDifferences(rows, { ...asked, native_threads: 6 })).toEqual(["service_rows is the service's own, not the profile's 128"]);
  });

  it("finds no difference in what a file for any machine leaves to the machine", () => {
    const general = parseNativeProfile(read("config/native-play/any-machine-v1.json"));
    const asked: AskedSettings = { native_workers: 5, native_threads: 9, service_slots: 512, policy_workers: 1, audit_mode: "sampled:13", seat_shadow: { rate_ppm: 100000, seed: 1 } };
    expect(profileDifferences(general, asked)).toEqual(["service_rows is the service's own, not the profile's 128"]);
    expect(machineDifferences(general, { logical_cpus: 7, gpu_name: null, gpu_memory_mib: null })).toEqual([]);
  });

  it("lets a service command give files only, as the training loop does", () => {
    const { cases: commands } = read("fixtures/native-loop/profiled-command-cases.json") as { cases: { case: string; rule: string; command: string[] }[] };
    for (const { case: name, rule, command } of commands) {
      if (rule === "") expect(() => checkProfiledCommand(command), name).not.toThrow();
      else expect(() => checkProfiledCommand(command), name).toThrow(rule);
    }
  });

  it("reads the machine, says how it differs from the profile's, and keeps the variables that change speed", () => {
    const profile = parseNativeProfile(read("config/native-play/colab-l4-v1.json"));
    const l4 = readMachine((command, args) => (expect([command, args[0]]).toEqual(["nvidia-smi", "--query-gpu=name,memory.total"]), "Tesla L4, 23034\nTesla L4, 23034\n"), 12);
    expect(l4).toEqual({ logical_cpus: 12, gpu_name: "Tesla L4", gpu_memory_mib: 23034 });
    expect(machineDifferences(profile, l4)).toEqual([]);
    expect(machineDifferences(profile, { logical_cpus: 48, gpu_name: "NVIDIA A100", gpu_memory_mib: 40960 })).toEqual(["48 logical CPUs, not 12", "the GPU NVIDIA A100, not a L4", "40960 MiB of GPU memory, not 22528"]);
    const none = { logical_cpus: 12, gpu_name: null, gpu_memory_mib: null };
    expect(readMachine(() => "no devices were found", 12)).toEqual(none);
    expect(readMachine(() => { throw new Error("no nvidia-smi"); }, 12)).toEqual(none);
    expect(readMachine(() => "").logical_cpus).toBeGreaterThan(0);
    expect(machineDifferences(profile, none)).toEqual(["no visible GPU, not a L4"]);
    expect(speedEnvironment({ OMP_NUM_THREADS: "2", ARENEON_RINV_CACHE: "/home/ada/cache", HOME: "/h" }, "/r")).toEqual({ OMP_NUM_THREADS: "2", ARENEON_RINV_CACHE: "~/cache" });
    const twin = readFileSync(new URL("../../../ml/areneon_ml/loop/native_profile.py", import.meta.url), "utf8");
    const listed = [...(/SPEED_VARIABLES = \(([^)]*)\)/.exec(twin)?.[1] ?? "").matchAll(/"([A-Z_]+)"/g)].map((match) => match[1]);
    expect(listed).toEqual([...SPEED_VARIABLES]);
  });

  it("keeps no user's name, as the training loop writes it", () => {
    const { root, user, cases: texts } = read("fixtures/native-loop/kept-text-cases.json") as { root: string; user: MachineUser; cases: { given: string; kept: string; user?: MachineUser }[] };
    for (const { given, kept, user: own } of texts) expect(keptText(given, root, own ?? user), given).toBe(kept);
    const here = machineUser();
    expect(keptText(`${here.home}/x`, "/r")).toBe("~/x");
    expect(machineUser(() => { throw new Error("no such user"); })).toEqual({ home: here.home, name: "" });
  });

  it("keeps the service's command and what the files it names held", () => {
    const root = new URL("../../..", import.meta.url).pathname.replace(/\/$/, "");
    const file = "config/native-play/colab-l4-v1.json";
    const command = ["env", `PYTHONPATH=${root}/ml`, "/absent/python", "-m", "areneon_ml.native_play.service", "--worker-bin", `${root}/${file}`, `--dex=${file}`, "--root", root, "--slots", "512"];
    const sha256 = createHash("sha256").update(readFileSync(`${root}/${file}`)).digest("hex");
    expect(serviceRecord(command, root)).toEqual({
      command: ["env", "PYTHONPATH=ml", "/absent/python", "-m", "areneon_ml.native_play.service", "--worker-bin", file, `--dex=${file}`, "--root", ".", "--slots", "512"],
      files: { interpreter: null, "--worker-bin": sha256, "--dex": sha256 },
    });
  });
});
