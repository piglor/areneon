import { readdirSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { type AskedSettings, NativeProfileError, parseNativeProfile, profileDifferences } from "../src/native-profile.ts";

const read = (path: string): unknown => JSON.parse(readFileSync(new URL(`../../../${path}`, import.meta.url), "utf8"));
const { cases } = read("fixtures/native-loop/native-profile-cases.json") as { cases: { case: string; rule: string; profile: unknown }[] };

describe("the native play profile", () => {
  it("accepts and refuses what the training loop's reader does", () => {
    for (const { case: name, rule, profile } of cases) {
      if (rule === "") expect(parseNativeProfile(profile).native_workers, name).toBe(3);
      else {
        expect(() => parseNativeProfile(profile), name).toThrow(NativeProfileError);
        expect(() => parseNativeProfile(profile), name).toThrow(`native play profile's ${rule} `);
      }
    }
  });

  it("names every setting of a launch that is not the profile's", () => {
    const profile = parseNativeProfile(read("config/native-play/colab-l4-v1.json"));
    expect(readdirSync(new URL("../../../config/native-play", import.meta.url))).toContain(`${profile.name}.json`);
    const asked: AskedSettings = { native_workers: 3, native_threads: 2, service_slots: 512, policy_workers: 1, audit_mode: "sampled:13" };
    expect(profileDifferences(profile, asked)).toEqual([]);
    expect(profileDifferences(profile, { native_workers: 2, native_threads: 4, service_slots: 64, policy_workers: 6, audit_mode: "full" })).toEqual([
      "native_workers is 2, not the profile's 3",
      "native_threads is 4, not the profile's 2",
      "service_slots is 64, not the profile's 512",
      "policy_workers is 6, not the profile's 1",
      "the audit mode is full, not the profile's steady state sampled:13",
    ]);
  });
});
