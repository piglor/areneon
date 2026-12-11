import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { PolicyProtocolError, policyId, type NativeWaveInference } from "../src/policy-protocol.ts";
import { sampleU } from "../src/policy-actor.ts";

// ADR-032 section 4 (step L0): the sampler draw and the `native-wave` policy id, pinned to the Python vectors
// (fixtures/native-loop/sampler-vectors.json, from Python hashlib and areneon_ml.loop.records.policy_id).
interface Vectors {
  u: { seed: string; game: number; player: "p1" | "p2"; policy_id: string; request_seq: number; u: number }[];
  policy_ids: { preview: string; battle: string; features?: string; temperature_ppm?: number; truncation?: { kind: "threshold"; min_ppm: number }; inference: NativeWaveInference; id: string }[];
}
const vectors = JSON.parse(readFileSync(new URL("../../../fixtures/native-loop/sampler-vectors.json", import.meta.url), "utf8")) as Vectors;
const ADR_VECTOR = "policy:ad6d6706fe4b94540e8d5c24fb4b53b9e5ca5b97d71983e3b6f25bdae98a660f";
const H = "a".repeat(64);

describe("sampleU against Python hashlib", () => {
  it("reproduces every pinned draw", () => {
    expect(vectors.u.length).toBeGreaterThanOrEqual(4);
    for (const c of vectors.u) expect(sampleU({ seed: c.seed, game: c.game, player: c.player, policy_id: c.policy_id, request_seq: c.request_seq })).toBe(c.u);
  });
});

describe("native-wave policy id", () => {
  it("is the ADR vector", () => {
    const first = vectors.policy_ids[0] as Vectors["policy_ids"][number];
    expect(first.id).toBe(ADR_VECTOR);
    expect(policyId({ preview: H, battle: "b".repeat(64) }, "sample", {}, first.features, undefined, undefined, first.inference)).toBe(ADR_VECTOR);
  });

  it("equals Python for every pinned case", () => {
    for (const c of vectors.policy_ids) {
      const play = { ...(c.temperature_ppm === undefined ? {} : { temperature_ppm: c.temperature_ppm }), ...(c.truncation === undefined ? {} : { truncation: c.truncation }) };
      expect(policyId({ preview: c.preview, battle: c.battle }, "sample", play, c.features, undefined, undefined, c.inference)).toBe(c.id);
    }
  });

  it("is only added when set: the plain id is unchanged and differs", () => {
    const plain = policyId({ preview: H, battle: "b".repeat(64) }, "sample");
    expect(plain).toBe("policy:27d845e5bfc0f2d3abfec63197dd7c491189bf77578348114f087f3f532d31c2");
    expect(plain).not.toBe(ADR_VECTOR);
  });

  const good = (): NativeWaveInference => structuredClone((vectors.policy_ids[0] as Vectors["policy_ids"][number]).inference);
  const bad: [string, (i: Record<string, unknown>) => void][] = [
    ["device", (i) => (i.device = "cpu")],
    ["tf32", (i) => (i.tf32 = true)],
    ["precision", (i) => (i.precision = "bf16")],
    ["extra key", (i) => (i.extra = 1)],
    ["no buckets", (i) => (i.buckets = [])],
    ["buckets not an array", (i) => (i.buckets = "x")],
    ["unsorted buckets", (i) => (i.buckets = [{ max_candidates: 8, rows: 1 }, { max_candidates: 8, rows: 1 }])],
    ["zero size", (i) => (i.buckets = [{ max_candidates: 0, rows: 1 }])],
    ["bucket key missing", (i) => (i.buckets = [{ max_candidates: 8 }])],
    ["short commit", (i) => (i.native_observation = { commit: "d".repeat(39), corpus_sha256: "e".repeat(64) })],
    ["upper-case corpus hash", (i) => (i.native_observation = { commit: "d".repeat(40), corpus_sha256: "E".repeat(64) })],
    ["observation not an object", (i) => (i.native_observation = null)],
  ];
  for (const [name, mutate] of bad) {
    it(`refuses ${name}`, () => {
      const inference = good();
      mutate(inference as unknown as Record<string, unknown>);
      expect(() => policyId({ preview: H, battle: H }, "sample", {}, undefined, undefined, undefined, inference)).toThrow(PolicyProtocolError);
    });
  }
});
