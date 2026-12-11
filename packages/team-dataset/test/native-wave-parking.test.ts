// Legality-miss parking and tail mitigation on the orchestration side (ADR-033 section 5, #1596): the cycle rules of `LegalityParking`, and the four-way batch
// invariance gate: no parking, random forced parking, a pre-warmed cache and every miss blocked give byte-identical records and steps, whatever order the games end in.
import { describe, expect, it } from "vitest";
import { LegalityParking } from "../src/native-wave-parking.ts";
import { waveBackend } from "../src/native-wave-host.ts";
import { WaveCounters } from "../src/native-wave-counters.ts";
import { fakeWaveHost, lookupsOf } from "./support/fake-wave-host.ts";
import type { GamePlan } from "@areneon/showdown-bridge";
import type { NativeGameRecord } from "@areneon/showdown-bridge";

describe("LegalityParking", () => {
  it("lets every request go on with no parking, and leaves the cache alone", () => {
    const parking = new LegalityParking({ mode: "off" });
    expect(parking.cycle([{ slot: 1, key: "b" }, { slot: 0, key: "a" }], 2)).toEqual({ proceed: [0, 1], parked: [], blocked: 0 });
    expect(parking.cache.size).toBe(0);
    expect(parking.counters).toEqual({ cycles: 1, decisions: 2, parked_cycles: 0, blocked: 0 });
  });

  it("goes on at a hit, parks a miss for one cycle, and has the key from the next cycle on", () => {
    const parking = new LegalityParking({ mode: "warm", warm: ["hit"] });
    expect(parking.cycle([{ slot: 0, key: "hit" }, { slot: 1, key: "miss" }], 2)).toEqual({ proceed: [0], parked: [1], blocked: 0 });
    expect(parking.cache.has("miss")).toBe(false);
    // the parked slot goes on at once, and another slot asking the same key now hits
    expect(parking.cycle([{ slot: 1, key: "miss" }, { slot: 2, key: "miss" }], 2)).toEqual({ proceed: [1, 2], parked: [], blocked: 0 });
    expect(parking.cache.has("miss")).toBe(true);
    expect(parking.counters).toMatchObject({ cycles: 2, decisions: 3, parked_cycles: 1 });
    expect(parking.parkedPerDecisionPpm()).toBe(333_333);
  });

  it("parks a slot only once for a miss: the cycle after the answer it goes on, even for a key it asks again", () => {
    const parking = new LegalityParking({ mode: "warm" });
    expect(parking.cycle([{ slot: 0, key: "k" }], 1).parked).toEqual([0]);
    expect(parking.cycle([{ slot: 0, key: "k" }], 1).proceed).toEqual([0]);
    expect(parking.cycle([{ slot: 0, key: "k2" }], 1).parked).toEqual([0]);
  });

  it("blocks every miss in mode blocked, and the answer is in the cache at once", () => {
    const parking = new LegalityParking({ mode: "blocked" });
    expect(parking.cycle([{ slot: 0, key: "a" }, { slot: 1, key: "a" }], 2)).toEqual({ proceed: [0, 1], parked: [], blocked: 2 });
    expect(parking.cache.has("a")).toBe(true);
    expect(parking.cycle([{ slot: 0, key: "a" }], 1).blocked).toBe(0);
    expect(parking.counters.blocked).toBe(2);
  });

  it("blocks instead of parking below the live-slot threshold (tail mitigation)", () => {
    const parking = new LegalityParking({ mode: "warm", tail_threshold: 4 });
    expect(parking.cycle([{ slot: 0, key: "a" }], 3)).toEqual({ proceed: [0], parked: [], blocked: 1 });
    expect(parking.cycle([{ slot: 0, key: "b" }], 4).parked).toEqual([0]);
  });

  it("forces parking in mode random from a seed: the same seed gives the same cycles, another seed another, and a parked slot always goes on next", () => {
    const run = (seed: number): unknown[] => {
      const parking = new LegalityParking({ mode: "random", seed });
      const requests = Array.from({ length: 16 }, (_, slot) => ({ slot, key: `k${slot}` }));
      return [parking.cycle(requests, 16), parking.cycle(requests, 16)];
    };
    expect(run(7)).toEqual(run(7));
    expect(run(7)).not.toEqual(run(8));
    const [first, second] = run(7) as { proceed: number[]; parked: number[] }[];
    expect(first?.parked.length).toBeGreaterThan(0);
    expect(first?.proceed.length).toBeGreaterThan(0);
    for (const slot of first?.parked ?? []) expect(second?.proceed).toContain(slot);
  });

  it("starts the random stream at seed 0 when none is given, and reports no parking for no decision", () => {
    const parking = new LegalityParking({ mode: "random" });
    expect(parking.parkedPerDecisionPpm()).toBe(0);
    expect(parking.cycle([{ slot: 0, key: "a" }], 1).proceed.length + parking.counters.parked_cycles).toBe(1);
  });
});

const entries = (count: number): GamePlan[] => Array.from({ length: count }, (_, game) => ({ game, seed: `sodium,${String(game).padStart(32, "0")}`, teams: { p1: game % 3, p2: (game + 1) % 3 } }) as unknown as GamePlan);

/** What a generation takes from a mode: the records and the recorded steps in plan order, and the order the games ended in. */
async function playMode(mode: "off" | "random" | "warm" | "blocked", options: { tail_threshold?: number; slots?: number; warm?: string[] } = {}) {
  const host = fakeWaveHost({ mode, seed: 11, ...options });
  const counters = new WaveCounters();
  const backend = waveBackend({ host, engine: null as never, format_id: "f", teams: [], max_turns: 100, backend_commit: "c".repeat(40), policy_id: "policy:x", threads: 4, forced: () => null as never, counters });
  const records: NativeGameRecord[] = [];
  const plan = entries(24);
  for await (const item of backend.play(plan, null as never, { generation: 1, attempt: 1, ledger_hash: "ledger" })) records.push(item as NativeGameRecord);
  const steps = plan.map((entry) => backend.steps(backend.id(entry)));
  return { bytes: JSON.stringify({ records, steps }), arrival: (host.arrivals[0] ?? []).join(","), host, counters };
}

describe("batch invariance (#1596): no parking, random forced parking, a pre-warmed cache and all misses blocked", () => {
  it("gives byte-identical records and steps in four ways, though the games end in different orders", async () => {
    const [off, random, warm, blocked] = await Promise.all([playMode("off"), playMode("random"), playMode("warm"), playMode("blocked")]);
    expect(random.bytes).toBe(off.bytes);
    expect(warm.bytes).toBe(off.bytes);
    expect(blocked.bytes).toBe(off.bytes);
    expect(JSON.parse(off.bytes).records).toHaveLength(24);
    // the negative control: the modes do park differently, so the equality above is not vacuous
    expect(random.host.parking?.counters.parked_cycles).toBeGreaterThan(0);
    expect(new Set([off.arrival, random.arrival, warm.arrival, blocked.arrival]).size).toBeGreaterThan(1);
  });

  it("is invariant in a cold cache with parking and with the tail threshold blocking, and with fewer slots than games", async () => {
    const reference = (await playMode("off")).bytes;
    const cold = await playMode("warm", { slots: 5, warm: [] });
    // a cold cache: every key is a miss first
    expect(cold.host.parking?.counters.parked_cycles).toBeGreaterThan(0);
    expect(cold.bytes).toBe(reference);
    expect((await playMode("warm", { tail_threshold: 6, slots: 8, warm: [] })).bytes).toBe(reference);
    expect((await playMode("random", { slots: 3 })).bytes).toBe(reference);
  });

  it("reports parked cycles per decision (O-d), none when every miss is blocked", async () => {
    const blocked = await playMode("blocked");
    expect(blocked.host.parking?.parkedPerDecisionPpm()).toBe(0);
    expect(blocked.host.parking?.counters.blocked).toBeGreaterThan(0);
    const cold = await playMode("warm", { slots: 5, warm: [] });
    expect(cold.host.parking?.parkedPerDecisionPpm()).toBeGreaterThan(0);
    expect(lookupsOf(0).length).toBe(2);
  });
});
