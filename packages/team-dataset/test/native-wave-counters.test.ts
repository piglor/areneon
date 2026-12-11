// The G-c and G-d counters of a native wave generation (ADR-032 section 8): integers, from the host's samples and the writers' held time.
import { describe, expect, it } from "vitest";
import { gateC, gateD, G_C, WaveCounters, WaveCountersError } from "../src/native-wave-counters.ts";

const sample = (counters: WaveCounters, dt_ms: number, live: number, slots: number, busy = true): void => counters.sample({ dt_ms, live, slots, busy });

describe("WaveCounters", () => {
  it("starts at zero and measures nothing", () => {
    const stats = new WaveCounters().snapshot();
    expect(stats).toMatchObject({ samples: 0, play_wall_ms: 0, busy_ppm: 0, tail_ppm: 0, writer_us_per_decision: 0, writer_wall_ppm: 0 });
    expect(gateC(stats)).toEqual({ busy: false, tail: false });
    expect(gateD(stats)).toBe(false);
  });

  it("counts the busy share and the tail share in ppm, a tail cycle being one with fewer than a quarter of the slots live", () => {
    const counters = new WaveCounters();
    sample(counters, 700, 100, 100); // busy, full
    sample(counters, 150, 25, 100); // busy; exactly a quarter is not the tail
    sample(counters, 100, 24, 100, false); // idle and in the tail
    sample(counters, 50, 0, 100); // busy, tail
    expect(counters.snapshot()).toMatchObject({ samples: 4, play_wall_ms: 1000, busy_ms: 900, tail_ms: 150, busy_ppm: 900_000, tail_ppm: 150_000 });
    expect(gateC(counters.snapshot())).toEqual({ busy: true, tail: true });
  });

  it("fails G-c on a wave that was idle or in its tail too long", () => {
    const counters = new WaveCounters();
    sample(counters, 800, 10, 100, false);
    sample(counters, 200, 100, 100);
    expect(gateC(counters.snapshot())).toEqual({ busy: false, tail: false });
    expect(G_C.busy_min_ppm).toBe(850_000);
  });

  it("times the writers per decision and as a share of the play wall time (G-d)", () => {
    const counters = new WaveCounters();
    sample(counters, 1000, 10, 10);
    counters.writer(30_000, 10);
    counters.writer(10_000, 0);
    expect(counters.snapshot()).toMatchObject({ writer_records: 2, writer_decisions: 10, writer_us: 40_000, writer_us_per_decision: 4000, writer_wall_ppm: 40_000 });
    expect(gateD(counters.snapshot())).toBe(true);
    counters.writer(100_000, 1);
    expect(gateD(counters.snapshot())).toBe(false);
  });

  it("refuses a sample or a writer time that is not a whole number, and more live slots than slots", () => {
    const counters = new WaveCounters();
    expect(() => counters.sample({ dt_ms: 1.5, live: 1, slots: 2, busy: true })).toThrow(WaveCountersError);
    expect(() => counters.sample({ dt_ms: 1, live: -1, slots: 2, busy: true })).toThrow(/live is a whole number/);
    expect(() => counters.sample({ dt_ms: 1, live: 3, slots: 2, busy: true })).toThrow(/exceed/);
    expect(() => counters.writer(-1, 0)).toThrow(WaveCountersError);
    expect(() => counters.writer(1, 0.5)).toThrow(WaveCountersError);
    expect(counters.snapshot().samples).toBe(0);
  });
});
