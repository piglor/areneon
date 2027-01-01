// Two rounds that share the run's inference service: each wave is played on the pair of its own round, whoever had the service before it.
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { NativeRunHost } from "@areneon/showdown-bridge";
import { defaultRunHost } from "../src/native-run.ts";
import type { RecordReader } from "../src/held-record.ts";
import type { WaveEvent, WaveHost } from "../src/native-wave-host.ts";
import type { WaveRequest } from "../src/native-wave-request.ts";
import type { RunRingHost } from "../src/native-wave-run-ring.ts";
import { roundTurns } from "../src/round-turns.ts";
import { requestOf, selfEntry } from "./support/wave-pool.ts";

type Round = Parameters<NativeRunHost["begin"]>[0];
const round = (generation: number): Round => ({ generation, preview: `p${generation}`, battle: `b${generation}` });
const wave = (generation: number): WaveRequest => ({ generation }) as WaveRequest;

/** A host that says what it is asked for; a wave lasts until `go` is called. */
function fake(change: { weights?: (round: Round, nth: number) => string } = {}) {
  const log: string[] = [];
  const waves: (() => void)[] = [];
  let loads = 0;
  const state = { lost: false, gone: false, refuse: 0 };
  const host = {
    wave: {
      async *play(request: WaveRequest): AsyncGenerator<WaveEvent> {
        log.push(`wave ${request.generation}`);
        if (state.gone) throw new Error("the service is gone");
        await new Promise<void>((resolve) => waves.push(resolve));
        log.push(`played ${request.generation}`);
        yield { kind: "done" } as WaveEvent;
      },
      started: () => true,
      close: () => Promise.resolve(),
    },
    get lost_in_play() {
      return state.lost;
    },
    warm: () => undefined,
    begin: (next: Round) => {
      log.push(`load ${next.generation}`);
      if (state.refuse === next.generation) return Promise.reject(new Error("refused"));
      return Promise.resolve({ preview: next.preview, battle: change.weights?.(next, ++loads) ?? next.battle });
    },
    check: () => {
      if (state.gone) throw new Error("the service is gone");
    },
    close: () => Promise.resolve(),
  } as unknown as RunRingHost;
  const go = async (): Promise<void> => {
    await vi.waitFor(() => expect(waves.length).toBeGreaterThan(0));
    (waves.shift() as () => void)();
  };
  return { host, log, state, go };
}
const played = async (handle: unknown, request: WaveRequest): Promise<string[]> => {
  const kinds: string[] = [];
  for await (const event of (handle as WaveHost).play(request)) kinds.push(event.kind);
  return kinds;
};

describe("rounds that take turns on one service", () => {
  it("loads a round once and plays it, as without turns", async () => {
    const { host, log, go } = fake();
    const begin = roundTurns(host);
    for (const g of [1, 2]) {
      const began = await begin(round(g));
      expect(began.served).toEqual({ preview: `p${g}`, battle: `b${g}` });
      expect((began.handle as WaveHost).started?.()).toBe(true);
      const games = played(began.handle, wave(g));
      await go();
      expect(await games).toEqual(["done"]);
    }
    expect(log).toEqual(["load 1", "wave 1", "played 1", "load 2", "wave 2", "played 2"]);
  });

  it("hands on who reads the record lines", async () => {
    const { host } = fake();
    const given: unknown[] = [];
    host.wave.play = async function* (_request, read) {
      given.push(read);
      yield { kind: "done" } as WaveEvent;
    };
    const { handle } = await roundTurns(host)(round(1));
    const read: RecordReader = () => Promise.reject(new Error("not asked"));
    for await (const event of (handle as WaveHost).play(wave(1), read)) expect(event.kind).toBe("done");
    expect(given).toEqual([read]);
  });

  it("gives a round that plays once more its own pair, after the other round's wave, and then the other one its own", async () => {
    const { host, log, go } = fake();
    const begin = roundTurns(host);
    const one = await begin(round(1));
    const first = played(one.handle, wave(1));
    await go();
    await first;
    const two = await begin(round(2));
    const second = played(two.handle, wave(2));
    await vi.waitFor(() => expect(log).toContain("wave 2"));
    const again = played(one.handle, wave(1)); // the checks of round 1 failed while round 2 plays
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(log.at(-1)).toBe("wave 2");
    await go();
    await second;
    await go();
    await again;
    const more = played(two.handle, wave(2));
    await go();
    await more;
    expect(log.slice(3)).toEqual(["load 2", "wave 2", "played 2", "load 1", "wave 1", "played 1", "load 2", "wave 2", "played 2"]);
  });

  it("does not load a round while another one's wave is played", async () => {
    const { host, log, go } = fake();
    const begin = roundTurns(host);
    const one = await begin(round(1));
    const first = played(one.handle, wave(1));
    const two = begin(round(2));
    await vi.waitFor(() => expect(log).toContain("wave 1"));
    expect(log).not.toContain("load 2");
    await go();
    await first;
    await two;
    expect(log).toEqual(["load 1", "wave 1", "played 1", "load 2"]);
  });

  it("refuses other weights than the round was begun with", async () => {
    const { host } = fake({ weights: (next, nth) => `${next.battle}-${nth}` });
    const begin = roundTurns(host);
    const one = await begin(round(1));
    await begin(round(2));
    await expect(played(one.handle, wave(1))).rejects.toThrow("serves other weights for a round than before");
  });

  it("goes on with the next turn after a load or a wave that failed, and lets a host that is gone say so itself", async () => {
    const { host, log, state, go } = fake();
    const begin = roundTurns(host);
    const one = await begin(round(1));
    state.refuse = 2;
    await expect(begin(round(2))).rejects.toThrow("refused");
    const games = played(one.handle, wave(1)); // nobody's pair is loaded: round 1 loads its own again
    await go();
    await games;
    expect(log).toEqual(["load 1", "load 2", "load 1", "wave 1", "played 1"]);
    await begin(round(3));
    state.gone = true;
    await expect(played(one.handle, wave(1))).rejects.toThrow("the service is gone");
    expect(log.slice(5)).toEqual(["load 3", "wave 1"]);
    state.lost = true;
    expect(Object.keys(await begin(round(4)))).toEqual(["handle"]); // no reload: the run goes on without it
    expect(log).not.toContain("load 4");
  });
});

describe("the run's host with two rounds in play", () => {
  afterEach(() => void vi.unstubAllEnvs());

  it("plays each round of a real service process on its own weights", async () => {
    vi.stubEnv("ARENEON_WAVE_SERVICE_COMMAND", JSON.stringify([process.execPath, fileURLToPath(new URL("./support/fake-run-ring-service.ts", import.meta.url))]));
    vi.stubEnv("MODE", "ok");
    const host = defaultRunHost(2, { run_dir: "/r", next_round_early: true });
    const games = requestOf([selfEntry(0, { p1: 0, p2: 1 }), selfEntry(1, { p1: 1, p2: 0 })], undefined, 2);
    const answers = async (handle: unknown): Promise<string> => {
      const events: WaveEvent[] = [];
      for await (const event of (handle as WaveHost).play(games)) if (event.kind === "record") events.push(event);
      return JSON.stringify(events.sort((a, b) => JSON.stringify(a).localeCompare(JSON.stringify(b))));
    };
    try {
      const one = await host.begin({ generation: 1, preview: "a".repeat(64), battle: "b".repeat(64) });
      const before = await answers(one.handle);
      const two = await host.begin({ generation: 2, preview: "c".repeat(64), battle: "d".repeat(64) });
      const [other, again] = await Promise.all([answers(two.handle), answers(one.handle)]);
      expect(again).toBe(before);
      expect(other).not.toBe(before); // the stand-in's records name the weights they were played with
    } finally {
      await host.close();
    }
  }, 60_000);
});
