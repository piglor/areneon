// A fake wave host for the orchestration tests (ADR-032 L5a): no engine, no policy, no observation. A plan entry's game is a fixed record (the committed
// loop-written fixture with the entry's own identity) and a fixed number of legality lookups; the host only decides WHEN a game finishes, through the
// legality parking of `native-wave-parking.ts`, so what a game is can be told apart from when it ended.
import { readFileSync } from "node:fs";
import type { GamePlan, NativeGameRecord } from "@areneon/showdown-bridge";
import { type ParkMode, LegalityParking } from "../../src/native-wave-parking.ts";
import type { WaveEvent, WaveHost, WaveRequest, WaveStages } from "../../src/native-wave-host.ts";

const BASE = JSON.parse(readFileSync(new URL("../../../../fixtures/native-loop/fake-record.json", import.meta.url), "utf8")) as NativeGameRecord;

/** The record of a plan entry in an attempt: fixed bytes for one (entry, attempt, ledger hash). */
export const recordFor = (entry: Pick<GamePlan, "game" | "seed" | "teams">, ctx: { attempt: number; ledger_hash: string }): NativeGameRecord => ({
  ...structuredClone(BASE),
  plan_index: entry.game,
  seed: entry.seed,
  attempt: ctx.attempt,
  ledger_hash: ctx.ledger_hash,
  team_indices: { p1: entry.teams.p1, p2: entry.teams.p2 },
});

/** The recorded steps of a plan entry: a stand-in the shadow tests of the fake never read. */
export const stepsFor = (entry: Pick<GamePlan, "game">): NonNullable<Extract<WaveEvent, { kind: "record" }>["steps"]> => [{ stub: entry.game } as never];

/** The legality lookups of a game, as keys: a few games share keys, so a cache has hits as well as misses. */
export const lookupsOf = (game: number): string[] => Array.from({ length: 2 + (game % 3) }, (_, i) => `key-${(game + i) % 5}-${i}`);

export interface FakeWaveOptions {
  mode: ParkMode;
  seed?: number;
  tail_threshold?: number;
  /** Slots in flight (default: every game of the request). */
  slots?: number;
  /** Keys the cache starts with, for mode `warm`: default every key any game asks. */
  warm?: string[];
  /** What the `done` line reports (the host's own counters and the nanoseconds per stage), default nothing. */
  report?: { stats?: Record<string, number>; stages?: WaveStages };
}

export interface FakeWave extends WaveHost {
  parking: LegalityParking | null;
  requests: WaveRequest[];
  /** The plan indices in the order the games finished, per play call. */
  arrivals: number[][];
}

export function fakeWaveHost(options: FakeWaveOptions): FakeWave {
  const host: FakeWave = {
    parking: null,
    requests: [],
    arrivals: [],
    async *play(request: WaveRequest): AsyncGenerator<WaveEvent> {
      host.requests.push(request);
      const everything = request.entries.flatMap((entry) => lookupsOf(entry.game));
      const parking = new LegalityParking({ mode: options.mode, seed: options.seed ?? 1, warm: options.mode === "warm" ? (options.warm ?? everything) : [], ...(options.tail_threshold === undefined ? {} : { tail_threshold: options.tail_threshold }) });
      host.parking = parking;
      const arrival: number[] = [];
      host.arrivals.push(arrival);
      const slots = Math.min(options.slots ?? request.entries.length, request.entries.length);
      const live: ({ entry: WaveRequest["entries"][number]; cursor: number } | null)[] = Array.from({ length: slots }, () => null);
      let started = 0;
      let finished = 0;
      while (finished < request.entries.length) {
        for (let slot = 0; slot < slots; slot++) {
          const entry = request.entries[started];
          if (live[slot] === null && entry !== undefined) {
            live[slot] = { entry, cursor: 0 };
            started += 1;
          }
        }
        const waiting = live.flatMap((game, slot) => (game === null ? [] : [{ slot, key: lookupsOf(game.entry.game)[game.cursor] as string }]));
        const count = waiting.length;
        const { proceed } = parking.cycle(waiting, count);
        for (const slot of proceed) {
          const game = live[slot] as NonNullable<(typeof live)[number]>;
          game.cursor += 1;
          if (game.cursor === lookupsOf(game.entry.game).length) {
            live[slot] = null;
            finished += 1;
            arrival.push(game.entry.game);
            yield { kind: "record", record: recordFor(game.entry, request), steps: stepsFor(game.entry) };
          }
        }
        yield { kind: "sample", dt_ms: 1, live: count, slots, busy: true };
      }
      yield { kind: "done", games: request.entries.length, ...options.report };
    },
    close: () => Promise.resolve(),
  };
  return host;
}

/** A host that answers exactly these events (a function of the request, or fixed), then fails with `failure` when given. */
export function scriptedHost(events: WaveEvent[] | ((request: WaveRequest) => WaveEvent[]), failure?: Error): WaveHost & { closed: number } {
  const host = {
    closed: 0,
    async *play(request: WaveRequest): AsyncGenerator<WaveEvent> {
      for (const event of typeof events === "function" ? events(request) : events) yield event;
      if (failure !== undefined) throw failure;
    },
    close(): Promise<void> {
      host.closed += 1;
      return Promise.resolve();
    },
  };
  return host;
}
