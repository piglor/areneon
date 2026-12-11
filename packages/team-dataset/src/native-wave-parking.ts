// Legality-miss parking and its tail mitigation, on the orchestration side of the wave (ADR-033 section 5, #1596). A request whose legality key the cache
// holds goes on in the cycle it arrives. A miss parks its slot for one cycle while the service answers (the key is in the cache from the next cycle on);
// below a live-slot threshold the half-wave blocks on the service instead of parking. Parking only decides WHEN a decision is taken, never what it is:
// the four modes below (no parking, random forced parking, a pre-warmed cache, every miss blocked) must give byte-identical Episodes, rows and records.

export type ParkMode = "off" | "random" | "warm" | "blocked";

export interface ParkRequest {
  slot: number;
  /** The legality cache key of the request (SHA-256 of the JCS of the set, as the cache keys it). */
  key: string;
}

export interface ParkCycle {
  /** Slots that go on in this cycle, in slot order. */
  proceed: number[];
  /** Slots parked for one cycle. */
  parked: number[];
  /** Misses the half-wave blocked on. */
  blocked: number;
}

export interface ParkCounters {
  cycles: number;
  decisions: number;
  parked_cycles: number;
  blocked: number;
}

export interface ParkOptions {
  mode: ParkMode;
  /** Seed of the forced parking of mode `random`. */
  seed?: number;
  /** Keys the cache holds from the start; with mode `warm` every key a run asks must be among them or it parks like a miss. */
  warm?: Iterable<string>;
  /** Fewer live slots than this: a miss blocks. 0 never blocks on that account. */
  tail_threshold?: number;
}

export class LegalityParking {
  readonly cache: Set<string>;
  readonly counters: ParkCounters = { cycles: 0, decisions: 0, parked_cycles: 0, blocked: 0 };
  readonly #mode: ParkMode;
  readonly #threshold: number;
  #state: number;
  #answering = new Set<string>();
  #parked = new Set<number>();
  #pendingBlocked: string[] = [];
  #blockedNow = 0;

  constructor(options: ParkOptions) {
    this.#mode = options.mode;
    this.#threshold = options.tail_threshold ?? 0;
    this.#state = (options.seed ?? 0) >>> 0;
    this.cache = new Set(options.warm ?? []);
  }

  /** splitmix32: a seeded stream, never `Math.random`. */
  #next(): number {
    this.#state = (this.#state + 0x9e3779b9) >>> 0;
    let z = this.#state;
    z = Math.imul(z ^ (z >>> 16), 0x85ebca6b) >>> 0;
    z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35) >>> 0;
    return (z ^ (z >>> 16)) >>> 0;
  }

  /** One cycle: the requests of the slots that wait for a legality answer, and the live slots of the half-wave. */
  cycle(requests: readonly ParkRequest[], live: number): ParkCycle {
    for (const key of this.#answering) this.cache.add(key);
    this.#answering.clear();
    const out: ParkCycle = { proceed: [], parked: [], blocked: 0 };
    const parkedBefore = this.#parked;
    this.#parked = new Set();
    for (const { slot, key } of [...requests].sort((a, b) => a.slot - b.slot)) {
      if (this.#decide(slot, key, live, parkedBefore.has(slot))) {
        out.proceed.push(slot);
      } else {
        out.parked.push(slot);
        this.#parked.add(slot);
      }
    }
    for (const key of this.#pendingBlocked) this.cache.add(key);
    this.#pendingBlocked = [];
    out.blocked = this.#blockedNow;
    this.#blockedNow = 0;
    this.counters.cycles += 1;
    this.counters.decisions += out.proceed.length;
    this.counters.parked_cycles += out.parked.length;
    this.counters.blocked += out.blocked;
    return out;
  }

  /** Whether the slot goes on now. A slot parked last cycle always does: its answer has arrived. */
  #decide(slot: number, key: string, live: number, wasParked: boolean): boolean {
    if (this.#mode === "off" || wasParked) return true;
    if (this.#mode === "random") {
      // forced parking: about one request in two, whatever the cache holds
      if (this.#next() % 2 === 0) {
        this.#answering.add(key);
        return false;
      }
      return true;
    }
    if (this.cache.has(key)) return true;
    if (this.#mode === "blocked" || live < this.#threshold) {
      this.#pendingBlocked.push(key);
      this.#blockedNow += 1;
      return true;
    }
    this.#answering.add(key);
    return false;
  }

  /** Mean parked cycles per decision in ppm (O-d: at most 600,000 in generation 1, 400,000 from generation 5). */
  parkedPerDecisionPpm(): number {
    return this.counters.decisions === 0 ? 0 : Math.floor((this.counters.parked_cycles * 1_000_000) / this.counters.decisions);
  }
}
