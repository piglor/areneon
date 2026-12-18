// The counters of a native wave generation's play phase (ADR-032 section 8): the busy and tail shares of gate G-c and the writer timing of gate G-d.
// The host reports one sample per cycle (how long it lasted, how many slots held a live game, whether the CPU threads or the GPU were busy); the
// backend reports the time the consumer (the Episode writers) held each record. All integers (milliseconds, microseconds, ppm). Operational:
// they live in the generation's summary, outside every hash, and no record or Episode reads them.

/** G-c: at least 85% of the play wall time busy, at most 15% of it with fewer than 25% of the slots live. */
export const G_C = { busy_min_ppm: 850_000, tail_max_ppm: 150_000 } as const;
/** G-d: the writers add at most 5% to the play wall time. */
export const G_D = { added_wall_max_ppm: 50_000 } as const;
/** A cycle is in the tail when fewer than this share of the slots hold a live game (1 in 4). */
export const TAIL_DENOMINATOR = 4;

export class WaveCountersError extends Error {
  override name = "WaveCountersError";
}

export interface WaveSample {
  /** How long the cycle lasted, in whole milliseconds. */
  dt_ms: number;
  /** Slots holding a live game, and the slots in flight. */
  live: number;
  slots: number;
  /** Whether the CPU threads or the GPU were busy for the cycle. */
  busy: boolean;
}

export interface WaveStats {
  samples: number;
  play_wall_ms: number;
  busy_ms: number;
  tail_ms: number;
  busy_ppm: number;
  tail_ppm: number;
  writer_records: number;
  writer_decisions: number;
  writer_us: number;
  writer_us_per_decision: number;
  /** The writers' held time as a share of the play wall time. */
  writer_wall_ppm: number;
}

const ppm = (part: number, whole: number): number => (whole === 0 ? 0 : Math.floor((part * 1_000_000) / whole));
const whole = (what: string, value: number): void => {
  if (!Number.isSafeInteger(value) || value < 0) throw new WaveCountersError(`${what} is a whole number of at least 0`);
};

const add = (into: Record<string, number>, more: Record<string, number>): Record<string, number> => {
  const sum: Record<string, number> = Object.create(null) as Record<string, number>;
  Object.assign(sum, into);
  for (const [name, value] of Object.entries(more)) {
    whole(name, value);
    sum[name] = (Object.hasOwn(sum, name) ? (sum[name] as number) : 0) + value;
    if (!Number.isSafeInteger(sum[name])) throw new WaveCountersError(`${name} overflows a safe integer`);
  }
  return Object.fromEntries(Object.entries(sum).sort(([a], [b]) => (a < b ? -1 : 1)));
};

export class WaveCounters {
  #samples = 0;
  #wall = 0;
  #busy = 0;
  #tail = 0;
  #records = 0;
  #decisions = 0;
  #writerUs = 0;
  #hostStats: Record<string, number> | undefined;
  #stages: Record<string, number> | undefined;
  #seatShadow: { differences: number; reference_errors: number } | undefined;
  #seatsExpected = 0;
  #seatsReported = 0;

  /** One cycle of the wave. */
  sample(sample: WaveSample): void {
    whole("dt_ms", sample.dt_ms);
    whole("live", sample.live);
    whole("slots", sample.slots);
    if (sample.live > sample.slots) throw new WaveCountersError("live slots exceed the slots in flight");
    this.#samples += 1;
    this.#wall += sample.dt_ms;
    if (sample.busy) this.#busy += sample.dt_ms;
    if (sample.live * TAIL_DENOMINATOR < sample.slots) this.#tail += sample.dt_ms;
  }

  /** The time the writers held one record, and the decisions it carries. */
  writer(us: number, decisions: number): void {
    whole("writer microseconds", us);
    whole("decisions", decisions);
    this.#records += 1;
    this.#decisions += decisions;
    this.#writerUs += us;
  }

  /** What a host's `done` line carried (`stats`, `stages`): summed over the attempts of the generation. Absent when no host reported any. */
  host(stats: Record<string, number> | undefined, stages: object | undefined): void {
    if (stats !== undefined) this.#hostStats = add(this.#hostStats ?? {}, stats);
    if (stages !== undefined) this.#stages = add(this.#stages ?? {}, stages as Record<string, number>);
  }

  /** How many damage-aware seats a play's request seats: each must come back as a report in the `done` line. */
  expectSeats(count: number): void {
    whole("expected seat reports", count);
    this.#seatsExpected += count;
  }

  /** A skipped game's damage-aware seats: no report comes for them, so they are not awaited. */
  skipSeats(count: number): void {
    whole("skipped seat reports", count);
    this.#seatsExpected = Math.max(0, this.#seatsExpected - count);
  }

  /** The damage-aware seats' shadow counts of a `done` line's `seat_reports`, summed over the reports and the attempts; a `done` line with no reports adds nothing. */
  seats(reports: readonly { shadow: Record<string, number> }[] | undefined): void {
    if (reports === undefined) return;
    this.#seatsReported += reports.length;
    const sum = this.#seatShadow ?? { differences: 0, reference_errors: 0 };
    for (const { shadow } of reports) {
      if (!Object.hasOwn(shadow, "differences") || !Object.hasOwn(shadow, "reference_errors")) throw new WaveCountersError("a seat report's shadow names its differences and its reference errors");
      const [differences, errors] = [shadow.differences as number, shadow.reference_errors as number];
      whole("shadow differences", differences);
      whole("shadow reference errors", errors);
      sum.differences += differences;
      sum.reference_errors += errors;
    }
    this.#seatShadow = sum;
  }

  /** The host's own counters and per-stage nanoseconds, for the summary's wave block (a key only when a host reported it). */
  hostReport(): { host_stats?: Record<string, number>; stages?: Record<string, number>; seat_shadow?: { differences: number; missing_reports: number; reference_errors: number } } {
    const seat = this.#seatShadow ?? (this.#seatsExpected > 0 ? { differences: 0, reference_errors: 0 } : undefined);
    return { ...(seat === undefined ? {} : { seat_shadow: { differences: seat.differences, missing_reports: Math.max(0, this.#seatsExpected - this.#seatsReported), reference_errors: seat.reference_errors } }), ...(this.#hostStats === undefined ? {} : { host_stats: { ...this.#hostStats } }), ...(this.#stages === undefined ? {} : { stages: { ...this.#stages } }) };
  }

  snapshot(): WaveStats {
    return {
      samples: this.#samples,
      play_wall_ms: this.#wall,
      busy_ms: this.#busy,
      tail_ms: this.#tail,
      busy_ppm: ppm(this.#busy, this.#wall),
      tail_ppm: ppm(this.#tail, this.#wall),
      writer_records: this.#records,
      writer_decisions: this.#decisions,
      writer_us: this.#writerUs,
      writer_us_per_decision: this.#decisions === 0 ? 0 : Math.floor(this.#writerUs / this.#decisions),
      writer_wall_ppm: ppm(this.#writerUs, this.#wall * 1000),
    };
  }
}

/** G-c on a snapshot: a play with no samples passes neither share (nothing was measured). */
export function gateC(stats: WaveStats): { busy: boolean; tail: boolean } {
  return { busy: stats.samples > 0 && stats.busy_ppm >= G_C.busy_min_ppm, tail: stats.samples > 0 && stats.tail_ppm <= G_C.tail_max_ppm };
}

/** G-d on a snapshot: the writers' share of the wall time stays within the allowed addition. */
export function gateD(stats: WaveStats): boolean {
  return stats.samples > 0 && stats.writer_wall_ppm <= G_D.added_wall_max_ppm;
}
