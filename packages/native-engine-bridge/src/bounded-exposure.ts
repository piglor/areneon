// The bounded-exposure report (ADR-031 section 3, "Power"): for defect classes rarer than the shadow can monitor, the expected number of
// contaminated native games is at most `p_bound` times the native games, reported per run (the unadmitted-pair counts are `exposure.ts`).
// `p_bound` comes from the admission corpus: zero differences in n battles bound the per-battle rate by 3/n at 95% (the rule of three; the
// 1.5e-4 of ADR-031 erratum E31.1 for 20,000 battles). All integers: rates in parts per billion, counts rounded up (an upper bound).
import { StandingError } from "./standing.ts";

const BILLION = 1_000_000_000n;

export interface BoundedExposure {
  native_games: number;
  /** The per-game contamination rate bound, parts per billion. */
  p_bound_ppb: number;
  /** `ceil(native_games * p_bound)`: the most contaminated native games expected. */
  max_expected_contaminated: number;
}

/** The 95% bound, in parts per billion, on the per-battle rate of a class a corpus of `battles` showed `differences` of (only zero is accepted). */
export function corpusBoundPpb(battles: number, differences: number): number {
  if (!Number.isInteger(battles) || battles < 1) throw new StandingError("a corpus bound needs at least one battle");
  if (differences !== 0) throw new StandingError("the rule-of-three bound holds only for a corpus with no difference");
  return Number((3n * BILLION + BigInt(battles) - 1n) / BigInt(battles));
}

const check = (value: number, max: number, what: string): void => {
  if (!Number.isInteger(value) || value < 0 || value > max) throw new StandingError(`${what} is a whole number in range`);
};

const boundOf = (native_games: number, p_bound_ppb: number): BoundedExposure => ({ native_games, p_bound_ppb, max_expected_contaminated: Number((BigInt(native_games) * BigInt(p_bound_ppb) + BILLION - 1n) / BILLION) });

/** One attempt's or generation's report. */
export function boundedExposure(native_games: number, p_bound_ppb: number): BoundedExposure {
  check(native_games, Number.MAX_SAFE_INTEGER, "the native games count");
  check(p_bound_ppb, 1_000_000_000, "the bound");
  return boundOf(native_games, p_bound_ppb);
}

/** The run's report: the games added under the loosest bound any part carries, the maximum recomputed from the sum (never a sum of rounded parts). */
export function sumBounded(parts: readonly BoundedExposure[]): BoundedExposure {
  return boundOf(
    parts.reduce((n, p) => n + p.native_games, 0),
    parts.reduce((m, p) => Math.max(m, p.p_bound_ppb), 0),
  );
}
