// The thread budget of a native wave generation and the number of routed Showdown processes (ADR-032 section 1). Within a 24-thread budget the Rust
// pool takes what the Python host (2), the Episode writers and the routed Showdown game processes leave: `T_rust = 24 - 2 - W - ceil(1.4 * R)`, a routed
// process costing about 1 core plus 0.3 to 0.4 for its stdio worker. R changes nothing a game computes: it is an operational value, reported per generation.

export class WaveBudgetError extends Error {
  override name = "WaveBudgetError";
}

/** The threads a play process counts on when it is not told its own (`--native-unit-threads`). */
export const TOTAL_THREADS = 24;
export const PYTHON_THREADS = 2;
export const MAX_ROUTED = 8;
export const DEFAULT_ROUTED = 4;

/** The cores budgeted for `routed` processes: ceil(1.4 * R) in integers. */
export const routedCores = (routed: number): number => Math.floor((7 * routed + 4) / 5);

export interface ThreadBudget {
  rust: number;
  python: number;
  writers: number;
  routed_processes: number;
  routed_cores: number;
}

const integer = (what: string, value: number, min: number, max: number): void => {
  if (!Number.isSafeInteger(value) || value < min || value > max) throw new WaveBudgetError(`${what} is a whole number from ${min} to ${max}`);
};

/** The split of the budget for `writers` Episode writers and `routed` routed processes; the Rust pool needs at least one thread. */
export function threadBudget(input: { writers: number; routed: number; total?: number }): ThreadBudget {
  const total = input.total ?? TOTAL_THREADS;
  integer("the thread total", total, PYTHON_THREADS + 1, 1024);
  integer("the writers", input.writers, 0, 64);
  integer("the routed processes", input.routed, 0, MAX_ROUTED);
  const cores = routedCores(input.routed);
  const rust = total - PYTHON_THREADS - input.writers - cores;
  if (rust < 1) throw new WaveBudgetError("the writers and the routed processes leave the Rust pool no thread");
  return { rust, python: PYTHON_THREADS, writers: input.writers, routed_processes: input.routed, routed_cores: cores };
}

/** What the previous generation's run metrics say about the two sides' cost. */
export interface RoutedMetrics {
  /** Wall milliseconds one routed Showdown game takes on one process. */
  routed_ms_per_game: number;
  /** Core microseconds one native decision costs. */
  native_us_per_decision: number;
}

/**
 * R so that the routed games and the native waves are expected to finish together: the R in 1 to 8 whose slower side is the shortest (the smaller R on a tie).
 * No routed game needs no process; with no metrics yet the default is 4, never above the number of routed games.
 */
export function chooseRouted(input: { routed_games: number; native_decisions: number; writers: number; metrics?: RoutedMetrics; total?: number }): number {
  integer("the routed games", input.routed_games, 0, Number.MAX_SAFE_INTEGER);
  integer("the native decisions", input.native_decisions, 0, Number.MAX_SAFE_INTEGER);
  if (input.routed_games === 0) return 0;
  const { metrics } = input;
  if (metrics === undefined) return Math.min(DEFAULT_ROUTED, input.routed_games);
  integer("routed_ms_per_game", metrics.routed_ms_per_game, 0, Number.MAX_SAFE_INTEGER);
  integer("native_us_per_decision", metrics.native_us_per_decision, 0, Number.MAX_SAFE_INTEGER);
  let best = 1;
  let bestWall = Number.POSITIVE_INFINITY;
  for (let routed = 1; routed <= Math.min(MAX_ROUTED, input.routed_games); routed++) {
    let rust: number;
    try {
      rust = threadBudget({ writers: input.writers, routed, ...(input.total === undefined ? {} : { total: input.total }) }).rust;
    } catch {
      break; // no thread is left for the Rust pool at this R or any larger
    }
    const routedWall = Math.ceil((input.routed_games * metrics.routed_ms_per_game) / routed);
    const nativeWall = Math.ceil((input.native_decisions * metrics.native_us_per_decision) / (1000 * rust));
    const wall = Math.max(routedWall, nativeWall);
    if (wall < bestWall) {
      best = routed;
      bestWall = wall;
    }
  }
  return best;
}
