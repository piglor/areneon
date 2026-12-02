// The attempt state machine of a native generation (ADR-031 section 3, ADR-032 section 7, N7 S7c). Pure orchestration over ports: the
// caller plays an attempt (routing, the native games, their Episodes in the attempt's partial directory), this module runs the shadow
// check, classifies any difference with forced draws, lets the standing decide, and either returns the committing attempt or has the
// attempt discarded and plays the generation again as attempt k+1 under the revised ledger. A privacy canary failure halts native play
// at once and the generation is re-played on Showdown. It writes no file: the standing's events are staged and appended by the
// driver's one event writer (`backend_events.py`), the discard and the commit are the driver's.
import { admissionHash, type BackendAdmission, type BackendEvent, checkClearHeads, readBackendAdmission, readBackendEvents, type RoutingPolicy } from "@areneon/differential";
import { classifyDifferences, type DifferenceClass, type ForcedOutcome } from "./classify.ts";
import { type ShadowInput, type ShadowReport, runShadow } from "./shadow.ts";
import { afterShadow, type Decision, haltOnCanary, type Mode, newStanding, nextAttempt, restoreHistory, type Standing, StandingError } from "./standing.ts";

/** What one attempt's play hands the machine: the native games and what the shadow check replays them with. */
export interface AttemptPlay extends Omit<ShadowInput, "generation" | "attempt" | "ledger" | "routing_format"> {
  /** The privacy canary or the invariance check failed on this attempt's games or rows (ADR-031 section 3, T3). */
  canary_failed?: boolean;
}

export interface GenerationPorts {
  /** UTC seconds, read when each event is written (an event's time never goes back before the log's last). */
  now(): number;
  /** Play the generation as `attempt` under `standing` (its mode and ledger decide the routing) and leave its files in the attempt's partial directory. */
  play(attempt: { generation: number; attempt: number; standing: Standing }): Promise<AttemptPlay>;
  /** The native replay of one differing game with the reference's draws forced (ADR-031 section 3). */
  forced(game: string): Promise<ForcedOutcome>;
  /** Drop everything the attempt wrote: nothing of a discarded attempt reaches a stream. */
  discard(generation: number, attempt: number): Promise<void>;
  /** A seam for tests: the shadow check (default `runShadow`). */
  shadow?: (input: ShadowInput) => Promise<ShadowReport | null>;
}

export interface AttemptRecord {
  attempt: number;
  /** The class of each differing or reference-limit game of the shadow check, in sample order (diagnostic detail). */
  classes: { game: string; class: DifferenceClass }[];
  decision: Decision;
  canary_failed: boolean;
}

export interface GenerationResult {
  standing: Standing;
  committed_attempt: number;
  attempts: AttemptRecord[];
}

/**
 * A generation that did not commit: attempts ran out, or a port failed. Every attempt it played is discarded. `standing` holds the
 * events the generation wrote before it stopped (ledger, taint, mode, canary_failure), which the driver appends to the run's log;
 * `cause` is the failure of a port, when there was one (the message is then its message).
 */
export class GenerationAbort extends StandingError {
  override name = "GenerationAbort";
  readonly standing: Standing;
  readonly attempts: readonly AttemptRecord[];
  /** True when dropping the failed attempt's files failed too: they may remain, and the caller must clean them. */
  readonly discard_failed: boolean;
  constructor(message: string, standing: Standing, attempts: readonly AttemptRecord[], cause?: unknown, discard_failed = false) {
    super(message, cause === undefined ? undefined : { cause });
    this.standing = standing;
    this.attempts = attempts;
    this.discard_failed = discard_failed;
  }
}

export const DEFAULT_MAX_ATTEMPTS = 8;

const lastAt = (standing: Standing): number => standing.events.reduce((last, e) => Math.max(last, e.at), 0);
/** The time of the next event: the clock's reading, which must be an integer and not before the log's last event. */
const stamp = (ports: GenerationPorts, standing: Standing): number => {
  const now = ports.now();
  if (!Number.isInteger(now) || now < 0) throw new StandingError("the clock reads a non-negative integer of seconds");
  if (now < lastAt(standing)) throw new StandingError("the clock went back before the log's last event");
  return now;
};
const entitiesOfGames = (games: readonly { entities: readonly string[] }[]): string[] => [...new Set(games.flatMap((g) => g.entities))].sort();

/**
 * Play `generation` until an attempt commits. Throws a `GenerationAbort` (a `StandingError`) when `max_attempts` attempts were all
 * discarded or a port failed; each attempt that did not commit is discarded first, and the abort carries the standing's events.
 */
export async function runGeneration(start: Standing, generation: number, ports: GenerationPorts, options: { max_attempts?: number; last_committed?: number } = {}): Promise<GenerationResult> {
  const max = options.max_attempts ?? DEFAULT_MAX_ATTEMPTS;
  if (!Number.isInteger(max) || max < 1) throw new StandingError("max_attempts is an integer of at least 1");
  // Showdown generations leave no history: the log's events and the caller's `last_committed` name them.
  // `last_committed` is the driver's own list of committed generations (Showdown ones included) and is authoritative; without it the
  // history and the log's events stand in, so a generation the log names is never played again by mistake.
  const historyMax = start.history.reduce((last, h) => Math.max(last, h.generation), 0);
  const committed = Math.max(historyMax, options.last_committed ?? start.events.reduce((last, e) => Math.max(last, e.generation), 0));
  if (!Number.isInteger(generation) || generation <= committed) throw new StandingError("the generation is an integer after the last committed generation");
  const shadow = ports.shadow ?? runShadow;
  let standing = start;
  const attempts: AttemptRecord[] = [];
  for (;;) {
    const attempt = nextAttempt(standing, generation);
    try {
      const { canary_failed = false, ...input } = await ports.play({ generation, attempt, standing });
      if (standing.mode !== "native" && input.games.length > 0) throw new StandingError("the attempt played native games in showdown mode");
      if (canary_failed) {
        standing = haltOnCanary(standing, { generation, attempt, at: stamp(ports, standing) });
        attempts.push({ attempt, classes: [], decision: { kind: "rerun", attempt: attempt + 1 }, canary_failed: true });
      } else {
        const report = await shadow({ ...input, generation, attempt, ledger: standing.ledger, routing_format: standing.routing.routing_format });
        const classes = report === null || (report.differences.length === 0 && report.reference_limit.length === 0) ? [] : await classifyDifferences(report, (game) => ports.forced(game));
        const out = afterShadow(standing, { generation, attempt, at: stamp(ports, standing), report, entities: entitiesOfGames(input.games), classes });
        standing = out.standing;
        attempts.push({ attempt, classes, decision: out.decision, canary_failed: false });
        if (out.decision.kind === "commit") {
          return { standing, committed_attempt: attempt, attempts };
        }
      }
    } catch (error) {
      const cleaned = await ports.discard(generation, attempt).then(() => null, (failure: unknown) => failure as Error);
      const message = cleaned === null ? (error as Error).message : `${(error as Error).message} (and discarding the attempt failed: ${cleaned.message})`;
      throw new GenerationAbort(message, standing, attempts, error, cleaned !== null);
    }
    try {
      await ports.discard(generation, attempt);
    } catch (error) {
      throw new GenerationAbort((error as Error).message, standing, attempts, error, true);
    }
    if (attempts.length >= max) throw new GenerationAbort(`the generation was not committed within ${max} attempts`, standing, attempts);
  }
}

/** What a resumed run knows: the ledger in force, its routing policy, the committed event log and the committed generations' native entities. */
export interface ResumeInput {
  ledger: BackendAdmission;
  routing: RoutingPolicy;
  events: readonly BackendEvent[];
  committed: readonly { generation: number; entities: readonly string[] }[];
  /** The chain heads the owner journaled outside the run: they must agree with the log, and every `clear` needs its own head among them (`checkClearHeads`). */
  journaled: readonly { seq: number; hash: string }[];
  /** The mode the run started in, when its log holds no `mode` event (default native). */
  initial_mode?: Mode;
}

/** Run `check`, whatever it throws a `StandingError`: a resume has one error class. */
function standingly<T>(check: () => T): T {
  try {
    return check();
  } catch (error) {
    throw error instanceof StandingError ? error : new StandingError((error as Error).message, { cause: error });
  }
}

/**
 * A standing rebuilt from the run's own records. The log is checked as a chain and against the journaled heads (a clear needs its
 * head, as `clearTaint` does); its last ledger event must be the ledger in force, and a log with no ledger event leaves the ledger
 * to be read as a ledger. Nothing of the caller's objects is kept.
 */
export function resumeStanding(input: ResumeInput): Standing {
  return standingly(() => {
    const events = readBackendEvents(structuredClone([...input.events]));
    checkClearHeads(events, input.journaled);
    const ledger = structuredClone(input.ledger);
    const last = events.filter((e) => e.kind === "ledger").at(-1);
    readBackendAdmission(ledger, { showdown_commit: ledger.showdown_commit });
    if (input.initial_mode !== undefined && input.initial_mode !== "native" && input.initial_mode !== "showdown") throw new StandingError("initial_mode is native or showdown");
    if (input.routing.routing_format !== 1 && input.routing.routing_format !== 2) throw new StandingError("routing_format is 1 or 2");
    if (last !== undefined && last.admission_hash !== admissionHash(ledger)) throw new StandingError("the log's last ledger event is not the ledger in force");
    const mode = events.filter((e) => e.kind === "mode").at(-1)?.backend_mode ?? input.initial_mode ?? "native";
    const tainted = new Set<number>();
    for (const e of events) {
      for (const g of e.generations ?? []) {
        if (e.kind === "taint") tainted.add(g);
        if (e.kind === "clear") tainted.delete(g);
      }
    }
    const differing = [...new Set(events.filter((e) => e.kind === "ledger" && e.cause === "shadow_difference").map((e) => e.generation))].sort((a, b) => a - b);
    const base = { ...newStanding(ledger, mode as Mode, structuredClone(input.routing)), events, tainted: [...tainted].sort((a, b) => a - b), differing };
    return restoreHistory(base, structuredClone([...input.committed]));
  });
}
