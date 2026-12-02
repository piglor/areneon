// The attempt state machine of a native generation (ADR-031 section 3, ADR-032 section 7, N7 S7c). Pure orchestration over ports: the
// caller plays an attempt (routing, the native games, their Episodes in the attempt's partial directory), this module runs the shadow
// check, classifies any difference with forced draws, lets the standing decide, and either returns the committing attempt or has the
// attempt discarded and plays the generation again as attempt k+1 under the revised ledger. A privacy canary failure halts native play
// at once and the generation is re-played on Showdown. It writes no file: the standing's events are staged and appended by the
// driver's one event writer (`backend_events.py`), the discard and the commit are the driver's.
import { admissionHash, type BackendAdmission, type BackendEvent, readBackendEvents, type RoutingPolicy } from "@areneon/differential";
import { classifyDifferences, consequenceOf, type DifferenceClass, type ForcedOutcome } from "./classify.ts";
import { type ShadowInput, runShadow } from "./shadow.ts";
import { afterShadow, type Decision, haltOnCanary, type Mode, newStanding, nextAttempt, restoreHistory, type Standing, StandingError } from "./standing.ts";

/** What one attempt's play hands the machine: the native games and what the shadow check replays them with. */
export interface AttemptPlay extends Omit<ShadowInput, "generation" | "attempt" | "ledger" | "routing_format"> {
  /** Every entity of every native game of this attempt (not only the sample): what a later revocation taints. */
  entities: readonly string[];
  /** The privacy canary or the invariance check failed on this attempt's games or rows (ADR-031 section 3, T3). */
  canary_failed?: boolean;
}

export interface GenerationPorts {
  /** UTC seconds, for the events. */
  now(): number;
  /** Play the generation as `attempt` under `standing` (its mode and ledger decide the routing) and leave its files in the attempt's partial directory. */
  play(attempt: { generation: number; attempt: number; standing: Standing }): Promise<AttemptPlay>;
  /** The native replay of one differing game with the reference's draws forced (ADR-031 section 3). */
  forced(game: string): Promise<ForcedOutcome>;
  /** Drop everything the attempt wrote: nothing of a discarded attempt reaches a stream. */
  discard(generation: number, attempt: number): Promise<void>;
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

export const DEFAULT_MAX_ATTEMPTS = 8;

/** Play `generation` until an attempt commits. Throws a `StandingError` when `max_attempts` attempts were all discarded (each discarded). */
export async function runGeneration(start: Standing, generation: number, ports: GenerationPorts, options: { max_attempts?: number } = {}): Promise<GenerationResult> {
  const max = options.max_attempts ?? DEFAULT_MAX_ATTEMPTS;
  let standing = start;
  const attempts: AttemptRecord[] = [];
  for (;;) {
    const attempt = nextAttempt(standing, generation);
    const where = { generation, attempt, at: ports.now() };
    const { entities, canary_failed = false, ...input } = await ports.play({ generation, attempt, standing });
    if (canary_failed) {
      standing = haltOnCanary(standing, where);
      await ports.discard(generation, attempt);
      attempts.push({ attempt, classes: [], decision: { kind: "rerun", attempt: attempt + 1 }, canary_failed: true });
    } else {
      const report = await runShadow({ ...input, generation, attempt, ledger: standing.ledger, routing_format: standing.routing.routing_format });
      const classes = report === null || (report.differences.length === 0 && report.reference_limit.length === 0) ? [] : await classifyDifferences(report, (game) => ports.forced(game));
      const out = afterShadow(standing, { ...where, report, entities });
      // The classes and the standing are two readings of one report: they must agree on what counts towards the fallback.
      const counts = classes.some((c) => consequenceOf(c.class).counts_for_fallback) || (report?.tally.count_mismatches ?? 0) > 0;
      if ((counts || standing.differing.includes(generation)) !== out.standing.differing.includes(generation)) throw new StandingError("the difference classes and the standing disagree about the fallback count");
      standing = out.standing;
      attempts.push({ attempt, classes, decision: out.decision, canary_failed: false });
      if (out.decision.kind === "commit") return { standing, committed_attempt: attempt, attempts };
      await ports.discard(generation, attempt);
    }
    if (attempts.length >= max) throw new StandingError(`the generation was not committed within ${max} attempts`);
  }
}

/** What a resumed run knows: the ledger in force, its routing policy, the committed event log and the committed generations' native entities. */
export interface ResumeInput {
  ledger: BackendAdmission;
  routing: RoutingPolicy;
  events: readonly BackendEvent[];
  committed: readonly { generation: number; entities: readonly string[] }[];
  /** The mode the run started in, when its log holds no `mode` event (default native). */
  initial_mode?: Mode;
}

/** A standing rebuilt from the run's own records: the log is checked as a chain, its last ledger event must be the ledger in force. */
export function resumeStanding(input: ResumeInput): Standing {
  const events = [...input.events];
  readBackendEvents(events);
  const last = events.filter((e) => e.kind === "ledger").at(-1);
  if (last !== undefined && last.admission_hash !== admissionHash(input.ledger)) throw new StandingError("the log's last ledger event is not the ledger in force");
  const mode = events.filter((e) => e.kind === "mode").at(-1)?.backend_mode ?? input.initial_mode ?? "native";
  const tainted = new Set<number>();
  for (const e of events) {
    for (const g of e.generations ?? []) {
      if (e.kind === "taint") tainted.add(g);
      if (e.kind === "clear") tainted.delete(g);
    }
  }
  const differing = [...new Set(events.filter((e) => e.kind === "ledger" && e.cause === "shadow_difference").map((e) => e.generation))].sort((a, b) => a - b);
  const base = { ...newStanding(input.ledger, mode as Mode, input.routing), events, tainted: [...tainted].sort((a, b) => a - b), differing };
  return restoreHistory(base, input.committed);
}
