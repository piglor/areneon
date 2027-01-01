// What playing native games takes, whether a process plays a whole generation (`native-generation.ts`) or one share of it (`native-share.ts`): the routing over
// the generation's plan, and the `native` seam of the generation code with the writers' tensor audit.
import { gameEntities, routePlan, type RouteCounts, type SheetRouteData, type Standing } from "@areneon/native-engine-bridge";
import type { FormTable } from "@areneon/differential/battle";
import type { GamePlan, GenerationOptions, NativeAttemptResult, NativePlay, NativeWriterOptions, RecordWriter, SheetBuild } from "@areneon/showdown-bridge";
import { poolHash } from "./differential-battle.ts";
import type { RecordReader } from "./held-record.ts";
import { keepingDigests, type RecordedDigests } from "./native-audit-floor.ts";
import type { NativeBackend } from "./native-host.ts";

export type AuditDigest = NonNullable<NativeWriterOptions["audit"]>;

export interface RoutingInput {
  options: Pick<GenerationOptions, "config" | "policy_id" | "pool">;
  forms: FormTable;
  /** Test seams: the routing (default `routePlan`) and a game's entities (default the forms table's). */
  route?: (plan: readonly { game: number }[], standing: Standing) => ReadonlySet<number>;
  entities?: (entry: { game: number; teams: { p1: number; p2: number } }) => string[];
  /** The actor-id prefixes the backend plays natively (default the router's: the learned pair, `random-legal` and `actor-rule`); the wave path adds the native damage-aware seat. */
  native_actors?: readonly string[];
  /** Set when the encoder builds `opponent_sheet` blocks: the belief's data, so the router also sends a game whose blocks can ask about an unadmitted entity to Showdown (the native rows' `unadmitted`). */
  sheet?: SheetRouteData | undefined;
}

export interface Routing {
  /** The games of the plan the native backend plays under this standing. */
  route: (plan: readonly GamePlan[], standing: Standing) => ReadonlySet<number>;
  /** The default router's counts of its latest call; null when a test seam routed. */
  counts: () => RouteCounts | null;
  entities: (entry: GamePlan) => string[];
}

/** The routing of a generation: a function of its whole plan and the standing. */
export function nativeRouting(input: RoutingInput): Routing {
  const { config, policy_id, pool } = input.options;
  const sideId = (entry: GamePlan, seat: "p1" | "p2"): string => (entry.opponent !== "self" && entry.policy_seat !== seat ? entry.opponent.policy_id : policy_id);
  let latest: RouteCounts | null = null;
  const routed = (plan: readonly GamePlan[], standing: Standing): ReadonlySet<number> => {
    const { routes, counts } = routePlan({
      games: plan.map((e) => ({ game: e.game, teams: e.teams, actors: { p1: sideId(e, "p1"), p2: sideId(e, "p2") } })),
      standing,
      teams: pool.teams,
      forms: input.forms,
      pool_hash: poolHash(pool),
      ...(input.native_actors === undefined ? {} : { native_actors: input.native_actors }),
      ...(input.sheet === undefined ? {} : { sheet: input.sheet }),
      opponent_sheet: config.model.encoder.options?.opponent_sheet !== undefined,
    });
    latest = counts;
    return new Set(routes.filter((r) => r.route === "native").map((r) => r.game));
  };
  return {
    route: input.route ?? routed,
    counts: () => latest,
    entities: input.entities ?? ((entry) => gameEntities(pool.teams[entry.teams.p1] as never, pool.teams[entry.teams.p2] as never, input.forms)),
  };
}

export interface NativeSeamInput {
  backend: NativeBackend;
  ctx: Parameters<NativeBackend["play"]>[2];
  /** The games the native backend plays, of those this process plays. */
  routed: ReadonlySet<number>;
  /** The directory the writers leave the verified Episodes' training examples in. */
  spool: string;
  writers: number;
  sheet_build?: SheetBuild;
  /** Writes each finished game elsewhere (`writer-pool.ts`). */
  record_writer?: RecordWriter;
  /** Reads each finished game's line where it will be written; needs `record_writer` of the same threads. */
  record_reader?: RecordReader;
  /** The writers' tensor audit: `game` narrows it to some plan indices, `seat` to some seats. */
  audit?: { digest: AuditDigest; seat?: (side: string) => boolean; game?: (plan_index: number) => boolean };
  /** Called once the writers have ended, with what they wrote: before the pass that writes missing rows files and before the stream. */
  written?: (result: NativeAttemptResult) => void;
  /** Keep each native game's recorded digests. */
  keep_digests: boolean;
}

export interface NativeSeam {
  native: NativePlay;
  seen: {
    /** What the writers wrote, once they have ended. */
    written?: NativeAttemptResult;
    /** The milliseconds recomputing digests took. */
    digest_ms: number;
  };
  /** The digests the loop recorded, by game (with `keep_digests`). */
  recorded: Map<number, RecordedDigests>;
  /** The audit's digest, timed into `seen`. */
  digest?: AuditDigest;
}

/** The `native` seam of the games a process plays, with what it sees kept for the checks that follow. */
export function nativeSeam(input: NativeSeamInput): NativeSeam {
  const { backend, routed, audit } = input;
  const seen: NativeSeam["seen"] = { digest_ms: 0 };
  const recorded: NativeSeam["recorded"] = new Map();
  const timed = (digest: AuditDigest): AuditDigest => async (...asked) => {
    const began = performance.now();
    try {
      return await digest(...asked);
    } finally {
      seen.digest_ms += performance.now() - began;
    }
  };
  const digest = audit === undefined ? undefined : timed(audit.digest);
  const native: NativePlay = {
    spool: input.spool,
    route: () => routed,
    writers: input.writers,
    ...(input.sheet_build === undefined ? {} : { sheet_build: input.sheet_build }),
    ...(input.record_writer === undefined ? {} : { record_writer: input.record_writer }),
    sheet_hashes: backend.sheet_hashes === true,
    ...(backend.seat_counts === undefined ? {} : { seat_counts: (game: number) => backend.seat_counts?.(game) }),
    play: (entries, tools) => {
      const played = backend.play(entries, tools, input.record_reader === undefined ? input.ctx : { ...input.ctx, read: input.record_reader });
      return input.keep_digests ? keepingDigests(played, recorded) : played;
    },
    ...(audit === undefined || digest === undefined ? {} : { audit: { digest, ...(audit.seat === undefined ? {} : { seat: audit.seat }), ...(audit.game === undefined ? {} : { game: audit.game }) } }),
    on_written: (result) => {
      seen.written = result;
      input.written?.(result);
    },
  };
  return { native, seen, recorded, ...(digest === undefined ? {} : { digest }) };
}
