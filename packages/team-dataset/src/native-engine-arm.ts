// The engine-swap arms of the throughput comparison (ADR-031 milestone M-A, #1533 part d; the harness is `throughput/`). Both arms play
// the same plan of fresh battles with the same seeded random-legal choices from the same pool, so the games are the same games; they
// differ only in the engine underneath: the pinned Showdown through `runBattle` (the current training path: its runner judges every
// request with the `CloneJudge`, as today's generation does) or the native battle backend (the proposed path: candidates listed by the
// fork's port, no verdicts, which a played game never reads). Features, probes and the policy are OFF in both ("engine swap only"):
// a decision is one choice submitted to a request that needs one, and what each arm costs is engine + candidates + logs + the choice.
//
// Each arm leaves an `ArmReport` for `throughput-bench.ts run --arm command`, and a per-game digest (winner, turns and a hash of both
// players' channels) so a test, or a reader of the journal, sees that both arms played the same games.
import { createHash } from "node:crypto";
import { sha256Jcs } from "@areneon/differential";
import type { BattleBackend, BattleStepOutput, Seat } from "@areneon/differential/battle";
import {
  type ArmReport,
  type Engine,
  type GenerationTeamPool,
  type Actor,
  leagueGameStreams,
  type PokemonSet,
  randomLegal,
  randomLegalActor,
  runBattle,
} from "@areneon/showdown-bridge";

export type EngineArmKind = "showdown" | "native";

/** One game of the plan: everything follows from (fresh seed, index) alone. */
export interface PlannedGame {
  index: number;
  seed: string;
  teams: Record<Seat, PokemonSet[]>;
  /** The seeded random-legal streams of the two seats (uint32). */
  actor_seeds: Record<Seat, number>;
}

export interface GameResult {
  index: number;
  winner: Seat | null;
  turns: number;
  decisions: number;
  /** SHA-256 over both players' channel lines. */
  digest: string;
}

const PLAN_PURPOSE = "engine-arm/1";

/** Game `index` of the plan: battle seed and team draws from `leagueGameStreams`, on the loop's pool (dev and training splits only). */
export function plannedGame(seed: string, pool: GenerationTeamPool, index: number): PlannedGame {
  const streams = leagueGameStreams(`${seed}/${PLAN_PURPOSE}`, 1, index);
  return {
    index,
    seed: streams.seed,
    teams: {
      p1: pool.teams[streams.team_draws.p1 % pool.teams.length] as PokemonSet[],
      p2: pool.teams[streams.team_draws.p2 % pool.teams.length] as PokemonSet[],
    },
    actor_seeds: { p1: streams.baseline_seed, p2: (streams.baseline_seed ^ 0x9e3779b9) >>> 0 },
  };
}

export const planHash = (games: readonly PlannedGame[]): string => sha256Jcs(games.map((g) => ({ index: g.index, seed: g.seed, actor_seeds: g.actor_seeds, teams: [sha256Jcs(g.teams.p1 as never), sha256Jcs(g.teams.p2 as never)] })) as never);

const digestOf = (lines: Record<Seat, readonly string[]>): string => createHash("sha256").update(JSON.stringify([lines.p1, lines.p2])).digest("hex");

/** Play one game on the pinned engine's runner as the generation loop plays one (random-legal seats). */
export async function playShowdownGame(engine: Engine, formatId: string, game: PlannedGame, maxTurns: number): Promise<GameResult> {
  let decisions = 0;
  const counted =
    (inner: Actor): Actor =>
    (request, context) => {
      decisions += 1;
      return inner(request, context);
    };
  const record = await runBattle({
    engine,
    formatId,
    seed: game.seed,
    teams: game.teams,
    actors: { p1: counted(randomLegalActor(game.actor_seeds.p1)), p2: counted(randomLegalActor(game.actor_seeds.p2)) },
    maxTurns,
  });
  return { index: game.index, winner: record.winner, turns: record.turns, decisions, digest: digestOf(record.channels) };
}

const SEATS: readonly Seat[] = ["p1", "p2"];

interface Live {
  game: PlannedGame;
  handle: string;
  rng: Record<Seat, number>;
  lines: Record<Seat, string[]>;
  /** The choices of each seat's open request: non-pending ones and pending ones, in the engine's canonical order. */
  open: Record<Seat, { choices: string[]; pending: string[] } | null>;
  decisions: number;
  turns: number;
}

/** Read a step's output into the game's lines and open requests (a wait request leaves a seat with nothing to choose). */
function absorb(live: Live, out: BattleStepOutput): void {
  for (const seat of SEATS) {
    live.lines[seat].push(...out.channels[seat]);
    const requests = out.requests[seat];
    const last = requests[requests.length - 1];
    if (last !== undefined) {
      const mask = last.mask;
      live.open[seat] = out.ended || mask === undefined ? null : { choices: mask.filter((m) => m.verdict === "legal").map((m) => m.choice), pending: mask.filter((m) => m.verdict !== "legal").map((m) => m.choice) };
    }
  }
  live.turns = out.turns;
}

/**
 * Play `games` on a battle backend, `concurrency` at a time, every live battle of a group stepped together in one call. The seats
 * choose with `randomLegal` over the candidates the backend lists (non-pending first), from the plan's seeds; a battle past
 * `maxTurns` is cut by the `forcetie` command as the runner cuts it.
 */
export function playOnBackend(backend: BattleBackend, formatId: string, games: readonly PlannedGame[], maxTurns: number, concurrency: number): GameResult[] {
  const results: GameResult[] = [];
  for (let first = 0; first < games.length; first += concurrency) {
    const group = games.slice(first, first + concurrency);
    const started = backend.start(group.map((g) => ({ battle_id: `arm/${g.index}`, format_id: formatId, seed: g.seed, teams: g.teams as never, draws: [] })));
    let live: Live[] = [];
    group.forEach((game, i) => {
      const s = started[i];
      if (s === undefined || !s.ok) throw new Error(`the backend refused game ${game.index}`);
      const l: Live = { game, handle: s.result.handle, rng: { ...game.actor_seeds }, lines: { p1: [], p2: [] }, open: { p1: null, p2: null }, decisions: 0, turns: 0 };
      absorb(l, s.result.output);
      if (s.result.output.ended) results.push(finish(l, s.result.output));
      else live.push(l);
    });
    while (live.length > 0) {
      const batch = live.map((l) => {
        if (l.turns > maxTurns) return { handle: l.handle, actions: [{ kind: "command" as const, command: "forcetie" as const }], draws: [] };
        const actions = SEATS.flatMap((seat) => {
          const open = l.open[seat];
          if (open === null) return [];
          const pick = randomLegal(open, l.rng[seat]);
          l.rng[seat] = pick.state;
          l.decisions += 1;
          l.open[seat] = null;
          return [{ kind: "choice" as const, seat, choice: pick.choice }];
        });
        return { handle: l.handle, actions, draws: [] };
      });
      const outs = backend.step(batch);
      const next: Live[] = [];
      live.forEach((l, i) => {
        const o = outs[i];
        if (o === undefined || !o.ok) throw new Error(`the backend refused a step of game ${l.game.index}`);
        absorb(l, o.result);
        if (o.result.ended) results.push(finish(l, o.result));
        else next.push(l);
      });
      live = next;
    }
    backend.release(group.map((_, i) => (started[i] as { ok: true; result: { handle: string } }).result.handle));
  }
  return results.sort((a, b) => a.index - b.index);
}

function finish(l: Live, out: BattleStepOutput): GameResult {
  return { index: l.game.index, winner: out.winner, turns: out.turns, decisions: l.decisions, digest: digestOf(l.lines) };
}

export interface ArmReportInput {
  kind: EngineArmKind;
  games: readonly PlannedGame[];
  results: readonly GameResult[];
  pool_id: string;
  pool_hash: string;
  max_turns: number;
  concurrency: number;
  phases: { name: string; kind: "warmup" | "play" | "teardown"; wall_ms: number }[];
  /** Milliseconds the TS side waited on the native server (native arm only). */
  server_ms?: number;
}

/** The `ArmReport` of an engine arm. */
export function engineArmReport(input: ArmReportInput): ArmReport {
  const decisions = input.results.reduce((n, r) => n + r.decisions, 0);
  const label = input.kind === "showdown" ? "Pinned Showdown through runBattle (CloneJudge verdicts included), random-legal seats, engine swap only" : "Native battle backend (no verdicts), random-legal seats, engine swap only";
  return {
    schema_version: 1,
    arm: {
      id: input.kind === "showdown" ? "showdown-engine" : "native-engine",
      label,
      parameters: [{ name: "concurrency", value: input.kind === "showdown" ? 1 : input.concurrency }, { name: "max_turns", value: input.max_turns }],
    },
    plan: { pool_id: input.pool_id, pool_hash: input.pool_hash, plan_hash: planHash(input.games), config_hash: sha256Jcs({ purpose: PLAN_PURPOSE, max_turns: input.max_turns }) },
    counts: { games: input.results.length, games_forfeited: 0, games_on_showdown: input.kind === "showdown" ? input.results.length : 0, decisions, scripted_decisions: 0 },
    phases: input.phases.map((p) => ({ ...p, cpu_ms: null })),
    stages: input.server_ms === undefined ? [] : [{ name: "native_server_wait", ms: Math.round(input.server_ms) }],
    gpu_used: false,
  };
}
