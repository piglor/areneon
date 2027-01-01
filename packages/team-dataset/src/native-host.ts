// The native engine as the host of a generation's native games (ADR-031 section 3, ADR-032 section 7, N7 S7f): a `NativeBackend` over the
// Ninjask battle backend. It plays each routed game with `playBackendGame` (natural mode, no judging: a game that is played, not compared),
// keeps the steps and choices for the shadow check, replays a game on the pinned Showdown from its plan entry and recorded choices, and,
// for a differing game, replays the Showdown trace on the same engine in forced mode (draws taken from the trace).
import type { BattleBackend, BattleTrace } from "@areneon/differential/battle";
import { compareBattles } from "@areneon/differential/battle";
import { type ForcedOutcome, type NativeBattleOptions, nativeBattleBackend, PLAY_JUDGE, playBackendGame, REFERENCE_LIMIT } from "@areneon/native-engine-bridge";
import { type Engine, type GamePlan, type HeldRecord, type NativeForfeit, type NativeGameRecord, type NativeSkip, type NativeTools, type PokemonSet, recordBattleTrace, replayActor } from "@areneon/showdown-bridge";
import type { BattleStepOutput } from "@areneon/differential/battle";
import type { RecordReader } from "./held-record.ts";

/** What the generation host needs of a native backend. */
export interface NativeBackend {
  /** Play the routed games; each record's steps and choices stay available to `steps` and `replay` until `forget`. */
  play(entries: readonly GamePlan[], tools: NativeTools, ctx: { generation: number; attempt: number; ledger_hash: string; /** The native games the cap on skipped games is a share of, when `entries` are a part of a generation's (default: `entries`). */ skips_of?: number; /** Reads the record lines of a wave host elsewhere; a backend without such lines leaves it unused. */ read?: RecordReader }): AsyncIterable<NativeGameRecord | HeldRecord | NativeForfeit | NativeSkip>;
  /** The id the shadow check names a played game by. */
  id(entry: Pick<GamePlan, "game">): string;
  /** Whether the game was played to an end (a forfeited game has no steps to shadow). */
  has(id: string): boolean;
  steps(id: string): readonly BattleStepOutput[];
  replay(id: string): Promise<BattleTrace | typeof REFERENCE_LIMIT>;
  /** The games the shadow check will ask `replay` for: a backend with threads for it starts on them now. Without it, or for a game not named, `replay` does the work. */
  ahead?(ids: readonly string[]): void;
  forced(id: string): Promise<ForcedOutcome>;
  /** The counts of a game's native damage-aware seat, once the attempt's play has ended (the wave host reports them in its done line); absent for a backend that seats none. */
  seat_counts?(game: number): Readonly<Record<string, number>> | undefined;
  /** Whether its records name the opponent sheet block of every policy decision by its hash (the wave loop's do; seats this process builds have none). */
  sheet_hashes?: boolean;
  /** Drop what the attempt kept. */
  forget(): void;
  backend_commit: string;
  close(): Promise<void>;
}

export interface NativeHostOptions {
  engine: Engine;
  /** The server command and the fork's commit, as `nativeBattleBackend` takes them. */
  command: NativeBattleOptions["command"];
  backend_commit: string;
  format_id: string;
  teams: readonly (readonly PokemonSet[])[];
  max_turns: number;
  /** Test seam: the backend a game is played on (default the native one) and the forced-mode backend. */
  natural?: () => BattleBackend;
  forcedBackend?: () => BattleBackend;
}

interface Kept {
  entry: GamePlan;
  steps: BattleStepOutput[];
  choices: NativeGameRecord["choices"];
  trace?: BattleTrace;
}

export function nativeHost(options: NativeHostOptions): NativeBackend {
  const kept = new Map<string, Kept>();
  const backends: { close(): void; closeAndWait?(): Promise<void> }[] = [];
  const open = (mode: "natural" | "forced", make: (() => BattleBackend) | undefined): BattleBackend => {
    const backend = make?.() ?? nativeBattleBackend(options.engine, { command: options.command, backend_commit: options.backend_commit, mode, judge: mode === "natural" ? PLAY_JUDGE : "all" });
    backends.push(backend as never);
    return backend;
  };
  let natural: BattleBackend | null = null;
  let forcedBackend: BattleBackend | null = null;
  const id = (entry: Pick<GamePlan, "game">): string => `game-${entry.game}`;
  const teamsOf = (entry: GamePlan): { p1: PokemonSet[]; p2: PokemonSet[] } => ({ p1: options.teams[entry.teams.p1] as PokemonSet[], p2: options.teams[entry.teams.p2] as PokemonSet[] });
  const traceOf = async (name: string): Promise<BattleTrace> => {
    const game = kept.get(name) as Kept;
    if (game.trace === undefined) {
      const actors = { p1: replayActor(game.choices as never, "p1"), p2: replayActor(game.choices as never, "p2") };
      game.trace = (await recordBattleTrace(options.engine, { battle_id: name, format_id: game.entry.format_id ?? options.format_id, seed: game.entry.seed, teams: teamsOf(game.entry), actors, max_turns: options.max_turns, unjudged_runner: true })).trace as unknown as BattleTrace;
    }
    return game.trace;
  };
  return {
    backend_commit: options.backend_commit,
    id,
    async *play(entries, tools, ctx) {
      natural ??= open("natural", options.natural);
      for (const entry of entries) {
        const played = await playBackendGame({
          engine: options.engine,
          backend: natural,
          battle_id: id(entry),
          format_id: entry.format_id ?? options.format_id,
          seed: entry.seed,
          teams: teamsOf(entry),
          actors: await tools.actors(entry),
          plan_index: entry.game,
          team_indices: { p1: entry.teams.p1, p2: entry.teams.p2 },
          attempt: ctx.attempt,
          ledger_hash: ctx.ledger_hash,
          max_turns: options.max_turns,
        });
        if (played.record === null) {
          yield played.forfeit as NativeForfeit;
          continue;
        }
        kept.set(id(entry), { entry, steps: played.steps, choices: played.record.choices });
        yield played.record;
      }
    },
    has: (name) => kept.has(name),
    steps: (name) => (kept.get(name) as Kept).steps,
    replay: (name) => traceOf(name),
    async forced(name) {
      const trace = await traceOf(name);
      forcedBackend ??= open("forced", options.forcedBackend);
      const [result] = compareBattles(forcedBackend, [trace]);
      return result?.difference === null ? "equal" : "differs";
    },
    forget: () => kept.clear(),
    async close() {
      for (const backend of backends) await (backend.closeAndWait?.() ?? Promise.resolve(backend.close()));
      backends.length = 0;
    },
  };
}
