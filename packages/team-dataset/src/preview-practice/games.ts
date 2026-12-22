// One game of the frozen pair against itself on the pinned engine, with our Team Preview chosen by the caller or by the network. The
// caller names both teams, the seed and our choice, and gets a score back; no log, channel or observation leaves. The same function
// plays practice games (the opponent is a guess) and scoring games (the opponent is the real one).

import { type BattleRecord, type Engine, type FeatureConfigs, ForfeitSignal, type PolicyClient, type PokemonSet, policyActor, policyGame, type PolicySeat, type SyntheticTeamHashes } from "@areneon/showdown-bridge";
import { PracticeError, type Seat } from "./design.ts";

/** A pair of networks behind a policy worker. */
export interface Pair {
  readonly client: PolicyClient & { beginGame(): Promise<void> };
  readonly policy_id: string;
  /** The records the pair's candidate features are built from. */
  readonly features: FeatureConfigs;
  /** What the pair is shown as the opponent's six at Team Preview, whoever the opponent is. In battle it sees the real ones. */
  readonly blind_to?: readonly string[];
}

/** The pair that plays our seat, the engine, and the pair that plays the other seat when it is not the same one. */
export interface Players extends Pair {
  readonly engine: Engine;
  readonly format_id: string;
  readonly max_turns: number;
  readonly opponent?: Pair;
}

/** Wide, so that a busy machine never turns into a lost game. */
export const BUDGET = { preview_ms: 600_000, battle_ms: 600_000 };
/** No team is claimed to be of a verified set: every game here is of the stricter class, and nothing of it is stored. */
export const NO_KNOWN_TEAMS: SyntheticTeamHashes = new Set<string>();

export interface GameJob {
  readonly seat: Seat;
  readonly own: readonly PokemonSet[];
  readonly foe: readonly PokemonSet[];
  readonly seed: string;
  /** Names the game in the sampling stream of both seats. */
  readonly game: number;
  /** Our order, such as `1234`; null when the network samples our Team Preview too. */
  readonly order: string | null;
  /** The `|poke|` lines our seat must be shown, when the game belongs to a decision: both teams as our player saw them. */
  readonly shown?: readonly string[];
}

export interface GameScore {
  /** 2 a win, 1 a tie or the turn limit, 0 a loss. */
  readonly score2: 0 | 1 | 2;
  readonly own_order: string;
  readonly foe_order: string;
  readonly turns: number;
  /** The policy could not answer a request: the seat that lost by it. */
  readonly forfeit?: "own" | "foe";
  /** The game could not be played to an end; its kind. It has no result: `score2` is 0 and means nothing. */
  readonly incident?: string;
}

export const otherSeat = (seat: Seat): Seat => (seat === "p1" ? "p2" : "p1");
/** What Team Preview shows of both teams, from one player's channel. */
export const shownLines = (channel: readonly string[]): string[] => channel.filter((line) => line.startsWith("|poke|"));

/** The order of a seat's submitted Team Preview choice; "" when it submitted none. */
const orderOf = (choice = ""): string => choice.replace(/^team /, "").slice(0, 4);

/** The channel with the opponent's six replaced by `six` (the `Species, L50, F` parts); every other line is as it was. */
export function withFoes(channel: readonly string[], seat: Seat, six: readonly string[]): string[] {
  const prefix = `|poke|${otherSeat(seat)}|`;
  const shown = channel.filter((line) => line.startsWith(prefix)).length;
  if (shown !== six.length) throw new PracticeError(`${six.length} opponents cannot replace the ${shown} shown`);
  let next = 0;
  return channel.map((line) => (line.startsWith(prefix) ? `${prefix}${six[next++] as string}` : line));
}

/** The opponent's six as our player is shown them. */
export const foeSix = (channel: readonly string[], seat: Seat): string[] => {
  const prefix = `|poke|${otherSeat(seat)}|`;
  return channel.filter((line) => line.startsWith(prefix)).map((line) => line.slice(prefix.length));
};

/** The pair as a seat; a blind pair gets its own channel with the fixed six, at Team Preview only. */
function seatOf({ client, policy_id, features, blind_to }: Pair, order: string | null): PolicySeat {
  const seat: PolicySeat = { client, policy_id, sampling: "sample", features: { configs: features } };
  if (order !== null) return { ...seat, make: (options) => policyActor({ ...options, preview_actor: () => `team ${order}` }) };
  if (blind_to === undefined) return seat;
  return {
    ...seat,
    make: (options) => {
      const actor = policyActor(options);
      return (request, context) => actor(request, request.phase === "preview" && context !== undefined ? { ...context, channel: withFoes(context.channel, options.player, blind_to) } : context);
    },
  };
}

export async function playGame(players: Players, job: GameJob): Promise<GameScore> {
  const { engine, format_id, max_turns, opponent = players } = players;
  const foeSeat = otherSeat(job.seat);
  await players.client.beginGame();
  if (opponent.client !== players.client) await opponent.client.beginGame();
  const { outcome, record } = await policyGame({
    engine,
    formatId: format_id,
    seed: job.seed,
    game: job.game,
    teams: { [job.seat]: structuredClone(job.own), [foeSeat]: structuredClone(job.foe) } as Record<Seat, PokemonSet[]>,
    known_synthetic: NO_KNOWN_TEAMS,
    seats: { [job.seat]: seatOf(players, job.order), [foeSeat]: seatOf(opponent, null) } as Record<Seat, PolicySeat>,
    latency_budget: BUDGET,
    maxTurns: max_turns,
  });
  // The same seed would fail the same way again, so the failure is an answer: the caller decides what it means for the decision.
  if (outcome.kind === "incident") return { score2: 0, own_order: "", foe_order: "", turns: 0, incident: outcome.incident };
  const { channels, choices } = record as BattleRecord; // only an incident has none
  // The one failure that is the policy's own is a request its feature builder cannot describe. Any other forfeit (a dead worker, a time
  // limit) is the machine's and stops the run.
  if (outcome.kind === "forfeit" && !outcome.detail.includes("no candidate features")) throw new PracticeError(`a game was forfeited for a reason of the machine: ${outcome.cause}: ${outcome.detail}`);
  if (job.shown !== undefined && shownLines(channels[job.seat]).join("\n") !== job.shown.join("\n")) throw new PracticeError("a game showed our player another Team Preview than the decision's");
  const played = (seat: Seat): string => orderOf(choices.find((c) => c.player === seat)?.choice);
  const { winner, turns } = outcome;
  return {
    score2: winner === null ? 1 : winner === job.seat ? 2 : 0,
    own_order: played(job.seat),
    foe_order: played(foeSeat),
    turns,
    ...(outcome.kind === "forfeit" ? { forfeit: outcome.loser === job.seat ? "own" : "foe" } : {}),
  };
}

/** What our seat's own channel holds when Team Preview is asked, for these two teams. The battle is given up there. */
export async function previewChannel(players: Pick<Players, "engine" | "format_id">, teams: Record<Seat, readonly PokemonSet[]>, seat: Seat, seed: string): Promise<string[]> {
  let seen: string[] | undefined;
  const read = (_request: unknown, context: { channel: readonly string[] }): string => {
    seen = [...context.channel];
    throw new ForfeitSignal("crash", "Team Preview read");
  };
  await policyGame({
    engine: players.engine,
    formatId: players.format_id,
    seed,
    game: 0,
    teams: { p1: structuredClone(teams.p1) as PokemonSet[], p2: structuredClone(teams.p2) as PokemonSet[] },
    known_synthetic: NO_KNOWN_TEAMS,
    seats: { [seat]: read, [otherSeat(seat)]: () => "default" } as never,
    latency_budget: BUDGET,
  });
  if (seen === undefined) throw new PracticeError("the engine asked for no Team Preview");
  return seen;
}
