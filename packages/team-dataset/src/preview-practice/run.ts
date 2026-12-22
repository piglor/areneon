// Plays a design's games and writes one line per finished unit, so that the same call goes on after any stop. The lines:
//
//   decision-<m>     the view, choices, opponents, draws, and that the decision was the same with the opponent's hidden sets changed;
//                    for a timed one also how long it and each of its rounds took when it ran alone (the only clock values)
//   practice-<m>-<r> one round: every choice against the round's guessed opponent, on one battle seed
//   scoring-<m>-<s>  every choice against the real opponent on one seed, and the network's own sampling on this and further seeds
//
// A decision is made once: a later session reads it back instead of making it again, so another processor cannot change it.
// `line` receives every finished line in the order the units finish. No score is printed.

import type { PokemonSet } from "@areneon/showdown-bridge";
import type { Decision } from "./decision.ts";
import { decisionStream, type PracticeDesign, PracticeError, playingOrder, practiceSeed, scoringSeed } from "./design.ts";
import { type GameJob, type GameScore, shownLines } from "./games.ts";
import type { Ask } from "./jobs.ts";
import type { MatchupTeams } from "./matchup.ts";

export interface RunOptions {
  readonly design: PracticeDesign;
  readonly ask: Ask;
  readonly processes: number;
  /** The lines of earlier sessions. */
  readonly finished: readonly string[];
  line(text: string): void;
  /** Called after each finished line with the games played and planned so far. */
  progress(done: number, planned: number): void;
  /** Milliseconds from any fixed point: the timed decisions only. */
  now(): number;
  /** Names the machine in the timed decisions' lines. */
  readonly machine: string;
}

type Row = { readonly id: string } & Record<string, unknown>;
interface Made extends MatchupTeams {
  readonly decision: Decision;
}

/** Games of a design that never falls back. */
export const plannedGames = ({ games, matchups }: PracticeDesign): number =>
  matchups.length * ((games.network_choices + games.random_choices) * (games.rounds + games.scoring) + games.network_scoring);

const gamesOf = (row: Row): number => ((row.scores as unknown[] | undefined)?.length ?? 0) + ((row.network as unknown[] | undefined)?.length ?? 0);

export async function runPractice(o: RunOptions): Promise<void> {
  const { design, ask } = o;
  const { games } = design;
  const rows = new Map(o.finished.map((text) => JSON.parse(text) as Row).map((row) => [row.id, row]));
  const planned = plannedGames(design);
  let done = [...rows.values()].reduce((sum, row) => sum + gamesOf(row), 0);
  // A decision falls back when an opponent could not be drawn for every round, or a practice game failed: the policy could
  // not answer a request, or the game could not be played to its end.
  const fallbacks = new Set<string>();
  const watch = (row: Row): void => {
    const [kind, m] = row.id.split("-") as [string, string];
    const drawn = kind === "decision" ? (row.decision as Decision).opponents.length : games.rounds;
    if (drawn < games.rounds || (kind === "practice" && [...(row.forfeits as string[]), ...(row.incidents as string[])].length > 0)) fallbacks.add(m);
    if (fallbacks.size > design.fallback_limit) throw new PracticeError(`${fallbacks.size} decisions fell back, more than ${design.fallback_limit}: the run is invalid`);
  };
  for (const row of rows.values()) watch(row);
  const save = (row: Row): void => {
    rows.set(row.id, row);
    done += gamesOf(row);
    o.line(JSON.stringify(row));
    o.progress(done, planned);
    watch(row);
  };
  const halfOf = (m: number): string => (design.matchups[m] as { half: string }).half;
  const play = (m: number, made: Made, against: readonly PokemonSet[], seed: string, game: number, order: string | null): Promise<GameScore> => {
    const { seat, team, channel } = made.view;
    const job: GameJob = { seat, own: team, foe: against, seed, game, order, shown: shownLines(channel) };
    return ask({ kind: "game", half: halfOf(m), game: job });
  };
  /** What a group of games says about failures. */
  const failures = (played: readonly GameScore[]): { forfeits: string[]; incidents: string[] } => ({
    forfeits: played.flatMap((p) => (p.forfeit === undefined ? [] : [p.forfeit])),
    incidents: played.flatMap((p) => (p.incident === undefined ? [] : [p.incident])),
  });
  /** The eight choices on one seed. The opponent's own Team Preview choice must not move with ours. */
  const round = async (m: number, made: Made, against: readonly PokemonSet[], seed: string, game: number): Promise<{ foe_order: string; scores: number[]; forfeits: string[]; incidents: string[] }> => {
    const played = await Promise.all(made.decision.choices.map(({ order }) => play(m, made, against, seed, game, order)));
    if (played.some((p, k) => p.incident === undefined && p.own_order !== made.decision.choices[k]?.order)) throw new PracticeError(`matchup ${m}: a chosen Team Preview was not the one played`);
    const orders = new Set(played.filter((p) => p.incident === undefined).map((p) => p.foe_order));
    if (orders.size > 1) throw new PracticeError(`matchup ${m}: the opponent's Team Preview changed with our choice`);
    return { foe_order: [...orders].join(), scores: played.map((p) => p.score2), ...failures(played) };
  };
  const practice = (m: number, made: Made): { id: string; play(): Promise<Row> }[] => {
    const stream = decisionStream(design.key, m);
    // A decision that could not draw an opponent for every round falls back: its practice games are not played.
    if (made.decision.opponents.length < games.rounds) return [];
    return made.decision.opponents.map((guess, r) => {
      const id = `practice-${m}-${r}`;
      return { id, play: async () => ({ id, ...(await round(m, made, guess, practiceSeed(stream, r), r)) }) };
    });
  };
  const scoring = (m: number, made: Made): { id: string; play(): Promise<Row> }[] =>
    Array.from({ length: games.scoring }, (_, s) => {
      const id = `scoring-${m}-${s}`;
      const own = Array.from({ length: games.network_scoring / games.scoring }, (_x, k) => s + k * games.scoring);
      return {
        id,
        play: async () => {
          const [choices, network] = await Promise.all([
            round(m, made, made.foe, scoringSeed(design.key, m, s), s),
            Promise.all(own.map((g) => play(m, made, made.foe, scoringSeed(design.key, m, g), g, null))),
          ]);
          const own_failures = failures(network);
          return { id, ...choices, forfeits: [...choices.forfeits, ...own_failures.forfeits], incidents: [...choices.incidents, ...own_failures.incidents], network: network.map((p) => ({ score: p.score2, order: p.own_order })) };
        },
      };
    });
  /** The stored decision, or a new one. `timed` measures the decision and every round while nothing else runs. */
  const decided = async (m: number, timed: boolean): Promise<Made> => {
    const stored = rows.get(`decision-${m}`);
    if (stored !== undefined) return stored as unknown as Made;
    const teams = await ask({ kind: "teams", matchup: m });
    const start = o.now();
    const decision = await ask({ kind: "decide", matchup: m, view: teams.view });
    const made: Made = { ...teams, decision };
    let played: Row[] = [];
    let timing: Record<string, unknown> | undefined;
    if (timed) {
      const decide_ms = Math.round(o.now() - start);
      const units = await Promise.all(practice(m, made).map(async (unit) => ({ row: await unit.play(), ms: Math.round(o.now() - start) })));
      played = units.map((unit) => unit.row);
      timing = { machine: o.machine, processes: o.processes, decide_ms, round_ms: units.map((unit) => unit.ms) };
    }
    const hidden_check = await ask({ kind: "hidden-check", matchup: m, teams, decision });
    if (hidden_check === "changed") throw new PracticeError(`matchup ${m}: the decision changed with the opponent's hidden sets`);
    // The decision goes first: a practice line without its decision would be useless, a decision without its lines is completed later.
    save({ id: `decision-${m}`, ...made, hidden_check, ...(timing === undefined ? {} : { timing }) });
    for (const row of played) save(row);
    return made;
  };
  const complete = async (m: number): Promise<void> => {
    const made = await decided(m, false);
    const open = [...practice(m, made), ...scoring(m, made)].filter((unit) => !rows.has(unit.id));
    await Promise.all(open.map(async (unit) => save(await unit.play())));
  };

  const order = playingOrder(design);
  for (const m of order.slice(0, design.timed_decisions)) await decided(m, true);
  // Then everything else, a few matchups side by side so that every process always has a game waiting.
  const waiting = order.slice();
  const lanes = Math.ceil(o.processes / (games.network_choices + games.random_choices)) + 1;
  await Promise.all(
    Array.from({ length: lanes }, async () => {
      for (let m = waiting.shift(); m !== undefined; m = waiting.shift()) await complete(m);
    }),
  );
}
