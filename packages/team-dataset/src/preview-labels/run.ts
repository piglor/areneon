// The three things the label experiment asks the game processes for, each resumable by the ids of its finished lines:
//
//   label-<m>   our view, the choices tried, and the result of one game per choice on one seed against one opponent choice
//   <query id>  what the pair's Team Preview network is asked for a matchup, for training and for the gates
//   match-<m>   the results of a matchup's two games between two pairs, from the first pair's side
//
// A game that failed (the policy could not answer a request, or the game could not be played to its end) is marked and never trained on.
// A label line holds what our own player sees and did and how the game ended. The opponent's team and its choice are in none of it.

import { type BaseDesign, PracticeError } from "../preview-practice/design.ts";
import type { RunOptions } from "../preview-practice/run.ts";
import { keptBack, type LabelDesign, labelSeed, type MatchDesign, type QueryDesign } from "./designs.ts";

export type LaneOptions<D extends BaseDesign> = Omit<RunOptions, "design" | "now" | "machine"> & {
  readonly design: D;
  /** Only the first so many units of the design are played; the same call without it goes on with the rest. */
  readonly units?: number;
};

/** Runs one unit per id, a few side by side, and writes each line as it is finished. `size` is what a unit counts in the progress. */
async function runUnits(o: LaneOptions<BaseDesign>, all: readonly { readonly id: string; make(): Promise<Record<string, unknown>> }[], size: number): Promise<void> {
  const units = all.slice(0, o.units ?? all.length);
  const finished = new Set(o.finished.map((text) => (JSON.parse(text) as { id: string }).id));
  const waiting = units.filter((unit) => !finished.has(unit.id));
  let done = (units.length - waiting.length) * size;
  await Promise.all(
    Array.from({ length: Math.ceil(o.processes / size) + 1 }, async () => {
      for (let unit = waiting.shift(); unit !== undefined; unit = waiting.shift()) {
        const made = await unit.make();
        o.line(JSON.stringify({ id: unit.id, ...made }));
        done += size;
        o.progress(done, units.length * size);
      }
    }),
  );
}

export async function runLabels(o: LaneOptions<LabelDesign>): Promise<void> {
  const { design, ask } = o;
  const { network, random } = design.choices;
  const make = async (matchup: number): Promise<Record<string, unknown>> => {
    const { half } = design.matchups[matchup] as LabelDesign["matchups"][number];
    const { teams, choices } = await ask({ kind: "choices", matchup });
    const { view, foe } = teams;
    const games = await Promise.all(choices.map(({ order }) => ask({ kind: "game", half, game: { seat: view.seat, own: view.team, foe, seed: labelSeed(design.key, matchup), game: 0, order } })));
    const finished = games.filter((game) => game.incident === undefined);
    if (games.some((game, k) => game.incident === undefined && game.own_order !== choices[k]?.order)) throw new PracticeError(`matchup ${matchup}: a chosen Team Preview was not the one played`);
    if (new Set(finished.map((game) => game.foe_order)).size > 1) throw new PracticeError(`matchup ${matchup}: the opponent's Team Preview changed with our choice`);
    return { half, kept_back: keptBack(design, matchup), view, choices, scores: games.map((game) => game.score2), failed: games.map((game) => game.forfeit !== undefined || game.incident !== undefined) };
  };
  await runUnits(o, design.matchups.map((_, m) => ({ id: `label-${m}`, make: () => make(m) })), network + random);
}

export async function runQueries(o: LaneOptions<QueryDesign>): Promise<void> {
  const { design, ask } = o;
  const units = design.queries.map(({ id, matchup, six }) => ({ id, make: async () => ({ query: await ask({ kind: "query", matchup, ...(six === undefined ? {} : { six }) }) }) }));
  await runUnits(o, units, 1);
}

export async function runMatches(o: LaneOptions<MatchDesign>): Promise<void> {
  const { design, ask } = o;
  const make = async (matchup: number): Promise<Record<string, unknown>> => {
    const { half } = design.matchups[matchup] as MatchDesign["matchups"][number];
    const games = await Promise.all([false, true].map((exchanged) => ask({ kind: "match", matchup, exchanged })));
    return { half, scores: games.map((game) => game.score2), forfeits: games.filter((game) => game.forfeit !== undefined).length, incidents: games.filter((game) => game.incident !== undefined).length };
  };
  await runUnits(o, design.matchups.map((_, m) => ({ id: `match-${m}`, make: () => make(m) })), 2);
}
