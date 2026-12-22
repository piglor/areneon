// A matchup's two teams as they are played, and what our player sees of them. The engine draws the gender of a set that names none from
// the battle's seed, so the same two teams would look different from game to game. Here both teams' genders are read once, from one
// Team Preview, and fixed: the decision, its practice games and its scoring games all show the same Pokemon.

import type { PokemonSet } from "@areneon/showdown-bridge";
import type { Decision, PreviewView } from "./decision.ts";
import type { Matchup } from "./design.ts";
import { otherSeat, type Players, previewChannel, shownLines } from "./games.ts";

export interface MatchupTeams {
  readonly view: PreviewView;
  /** The real opponent's six. Only scoring games may be given them. */
  readonly foe: readonly PokemonSet[];
}

/** The gender each Pokemon of a seat is shown with (`Species, L50, F`); "" for one shown with none. */
export function shownGenders(channel: readonly string[], seat: string): string[] {
  return shownLines(channel)
    .filter((line) => line.startsWith(`|poke|${seat}|`))
    .map((line) => /, ([MF])(?=[,|]|$)/.exec(line)?.[1] ?? "");
}

const withGenders = (team: readonly PokemonSet[], genders: readonly string[]): PokemonSet[] => team.map((set, i) => ({ ...structuredClone(set), gender: genders[i] as string }));

export async function matchupTeams(players: Pick<Players, "engine" | "format_id">, teams: { own: readonly PokemonSet[]; foe: readonly PokemonSet[] }, seat: Matchup["seat"], seed: string): Promise<MatchupTeams> {
  const foeSeat = otherSeat(seat);
  const channel = await previewChannel(players, { [seat]: teams.own, [foeSeat]: teams.foe } as Record<Matchup["seat"], readonly PokemonSet[]>, seat, seed);
  return {
    view: { seat, team: withGenders(teams.own, shownGenders(channel, seat)), channel },
    foe: withGenders(teams.foe, shownGenders(channel, foeSeat)),
  };
}

/** True when two decisions try the same choices against the same opponents after the same draws. */
export const sameDecision = (a: Decision, b: Decision): boolean => JSON.stringify(a) === JSON.stringify(b);
