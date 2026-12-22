// What a game-playing process is asked to do. A job names its inputs whole, so any process can answer it and the answer depends on
// nothing else. The driver sends jobs, `answer` runs one, `serve` answers a parent process's.

import type { PokemonSet } from "@areneon/showdown-bridge";
import { type Decision, decide, drawOpponents, type PreviewView } from "./decision.ts";
import { decisionStream, digest, PracticeError, viewSeed } from "./design.ts";
import { type GameJob, type GameScore, playGame } from "./games.ts";
import { type MatchupTeams, matchupTeams, sameDecision } from "./matchup.ts";
import type { Setup } from "./setup.ts";

export type Job =
  /** Both teams of a matchup with their genders fixed, and our player's view. */
  | { readonly kind: "teams"; readonly matchup: number }
  /** The decision, from our player's view alone. */
  | { readonly kind: "decide"; readonly matchup: number; readonly view: PreviewView }
  /** The decision again with the opponent's hidden sets changed. */
  | { readonly kind: "hidden-check"; readonly matchup: number; readonly teams: MatchupTeams; readonly decision: Decision }
  | { readonly kind: "game"; readonly half: string; readonly game: GameJob };

/** `unavailable`: the belief gave no other sets, so the decision fell back anyway. */
export type HiddenCheck = "same" | "changed" | "unavailable";
export type Answer<J extends Job> = J["kind"] extends "teams" ? MatchupTeams : J["kind"] extends "decide" ? Decision : J["kind"] extends "game" ? GameScore : HiddenCheck;
/** Sends a job to whichever process is free and resolves with its answer. */
export type Ask = <J extends Job>(job: J) => Promise<Answer<J>>;

const chooserOf = (setup: Setup, half: string) => {
  const chooser = setup.choosers.get(half);
  if (chooser === undefined) throw new PracticeError("the design has no such half");
  return chooser;
};

/** Another six the belief finds possible behind the same Team Preview: a stand-in for the real opponent with other hidden sets. */
function otherHiddenSets(setup: Setup, matchup: number, teams: MatchupTeams): readonly PokemonSet[] | undefined {
  const { design } = setup;
  const stream = Uint8Array.from(Buffer.from(digest({ key: design.key, matchup, purpose: "hidden-check" }), "hex"));
  const { opponents } = drawOpponents(chooserOf(setup, (design.matchups[matchup] as { half: string }).half), teams.view, stream, 1, design.games.draw_limit);
  const other = opponents[0];
  if (JSON.stringify(other) === JSON.stringify(teams.foe)) throw new PracticeError("the hidden-set check drew the real sets");
  return other;
}

export async function answer(setup: Setup, job: Job): Promise<MatchupTeams | Decision | GameScore | HiddenCheck> {
  const { design } = setup;
  if (job.kind === "game") return playGame(chooserOf(setup, job.half), job.game);
  const matchup = design.matchups[job.matchup];
  if (matchup === undefined) throw new PracticeError("the design has no such matchup");
  const chooser = chooserOf(setup, matchup.half);
  const stream = decisionStream(design.key, job.matchup);
  const seed = viewSeed(design.key, job.matchup);
  if (job.kind === "teams") {
    const [own, foe] = [setup.teams.get(matchup.own), setup.teams.get(matchup.foe)] as [readonly PokemonSet[], readonly PokemonSet[]];
    return matchupTeams(chooser, { own, foe }, matchup.seat, seed);
  }
  if (job.kind === "decide") return decide(chooser, job.view, stream, design.games);
  const foe = otherHiddenSets(setup, job.matchup, job.teams);
  if (foe === undefined) return "unavailable";
  const { view } = await matchupTeams(chooser, { own: job.teams.view.team, foe }, matchup.seat, seed);
  return sameDecision(await decide(chooser, view, stream, design.games), job.decision) ? "same" : "changed";
}
