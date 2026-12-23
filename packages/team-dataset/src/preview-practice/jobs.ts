// What a game-playing process is asked to do. A job names its inputs whole, so any process can answer it and the answer depends on
// nothing else. The driver sends jobs, `answer` runs one, `serve` answers a parent process's.

import type { PokemonSet, PolicyQueryInput } from "@areneon/showdown-bridge";
import { type LabelDesign, matchSeed } from "../preview-labels/designs.ts";
import { type PreviewChoice, pickChoices } from "./choices.ts";
import { type Decision, decide, drawOpponents, previewPrior, previewQuery, type PreviewView } from "./decision.ts";
import { decisionStream, digest, type PracticeDesign, PracticeError, viewSeed } from "./design.ts";
import { type GameJob, type GameScore, otherSeat, playGame, withFoes } from "./games.ts";
import { type MatchupTeams, matchupTeams, sameDecision } from "./matchup.ts";
import type { Setup } from "./setup.ts";

export type Job =
  /** Both teams of a matchup with their genders fixed, and our player's view. */
  | { readonly kind: "teams"; readonly matchup: number }
  /** The decision, from our player's view alone. */
  | { readonly kind: "decide"; readonly matchup: number; readonly view: PreviewView }
  /** The decision again with the opponent's hidden sets changed. */
  | { readonly kind: "hidden-check"; readonly matchup: number; readonly teams: MatchupTeams; readonly decision: Decision }
  | { readonly kind: "game"; readonly half: string; readonly game: GameJob }
  /** Both teams of a matchup, and the choices a label design tries. */
  | { readonly kind: "choices"; readonly matchup: number }
  /** The Team Preview query of a matchup; `six` stands in for what is shown of the opponent. */
  | { readonly kind: "query"; readonly matchup: number; readonly six?: readonly string[] }
  /** One game of a match: the design's pair in our seat, or in the other one when `exchanged`. */
  | { readonly kind: "match"; readonly matchup: number; readonly exchanged: boolean };

/** Every answer, by the kind of its job. */
interface Answers {
  readonly teams: MatchupTeams;
  readonly decide: Decision;
  readonly "hidden-check": HiddenCheck;
  readonly game: GameScore;
  readonly choices: { readonly teams: MatchupTeams; readonly choices: readonly PreviewChoice[] };
  readonly query: PolicyQueryInput;
  readonly match: GameScore;
}

/** `unavailable`: the belief gave no other sets, so the decision fell back anyway. */
export type HiddenCheck = "same" | "changed" | "unavailable";
export type Answer<J extends Job> = Answers[J["kind"]];
/** Sends a job to whichever process is free and resolves with its answer. */
export type Ask = <J extends Job>(job: J) => Promise<Answer<J>>;

const chooserOf = (setup: Setup, half: string) => {
  const chooser = setup.choosers.get(half);
  if (chooser === undefined) throw new PracticeError("the design has no such half");
  return chooser;
};

/** Another six the belief finds possible behind the same Team Preview: a stand-in for the real opponent with other hidden sets. */
function otherHiddenSets(setup: Setup<PracticeDesign>, matchup: number, teams: MatchupTeams): readonly PokemonSet[] | undefined {
  const { design } = setup;
  const stream = Uint8Array.from(Buffer.from(digest({ key: design.key, matchup, purpose: "hidden-check" }), "hex"));
  const { opponents } = drawOpponents(chooserOf(setup, (design.matchups[matchup] as { half: string }).half), teams.view, stream, 1, design.games.draw_limit);
  const other = opponents[0];
  if (JSON.stringify(other) === JSON.stringify(teams.foe)) throw new PracticeError("the hidden-set check drew the real sets");
  return other;
}

export async function answer(setup: Setup, job: Job): Promise<Answers[keyof Answers]> {
  const { design } = setup;
  if (job.kind === "game") return playGame(chooserOf(setup, job.half), job.game);
  const matchup = design.matchups[job.matchup];
  if (matchup === undefined) throw new PracticeError("the design has no such matchup");
  const chooser = chooserOf(setup, matchup.half);
  const stream = decisionStream(design.key, job.matchup);
  const seed = viewSeed(design.key, job.matchup);
  const [own, foe] = [setup.teams.get(matchup.own), setup.teams.get(matchup.foe)] as [readonly PokemonSet[], readonly PokemonSet[]];
  switch (job.kind) {
    case "teams":
      return matchupTeams(chooser, { own, foe }, matchup.seat, seed);
    case "decide":
      return decide(chooser, job.view, stream, (design as PracticeDesign).games);
    case "hidden-check": {
      const other = otherHiddenSets(setup as Setup<PracticeDesign>, job.matchup, job.teams);
      if (other === undefined) return "unavailable";
      const { view } = await matchupTeams(chooser, { own: job.teams.view.team, foe: other }, matchup.seat, seed);
      return sameDecision(await decide(chooser, view, stream, (design as PracticeDesign).games), job.decision) ? "same" : "changed";
    }
    case "choices": {
      const teams = await matchupTeams(chooser, { own, foe }, matchup.seat, seed);
      const { network, random } = (design as unknown as LabelDesign).choices;
      return { teams, choices: pickChoices(await previewPrior(chooser, teams.view), stream, network, random, "drawn") };
    }
    case "query": {
      const { view } = await matchupTeams(chooser, { own, foe }, matchup.seat, seed);
      return previewQuery(chooser, job.six === undefined ? view : { ...view, channel: withFoes(view.channel, view.seat, job.six) });
    }
    case "match":
      // Both games have the same teams in the same seats and the same seed; only the pairs change places.
      return playGame(chooser, { seat: job.exchanged ? otherSeat(matchup.seat) : matchup.seat, own: job.exchanged ? foe : own, foe: job.exchanged ? own : foe, seed: matchSeed(design.key, job.matchup), game: job.exchanged ? 1 : 0, order: null });
  }
}
