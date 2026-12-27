// One Team Preview decision before its practice games: the choices to try and the opponents to try them against. It is a function of
// what OUR PLAYER can see and of the decision's random stream, and of nothing else: `PreviewView` has no field for the opponent's
// sets, the real game's seed or its result, and this file imports nothing that holds them (tests check both). The guessed opponents
// come from the belief over the shown Pokemon, so each has the species, forme, level and gender our player sees.

import { decodeRequest, mapWorld, policyActor, type PokemonSet, type PolicyQueryInput, readPreviewChannel, resolveFormat, stampTeam, type TeamVocabulary, validateTeam } from "@areneon/showdown-bridge";
import type { OpponentTeamPort } from "../opponent-teams.ts";
import { type PreviewChoice, pickChoices } from "./choices.ts";
import { type PracticeDesign, PracticeError, type Seat } from "./design.ts";
import { NO_KNOWN_TEAMS, type Players } from "./games.ts";

/** Everything a decision may read of the game. */
export interface PreviewView {
  readonly seat: Seat;
  /** Our own six. */
  readonly team: readonly PokemonSet[];
  /** Our own channel up to the Team Preview request. */
  readonly channel: readonly string[];
}

export interface Decision {
  readonly choices: readonly PreviewChoice[];
  /** One guessed opponent per round; fewer than the rounds asked when the draws ran out (then the decision falls back). */
  readonly opponents: readonly (readonly PokemonSet[])[];
  /** Draws asked of the belief, the ones it refused by its own code, and the teams the engine's validator refused. */
  readonly draws: { readonly asked: number; readonly refused: Readonly<Record<string, number>>; readonly invalid: number };
}

export interface Chooser extends Players {
  readonly client: Players["client"] & { evaluate(battle: string, query: never): Promise<{ prior_ppm: number[] }> };
  readonly vocabulary: TeamVocabulary;
  readonly belief: Pick<OpponentTeamPort, "open">;
}

const REQUEST = "|request|";

/** What the pair's Team Preview network is asked at play for our own view: built by the pair's own actor. */
export async function previewQuery(chooser: Pick<Chooser, "engine" | "format_id" | "client" | "policy_id" | "features">, view: PreviewView): Promise<PolicyQueryInput> {
  const { engine, format_id, client, policy_id, features } = chooser;
  const line = view.channel.findLast((l) => l.startsWith(REQUEST));
  if (line === undefined) throw new PracticeError("our channel holds no request");
  let asked: PolicyQueryInput | undefined;
  // The choice the actor answers is not used.
  const actor = policyActor({
    client,
    battle: "decision",
    player: view.seat,
    team: stampTeam(structuredClone(view.team) as never, NO_KNOWN_TEAMS),
    manifest: resolveFormat(engine, format_id).manifest,
    channel_class: "private",
    seed: "",
    game: 0,
    policy_id,
    sampling: "argmax",
    engine,
    features: { configs: features },
    on_answer: (query) => {
      asked = query;
    },
  });
  await client.beginGame();
  // Team Preview has no turn choice before it. Said by the type alone: the older checkout this driver runs in has no function for it.
  const request = { ...decodeRequest(line.slice(REQUEST.length)), request_seq: 1 } as Parameters<typeof actor>[0];
  await actor(request, { player: view.seat, channel: view.channel });
  return asked as PolicyQueryInput;
}

/** The network's probability (ppm) of each of the 360 orders, for our own view. */
export async function previewPrior(chooser: Omit<Chooser, "vocabulary" | "belief">, view: PreviewView): Promise<Map<string, number>> {
  const query = await previewQuery(chooser, view);
  const { prior_ppm } = await chooser.client.evaluate("decision", { ...query, sampling: { kind: "evaluate" } } as never);
  return new Map(query.candidates.map((candidate, k) => [candidate.choice.slice("team ".length), prior_ppm[k] as number]));
}

/** `rounds` opponents drawn from the belief over what our player is shown; a refused draw is counted and the next one is taken. */
export function drawOpponents(chooser: Pick<Chooser, "engine" | "format_id" | "vocabulary" | "belief">, view: PreviewView, stream: Uint8Array, rounds: number, limit: number): Pick<Decision, "opponents" | "draws"> {
  const { engine, format_id, vocabulary, belief } = chooser;
  const { opponent, flags } = readPreviewChannel(view.seat, view.channel);
  const refused: Record<string, number> = {};
  const refuse = (code: string): void => {
    refused[code] = (refused[code] ?? 0) + 1;
  };
  const opened = belief.open({ opponent, flags });
  if (opened.kind === "refused") {
    refuse(opened.code);
    return { opponents: [], draws: { asked: 1, refused, invalid: 0 } };
  }
  const format = resolveFormat(engine, format_id);
  const opponents: PokemonSet[][] = [];
  let asked = 0;
  let invalid = 0;
  while (opponents.length < rounds && asked < limit) {
    const drawn = opened.source.draw(stream, asked);
    asked += 1;
    if (drawn.kind === "refused") {
      refuse(drawn.code);
      continue;
    }
    const sets = mapWorld({ engine, vocabulary }, format_id, { slots: drawn.team.sets.map((set, index) => ({ index, brought: true, set })) }).map((member) => member.set);
    // The validator also completes the sets in place (nicknames), as it does for a dataset's team.
    if (validateTeam(engine, format, sets).valid) opponents.push(sets);
    else invalid += 1;
  }
  return { opponents, draws: { asked, refused, invalid } };
}

export async function decide(chooser: Chooser, view: PreviewView, stream: Uint8Array, games: PracticeDesign["games"]): Promise<Decision> {
  const choices = pickChoices(await previewPrior(chooser, view), stream, games.network_choices, games.random_choices);
  return { choices, ...drawOpponents(chooser, view, stream, games.rounds, games.draw_limit) };
}
