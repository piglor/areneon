// The own switch that still waits when a forced switch interrupts the switch phase.
//
// Both Pokémon of a side switch in one turn. The first one in may have to leave at once (Emergency Exit after an entry
// hazard) while the partner's switch still waits. The pinned engine counts that switch as chosen (`sim/side.ts`
// `clearChoice` fills `choice.switchIns` from `queue.getSwitches(side)`) and refuses its Pokémon, and the request does
// not say so. The player knows it: it is the own choice of the turn, minus the switches the own channel already shows
// as done or as cancelled.
//
// Player perspective only: one player's own channel and own choice. The opponent's waiting switches are hidden from the
// player and never an input here; nor is the engine's queue.

import { ACTIVE_SLOTS } from "./choices.ts";
import type { Episode } from "./episode.ts";
import { type DecodedRequest, type ListedRequest, RequestDecodeError } from "./request.ts";

/**
 * The candidate rule an Episode names (`provenance.candidate_rule`) when it changed a list of one of the Episode's own
 * decisions. An Episode without it keeps the older lists, which offered the waiting Pokémon.
 */
export const CANDIDATE_RULE = "own-waiting-switches/1";

/** One submitted choice of the player, as a battle record or an Episode holds it. */
export interface OwnChoice {
  /** 1-based position of the request it answered among the player's own requests. */
  request_seq: number;
  choice: string;
  /** The engine's refusal, when it refused the choice. */
  refused?: string;
}

const REQUEST = "|request|";
const SWITCH = /^switch (\d+)$/;

/**
 * The team slots (from 1, as in a choice) that the switches of `choice`, the player's answer to the turn's move request,
 * will still bring in: those whose slot has had no own `|switch|` or `|drag|` line since the turn began, and whose Pokémon
 * the engine did not hold back: when Dondozo comes in first beside a Tatsugiri that is to leave, Commander cancels every
 * action of the Tatsugiri (`queue.cancelAction`), its switch too, and the own channel says so. The number
 * stays right while the switch waits: another switch only swaps the two Pokémon it names.
 */
export function waitingSlots(player: string, lines: readonly string[], choice: string): number[] {
  const over = new Set<number>();
  for (let i = lines.length - 1; i >= 0 && !(lines[i] as string).startsWith("|turn|"); i -= 1) {
    for (let slot = 0; slot < ACTIVE_SLOTS; slot += 1) {
      const position = `${player}${"ab"[slot] as string}: `;
      const line = lines[i] as string;
      const cancelled = line.startsWith(`|-activate|${position}`) && line.split("|")[3] === "ability: Commander";
      if (cancelled || line.startsWith(`|switch|${position}`) || line.startsWith(`|drag|${position}`)) over.add(slot);
    }
  }
  return choice.split(", ").flatMap((part, slot) => {
    const target = SWITCH.exec(part)?.[1];
    return target === undefined || over.has(slot) ? [] : [Number(target)];
  });
}

/** Whether the answer to the last move request before the end of `lines` is among `choices`: a new process does not know it, nor what `default` chose. */
export function turnChoiceKnown(lines: readonly string[], choices: readonly OwnChoice[]): boolean {
  const requests = lines.filter((line) => line.startsWith(REQUEST));
  const turn = requests.findLastIndex((line) => line.includes('"active":['));
  return turn >= 0 && choices.some((c) => c.request_seq === turn + 1 && c.refused === undefined && c.choice !== "default");
}

/**
 * The slots taken at each forced switch the player was asked for, by the request's number; only those at which an own
 * switch waits. `lines` is the own channel, whose `|request|` lines count the requests, and `choices` the own choices.
 * Only the answer to the last move request can still wait: the answers to a forced switch come in before anything else runs.
 */
export function waitingByRequest(player: string, lines: readonly string[], choices: readonly OwnChoice[]): Map<number, number[]> {
  const accepted = new Map(choices.filter((c) => c.refused === undefined).map((c) => [c.request_seq, c.choice]));
  const out = new Map<number, number[]>();
  let seq = 0;
  let turn: string | undefined;
  for (const [i, line] of lines.entries()) {
    if (!line.startsWith(REQUEST)) continue;
    seq += 1;
    // A quote inside a JSON string is escaped, so these are the request's own keys (a Pokémon's `active` is a boolean).
    if (line.includes('"active":[')) turn = accepted.get(seq);
    else if (turn !== undefined && line.includes('"forceSwitch":[')) {
      const waiting = waitingSlots(player, lines.slice(0, i), turn);
      if (waiting.length > 0) out.set(seq, waiting);
    }
  }
  return out;
}

/** `request` with the slots found for it elsewhere (`episodeWaiting`); none or `undefined`: nothing waits. */
export const withTakenSlots = <T extends DecodedRequest>(request: T, waiting: readonly number[] | undefined): T & ListedRequest =>
  (waiting === undefined || waiting.length === 0 ? request : { ...request, waiting_switches: waiting }) as T & ListedRequest;

/**
 * `request` as it stands, for a caller to which the player's own turn choice does not matter: say why at the call. At a forced
 * switch the list may offer a Pokémon that an own waiting switch takes, so never use it where a battle is played.
 */
export const withoutTurnChoice = <T extends DecodedRequest>(request: T): T & ListedRequest => withTakenSlots(request, undefined);

/**
 * `request` with the slots its player's own waiting switches take (`waiting_switches`), which `enumerateCandidates`
 * leaves out; `request` itself when none waits. `lines` is the own channel, which ends at the request.
 */
export function withWaitingSwitches<T extends DecodedRequest>(request: T, lines: readonly string[], choices: readonly OwnChoice[]): T & ListedRequest {
  if (request.phase !== "forceSwitch") return withTakenSlots(request, undefined);
  const asked = lines.filter((line) => line.startsWith(REQUEST)).length;
  return withTakenSlots(request, waitingByRequest(request.player, lines, choices).get(asked));
}

/** `withWaitingSwitches` for a caller that holds the player's answer to the turn's move request; `undefined`: it is not known. */
export function withTurnChoice<T extends DecodedRequest>(request: T, lines: readonly string[], choice: string | undefined): T & ListedRequest {
  return withTakenSlots(request, request.phase !== "forceSwitch" || choice === undefined ? undefined : waitingSlots(request.player, lines, choice));
}

/**
 * `withWaitingSwitches` for a finished battle of which only the player's own channel is kept, not the choices: the switch
 * that waited at the request on line `at` is the one the channel shows later in the same turn, before a move or another own
 * request. It reads lines that come after the decision, so it is for tools that compare or measure finished recordings: never
 * for the input of a policy, an observation, a training row or a label. It throws where the recording does not say for certain
 * which Pokémon waited (one dragged out or swapped in the same turn, or changed on its way in).
 */
export function withRecordedSwitches<T extends DecodedRequest>(request: T, lines: readonly string[], at: number): T & ListedRequest {
  if (request.phase !== "forceSwitch") return withTakenSlots(request, undefined);
  const forced = request.request.forceSwitch as readonly boolean[];
  const bench = idents(request.request);
  const rest = lines.slice(at + 1);
  const next = rest.findIndex((line) => line.startsWith(REQUEST) && !line.includes('"wait":true'));
  const after = next < 0 ? rest : rest.slice(0, next);
  const moves = after.findIndex((line) => line.startsWith("|move|") || line.startsWith("|turn|"));
  const phase = moves < 0 ? after : after.slice(0, moves);
  const taken = forced.flatMap((must, slot) => {
    if (must || !phase.some((line) => line.startsWith(`|switch|${request.player}${"ab"[slot] as string}: `))) return [];
    // The next request names the Pokémon itself (a `|switch|` line may show an Illusion); without one the battle ended there.
    if (next < 0) return [];
    const place = `${request.player}${"ab"[slot] as string}: `;
    if (after.some((line) => line.startsWith(`|drag|${place}`) || line.startsWith(`|swap|${request.player}`))) throw new RequestDecodeError("the recording does not say which own switch waited: a later drag or swap moved the Pokémon");
    const found = bench.indexOf(idents(JSON.parse((rest[next] as string).slice(REQUEST.length)) as DecodedRequest["request"])[slot] as string) + 1;
    if (found <= ACTIVE_SLOTS) throw new RequestDecodeError("the recording shows an own switch that waited, but not of a benched Pokémon");
    return [found];
  });
  return withTakenSlots(request, taken);
}

/** The Pokémon of a request in team order, each by its name and details. */
const idents = (request: DecodedRequest["request"]): string[] =>
  (request.side as { pokemon: { ident: string; details: string }[] }).pokemon.map((mon) => `${mon.ident}|${mon.details}`);

/** The slots taken at each decision of an Episode, by request number: none when it does not name the rule (its lists are the older ones). */
export const episodeWaiting = (episode: Pick<Episode, "player" | "channel" | "decisions" | "provenance">): Map<number, number[]> =>
  episode.provenance.candidate_rule === undefined ? new Map() : decisionWaiting(episode);

/** `episodeWaiting`, whatever the Episode names. A forced switch with no decision (the battle ended first) has no list. */
export function decisionWaiting({ player, channel, decisions }: { player: string; channel: readonly string[]; decisions: readonly Pick<Episode["decisions"][number], "identity" | "choice" | "refused">[] }): Map<number, number[]> {
  const choices = decisions.map(({ identity, choice, refused }) => ({ request_seq: identity.request_seq, choice, ...(refused === undefined ? {} : { refused }) }));
  const answered = new Set(choices.map((c) => c.request_seq));
  return new Map([...waitingByRequest(player, channel, choices)].filter(([seq]) => answered.has(seq)));
}
