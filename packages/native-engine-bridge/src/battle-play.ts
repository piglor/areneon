// One training game played on a battle-step backend (ADR-031 section 1, ADR-032 section 7, N7 S7f): the native engine hosts the battle,
// the same guarded actors that play a Showdown game answer its requests, and the result is the spill the Episode writer reads
// (`NativeGameRecord`: each seat's own lines, the choices, the request hashes; no omniscient log, no verdict) plus the steps the
// backend returned, which the shadow check compares with Showdown's replay of the same choices.
//
// The loop holds no game rule. A request's legal set is the engine's own candidate list (its mask), checked against the pinned
// enumerator's list so a native enumeration defect is a refusal, never a played game. Actions are written seat by seat and the
// outputs of the writes that closed no step are merged into the next one, which is how the trace recorder groups a step, so the
// recorded steps align with a Showdown replay's.
import type { Action, BattleBackend, BattleStartInput, BattleStepOutput, MaskEntry, Seat, StepRequest } from "@areneon/differential/battle";
import { SEATS } from "@areneon/differential/battle";
import { type Actor, decodeRequest, type Engine, enumerateCandidates, ForfeitSignal, judgeSubmission, type NativeForfeit, type NativeGameRecord, type PokemonSet, type RequestRecord, teamHash, withWaitingSwitches } from "@areneon/showdown-bridge";

export class NativePlayError extends Error {
  override name = "NativePlayError";
}

export interface BackendGameInput {
  engine: Engine;
  backend: BattleBackend;
  /** The id the backend and the shadow name the game by. */
  battle_id: string;
  format_id: string;
  seed: string;
  /** The sets as brought, per seat; the backend validates and packs copies. */
  teams: Record<Seat, PokemonSet[]>;
  actors: Record<Seat, Actor>;
  plan_index: number;
  team_indices: Record<Seat, number>;
  attempt: number;
  ledger_hash: string;
  max_turns: number;
}

export interface BackendGame {
  /** Null for a forfeited game. */
  record: NativeGameRecord | null;
  forfeit?: NativeForfeit;
  /** The start output, then each step's merged output: what the shadow check compares. */
  steps: BattleStepOutput[];
}

const REQUEST = "|request|";
const ERROR = "|error|";

const same = (a: readonly string[], b: readonly string[]): boolean => a.length === b.length && a.every((x, i) => x === b[i]);

/** The step an accumulated write would be: lines and draws concatenated, the requests and the outcome of the last write. */
function merge(parts: readonly BattleStepOutput[]): BattleStepOutput {
  const last = parts[parts.length - 1] as BattleStepOutput;
  const channels = { p1: parts.flatMap((p) => p.channels.p1), p2: parts.flatMap((p) => p.channels.p2) };
  const requests = { p1: parts.flatMap((p) => p.requests.p1), p2: parts.flatMap((p) => p.requests.p2) };
  return { ...last, channels, requests, draws: parts.flatMap((p) => p.draws) };
}

const closes = (out: BattleStepOutput): boolean => out.ended || SEATS.some((s) => out.requests[s].length > 0);

export async function playBackendGame(input: BackendGameInput): Promise<BackendGame> {
  const { engine, backend, actors } = input;
  const started = backend.start([{ battle_id: input.battle_id, format_id: input.format_id, seed: input.seed, teams: input.teams as unknown as BattleStartInput["teams"], draws: [] }])[0];
  if (started?.ok !== true) throw new NativePlayError("the native engine did not start the game");
  const { handle } = started.result;
  const brought = Object.fromEntries(SEATS.map((s) => [s, Object.freeze(structuredClone(input.teams[s]))])) as Record<Seat, readonly PokemonSet[]>;
  const channels: Record<Seat, string[]> = { p1: [], p2: [] };
  const requestHashes: Record<Seat, string[]> = { p1: [], p2: [] };
  const choices: NativeGameRecord["choices"] = [];
  const steps: BattleStepOutput[] = [];
  let output = started.result.output;
  let winner: Seat | null = null;
  let turns = 0;
  let capped = false;
  const lost: { forfeit?: NativeForfeit } = {};
  const held = new Map<Seat, Action>();
  // Each seat's last submission and whether it was a pending candidate, kept across rounds: a refusal can be read a round after the answer.
  const submitted = new Map<Seat, { entry: NativeGameRecord["choices"][number]; pending: boolean }>();

  const take = (out: BattleStepOutput): void => {
    for (const s of SEATS) {
      channels[s].push(...out.channels[s].filter((l) => !l.startsWith("|t:|")));
      requestHashes[s].push(...out.requests[s].map((r) => r.request_hash));
    }
    turns = out.turns;
    if (out.ended) winner = out.winner;
  };
  steps.push(output);
  take(output);

  try {
    while (!output.ended) {
      if (turns > input.max_turns && !capped) {
        // The runner writes `>forcetie` as soon as it reads a `|turn|` past the cap; the requests of that turn are never answered.
        capped = true;
        const settled = backend.step([{ handle, actions: [{ kind: "command", command: "forcetie" }], draws: [] }])[0];
        if (settled?.ok !== true) throw new NativePlayError("the native engine refused a step");
        output = settled.result;
        steps.push(output);
        take(output);
        continue;
      }
      const lines = output.channels;
      const asked: { seat: Seat; request: RequestRecord; pending: string[] }[] = [];
      for (const seat of SEATS) {
        const open = [...output.requests[seat]].reverse().find((r) => r.mask !== undefined);
        if (open === undefined) continue;
        const body = [...lines[seat]].reverse().find((l) => l.startsWith(REQUEST));
        if (body === undefined) throw new NativePlayError("a step holds an open request but no request line");
        // The seat's own choices only: its own waiting switch takes a Pokémon off a forced switch's list.
        const decoded = withWaitingSwitches(decodeRequest(body.slice(REQUEST.length)), channels[seat], choices.filter((c) => c.player === seat));
        if (decoded.request_hash !== open.request_hash) throw new NativePlayError("the engine's request is not the one its channel carries");
        const request: RequestRecord = { ...decoded, request_seq: open.request_seq };
        const mask = open.mask as MaskEntry[];
        const own = enumerateCandidates(request).candidates;
        if (!same(own.map((c) => c.choice), mask.map((m) => m.choice)) || own.some((c, i) => c.pending !== (mask[i]?.verdict !== "legal"))) {
          throw new NativePlayError("the native engine's candidate list is not the enumerator's");
        }
        const pending = mask.filter((m) => m.verdict !== "legal").map((m) => m.choice);
        request.legal = {
          schema_version: 1,
          request_seq: request.request_seq,
          request_hash: request.request_hash,
          ...(request.rqid === undefined ? {} : { rqid: request.rqid }),
          showdown_commit: engine.commit,
          choices: mask.filter((m) => m.verdict === "legal").map((m) => m.choice),
          pending,
        };
        asked.push({ seat, request, pending });
      }
      const actions: Action[] = [];
      if (asked.length === 0 && held.size === 0) throw new NativePlayError("the game is neither over nor waiting for a choice");
      // A seat's forfeit ends the game as a loss for it; a seat that answers is never asked again (the other seat's answer is dropped, as the runner's is).
      const answers = await Promise.all(
        asked.map(async ({ seat, request }) => {
          try {
            return await actors[seat](request, { player: seat, channel: channels[seat].slice(), team: brought[seat] });
          } catch (error) {
            if (!(error instanceof ForfeitSignal)) throw error;
            lost.forfeit ??= { plan_index: input.plan_index, loser: seat, winner: seat === "p1" ? "p2" : "p1", cause: error.cause_class, request_seq: request.request_seq, detail: error.detail, turns };
            return "";
          }
        }),
      );
      if (lost.forfeit !== undefined) break;
      asked.forEach(({ seat, request, pending }, i) => {
        const choice = answers[i] as string;
        const entry = { player: seat, request_seq: request.request_seq, choice };
        choices.push(entry);
        submitted.set(seat, { entry, pending: pending.includes(choice) });
        held.set(seat, { kind: "choice", seat, choice });
      });
      // The seats' answers in seat order; one that a refusal's new step left unsent waits for the next round.
      for (const seat of SEATS) {
        const action = held.get(seat);
        if (action !== undefined) actions.push(action);
      }
      const parts: BattleStepOutput[] = [];
      for (const action of actions) {
        if (action.kind === "choice") held.delete(action.seat);
        const settled = backend.step([{ handle, actions: [action], draws: [] }])[0];
        if (settled?.ok !== true) throw new NativePlayError("the native engine refused a step");
        parts.push(settled.result);
        // A refused pending candidate: the engine says so in the seat's own lines and sends a new request, as the runner records it.
        // Only a revealed [Unavailable choice] to a pending submission is that; any other error, or one on the other seat's channel, aborts.
        for (const seat of SEATS) {
          for (const line of settled.result.channels[seat]) {
            if (!line.startsWith(ERROR)) continue;
            const text = line.slice(ERROR.length);
            const sent = action.kind === "choice" && action.seat === seat ? submitted.get(seat) : undefined;
            if (sent === undefined || !sent.pending || !judgeSubmission(sent.entry.choice, text).revealed) throw new NativePlayError("the native engine refused a choice it listed as legal");
            sent.entry.refused = text;
          }
        }
        if (action.kind === "choice") submitted.delete(action.seat);
        if (closes(settled.result)) break;
      }
      output = merge(parts);
      steps.push(output);
      take(output);
    }
  } catch (error) {
    backend.release([handle]);
    throw error;
  }
  backend.release([handle]);
  if (lost.forfeit !== undefined) return { record: null, forfeit: lost.forfeit, steps };
  const record: NativeGameRecord = {
    plan_index: input.plan_index,
    seed: input.seed,
    attempt: input.attempt,
    ledger_hash: input.ledger_hash,
    team_indices: { p1: input.team_indices.p1, p2: input.team_indices.p2 },
    channels,
    team_hashes: { p1: teamHash(input.teams.p1), p2: teamHash(input.teams.p2) },
    request_hashes: requestHashes,
    choices,
    decisions: [],
    winner,
    turns,
  };
  return { record, steps };
}

/** Type use only: a step's request as the backend reports it. */
export type { StepRequest };
