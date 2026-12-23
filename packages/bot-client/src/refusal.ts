import { EnumeratorDefectError, judgeSubmission, type LegalChoiceSet } from "@areneon/showdown-bridge";

/**
 * Where the bot plays. `harness` is every test and harness run: an
 * enumerator defect fails it. `live_match` is a live human match on A2,
 * the only place ADR-005 §1 lets the bot carry on after a defect.
 */
export type RefusalMode = "harness" | "live_match";

/** The bot's own request state when an `|error|` arrives. */
export interface CurrentRequest {
  request_seq: number;
  /** The server's id for it; the bot sends it with every choice. */
  rqid?: number;
  /** The set the bot chose from; `null` for a `wait` request, which asks for nothing. */
  legal: LegalChoiceSet | null;
  /**
   * Set on a forced switch when the bot does not know its own answer to the turn's move request (it was given by another
   * process, or by the server): its list may offer a Pokémon that the bot's own waiting switch brings in.
   */
  own_turn_unknown?: true;
}

/** A choice the bot sent, and the request it answered. */
export interface Submission {
  request_seq: number;
  choice: string;
}

export interface RefusalInput {
  /** The `|error|` text, without the `|error|` prefix. */
  error: string;
  submission: Submission;
  /** `null` when no request is open (none yet, or withdrawn by `|request|null`). */
  current: CurrentRequest | null;
  mode: RefusalMode;
  /** Choices for the current request the engine already refused, each with a `next`. */
  refused?: readonly string[];
}

export type Refusal =
  /**
   * `[Unavailable choice]` of a pending candidate: the engine revealed
   * hidden state, and the updated request that follows is a new request
   * (ADR-005 §1, ADR-006 rule 5).
   */
  | { kind: "unavailable"; choice: string }
  /**
   * Not a defect, dropped and logged (ADR-005 §1): the choice answered a
   * request that is no longer current (`not_current`), no request was open
   * (`no_request`), or the server or engine itself said so (`refused_as_stale`).
   */
  | { kind: "stale_choice"; choice: string; reason: "not_current" | "no_request" | "refused_as_stale" }
  /**
   * Not a defect: at a forced switch whose own turn choice is not known (`own_turn_unknown`) the engine refused a Pokémon
   * that a switch of the bot's own still brings in. The request stays open and the bot sends `next`, in any mode. The
   * battle's lists were not the rule's, so it is never an Episode.
   */
  | { kind: "own_switch_waiting"; choice: string; next: { choice: string; rqid?: number } }
  /**
   * Live match only: the engine refused a current, non-pending candidate.
   * The incident is `error` and the match is marked `defect: true`
   * (ADR-005 §1). After an `[Invalid choice]` the request stays open and the
   * bot sends `next`. After an `[Unavailable choice]` there is no `next`:
   * the engine always follows it with an updated request, which the server
   * gives a new `rqid`, so a choice sent against the old one would only come
   * back "too late". The updated request is a new request the policy answers.
   */
  | {
      kind: "defect";
      error: EnumeratorDefectError;
      defect: true;
      next?: { choice: string; rqid?: number };
    };

/** `sim/side.ts` `chooseSwitch`, for a Pokémon that a switch of the same side already brings in. */
const TAKEN = /^\[Invalid choice\] Can't switch: The Pokémon in slot \d+ can only switch in once$/;

/** A refusal no rule classifies. It is never retried. */
export class RefusalError extends Error {
  override name = "RefusalError";
}

/**
 * The refusals that say the choice met no open request, so it was never
 * judged as a choice. The server layer sends the first two without asking
 * the sim (server/room-battle.ts `choose`, :628 and :634). The sim sends the
 * third when the side has no request (sim/side.ts `choose`); the server
 * leaves its own state alone for it ("should not happen", room-battle.ts
 * :796-797) and forwards it (:819).
 */
const STALE_REFUSALS: readonly string[] = [
  "[Invalid choice] There's nothing to choose",
  "[Invalid choice] Sorry, too late to make a different move",
  "[Invalid choice] Can't do anything: ",
];

/**
 * Classifies an `|error|` the bot received after a submission (ADR-005 §1,
 * ADR-006 rules 5 and 6), by the bot's own request state first:
 *
 * - a choice for a request that is no longer current, or with no request
 *   open, is a `stale_choice`; so is a server-layer refusal;
 * - `[Unavailable choice]` of a pending candidate is `unavailable`;
 * - a Pokémon refused as already switching in, at a forced switch whose own turn
 *   choice is not known, is `own_switch_waiting`, with the next candidate;
 * - any other refusal of a current, non-pending candidate is an enumerator defect:
 *   it throws `EnumeratorDefectError` in a harness. In a live match, after
 *   an `[Invalid choice]`, it returns the next non-pending candidate in
 *   canonical order not yet refused, and finally `default`, each with the
 *   current `rqid`; after an `[Unavailable choice]` it returns no `next`.
 *
 * Call it on the `error` event, before reading the next frame: `current`
 * must be the request the refusal answered, not the updated request that
 * follows an `[Unavailable choice]`.
 *
 * Anything else throws `RefusalError`: a text that is not a choice refusal,
 * a refused pending candidate that revealed nothing, or a refused choice
 * outside the candidate set (`default` included).
 */
export function classifyRefusal(input: RefusalInput): Refusal {
  const { error, submission, current, mode, refused = [] } = input;
  const { choice } = submission;
  if (!error.startsWith("[Invalid choice]") && !error.startsWith("[Unavailable choice]")) {
    throw new RefusalError(`not a choice refusal: ${error}`);
  }
  if (current === null || current.legal === null) return { kind: "stale_choice", choice, reason: "no_request" };
  if (submission.request_seq !== current.request_seq) return { kind: "stale_choice", choice, reason: "not_current" };
  if (STALE_REFUSALS.some((text) => error.startsWith(text))) {
    return { kind: "stale_choice", choice, reason: "refused_as_stale" };
  }
  const legal = current.legal;
  if (legal.request_seq !== current.request_seq) {
    throw new RefusalError(`legal set is for request ${legal.request_seq}, not ${current.request_seq}`);
  }
  const { revealed } = judgeSubmission(choice, error);
  if (revealed && legal.pending.includes(choice)) return { kind: "unavailable", choice };
  const index = legal.choices.indexOf(choice);
  if (index < 0) throw new RefusalError(`refused ${choice}, which is not a non-pending candidate: ${error}`);
  const tried = new Set([...refused, choice]);
  const send = (nextChoice = "default") => (current.rqid === undefined ? { choice: nextChoice } : { choice: nextChoice, rqid: current.rqid });
  if (current.own_turn_unknown === true && TAKEN.test(error)) {
    // The policy may have picked any of them: every other candidate is open, before or after it.
    return { kind: "own_switch_waiting", choice, next: send(legal.choices.find((c) => !tried.has(c))) };
  }
  const defect = new EnumeratorDefectError([{ choice, legal: false, error }]);
  if (mode === "harness") throw defect;
  if (revealed) return { kind: "defect", error: defect, defect: true };
  return { kind: "defect", error: defect, defect: true, next: send(legal.choices.slice(index + 1).find((c) => !tried.has(c))) };
}
