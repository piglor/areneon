import {
  actorRule,
  continueChannel,
  type Engine,
  legalChoiceSet,
  type LegalChoiceSet,
  type OwnChoice,
  type PlayerChannel,
  type PokemonSet,
  resolveFormat,
  teamSheetsOf,
  turnChoiceKnown,
  type RulesSnapshot,
  searchSkipReason,
  type SearchSkipReason,
  type SyntheticTeamHashes,
  higherClass,
  classOfSets,
  validateTeam,
  withWaitingSwitches,
} from "@areneon/showdown-bridge";
import { A2Channel } from "./a2-channel.ts";
import { type ChallengeRefusal, decideChallenge, timerOn, toId, userName } from "./challenge.ts";
import {
  A2_BUDGET_CONFIG,
  battleBudget,
  type Budget,
  type BudgetConfig,
  estimateRemainingDecisions,
  previewBudget,
  type TimerSnapshot,
} from "./deadline.ts";
import { assertLocal } from "./local-url.ts";
import { OtsDecline, OtsDeclineError, type OtsFailure, type OtsStatus } from "./ots.ts";
import { GLOBAL_ROOM, ProtocolReader, type RoomEvent, type SequencedRequest } from "./protocol.ts";
import { classifyRefusal, type CurrentRequest, type Refusal, type RefusalMode, type Submission } from "./refusal.ts";
import type { Transport } from "./transport.ts";
import {
  type AutoChooseDetection,
  DEFAULT_SNAPSHOT_WAIT_MS,
  DeadlineWatchdog,
  type WatchdogFire,
  type WatchdogReason,
} from "./watchdog.ts";
import { connectWebSocket } from "./websocket-transport.ts";

/** A session that cannot go on: it forfeits its open battle and stops. */
export class SessionError extends Error {
  override name = "SessionError";
}

/** What the session asks a policy: one open request, as the bot's own player sees it. */
export interface PolicyQuestion {
  /** The battle room: one game. */
  room: string;
  /** The open request, numbered as the channel numbers it, with the slots the bot's own waiting switches take. */
  request: SequencedRequest & { rqid: number };
  /** The bot's own channel over every connection so far. Its last line is the request. */
  channel: PlayerChannel;
  /** The choices the bot has sent in this battle, by request number. */
  own_choices: readonly OwnChoice[];
  legal: LegalChoiceSet;
  /** The bot's own team in this battle, as the format plays it. */
  team: PokemonSet[];
  /** What is left of the decision's time. An answer after it is not used. */
  budget_ms: number;
}

/** A policy that decides asynchronously. The session never waits for it past the budget. */
export interface SessionPolicy {
  /** Who decides: recorded with every decision. */
  readonly policy_id: string;
  /** One of the candidates, `legal.choices` or `legal.pending`. A rejection makes the session play its fallback. */
  decide(question: PolicyQuestion): Promise<{ choice: string }>;
}

/**
 * How a decision with a policy configured came about. Anything but `answered` is the fallback, the first legal choice: the policy
 * was `late`, it `failed`, its answer was `not_a_candidate`, or there was `no_time` to ask it (no timer state, or no budget).
 */
export type PolicyOutcome = "answered" | "late" | "failed" | "not_a_candidate" | "no_time";

export interface A2BotOptions {
  engine: Engine;
  /** The rules snapshot for the pin, loaded once (`loadRulesSnapshot`). */
  snapshot: RulesSnapshot;
  /** The local server's WebSocket URL. Refused unless `assertLocal` passes. */
  url: string;
  /** The bot's bare user name (ADR-005 §4: it carries the session's random suffix). */
  name: string;
  /** The human named at launch: the only challenger accepted (ADR-005 §4). */
  challenger: string;
  /** The format the team is for. The team must pass the pinned validator for it. */
  format: string;
  /**
   * The bot's team, or a function that is asked for it at the login and whenever a challenge is accepted: the battle that starts
   * then is played with it, and one that runs keeps its own.
   */
  team: PokemonSet[] | (() => PokemonSet[]);
  /**
   * The synthetic teams there are (hashes, `syntheticTeamHashes`). The class of
   * every channel the session builds is proven from it, never given (ADR-008 §5):
   * `synthetic` only if the bot's team is in this set and the opponent's team is
   * known and in it too. Default: none, so every channel is `private`.
   */
  known_synthetic?: SyntheticTeamHashes;
  /**
   * The opponent's team, when the harness knows it (bot-vs-bot recordings). The
   * server never shows a bot the full opposing team (Closed Team Sheet), so an
   * unknown opponent counts as `private`. A `live_match` is against a human whose
   * team is never known. Harness runs only: it is refused unless `mode` is
   * explicitly `harness` (the default is not enough), so a caller cannot name a
   * human's team as known by leaving the mode out.
   */
  opponent_team?: PokemonSet[];
  /** `live_match` only against a human (ADR-005 §1). Default `harness`. */
  mode?: RefusalMode;
  /** Stop once this many battles have ended. Default: never. */
  battles?: number;
  /** Stops the session; an open battle is left to the server. */
  signal?: AbortSignal;
  /**
   * Bot-vs-bot harness only: once logged in, challenge this user to `format`.
   * A sparring bot never challenges; the human does.
   */
  challenge?: string;
  /** Opens a transport to `url`. Default `connectWebSocket`. */
  connect?: (url: string) => Promise<Transport>;
  /** Local monotonic time in ms. Default `performance.now`. */
  clock?: () => number;
  /** Default `A2_BUDGET_CONFIG`. */
  budget?: BudgetConfig;
  /**
   * The bot plays a search policy (ADR-026 section 6): the remaining bank (ms) below which it skips the search and plays the
   * pair's own choice (`SearchConfig.a2_clock_floor_ms`). The session records `search_skipped` on every battle decision made
   * below it, so a replay does not expect a search there. It runs no search itself, and A2 results are never evaluation.
   */
  search?: { a2_clock_floor_ms: number };
  /** Who chooses. Absent: the actor rule (the first legal choice) answers every request at once. */
  policy?: SessionPolicy;
  /**
   * How long a request waits for the server's timer snapshot before it is
   * answered without one (the server skips it when the bank is 0 or only one
   * player has time left; see `watchdog.ts`). Default 1 s.
   */
  snapshotWaitMs?: number;
  /**
   * How long the Open Team Sheets decline waits for its confirmation when its
   * Team Preview request has no timer snapshot (a rejoin that lost it, the
   * watchdog's `snapshot_missing`, the timer off). Measured from the moment
   * the decline is sent. Default 5 s: the confirmation is one local round
   * trip, and the server's own tick is 5 s. See `#decide`.
   */
  declineWaitMs?: number;
  /**
   * After a close the session reconnects at once, then every `delayMs`, up
   * to `attempts` times in a row without a login in between. Default 5 x 200 ms.
   */
  reconnect?: { attempts: number; delayMs: number };
  /**
   * After the bot accepts a challenge, how long it waits for the battle to
   * start before it takes the accept for failed and may accept again.
   * Default 10 s.
   */
  acceptTimeoutMs?: number;
  onLog?: (entry: SessionLog) => void;
  /**
   * Called once per battle, when it ends. A fatal error that ends the session
   * calls it too, once for each battle still unfinished (its record has
   * `fatal` set), just before `runA2Bot` rejects; an `onBattle` that throws
   * there does not change the rejection.
   */
  onBattle?: (record: A2BattleRecord, team: PokemonSet[]) => void;
}

/** One answered request. Only the bot's own view: its request, its candidates, its choice. */
export interface DecisionRecord {
  request_seq: number;
  /** The count of `|request|` lines in this player's channel at the decision: the observation's numbering. */
  channel_request_seq: number;
  rqid: number;
  request_hash: string;
  phase: "preview" | "move" | "forceSwitch";
  /** The candidates the choice came from (`judge: null`: the engine judges at submission). */
  legal: LegalChoiceSet;
  choice: string;
  /**
   * The server's timer snapshot for this request; `null` when none came
   * (a request re-sent on a rejoin, or the timer off), and the budget is 0.
   */
  timer: TimerSnapshot | null;
  budget: Budget;
  /** The update after an `[Unavailable choice]` keeps the original request's receipt and budget (ADR-005 §3). */
  inherited: boolean;
  /** Set when the watchdog made this decision, with the fallback: `snapshot_missing` has a zero budget, `overrun` the real one. */
  watchdog?: WatchdogReason;
  /** Set when the session has a policy: who it is and whether this choice is its own (see `PolicyOutcome`). */
  policy?: { policy_id: string; outcome: PolicyOutcome };
  /**
   * Set when this decision was first made after a rejoin, with the timer on and no snapshot for it
   * (the server sent the snapshot to the old connection and does not replay it). An Episode cannot
   * carry such a decision (`a2Episode` refuses it with a code of its own); the record is kept.
   */
  rejoin_without_snapshot?: true;
  remaining_decisions_estimate?: number;
  /**
   * Set when a search policy is configured (`A2BotOptions.search`) and the server's timer snapshot shows less bank than its
   * floor: the search is skipped, the pair plays (ADR-026 section 6). Absent otherwise, and on a decision with no snapshot.
   */
  search_skipped?: SearchSkipReason;
  /** Local ms from the (original) request's receipt to the send. */
  elapsed_ms: number;
}

export type BattleResult = "win" | "loss" | "tie" | "unfinished";

/** One battle as the bot saw it: its own channel and decisions, never the omniscient view. */
export interface A2BattleRecord {
  room: string;
  player: PlayerChannel["player"] | null;
  result: BattleResult;
  winner: string | null;
  ots: OtsStatus;
  ots_failure: { reason: OtsFailure; detail: string } | null;
  /** A live human match on the local server (ADR-005 §1) in which the engine refused a non-pending candidate: excluded from evaluation. */
  defect: boolean;
  /**
   * Set when a forced switch offered a Pokémon that the bot's own waiting switch brings in, because this process did not know
   * the turn's own choice, and the engine refused it. `a2Episode` refuses the battle: it is a record and an incident only.
   */
  own_switch_unknown?: true;
  /** Requests the server answered for the bot (`server_auto_choose_detected`): it must never fire (ADR-005 §3). */
  server_auto_chooses: AutoChooseDetection[];
  decisions: DecisionRecord[];
  /**
   * This player's channel, one per connection that joined the room (each
   * starts at its `|init|`). A rejoin's channel holds the replayed room log,
   * not the requests before it: `a2Episode` joins them (`continueChannel`)
   * into the one channel an Episode stores. The session joins them as it goes,
   * so a decision's `channel_request_seq` already numbers the joined channel.
   */
  channels: PlayerChannel[];
  /**
   * Set when a fatal error ended the session while this battle was unfinished
   * (the bot forfeited it if it could): the error's class name, never its
   * message (it can quote server text). The record is as complete as the
   * session could make it: `player` is null and `channels` empty before the
   * first request; `channel_complete` is false when the open connection's
   * channel could not be built, so `channels` lacks that last part.
   */
  fatal: { error: string; channel_complete: boolean } | null;
}

export interface A2SessionResult {
  battles: A2BattleRecord[];
}

export type SessionLog =
  | { event: "connected"; attempt: number }
  | { event: "disconnected"; code: number }
  | { event: "logged_in"; name: string }
  | { event: "challenge_accepted"; from: string; format: string }
  /** An accepted challenge whose battle did not start: the bot may accept again. */
  | { event: "accept_abandoned"; reason: "timeout" | "disconnected" }
  | {
      event: "challenge_rejected";
      from: string;
      format: string;
      reason: ChallengeRefusal | "busy" | "stopping";
      detail: string;
    }
  | { event: "battle_started"; room: string }
  | { event: "decision"; room: string; decision: DecisionRecord }
  /** A rejoin re-sent a request the server already holds a choice for: not chosen again. */
  | { event: "sentchoice"; room: string; request_seq: number; choice: string }
  /** A rejoin re-sent a request the bot had answered, without `|sentchoice|`: the choice is sent again. */
  | { event: "resent_choice"; room: string; request_seq: number; choice: string }
  | { event: "refusal"; room: string; refusal: Refusal }
  /**
   * `line` is the raw text of a line the channel did not keep. Operator-only
   * data: it can hold anything the server sent, so a CLI log shows its kind
   * only (`|kind`), and nothing but this event carries it.
   */
  | { event: "dropped"; room: string; line: string }
  | { event: "ots_failure"; room: string; reason: OtsFailure; detail: string }
  /** The watchdog sent the fallback: the snapshot never came, or the policy overran. */
  | { event: "watchdog"; room: string; rqid: number; request_seq: number; reason: WatchdogReason }
  /** The policy failed or named no candidate: the first legal choice was played. `detail` is for the operator. */
  | { event: "policy_fallback"; room: string; rqid: number; request_seq: number; reason: "failed" | "not_a_candidate"; detail: string }
  /** The server chose for the bot: a newer request arrived while this one was unanswered. */
  | { event: "server_auto_choose_detected"; room: string; detection: AutoChooseDetection }
  | { event: "battle_ended"; room: string; result: BattleResult; winner: string | null }
  /**
   * A decision was first made after a rejoin with no timer snapshot: the battle plays on and its
   * record is kept for analysis, but it can never be an Episode or training data (ADR-008 E1b).
   */
  | { event: "incident"; room: string; kind: "rejoin_without_timer_snapshot"; request_seq: number }
  /** The engine refused a Pokémon that the bot's own waiting switch brings in: this process did not know that choice. */
  | { event: "incident"; room: string; kind: "own_switch_unknown"; request_seq: number }
  /** A `|popup|` or a global `|error|`: server text for the operator. */
  | { event: "server_message"; line: string };

/** `|inactive|` with the player's own timer state, sent after each new request (server/room-battle.ts `nextRequest`). */
const TIME_LEFT = /^\|inactive\|Time left: (\d+) sec this turn \| (\d+) sec total(?: \| (\d+) sec grace)?$/;
const TIMER_ON = "|inactive|Battle timer is ON";
const TIMER_OFF = "|inactiveoff|";
const BATTLE_INIT = "|init|battle";
/** No timer state: skip the policy and send at once. */
const ZERO_BUDGET: Budget = Object.freeze({ submit_within_ms: 0, policy_budget_ms: 0 });
/** The decline's confirmation window when its preview request has no snapshot (see `declineWaitMs`). */
const DEFAULT_DECLINE_WAIT_MS = 5_000;

/** A request the bot has not answered yet. */
interface Pending {
  request: SequencedRequest & { rqid: number };
  legal: LegalChoiceSet;
  channel: PlayerChannel;
  channel_request_seq: number;
  received_at: number;
}

/** A request the policy is deciding. */
interface Thinking {
  pending: Pending;
  deadline: Deadline;
  /** The connection was lost: nothing can be sent until the server sends the request again. */
  detached: boolean;
  /** What the policy came to while detached, applied on the rejoin. */
  held: (() => void) | undefined;
}

interface Deadline {
  timer: TimerSnapshot | null;
  budget: Budget;
  inherited: boolean;
  watchdog?: WatchdogReason;
  rejoin_without_snapshot?: true;
  remaining_decisions_estimate?: number;
  search_skipped?: SearchSkipReason;
}

/** The bot's team as the server has it. */
interface HeldTeam {
  /** What `A2BotOptions.team` gave: the same again needs no new `/utm`. */
  given: PokemonSet[];
  /** As the format plays it. */
  team: PokemonSet[];
  packed: string;
  data_class: PlayerChannel["data_class"];
}

/** One battle room, across connections. */
interface Battle {
  room: string;
  held: HeldTeam;
  ots: OtsDecline;
  otsTimer: ReturnType<typeof setTimeout> | undefined;
  otsFailure: A2BattleRecord["ots_failure"];
  player: PlayerChannel["player"] | null;
  /** The open request, numbered as the current connection numbers it. */
  current: (CurrentRequest & { phase: SequencedRequest["phase"]; channel_request_seq: number }) | null;
  /** The open request while it waits for its timer snapshot. */
  pending: Pending | undefined;
  /** The open request while the policy decides it. An answer for any other is dropped. */
  thinking: Thinking | undefined;
  /** The deadline of `pending` and the server auto-choose detector. */
  watchdog: DeadlineWatchdog;
  submission: (Submission & { rqid: number }) | undefined;
  /** Every request seen, by rqid: its hash. */
  seen: Map<number, string>;
  /** The choice the bot made for each answered request, by rqid. */
  answered: Map<number, string>;
  /** The last decision's receipt and deadline, inherited by an update request. */
  last: { received_at: number; deadline: Deadline } | undefined;
  /** The choice the bot last sent for each request, numbered as `channel_request_seq`: what the rule for its own waiting switches reads. */
  own: Map<number, string>;
  /** Choices for the current request the engine refused, each followed by the next candidate. */
  refused: string[];
  /** The next request is the server's re-send on a rejoin. */
  rejoin: boolean;
  /**
   * Whether the battle timer is on, as last seen on any connection. A rejoin
   * starts from it, and the room log replayed on the rejoin then corrects it.
   */
  timer: boolean;
  result: BattleResult;
  winner: string | null;
  defect: boolean;
  ownSwitchUnknown: boolean;
  autoChooses: AutoChooseDetection[];
  decisions: DecisionRecord[];
  /** Each kept connection's own channel, as the record lists them. */
  channels: PlayerChannel[];
  /**
   * The kept channels joined into the battle's one continuous channel
   * (`continueChannel`); undefined before the first connection is kept. The
   * request numbers of an observation, and so of a decision, follow it.
   */
  joined: PlayerChannel | undefined;
}

/** One battle room on one connection. */
interface RoomOnConnection {
  /** Frames since `|init|`, kept until the first request names the player's seat. */
  frames: string[];
  channel: A2Channel | undefined;
  /** How many of the channel's dropped lines are logged already: each build repeats them. */
  logged: number;
}

interface Connection {
  transport: Transport;
  reader: ProtocolReader;
  rooms: Map<string, RoomOnConnection>;
  loggedIn: boolean;
}

/**
 * Runs the A2 bot on the local server (ADR-005 §1-§4) until `battles` have
 * ended or `signal` aborts.
 *
 * - It connects only through `assertLocal`, and logs in as `name` with
 *   `/trn <name>,0,`: the launcher starts the server with `--no-security`,
 *   which makes it take an unregistered name without a token
 *   (server/config-loader.ts `noguestsecurity`, server/users.ts
 *   `validateToken`). It then sets its team with `/utm`.
 * - It accepts only challenges `decideChallenge` accepts, one battle at a time.
 * - In a battle it sends `/timer on` at `|init|battle`, declines open team
 *   sheets through one `OtsDecline` per room that lives across reconnects,
 *   and sends its preview choice only through `submitPreview`.
 * - It answers every non-`wait` request from the request's candidates
 *   (`legalChoiceSet`, `judge: null`), with `policy`'s choice or, without a
 *   policy, the actor rule's: the engine judges at submission, and refusals
 *   are classified by `classifyRefusal`. A policy that is late, fails or names
 *   no candidate is replaced by the actor rule, once; its answer to a request
 *   that is no longer open is dropped.
 * - Each new request's budget comes from the server's timer snapshot that
 *   follows it (`previewBudget` / `battleBudget`); the update request after
 *   an `[Unavailable choice]` inherits the original's. A request with no
 *   snapshot to come gets a zero budget, and one whose snapshot does not
 *   come within `snapshotWaitMs` is answered by the watchdog (`watchdog.ts`),
 *   which also detects the server choosing for the bot.
 * - On a close it reconnects and logs in again; the server rejoins the bot
 *   to its battle and re-sends its request, with `|sentchoice|` if it holds
 *   a choice (ADR-005 §1). Each connection's channel starts at its `|init|`;
 *   the session joins them (`continueChannel`) so a rejoined bot observes, decides and numbers
 *   its requests on the battle's one channel.
 * - An `|error|` no rule classifies, an enumerator defect in a harness run,
 *   or a request the pinned decoder refuses ends the session: it forfeits the
 *   open battle and rejects.
 *
 * It records only the bot's own player channel and decisions.
 */
export async function runA2Bot(options: A2BotOptions): Promise<A2SessionResult> {
  assertLocal(options.url);
  const battles = options.battles ?? Infinity;
  if (battles !== Infinity && !(Number.isSafeInteger(battles) && battles >= 1)) {
    throw new RangeError(`battles must be a positive integer, not ${battles}`);
  }
  if (options.opponent_team !== undefined && options.mode !== "harness") {
    throw new SessionError("an opponent team is given only to a bot-vs-bot harness run (mode harness): a human's team is never known");
  }
  // A2 plays closed-sheet formats only (decideChallenge refuses an open one; there is no confirmready path).
  if (teamSheetsOf(options.snapshot.formats[options.format] ?? {}) === "open") {
    throw new SessionError(`${options.format} is an open-sheet format: the A2 bot client plays closed-sheet formats only`);
  }
  const held = holdTeam(options);
  const decline = options.declineWaitMs ?? DEFAULT_DECLINE_WAIT_MS;
  if (!(Number.isSafeInteger(decline) && decline >= 1)) {
    throw new RangeError(`declineWaitMs must be a positive whole number of ms, not ${decline}`);
  }
  return new Session(options, battles, held).run();
}

/**
 * The class of what the session records, proven by source: the higher of the
 * bot's team and the opponent's, each `synthetic` only for a hash in
 * `known_synthetic`. An opponent the bot cannot hash counts as `private`.
 * Taken before the validator, which normalises sets in place.
 */
function battleClassOf(options: A2BotOptions, team: PokemonSet[]): PlayerChannel["data_class"] {
  const known = options.known_synthetic ?? new Set<string>();
  const own = classOfSets(team, known);
  const rival = options.opponent_team === undefined ? "private" : classOfSets(options.opponent_team, known);
  return higherClass(own, rival);
}

/** Asks for the bot's team and checks it. */
function holdTeam(options: A2BotOptions): HeldTeam {
  const given = typeof options.team === "function" ? options.team() : options.team;
  const data_class = battleClassOf(options, given);
  const format = resolveFormat(options.engine, options.format, options.snapshot);
  const verdict = validateTeam(options.engine, format, given);
  if (!verdict.valid) throw new SessionError(`the team is not valid for ${options.format}: ${verdict.problems.join("; ")}`);
  return { given, team: structuredClone(given), packed: options.engine.sim.Teams.pack(given), data_class };
}

class Session {
  readonly #options: A2BotOptions;
  readonly #battlesWanted: number;
  readonly #clock: () => number;
  readonly #connect: (url: string) => Promise<Transport>;
  readonly #reconnect: { attempts: number; delayMs: number };
  #held: HeldTeam;
  readonly #battles = new Map<string, Battle>();
  #connection: Connection | undefined;
  #failures = 0;
  #retryTimer: ReturnType<typeof setTimeout> | undefined;
  #challenged = false;
  #accepting = false;
  /** What the challenger said again while an accept waits for its battle. */
  #saidAgain: RoomEvent | undefined;
  #acceptTimer: ReturnType<typeof setTimeout> | undefined;
  #onAbort: (() => void) | undefined;
  #ended = 0;
  #stopping = false;
  #settled = false;
  readonly #done = Promise.withResolvers<A2SessionResult>();

  constructor(options: A2BotOptions, battles: number, held: HeldTeam) {
    this.#held = held;
    this.#options = options;
    this.#battlesWanted = battles;
    this.#clock = options.clock ?? (() => performance.now());
    this.#connect = options.connect ?? ((url) => connectWebSocket(url));
    this.#reconnect = options.reconnect ?? { attempts: 5, delayMs: 200 };
  }

  run(): Promise<A2SessionResult> {
    const done = this.#done.promise;
    const { signal } = this.#options;
    if (signal?.aborted === true) {
      this.#stop();
      return done;
    }
    this.#onAbort = () => this.#stop();
    signal?.addEventListener("abort", this.#onAbort, { once: true });
    void this.#open(1);
    return done;
  }

  #log(entry: SessionLog): void {
    this.#options.onLog?.(entry);
  }

  async #open(attempt: number): Promise<void> {
    let transport: Transport;
    try {
      transport = await this.#connect(this.#options.url);
    } catch (error) {
      this.#retry(error);
      return;
    }
    if (this.#stopping) {
      transport.close();
      return;
    }
    const connection: Connection = { transport, reader: new ProtocolReader(), rooms: new Map(), loggedIn: false };
    this.#connection = connection;
    this.#guard(() => this.#log({ event: "connected", attempt }));
    transport.onClose((code) => this.#guard(() => this.#closed(connection, code)));
    transport.onFrame((frame) => this.#guard(() => this.#frame(connection, frame)));
  }

  /** A failed connect or a close before the next login: try again, or give up. */
  #retry(cause: unknown): void {
    this.#failures += 1;
    if (this.#stopping) return this.#finish();
    if (this.#failures > this.#reconnect.attempts) {
      return this.#fail(new SessionError(`no connection after ${this.#reconnect.attempts} attempts`, { cause }));
    }
    const attempt = this.#failures + 1;
    const delay = this.#failures === 1 ? 0 : this.#reconnect.delayMs;
    this.#retryTimer = setTimeout(() => void this.#open(attempt), delay);
  }

  #guard(fn: () => void): void {
    try {
      fn();
    } catch (error) {
      this.#fail(error);
    }
  }

  #send(line: string): void {
    const connection = this.#connection;
    if (connection === undefined) throw new SessionError(`not connected: cannot send ${line}`);
    connection.transport.send(line);
  }

  #closed(connection: Connection, code: number): void {
    this.#connection = undefined;
    // An accept that was waiting for its battle on this connection can no longer be told.
    this.#acceptEnded("disconnected");
    for (const [room, state] of connection.rooms) {
      const battle = this.#battles.get(room);
      if (battle !== undefined && battle.result === "unfinished") {
        // The rejoin re-sends the request, and a held one is answered then.
        battle.watchdog.cancel();
        if (battle.thinking !== undefined) battle.thinking.detached = true;
        this.#keepChannel(battle, state);
      }
    }
    if (this.#stopping) return this.#finish();
    this.#log({ event: "disconnected", code });
    this.#retry(new SessionError(`connection closed with code ${code}`));
  }

  #stop(): void {
    if (this.#stopping) return;
    this.#stopping = true;
    clearTimeout(this.#retryTimer);
    if (this.#connection === undefined) return this.#finish();
    this.#connection.transport.close();
  }

  #fail(error: unknown): void {
    this.#stopping = true;
    for (const battle of this.#battles.values()) {
      if (battle.result !== "unfinished") continue;
      try {
        this.#send(`${battle.room}|/forfeit`);
      } catch {
        // Not connected: the server's timer ends the battle.
      }
    }
    if (!this.#settled) this.#reportUnfinished(error);
    this.#settle(() => this.#done.reject(error));
    this.#connection?.transport.close();
  }

  /**
   * A fatal error ends the session: every unfinished battle is handed to
   * `onBattle` first, so its record is stored whatever the caller does with
   * the rejection. The open connection's channel is kept now (a close would
   * have kept it); if it cannot be built the record says so and goes without.
   */
  #reportUnfinished(error: unknown): void {
    for (const battle of this.#battles.values()) {
      if (battle.result !== "unfinished") continue;
      const state = this.#connection?.rooms.get(battle.room);
      let channel_complete = true;
      if (state?.channel !== undefined) {
        try {
          this.#keepChannel(battle, state);
        } catch {
          channel_complete = false;
        }
      }
      const fatal = { error: error instanceof Error ? error.name : "unknown", channel_complete };
      try {
        this.#options.onBattle?.(this.#record(battle, fatal), battle.held.team);
      } catch {
        // The rejection stays the fatal error; a failing sink cannot replace it.
      }
    }
  }

  #finish(): void {
    this.#settle(() => this.#done.resolve({ battles: [...this.#battles.values()].map((b) => this.#record(b)) }));
  }

  #settle(fn: () => void): void {
    if (this.#settled) return;
    this.#settled = true;
    clearTimeout(this.#retryTimer);
    clearTimeout(this.#acceptTimer);
    if (this.#onAbort !== undefined) this.#options.signal?.removeEventListener("abort", this.#onAbort);
    for (const battle of this.#battles.values()) {
      clearTimeout(battle.otsTimer);
      battle.watchdog.dispose();
      battle.thinking = undefined;
    }
    fn();
  }

  #record(battle: Battle, fatal: A2BattleRecord["fatal"] = null): A2BattleRecord {
    return {
      room: battle.room,
      player: battle.player,
      result: battle.result,
      winner: battle.winner,
      ots: battle.ots.status,
      ots_failure: battle.otsFailure,
      defect: battle.defect,
      ...(battle.ownSwitchUnknown ? { own_switch_unknown: true as const } : {}),
      server_auto_chooses: battle.autoChooses,
      decisions: battle.decisions,
      channels: battle.channels,
      fatal,
    };
  }

  #frame(connection: Connection, frame: string): void {
    const now = this.#clock();
    const events = connection.reader.read(frame);
    const room = events[0]?.room;
    if (room === undefined) return;
    if (room === GLOBAL_ROOM) {
      for (const event of events) this.#global(connection, event);
      return;
    }
    if (events.some((event) => event.kind === "line" && event.line === BATTLE_INIT)) this.#joined(connection, room);
    const battle = this.#battles.get(room);
    const state = connection.rooms.get(room);
    if (battle === undefined || battle.result !== "unfinished") return;
    if (events.some((event) => event.kind === "line" && event.line.startsWith("|noinit|"))) {
      // The room the bot is in a battle of is gone or refused: the battle can no longer be finished.
      throw new SessionError(`${room}: the server refused the join of an unfinished battle`);
    }
    if (state === undefined) return;
    this.#receive(battle, state, frame, events);
    events.forEach((event, i) => this.#battleEvent(battle, state, event, events.slice(i + 1), now));
  }

  #global(connection: Connection, event: RoomEvent): void {
    if (event.kind === "error") return this.#log({ event: "server_message", line: `|error|${event.error}` });
    if (event.kind !== "line") return;
    const { line } = event;
    const { name } = this.#options;
    if (line.startsWith("|challstr|")) return this.#send(`|/trn ${name},0,`);
    if (line.startsWith("|nametaken|")) {
      // Held by a connection the server has not dropped yet: close and try again.
      this.#log({ event: "server_message", line });
      return connection.transport.close();
    }
    if (line.startsWith("|popup|")) return this.#log({ event: "server_message", line });
    if (line.startsWith("|updateuser|")) return this.#updateUser(connection, line);
    this.#challenge(event);
  }

  #updateUser(connection: Connection, line: string): void {
    const [identity = "", named] = line.slice("|updateuser|".length).split("|");
    if (connection.loggedIn || named !== "1" || toId(userName(identity)) !== toId(this.#options.name)) return;
    connection.loggedIn = true;
    this.#failures = 0;
    this.#send(`|/utm ${this.#held.packed}`);
    this.#log({ event: "logged_in", name: userName(identity) });
    // The server rejoins the user to its running battles on its own, but not to one that ended
    // while the bot was away: a `/join` is the only way to learn its end. For a room the
    // connection is in already it does nothing (server/users.ts `joinRoom`), so it is always sent.
    for (const battle of this.#battles.values()) {
      if (battle.result === "unfinished") this.#send(`|/join ${battle.room}`);
    }
    const { challenge, format } = this.#options;
    if (challenge !== undefined && !this.#challenged) {
      this.#challenged = true;
      this.#send(`|/challenge ${challenge}, ${format}`);
    }
  }

  #challenge(event: RoomEvent): void {
    const { engine, snapshot, name, challenger } = this.#options;
    const decision = decideChallenge(event, { engine, snapshot, botName: name, challenger });
    if (decision === null) return;
    const { from, format } = decision.challenge;
    if (decision.kind === "reject") {
      this.#send(decision.command);
      return this.#log({ event: "challenge_rejected", from, format, reason: decision.reason, detail: decision.detail });
    }
    // The server says a challenge again when it is sent twice. To reject the second would cancel the first, whose battle is starting.
    if (this.#accepting && !this.#stopping) {
      this.#saidAgain = event;
      return;
    }
    const open = [...this.#battles.values()].filter((b) => b.result === "unfinished").length;
    // One accept at a time: the battle it makes shows only at `|init|battle`.
    const busy = open > 0 || this.#ended >= this.#battlesWanted;
    if (this.#stopping || busy) {
      this.#send(`|/reject ${toId(from)}`);
      const [reason, detail] = this.#stopping
        ? (["stopping", "the bot is stopping"] as const)
        : (["busy", "the bot plays one battle at a time"] as const);
      return this.#log({ event: "challenge_rejected", from, format, reason, detail });
    }
    // The server takes the team at the accept, so a battle that runs keeps its own.
    const { team } = this.#options;
    if (typeof team === "function" && team() !== this.#held.given) {
      this.#held = holdTeam(this.#options);
      this.#send(`|/utm ${this.#held.packed}`);
    }
    this.#send(decision.command);
    // A battle that starts after the timeout is still counted by `open`, so at
    // worst one more concurrent accept is possible, never a third.
    this.#accepting = true;
    this.#acceptTimer = setTimeout(
      () => this.#guard(() => this.#acceptEnded("timeout")),
      this.#options.acceptTimeoutMs ?? 10_000,
    );
    this.#log({ event: "challenge_accepted", from, format });
  }

  /** The accepted battle started, or will not: the next challenge may be accepted. */
  #acceptEnded(reason?: "timeout" | "disconnected"): void {
    clearTimeout(this.#acceptTimer);
    const was = this.#accepting;
    this.#accepting = false;
    const again = this.#saidAgain;
    this.#saidAgain = undefined;
    if (was && reason !== undefined) this.#log({ event: "accept_abandoned", reason });
    // No battle came: the challenger may have taken the first challenge back and made another.
    if (reason === "timeout" && again !== undefined) this.#challenge(again);
  }

  /** `|init|battle`: a new channel for the room on this connection; a new battle, or a rejoin. */
  #joined(connection: Connection, room: string): void {
    connection.rooms.set(room, { frames: [], channel: undefined, logged: 0 });
    this.#acceptEnded();
    const known = this.#battles.get(room);
    if (known !== undefined) {
      known.rejoin = true;
      return;
    }
    const battle: Battle = {
      room,
      held: this.#held,
      ots: new OtsDecline({ room, botName: this.#options.name, send: (line) => this.#send(line) }),
      otsTimer: undefined,
      otsFailure: null,
      player: null,
      current: null,
      pending: undefined,
      thinking: undefined,
      watchdog: new DeadlineWatchdog({
        clock: this.#clock,
        onFire: (fire) => this.#guard(() => this.#watchdogFired(battle, fire)),
      }),
      submission: undefined,
      seen: new Map(),
      answered: new Map(),
      last: undefined,
      refused: [],
      rejoin: false,
      timer: false,
      result: "unfinished",
      winner: null,
      defect: false,
      ownSwitchUnknown: false,
      own: new Map(),
      autoChooses: [],
      decisions: [],
      channels: [],
      joined: undefined,
    };
    this.#battles.set(room, battle);
    this.#log({ event: "battle_started", room });
  }

  /** Feeds the frame to the room's A2Channel, made once the first request names the bot's seat. */
  #receive(battle: Battle, state: RoomOnConnection, frame: string, events: RoomEvent[]): void {
    if (state.channel !== undefined) {
      state.channel.receive(frame);
      return;
    }
    state.frames.push(frame);
    const request = events.find((event) => event.kind === "request");
    if (request === undefined) return;
    const player = request.request.player as PlayerChannel["player"];
    // A rejoin is the same seat (ADR-008 §3): a request for the other one is not this battle's channel.
    if (battle.player !== null && battle.player !== player) {
      throw new SessionError(`${battle.room}: a rejoin received a request for ${player}, not the bot's seat ${battle.player}`);
    }
    battle.player = player;
    state.channel = new A2Channel({ room: battle.room, player, data_class: battle.held.data_class });
    for (const kept of state.frames) state.channel.receive(kept);
    state.frames = [];
  }

  /**
   * This connection's channel as built now, and the battle's one channel with
   * it: the kept channels of the earlier connections joined to it by
   * `continueChannel` (equal to the channel itself on the first connection).
   * Logs each dropped line once per channel. The join fails closed
   * (`ObservationError`) on a rejoin that does not continue the earlier
   * channel, which ends the session like any channel that cannot be built.
   */
  #built(battle: Battle, channel: A2Channel, state: RoomOnConnection): { own: PlayerChannel; joined: PlayerChannel } {
    const built = channel.build();
    for (const line of built.dropped.slice(state.logged)) this.#log({ event: "dropped", room: battle.room, line });
    state.logged = built.dropped.length;
    const own = built.channel;
    return { own, joined: battle.joined === undefined ? own : continueChannel(battle.joined, own) };
  }

  /** The battle's channel as it stands: what an observation of the next decision is built from. */
  #build(battle: Battle, channel: A2Channel, state: RoomOnConnection): PlayerChannel {
    return this.#built(battle, channel, state).joined;
  }

  /** The connection ends: its channel is kept as it is and joined to the battle's. */
  #keepChannel(battle: Battle, state: RoomOnConnection): void {
    if (state.channel !== undefined) {
      const { own, joined } = this.#built(battle, state.channel, state);
      battle.channels.push(own);
      battle.joined = joined;
    }
    state.channel = undefined;
  }

  #battleEvent(battle: Battle, state: RoomOnConnection, event: RoomEvent, rest: RoomEvent[], now: number): void {
    if (battle.result !== "unfinished") return;
    // The Team Preview request reaches the decline with its budget, once the snapshot is in.
    const heldForBudget = event.kind === "request" && event.request.phase === "preview" && battle.ots.status === "idle";
    if (!heldForBudget) {
      const awaiting = battle.ots.status === "awaiting";
      this.#ots(battle, () => battle.ots.onEvent(event, now));
      // While the rejection is unconfirmed no choice is out: the error answers the rejection.
      if (event.kind === "error" && awaiting) return;
    }
    switch (event.kind) {
      case "line":
        return this.#line(battle, state, event);
      case "request":
        return this.#request(battle, state, event.request, event.resend, rest, now);
      case "request_closed":
        battle.current = null;
        battle.pending = undefined;
        battle.thinking = undefined;
        battle.watchdog.cancel();
        return;
      case "error":
        return this.#refusal(battle, event.error);
      case "sentchoice":
        // Read with the re-sent request it follows.
        return;
    }
  }

  #line(battle: Battle, state: RoomOnConnection, event: RoomEvent & { kind: "line" }): void {
    const { line } = event;
    const timer = timerOn(event);
    if (timer !== null) this.#send(timer);
    if (line.startsWith(TIMER_ON)) battle.timer = true;
    if (line.startsWith(TIMER_OFF)) battle.timer = false;
    const time = TIME_LEFT.exec(line);
    if (time !== null && battle.pending !== undefined) {
      const snapshot: TimerSnapshot = {
        timer_source: "server",
        turn_seconds_left: Number(time[1]),
        bank_seconds_left: Number(time[2]),
        grace_seconds_left: Number(time[3] ?? 0),
      };
      const pending = battle.pending;
      battle.pending = undefined;
      this.#decide(battle, pending, this.#deadline(battle, state, pending, snapshot));
    }
    if (line.startsWith("|win|") || line === "|tie") this.#end(battle, state, line);
  }

  /** The budget of a new request from the server's snapshot (ADR-005 §3). */
  #deadline(battle: Battle, state: RoomOnConnection, pending: Pending, timer: TimerSnapshot): Deadline {
    const config = this.#options.budget ?? A2_BUDGET_CONFIG;
    if (pending.request.phase === "preview") return { timer, budget: previewBudget(timer, config), inherited: false };
    const remaining = estimateRemainingDecisions(this.#counts(battle, state, pending.request), config);
    const skipped = this.#options.search === undefined ? null : searchSkipReason(timer.bank_seconds_left * 1000, this.#options.search.a2_clock_floor_ms);
    return {
      timer,
      budget: battleBudget(timer, remaining, config),
      inherited: false,
      remaining_decisions_estimate: remaining,
      ...(skipped === null ? {} : { search_skipped: skipped }),
    };
  }

  /** `R̂`'s counts, from the bot's own request and the public `|teamsize|` and `|faint|` lines. */
  #counts(battle: Battle, state: RoomOnConnection, request: SequencedRequest) {
    const side = request.request.side as { pokemon: { condition: string; active?: boolean }[] };
    const alive = side.pokemon.filter((mon) => !mon.condition.endsWith(" fnt"));
    const channel = this.#build(battle, state.channel as A2Channel, state);
    const foe = request.player === "p1" ? "p2" : "p1";
    const teamsize = channel.lines.find((line) => line.startsWith(`|teamsize|${foe}|`));
    const faints = channel.lines.filter((line) => line.startsWith(`|faint|${foe}`)).length;
    // Without a usable `|teamsize|` the foe is taken to have brought as many as the bot did.
    const told = Number.parseInt(teamsize?.split("|")[3] ?? "", 10);
    const size = Number.isFinite(told) ? told : side.pokemon.length;
    return {
      own_alive: alive.length,
      own_bench: alive.filter((mon) => mon.active !== true).length,
      opp_alive: Math.max(0, size - faints),
    };
  }

  #request(
    battle: Battle,
    state: RoomOnConnection,
    received: SequencedRequest,
    resend: boolean,
    rest: RoomEvent[],
    now: number,
  ): void {
    const { rqid } = received;
    if (rqid === undefined) throw new SessionError(`${battle.room}: a request without an rqid is not from the server`);
    const rejoin = battle.rejoin;
    battle.rejoin = false;
    const seen = battle.seen.get(rqid) === received.request_hash;
    battle.seen.set(rqid, received.request_hash);
    const channel = this.#build(battle, state.channel as A2Channel, state);
    const channel_request_seq = channel.lines.filter((line) => line.startsWith("|request|")).length;
    const own: OwnChoice[] = [...battle.own].map(([request_seq, choice]) => ({ request_seq, choice }));
    const request = withWaitingSwitches(received, channel.lines, own);
    const sequenced = request as Pending["request"];
    const unknown = request.phase === "forceSwitch" && !turnChoiceKnown(channel.lines, own);
    const legal =
      request.phase === "wait"
        ? null
        : legalChoiceSet({ request, showdown_commit: this.#options.engine.commit, judge: null });
    battle.current = { request_seq: request.request_seq, rqid, legal, phase: request.phase, channel_request_seq, ...(unknown ? { own_turn_unknown: true as const } : {}) };
    const resent = resend || (rejoin && seen);
    if (!resent) this.#autoChoose(battle, request);
    if (resent) return this.#resent(battle, sequenced, legal, rest, channel, channel_request_seq);
    battle.refused = [];
    battle.pending = undefined;
    battle.thinking = undefined;
    if (legal === null) return;
    const pending: Pending = { request: sequenced, legal, channel, channel_request_seq, received_at: now };
    if (request.request.update === true) {
      const last = battle.last ?? { received_at: now, deadline: { timer: null, budget: ZERO_BUDGET, inherited: false } };
      const inherited = { ...pending, received_at: last.received_at };
      return this.#decide(battle, inherited, { ...last.deadline, inherited: true });
    }
    if (battle.timer && !rejoin) {
      battle.pending = pending;
      battle.watchdog.armSnapshotWait(rqid, now, this.#options.snapshotWaitMs ?? DEFAULT_SNAPSHOT_WAIT_MS);
      return;
    }
    // With the timer on, a request first seen on a rejoin has lost its snapshot to the old connection.
    const lost = rejoin && battle.timer;
    this.#decide(battle, pending, { timer: null, budget: ZERO_BUDGET, inherited: false, ...(lost ? { rejoin_without_snapshot: true as const } : {}) });
  }

  /** A request the bot has seen before, re-sent on a rejoin (ADR-005 §1). */
  #resent(
    battle: Battle,
    request: Pending["request"],
    legal: LegalChoiceSet | null,
    rest: RoomEvent[],
    channel: PlayerChannel,
    channel_request_seq: number,
  ): void {
    const { room } = battle;
    const { rqid, request_seq } = request;
    // The connection numbers its requests afresh: the open submission keeps up.
    if (battle.submission?.rqid === rqid) battle.submission.request_seq = request_seq;
    // The server sends the re-sent request and its `|sentchoice|` together (room-battle.ts `onConnect`).
    const held = rest.find((event) => event.kind === "sentchoice");
    if (held !== undefined) return this.#log({ event: "sentchoice", room, request_seq, choice: held.choice });
    const answered = battle.answered.get(rqid);
    if (answered !== undefined) {
      this.#submit(battle, request, answered);
      return this.#log({ event: "resent_choice", room, request_seq, choice: answered });
    }
    const { thinking } = battle;
    if (thinking?.pending.request.rqid === rqid) {
      // The policy goes on under the deadline it has, which no reconnect restarts.
      const { pending, deadline, held } = thinking;
      thinking.pending = { ...pending, request, legal: legal as LegalChoiceSet, channel, channel_request_seq };
      thinking.detached = false;
      battle.watchdog.armOverrun(rqid, pending.received_at, deadline.budget);
      return held?.();
    }
    const pending = battle.pending;
    if (pending?.request.rqid === rqid) {
      // Its snapshot went to the old connection: decide now, from the original receipt.
      battle.pending = undefined;
      const refreshed = { ...pending, request, legal: legal as LegalChoiceSet, channel, channel_request_seq };
      this.#decide(battle, refreshed, { timer: null, budget: ZERO_BUDGET, inherited: false, rejoin_without_snapshot: true });
    }
  }

  /** A newer request while the previous one is unanswered: the server chose for the bot (ADR-005 §3). */
  #autoChoose(battle: Battle, request: SequencedRequest): void {
    const detection = battle.watchdog.onRequest(request.rqid as number, request.request_seq, request.phase);
    if (detection === null) return;
    battle.autoChooses.push(detection);
    this.#log({ event: "server_auto_choose_detected", room: battle.room, detection });
  }

  /**
   * A deadline ran out: the fallback goes out at once. For `overrun` it carries the request's own snapshot and budget; for
   * `snapshot_missing` there are none, so the timer is null and the budget zero.
   */
  #watchdogFired(battle: Battle, fire: WatchdogFire): void {
    const { thinking } = battle;
    const pending = thinking?.pending ?? (battle.pending as Pending);
    battle.pending = undefined;
    battle.thinking = undefined;
    this.#log({
      event: "watchdog",
      room: battle.room,
      rqid: fire.rqid,
      request_seq: pending.request.request_seq,
      reason: fire.reason,
    });
    this.#decide(battle, pending, { ...(thinking?.deadline ?? { timer: null, budget: ZERO_BUDGET, inherited: false }), watchdog: fire.reason });
  }

  /** Answer a request: ask the policy if there is one and it has time, else send the actor rule's choice now. */
  #decide(battle: Battle, pending: Pending, deadline: Deadline): void {
    this.#declineSheets(battle, pending, deadline);
    const { policy } = this.#options;
    if (policy === undefined) return this.#commit(battle, pending, deadline, actorRule(pending.legal));
    if (deadline.watchdog === "overrun") return this.#fallBack(battle, pending, deadline, "late");
    if (deadline.watchdog !== undefined || deadline.budget.policy_budget_ms === 0) return this.#fallBack(battle, pending, deadline, "no_time");
    this.#think(battle, policy, pending, deadline);
  }

  #fallBack(battle: Battle, pending: Pending, deadline: Deadline, outcome: PolicyOutcome): void {
    this.#commit(battle, pending, deadline, actorRule(pending.legal), outcome);
  }

  /** Ask the policy, with the watchdog armed for the end of its budget. */
  #think(battle: Battle, policy: SessionPolicy, pending: Pending, deadline: Deadline): void {
    const { request, legal, channel, channel_request_seq, received_at } = pending;
    const thinking: Thinking = { pending, deadline, detached: false, held: undefined };
    battle.thinking = thinking;
    if (deadline.inherited) battle.watchdog.inherit(request.rqid);
    else battle.watchdog.armOverrun(request.rqid, received_at, deadline.budget);
    const due = received_at + deadline.budget.policy_budget_ms;
    const budget_ms = due - this.#clock();
    // An inherited deadline can be past already: the watchdog then fires at once, and there is nothing to ask.
    if (budget_ms <= 0) return;
    const last = channel.lines.findLastIndex((line) => line.startsWith("|request|"));
    const question: PolicyQuestion = {
      room: battle.room,
      request: { ...request, request_seq: channel_request_seq },
      channel: { ...channel, lines: channel.lines.slice(0, last + 1) } as PlayerChannel,
      own_choices: [...battle.own].map(([request_seq, choice]) => ({ request_seq, choice })),
      legal,
      team: battle.held.team,
      budget_ms,
    };
    /** Applies what the policy came to, unless the request is gone or its time is up (then the watchdog answers). */
    const settle = (apply: (pending: Pending) => void): void => {
      const step = (): void => {
        if (battle.thinking !== thinking) return;
        if (thinking.detached) {
          thinking.held = step;
          return;
        }
        if (this.#clock() >= due) return;
        battle.thinking = undefined;
        apply(thinking.pending);
      };
      this.#guard(step);
    };
    const refuse = (reason: "failed" | "not_a_candidate", detail: string): void =>
      settle((now) => {
        this.#log({ event: "policy_fallback", room: battle.room, rqid: now.request.rqid, request_seq: now.request.request_seq, reason, detail });
        this.#fallBack(battle, now, deadline, reason);
      });
    (async () => policy.decide(question))().then(
      ({ choice }) => {
        if (!legal.choices.includes(choice) && !legal.pending.includes(choice)) return refuse("not_a_candidate", choice);
        settle((now) => this.#commit(battle, now, deadline, choice, "answered"));
      },
      (error: unknown) => refuse("failed", error instanceof Error ? `${error.name}: ${error.message}` : String(error)),
    );
  }

  /** The first Team Preview request: decline the open team sheets, whoever chooses and however long that takes. */
  #declineSheets(battle: Battle, pending: Pending, deadline: Deadline): void {
    const { request, received_at } = pending;
    if (request.phase === "preview" && battle.ots.status === "idle") {
      // The decline's confirmation window. With the server's snapshot it is the preview
      // `policy_budget_ms` from the request's receipt. Without one (a rejoin that lost the
      // snapshot to the old connection, the watchdog's `snapshot_missing`, the timer off) the
      // budget is 0 and the request's receipt may be long past, which would make the
      // confirmation late before it was asked for. The decline is not the policy: it needs one
      // round trip to the local server, so it gets `declineWaitMs` from the moment it is sent
      // (the rejoin's receipt, the watchdog's fire). The turn timer is still running, so this
      // cannot outlast it by more than the wait; the same window as the watchdog's, which also
      // lets a missing snapshot cost one short, measured-from-now wait. Fail closed as ever:
      // the preview choice is held until the bot's own confirmation line, and without it
      // `tick` forfeits at the end of the window.
      const sent = this.#clock();
      const snapshotless = deadline.timer === null;
      const from = snapshotless ? sent : received_at;
      const window = snapshotless ? (this.#options.declineWaitMs ?? DEFAULT_DECLINE_WAIT_MS) : deadline.budget.policy_budget_ms;
      const budget: Budget = { submit_within_ms: window, policy_budget_ms: window };
      const event: RoomEvent = { kind: "request", room: battle.room, request, resend: false };
      this.#ots(battle, () => battle.ots.onEvent(event, from, budget));
      this.#watchOts(battle, from + window);
    }
  }

  /** Records the choice and sends it: the one place a request is answered. */
  #commit(battle: Battle, pending: Pending, deadline: Deadline, choice: string, outcome?: PolicyOutcome): void {
    const { request, legal, channel_request_seq, received_at } = pending;
    const { policy } = this.#options;
    battle.watchdog.settle(request.rqid);
    const decision: DecisionRecord = {
      request_seq: request.request_seq,
      channel_request_seq,
      rqid: request.rqid,
      request_hash: request.request_hash,
      phase: request.phase as DecisionRecord["phase"],
      legal,
      choice,
      timer: deadline.timer,
      budget: deadline.budget,
      inherited: deadline.inherited,
      ...(deadline.watchdog === undefined ? {} : { watchdog: deadline.watchdog }),
      ...(policy === undefined || outcome === undefined ? {} : { policy: { policy_id: policy.policy_id, outcome } }),
      ...(deadline.rejoin_without_snapshot === undefined ? {} : { rejoin_without_snapshot: true as const }),
      ...(deadline.remaining_decisions_estimate === undefined
        ? {}
        : { remaining_decisions_estimate: deadline.remaining_decisions_estimate }),
      ...(deadline.search_skipped === undefined ? {} : { search_skipped: deadline.search_skipped }),
      elapsed_ms: this.#clock() - received_at,
    };
    battle.answered.set(request.rqid, choice);
    battle.own.set(channel_request_seq, choice);
    battle.watchdog.onAnswered(request.rqid);
    battle.last = { received_at, deadline };
    battle.decisions.push(decision);
    this.#submit(battle, request, choice);
    this.#log({ event: "decision", room: battle.room, decision });
    if (deadline.rejoin_without_snapshot === true) {
      this.#log({ event: "incident", room: battle.room, kind: "rejoin_without_timer_snapshot", request_seq: request.request_seq });
    }
  }

  #submit(battle: Battle, request: Pending["request"], choice: string): void {
    battle.submission = { request_seq: request.request_seq, choice, rqid: request.rqid };
    this.#choose(battle, request.phase, choice, request.rqid);
  }

  #choose(battle: Battle, phase: SequencedRequest["phase"], choice: string, rqid: number): void {
    const line = `${battle.room}|/choose ${choice}|${rqid}`;
    if (phase === "preview") this.#ots(battle, () => battle.ots.submitPreview(line));
    else this.#send(line);
  }

  /** The decline's own deadline: no frame may come before it runs out. */
  #watchOts(battle: Battle, deadline: number): void {
    const delay = Math.max(0, deadline - this.#clock()) + 1;
    battle.otsTimer = setTimeout(() => this.#guard(() => this.#ots(battle, () => battle.ots.tick(this.#clock()))), delay);
  }

  /** Runs a decline step; a failed decline has forfeited, and the battle plays out to its end. */
  #ots(battle: Battle, step: () => void): void {
    try {
      step();
    } catch (error) {
      if (!(error instanceof OtsDeclineError) || !error.forfeitSent) throw error;
      if (battle.otsFailure !== null) return;
      battle.otsFailure = { reason: error.reason, detail: error.detail };
      this.#log({ event: "ots_failure", room: battle.room, reason: error.reason, detail: error.detail });
    }
  }

  #refusal(battle: Battle, error: string): void {
    const submission = battle.submission;
    if (submission === undefined) throw new SessionError(`${battle.room}: |error| with no choice sent: ${error}`);
    const mode = this.#options.mode ?? "harness";
    const current = battle.current;
    const refusal = classifyRefusal({ error, submission, current, mode, refused: battle.refused });
    this.#log({ event: "refusal", room: battle.room, refusal });
    if (refusal.kind === "own_switch_waiting") {
      battle.ownSwitchUnknown = true;
      this.#log({ event: "incident", room: battle.room, kind: "own_switch_unknown", request_seq: submission.request_seq });
    } else if (refusal.kind === "defect") battle.defect = true;
    else return;
    battle.refused.push(submission.choice);
    const next = refusal.next;
    if (next === undefined) return;
    // Both are only ever classified against an open request.
    const open = current as NonNullable<Battle["current"]>;
    const rqid = open.rqid as number;
    battle.submission = { request_seq: open.request_seq, choice: next.choice, rqid };
    battle.answered.set(rqid, next.choice);
    battle.own.set(open.channel_request_seq, next.choice);
    this.#choose(battle, open.phase, next.choice, rqid);
  }

  #end(battle: Battle, state: RoomOnConnection, line: string): void {
    const winner = line === "|tie" ? null : line.slice("|win|".length);
    const result = winner === null ? "tie" : toId(winner) === toId(this.#options.name) ? "win" : "loss";
    clearTimeout(battle.otsTimer);
    battle.watchdog.dispose();
    battle.thinking = undefined;
    // A rejoin of a room that ended while the bot was away replays the log with no request:
    // the channel of this connection is made from the replay, on the seat the bot had.
    if (state.channel === undefined && battle.player !== null) {
      state.channel = new A2Channel({ room: battle.room, player: battle.player, data_class: battle.held.data_class });
      for (const kept of state.frames) state.channel.receive(kept);
      state.frames = [];
    }
    // The battle counts as ended only once its channel is kept and the room left: if either
    // throws, the fatal path still sees it unfinished and hands its record over.
    this.#keepChannel(battle, state);
    this.#send(`${battle.room}|/leave`);
    battle.winner = winner;
    battle.result = result;
    this.#log({ event: "battle_ended", room: battle.room, result, winner });
    this.#options.onBattle?.(this.#record(battle), battle.held.team);
    this.#ended += 1;
    if (this.#ended >= this.#battlesWanted) this.#stop();
  }
}
