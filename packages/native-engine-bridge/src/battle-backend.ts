// The vendored Ninjask fork's battles as a battle-step backend of the differential harness (ADR-031 N2; level 2, `BattleBackend`
// of `@areneon/differential/battle`). The battles run in a child process (`python/battle_server.py`, the `ninjask` Python
// module, one `Batch`) behind length-prefixed JSON frames, so a panic or a hang of the engine ends the child, never the game
// process; the harness is synchronous, so the channel is `NativeProbeProcess`'s (two named pipes polled without blocking).
//
// The adapter holds no game rule. Teams are validated by the pinned `TeamValidator` and packed by the pinned engine's own
// `Teams.pack` before they are sent; what comes back is the engine's own channels, draws and candidate verdicts, which this
// module only reads: request identities are recomputed here from the `|request|` lines (`decodeRequest`), and the engine's
// candidate list and its verdict on each become the step's mask, so the comparison with the pinned engine's mask is real.
// `mode` `natural` lets the native engine draw by itself from the battle's Showdown seed (Showdown's own generator, call for call);
// `forced` answers the draws the trace gives (ADR-031 section 2: every fresh battle is compared both ways). A `forcetie` command,
// which the engine has no equivalent of, is the server's: it ends the battle as Showdown's does (the tie lines are the pinned
// engine's, listed in `FORCED_TIE_LINES`).
//
// Training games only (ADR-031 section 1): no evaluation, progress, search, sealed or A2 path imports this module (a source scan
// in `test/isolation.test.ts`).
import type { Settled } from "@areneon/differential";
import type { BattleBackend, BattleStarted, BattleStartInput, BattleStepInput, BattleStepOutput, MaskEntry, Seat, StepRequest } from "@areneon/differential/battle";
import { SEATS } from "@areneon/differential/battle";
import { decodeRequest, type Engine, type NativeProbeCommand, NativeProbeError, NativeProbeProcess, resolveFormat, type RulesSnapshot, validateTeam } from "@areneon/showdown-bridge";
import { type Judge, type Mode, NativeBattleError, readItems, type WireItem, type WireOutput, type WireStart, type WireStep } from "./battle-wire.ts";

/** Bumped when the adapter reads or sends anything differently (the admission ledger names it with the fork's commit). */
export const NATIVE_BATTLE_FORMAT = 1;

const COMMIT = /^[0-9a-f]{40}$/;
const REQUEST = "|request|";

/**
 * The judge a TRAINING game's backend is built with. Pending candidates (those whose legality depends on hidden state) must carry the
 * engine's real verdict, because the shadow check compares masks with Showdown's; an unjudged one would read as legal where Showdown
 * refuses it (`pending_illegal`). Non-pending candidates are the engine's own list and need no copy-and-choose.
 */
export const PLAY_JUDGE: Judge = "pending";

export interface NativeBattleOptions {
  /** The interpreter (`bin`), the server script (`prefix`) and the format export (`dex`). */
  command: NativeProbeCommand;
  /** The fork's commit the module was built from (40 hex): the backend identity the admission ledger and its fresh seed name. */
  backend_commit: string;
  /** `natural` (default): the engine draws by itself; `forced`: it answers the draws the trace gives. */
  mode?: Mode;
  /**
   * `all` (default): every candidate is judged on a copy of the battle; `pending`: only the pending ones (faster, weaker); `none`: no
   * judging at all, every candidate is listed with an unknown verdict reported as legal / pending_legal (a game that is played, not compared).
   */
  judge?: Judge;
  snapshot?: RulesSnapshot;
  id?: string;
  timeout_ms?: number;
  start_ms?: number;
  /** Test seam: the channel to the server (default: a `NativeProbeProcess` of `command`). */
  open?: () => ServerChannel;
}

/** One frame out, one frame in; the process's channel and a test's in-process stand-in have this shape. */
export interface ServerChannel {
  request(payload: Uint8Array): Buffer;
  close(): void;
  /** Resolves when the server has exited and been reaped (a stand-in may omit it). */
  exited?(): Promise<void>;
}

export interface NativeBattleCounts {
  started: number;
  steps: number;
  /** Frames sent to the server and milliseconds spent waiting for it. */
  frames: number;
  server_ms: number;
}

export interface NativeBattleBackend extends BattleBackend {
  /** What the backend was built to judge: only `all` may feed an admission (the `none` judge is for played games). */
  readonly judge: Judge;
  readonly counts: NativeBattleCounts;
  close(): void;
  /** `close()`, then wait for the server process to be gone and reaped (a process-tree CPU measurement needs it). */
  closeAndWait(): Promise<void>;
}

interface Live {
  seqs: Record<Seat, number>;
}

/** The step's requests of one seat from its new channel lines and the engine's answer about its current request. */
function requestsOf(seat: Seat, lines: readonly string[], out: WireOutput, live: Live): StepRequest[] {
  const bodies = lines.filter((l) => l.startsWith(REQUEST)).map((l) => l.slice(REQUEST.length));
  const decoded = bodies.map((body) => decodeRequest(body));
  const open = decoded.filter((d) => d.phase !== "wait");
  if (!out.ended && open.length > 1) throw new NativeBattleError("a step holds more than one request that needs a choice");
  return decoded.map((request): StepRequest => {
    live.seqs[seat] += 1;
    const head = { request_seq: live.seqs[seat], request_hash: request.request_hash };
    if (request.phase === "wait" || out.ended) return head;
    if (out.request_hash[seat] !== request.request_hash) throw new NativeBattleError("the engine's current request is not the one its channel carries");
    const candidates = out.candidates[seat];
    if (candidates === undefined || candidates === null) throw new NativeBattleError("the engine listed no candidates for a request that needs a choice");
    const mask: MaskEntry[] = candidates.map((c) => {
      if (!c.pending) {
        // A refused candidate that is not pending is a defect of the engine's enumerator, as the pinned engine's mask treats it.
        if (!c.legal) throw new NativeBattleError("the engine refused a candidate it listed as not pending");
        return { choice: c.choice, verdict: "legal" };
      }
      return { choice: c.choice, verdict: c.legal ? "pending_legal" : "pending_illegal" };
    });
    return { ...head, mask };
  });
}

function stepOutput(out: WireOutput, live: Live): BattleStepOutput {
  const channels = { p1: out.channels.p1, p2: out.channels.p2 };
  const requests = { p1: requestsOf("p1", channels.p1, out, live), p2: requestsOf("p2", channels.p2, out, live) };
  return { channels, requests, draws: out.draws, ended: out.ended, winner: out.ended ? out.winner : null, turns: out.turns };
}

/** The adapter over a running server; `close()` ends the child. */
export function nativeBattleBackend(engine: Engine, options: NativeBattleOptions): NativeBattleBackend {
  if (!COMMIT.test(options.backend_commit)) throw new NativeBattleError("backend_commit is 40 lower-case hex digits");
  const mode = options.mode ?? "natural";
  const judge = options.judge ?? "all";
  const lives = new Map<string, Live>();
  const counts: NativeBattleCounts = { started: 0, steps: 0, frames: 0, server_ms: 0 };
  let server: ServerChannel | null = null;
  let broken: string | null = null;

  const request = (body: unknown, items: number): WireItem[] => {
    if (broken !== null) throw new NativeBattleError(broken);
    try {
      server ??= options.open?.() ?? new NativeProbeProcess({ ...options.command, env: options.command.env ?? {} }, { timeout_ms: options.timeout_ms, start_ms: options.start_ms });
      const t0 = performance.now();
      const reply = server.request(Buffer.from(JSON.stringify(body)));
      counts.server_ms += performance.now() - t0;
      counts.frames += 1;
      return readItems(JSON.parse(reply.toString("utf8")), items);
    } catch (error) {
      if (error instanceof NativeProbeError || error instanceof NativeBattleError || error instanceof SyntaxError) {
        broken = error.message;
        server?.close();
        server = null;
      }
      throw error;
    }
  };

  /** Pack the teams the pinned validator took, as `showdownBattleBackend` plays them. */
  const packed = (input: BattleStartInput): { p1: string; p2: string } => {
    const resolved = resolveFormat(engine, input.format_id, options.snapshot);
    const teams = { p1: structuredClone(input.teams.p1), p2: structuredClone(input.teams.p2) };
    for (const seat of SEATS) if (!validateTeam(engine, resolved, teams[seat]).valid) throw new NativeBattleError(`the ${seat} team is refused by the validator`);
    return { p1: engine.sim.Teams.pack(teams.p1), p2: engine.sim.Teams.pack(teams.p2) };
  };

  const settle = (item: WireItem, convert: (output: WireOutput, handle: string | undefined) => unknown): Settled<never> => {
    if (!item.ok) return { ok: false, error: new NativeBattleError(`the server refused the call (${item.error}${item.refusal === undefined ? "" : `: ${item.refusal}`})`) } as Settled<never>;
    try {
      return { ok: true, result: convert(item.output, item.handle) } as Settled<never>;
    } catch (error) {
      return { ok: false, error } as Settled<never>;
    }
  };

  return {
    id: options.id ?? "native-battle",
    backend_format: NATIVE_BATTLE_FORMAT,
    backend_commit: options.backend_commit,
    counts,
    judge,
    start(batch: readonly BattleStartInput[]): Settled<BattleStarted>[] {
      const sent: (WireStart | null)[] = [];
      const refused = new Map<number, unknown>();
      batch.forEach((input, i) => {
        try {
          sent.push({ battle_id: input.battle_id, seed: input.seed, teams: packed(input), draws: input.draws, mode, judge });
        } catch (error) {
          refused.set(i, error);
          sent.push(null);
        }
      });
      const live = sent.flatMap((s, i) => (s === null ? [] : [i]));
      const items = live.length === 0 ? [] : request({ op: "start", items: live.map((i) => sent[i]) }, live.length);
      counts.started += live.length;
      const results: Settled<BattleStarted>[] = [];
      let at = 0;
      batch.forEach((_, i) => {
        if (refused.has(i)) {
          results.push({ ok: false, error: refused.get(i) });
          return;
        }
        results.push(
          settle(items[at++] as WireItem, (output, handle) => {
            if (handle === undefined) throw new NativeBattleError("the server gave a started battle no handle");
            const state: Live = { seqs: { p1: 0, p2: 0 } };
            const out = stepOutput(output, state);
            lives.set(handle, state);
            return { handle, output: out };
          }) as Settled<BattleStarted>,
        );
      });
      return results;
    },
    step(batch: readonly BattleStepInput[]): Settled<BattleStepOutput>[] {
      if (batch.length === 0) return [];
      const items = request({ op: "step", items: batch.map((b): WireStep => ({ handle: b.handle, actions: b.actions, draws: b.draws })) }, batch.length);
      counts.steps += batch.length;
      return batch.map((b, i) =>
        settle(items[i] as WireItem, (output) => {
          const state = lives.get(b.handle);
          if (state === undefined) throw new NativeBattleError("no battle has that handle");
          return stepOutput(output, state);
        }),
      ) as Settled<BattleStepOutput>[];
    },
    release(handles: readonly string[]): void {
      for (const handle of handles) lives.delete(handle);
      if (handles.length > 0 && server !== null && broken === null) request({ op: "release", handles }, 0);
    },
    close(): void {
      server?.close();
      server = null;
    },
    async closeAndWait(): Promise<void> {
      const closing = server;
      server = null;
      closing?.close();
      await closing?.exited?.();
    },
  };
}
