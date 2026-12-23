// The pinned mechanics probe as a line service for the native loop (ADR-032 step L4b-2b-ii, #1588). The native `damage-aware@v3` seat
// answers a probe query with the admitted native probe when the ledger admits it and the layer models it; every other query goes to this
// service, which is the pinned TypeScript probe and nothing else: one line of JSON in (the `MechanicsQuery.query` object), one line of
// JSON out (the answer as the native side reads it, `wire.rs` `probe_result`).
//
// The reply is `{kind: "computed", answer}` (only what the scorer reads: the maximum hit points of a `stats` answer, the rolls, the crit
// chance and the current hit points of a `damage` answer, the tie groups of a `speed_order` answer), `{kind: "unsupported"}`, or what the
// probe raised instead of answering: `{kind: "limit"}` (a speed order it cannot queue: the action needs more than a move and a Mega
// Evolution, or its priority is not a whole number) and `{kind: "refused", status}` (a declared state the engine does not take; `status`
// is true when it is the declared status). The games recorder (`test/support/damage-aware-games.ts`) uses the same mapping, so the
// recorded answers are exactly what this service says.
//
// The native feature rows read more of an answer than the scorer: why a query is unsupported, the counts of a knock out, and which limit
// a speed order met. With `replies: "whole"` the service gives the probe's result as it is, and names the limit.
import type { MechanicsContext } from "./mechanics-probe.ts";
import { probeMechanics } from "./mechanics-probe.ts";
import { MechanicsProbeError } from "./mechanics-error.ts";
import { readMechanicsQuery, type ParsedMechanicsQuery } from "./mechanics-query.ts";
import { jcs, type Json } from "./canonical-json.ts";

/** The words of the probe's two speed-order limits and of its declared-status refusal (`damage-aware-view.ts`). */
const UNQUEUEABLE = "the action needs more than a move and a Mega Evolution";
const FRACTIONAL = "the action's priority is not a whole number";
const STATUS_REFUSED = "the engine does not take that status";

/** A probe's answer as the native side reads it (`wire.rs`). */
export type Reply = { kind: "computed"; answer: unknown } | { kind: "unsupported"; reason?: string } | { kind: "limit"; limit?: "unqueueable" | "fractional_priority" } | { kind: "refused"; status: boolean };

/** The part of a probe result the native scorer reads. */
export function slimReply(result: { kind: string; answer?: { kind: string } & Record<string, unknown> }): Reply {
  if (result.kind === "unsupported") return { kind: "unsupported" };
  const answer = result.answer as Record<string, unknown>;
  if (answer.kind === "stats") return { kind: "computed", answer: { kind: "stats", stats: { hp: (answer.stats as { hp: number }).hp } } };
  if (answer.kind === "damage") return { kind: "computed", answer: { kind: "damage", no_crit: answer.no_crit, crit: answer.crit, crit_chance: answer.crit_chance, hp_current: answer.hp_current } };
  if (answer.kind === "speed_order") return { kind: "computed", answer: { kind: "speed_order", groups: answer.groups } };
  throw new Error(`a probe answer of a kind the native side does not read: ${String(answer.kind)}`);
}

/** What a probe refusal is to the native side: a limit (a speed order only) or a refusal of the declared state. */
export function failureReply(query: ParsedMechanicsQuery["query"], error: MechanicsProbeError): Reply {
  const limit = query.kind === "speed_order" && (error.message.startsWith(UNQUEUEABLE) || error.message.startsWith(FRACTIONAL));
  return limit ? { kind: "limit" } : { kind: "refused", status: error.message.startsWith(STATUS_REFUSED) };
}

/** The probe's reply to one parsed query (a refusal of the probe is a reply; any other error is a defect and propagates). */
export function replyTo(context: MechanicsContext, query: ParsedMechanicsQuery): Reply {
  try {
    return slimReply(probeMechanics(context, query).result as never);
  } catch (error) {
    if (!(error instanceof MechanicsProbeError)) throw error;
    return failureReply(query.query, error);
  }
}

/** The probe's reply with everything the native feature rows read: the whole answer, the reason of an unsupported query, the limit's name. */
export function wholeReplyTo(context: MechanicsContext, query: ParsedMechanicsQuery): Reply {
  try {
    const result = probeMechanics(context, query).result as { kind: string; answer?: unknown; reason?: string };
    if (result.kind === "computed") return { kind: "computed", answer: result.answer };
    if (result.kind === "unsupported") return { kind: "unsupported", reason: result.reason as string };
    throw new Error(`a probe result of a kind the native side does not read: ${result.kind}`);
  } catch (error) {
    if (!(error instanceof MechanicsProbeError)) throw error;
    const reply = failureReply(query.query, error);
    return reply.kind === "limit" ? { kind: "limit", limit: error.message.startsWith(FRACTIONAL) ? "fractional_priority" : "unqueueable" } : reply;
  }
}

export interface ProbeServiceOptions {
  context: MechanicsContext;
  format_id: string;
  data_class: ParsedMechanicsQuery["data_class"];
  /** `scorer` (the default): what the `damage-aware` scorer reads. `whole`: what the feature rows read. */
  replies?: "scorer" | "whole";
}

/** One line in (the query object's JSON), one line out (the reply's canonical JSON). */
export function serveLine(options: ProbeServiceOptions, line: string): string {
  const query = readMechanicsQuery({ schema_version: 1, data_class: options.data_class, format_id: options.format_id, query: JSON.parse(line) as unknown });
  return jcs((options.replies === "whole" ? wholeReplyTo : replyTo)(options.context, query) as unknown as Json);
}
