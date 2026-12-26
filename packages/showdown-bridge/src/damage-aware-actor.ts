// The damage-aware scripted baseline `damage-aware@<commit>` (ADR-018 sections 1 to 5), an A1 `Actor`.
//
// At each battle request it scores every candidate of the player's own legal choice set by the
// pinned engine's own damage and turn order, asked through the mechanics probe (ADR-016), and plays
// the best non-pending one. It sees only what the player may see: the player's own channel (read by
// the shared public-state reader), the player's own team from `ActorContext.team` and the request.
// The opponent is the public facts of that channel plus the reviewed assumption rules of the
// `DamageAwareConfig` (`buildAssumedSet`), never its real team. No stat, damage or speed number is
// computed here: they are the probe's, scored in integer ppm (`damage-aware-score.ts`).
//
// `damage-aware@v2` (ADR-025 section 6): the same scorer over sampled worlds. Its config record names a belief
// instead of field rules; at each scored request the actor asks the belief port (the opponent model, joined by
// the composition root) for N worlds of the opponent from the reader's opponent half, scores every candidate in
// each world exactly as v1 does and plays the candidate with the best sum (the mean's order). A damage threat is
// still only a revealed move. The worlds' stream is the player's own request, so v2 stays a pure function of the
// player's view. A belief refusal, or no world consistent with the public facts, plays the `actor-rule` candidate
// and is counted.
//
// Excluded by construction: the actor's parameters are the request and an `ActorContext`, whose type
// holds no opponent team, omniscient log, hidden verdict or seed (`runner.ts`); the probe takes only
// a query read from declared sets and state.

import { createInterpreter, createSetFacts, type SetFactsReader, type PublicFlag, type PublicInterpreter, type PublicMon, type PublicState, readerSha256, type WorldFacts, type WorldFactsData, WorldFactsReader } from "@areneon/public-state";
import { actorRule, NoCandidateError } from "./actor-rule.ts";
import { candidateFeatures2 } from "./candidate-features-2.ts";
import { candidateFeaturesOutcome, declarerOf } from "./candidate-features-outcome.ts";
import type { HistoryDeclarer } from "./candidate-history.ts";
import type { PlayerChannel } from "./observation.ts";
import type { SituationRows } from "./situation.ts";
import { type FeatureConfigs, type FeatureMemo, FeatureBuildError, type OutcomeSetup } from "./candidate-features.ts";
import { avoidFailingStalls, type PartSuccess, partSuccess, scaled } from "./damage-aware-success.ts";
import { parseJointChoice, type SlotPart } from "./damage-aware-choice.ts";
import { situationalScore, stallCharge, stallThreat } from "./damage-aware-situational.ts";
import { classifySlot } from "./situation.ts";
import { playerChannel } from "./player-channel.ts";
import { sheetRegimeOf } from "./team-sheet-binding.ts";
import { type AssumedSet, AssumedSetError, buildWorldAssumedSet, WorldMismatchError } from "./damage-aware-assumed-set.ts";
import type { AnyDamageAwareConfig } from "./damage-aware-config.ts";
import { BELIEF_DEFECTS, type BeliefWorldsPort, refusalCode, type WorldLike, worldsStream } from "./damage-aware-worlds.ts";
import type { DamageAwareTrace, TraceAsk, TraceDecision, TraceDelta, TraceFoes, TraceMove, TraceReply } from "./damage-aware-trace.ts";
import { type DamageAwareIdentity, damageAwareIdentity, damageAwareIdentityHash, damageAwarePolicyId } from "./damage-aware-identity.ts";
import { actsBefore, canKnockOut, type DamageAnswer, damageValue, discounted, PPM, type SpeedOrderAnswer } from "./damage-aware-score.ts";
import { array, DamageAwareError, damageView, type Fighter, type Foe, foesHit, isRandomFoe, object, type OwnSlot, type ProbeMemo, ProbeRefusal, ReaderGap, text } from "./damage-aware-view.ts";
import type { Engine, PokemonSet } from "./engine.ts";
import { resolveFormat } from "./formats.ts";
import { type MechanicsConfig } from "./mechanics-config.ts";
import { type MechanicsContext, type ProbeOutcome, probeMechanics } from "./mechanics-probe.ts";
import type { MechanicsResult } from "./mechanics-result.ts";
import { type ParsedMechanicsQuery } from "./mechanics-query.ts";
import { randomBelow, type RandomLegalState, randomLegal } from "./random-legal.ts";
import { loadRulesSnapshot } from "./rules-load.ts";
import type { RulesSnapshot } from "./rules.ts";
import { type Actor, type ActorContext, declareReadsLegal, type Player, type RequestRecord } from "./runner.ts";
import type { TeamVocabulary } from "./team-vocabulary.ts";

export { DamageAwareError };

/** What the baseline counts per game (ADR-018 section 4: a baseline drifting towards `actor-rule` must be visible). All integers. */
export interface DamageAwareCounts {
  /** Requests answered (Team Preview included). */
  decisions: number;
  /** Team Preview requests (the `actor-rule` candidate). */
  preview_decisions: number;
  /** Requests whose candidates were scored. */
  scored_decisions: number;
  /** Probe queries asked (a repeated query counts each time it is asked). */
  queries: number;
  /** Probe runs actually made (queries not answered from this game's memo). */
  probe_runs: number;
  /** Queries the probe answered `unsupported`: scored 0, never approximated. */
  unsupported_queries: number;
  /** Requests answered by the `actor-rule` candidate because the state reader flagged a line. */
  reader_fallbacks: number;
  /** Requests answered by the `actor-rule` candidate because no legal assumed opponent set could be built. */
  assumed_set_fallbacks: number;
  /** Requests where `epsilon_ppm` made the baseline play a random candidate. */
  epsilon_plays: number;
  /** Requests answered by the `actor-rule` candidate because the mechanics probe refused a query (a declared state the engine does not take). A high rate means the baseline plays like `actor-rule`. */
  probe_refusals: number;
}

/** What `damage-aware@v2` counts about its belief per game, beside the v1 counts. All integers. */
export interface BeliefCounts {
  /** The record's number of worlds per scored request. */
  worlds: number;
  /** Scored requests that asked the belief. */
  decisions: number;
  /** Worlds sampled (`worlds` per decision that was not refused). */
  worlds_sampled: number;
  /** Redraws of a world with a set the target format's validator refused, summed. */
  redraws: number;
  /** Worlds dropped because they contradict a public fact of a Pokemon on the field (another species, a revealed move missing, a status its ability blocks) or hold a set the validator refuses once the public facts are applied. */
  contradicted_worlds: number;
  /** Requests where every world was dropped: answered by the `actor-rule` candidate. */
  no_consistent_world: number;
  /** Requests answered by the `actor-rule` candidate because the belief refused, by the model's code (reader_flagged, disguise_assignments_exceeded, legality_redraws_exhausted, ...). */
  refusals: Record<string, number>;
}

export interface DamageAwareReport {
  policy_id: string;
  identity: DamageAwareIdentity;
  /** SHA-256 of the identity's JCS bytes: games with another hash are another baseline. */
  identity_hash: string;
  counts: DamageAwareCounts;
  /** Present for `damage-aware@v2` only; v1's report has no such key. */
  belief?: BeliefCounts;
  /** Present for `damage-aware@v4` and `@v5` (not a stored count): what its situational part could not score. */
  situational?: SituationalCounts;
  /** Present for `damage-aware@v5` only (not a stored count): what its success scaling read. */
  success?: SuccessCounts;
}

/**
 * The counts a report hands to the closed records (`BaselineCounts`): the view's `causes` table (`probe-outcome/1` runs that ended in a
 * refusal or `history_unknown`, by cause, #1353) is a diagnostic of the feature builder like `success`, not a stored count, so it stays out (#1379).
 */
function storedCounts(counts: DamageAwareCounts): DamageAwareCounts {
  const copy: DamageAwareCounts & { causes?: unknown } = { ...counts };
  delete copy.causes;
  return copy;
}

/** What `damage-aware@v5` reports beside the nine counts. Integers. */
export interface SuccessCounts {
  /** Move parts scaled by a computed success chance. */
  parts_scaled: number;
  /** Move parts with no reading (no outcome row, or an `unsupported` one): counted as certain. */
  parts_unread: number;
  /** Stalling parts of Threatened slots whose chosen branch had no computed outcome (the history was unknown or the row unsupported): their situational value is 0, as v4's was with no facts. */
  stall_unread: number;
  /** `damage-aware@v6` only: stalling parts of Threatened slots charged a failure cost (distinct parts per request). */
  stall_charged?: number;
  /** `damage-aware@v7` only: requests where a failing-chance stall candidate was left out of a tie for the best score or of the all-zero fallback (not stored). */
  stall_tie_avoided?: number;
  /** Candidates left out of the choice because a part of them cannot work in any branch (while another candidate existed). */
  dead_candidates: number;
  /** Requests where the best total was shared and the higher summed success chance decided. */
  chance_ties: number;
}

/** What `damage-aware@v4` reports beside the nine counts. Integers. */
export interface SituationalCounts {
  /** Threatened slots with a stalling move offered whose Protect streak was unknown (the world facts were unavailable): the move was not scored. Always 0 for v5, which reads no streak. */
  protect_no_facts: number;
}

/** One candidate's score: the sum of its parts' values (v5: scaled by their success chances), the summed chance of its parts (PPM for a part that is not a move) and whether a part of it cannot work in any branch. */
interface Scored {
  total: number;
  chance: number;
  dead: boolean;
  /** v7: a part is a stalling move whose computed success chance is below certain. */
  failing: boolean;
  pending: boolean;
}

type SituationalWeights = { switch_value_ppm: number; protect_value_ppm: number };

export type DamageAwareActor = Actor & { report(): DamageAwareReport };

export interface DamageAwareOptions {
  engine: Engine;
  vocabulary: TeamVocabulary;
  /** The v1 record (field rules) or the v2 record (a belief, which needs `worlds`). */
  config: AnyDamageAwareConfig;
  mechanics: MechanicsConfig;
  /** The belief port a v2 config needs (and a v1 config refuses): it must be the one the record names by hash, for the record's format. */
  worlds?: BeliefWorldsPort;
  /** The rules snapshot; read from `rules/` once when absent. */
  snapshot?: RulesSnapshot;
  /** The class the probe queries carry (they are never stored). */
  data_class: "synthetic" | "private";
  /** The `<commit>` of the policy id `damage-aware@<commit>`; `v1` for a v1 record and `v2` for a v2 record when absent. */
  commit?: string;
  /** The seed of the Mulberry32 stream `epsilon_ppm` draws from (uint32, the seat's baseline stream). Required when `epsilon_ppm` is above 0; never drawn from otherwise. */
  seed?: RandomLegalState;
  /** Test seams: the probe (default `probeMechanics`) and the random draws (default the `random-legal` stream's). */
  probe?: (context: MechanicsContext, query: ParsedMechanicsQuery) => ProbeOutcome;
  random?: { below: typeof randomBelow; legal: typeof randomLegal };
  /** The world facts' engine data (the stall moves); required by a record with `situational` weights (v4, v5) and refused for any other. v5 reads only the stall list: the engine's chance replaces the Protect streak. */
  facts_data?: WorldFactsData;
  /** The `probe-outcome/1` record (and, optionally, the history facts' engine data); required by a record with `success_scaling` (v5) and refused for any other. Its `mechanics` must list `move_outcome` (`withMoveOutcome`). */
  outcome?: OutcomeSetup;
  /** Test seam (v1 only): the assumed opponent set of a public Pokemon (default `buildAssumedSet`). */
  assume?: (mon: PublicMon) => AssumedSet;
  /** A recording seam for the native port's regression set (ADR-032 L4b); absent in every real run, it changes nothing. */
  trace?: DamageAwareTrace;
}

/** A v2 request is answered by the `actor-rule` candidate; the cause is already in the belief counts. Never leaves the actor. */
class BeliefFallback extends Error {
  override name = "BeliefFallback";
}

const PLAYERS: readonly Player[] = ["p1", "p2"];

/**
 * A damage-aware `Actor` for one seat of one game: create a new one per game (it keeps the reader's
 * state and this game's memo and counts). `ActorContext.team` is required: a request alone does not
 * carry whole sets.
 */
export function damageAwareActor(options: DamageAwareOptions): DamageAwareActor {
  const { engine, vocabulary, config, mechanics, data_class } = options;
  const worlds = options.worlds;
  // A v1 record carries field rules; a v2 record names a belief, and the port must be that belief, for that format.
  const v1 = config.schema_version === 1 ? config : null;
  const v2 = config.schema_version === 2 ? config : null;
  if (v2 !== null) {
    if (worlds === undefined) throw new DamageAwareError("a v2 config names a belief: the actor needs the belief port");
    if (options.assume !== undefined) throw new DamageAwareError("a v2 actor takes its assumed sets from the belief, not from an assume seam");
    if (worlds.prior_format_id !== v2.format_id) throw new DamageAwareError("the usage prior is for another format than the record's: it is never used silently");
    if (worlds.prior_hash !== v2.assumed_set.prior_hash) throw new DamageAwareError("the belief port holds another usage prior than the record names");
    if (worlds.belief_config_hash !== v2.assumed_set.belief_config_hash) throw new DamageAwareError("the belief port holds another belief config than the record names");
  } else if (worlds !== undefined) throw new DamageAwareError("a v1 config names no belief: it takes no belief port");
  const probe = options.probe ?? probeMechanics;
  const random = options.random ?? { below: randomBelow, legal: randomLegal };
  const epsilon = config.epsilon_ppm;
  if (epsilon > 0 && options.seed === undefined) throw new DamageAwareError("epsilon_ppm above 0 needs the seat's baseline seed");
  let stream: RandomLegalState = options.seed ?? 0;
  const snapshot = options.snapshot ?? loadRulesSnapshot(engine.commit);
  const manifest = resolveFormat(engine, config.format_id, snapshot).manifest;
  // A policy id that names a record version (`v1`, `v2-x`) must be the version of the record the actor plays: a v1 record never plays as damage-aware@v2.
  // A v1-shaped record that selects the engine's target convention (`target_convention: "engine"`) is `damage-aware@v3` (#1180); one without it is `v1`.
  // A record with `situational` weights is `damage-aware@v4` (#1329); it must also select the engine convention (the reader says so).
  const situational = v1?.situational ?? null;
  if (situational !== null && v1?.target_convention !== "engine") throw new DamageAwareError("a record with situational weights selects the engine's target convention");
  if (situational !== null && options.facts_data === undefined) throw new DamageAwareError("a record with situational weights needs the world facts' engine data (the stall moves)");
  if (situational === null && options.facts_data !== undefined) throw new DamageAwareError("only a record with situational weights takes the world facts' engine data");
  const scaling = v1?.success_scaling !== undefined;
  if (scaling && situational === null) throw new DamageAwareError("a record with success scaling carries the situational weights");
  if (scaling && options.outcome === undefined) throw new DamageAwareError("a record with success scaling needs the probe-outcome record");
  if (!scaling && options.outcome !== undefined) throw new DamageAwareError("only a record with success scaling takes the probe-outcome record");
  if (scaling && !mechanics.scope.query_kinds.some((entry) => entry.kind === "move_outcome")) throw new DamageAwareError("a record with success scaling needs a mechanics config that lists move_outcome in scope");
  const charging = v1?.stall_failure_cost !== undefined;
  if (charging && !scaling) throw new DamageAwareError("a record with a stall failure cost carries success scaling");
  const avoiding = v1?.stall_tie_break !== undefined;
  if (avoiding && !charging) throw new DamageAwareError("a record with a stall tie break carries a stall failure cost");
  const recordVersion = avoiding ? "7" : charging ? "6" : scaling ? "5" : situational !== null ? "4" : v1?.target_convention === "engine" ? "3" : String(config.schema_version);
  const commit = options.commit ?? `v${recordVersion}`;
  const named = /^v(\d+)(?:-|$)/.exec(commit);
  if (named !== null ? named[1] !== recordVersion : v2 !== null) throw new DamageAwareError("the policy id names another record version than the record the actor plays");
  const policy_id = damageAwarePolicyId(commit);
  const identity = damageAwareIdentity({ config, mechanics, manifest, reader_sha256: readerSha256(), ...(worlds === undefined ? {} : { belief_identity_hash: worlds.identity_hash }), ...(options.outcome === undefined ? {} : { outcome_config: options.outcome.config }) });
  const identity_hash = damageAwareIdentityHash(identity);
  const counts: DamageAwareCounts = {
    decisions: 0, preview_decisions: 0, scored_decisions: 0, queries: 0, probe_runs: 0,
    unsupported_queries: 0, reader_fallbacks: 0, assumed_set_fallbacks: 0, epsilon_plays: 0, probe_refusals: 0,
  };
  const belief: BeliefCounts | null = v2 === null ? null : { worlds: v2.assumed_set.worlds, decisions: 0, worlds_sampled: 0, redraws: 0, contradicted_worlds: 0, no_consistent_world: 0, refusals: {} };
  // This game's reader, fed each request's new lines only.
  let reader: PublicInterpreter | null = null;
  // What the same lines say of the opponent's sets, for the belief.
  let sets: SetFactsReader | null = null;
  let seat: Player | null = null;
  let fed = 0;
  // Every line this game's reader flagged, in channel order (the belief refuses while any is on record).
  const flagList: PublicFlag[] = [];
  // Probe results by query hash: a pure function of the query on a pin and config, so a memo changes no answer.
  // v4 only: this game's world facts (the Protect streak) and the feature memo its `probe-damage/2` reading shares across decisions.
  const stall = new Set(options.facts_data?.stall_moves ?? []);
  let factsReader: WorldFactsReader | null = null;
  let factsFed = 0;
  // The world facts before the request being answered (feed all but its own line, read, then feed it); null when the facts reader refused.
  let facts: WorldFacts | null = null;
  const situationalCounts: SituationalCounts = { protect_no_facts: 0 };
  const successCounts: SuccessCounts = { parts_scaled: 0, parts_unread: 0, dead_candidates: 0, chance_ties: 0, stall_unread: 0, ...(v1?.stall_failure_cost === undefined ? {} : { stall_charged: 0 }), ...(v1?.stall_tie_break === undefined ? {} : { stall_tie_avoided: 0 }) };
  // v5 only: the history the player's own channel declares in every damage and speed-order query of the request being answered.
  let currentHistory: HistoryDeclarer | null = null;
  // The feature reading shares the actor's probe memo and counts (a memo keyed by query hash changes no answer), so a query is asked once.
  const probeMemo: ProbeMemo = new Map();
  const featureMemo: FeatureMemo = { results: probeMemo, counts };
  // The decision being traced (only when `options.trace` is set).
  let current: { asks: TraceAsk[]; active: TraceMove[][] | null; foes: TraceFoes | null } | null = null;
  const view = damageView({ engine, vocabulary, config, v1, mechanics, snapshot, data_class, probe, counts, memo: probeMemo, engine_targets: v1?.target_convention === "engine", ...(scaling ? { history: (sides: Parameters<HistoryDeclarer>[0]) => {
        if (currentHistory === null) throw new DamageAwareError("a success-scaled query was asked before the request's history was declared");
        return currentHistory(sides);
      } } : {}), ...(options.assume === undefined ? {} : { assume: options.assume }) });
  const { dex, query, combatant, field, ownSlots, assumedFor, statusBlocked, foesOf } = view;

  /** `view.damageOf`, recording the probe's whole answer when the actor is traced. */
  const damageOf = (key: string, attacker: Fighter, defender: Fighter, move: string, state: PublicState, attackerIsOwn: boolean): DamageAnswer | null => {
    if (current === null) return view.damageOf(attacker, defender, move, state, attackerIsOwn);
    const before = counts.probe_runs;
    let result: MechanicsResult | null;
    try {
      result = view.damageResult(attacker, defender, move, state, attackerIsOwn);
    } catch (error) {
      if (error instanceof ProbeRefusal) current.asks.push({ key, reply: { k: "refused" }, ran: counts.probe_runs > before });
      throw error;
    }
    const answer = result?.kind === "computed" && result.answer.kind === "damage" ? result.answer : null;
    const reply: TraceReply = answer !== null ? { k: "computed", answer } : result?.kind === "unsupported" ? { k: "unsupported" } : { k: "limit" };
    current.asks.push({ key, reply, ran: counts.probe_runs > before });
    return answer;
  };

  /**
   * The score of every legal choice of one request, in the legal set's order, against the foes `foesNow`
   * gives (built on first use). Throws `AssumedSetError` for the caller's fallback.
   */
  function scoreChoices(request: RequestRecord, state: PublicState, own: readonly OwnSlot[], foesNow: () => Foe[], extra?: (slot: number, part: SlotPart) => number, success?: (slot: number, part: Extract<SlotPart, { kind: "move" }>) => PartSuccess, failure?: (slot: number, part: Extract<SlotPart, { kind: "move" }>, read: PartSuccess) => number, failing?: (slot: number, part: Extract<SlotPart, { kind: "move" }>, read: PartSuccess) => boolean): Scored[] {
    const body = object(request.request, "request");
    const active = array(body.active, "active");
    if (current !== null) {
      current.active = active.map((entry) =>
        array(object(entry, "an active entry").moves, "moves").map((move): TraceMove => {
          const slotMove = object(move, "a move of the request");
          const data = dex.moves.get(text(slotMove.id, "a move id"));
          return { id: text(slotMove.id, "a move id"), target: typeof slotMove.target === "string" ? slotMove.target : null, damaging: data.exists && data.category !== "Status" };
        }),
      );
    }
    const scores = new Map<string, number>();
    const threats = new Map<string, string | null>();

    // The first revealed move of foe `loc` that can knock out own slot `slot`, or null.
    const threatOf = (slot: number, foe: Foe): string | null => {
      const key = `${slot}/${foe.loc}`;
      const known = threats.get(key);
      if (known !== undefined) return known;
      const mine = (own[slot] as OwnSlot).fighter;
      let found: string | null = null;
      for (const move of foe.assumed.revealed_moves) {
        if (found !== null || dex.moves.get(move).category === "Status") continue;
        const answer = damageOf(`d:f${foe.loc}>o${slot}:${move}`, foe.fighter, mine, move, state, false);
        if (answer !== null && canKnockOut(answer)) found = move;
      }
      threats.set(key, found);
      return found;
    };

    const against = (slot: number, move: string, mega: boolean, foe: Foe): number => {
      const mine = own[slot] as OwnSlot;
      const answer = damageOf(`d:o${slot}:${mega ? 1 : 0}>f${foe.loc}:${move}`, { ...mine.fighter, mega: mine.fighter.mega || mega }, foe.fighter, move, state, true);
      if (answer === null) return 0;
      const value = damageValue(answer, config.scoring);
      const threat = value === 0 ? null : threatOf(slot, foe);
      if (threat === null) return value;
      // The foe can knock the actor out with a revealed move: discount the action if the foe acts first.
      const before = counts.probe_runs;
      const orderKey = `s:o${slot}:${mega ? 1 : 0}:${move}|f${foe.loc}:${threat}`;
      let order: MechanicsResult | null;
      try {
        order = query({
          kind: "speed_order",
          sides: [[combatant(mine.fighter)], [combatant(foe.fighter)]],
          actions: [
            { side: 0, position: 0, move, mega },
            { side: 1, position: 0, move: threat, mega: false },
          ],
          state: field(state, true),
        });
      } catch (error) {
        if (error instanceof ProbeRefusal) current?.asks.push({ key: orderKey, reply: { k: "refused" }, ran: counts.probe_runs > before });
        throw error;
      }
      current?.asks.push({ key: orderKey, reply: order === null ? { k: "limit" } : order.kind === "computed" ? { k: "computed", answer: order.answer } : { k: "unsupported" }, ran: counts.probe_runs > before });
      if (order?.kind !== "computed" || order.answer.kind !== "speed_order") return value;
      return actsBefore(order.answer as SpeedOrderAnswer, 1, 0) ? discounted(value, config.scoring.turn_order_discount_ppm) : value;
    };

    const moveScore = (slot: number, part: Extract<SlotPart, { kind: "move" }>): number => {
      const key = `${slot}/${part.index}/${part.target}/${part.mega}`;
      const known = scores.get(key);
      if (known !== undefined) return known;
      const moves = array(object(active[slot], "an active entry").moves, "moves");
      const slotMove = object(moves[part.index - 1], "a move of the request");
      const id = text(slotMove.id, "a move id");
      const data = dex.moves.get(id);
      let value = 0;
      if (data.exists && data.category !== "Status") {
        // A locked move (Recharge, the second turn of Dig) is sent with no target type: it is one fixed part of every candidate, so it scores 0.
        const type = typeof slotMove.target === "string" ? slotMove.target : undefined;
        const targets = foesHit(type, part.target, foesNow);
        // A spread move is the sum of its single-target values (v1); a random target is the mean over the foes.
        const sum = targets.reduce((total, foe) => total + against(slot, id, part.mega, foe), 0);
        value = isRandomFoe(type) && targets.length > 0 ? Math.floor(sum / targets.length) : sum;
      }
      scores.set(key, value);
      return value;
    };

    return (request.legal as NonNullable<RequestRecord["legal"]>).choices.map((choice) => {
      const parts = parseJointChoice(choice);
      if (parts.length !== active.length) throw new DamageAwareError("a choice has a different number of parts than the request has active Pokemon");
      let total = 0;
      let chance = 0;
      let dead = false;
      let stalls = false;
      parts.forEach((part, slot) => {
        const value = (part.kind === "move" ? moveScore(slot, part) : 0) + (extra?.(slot, part) ?? 0);
        if (success === undefined || part.kind !== "move") {
          total += value;
          chance += PPM;
          return;
        }
        // v5: the part's value times the engine's chance that it works (the same chance breaks ties, a part that cannot work in any branch is dead).
        const read = success(slot, part);
        total += scaled(value, read.ppm) - (failure?.(slot, part, read) ?? 0);
        chance += read.ppm;
        dead ||= read.dead;
        stalls ||= failing?.(slot, part, read) ?? false;
      });
      return { total, chance, dead, failing: stalls, pending: (request.legal as NonNullable<RequestRecord["legal"]>).pending.includes(choice) };
    });
  }

  /** The first of the highest totals in the legal set's order wins (as `actor-rule` breaks every tie). */
  function best(request: RequestRecord, totals: readonly number[]): string {
    let pick = 0;
    totals.forEach((total, index) => {
      if (total > (totals[pick] as number)) pick = index;
    });
    return (request.legal as NonNullable<RequestRecord["legal"]>).choices[pick] as string;
  }

  /**
   * v5: the best total among the candidates that can work (a candidate with a part that cannot work in any branch is left out while
   * another candidate exists), the higher summed success chance deciding a shared best total, then the legal set's order.
   */
  function bestScored(request: RequestRecord, scored: readonly Scored[]): string {
    const choices = (request.legal as NonNullable<RequestRecord["legal"]>).choices;
    const living = scored.some((entry) => !entry.dead);
    const eligible = scored.map((entry, index) => ({ entry, index })).filter(({ entry }) => !living || !entry.dead);
    successCounts.dead_candidates += scored.length - eligible.length;
    const top = eligible.reduce((best, item) => (item.entry.total > best ? item.entry.total : best), -Infinity);
    const tied = eligible.filter((item) => item.entry.total === top);
    // v7: a failing-chance stall never wins a tie (or the all-zero fallback) while a tied candidate that is neither failing nor pending exists.
    const pool = avoiding ? avoidFailingStalls(tied, (item) => item.entry) : tied;
    if (pool.length < tied.length) (successCounts.stall_tie_avoided as number) += 1;
    const pick = pool.reduce((best, item) => (item.entry.chance > best.entry.chance ? item : best), pool[0] as (typeof pool)[number]);
    if (pick !== pool[0]) successCounts.chance_ties += 1;
    return choices[pick.index] as string;
  }

  /** v1: score one request's candidates on the record's assumed sets. Throws `AssumedSetError` for the caller's fallback. */
  function score(request: RequestRecord, state: PublicState, team: readonly Readonly<PokemonSet>[], context: ActorContext): string {
    let foes: Foe[] | null = null;
    const foesNow = (): Foe[] => {
      if (foes !== null) return foes;
      if (current === null) return (foes = foesOf(state, (mon) => assumedFor(mon, state)));
      // traced: what building the foes added to the counters, and why it failed if it did
      const before: TraceDelta = { queries: counts.queries, probe_runs: counts.probe_runs, unsupported_queries: counts.unsupported_queries };
      const delta = (): TraceDelta => ({ queries: counts.queries - before.queries, probe_runs: counts.probe_runs - before.probe_runs, unsupported_queries: counts.unsupported_queries - before.unsupported_queries });
      try {
        foes = foesOf(state, (mon) => assumedFor(mon, state));
      } catch (error) {
        const fail = error instanceof AssumedSetError ? "assumed_set" : error instanceof ProbeRefusal ? "probe_refusal" : error instanceof ReaderGap ? "reader_gap" : null;
        if (fail !== null) current.foes = { ok: false, fail, delta: delta() };
        throw error;
      }
      current.foes = { ok: true, delta: delta(), foes: foes.map((foe) => ({ loc: foe.loc, revealed: foe.assumed.revealed_moves.map((id) => ({ id, status: dex.moves.get(id).category === "Status" })) })) };
      return foes;
    };
    if (scaling) {
      const { extra, success, failure, failing } = successPart(request, team, context, state, foesNow, situational as SituationalWeights);
      return bestScored(request, scoreChoices(request, state, ownSlots(request.request, state, team), foesNow, extra, success, failure, failing));
    }
    const extra = situational === null ? undefined : situationalPart(request, team, context, situational);
    return best(request, scoreChoices(request, state, ownSlots(request.request, state, team), foesNow, extra).map((entry) => entry.total));
  }

  /**
   * v4: the situational value of each slot part (a switch out of a Threatened slot to a safe bench Pokemon, a stalling move by a
   * Threatened slot), read from the `probe-damage/2` arrays of this request: the same threats, speed relations and priorities,
   * on the same assumed opponent sets, that the situational diagnostic classifies by. A request the builder cannot read throws
   * the builder's refusal, which `decide` turns into the `actor-rule` candidate and a count.
   */
  function situationalPart(request: RequestRecord, team: readonly Readonly<PokemonSet>[], context: ActorContext, weights: { switch_value_ppm: number; protect_value_ppm: number }): (slot: number, part: SlotPart) => number {
    const legal = request.legal as NonNullable<RequestRecord["legal"]>;
    const channel = ownChannel(context);
    const features = candidateFeatures2(
      engine,
      { vocabulary, config: v1 as NonNullable<typeof v1>, mechanics, snapshot, data_class, probe, ...(options.assume === undefined ? {} : { assume: options.assume }) },
      channel,
      team,
      legal.choices.map((choice) => ({ choice, pending: legal.pending.includes(choice) })),
      featureMemo,
    );
    const active = array(object(request.request, "request").active, "active");
    const streaks = streaksNow(active.length);
    const moveId = (slot: number, index: number): string | null => {
      // a missing entry is "not a stalling move", as in the situational diagnostic
      const moves = (active[slot] as { moves?: unknown } | undefined)?.moves;
      const id = Array.isArray(moves) ? (moves[index - 1] as { id?: unknown } | undefined)?.id : undefined;
      return typeof id === "string" ? id : null;
    };
    const unknown = new Set<number>();
    return (slot, part) => {
      if (part.kind === "move" && streaks[slot] === null && !unknown.has(slot) && stall.has(moveId(slot, part.index) ?? "") && classifySlot(features, slot).situation === "threatened") {
        unknown.add(slot);
        situationalCounts.protect_no_facts += 1;
      }
      return situationalScore({ rows: features, streaks, stall, moveId, weights }, slot, part);
    };
  }

  /** The player's own channel as the observation reader takes it; a channel it refuses is the state reader's limit: the `actor-rule` candidate, counted as a reader fallback. */
  function ownChannel(context: ActorContext): PlayerChannel {
    try {
      return playerChannel({ schema_version: 1, data_class, player: context.player, lines: context.channel }, sheetRegimeOf(engine.commit, config.format_id));
    } catch {
      throw new FeatureBuildError("reader_flagged");
    }
  }

  /**
   * v5: the history of the player's own channel is declared in every damage and speed-order query of this request, the `probe-outcome/1`
   * arrays (threats, speeds, priorities, outcomes) are read for it, and the two hooks of `scoreChoices` come back: the situational value
   * of a part (no Protect streak rule: the engine's chance scales it) and the part's success chance, under the branch of the targeted foe's
   * first revealed damaging move (else the `switch` branch). Throws the builder's refusal like `situationalPart`.
   */
  function successPart(request: RequestRecord, team: readonly Readonly<PokemonSet>[], context: ActorContext, state: PublicState, foesNow: () => Foe[], weights: SituationalWeights): { extra: (slot: number, part: SlotPart) => number; success: (slot: number, part: Extract<SlotPart, { kind: "move" }>) => PartSuccess; failure?: (slot: number, part: Extract<SlotPart, { kind: "move" }>, read: PartSuccess) => number; failing?: (slot: number, part: Extract<SlotPart, { kind: "move" }>, read: PartSuccess) => boolean } {
    const setup = options.outcome as OutcomeSetup;
    const legal = request.legal as NonNullable<RequestRecord["legal"]>;
    const channel = ownChannel(context);
    const configs: FeatureConfigs = { vocabulary, config: v1 as NonNullable<typeof v1>, mechanics, snapshot, data_class, probe, outcome: setup, ...(options.assume === undefined ? {} : { assume: options.assume }) };
    currentHistory = declarerOf(engine, configs, setup, channel);
    const features = candidateFeaturesOutcome(engine, configs, channel, team, legal.choices.map((choice) => ({ choice, pending: legal.pending.includes(choice) })), featureMemo);
    // the widened reason of an `unsupported` row is never read by the situation (an unsupported row never threatens)
    const rows = features as unknown as SituationRows;
    const active = array(object(request.request, "request").active, "active");
    const moveId = (slot: number, index: number): string | null => {
      const moves = (active[slot] as { moves?: unknown } | undefined)?.moves;
      const id = Array.isArray(moves) ? (moves[index - 1] as { id?: unknown } | undefined)?.id : undefined;
      return typeof id === "string" ? id : null;
    };
    const known = new Map<string, PartSuccess>();
    const unreadStall = new Set<string>();
    const chargedStall = new Set<string>();
    const success = (slot: number, part: Extract<SlotPart, { kind: "move" }>): PartSuccess => {
      const key = `${slot}/${part.index}/${part.target}/${part.mega}`;
      let read = known.get(key);
      if (read === undefined) {
        const foes = foesNow();
        const aimed = part.target !== null && part.target > 0 ? foes.find((foe) => foe.loc === part.target) : [...foes].sort((a, b) => a.loc - b.loc)[0];
        const revealed = aimed?.assumed.revealed_moves.map((id) => view.dex.moves.get(id)).find((move) => move.exists && move.category !== "Status");
        read = partSuccess(features.outcomes, { slot, move: part.index, target: part.target, mega: part.mega }, revealed === undefined ? null : revealed.id);
        if (read.known) successCounts.parts_scaled += 1;
        else successCounts.parts_unread += 1;
        known.set(key, read);
      }
      return read;
    };
    return {
      // An unread outcome never raises a stalling part's value: with no computed row for the chosen branch (unknown history) the Protect value is 0, v4's fail-safe.
      extra: (slot, part) => {
        const value = situationalScore({ rows, streaks: null, stall, moveId, weights }, slot, part);
        if (value === 0 || part.kind !== "move" || success(slot, part).known) return value;
        const key = `${slot}/${part.index}`;
        if (!unreadStall.has(key)) {
          unreadStall.add(key);
          successCounts.stall_unread += 1;
        }
        return 0;
      },
      success,
      // v7: a stalling part (the engine's stall list) with a computed chance below certain makes its candidate a failing stall (E-22.8.1).
      ...(!avoiding ? {} : { failing: (slot: number, part: Extract<SlotPart, { kind: "move" }>, read: PartSuccess): boolean => read.known && read.ppm < PPM && stall.has(moveId(slot, part.index) ?? "") }),
      // v6: a stalling part of a Threatened slot with a computed chance also gives back the hit it avoids when it fails (E-22.6.1).
      ...(!charging
        ? {}
        : {
            failure: (slot: number, part: Extract<SlotPart, { kind: "move" }>, read: PartSuccess): number => {
              const id = moveId(slot, part.index);
              if (!read.known || id === null || !stall.has(id)) return 0;
              const threat = stallThreat(rows, slot, config.scoring.ko_weight_ppm);
              if (threat === 0) return 0;
              const charge = stallCharge(threat, read.ppm);
              const key = `${slot}/${part.index}/${part.target}/${part.mega}`;
              if (charge > 0 && !chargedStall.has(key)) {
                chargedStall.add(key);
                (successCounts.stall_charged as number) += 1;
              }
              return charge;
            },
          }),
    };
  }

  /** The world facts' Protect streak of each own active slot at this request; null where the facts are unavailable (a refusal of the facts reader). */
  function streaksNow(slots: number): (number | null)[] {
    return Array.from({ length: slots }, (_, slot) => facts?.own.active[String.fromCharCode(97 + slot)]?.protect_streak ?? null);
  }

  /**
   * v2: score every candidate in each of the record's N sampled worlds of the opponent and play the best sum
   * (the mean's order; the divisor is the same for every candidate). A world that contradicts a public fact of
   * a Pokemon on the field is dropped and counted; the belief's own refusals and "no world left" fall back.
   */
  function scoreWorlds(request: RequestRecord, state: PublicState, team: readonly Readonly<PokemonSet>[], flags: readonly PublicFlag[]): string {
    const counted = belief as BeliefCounts;
    const port = worlds as BeliefWorldsPort;
    const own = ownSlots(request.request, state, team);
    counted.decisions += 1;
    let sampled;
    try {
      sampled = port.sample({ opponent: (sets as SetFactsReader).side(state.opponent), flags, stream: worldsStream(request), n: counted.worlds });
    } catch (error) {
      const code = refusalCode(error);
      if (code === null || BELIEF_DEFECTS.has(code)) throw error;
      counted.refusals[code] = (counted.refusals[code] ?? 0) + 1;
      throw new BeliefFallback();
    }
    counted.worlds_sampled += sampled.worlds.length;
    counted.redraws += sampled.redraws;
    const sums = (request.legal as NonNullable<RequestRecord["legal"]>).choices.map(() => 0);
    let used = 0;
    for (const { world } of sampled.worlds) {
      let foes: Foe[];
      try {
        foes = foesOf(state, (mon, position) => {
          const set = worldAssumed(mon, position, world);
          if (mon.status !== null && mon.ability === null && statusBlocked(set, mon, state)) throw new WorldMismatchError("the Pokemon's ability in this world blocks the status it is shown with");
          return set;
        });
      } catch (error) {
        // a world whose set the validator refuses once the public facts are applied is dropped like one that contradicts them: one bad world of eight is not a bad request
        if (!(error instanceof WorldMismatchError || error instanceof AssumedSetError)) throw error;
        counted.contradicted_worlds += 1;
        continue;
      }
      scoreChoices(request, state, own, () => foes).forEach(({ total }, index) => {
        sums[index] = (sums[index] as number) + total;
      });
      used += 1;
    }
    if (used === 0) {
      counted.no_consistent_world += 1;
      throw new BeliefFallback();
    }
    return best(request, sums);
  }

  /** The assumed set of the Pokemon at roster `position` in a sampled world; a world with no brought set there is not that Pokemon. */
  function worldAssumed(mon: PublicMon, position: number, world: WorldLike): AssumedSet {
    const slot = world.slots[position];
    if (slot === undefined || !slot.brought || slot.set === null) throw new WorldMismatchError("the world does not bring the Pokemon on the field");
    return buildWorldAssumedSet({ engine, vocabulary, format_id: config.format_id }, mon, slot.set);
  }

  /** Feed the lines the reader has not seen; true when any of them was flagged (a line it could not take). */
  function feed(context: ActorContext): { flagged: boolean; state: PublicState; flags: readonly PublicFlag[] } {
    if (reader === null) {
      if (!PLAYERS.includes(context.player)) throw new DamageAwareError("the context names no player");
      seat = context.player;
      reader = createInterpreter({ player: context.player });
      if (worlds !== undefined) sets = createSetFacts(context.player);
    }
    if (context.player !== seat || context.channel.length < fed) throw new DamageAwareError("an actor plays one seat of one game: create a new one per game");
    let flagged = false;
    for (let index = fed; index < context.channel.length; index++) {
      const line = context.channel[index] as string;
      const reason = reader.feed(line).flagged;
      sets?.feed(line);
      if (reason !== null) {
        flagged = true;
        flagList.push({ index, line, reason });
      }
    }
    fed = context.channel.length;
    if (situational !== null && !scaling) {
      const reader2 = (factsReader ??= new WorldFactsReader(context.player, options.facts_data as WorldFactsData));
      const last = context.channel.length - 1;
      for (; factsFed < last; factsFed++) reader2.feed(context.channel[factsFed] as string);
      try {
        facts = reader2.facts();
      } catch {
        facts = null;
      }
      if (factsFed === last) reader2.feed(context.channel[factsFed] as string);
      factsFed = context.channel.length;
    }
    return { flagged, state: reader.snapshot(), flags: flagList };
  }

  function decide(request: RequestRecord, context?: ActorContext): string {
    const trace = options.trace;
    if (trace === undefined) return decideNow(request, context);
    current = { asks: [], active: null, foes: null };
    const epsilonBefore = counts.epsilon_plays;
    const flaggedBefore = flagList.length;
    const readerBefore = counts.reader_fallbacks;
    try {
      const choice = decideNow(request, context);
      const legal = request.legal as NonNullable<RequestRecord["legal"]>;
      const flagged = flagList.length > flaggedBefore;
      const scored = request.phase === "move" && legal.choices.length >= 2 && !flagged && counts.epsilon_plays === epsilonBefore;
      const record: TraceDecision = {
        request_seq: request.request_seq,
        phase: request.phase,
        choices: [...legal.choices],
        pending: [...legal.pending],
        flagged,
        scored,
        // an own Pokemon the reader does not show (`ReaderGap`) ends scoring before any move is read
        own_gap: scored && current.active === null && counts.reader_fallbacks > readerBefore,
        active: current.active,
        foes: current.foes,
        asks: current.asks,
        choice,
        counts: storedCounts(counts),
      };
      trace.decision(record);
      return choice;
    } finally {
      current = null;
    }
  }

  function decideNow(request: RequestRecord, context?: ActorContext): string {
    const legal = request.legal;
    if (legal === undefined) throw new NoCandidateError(`${request.player}: request ${request.request_seq} has no legal choice set`);
    if (context === undefined || context.team === undefined) throw new DamageAwareError("the damage-aware baseline needs the ActorContext with the player's own team");
    counts.decisions += 1;
    const { flagged, state, flags } = feed(context);
    if (request.phase === "preview") {
      counts.preview_decisions += 1;
      return actorRule(legal);
    }
    if (epsilon > 0) {
      const draw = random.below(PPM, stream);
      stream = draw.state;
      if (draw.value < epsilon) {
        const pick = random.legal(legal, stream);
        stream = pick.state;
        counts.epsilon_plays += 1;
        return pick.choice;
      }
    }
    // Only a move request has anything to score (a switch, a pass and a forced switch score 0), and one candidate has one answer.
    if (request.phase !== "move" || legal.choices.length < 2) return actorRule(legal);
    if (flagged) {
      counts.reader_fallbacks += 1;
      return actorRule(legal);
    }
    try {
      const choice = v2 === null ? score(request, state, context.team, context) : scoreWorlds(request, state, context.team, flags);
      counts.scored_decisions += 1;
      return choice;
    } catch (error) {
      if (error instanceof FeatureBuildError) {
        // v4's `probe-damage/2` reading could not be built for this request: the same three causes as the scorer's own, counted alike.
        if (error.code === "assumed_set") counts.assumed_set_fallbacks += 1;
        else if (error.code === "probe_refused") counts.probe_refusals += 1;
        else counts.reader_fallbacks += 1;
      } else if (error instanceof ReaderGap) counts.reader_fallbacks += 1;
      else if (error instanceof AssumedSetError) counts.assumed_set_fallbacks += 1;
      else if (error instanceof ProbeRefusal) counts.probe_refusals += 1;
      else if (!(error instanceof BeliefFallback)) throw error;
      return actorRule(legal);
    }
  }

  const actor: Actor = declareReadsLegal((request, context) => decide(request, context), true);
  return Object.assign(actor, {
    report: (): DamageAwareReport => ({
      policy_id,
      identity,
      identity_hash,
      counts: storedCounts(counts),
      ...(belief === null ? {} : { belief: { ...belief, refusals: { ...belief.refusals } } }),
      ...(situational === null ? {} : { situational: { ...situationalCounts } }),
      ...(scaling ? { success: { ...successCounts } } : {}),
    }),
  });
}
