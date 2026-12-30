// The candidate feature builder, tier A of ADR-022 (section 3): per-candidate damage rows from the pinned
// engine, ready to be carried beside a `PolicyQuery`. A pure, deterministic function of the player's own
// channel, the player's own team, the candidates and the configs the feature set's hash names. It reads
// the public state through the shared `packages/public-state` reader, builds each opposing active's assumed
// set with ADR-018's assumed-set builder and its reviewed config (revealed facts as revealed, the rest from
// the record; the real opponent team is never read) and asks the ADR-016 probe ONE `damage` query per
// distinct row: (acting slot, move position, target position, Mega flag), never one per joint candidate.
//
// Pending candidates feed rows like any other: a row exists for every move part some candidate uses.
//
// Row content is integers only (ADR-008 profile). An `unsupported` probe answer is an `unsupported` row with
// the probe's closed reason, never filled with a guess. `ohko_rolls` (ADR-022 section 3: "once ADR-016 slice
// 5 exists") is the probe's own count of the 16 no-crit rolls that reach the target's hit points, or null when
// the probe gives no count (`ko` unsupported); nothing is counted here.
//
// Excluded by construction (a type test shows it, as for `buildObservation`): the input is a `PlayerChannel`
// (the player's own checked stream, never an `OmniscientLog`), the player's own team and the candidate
// strings. No opponent team, hidden verdict, `BattleRecord` or seed is a parameter of anything here.
//
// Not here: incoming threats and turn order (`probe-damage/2`, `candidate-features-2.ts`, which reuses the
// pieces exported below), the belief-based sets (ADR-025 slice 5), the transport field, the encoder and the worker pool.

import { createInterpreter, HISTORY_FACTS_FORMAT, historyFactsSha256, type PublicFlag, type PublicMon, type PublicState, readerSha256, WORLD_FACTS_FORMAT, worldFactsSha256 } from "@areneon/public-state";
import { type Json, jcs } from "./canonical-json.ts";
import { type AssumedSet, AssumedSetError } from "./damage-aware-assumed-set.ts";
import { parseJointChoice } from "./damage-aware-choice.ts";
import { type DamageAwareConfig, damageAwareConfigHash } from "./damage-aware-config.ts";
import { PPM, rollsValue } from "./damage-aware-score.ts";
import type { BeliefThreatsPort } from "./belief-features.ts";
import type { BeliefWorldsPort } from "./damage-aware-worlds.ts";
import type { HistoryDeclarer } from "./candidate-history.ts";
import type { HistoryFactsData, WorldFactsData } from "@areneon/public-state";
import { type OutcomeConfig, outcomeConfigHash } from "./outcome-config.ts";
import { OUTCOME_FORMAT } from "./mechanics-outcome.ts";
import { array, DamageAwareError, type DamageView, damageView, type Fighter, type Foe, foesHitG, object, type OwnSlot, ProbeRefusal, type ProbeMemo, type ProbeCounts, ReaderGap, text } from "./damage-aware-view.ts";
import type { Engine, PokemonSet } from "./engine.ts";
import type { Candidate } from "./choices.ts";
import { type VersionManifest, resolveFormat } from "./formats.ts";
import { type MechanicsConfig, mechanicsConfigHash } from "./mechanics-config.ts";
import { type MechanicsContext, type ProbeOutcome, probeMechanics } from "./mechanics-probe.ts";
import { type ParsedMechanicsQuery } from "./mechanics-query.ts";
import { NO_ABILITY } from "./mechanics-damage.ts";
import { MECHANICS_ADAPTER_FORMAT, type MechanicsResult, type PlainReason, plainReason } from "./mechanics-result.ts";
import type { PlayerChannel } from "./observation.ts";
import { type BatchRunner, batchOf, driveSync, type Gen, type ProbeRunner, pure } from "./probe-batch.ts";
import { loadRulesSnapshot } from "./rules-load.ts";
import type { RulesSnapshot } from "./rules.ts";
import type { UnpricedCause } from "./shown-state.ts";
import { sha256Hex } from "./rules.ts";
import type { TeamVocabulary } from "./team-vocabulary.ts";

/** The feature set this module builds (ADR-022 section 3). A change of what a row holds is a new id. */
export const FEATURE_SET = "probe-damage/1";
/** The ids a feature set identity can carry: `probe-damage/2` is built by `candidate-features-2.ts`. */
export type FeatureSetId = typeof FEATURE_SET | "probe-damage/2" | typeof FEATURE_SET_3 | typeof FEATURE_SET_BELIEF | typeof FEATURE_SET_OUTCOME | typeof FEATURE_SET_4 | typeof FEATURE_SET_SHEET;
/**
 * `probe-damage/4` (`candidate-features-4.ts`): `probe-damage/1` corrected. It has the row shape of `probe-damage/1`, damage rows alone: it is no
 * superset of `probe-damage/2` or `/3` and holds none of their arrays.
 */
export const FEATURE_SET_4 = "probe-damage/4";
/** How the state on the field is priced (`shown-state.ts`, the steps before the damage, `RowSides.hit_steps`, and the terrain in play, `RowSides.terrain_in_play`). A change of the rule is another format, so another `feature_set_hash`. */
export const SHOWN_STATE_FORMAT = "shown-state/5";
/**
 * `probe-damage-sheet/1` (`candidate-features-sheet.ts`): `probe-damage/4`'s rows with an opposing active's set read from the opponent's
 * engine-sent sheet in an open-sheet game, and exactly `probe-damage/4`'s rows in a closed one.
 */
export const FEATURE_SET_SHEET = "probe-damage-sheet/1";
/** How a set is read from a sheet (`sheet-assumed-set.ts`). A change of the rule is another format, so another `feature_set_hash`. */
export const SHEET_SET_FORMAT = "sheet-set/1";
/**
 * `probe-outcome/1` (ADR-022 erratum E-22.5, `candidate-features-outcome.ts`): `probe-damage/2`'s five arrays recomputed with the
 * history facts of the player's own channel declared, plus `outcomes`, the engine's answer to "does this move work now" per
 * opposing-action branch.
 */
export const FEATURE_SET_OUTCOME = "probe-outcome/1";
/** `probe-damage/2`'s arrays plus `belief_threats` (`candidate-features-3.ts`): the damage of moves the belief says a foe may hold. */
export const FEATURE_SET_3 = "probe-damage/3";
/** Bumped when `probe-damage/3` chooses, cuts or values its belief threats differently for the same input: part of its identity. */
export const BELIEF_THREATS_FORMAT = 1;
/** The reviewed per-foe cut of `probe-damage/3`: at most this many belief moves a foe, after the damaging filter. */
export const BELIEF_THREATS_PER_FOE = 4;
/** The belief-world set (ADR-025 slice 5, `candidate-features-belief.ts`): `probe-damage/1`'s rows as the mean over sampled worlds. */
export const FEATURE_SET_BELIEF = "probe-damage-belief/1";
/** Bumped when the belief set aggregates, samples or falls back differently for the same input: part of its identity. */
export const BELIEF_FEATURES_FORMAT = 1;

/** The belief a `probe-damage-belief/1` run samples its worlds from (the composition root builds the port; the bridge does not import the opponent model). */
export interface BeliefFeatureSetup {
  port: BeliefWorldsPort;
  /** Worlds per request (the v2 record's `assumed_set.worlds`). */
  worlds: number;
}

/** The belief a `probe-damage/3` run reads its move inclusions from (the composition root builds the port). */
export interface BeliefThreatsSetup {
  port: BeliefThreatsPort;
  /** Belief moves kept per foe, after the damaging filter and before the rows are made (reviewed; named by the identity). */
  per_foe: number;
}

/** What `probe-outcome/1` reads besides the other sets' records: its reviewed record, and the history facts' engine data (default: read from the pinned engine). */
export interface OutcomeSetup {
  config: OutcomeConfig;
  history_data?: HistoryFactsData;
  /** The world facts' engine data (the last move of each Pokemon); default: read from the pinned engine. */
  world_data?: WorldFactsData;
  /** Test seam (#1353): false asks every outcome query, even one the engine's data proves (the differential tests compare the two). Default true. */
  skip?: boolean;
  /** Test seam (#1353): false asks every opposing branch, even when the `switch` branch's run never read the queue. Default true. */
  fold?: boolean;
}

/** What the belief set counts about its worlds, per game (a service reports the delta of a task). All integers. */
export interface BeliefFeatureCounts {
  /** Requests that asked the belief. */
  decisions: number;
  worlds_sampled: number;
  /** Legality redraws inside the sampler, summed. */
  redraws: number;
  /** Worlds dropped because they contradict a public fact of a Pokemon on the field. */
  contradicted_worlds: number;
  /** Requests that fell back to the v1 assumed sets, by cause: a belief refusal by the model's code, or `no_consistent_world`. */
  fallbacks: Record<string, number>;
}
export const emptyBeliefCounts = (): BeliefFeatureCounts => ({ decisions: 0, worlds_sampled: 0, redraws: 0, contradicted_worlds: 0, fallbacks: {} });

/** Why a request has no features: the caller decides what to do (ADR-022 section 3); nothing is guessed. */
export type FeatureBuildCode = "reader_flagged" | "reader_gap" | "assumed_set" | "probe_refused" | "no_request";

export class FeatureBuildError extends Error {
  override name = "FeatureBuildError";
  readonly code: FeatureBuildCode;
  constructor(code: FeatureBuildCode) {
    super(MESSAGES[code]);
    this.code = code;
  }
}
const MESSAGES: Record<FeatureBuildCode, string> = {
  reader_flagged: "the state reader flagged a line since the previous request",
  reader_gap: "the state reader does not show an own Pokemon the request lists",
  assumed_set: "no legal assumed opponent set could be built",
  probe_refused: "the mechanics probe refused a query the builder declared",
  no_request: "the channel does not end in the request being answered",
};

/** The reviewed records the features depend on; every part is named by `feature_set_hash`. */
export interface FeatureConfigs {
  vocabulary: TeamVocabulary;
  /** ADR-018's assumption record (v1: field rules). */
  config: DamageAwareConfig;
  mechanics: MechanicsConfig;
  /** The rules snapshot; read from `rules/` once per builder call when absent. */
  snapshot?: RulesSnapshot;
  /** The class the probe queries carry (they are never stored). */
  data_class: "synthetic" | "private";
  /** The set a run reads (ADR-022 erratum E-22.3); absent is `probe-damage/1`. Read by `feature-build.ts` only; the builders themselves ignore it. */
  feature_set?: FeatureSetId;
  /** The belief `probe-damage-belief/1` samples its worlds from; required by that set and refused for the others' identity. */
  belief?: BeliefFeatureSetup;
  /** The belief `probe-damage/3` reads its move inclusions from; required by that set. */
  belief_threats?: BeliefThreatsSetup;
  /** The record `probe-outcome/1` reads; required by that set. Its `mechanics` must list `speed_order` and `move_outcome` (`withMoveOutcome`). */
  outcome?: OutcomeSetup;
  /**
   * A declared-change rebind in force (`feature-set-rebind.ts`, #1636): the run names the set by `to` (the hash of the pin its checkpoints were
   * made at) and this checkout computes `from`; the dispatch (`feature-build.ts`) labels the rows with `to`. Nothing else about the rows changes.
   */
  rebound?: { from: string; to: string };
  /**
   * Live play only: build the rows of a request although the reader flagged a line since the one before. The state is the one the
   * reader goes on with, so the next request reads it anyway; without the rows a player has no answer for this turn. Absent, as in
   * training and evaluation: such a request is refused.
   */
  take_flagged?: true;
  /** Test seam: the probe (default `probeMechanics`). */
  probe?: (context: MechanicsContext, query: ParsedMechanicsQuery) => ProbeOutcome;
  /** Test seam (the negative control of the invariance test): the assumed opponent set of a public Pokemon (default `buildAssumedSet`). */
  assume?: (mon: PublicMon) => AssumedSet;
}

/** One row: a damaging move part of some candidate against one opposing target. */
export type FeatureRow = { slot: number; move: number; target: number; mega: boolean } & (
  | { kind: "computed"; mean_ppm: number; max_ppm: number; min_ppm: number; ohko_rolls: number | null }
  | { kind: "unsupported"; reason: PlainReason }
);

export interface CandidateFeatures {
  feature_set: typeof FEATURE_SET;
  feature_set_hash: string;
  /** In canonical order: slot, move position, target position, Mega flag (false first). */
  rows: FeatureRow[];
}

/** A game's memo of probe answers by query hash, with the counts that measure it. Create one per game. */
export interface FeatureMemo {
  results: ProbeMemo;
  counts: ProbeCounts & { probe_refusals: number };
  /** `probe-damage/4` and `probe-damage-sheet/1` only: the rows left `unsupported` because of a Pokemon's state, by cause. Rows the probe itself could not answer are not among them. */
  unpriced?: Partial<Record<UnpricedCause, number>>;
  /** The same two sets only: the rows made, so that `unpriced` has a whole to be a part of. */
  state_rows?: number;
  /** `probe-damage-belief/1` only: this game's world counts (created by the first belief build). */
  belief?: BeliefFeatureCounts;
  /** `probe-outcome/1` only: outcome rows made without a query because the engine's data proves them (`skipped`) or folded into a sibling branch's answer (`folded`). */
  outcome?: { skipped: number; folded: number; /** Parts whose `switch` branch read the queue, so every branch was asked. */ asked_all: number };
}
export const createFeatureMemo = (): FeatureMemo => ({ results: new Map(), counts: { queries: 0, probe_runs: 0, unsupported_queries: 0, probe_refusals: 0 } });

/** The parts a feature row depends on besides the request (ADR-022 section 3). */
export interface FeatureSetIdentity {
  feature_set: FeatureSetId;
  mechanics_config_hash: string;
  assumed_set_config_hash: string;
  adapter_format: number;
  reader_sha256: string;
  version_manifest: VersionManifest;
  /** `probe-damage-belief/1` only (absent from the other sets' preimages, so their hashes keep their bytes): the belief the worlds come from, the world count and the aggregation. */
  belief_identity_hash?: string;
  worlds?: number;
  belief_features_format?: number;
  /** `probe-damage/3` only (likewise absent from the other sets' preimages): the belief the inclusions come from, the cut and the builder format. */
  belief_threats_identity_hash?: string;
  belief_threats_per_foe?: number;
  belief_threats_format?: number;
  /** `probe-outcome/1` only (likewise absent from the other sets' preimages): the probe's outcome format, the history facts' format and file hash, and the reviewed record. */
  outcome_format?: number;
  history_facts_format?: string;
  history_facts_sha256?: string;
  world_facts_format?: string;
  world_facts_sha256?: string;
  outcome_config_hash?: string;
  /** `probe-damage/4` and `probe-damage-sheet/1` only (likewise absent from the other sets' preimages): how the state on the field is priced. */
  shown_state_format?: string;
  /** `probe-damage-sheet/1` only (likewise absent from the other sets' preimages): how a set is read from the opponent's sheet. */
  sheet_set_format?: string;
}

export function featureSetIdentity(engine: Engine, configs: Pick<FeatureConfigs, "config" | "mechanics" | "snapshot" | "belief" | "belief_threats" | "outcome">, featureSet: FeatureSetId = FEATURE_SET): FeatureSetIdentity {
  if (featureSet === FEATURE_SET_BELIEF && configs.belief === undefined) throw new DamageAwareError("probe-damage-belief/1 needs the belief port");
  // `probe-damage/2` asks speed orders (ADR-022 erratum E-22.3.1): a config that does not list the kind would answer every such row `query_kind`.
  if (featureSet === FEATURE_SET_3 && configs.belief_threats === undefined) throw new DamageAwareError("probe-damage/3 needs the belief threats port");
  if (featureSet === FEATURE_SET_OUTCOME) {
    if (configs.outcome === undefined) throw new DamageAwareError("probe-outcome/1 needs its reviewed record");
    if (!configs.mechanics.scope.query_kinds.some((entry) => entry.kind === "move_outcome")) throw new DamageAwareError("the mechanics config does not list move_outcome in scope");
  }
  if ((featureSet === "probe-damage/2" || featureSet === FEATURE_SET_3 || featureSet === FEATURE_SET_OUTCOME) && !configs.mechanics.scope.query_kinds.some((entry) => entry.kind === "speed_order")) throw new DamageAwareError("the mechanics config does not list speed_order in scope");
  const snapshot = configs.snapshot ?? loadRulesSnapshot(engine.commit);
  return {
    feature_set: featureSet,
    mechanics_config_hash: mechanicsConfigHash(configs.mechanics),
    assumed_set_config_hash: damageAwareConfigHash(configs.config),
    adapter_format: MECHANICS_ADAPTER_FORMAT,
    reader_sha256: readerSha256(),
    version_manifest: resolveFormat(engine, configs.config.format_id, snapshot).manifest,
    ...(featureSet === FEATURE_SET_BELIEF && configs.belief !== undefined ? { belief_identity_hash: configs.belief.port.identity_hash, worlds: configs.belief.worlds, belief_features_format: BELIEF_FEATURES_FORMAT } : {}),
    ...(featureSet === FEATURE_SET_3 && configs.belief_threats !== undefined
      ? { belief_threats_identity_hash: configs.belief_threats.port.identity_hash, belief_threats_per_foe: configs.belief_threats.per_foe, belief_threats_format: BELIEF_THREATS_FORMAT }
      : {}),
    ...(featureSet === FEATURE_SET_4 || featureSet === FEATURE_SET_SHEET ? { shown_state_format: SHOWN_STATE_FORMAT } : {}),
    ...(featureSet === FEATURE_SET_SHEET ? { sheet_set_format: SHEET_SET_FORMAT } : {}),
    ...(featureSet === FEATURE_SET_OUTCOME && configs.outcome !== undefined
      ? { outcome_format: OUTCOME_FORMAT, history_facts_format: HISTORY_FACTS_FORMAT, history_facts_sha256: historyFactsSha256(), world_facts_format: WORLD_FACTS_FORMAT, world_facts_sha256: worldFactsSha256(), outcome_config_hash: outcomeConfigHash(configs.outcome.config) }
      : {}),
  };
}

/** `feature_set_hash`: SHA-256 of the JCS bytes of the identity. */
export const featureSetHash = (identity: FeatureSetIdentity): string => sha256Hex(jcs(identity as unknown as Json));

const REQUEST = "|request|";

/** The index of the last `|request|` line at or before `end` (exclusive), or -1. */
const requestBefore = (lines: readonly string[], end: number): number => {
  for (let index = end - 1; index >= 0; index--) if ((lines[index] as string).startsWith(REQUEST)) return index;
  return -1;
};

/** Parts per million of `value` out of `hp`, floored. */
const share = (value: number, hp: number): number => Math.floor((value * PPM) / hp);

/** The body of the `|request|` the channel ends in. Throws `no_request` when it does not end in one. */
export function lastRequest(channel: PlayerChannel): Record<string, unknown> {
  const lines = channel.lines;
  const last = lines.length - 1;
  if (last < 0 || !(lines[last] as string).startsWith(REQUEST)) throw new FeatureBuildError("no_request");
  // `playerChannel` has checked every `|request|` line, so this parses.
  return object(JSON.parse((lines[last] as string).slice(REQUEST.length)) as unknown, "request");
}

const TERRAINS = new WeakMap<Engine, Map<string, readonly string[]>>();
/** The engine's terrains, sorted: those its moves set (it has no table of them). */
export function terrainIds(engine: Engine, formatId: string): readonly string[] {
  const known = TERRAINS.get(engine) ?? new Map<string, readonly string[]>();
  TERRAINS.set(engine, known);
  let ids = known.get(formatId);
  if (ids === undefined) {
    const moves = engine.sim.Dex.mod(engine.sim.Dex.formats.get(formatId).mod).moves as unknown as { all(): readonly { terrain?: string }[] };
    known.set(formatId, (ids = [...new Set(moves.all().flatMap(({ terrain }) => (terrain === undefined ? [] : [terrain])))].sort()));
  }
  return ids;
}

/** The view of one request: the shared damage view (with this game's memo) and the reader's state, fed the whole channel. */
export function openRequest(engine: Engine, configs: FeatureConfigs, snapshot: RulesSnapshot, channel: PlayerChannel, memo: FeatureMemo, history?: HistoryDeclarer, sides: Pick<RowSides, "hit_steps" | "terrain_in_play"> = {}): { view: DamageView; state: PublicState; allFlags: PublicFlag[] } {
  const view = damageView({
    engine, vocabulary: configs.vocabulary, config: configs.config, v1: configs.config, mechanics: configs.mechanics, snapshot,
    data_class: configs.data_class, probe: configs.probe ?? probeMechanics, counts: memo.counts, memo: memo.results,
    // The engine's choice-location convention (#1180), whatever the assumed-set record says. This changes which foe a row's `target` names
    // while `feature_set_hash` stays: ticket #1180 decided so because no run, checkpoint or stored record used the rows yet.
    engine_targets: true,
    ...(history === undefined ? {} : { history }),
    ...(sides.hit_steps === undefined ? {} : { hit_steps: sides.hit_steps }),
    ...(configs.assume === undefined ? {} : { assume: configs.assume }),
  });

  // The reader, fed the whole channel; a line it could not take since the previous request makes the state untrustworthy (as for the baseline).
  const lines = channel.lines;
  const reader = createInterpreter({ player: channel.player, ...(sides.terrain_in_play === undefined ? {} : { dex: { terrains: [...terrainIds(engine, configs.config.format_id)] } }) });
  const since = requestBefore(lines, lines.length - 1);
  const flags: PublicFlag[] = [];
  const allFlags: PublicFlag[] = [];
  lines.forEach((line, index) => {
    const reason = reader.feed(line).flagged;
    if (reason === null) return;
    allFlags.push({ index, line, reason });
    if (index > since) flags.push({ index, line, reason });
  });
  if (flags.length > 0 && configs.take_flagged !== true) throw new FeatureBuildError("reader_flagged");
  // `allFlags`: every flagged line of the game so far (the belief refuses while any is on record; the damage rows only mind the newest).
  return { view, state: reader.snapshot(), allFlags };
}

/** The builder's refusal a baseline fall-back signal stands for, or `error` itself. */
function refusal(error: unknown): unknown {
  if (error instanceof ReaderGap) return new FeatureBuildError("reader_gap");
  if (error instanceof AssumedSetError) return new FeatureBuildError("assumed_set");
  if (error instanceof ProbeRefusal) return new FeatureBuildError("probe_refused");
  return error;
}

/** Run `build`, turning the baseline's fall-back signals into the builder's refusals (the caller decides what then). */
export function refusing<T>(build: () => T): T {
  try {
    return build();
  } catch (error) {
    throw refusal(error);
  }
}

/** `refusing` for a build that asks the probe (a generator: see `probe-batch.ts`). */
export function* refusingG<T>(build: () => Gen<T>): Gen<T> {
  try {
    return yield* build();
  } catch (error) {
    throw refusal(error);
  }
}

/**
 * The rows of one move request: one damage query per distinct (slot, move position, target position, Mega flag) that some
 * candidate uses with a damaging move into an opposing active, in canonical order. `own` are the request's actives (`view.ownSlots`).
 */
export function* damageRowsG(view: DamageView, state: PublicState, body: Record<string, unknown>, own: readonly OwnSlot[], foesNow: () => Gen<readonly Foe[]>, candidates: readonly Pick<Candidate, "choice" | "pending">[], unpricedRow: (cause: UnpricedCause) => void = () => {}): Gen<FeatureRow[]> {
  const active = array(body.active, "active");
  const rows = new Map<string, FeatureRow>();
  for (const { choice } of candidates) {
    const parts = parseJointChoice(choice);
    if (parts.length !== active.length) throw new DamageAwareError("a choice has a different number of parts than the request has active Pokemon");
    for (const [slot, part] of parts.entries()) {
      if (part.kind !== "move") continue;
      const moves = array(object(active[slot], "an active entry").moves, "moves");
      const slotMove = object(moves[part.index - 1], "a move of the request");
      const id = text(slotMove.id, "a move id");
      const data = view.dex.moves.get(id);
      if (!data.exists || data.category === "Status") continue;
      const type = typeof slotMove.target === "string" ? slotMove.target : undefined;
      for (const foe of yield* foesHitG(type, part.target, foesNow)) {
        const key = `${slot}/${part.index}/${foe.loc}/${part.mega}`;
        if (rows.has(key)) continue;
        const cause = (own[slot] as OwnSlot).unpriced ?? foe.unpriced;
        if (cause !== undefined) unpricedRow(cause);
        const mine = part.mega ? evolving((own[slot] as OwnSlot).fighter) : (own[slot] as OwnSlot).fighter;
        const values: DamageValues = cause !== undefined ? { kind: "unsupported", reason: "query_kind" } : yield* damageValuesOfG(view, () => view.damageResultG({ ...mine, mega: mine.mega || part.mega }, foe.fighter, id, state, true));
        rows.set(key, { slot, move: part.index, target: foe.loc, mega: part.mega, ...values });
      }
    }
  }
  return [...rows.values()].sort((a, b) => a.slot - b.slot || a.move - b.move || a.target - b.target || Number(a.mega) - Number(b.mega));
}

/** A Pokemon that Mega Evolves with this move: a gained ability gives way to its Mega form's own, a suppressed one stays suppressed. */
const evolving = (fighter: Fighter): Fighter => {
  if (fighter.mega || fighter.ability === undefined || fighter.ability === NO_ABILITY) return fighter;
  const { ability: _gained, ...rest } = fighter;
  return rest;
};

/** `damageRowsG` with the probe called inline. */
export const damageRows = (view: DamageView, state: PublicState, body: Record<string, unknown>, own: readonly OwnSlot[], foesNow: () => readonly Foe[], candidates: readonly Pick<Candidate, "choice" | "pending">[]): FeatureRow[] =>
  view.run(damageRowsG(view, state, body, own, () => pure(foesNow()), candidates));

/**
 * The rows of one decision: one damage query per distinct (slot, move position, target position, Mega flag) that
 * some candidate uses with a damaging move into an opposing active. `memo` is this game's: with or without it the
 * rows are the same bytes. A request with no move to score (Team Preview, a forced switch, a wait) has no rows.
 * Throws `FeatureBuildError` when the request cannot be featured (the caller decides what then).
 */
export function candidateFeatures(
  engine: Engine,
  configs: FeatureConfigs,
  channel: PlayerChannel,
  team: readonly Readonly<PokemonSet>[],
  candidates: readonly Pick<Candidate, "choice" | "pending">[],
  memo: FeatureMemo = createFeatureMemo(),
): CandidateFeatures {
  const inline = inlineProbe(engine, configs);
  return driveSync(candidateFeaturesG(engine, inline.configs, channel, team, candidates, memo), inline.run);
}

/**
 * The probe as a builder driven inline calls it: `configs` with the rules snapshot fixed (the one object every query of the
 * build uses) and the runner that asks `configs.probe` (default the engine's) for one query's result.
 */
export function inlineProbe(engine: Engine, configs: FeatureConfigs): { configs: FeatureConfigs; run: ProbeRunner } {
  const snapshot = configs.snapshot ?? loadRulesSnapshot(engine.commit);
  const probe = configs.probe ?? probeMechanics;
  return { configs: { ...configs, snapshot }, run: (query) => probe({ engine, config: configs.mechanics, snapshot }, query).result };
}

/** The batched mechanics call of the wave (`probe-batch.ts`) whose implementation is the probe of `configs`. */
export function batchRunnerOf(engine: Engine, configs: FeatureConfigs): { configs: FeatureConfigs; batch: BatchRunner } {
  const inline = inlineProbe(engine, configs);
  return { configs: inline.configs, batch: batchOf(inline.run) };
}

/** `candidateFeatures` as a generator: its mechanics queries are yielded (see `probe-batch.ts`). */
export function* candidateFeaturesG(
  engine: Engine,
  configs: FeatureConfigs,
  channel: PlayerChannel,
  team: readonly Readonly<PokemonSet>[],
  candidates: readonly Pick<Candidate, "choice" | "pending">[],
  memo: FeatureMemo = createFeatureMemo(),
): Gen<CandidateFeatures> {
  const snapshot = configs.snapshot ?? loadRulesSnapshot(engine.commit);
  const hash = featureSetHash(featureSetIdentity(engine, { ...configs, snapshot }));
  const rows = yield* requestRowsG(engine, { ...configs, snapshot }, channel, candidates, memo, {
    own: (view, state, body) => view.ownSlots(body, state, team),
    foes: (view, state) => view.foesOfG(state, (mon) => view.assumedForG(mon, state)),
  });
  return { feature_set: FEATURE_SET, feature_set_hash: hash, rows };
}

/** Where a set's two sides come from: the own actives of the request, and the opposing ones (asked at most once, and only when a row needs one). */
export interface RowSides {
  own: (view: DamageView, state: PublicState, body: Record<string, unknown>) => OwnSlot[];
  foes: (view: DamageView, state: PublicState) => Gen<Foe[]>;
  /** The damage queries ask for the steps the hit loop runs before the damage (`probe-damage/4`, `probe-damage-sheet/1`). */
  hit_steps?: true;
  /**
   * The reader is told which field conditions are terrains, so that one ends when another replaces it (the same two sets). Without that it keeps
   * the replaced one, for which the channel has no line; the other sets keep that reading, which their stored rows and hashes were made with.
   */
  terrain_in_play?: true;
}

/** The damage rows of one decision between the sides `sides` gives. */
export function* requestRowsG(
  engine: Engine,
  configs: FeatureConfigs & { snapshot: RulesSnapshot },
  channel: PlayerChannel,
  candidates: readonly Pick<Candidate, "choice" | "pending">[],
  memo: FeatureMemo,
  sides: RowSides,
): Gen<FeatureRow[]> {

  const body = lastRequest(channel);
  // Only a move request has a damaging move to featurise; the others have no active entries to read.
  if (body.teamPreview !== undefined || body.active === undefined) return [];
  const { view, state } = openRequest(engine, configs, configs.snapshot, channel, memo, undefined, sides);
  return yield* refusingG(function* () {
    const own = sides.own(view, state, body);
    let foes: Foe[] | null = null;
    const foesNow = function* (): Gen<Foe[]> {
      return (foes ??= yield* sides.foes(view, state));
    };
    return yield* damageRowsG(view, state, body, own, foesNow, candidates, (cause) => {
      memo.unpriced ??= {};
      memo.unpriced[cause] = (memo.unpriced[cause] ?? 0) + 1;
    });
  });
}

/** The values of a computed damage answer or the probe's closed reason, the part of a row every damage-based array shares. */
export type DamageValues =
  | { kind: "computed"; mean_ppm: number; max_ppm: number; min_ppm: number; ohko_rolls: number | null }
  | { kind: "unsupported"; reason: PlainReason };

/** Integers from the engine's rolls, or the probe's closed reason. */
export function damageValues(result: MechanicsResult | null, reasonOf: (reason: Parameters<typeof plainReason>[0]) => PlainReason = plainReason): DamageValues {
  if (result?.kind === "unsupported") return { kind: "unsupported", reason: reasonOf(result.reason) };
  if (result?.kind !== "computed" || result.answer.kind !== "damage") throw new DamageAwareError("the probe gave no damage answer to a damage query");
  const { no_crit: rolls, hp_current: hp, ko } = result.answer;
  return {
    kind: "computed",
    mean_ppm: rollsValue(rolls, hp, 0),
    max_ppm: share(Math.min(Math.max(...rolls), hp), hp),
    min_ppm: share(Math.min(Math.min(...rolls), hp), hp),
    ohko_rolls: ko.kind === "counts" ? ko.ohko_no_crit : null,
  };
}

/**
 * `damageValues` of one damage query, asked here. A state the probe refuses to declare (`ProbeRefusal`, #1246) makes only this
 * row `unsupported` (`query_kind`: the probe cannot answer this query), never the whole request, so the seat is not forfeited for it.
 */
export function damageValuesOf(view: Pick<DamageView, "noteRefused"> & Partial<Pick<DamageView, "reasonOf">>, ask: () => MechanicsResult | null): DamageValues {
  try {
    return damageValues(ask(), view.reasonOf);
  } catch (error) {
    if (!(error instanceof ProbeRefusal)) throw error;
    view.noteRefused();
    return { kind: "unsupported", reason: "query_kind" };
  }
}

/** `damageValuesOf` for a query asked as a generator. */
export function* damageValuesOfG(view: Pick<DamageView, "noteRefused"> & Partial<Pick<DamageView, "reasonOf">>, ask: () => Gen<MechanicsResult | null>): Gen<DamageValues> {
  try {
    return damageValues(yield* ask(), view.reasonOf);
  } catch (error) {
    if (!(error instanceof ProbeRefusal)) throw error;
    view.noteRefused();
    return { kind: "unsupported", reason: "query_kind" };
  }
}
