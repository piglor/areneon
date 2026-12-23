// The hypothetical Team Preview battle (ADR-029 sections 3 and 7, findings N5 and N6). A Team Preview solve asks what the
// opponent would be shown, and what our side would see at its first move request, for each pair of team orders. The answer
// is the engine's own: one in-process battle of the TARGET format with our six as brought and the six of a sampled world,
// started once to Team Preview, serialised once, and cloned per (our order, opponent order).
//
// Everything built from it is hypothetical. The channels and observations are opaque brands (`HypotheticalChannel`,
// `HypotheticalObservation`): they hold none of a `PlayerChannel`'s or an `Observation`'s fields, so no Episode writer,
// `recordedChannel`, training loader, `buildObservation` caller or real `PolicyQuery` can take one (type tests), and the
// text behind them is reachable only through this module. The worker is reached through `evaluateHypothetical`, which
// sends the existing `evaluate` query (the wire contract is unchanged: an evaluate query carries an observation and the
// request's candidates, and the worker cannot tell the origin; the guarantee is on the sending side).
//
// What a solve may read is `PreviewSolveInput` and nothing else: no running battle, `BattleRecord`, `OmniscientLog`, hidden
// verdicts, battle seed or opponent team. The world's sets come in as a separate argument of the start (the prior's draw,
// ours), never from the game.
//
// Reuse, not a new fork: the clones are made by `cloneWorld` and played by `playChoices` (`search-turn.ts`, a reviewed
// `Battle.fromJSON` site) on a battle this module built. Engine seed: `SHA-256(JCS({purpose: "preview-solve-engine/1",
// stream, world}))`, as ADR-029 section 3 writes it (`world` is the world's index, as in ADR-026's `search-engine/1`).

import type { PrivateTeamSpec } from "@areneon/schema/types/v1/private-team-spec.ts";
import { jcs } from "./canonical-json.ts";
import { createFeatureMemo, type FeatureConfigs, FeatureBuildError, type FeatureMemo } from "./candidate-features.ts";
import { enumerateCandidates } from "./choices.ts";
import { type AnyCandidateFeatures, buildFeatures, featureSetOf } from "./feature-build.ts";
import type { Engine, PokemonSet } from "./engine.ts";
import { resolveFormat, type VersionManifest } from "./formats.ts";
import { observe, playerChannel } from "./player-channel.ts";
import type { Observation } from "./observation.ts";
import type { EvaluateQueryInput, Evaluation } from "./policy-protocol.ts";
import type { EvaluationClient, PolicyClient } from "./policy-worker.ts";
import { type DecodedRequest, type ListedRequest, decodeRequest } from "./request.ts";
import type { RequestPhase } from "./request.ts";
import { sha256Hex } from "./rules.ts";
import type { RulesSnapshot } from "./rules.ts";
import { InvalidTeamError, type Player } from "./runner.ts";
import { cloneWorld, type Outcome, playChoices, playerView, type TurnBattle } from "./search-turn.ts";
import type { DataClass } from "./team-class.ts";
import { validateTeam } from "./teams.ts";
import { withTurnChoice } from "./waiting-switches.ts";

/** Bumped when the hypothetical battle is started, cut or observed differently for the same input (part of the solver's identity, ADR-029 section 4). */
export const HYPOTHETICAL_BATTLE_FORMAT = 1;

/** The engine seed's purpose (ADR-029 section 3). */
export const HYPOTHETICAL_ENGINE_PURPOSE = "preview-solve-engine/1";

const PLAYERS: readonly Player[] = ["p1", "p2"];
const REQUEST = "|request|";
const hex = (bytes: Uint8Array): string => Buffer.from(bytes).toString("hex");

/** The battle's engine seed (`sodium,<32 hex>`): the same for every pair of orders of a world. */
export const hypotheticalEngineSeed = (stream: Uint8Array, world: number): string =>
  `sodium,${sha256Hex(jcs({ purpose: HYPOTHETICAL_ENGINE_PURPOSE, stream: hex(stream), world })).slice(0, 32)}`;

/** The hypothetical battle cannot be made or read: a team the validator refuses is an `InvalidTeamError`; the rest are this. */
export class HypotheticalError extends Error {
  override name = "HypotheticalError";
}

/**
 * A hypothetical request the pair's own feature builder cannot feature (`FeatureBuildError`: a reader limit, an assumed set the
 * validator refuses, a refused probe). The caller drops the world and counts it: never a rule fallback, as at play. `code` is the
 * builder's own code (a fixed word, no content).
 */
export class HypotheticalFeatureError extends HypotheticalError {
  override name = "HypotheticalFeatureError";
  readonly code: string;
  constructor(code: string) {
    super(`no candidate features: ${code}`);
    this.code = code;
  }
}

declare const hypothetical: unique symbol;

/**
 * One seat's channel in a hypothetical battle. Opaque: it has no `lines`, no `schema_version` and no `PlayerChannel` brand,
 * so neither `playerChannel`, `recordedChannel`, `continueChannel`, `buildObservation` nor an Episode writer accepts it.
 */
export interface HypotheticalChannel {
  readonly [hypothetical]: "channel";
  readonly player: Player;
}

/**
 * An observation built from a hypothetical channel. Opaque: it is not an `Observation`, so it cannot be a `PolicyQuery`'s,
 * a `TrainingExample`'s or an Episode's. `evaluateHypothetical` is the only way to a worker.
 */
export interface HypotheticalObservation {
  readonly [hypothetical]: "observation";
  readonly player: Player;
  readonly kind: Observation["kind"];
}

/**
 * A request of a hypothetical battle, summarised: its seat, phase and identity hash. Opaque: it is not a `DecodedRequest`
 * (no `side`, `legal` or body), so `enumerateCandidates`, the runner's actors and the loaders cannot take it.
 */
export interface HypotheticalRequest {
  readonly [hypothetical]: "request";
  readonly player: Player;
  readonly phase: RequestPhase;
  readonly request_hash: string;
}

/**
 * One engine-distinct joint choice of a hypothetical request (a `team ...` order at Team Preview). Opaque: it has no
 * `choice` field, so it is not a `Candidate`; `order` is the choice string to hand back to `play`.
 */
export interface HypotheticalCandidate {
  readonly [hypothetical]: "candidate";
  readonly order: string;
  readonly pending: boolean;
}

interface ChannelText {
  lines: readonly string[];
  data_class: DataClass;
  /** The seat's own hypothetical answer to its last move request, whose switch can still wait at a forced switch. */
  turn_choice: string | undefined;
}
interface ObservationText {
  observation: Observation;
  candidates: { choice: string; pending: boolean }[];
  /** The rows of the pair's feature set on this channel and this seat's own team (a features pair only). */
  features?: AnyCandidateFeatures;
}
const channelTexts = new WeakMap<object, ChannelText>();
const observationTexts = new WeakMap<object, ObservationText>();

function brandChannel(player: Player, lines: readonly string[], data_class: DataClass, turn_choice?: string): HypotheticalChannel {
  const channel = Object.freeze({ player }) as unknown as HypotheticalChannel;
  channelTexts.set(channel, { lines: Object.freeze([...lines]), data_class, turn_choice });
  return channel;
}

function textOf(channel: HypotheticalChannel): ChannelText {
  const text = channelTexts.get(channel);
  if (text === undefined) throw new HypotheticalError("not a hypothetical channel made by this module");
  return text;
}

function decodedRequest(channel: HypotheticalChannel): ListedRequest {
  const { lines, turn_choice } = textOf(channel);
  const last = lines.findLast((line) => line.startsWith(REQUEST));
  if (last === undefined) throw new HypotheticalError("the hypothetical channel holds no request");
  return withTurnChoice(decodeRequest(last.slice(REQUEST.length)), lines, turn_choice);
}

const brandRequest = ({ player, phase, request_hash }: DecodedRequest): HypotheticalRequest =>
  Object.freeze({ player, phase, request_hash }) as unknown as HypotheticalRequest;

/** The request the channel ends in (its last `|request|` line), as a hypothetical request. */
export const hypotheticalRequest = (channel: HypotheticalChannel): HypotheticalRequest => brandRequest(decodedRequest(channel));

/** The candidates (engine-distinct joint choices) of the request a hypothetical channel ends in, in canonical order. */
export const hypotheticalCandidates = (channel: HypotheticalChannel): HypotheticalCandidate[] =>
  enumerateCandidates(decodedRequest(channel)).candidates.map(({ choice, pending }) => Object.freeze({ order: choice, pending }) as unknown as HypotheticalCandidate);

/** The team spec an observation is checked against: the engine sets as brought (one cast, here). */
const teamSpec = (data_class: DataClass, team: readonly Readonly<PokemonSet>[]): PrivateTeamSpec =>
  ({ schema_version: 1, data_class, team: [...team] }) as unknown as PrivateTeamSpec;

function deepFreeze<T extends object>(value: T): T {
  for (const inner of Object.values(value)) if (typeof inner === "object" && inner !== null) deepFreeze(inner);
  return Object.freeze(value);
}

/**
 * What one Team Preview solve reads (ADR-029 section 7): the target format, our seat, our own team as brought, our own channel
 * up to the Team Preview request and the harness stream. No field for the running battle, a `BattleRecord`, an `OmniscientLog`,
 * hidden verdicts, the battle seed or the opponent's team (a type test pins the key set).
 */
export interface PreviewSolveInput {
  format_id: string;
  seat: Player;
  team: readonly Readonly<PokemonSet>[];
  channel: readonly string[];
  /** The harness's per-decision stream (32 bytes); it reaches only `hypotheticalEngineSeed`. */
  stream: Uint8Array;
}

/** What starts one hypothetical battle: the solve's own inputs, one world's six sets and the world's index. */
export interface HypotheticalStartInput {
  engine: Engine;
  format_id: string;
  /** Our seat in the real game; the hypothetical battle gives the same seat to our six. */
  seat: Player;
  /** Our six as brought. */
  own_team: readonly Readonly<PokemonSet>[];
  /** The world's six sets (`sampleTeam`'s draw, mapped to engine sets by the caller), in preview order. */
  world_team: readonly Readonly<PokemonSet>[];
  stream: Uint8Array;
  /** The world's index in the decision (the engine seed's `world`). */
  world: number;
  /** The class of the own team; the hypothetical channels carry it. */
  data_class: DataClass;
  /**
   * Our REAL Team Preview request (the JSON body of the `|request|` line of our real channel). When given, each of our sets takes the
   * gender its `details` show (the engine draws a missing gender from the world's seed, which would give our side another request in
   * another world); a request that does not match our team is refused.
   */
  own_request?: string;
  /** The rules snapshot to resolve the format against; default reads and validates `rules/`. */
  snapshot?: RulesSnapshot;
  /**
   * The feature configs of a pair that reads candidate features (`pairFeatureSetup(...).configs`: the run's own, as at play). Each
   * hypothetical observation then carries the rows `buildFeatures` makes on that seat's OWN hypothetical channel and OWN team (the
   * opponent seat's are its own view and its own sets, which are the world's), through the assumed sets of the shared reader. A
   * request that cannot be featured is a `HypotheticalFeatureError`. Absent: no rows, every byte as before.
   */
  features?: { configs: FeatureConfigs };
}

/** The result of playing one pair of orders to our first request. */
export type HypotheticalTurn =
  | { kind: "request"; channel: HypotheticalChannel; request: HypotheticalRequest; capped?: true }
  | { kind: "ended"; outcome: Outcome }
  | { kind: "refused"; reason: string };

/** The rollout's chooser: a seat's observation of its hypothetical channel and its request, answered with a choice string. */
export type RolloutChoose = (observation: HypotheticalObservation, request: HypotheticalRequest, player: Player) => Promise<string>;

/** The most requests a rollout may answer before it is given up (a forced-switch chain is as long as the benches). */
export const MAX_ROLLOUT_STEPS = 64;

export interface HypotheticalPreview {
  readonly manifest: VersionManifest;
  readonly seat: Player;
  readonly foe: Player;
  /** Our seat's channel to its Team Preview request: what our real channel holds at the same point. */
  readonly own_channel: HypotheticalChannel;
  /** The opponent seat's own channel to its Team Preview request, as the format shows a player. */
  readonly foe_channel: HypotheticalChannel;
  /** The opponent's Team Preview request. */
  readonly foe_request: HypotheticalRequest;
  /** Our order and the opponent's, each a `team ...` choice, run on a clone of the started battle to our seat's next request. */
  play(own_choice: string, foe_choice: string): HypotheticalTurn;
  /**
   * Like `play`, then on: from the first requests both seats are played by `choose` (the solver's rollout leaf, ADR-029 section 8:
   * the pair's Battle network by argmax), `turns` move requests of our seat, then to our next move request. `choose` gets a
   * seat's hypothetical observation and request and returns that seat's `order` (a seat that is waiting is not asked). Forced
   * switches are answered by `choose` too and do not count as turns. A rollout that has answered `max_steps` requests (default
   * `MAX_ROLLOUT_STEPS`) stops at the request it reached and returns it with `capped: true` (any phase); the caller values it.
   * Nothing leaves the module but the brands.
   */
  rollout(own_choice: string, foe_choice: string, turns: number, choose: RolloutChoose, max_steps?: number): Promise<HypotheticalTurn>;
  /** An observation of a hypothetical channel of this battle, with the team of the seat it belongs to. */
  observation(channel: HypotheticalChannel): Promise<HypotheticalObservation>;
}

/** Our sets with the genders our real Team Preview request shows (`details`: `Species, L50, F`; none for a genderless Pokemon). */
function withRealGenders(team: readonly Readonly<PokemonSet>[], request: string): PokemonSet[] {
  let details: unknown[] = [];
  try {
    details = ((JSON.parse(request) as { side?: { pokemon?: { details?: unknown }[] } }).side?.pokemon ?? []).map((mon) => mon.details);
  } catch {
    throw new HypotheticalError("own_request is not a request");
  }
  if (details.length !== team.length || details.some((d) => typeof d !== "string" || d === "")) throw new HypotheticalError("own_request does not match our team");
  return team.map((set, i) => ({ ...structuredClone(set), gender: (details[i] as string).split(", ").find((token) => token === "M" || token === "F") ?? "" }));
}

/** Start the battle once to Team Preview. Both teams are validated first, on copies, as `runBattle` does. */
export function startHypothetical(input: HypotheticalStartInput): HypotheticalPreview {
  const { engine, format_id, seat, world_team, stream, world, data_class, snapshot, features: featureSetup } = input;
  // One memo per seat for the battle's lifetime (a probe answer is a pure function of its query).
  const memos: Record<Player, FeatureMemo> = { p1: createFeatureMemo(), p2: createFeatureMemo() };
  const own_team = input.own_request === undefined ? input.own_team : withRealGenders(input.own_team, input.own_request);
  if (!PLAYERS.includes(seat)) throw new HypotheticalError("seat must be p1 or p2");
  const foe: Player = seat === "p1" ? "p2" : "p1";
  const resolved = resolveFormat(engine, format_id, snapshot);
  const teams: Record<Player, PokemonSet[]> = { [seat]: structuredClone(own_team) as PokemonSet[], [foe]: structuredClone(world_team) as PokemonSet[] } as Record<Player, PokemonSet[]>;
  for (const player of PLAYERS) {
    const verdict = validateTeam(engine, resolved, teams[player]);
    if (!verdict.valid) throw new InvalidTeamError(player, verdict.problems);
  }

  const seed = hypotheticalEngineSeed(stream, world);
  const lines: Record<Player, string[]> = { p1: [], p2: [] };
  const text = (type: string, data: string | string[]): void => {
    if (type === "update") {
      const joined = (data as string[]).join("\n");
      lines.p1.push(...playerView(joined, 1));
      lines.p2.push(...playerView(joined, 2));
    } else if (type === "sideupdate") {
      const raw = data as string;
      const at = raw.indexOf("\n");
      lines[raw.slice(0, at) as Player].push(raw.slice(at + 1));
    }
  };
  const battle = new engine.sim.Battle({ formatid: format_id, seed, send: text }) as TurnBattle;
  for (const player of PLAYERS) battle.setPlayer(player, { name: player, team: engine.sim.Teams.pack(teams[player]) });
  battle.sendUpdates();

  for (const player of PLAYERS) {
    const request = lines[player].findLast((line) => line.startsWith(REQUEST));
    if (request === undefined || (JSON.parse(request.slice(REQUEST.length)) as { teamPreview?: true }).teamPreview !== true) {
      throw new HypotheticalError(`${player} was not asked for a Team Preview order: the format has no Team Preview`);
    }
  }
  const serialised = JSON.stringify(battle.toJSON());
  const ownLines = lines[seat];
  const own_channel = brandChannel(seat, ownLines, data_class);
  const foe_channel = brandChannel(foe, lines[foe], data_class);
  const teamOf = (player: Player): readonly Readonly<PokemonSet>[] => (player === seat ? own_team : world_team);

  const observationFor = async (channel: HypotheticalChannel): Promise<HypotheticalObservation> => {
    const { lines: channelLines, data_class: channelClass } = textOf(channel);
    const real = playerChannel({ schema_version: 1, data_class: channelClass, player: channel.player, lines: channelLines });
    const built = await observe({ channel: real, team: teamSpec(channelClass, teamOf(channel.player)), manifest: resolved.manifest });
    // A copy, frozen: the query the worker client validates and sends is the one this module made, whatever a caller does after.
    const observation = deepFreeze(structuredClone(built));
    const candidates = enumerateCandidates(decodedRequest(channel)).candidates.map(({ choice, pending }) => ({ choice, pending }));
    let features: AnyCandidateFeatures | undefined;
    if (featureSetup !== undefined) {
      try {
        features = buildFeatures(engine, featureSetup.configs, real, teamOf(channel.player), candidates, memos[channel.player], featureSetOf(featureSetup.configs));
      } catch (error) {
        if (error instanceof FeatureBuildError) throw new HypotheticalFeatureError(error.code);
        throw error;
      }
    }
    const branded = Object.freeze({ player: channel.player, kind: observation.kind }) as unknown as HypotheticalObservation;
    observationTexts.set(branded, { observation, candidates, ...(features === undefined ? {} : { features: deepFreeze(structuredClone(features)) }) });
    return branded;
  };

  return {
    manifest: resolved.manifest,
    seat,
    foe,
    own_channel,
    foe_channel,
    foe_request: brandRequest(decodedRequest(foe_channel)),
    play(own_choice, foe_choice) {
      const turn = playChoices(cloneWorld(engine, serialised, seed), seat, { own: own_choice, foe: foe_choice });
      if (turn.refused !== null) return { kind: "refused", reason: turn.refused };
      if (turn.ended !== null) return { kind: "ended", outcome: turn.ended };
      if (turn.request === null) return { kind: "refused", reason: "the engine sent the seat no request" };
      const channel = brandChannel(seat, [...ownLines, ...turn.lines], data_class);
      return { kind: "request", channel, request: brandRequest(decodeRequest(turn.request)) };
    },
    async rollout(own_choice, foe_choice, turns, choose, max_steps = MAX_ROLLOUT_STEPS) {
      if (!Number.isInteger(turns) || turns < 1) throw new HypotheticalError("a rollout plays at least one turn");
      const clone = cloneWorld(engine, serialised, seed);
      let turn = playChoices(clone, seat, { own: own_choice, foe: foe_choice }, true);
      const ownAll = [...ownLines];
      const foeAll = [...lines[foe]];
      let moves = 0;
      // Each seat's own answer to its last move request; a seat's channel carries its own only.
      const turnChoice: Partial<Record<Player, string>> = {};
      for (let step = 0; ; step += 1) {
        ownAll.push(...turn.lines);
        foeAll.push(...(turn.foe?.lines ?? []));
        if (turn.refused !== null) return { kind: "refused", reason: turn.refused };
        if (turn.ended !== null) return { kind: "ended", outcome: turn.ended };
        if (turn.request === null) return { kind: "refused", reason: "the engine sent the seat no request" };
        const ownRequest = decodeRequest(turn.request);
        if (ownRequest.phase === "move" && moves >= turns) {
          return { kind: "request", channel: brandChannel(seat, ownAll, data_class), request: brandRequest(ownRequest) };
        }
        if (step >= max_steps) return { kind: "request", channel: brandChannel(seat, ownAll, data_class, turnChoice[seat]), request: brandRequest(ownRequest), capped: true };
        const foeRequest = turn.foe?.request == null ? null : decodeRequest(turn.foe.request);
        const answer = async (player: Player, request: DecodedRequest | null, all: string[]): Promise<string | null> => {
          if (request === null || request.phase === "wait") return null;
          const channel = brandChannel(player, all, data_class, turnChoice[player]);
          const choice = await choose(await observationFor(channel), brandRequest(request), player);
          if (request.phase === "move") turnChoice[player] = choice;
          return choice;
        };
        const ownChoice = await answer(seat, ownRequest, ownAll);
        const foeChoice = await answer(foe, foeRequest, foeAll);
        if (ownRequest.phase === "move") moves += 1;
        turn = playChoices(clone, seat, { own: ownChoice, foe: foeChoice }, true);
      }
    },
    observation: observationFor,
  };
}

/**
 * The dedicated evaluate entry for hypothetical observations (ADR-029 section 3): the policy's prior over the request's
 * candidates and its value, from the existing `evaluate` query. The wire contract is unchanged; `HypotheticalObservation`
 * is accepted by this function alone. Returns the candidates in the order of `prior_ppm`.
 */
export async function evaluateHypothetical(
  client: EvaluationClient & Pick<PolicyClient, "featureSet">,
  battle: string,
  observation: HypotheticalObservation,
  policy_id: string,
): Promise<{ evaluation: Evaluation; candidates: HypotheticalCandidate[] }> {
  const held = observationTexts.get(observation);
  if (held === undefined) throw new HypotheticalError("not a hypothetical observation made by this module");
  // A pair that reads candidate features gets the rows of its own builder, made on the hypothetical channel when the battle was started
  // with the pair's configs; the set must be the one the worker stated, and a worker that states none takes none.
  const stated = client.featureSet ?? null;
  if (stated === null && held.features !== undefined) throw new HypotheticalError("features_pair: the observation carries candidate features but the worker states no feature set");
  if (stated !== null) {
    if (held.features === undefined) throw new HypotheticalError("features_pair: the worker reads candidate features: start the hypothetical battle with the pair's feature configs");
    if (held.features.feature_set !== stated.feature_set || held.features.feature_set_hash !== stated.feature_set_hash) throw new HypotheticalError("features_pair: the candidate features built are of another feature set than the worker stated");
  }
  const evaluation = await client.evaluate(battle, {
    schema_version: 1,
    identity: held.observation.identity,
    observation: held.observation,
    candidates: held.candidates,
    ...(held.features === undefined ? {} : { candidate_features: held.features }),
    sampling: { kind: "evaluate" },
    policy_id,
  } as EvaluateQueryInput);
  return { evaluation, candidates: held.candidates.map(({ choice, pending }) => Object.freeze({ order: choice, pending }) as unknown as HypotheticalCandidate) };
}
