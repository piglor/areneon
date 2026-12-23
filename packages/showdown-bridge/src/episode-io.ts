// Writing and reading Episodes on Node (ADR-008 §3, §5): from an A1 battle
// record, and back from stored JSON, validated against the schema of the
// version it was written with.

import { ajvFor } from "@areneon/schema/ajv";
import episodeSchema from "@areneon/schema/contracts/v1/episode.schema.json" with { type: "json" };
import type { PrivateTeamSpec } from "@areneon/schema/types/v1/private-team-spec.ts";
import { type Engine, EngineError } from "./engine.ts";
import { resolveFormat, UnsupportedFormatError } from "./formats.ts";
import { loadRulesSnapshot } from "./rules-load.ts";
import type { RulesSnapshot } from "./rules.ts";
import { type CollectionInput, type Episode, rightsFor } from "./episode.ts";
import { buildObservation, type Observation, type PlayerChannel } from "./observation.ts";
import { assertOwnTeamStats, pinnedEngine } from "./own-team-stats.ts";
import { nodeSha256, playerChannel } from "./player-channel.ts";
import type { BattleRecord, Player } from "./runner.ts";
import { sheetRegimeOf, type TeamSheets } from "./team-sheet-binding.ts";
import { type DataClass, higherClass, type StampedTeam, type SyntheticTeamHashes, teamHash } from "./team-class.ts";
import { CANDIDATE_RULE, decisionWaiting } from "./waiting-switches.ts";

export class EpisodeError extends Error {
  override name = "EpisodeError";
}

/** One validator per schema_version an Episode can be stored in. */
const READERS: Readonly<Record<number, ReturnType<ReturnType<typeof ajvFor>["compile"]>>> = {
  1: ajvFor("contract").compile(episodeSchema),
};

/** How the channel says the battle ended: its `|win|` or `|tie` line and last turn. */
function resultOf(lines: readonly string[]): Episode["result"] {
  const names = new Map<string, "p1" | "p2">();
  let turns = 0;
  let winner: Episode["result"]["winner"] | undefined;
  for (const line of lines) {
    const [, kind, a, b] = line.split("|");
    if (kind === "player" && (a === "p1" || a === "p2") && b) names.set(b, a);
    else if (kind === "turn") turns = Number(a);
    else if (kind === "win") {
      const seat = names.get(a as string) ?? (a === "p1" || a === "p2" ? a : undefined);
      if (seat === undefined) throw new EpisodeError(`the channel's winner ${a} is not one of its players`);
      winner = seat;
    }
    else if (kind === "tie") winner = null;
  }
  if (winner === undefined) throw new EpisodeError("the channel does not end the battle");
  return { winner, turns };
}

/** The channel cut after its `seq`-th request. */
function cut(channel: PlayerChannel, seq: number): PlayerChannel | undefined {
  let seen = 0;
  const end = channel.lines.findIndex((line) => line.startsWith("|request|") && ++seen === seq);
  return end < 0 ? undefined : { ...channel, lines: channel.lines.slice(0, end + 1) };
}

/** The Episode's own channel, bound to the team-sheet regime of the format its manifest names (ADR-027 section 5). */
export const episodeChannel = (episode: Episode, regime: TeamSheets): PlayerChannel =>
  playerChannel({ schema_version: 1, data_class: episode.data_class, player: episode.player, lines: episode.channel }, regime);

/** The player's observation at their `seq`-th request, built from that prefix of their own channel. */
async function observeAt(episode: Episode, channel: PlayerChannel, seq: number): Promise<Observation | undefined> {
  const prefix = cut(channel, seq);
  return prefix && buildObservation({ channel: prefix, team: episode.team, manifest: episode.provenance.manifest, sha256: nodeSha256 });
}

/**
 * The observation of each decision of a stored Episode, in decision order,
 * rebuilt from the Episode's own channel. Call it on an Episode `readEpisode`
 * has checked: that is what guarantees every decision has its request.
 */
export async function decisionObservations(episode: Episode): Promise<Observation[]> {
  const channel = episodeChannel(episode, sheetRegimeOf(episode.provenance.manifest.showdown_commit, episode.provenance.manifest.format_id));
  const out: Observation[] = [];
  for (const { identity } of episode.decisions) out.push((await observeAt(episode, channel, identity.request_seq)) as Observation);
  return out;
}

/**
 * Read a stored Episode, as a copy no later change to `value` reaches.
 * - It must match the schema of its own `schema_version`. A version with no
 *   reader is refused; upcasting to a newer version is a read-time view
 *   added with that version (ADR-008 §3).
 * - Its rights must go with its data class, and a private team makes it
 *   private.
 * - Its channel must be the player's own: own requests, no opponent SECRET
 *   line. Its result must be the channel's own ending.
 * - Its team must be the player's own. This is checked by building the Team
 *   Preview observation, then every decision's, which must carry the
 *   decision's identity, in request order.
 * - Its team's stats must be the player's own: the pinned engine (`engine`,
 *   default the pinned checkout) computes them from the team and they must
 *   equal those of the Team Preview request, which `buildObservation` cannot
 *   tell (a mirror team differing in Stat Points, IVs, nature or level;
 *   `own-team-stats.ts`, #893).
 * - On A2, every decision carries its deadline record and timer context, the
 *   never-auto-choose evidence ADR-005 needs.
 * - A `collection` record (ADR-009 §4) is checked against the class: the
 *   Episode's data_class is the higher of its team's and the record's
 *   `opponent_team_data_class` (this refuses a stored Episode relabelled
 *   synthetic), and a sparring Episode is private.
 * - It is also checked against the runtime, which the schema cannot: a
 *   `league` or `evaluation` battle on A1 has the seed it ran with, and one
 *   on A2 has none (a challenge cannot be seeded).
 * - A `candidate_rule` is refused when no decision needs it. An Episode that
 *   lacks it where it would change a list is an older one and keeps its lists.
 *
 * - A team labelled `synthetic` must hash to a member of `known_synthetic`
 *   (required: omitting it would leave the class unchecked). The stored Episode
 *   does not name the opponent's team, so the opponent's half of the rule
 *   is checked here only through `opponent_team_data_class`, which
 *   `episodeFromRecord` sets from the opponent's stamped team. An Episode with
 *   no collection record has no opponent class to check.
 *
 * Every refusal is an EpisodeError.
 */
export async function readEpisode(
  value: unknown,
  options: { known_synthetic: SyntheticTeamHashes; engine?: Engine },
): Promise<Episode> {
  return (await readEpisodeObserved(value, options)).episode;
}

/**
 * `readEpisode`, also handing back the observation of each decision that the check built, in decision
 * order, so a caller that needs them (the training loader) does not build them a second time (#1192).
 * They are `decisionObservations(episode)` exactly: the same channel prefixes built the same way. They
 * are `undefined` when the engine's commit is not the one the Episode's manifest names, because the
 * team-sheet regime of the check then differs from the one `decisionObservations` reads.
 */
export async function readEpisodeObserved(
  value: unknown,
  { known_synthetic, engine, owned }: { known_synthetic: SyntheticTeamHashes; engine?: Engine; /** The caller built `value` for this call and keeps no other reference: it is checked and returned as it is, not copied. */ owned?: boolean },
): Promise<{ episode: Episode; observations: Observation[] | undefined }> {
  try {
    const checked = await read(owned === true ? value : structuredClone(value), engine);
    assertProven(checked.episode.team, known_synthetic);
    return checked;
  } catch (error) {
    // An unavailable engine is the host's fault, not a defect of the Episode.
    if (error instanceof EpisodeError || error instanceof EngineError) throw error;
    throw new EpisodeError(`invalid Episode: ${(error as Error).message}`);
  }
}

async function read(value: unknown, engine: Engine | undefined): Promise<{ episode: Episode; observations: Observation[] | undefined }> {
  const version = (value as { schema_version?: unknown } | null)?.schema_version;
  const validate = typeof version === "number" ? READERS[version] : undefined;
  if (!validate) throw new EpisodeError(`no reader for an Episode with schema_version ${JSON.stringify(version)}`);
  if (!validate(value)) throw new EpisodeError(`invalid Episode: ${JSON.stringify(validate.errors)}`);
  const episode = value as Episode;
  if (episode.rights !== rightsFor(episode.data_class)) {
    throw new EpisodeError(`${episode.data_class} data cannot carry ${episode.rights} rights`);
  }
  if (episode.team.data_class === "private" && episode.data_class !== "private") {
    throw new EpisodeError("an Episode with a private team is private");
  }
  assertCollection(episode);
  const sim = engine ?? pinnedEngine();
  const channel = episodeChannel(episode, sheetRegimeOf(sim.commit, episode.provenance.manifest.format_id));
  const ended = resultOf(channel.lines);
  if (episode.provenance.candidate_rule !== undefined && decisionWaiting(episode).size === 0) {
    throw new EpisodeError("the Episode names a candidate rule that changes none of its lists");
  }
  if (ended.winner !== episode.result.winner || ended.turns !== episode.result.turns) {
    throw new EpisodeError(`the result ${JSON.stringify(episode.result)} is not the channel's ${JSON.stringify(ended)}`);
  }
  const preview = cut(channel, 1);
  if (!preview) throw new EpisodeError("the channel holds no request");
  const previewObservation = await observeAt(episode, channel, 1);
  assertSupportedFormat(sim, episode.provenance.manifest.format_id);
  assertOwnTeamStats(sim, episode.provenance.manifest.format_id, episode.team, preview);
  let last = 0;
  const observations: Observation[] = [];
  for (const decision of episode.decisions) {
    const { identity } = decision;
    if (identity.request_seq <= last) throw new EpisodeError(`decision ${identity.request_seq} is out of request order`);
    last = identity.request_seq;
    // The first request's observation is the one just built for the team check: the same prefix builds the same observation.
    const observation = identity.request_seq === 1 ? previewObservation : await observeAt(episode, channel, identity.request_seq);
    if (observation?.identity.request_hash !== identity.request_hash) {
      throw new EpisodeError(`decision ${identity.request_seq} does not answer that request of the channel`);
    }
    observations.push(observation);
    if (episode.provenance.runtime === "A2" && (!decision.deadline || !decision.decision_context)) {
      throw new EpisodeError(`A2 decision ${identity.request_seq} lacks its deadline record or timer context`);
    }
  }
  // `decisionObservations` reads the regime of the manifest's commit; these were built under the engine's.
  return { episode, observations: sim.commit === episode.provenance.manifest.showdown_commit ? observations : undefined };
}

const snapshots = new Map<string, RulesSnapshot>();

/** The format the Episode names must be one the rules snapshot supports and the engine defines as it says. */
function assertSupportedFormat(engine: Engine, formatId: string): void {
  let snapshot = snapshots.get(engine.commit);
  if (snapshot === undefined) {
    snapshot = loadRulesSnapshot(engine.commit);
    snapshots.set(engine.commit, snapshot);
  }
  try {
    resolveFormat(engine, formatId, snapshot);
  } catch (error) {
    if (!(error instanceof UnsupportedFormatError)) throw error;
    throw new EpisodeError("the Episode's format is not a supported format");
  }
}

/**
 * What a collection record must agree with: the Episode's class (the higher of
 * the own team's and the opponent's recorded class; a sparring battle against
 * a human is private) and the runtime that played the battle (its seed).
 */
function assertCollection({ data_class, team, provenance: { runtime, collection } }: Episode): void {
  if (collection === undefined) return;
  if (collection.kind === "sparring") {
    if (data_class !== "private") throw new EpisodeError("a sparring Episode is private: it records a battle against a human");
    return;
  }
  // The class is at or above the higher team class, never below (ADR-015 erratum E1 item 5): a private run's
  // Episode is private also when both teams are synthetic (its choices come from a policy with private
  // ancestry; `episodeFromRecord` takes the floor), but an Episode relabelled below its teams is refused.
  const expected = higherClass(team.data_class, collection.opponent_team_data_class);
  if (higherClass(data_class, expected) !== data_class) {
    throw new EpisodeError(
      `the Episode is labelled ${data_class}, but its own team is ${team.data_class} and its opponent's team is ${collection.opponent_team_data_class}: the class must be ${expected}`,
    );
  }
  // The floor is stored in the collection record (a minor change within v1), so a relabel below it is caught here.
  if (collection.class_floor !== undefined && higherClass(data_class, collection.class_floor) !== data_class) {
    throw new EpisodeError(`the Episode is labelled ${data_class}, but its collection record's class floor is ${collection.class_floor}`);
  }
  if (runtime === "A1" && collection.seed === null) {
    throw new EpisodeError(`an A1 ${collection.kind} collection record needs the seed the battle ran with`);
  }
  if (runtime === "A2" && collection.seed !== null) {
    throw new EpisodeError(`an A2 ${collection.kind} collection record has no seed: a challenge cannot be seeded`);
  }
}

/** A team labelled `synthetic` must be one the source knows is synthetic. */
function assertProven(team: PrivateTeamSpec, known: SyntheticTeamHashes): void {
  if (team.data_class === "synthetic" && !known.has(teamHash(team.team))) {
    throw new EpisodeError("a team labelled synthetic is not a known synthetic team");
  }
}

export interface EpisodeOptions {
  /** The player's own team, as they brought it. */
  team: StampedTeam;
  /** The opponent's team as the battle ran with it, for its class only: it is never stored. */
  opponent_team: StampedTeam;
  /** The synthetic teams there are (hashes); a `synthetic` label outside it is refused. */
  known_synthetic: SyntheticTeamHashes;
  behaviour_policy_id: string;
  /**
   * How the battle was collected, when it is known (ADR-009 §4). A `league` or
   * `evaluation` record carries the battle's own seed (`record.seed`); its
   * `opponent_team_data_class` is not the caller's to give: it is set from
   * `opponent_team`.
   */
  collection?: CollectionInput;
  /**
   * The lowest class the Episode may take (ADR-015 erratum E1 item 5). The Episode's class is the higher of both
   * teams' classes and this floor: a private run passes `private`, so every Episode it writes is private, also for
   * a game where both teams are synthetic. Absent, the class is the teams' alone, as before. A floor never lowers a class.
   * A floor above synthetic is stored in the `league` / `evaluation` collection record (`class_floor`), so `readEpisode` refuses
   * a stored Episode relabelled below it and the public loader refuses any Episode that carries one.
   */
  class_floor?: DataClass;
  /** The engine the Episode is read back on; absent, the live pin (`pinnedEngine`). A contract sample names its frozen engine. */
  engine?: Engine;
}

/**
 * What `episodeFromRecord` reads of a battle (ADR-032 §6): exactly these
 * fields, and no omniscient log or hidden verdict. A `BattleRecord` satisfies
 * it; so does the record `nativeEpisodeSource` builds from a native game.
 */
export type EpisodeSource = Pick<
  BattleRecord,
  "forfeit" | "team_hashes" | "seed" | "manifest" | "channels" | "choices" | "winner" | "turns"
> & { requests: Record<Player, Pick<BattleRecord["requests"][Player][number], "request_hash">[]> };

/**
 * A1: one player's Episode of a recorded battle. Only that player's channel,
 * requests and choices go in; A1 has no timer, so no decision carries a
 * deadline record.
 *
 * The class is the higher of BOTH teams' (ADR-008 §5): the stored channel
 * shows what the opponent revealed. Each team must hash to the entry the
 * battle ran with (`record.team_hashes`), and a `synthetic` label must be
 * proven by `known_synthetic`; anything else is refused.
 *
 * The Episode is read back through `readEpisode` before it is returned. `verify: false` skips that read-back, for a caller
 * that writes the Episode and verifies it once from its persisted bytes (`readEpisodeObserved`) before anything uses it.
 */
export async function episodeFromRecord(
  record: EpisodeSource,
  player: Player,
  { team, opponent_team, known_synthetic, behaviour_policy_id, collection, class_floor, engine }: EpisodeOptions,
  { verify = true }: { verify?: boolean } = {},
): Promise<Episode> {
  if (record.forfeit !== undefined) {
    throw new EpisodeError("a forfeited game is not an Episode: it is not training data");
  }
  const rival = player === "p1" ? "p2" : "p1";
  for (const [who, spec] of [[player, team], [rival, opponent_team]] as const) {
    if (teamHash(spec.team) !== record.team_hashes[who]) {
      throw new EpisodeError(`the team given for ${who} is not the one ${who} played the battle with`);
    }
    assertProven(spec, known_synthetic);
  }
  if (collection && collection.kind !== "sparring" && collection.seed !== record.seed) {
    throw new EpisodeError("the collection record's seed is not the seed the battle ran with");
  }
  const stored =
    collection && collection.kind !== "sparring"
      ? { ...collection, opponent_team_data_class: opponent_team.data_class, ...(class_floor === "private" ? { class_floor } : {}) }
      : collection;
  const data_class = higherClass(higherClass(team.data_class, opponent_team.data_class), class_floor ?? "synthetic");
  const decisions = record.choices
    .filter((choice) => choice.player === player)
    .map(({ request_seq, choice, refused }) => {
      const request = record.requests[player][request_seq - 1] as EpisodeSource["requests"][Player][number];
      return {
        identity: { request_seq, request_hash: request.request_hash },
        choice,
        ...(refused === undefined ? {} : { refused }),
        source_policy_id: behaviour_policy_id,
      };
    });
  // Read back through the reader, on a copy: the record stays the caller's.
  const candidate_rule = decisionWaiting({ player, channel: record.channels[player], decisions }).size === 0 ? {} : { candidate_rule: CANDIDATE_RULE };
  const built = {
    schema_version: 1,
    data_class,
    rights: rightsFor(data_class),
    provenance: { runtime: "A1", behaviour_policy_id, manifest: record.manifest, ...(stored && { collection: stored }), ...candidate_rule },
    player,
    team,
    channel: record.channels[player],
    decisions,
    result: { winner: record.winner, turns: record.turns },
  } as unknown as Episode;
  return verify ? await readEpisode(built, { known_synthetic, ...(engine === undefined ? {} : { engine }) }) : built;
}
