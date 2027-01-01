// The Episode source of a natively played game (ADR-032 §6, step L4).
//
// A `NativeGameRecord` is what the native loop spills per finished game: both
// seats' per-viewer lines, the choices submitted, per-decision rows and tensor
// digests. It has NO omniscient log and NO hidden verdict. `nativeEpisodeSource`
// turns it into the `EpisodeSource` that `episodeFromRecord` reads, so there is
// one Episode definition; every check here is against the pool and the lines.
import type { Json } from "./canonical-json.ts";
import type { PokemonSet } from "./engine.ts";
import type { Episode } from "./episode.ts";
import { episodeFromRecord, type EpisodeSource } from "./episode-io.ts";
import type { StateRowCounts, TrainingPool } from "./league-generation.ts";
import type { VersionManifest } from "./formats.ts";
import { playerChannel } from "./player-channel.ts";
import { decodeRequestShared } from "./request-shared.ts";
import { CANDIDATE_RULE } from "./waiting-switches.ts";
import type { ForfeitCause, Player } from "./runner.ts";
import { classFloor } from "./private-component.ts";
import { stampTeam, teamHash } from "./team-class.ts";
import { sheetRegimeOf } from "./team-sheet-binding.ts";

/** Per policy decision: the play-time feature rows and the digest of the encoder tensors. */
export interface NativeDecisionRecord {
  player: Player;
  request_seq: number;
  rows: Json | null;
  tensor_sha256: string;
  /** The SHA-256 of the JCS bytes of the opponent sheet block the decision was played over (a native loop whose encoder reads one). */
  sheet_sha256?: string;
}

export interface NativeGameRecord {
  plan_index: number;
  seed: string;
  attempt: number;
  ledger_hash: string;
  /** Index into the pool's teams, per seat. */
  team_indices: Record<Player, number>;
  /** Each seat's own lines, `|error|[Unavailable choice]` lines included. */
  channels: Record<Player, string[]>;
  /** `teamHash` of each set array the engine received. */
  team_hashes: Record<Player, string>;
  /** `request_hash` of each of the seat's requests, in order, as the loop recorded them. */
  request_hashes: Record<Player, string[]>;
  choices: { player: Player; request_seq: number; choice: string; refused?: string }[];
  decisions: NativeDecisionRecord[];
  winner: Player | null;
  turns: number;
  /** The state counts of the pair's feature rows in this game (`GameRow.feature_state`), when its feature set counts them. */
  feature_state?: StateRowCounts;
}

/**
 * A finished game whose record the thread that will write it has read and checked, and holds: here is what the play process decides from. The record
 * itself stays with that thread; `whole` reads it here too, for the few games a check looks at again.
 */
export interface HeldRecord extends Pick<NativeGameRecord, "plan_index" | "seed" | "attempt" | "ledger_hash" | "team_indices" | "winner" | "turns" | "feature_state"> {
  /** How many decisions it has. */
  decided: number;
  whole(): NativeGameRecord;
}

/** Whether the record is held elsewhere. */
export const isHeld = (record: NativeGameRecord | HeldRecord): record is HeldRecord => "whole" in record;

/** A native game whose seat forfeited (evaluation protocol D2): no record and no Episode, a scored loss with its cause, as `playOne` records it. */
export interface NativeForfeit {
  plan_index: number;
  loser: Player;
  winner: Player;
  cause: ForfeitCause;
  request_seq: number;
  detail: string;
  turns: number;
  /** As in a played game's record. */
  feature_state?: StateRowCounts;
}

/** Why a game was skipped: the player-view reader or the encoder had no place for what a Pokemon had shown (on Showdown: the worker's `encoder_capacity`). */
export const SKIP_READER_CAPACITY = "reader_capacity";
/** Why a native game was skipped: the native engine refused a candidate its own list offered as legal, so the game could not go on. */
export const SKIP_REFUSED_CHOICE = "refused_choice";
export const SKIP_CAUSES = [SKIP_READER_CAPACITY, SKIP_REFUSED_CHOICE] as const;
export type SkipCause = (typeof SKIP_CAUSES)[number];

/**
 * A native game the host skipped (`SKIP_CAUSES`, within the attempt's cap): no record, no Episode, no scored result and no training row.
 * It is neither played nor forfeited; the generation lists it as a `skipped` game and counts it by cause (`reader_capacity_skips`, `refused_choice_skips`).
 */
export interface NativeSkip {
  plan_index: number;
  skipped: SkipCause;
}

/** The most games an attempt of `planned` games may skip, whatever the causes: one in a hundred, rounded up, at least one. More than that is a defect, not an unusual game, and the attempt fails. */
export const skipCap = (planned: number): number => Math.max(1, Math.ceil(planned / 100));

/** The verified pool the plan drew from, and the run's version manifest. */
export interface NativePool {
  teams: readonly (readonly PokemonSet[])[];
  manifest: VersionManifest;
}

export type NativeRecordCode =
  | "bad_team_index"
  | "team_hash_mismatch"
  | "bad_channel"
  | "request_hash_mismatch"
  | "missing_request"
  | "bad_decision"
  | "bad_shape"
  | "older_candidate_list";

/** Fixed messages only: nothing of a team, a line or a hash is quoted. */
const MESSAGES: Record<NativeRecordCode, string> = {
  bad_team_index: "a seat's team index is not in the pool",
  team_hash_mismatch: "a seat's team hash is not the hash of the pool team the plan names",
  bad_channel: "a seat's channel is not a valid own channel",
  request_hash_mismatch: "the recorded request hashes are not those of the channel's request lines",
  missing_request: "a choice or decision names a request the channel does not hold",
  bad_decision: "a decision does not match a submitted choice of its seat",
  bad_shape: "the record is not shaped like a NativeGameRecord",
  older_candidate_list: "a forced switch was offered a Pokemon the seat's own waiting switch takes: the native engine's list does not apply the candidate rule",
};

/**
 * The candidate rule the pinned native engine's own lists apply, or `null` for none. A game in which the rule matters, played by an engine
 * without it, was chosen from a longer list than its Episode would name, so it is refused. It changes with the pin (the pin's test says so).
 */
export const NATIVE_CANDIDATE_RULE: typeof CANDIDATE_RULE | null = CANDIDATE_RULE;

export class NativeRecordError extends Error {
  override name = "NativeRecordError";
  readonly code: NativeRecordCode;
  constructor(code: NativeRecordCode) {
    super(MESSAGES[code]);
    this.code = code;
  }
}

type StampSets = Parameters<typeof stampTeam>[0];

const PLAYERS = ["p1", "p2"] as const;

const isPlayer = (value: unknown): value is Player => value === "p1" || value === "p2";
const isLines = (value: unknown): value is string[] => Array.isArray(value) && value.every((v) => typeof v === "string");

/** Spilled JSON is untrusted: refuse a shape the type promises but the bytes may not keep. */
function assertShape(record: NativeGameRecord): void {
  const ok =
    typeof record === "object" &&
    record !== null &&
    PLAYERS.every(
      (p) =>
        isLines(record.channels?.[p]) &&
        isLines(record.request_hashes?.[p]) &&
        typeof record.team_hashes?.[p] === "string" &&
        Number.isInteger(record.team_indices?.[p]),
    ) &&
    Array.isArray(record.choices) &&
    record.choices.every((c) => typeof c === "object" && c !== null && isPlayer(c.player)) &&
    Array.isArray(record.decisions) &&
    record.decisions.every((d) => typeof d === "object" && d !== null && isPlayer(d.player));
  if (!ok) throw new NativeRecordError("bad_shape");
}

export function nativeEpisodeSource(record: NativeGameRecord, pool: NativePool): EpisodeSource {
  assertShape(record);
  const regime = sheetRegimeOf(pool.manifest.showdown_commit, pool.manifest.format_id);
  const requests = { p1: [] as { request_hash: string }[], p2: [] as { request_hash: string }[] };
  for (const player of PLAYERS) {
    const team = pool.teams[record.team_indices[player]];
    if (team === undefined) throw new NativeRecordError("bad_team_index");
    if (teamHash(team) !== record.team_hashes[player]) throw new NativeRecordError("team_hash_mismatch");
    try {
      playerChannel({ schema_version: 1, data_class: "synthetic", player, lines: record.channels[player] }, regime);
    } catch {
      throw new NativeRecordError("bad_channel");
    }
    for (const line of record.channels[player]) {
      if (line.startsWith("|request|")) {
        requests[player].push({ request_hash: decodeRequestShared(line.slice("|request|".length)).request_hash });
      }
    }
    const recorded = record.request_hashes[player];
    if (recorded.length !== requests[player].length || recorded.some((hash, i) => hash !== requests[player][i]?.request_hash)) {
      throw new NativeRecordError("request_hash_mismatch");
    }
  }
  const submitted = new Set<string>();
  for (const { player, request_seq } of record.choices) {
    if (!Number.isInteger(request_seq) || request_seq < 1 || request_seq > requests[player].length) {
      throw new NativeRecordError("missing_request");
    }
    submitted.add(`${player}:${request_seq}`);
  }
  for (const { player, request_seq } of record.decisions) {
    if (!submitted.has(`${player}:${request_seq}`)) throw new NativeRecordError("bad_decision");
  }
  return {
    team_hashes: record.team_hashes,
    seed: record.seed,
    manifest: pool.manifest,
    channels: record.channels,
    choices: record.choices,
    requests,
    winner: record.winner,
    turns: record.turns,
  };
}

/**
 * One Episode per seat of a natively played game: `seatEpisodes`' definition (a league collection record with `run_id`, the
 * battle seed and the other seat's policy id, each seat classified by BOTH teams, which are stamped from the pool the plan
 * drew from) applied to the `EpisodeSource` of the record, so there is one Episode definition (ADR-032 section 6).
 * A game whose lists need a candidate rule the engine that played it does not apply (`candidate_rule`; null: it applies none) is refused.
 * `sides` names each seat's behaviour policy. A team outside `pool.known_synthetic` is stamped private.
 */
export async function nativeSeatEpisodes(
  record: NativeGameRecord,
  pool: TrainingPool,
  run_id: string,
  sides: Record<Player, string>,
  manifest: VersionManifest,
  { verify = true, candidate_rule = NATIVE_CANDIDATE_RULE }: { verify?: boolean; candidate_rule?: typeof CANDIDATE_RULE | null } = {},
): Promise<Episode[]> {
  const source = nativeEpisodeSource(record, { teams: pool.teams, manifest });
  const episodes: Episode[] = [];
  for (const player of PLAYERS) {
    const rival = player === "p1" ? "p2" : "p1";
    const episode = await episodeFromRecord(
      source,
      player,
      {
        team: stampTeam(pool.teams[record.team_indices[player]] as StampSets, pool.known_synthetic),
        opponent_team: stampTeam(pool.teams[record.team_indices[rival]] as StampSets, pool.known_synthetic),
        known_synthetic: pool.known_synthetic,
        behaviour_policy_id: sides[player],
        collection: { kind: "league", run_id, seed: record.seed, opponent_policy_id: sides[rival] },
        ...classFloor(pool),
      },
      { verify },
    );
    const needed = episode.provenance.candidate_rule;
    if (needed !== undefined && needed !== candidate_rule) throw new NativeRecordError("older_candidate_list");
    episodes.push(episode);
  }
  return episodes;
}
