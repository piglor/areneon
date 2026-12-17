import { ACTIVE_FORMAT } from "./active-regulation.ts";
import { createHash } from "node:crypto";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { actorRule, NoCandidateError } from "./actor-rule.ts";
import type { Engine, PokemonSet } from "./engine.ts";
import { resolveFormat, type VersionManifest } from "./formats.ts";
import type { FormatRulesRecord } from "./rules.ts";
import type { JsonObject, RequestPhase } from "./request.ts";
import {
  type Actor,
  type BattleRecord,
  declareReadsLegal,
  type Player,
  runBattle,
} from "./runner.ts";
import { battleClass, type SyntheticTeamHashes, teamHash } from "./team-class.ts";
import { importPaste, type TeamVerdict, validateTeam } from "./teams.ts";
import { readTeamVocabulary, TEAM_VOCABULARY_FILE, type TeamVocabulary } from "./team-vocabulary.ts";
import type { PlayerChannelLog } from "@areneon/schema/types/v1/player-channel-log.ts";

/** Sanitized request fixtures for the pinned engine (CC0, see fixtures/LICENSE). */
export const GOLDEN_DIR = fileURLToPath(
  new URL(`../../../fixtures/showdown/${ACTIVE_FORMAT}`, import.meta.url),
);
export const GOLDEN_FORMAT = ACTIVE_FORMAT;
export const GOLDEN_SEED = "sodium,000102030405060708090a0b0c0d0e0f";

export interface RequestFixture {
  provenance: string;
  manifest: VersionManifest;
  /** The embedded format rules record (ADR-007), so each fixture replays alone. */
  format_rules: FormatRulesRecord;
  seed: string;
  player: string;
  request_seq: number;
  request_hash: string;
  phase: RequestPhase;
  request: JsonObject;
}

export const GOLDEN_PHASES: Readonly<Record<string, RequestPhase>> = {
  "preview.request.json": "preview",
  "turn.request.json": "move",
  "force-switch.request.json": "forceSwitch",
};

/**
 * The golden team vocabulary, read from the committed export (`team-vocabulary.test.ts` holds the
 * file equal to a fresh export of the pinned engine, which takes seconds).
 */
export function goldenTeamVocabulary(): TeamVocabulary {
  return readTeamVocabulary(JSON.parse(readFileSync(join(GOLDEN_DIR, TEAM_VOCABULARY_FILE), "utf8")));
}

/** The synthetic team both sides bring. It is not a real competitive team. */
export function syntheticTeam(): PokemonSet[] {
  return JSON.parse(readFileSync(join(GOLDEN_DIR, "synthetic-team.json"), "utf8")) as PokemonSet[];
}

/** Let the engine pick: Showdown's own `default` choice is always legal. */
export const engineDefault: Actor = () => "default";

/**
 * Play the request's legal choice set by the shared actor rule (ADR-005 §1):
 * the first engine-judged candidate, else the first pending one. Throws
 * `NoCandidateError` only when the set is empty or missing.
 */
export const firstLegal: Actor = declareReadsLegal((request) => {
  if (request.legal === undefined) {
    throw new NoCandidateError(`${request.player}: request ${request.request_seq} has no legal choice set`);
  }
  return actorRule(request.legal);
}, true);

/** Replay the golden battle on `engine`. */
export function goldenBattle(engine: Engine): Promise<BattleRecord> {
  const team = syntheticTeam();
  return runBattle({
    engine,
    formatId: GOLDEN_FORMAT,
    seed: GOLDEN_SEED,
    teams: { p1: team, p2: team },
    actors: { p1: firstLegal, p2: firstLegal },
  });
}

export const GOLDEN_SUMMARY = "battle.summary.json";

const GOLDEN_BATTLE_PROVENANCE =
  "synthetic: Areneon golden battle, each side plays its first legal choice (ADR-006)";

/**
 * Capture-time provenance (ADR-007: fixtures record `rules_snapshot_hash`).
 * It sits apart from the compared fixtures because documentation-only rules
 * edits change it, and those must never force a golden recapture.
 */
export const GOLDEN_PROVENANCE = "capture.provenance.json";

export interface CaptureProvenance {
  rules_snapshot_hash: string;
}

export const captureProvenance = (record: BattleRecord): CaptureProvenance => ({
  rules_snapshot_hash: record.rules_snapshot_hash,
});

/**
 * Committed identity of the whole golden battle. A fresh process must
 * reproduce `omniscient_log_sha256` exactly; the log itself is not
 * committed because it carries both sides' hidden information.
 */
export interface BattleSummary {
  provenance: string;
  manifest: VersionManifest;
  /** The embedded format rules record (ADR-007). */
  format_rules: FormatRulesRecord;
  seed: string;
  winner: Player | null;
  turns: number;
  omniscient_log_sha256: string;
  choices: BattleRecord["choices"];
}

export function battleSummary(record: BattleRecord): BattleSummary {
  return {
    provenance: GOLDEN_BATTLE_PROVENANCE,
    manifest: record.manifest,
    format_rules: record.format_rules,
    seed: record.seed,
    winner: record.winner,
    turns: record.turns,
    omniscient_log_sha256: createHash("sha256")
      .update(record.omniscient_log.join("\n"))
      .digest("hex"),
    choices: record.choices,
  };
}

/** The first p1 request of each golden phase, keyed by fixture file name. */
export function goldenFixtures(record: BattleRecord): Record<string, RequestFixture> {
  const fixtures: Record<string, RequestFixture> = {};
  for (const [file, phase] of Object.entries(GOLDEN_PHASES)) {
    const found = record.requests.p1.find((request) => request.phase === phase);
    if (!found) throw new Error(`golden battle produced no p1 ${phase} request`);
    fixtures[file] = {
      provenance: GOLDEN_BATTLE_PROVENANCE,
      manifest: record.manifest,
      format_rules: record.format_rules,
      seed: record.seed,
      player: found.player,
      request_seq: found.request_seq,
      request_hash: found.request_hash,
      phase: found.phase,
      request: found.request,
    };
  }
  return fixtures;
}

/** The golden battle's per-player channels (ADR-008 §5 golden parsing), by file. */
export const GOLDEN_CHANNELS: Readonly<Record<string, Player>> = {
  "channels/p1.json": "p1",
  "channels/p2.json": "p2",
};

export interface ChannelFixture {
  provenance: string;
  manifest: VersionManifest;
  /** The embedded format rules record (ADR-007), so each fixture replays alone. */
  format_rules: FormatRulesRecord;
  seed: string;
  channel: PlayerChannelLog;
}

/** Each player's channel of the golden battle: player-perspective input only. */
export function goldenChannels(record: BattleRecord, known: SyntheticTeamHashes): Record<string, ChannelFixture> {
  const data_class = battleClass(record.team_hashes, known);
  const fixtures: Record<string, ChannelFixture> = {};
  for (const [file, player] of Object.entries(GOLDEN_CHANNELS)) {
    fixtures[file] = {
      provenance: GOLDEN_BATTLE_PROVENANCE,
      manifest: record.manifest,
      format_rules: record.format_rules,
      seed: record.seed,
      channel: { schema_version: 1, data_class, player, lines: record.channels[player] },
    };
  }
  return fixtures;
}

/**
 * The synthetic teams there are: the golden team and every committed paste
 * fixture (CC0, synthetic). Anything else is `private` (see `team-class.ts`).
 */
export function syntheticFixtureHashes(engine: Engine, golden: PokemonSet[] = syntheticTeam()): SyntheticTeamHashes {
  const sets = teamFixtureFiles().map((file) => importPaste(engine, readFileSync(join(TEAMS_DIR, file), "utf8")));
  return new Set([golden, ...sets].map(teamHash));
}

/** Sanitized PokePaste team fixtures and their committed validator log. */
export const TEAMS_DIR = fileURLToPath(
  new URL(`../../../fixtures/teams/${ACTIVE_FORMAT}`, import.meta.url),
);
export const TEAM_VERDICTS = "verdicts.json";

/** An illegal fixture names `reason`: text the validator's first problem must contain. */
export type TeamFixture =
  | { expect: "legal"; purpose: string }
  | { expect: "illegal"; purpose: string; reason: string };

export interface TeamFixtureManifest {
  provenance: string;
  license: string;
  format_id: string;
  fixtures: Record<string, TeamFixture>;
}

export function teamFixtureManifest(): TeamFixtureManifest {
  return JSON.parse(readFileSync(join(TEAMS_DIR, "manifest.json"), "utf8")) as TeamFixtureManifest;
}

/** Paste files present on disk, whether or not the manifest lists them. */
export function teamFixtureFiles(): string[] {
  return readdirSync(TEAMS_DIR)
    .filter((file) => file.endsWith(".txt"))
    .sort();
}

/** The committed validator log: every team fixture's verdict under one manifest. */
export interface TeamVerdictLog {
  manifest: VersionManifest;
  format_rules: FormatRulesRecord;
  verdicts: Record<string, TeamVerdict>;
}

/** The pinned validator's verdict on every team fixture, keyed by file. */
export function teamVerdicts(engine: Engine): TeamVerdictLog {
  const format = resolveFormat(engine, teamFixtureManifest().format_id);
  const verdicts: Record<string, TeamVerdict> = {};
  for (const file of teamFixtureFiles()) {
    const team = importPaste(engine, readFileSync(join(TEAMS_DIR, file), "utf8"));
    verdicts[file] = validateTeam(engine, format, team);
  }
  return { manifest: format.manifest, format_rules: format.rules, verdicts };
}
