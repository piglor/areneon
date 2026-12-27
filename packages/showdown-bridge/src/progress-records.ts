// The progress evaluation's two records (ADR-017 section 3): the
// ProgressEvaluationRecord of one generation and the ProgressGameRecord of one
// stored game. The schemas check the shape; the rules the contract profile
// cannot say (arithmetic, ordering, hashes) are checked here, and again by the
// Python reader (`areneon_ml.progress.records`).
//
// A progress record is a progress view only. It is never an Episode: the
// training loader refuses it by schema, and nothing here writes one.

import { createHash } from "node:crypto";
import { ajvFor } from "@areneon/schema/ajv";
import evaluationSchema from "@areneon/schema/contracts/v1/progress-evaluation-record.schema.json" with { type: "json" };
import evaluationSchemaV2 from "@areneon/schema/contracts/v1/progress-evaluation-record-2.schema.json" with { type: "json" };
import evaluationSchemaV3 from "@areneon/schema/contracts/v1/progress-evaluation-record-3.schema.json" with { type: "json" };
import gameSchemaV2 from "@areneon/schema/contracts/v1/progress-game-record-2.schema.json" with { type: "json" };
import gameSchema from "@areneon/schema/contracts/v1/progress-game-record.schema.json" with { type: "json" };
import type { ProgressEvaluationRecord } from "@areneon/schema/types/v1/progress-evaluation-record.ts";
import type { ProgressEvaluationRecordV2 } from "@areneon/schema/types/v1/progress-evaluation-record-2.ts";
import type { ProgressEvaluationRecordV3 } from "@areneon/schema/types/v1/progress-evaluation-record-3.ts";
import type { ProgressGameRecordV2 } from "@areneon/schema/types/v1/progress-game-record-2.ts";
import type { BaselineCounts, ProgressGameRecord, SearchCounts, SolveCounts } from "@areneon/schema/types/v1/progress-game-record.ts";
import { type Json, jcs } from "./canonical-json.ts";
import { sheetCountsProblem, sumSheetCounts } from "./sheet-counts.ts";
import { matchSuffix } from "./progress-modes.ts";
import { progressGameStreams } from "./progress-seed.ts";
import { teamHash } from "./team-class.ts";
import type { PokemonSet } from "./engine.ts";

export type { BaselineCounts, ProgressEvaluationRecord, ProgressEvaluationRecordV2, ProgressEvaluationRecordV3, ProgressGameRecord, ProgressGameRecordV2, SearchCounts, SolveCounts };
/** An evaluation that plays every pair from both seats: version 2 of a public run, version 3 of a run with real teams. */
export type PairedEvaluationRecord = ProgressEvaluationRecordV2 | ProgressEvaluationRecordV3;
/** A stored game: version 1 of a public run, version 2 of a run with real teams. */
export type StoredGameRecord = ProgressGameRecord | ProgressGameRecordV2;

/** The counts a damage-aware baseline seat reports per game (ADR-018 section 4), in the record's order. */
export const BASELINE_COUNT_KEYS = ["decisions", "preview_decisions", "scored_decisions", "queries", "probe_runs", "unsupported_queries", "reader_fallbacks", "assumed_set_fallbacks", "epsilon_plays"] as const;

/** Whether a policy id names the damage-aware baseline (`damage-aware@<commit>`). */
export const isDamageAware = (policyId: string): boolean => policyId.startsWith("damage-aware@");

/** The sums of per-game baseline counts, key by key. */
export function sumBaselineCounts(list: readonly BaselineCounts[]): BaselineCounts {
  const total = Object.fromEntries(BASELINE_COUNT_KEYS.map((key) => [key, 0])) as unknown as BaselineCounts;
  for (const counts of list) for (const key of BASELINE_COUNT_KEYS) total[key] += counts[key];
  // Written only above 0, so a run without refusals keeps the bytes it always had.
  const refused = list.reduce((sum, counts) => sum + (counts.probe_refusals ?? 0), 0);
  if (refused > 0) total.probe_refusals = refused;
  return total;
}

/** The numeric counts of a search policy's game, in the record's order (the keyed tables and `fallbacks`/`worlds_dropped` are apart). */
export const SEARCH_COUNT_KEYS = [
  "decisions",
  "searched_decisions",
  "worlds_asked",
  "worlds_built",
  "worlds_refused",
  "redraws",
  "legality_redraws",
  "worlds_scored",
  "turns",
  "wait_continuations",
  "leaf_queries",
  "leaf_memo_hits",
  "leaf_game_end",
  "leaf_hp_ko",
  "replies_max_damage",
  "replies_all_zero",
  "replies_uniform",
] as const;
/** Why a search decision was played by the pair, and the drops (the keys of the two closed sub-tables). */
export const SEARCH_FALLBACK_KEYS = ["team_preview", "forced_switch", "too_few_candidates", "clock_floor", "belief_refused", "below_min_valid"] as const;
export const SEARCH_DROP_KEYS = ["reply_model", "choice_refused"] as const;
/** The open-keyed tables of the counts, each a sorted list of `{key, count}`. */
export const SEARCH_TABLE_KEYS = ["refusals", "refusal_check_class", "belief_refusals", "resampled"] as const;
/** The fallback reasons the no-search control shares with the search (the others need a search to happen). */
export const CONTROL_FALLBACK_KEYS = ["team_preview", "forced_switch", "too_few_candidates"] as const;

type Entries = SearchCounts["refusals"];

function sumEntries(lists: readonly Entries[]): Entries {
  const total = new Map<string, number>();
  for (const list of lists) for (const { key, count } of list) total.set(key, (total.get(key) ?? 0) + count);
  return [...total.keys()].sort().map((key) => ({ key, count: total.get(key) as number }));
}

/** The sums of per-game search counts, key by key (the keyed tables merged, sorted by key). */
export function sumSearchCounts(list: readonly SearchCounts[]): SearchCounts {
  const total: Record<string, unknown> = {};
  for (const key of SEARCH_COUNT_KEYS) total[key] = list.reduce((sum, counts) => sum + counts[key], 0);
  total.fallbacks = Object.fromEntries(SEARCH_FALLBACK_KEYS.map((key) => [key, list.reduce((sum, counts) => sum + counts.fallbacks[key], 0)]));
  total.worlds_dropped = Object.fromEntries(SEARCH_DROP_KEYS.map((key) => [key, list.reduce((sum, counts) => sum + counts.worlds_dropped[key], 0)]));
  for (const key of SEARCH_TABLE_KEYS) total[key] = sumEntries(list.map((counts) => counts[key]));
  return total as unknown as SearchCounts;
}

/** The rules the profile cannot say about one search count record (a game's, or a sum of games'). */
export function checkSearchCounts(counts: SearchCounts, what: string): void {
  const fellBack = SEARCH_FALLBACK_KEYS.reduce((sum, key) => sum + counts.fallbacks[key], 0);
  if (counts.searched_decisions + fellBack > counts.decisions) fail(`${what}: searched and fallback decisions cannot exceed decisions`);
  if (counts.worlds_built + counts.worlds_refused > counts.worlds_asked) fail(`${what}: built and refused worlds cannot exceed worlds asked`);
  if (counts.worlds_scored > counts.worlds_built) fail(`${what}: scored worlds cannot exceed built worlds`);
  for (const key of SEARCH_TABLE_KEYS) if (!strictlyAscending(counts[key].map((entry) => entry.key))) fail(`${what}: ${key} must be sorted by key, each once`);
}

/** The no-search control searches nothing: no searched decision, no world, no turn, no leaf, and only the structural fallbacks. */
function checkControlCounts(counts: SearchCounts, what: string): void {
  checkSearchCounts(counts, what);
  const quiet = SEARCH_COUNT_KEYS.filter((key) => key !== "decisions").every((key) => counts[key] === 0);
  const fallbacksOnlyStructural = SEARCH_FALLBACK_KEYS.filter((key) => !(CONTROL_FALLBACK_KEYS as readonly string[]).includes(key)).every((key) => counts.fallbacks[key] === 0);
  const tablesEmpty = SEARCH_TABLE_KEYS.every((key) => counts[key].length === 0) && SEARCH_DROP_KEYS.every((key) => counts.worlds_dropped[key] === 0);
  if (!quiet || !fallbacksOnlyStructural || !tablesEmpty) fail(`${what}: the no-search control searches nothing: every count but decisions and the structural fallbacks is 0`);
}

/** The numeric counts of a Team Preview solver policy's game, in the record's order (`fallbacks`, `belief_refusals` and `payoff` are apart). */
export const SOLVE_COUNT_KEYS = ["decisions", "previews", "solved", "worlds_asked", "worlds_refused", "worlds_unstarted", "exploitability_ppm", "support_size"] as const;
/** Why a Team Preview was played by the pair (ADR-029 section 4): the keys of the closed `fallbacks` table. */
export const SOLVE_FALLBACK_KEYS = ["belief_refusal", "clock_floor", "engine_failure", "too_few_worlds", "worker_failure"] as const;
/** The payoff builder's counts (`PayoffCounts` of `preview-payoff.ts`), the keys of the closed `payoff` table. */
export const SOLVE_PAYOFF_KEYS = ["back_draws", "clamped", "clamped_high", "clamped_low", "engine_refusals", "entries", "entry_attempts", "game_end_entries", "missing_entries", "not_move_request", "preview_queries", "rollout_capped", "rollout_choices", "value_queries", "worlds_asked", "worlds_dropped", "worlds_used"] as const;

/** The sums of per-game solver counts, key by key (the belief refusals merged, sorted by key). */
export function sumSolveCounts(list: readonly SolveCounts[]): SolveCounts {
  const total: Record<string, unknown> = {};
  for (const key of SOLVE_COUNT_KEYS) total[key] = list.reduce((sum, counts) => sum + counts[key], 0);
  total.fallbacks = Object.fromEntries(SOLVE_FALLBACK_KEYS.map((key) => [key, list.reduce((sum, counts) => sum + counts.fallbacks[key], 0)]));
  total.payoff = Object.fromEntries(SOLVE_PAYOFF_KEYS.map((key) => [key, list.reduce((sum, counts) => sum + counts.payoff[key], 0)]));
  total.belief_refusals = sumEntries(list.map((counts) => counts.belief_refusals));
  return total as unknown as SolveCounts;
}

/** The rules the profile cannot say about one solver count record (a game's, or a sum of games'). */
export function checkSolveCounts(counts: SolveCounts, what: string): void {
  const fellBack = SOLVE_FALLBACK_KEYS.reduce((sum, key) => sum + counts.fallbacks[key], 0);
  if (counts.solved + fellBack > counts.previews) fail(`${what}: solved and fallback Team Previews cannot exceed Team Previews`);
  if (counts.previews > counts.decisions) fail(`${what}: Team Previews cannot exceed decisions`);
  if (counts.worlds_refused + counts.worlds_unstarted > counts.worlds_asked) fail(`${what}: refused and unstarted worlds cannot exceed worlds asked`);
  if (!strictlyAscending(counts.belief_refusals.map((entry) => entry.key))) fail(`${what}: belief_refusals must be sorted by key, each once`);
  if (counts.belief_refusals.reduce((sum, entry) => sum + entry.count, 0) > counts.fallbacks.belief_refusal) fail(`${what}: belief refusals cannot exceed the belief_refusal fallbacks`);
}

/** The no-solve control solves nothing: only the decisions and the Team Previews it answered are counted. */
function checkSolveControlCounts(counts: SolveCounts, what: string): void {
  checkSolveCounts(counts, what);
  const quiet = SOLVE_COUNT_KEYS.filter((key) => key !== "decisions" && key !== "previews").every((key) => counts[key] === 0);
  const silent = SOLVE_FALLBACK_KEYS.every((key) => counts.fallbacks[key] === 0) && SOLVE_PAYOFF_KEYS.every((key) => counts.payoff[key] === 0) && counts.belief_refusals.length === 0;
  if (!quiet || !silent) fail(`${what}: the no-solve control solves nothing: every count but decisions and previews is 0`);
}

export class ProgressRecordError extends Error {
  override name = "ProgressRecordError";
}

const sha256 = (text: string): string => createHash("sha256").update(text).digest("hex");
const validEvaluation = ajvFor("contract").compile(evaluationSchema);
const validEvaluationV2 = ajvFor("contract").compile(evaluationSchemaV2);
const validEvaluationV3 = ajvFor("contract").compile(evaluationSchemaV3);
const validGame = ajvFor("contract").compile(gameSchema);
const validGameV2 = ajvFor("contract").compile(gameSchemaV2);

/** SHA-256 of a record's JCS bytes: the hash a record is named by. */
export const progressRecordHash = (record: ProgressEvaluationRecord | PairedEvaluationRecord | StoredGameRecord): string => sha256(jcs(record as unknown as Json));

/** SHA-256 of the JCS bytes of the omniscient log's lines, as a JSON array of strings. */
export const omniscientLogHash = (lines: readonly string[]): string => sha256(jcs(lines as unknown as Json));

type Match = ProgressEvaluationRecord["matches"][number];
type Row = ProgressEvaluationRecord["games"][number];

const fail = (message: string): never => {
  throw new ProgressRecordError(message);
};
const strictlyAscending = (values: readonly string[]): boolean => values.every((value, index) => index === 0 || value > (values[index - 1] as string));

/** What a match's game rows say, counted from the candidate's side: the numbers the match must carry. */
export function tallyRows(rows: readonly Pick<Row, "outcome">[], maxTurns: number): Pick<Match, "wins" | "ties" | "losses" | "turn_cap_ties" | "turns_total" | "forfeits"> {
  const count = { wins: 0, ties: 0, losses: 0, turn_cap_ties: 0, turns_total: 0 };
  const forfeits = new Map<string, Match["forfeits"][number]>();
  for (const { outcome } of rows) {
    count.turns_total += outcome.turns;
    if (outcome.kind === "forfeit") {
      // The loser's side is the forfeiting side; the other side wins.
      count[outcome.loser === "candidate" ? "losses" : "wins"]++;
      const key = `${outcome.loser}\u0000${outcome.cause}`;
      const found = forfeits.get(key) ?? { side: outcome.loser, cause: outcome.cause, count: 0 };
      found.count++;
      forfeits.set(key, found);
    } else {
      count[{ candidate: "wins", opponent: "losses", tie: "ties" }[outcome.winner] as "wins" | "losses" | "ties"]++;
      count.turn_cap_ties += Number(outcome.winner === "tie" && outcome.turns > maxTurns);
    }
  }
  return { ...count, forfeits: [...forfeits.keys()].sort().map((key) => forfeits.get(key) as Match["forfeits"][number]) };
}

/** The rules the profile cannot say about one baseline count record (a game's, or a sum of games'). */
function checkBaselineCounts(counts: BaselineCounts, what: string): void {
  if (counts.probe_runs > counts.queries || counts.unsupported_queries > counts.queries || (counts.probe_refusals ?? 0) > counts.queries) fail(`${what}: probe runs, unsupported queries and probe refusals cannot exceed queries`);
  if (counts.preview_decisions + counts.scored_decisions > counts.decisions) fail(`${what}: preview and scored decisions cannot exceed decisions`);
}

/** A match's numbers against its rows. */
function recount(match: Match, rows: readonly Pick<Row, "outcome">[], maxTurns: number): void {
  const found = tallyRows(rows, maxTurns);
  if (match.wins !== found.wins || match.ties !== found.ties || match.losses !== found.losses) fail(`${match.match_id}: wins, ties and losses must equal the game rows`);
  if (match.turn_cap_ties !== found.turn_cap_ties) fail(`${match.match_id}: turn_cap_ties must equal the tied games that ran past max_turns`);
  if (match.turns_total !== found.turns_total) fail(`${match.match_id}: turns_total must equal the sum of the game rows' turns`);
  const listed = match.forfeits.map((f) => `${f.side}\u0000${f.cause}`);
  if (!strictlyAscending(listed)) fail(`${match.match_id}: forfeits must be sorted by side then cause, each pair once`);
  if (jcs(match.forfeits as unknown as Json) !== jcs(found.forfeits as unknown as Json)) fail(`${match.match_id}: forfeits must equal the forfeited game rows`);
}

/** Read a ProgressEvaluationRecord: the schema, then the arithmetic, order and completeness rules. */
export function readProgressEvaluationRecord(value: unknown): ProgressEvaluationRecord {
  if (!validEvaluation(value)) throw new ProgressRecordError(`invalid ProgressEvaluationRecord: ${JSON.stringify(validEvaluation.errors)}`);
  const record = structuredClone(value) as unknown as ProgressEvaluationRecord;
  const { plan, matches, games } = record;
  if (record.teams.pairs_used !== plan.games_per_match) fail("teams.pairs_used must equal plan.games_per_match");
  if (plan.recorded_games_per_match > plan.games_per_match) fail("recorded_games_per_match must not exceed games_per_match");
  const ids = matches.map((match) => match.match_id);
  if (!strictlyAscending(ids)) fail("matches must be sorted by match_id, each once");
  const rowsOf = new Map<string, Row[]>(ids.map((id) => [id, []]));
  for (const row of games) {
    const rows = rowsOf.get(row.match_id);
    if (rows === undefined) return fail(`a game row names the unknown match ${row.match_id}`);
    rows.push(row);
  }
  const flat = ids.flatMap((id) => rowsOf.get(id) as Row[]);
  if (flat.some((row, index) => row !== games[index])) fail("game rows must be in match then game order");
  for (const match of matches) {
    const rows = rowsOf.get(match.match_id) as Row[];
    if (match.games !== plan.games_per_match) fail(`${match.match_id}: games must equal plan.games_per_match`);
    if (match.wins + match.ties + match.losses !== match.games) fail(`${match.match_id}: wins + ties + losses must equal games`);
    if (rows.length !== match.games) fail(`${match.match_id}: there must be one game row per game`);
    rows.forEach((row, index) => {
      if (row.game !== index || row.pair !== index) fail(`${match.match_id}: game rows must run 0..games-1 with pair equal to the game`);
      if (row.candidate_seat !== (index % 2 === 0 ? "p1" : "p2")) fail(`${match.match_id}: the candidate sits on p1 for an even game and p2 for an odd one`);
    });
    recount(match, rows, plan.max_turns);
    if (!strictlyAscending(match.game_record_hashes)) fail(`${match.match_id}: game_record_hashes must be sorted, each once`);
    if (match.game_record_hashes.length !== plan.recorded_games_per_match) fail(`${match.match_id}: game_record_hashes must number recorded_games_per_match`);
  }
  return record;
}

type RowV2 = ProgressEvaluationRecordV2["games"][number];

/**
 * Read a ProgressEvaluationRecordV2 (ADR-017 erratum E2): every pair is played twice, so a match of n pairs has 2n
 * games, game g is pair g >> 1 and the candidate sits on p1 for an even g and p2 for an odd one. Anchor matches
 * are named anchor-g<A>-<mode> and play an earlier generation; a cross-run match is named run-<mode> and plays
 * another run's frozen pair (a different run key).
 */
export function readProgressEvaluationRecordV2(value: unknown): ProgressEvaluationRecordV2 {
  if (!validEvaluationV2(value)) throw new ProgressRecordError(`invalid ProgressEvaluationRecordV2: ${JSON.stringify(validEvaluationV2.errors)}`);
  const record = structuredClone(value) as unknown as ProgressEvaluationRecordV2;
  checkPairedEvaluation(record);
  return record;
}

/** Read a ProgressEvaluationRecordV3: version 2 of a run that trains on real teams. Its rules are the same; no reader of public records accepts it. */
export function readProgressEvaluationRecordV3(value: unknown): ProgressEvaluationRecordV3 {
  if (!validEvaluationV3(value)) throw new ProgressRecordError(`invalid ProgressEvaluationRecordV3: ${JSON.stringify(validEvaluationV3.errors)}`);
  const record = structuredClone(value) as unknown as ProgressEvaluationRecordV3;
  checkPairedEvaluation(record);
  return record;
}

function checkPairedEvaluation(record: PairedEvaluationRecord): void {
  const { plan, matches, games } = record;
  const anchored = matches.some((match) => match.opponent.kind === "anchor");
  const anchorGames = plan.anchor_games_per_match;
  if (anchored !== (anchorGames !== undefined)) fail("plan.anchor_games_per_match is present exactly when the record has anchor matches");
  const runGames = plan.run_games_per_match;
  if (matches.some((match) => match.opponent.kind === "run") !== (runGames !== undefined)) fail("plan.run_games_per_match is present exactly when the record has cross-run matches");
  if (plan.games_per_match % 2 !== 0 || (anchorGames ?? 0) % 2 !== 0 || (runGames ?? 0) % 2 !== 0) fail("games_per_match, anchor_games_per_match and run_games_per_match must be even: every pair is played from both seats");
  if (record.teams.pairs_used !== Math.max(plan.games_per_match, anchorGames ?? 0, runGames ?? 0) / 2) fail("teams.pairs_used must be half the largest games_per_match, anchor_games_per_match or run_games_per_match");
  if (record.teams.evaluation_dataset_hash === record.teams.dataset_hash) fail("teams.evaluation_dataset_hash must differ from teams.dataset_hash: absent means the run's own dataset");
  if (plan.recorded_games_per_match > plan.games_per_match) fail("recorded_games_per_match must not exceed games_per_match");
  if (plan.evaluation_key === record.run_id) fail("plan.evaluation_key must differ from run_id: absent means the run key keys the plan");
  const ids = matches.map((match) => match.match_id);
  if (!strictlyAscending(ids)) fail("matches must be sorted by match_id, each once");
  const rowsOf = new Map<string, RowV2[]>(ids.map((id) => [id, []]));
  for (const row of games) {
    const rows = rowsOf.get(row.match_id);
    if (rows === undefined) return fail(`a game row names the unknown match ${row.match_id}`);
    rows.push(row);
  }
  if (new Set(matches.map((match) => match.candidate_preview === undefined)).size > 1) fail("a Preview ablation record holds ablation matches only");
  if (new Set(matches.map((match) => match.search === undefined)).size > 1) fail("a search record holds search matches only: the search candidate is evaluated alone");
  if (new Set(matches.map((match) => match.solve === undefined)).size > 1) fail("a solver record holds solver matches only: the Team Preview solver candidate is evaluated alone");
  if (matches.some((match) => match.solve !== undefined) && matches.some((match) => match.search !== undefined)) fail("a record holds search matches or solver matches, never both");
  if (matches.some((match) => match.solve !== undefined) !== (plan.preview_solve_budget_ms !== undefined)) fail("plan.preview_solve_budget_ms is present exactly when the record has solver matches");
  if (plan.preview_solve_budget_ms !== undefined && plan.preview_solve_budget_ms < plan.latency_budget_ms.preview_ms) fail("plan.preview_solve_budget_ms is the Team Preview budget the games ran with: at least latency_budget_ms.preview_ms");
  checkGameManifests(record);
  const flat = ids.flatMap((id) => rowsOf.get(id) as RowV2[]);
  if (flat.some((row, index) => row !== games[index])) fail("game rows must be in match then game order");
  const identities = new Set<string>();
  const searchIdentities = new Set<string>();
  const solveIdentities = new Set<string>();
  for (const match of matches) {
    const rows = rowsOf.get(match.match_id) as RowV2[];
    const searched = match.search !== undefined;
    // A search candidate's matches carry the prefix `search-`; the rest of the id is the usual opponent-and-mode name.
    const solved = match.solve !== undefined;
    // An open-sheet match (ADR-027 section 5a) is named open-<its closed twin's name>.
    const opened = checkTeamSheetsOfMatch(match);
    const bare = opened ? match.match_id.slice(OPEN_PREFIX.length) : match.match_id.startsWith(ORACLE_PREFIX) ? match.match_id.slice(ORACLE_PREFIX.length) : match.match_id;
    const name = searched ? bare.slice("search-".length) : solved ? bare.slice("psolve-".length) : bare;
    if (searched !== bare.startsWith("search-")) fail(`${match.match_id}: a match is named search-<opponent>-<mode> exactly when it carries search counts`);
    if (solved !== bare.startsWith("psolve-")) fail(`${match.match_id}: a match is named psolve-<opponent>-<mode> exactly when it carries solver counts`);
    checkSheetSourceOfMatch(match, opened);
    checkSearchOfMatch(match, rows, searchIdentities);
    checkSolveOfMatch(match, rows, solveIdentities);
    checkSheetOfMatch(match, rows);
    // An extra play mode (ADR-023 section 1, #1044): a sample at a declared temperature and/or threshold, against a scripted
    // baseline or another run's pair (both sides in the mode), named <opponent>-sample[-t<ppm>][-th<ppm>].
    const declared = match.temperature_ppm !== undefined || match.truncation !== undefined;
    const suffix = matchSuffix({ ...(match.temperature_ppm === undefined ? {} : { temperature_ppm: match.temperature_ppm }), ...(match.truncation === undefined ? {} : { truncation: match.truncation }) });
    if (declared) {
      if (match.mode !== "sample") fail(`${match.match_id}: a temperature or a truncation applies to a sample match only`);
      if (match.opponent.kind !== "baseline" && match.opponent.kind !== "run") fail(`${match.match_id}: an extra play mode is played against a scripted baseline or another run's pair`);
      if (searched || solved || match.candidate_preview !== undefined) fail(`${match.match_id}: an extra play mode is not a search, solver or ablation match`);
      if (!name.endsWith(`-sample${suffix}`)) fail(`${match.match_id}: a match with play settings is named <opponent>-sample[-t<ppm>][-th<ppm>]`);
    } else if (/-sample-(?:t|th)\d+(?:-th\d+)?$/.test(name)) fail(`${match.match_id}: a match named for play settings carries them`);
    const preview = match.candidate_preview;
    if (preview !== undefined) {
      // A Preview ablation match (ticket #940): a baseline opponent, named preview-<variant>-<baseline>-<mode>.
      if (match.mode !== "argmax") fail(`${match.match_id}: an ablation match is played in argmax`);
      if (match.opponent.kind !== "baseline") fail(`${match.match_id}: an ablation match plays a scripted baseline`);
      const variant = preview.kind === "generation" ? `g${preview.generation}` : preview.kind;
      if (preview.kind === "generation" && preview.generation >= record.generation) fail(`${match.match_id}: an ablation Preview comes from an earlier generation`);
      if (match.match_id !== `preview-${variant}-${match.opponent.policy_id.split("@")[0] as string}-${match.mode}`) fail(`${match.match_id}: an ablation match is named preview-<variant>-<baseline>-<mode>`);
    }
    const anchor = match.opponent.kind === "anchor" ? match.opponent : undefined;
    if (anchor !== undefined && (anchor.generation >= record.generation || name !== `anchor-g${anchor.generation}-${match.mode}`)) fail(`${match.match_id}: an anchor match is named anchor-g<generation>-<mode> and plays an earlier generation`);
    const cross = match.opponent.kind === "run" ? match.opponent : undefined;
    if (cross !== undefined && (cross.run_id === record.run_id || name !== `run-${match.mode}${suffix}`)) fail(`${match.match_id}: a cross-run match is named run-<mode> and plays another run's pair`);
    const expectedGames = cross !== undefined ? (runGames as number) : anchor !== undefined ? (anchorGames as number) : plan.games_per_match;
    if (match.games !== expectedGames) fail(`${match.match_id}: games must equal ${cross !== undefined ? "plan.run_games_per_match" : anchor === undefined ? "plan.games_per_match" : "plan.anchor_games_per_match"}`);
    if (match.wins + match.ties + match.losses !== match.games) fail(`${match.match_id}: wins + ties + losses must equal games`);
    if (rows.length !== match.games) fail(`${match.match_id}: there must be one game row per game`);
    rows.forEach((row, index) => {
      if (row.game !== index || row.pair !== index >> 1) fail(`${match.match_id}: game rows must run 0..games-1 with pair equal to the game divided by two`);
      if (row.candidate_seat !== (index % 2 === 0 ? "p1" : "p2")) fail(`${match.match_id}: the candidate sits on p1 for an even game and p2 for an odd one`);
    });
    recount(match as unknown as Match, rows, plan.max_turns);
    checkBaselineOfMatch(match, rows, identities);
    if (!strictlyAscending(match.game_record_hashes)) fail(`${match.match_id}: game_record_hashes must be sorted, each once`);
    if (match.game_record_hashes.length !== Math.min(plan.recorded_games_per_match, match.games)) fail(`${match.match_id}: game_record_hashes must number recorded_games_per_match`);
  }
  if (identities.size > 1) fail("every damage-aware match of a record must carry one baseline identity hash");
  if (searchIdentities.size > 1) fail("every search match of a record must carry one search identity hash");
  if (solveIdentities.size > 1) fail("every solver match of a record must carry one solver identity hash");
}

type MatchV2 = ProgressEvaluationRecordV2["matches"][number];

/** The prefix of an open-sheet match's id (ADR-027 section 5a, ADR-017 erratum E4). */
export const OPEN_PREFIX = "open-";
/** The prefix of an oracle-sheet match's id (the E2 diagnostic, ADR-027 section 7). */
export const ORACLE_PREFIX = "oracle-";
/** What every record and page of an oracle-sheet match says. */
export const ORACLE_NOTICE = "oracle sheet: hidden information, diagnostic only, never a result" as const;

/**
 * A match's `team_sheets` (ADR-027 section 5a): absent means closed and the writer never states it; an open match is named
 * open-<name>, plays a scripted baseline or another run's pair (the opponents that are the same in both formats), and is no
 * search, solver or ablation match. Returns whether the match is open.
 */
function checkTeamSheetsOfMatch(match: MatchV2): boolean {
  if (match.team_sheets === "closed") fail(`${match.match_id}: team_sheets is absent for a closed match, never stated`);
  const open = match.team_sheets === "open";
  if (open !== match.match_id.startsWith(OPEN_PREFIX)) fail(`${match.match_id}: a match is named open-<name> exactly when it carries team_sheets: open`);
  if (!open) return false;
  if (match.opponent.kind !== "baseline" && match.opponent.kind !== "run") fail(`${match.match_id}: an open-sheet match plays a scripted baseline or another run's pair`);
  if (match.search !== undefined || match.solve !== undefined || match.candidate_preview !== undefined) fail(`${match.match_id}: an open-sheet match is not a search, solver or ablation match`);
  return true;
}

/**
 * The block source of a match (ADR-027 sections 5, 5a and 7): `sheet_source` names it and is present only with `sheet` counts; an
 * open match's is `engine-sheet`, a closed one's `belief` or `revealed-only`. An oracle match (`oracle-<name>`, the E2 diagnostic) is
 * closed (its name cannot also be open-<name>), plays a scripted baseline or another run's pair, carries `oracle-diagnostic` and
 * the notice, and no other match carries either. A closed match of an older record may state no source.
 */
function checkSheetSourceOfMatch(match: MatchV2, open: boolean): void {
  const oracle = match.match_id.startsWith(ORACLE_PREFIX);
  if (match.sheet_source !== undefined && match.sheet === undefined) fail(`${match.match_id}: sheet_source is present only with sheet counts`);
  if ((match.diagnostic !== undefined) !== oracle) fail(`${match.match_id}: the oracle notice is present exactly on an oracle-<name> match`);
  const kind = match.sheet_source?.kind;
  if (oracle) {
    if (match.opponent.kind !== "baseline" && match.opponent.kind !== "run") fail(`${match.match_id}: an oracle match plays a scripted baseline or another run's pair`);
    if (match.search !== undefined || match.solve !== undefined || match.candidate_preview !== undefined) fail(`${match.match_id}: an oracle match is not a search, solver or ablation match`);
    if (match.sheet === undefined || kind !== "oracle-diagnostic") fail(`${match.match_id}: an oracle match carries sheet counts of source oracle-diagnostic`);
    return;
  }
  if (kind === "oracle-diagnostic") fail(`${match.match_id}: only an oracle-<name> match carries the oracle-diagnostic source`);
  if (open && match.sheet !== undefined && kind !== "engine-sheet") fail(`${match.match_id}: an open-sheet match with sheet counts names its source engine-sheet`);
  if (!open && kind === "engine-sheet") fail(`${match.match_id}: only an open-sheet match carries the engine-sheet source`);
}

/**
 * ADR-027 section 5a: a record with open matches keeps the closed manifest in `version_manifest` and lists the manifests of its
 * games in `game_manifests` (exactly the closed one and the open format's, sorted by JCS bytes, one commit and regulation); a
 * record without open matches has none.
 */
function checkGameManifests(record: PairedEvaluationRecord): void {
  const given = record.game_manifests;
  const opened = record.matches.some((match) => match.team_sheets === "open");
  if (opened !== (given !== undefined)) fail("game_manifests is present exactly when the record has open-sheet matches");
  if (given === undefined) return;
  const keys = given.map((manifest) => jcs(manifest as unknown as Json));
  if (!strictlyAscending(keys)) fail("game_manifests must be sorted by their JCS bytes, each once");
  if (!keys.includes(jcs(record.version_manifest as unknown as Json))) fail("version_manifest must be one of game_manifests");
  const [a, b] = given as [(typeof given)[number], (typeof given)[number]];
  if (a.format_id === b.format_id) fail("game_manifests must hold two formats: the closed one and the open one");
  if (a.showdown_commit !== b.showdown_commit || a.regulation !== b.regulation) fail("game_manifests must share one engine commit and one regulation");
}

/**
 * ADR-018 sections 4 and 5: a match against the damage-aware baseline carries its identity hash and the sum of its
 * rows' per-game counts; no other match carries either. The counts recompute from the rows.
 */
function checkBaselineOfMatch(match: MatchV2, rows: readonly RowV2[], identities: Set<string>): void {
  const damage = match.opponent.kind === "baseline" && isDamageAware(match.opponent.policy_id);
  if (!damage) {
    if (match.baseline !== undefined || rows.some((row) => row.baseline_counts !== undefined)) fail(`${match.match_id}: only a damage-aware match carries baseline counts`);
    return;
  }
  if (match.baseline === undefined || rows.some((row) => row.baseline_counts === undefined)) fail(`${match.match_id}: a damage-aware match carries baseline counts in its summary and in every game row`);
  const found = match.baseline as NonNullable<MatchV2["baseline"]>;
  identities.add(found.identity_hash);
  const perGame = rows.map((row) => row.baseline_counts as BaselineCounts);
  perGame.forEach((counts, index) => checkBaselineCounts(counts, `${match.match_id} game ${index}`));
  if (jcs(found.counts as unknown as Json) !== jcs(sumBaselineCounts(perGame) as unknown as Json)) fail(`${match.match_id}: baseline.counts must be the sum of the game rows' counts`);
}

/**
 * ADR-025 erratum E4 point 5: a match of a pair that reads `opponent_sheet` carries the candidate seat's block counts summed in its
 * summary and in every game row, and no other match carries any; each counts object follows its rules and the match's recompute from the rows.
 */
function checkSheetOfMatch(match: MatchV2, rows: readonly RowV2[]): void {
  const given = rows.filter((row) => row.sheet !== undefined);
  if (match.sheet === undefined) {
    if (given.length > 0) fail(`${match.match_id}: only a match with sheet counts in its summary carries them in its game rows`);
    return;
  }
  if (given.length !== rows.length) fail(`${match.match_id}: a match with sheet counts carries them in every game row`);
  for (const counts of [match.sheet, ...given.map((row) => row.sheet as NonNullable<RowV2["sheet"]>)]) {
    const problem = sheetCountsProblem(counts);
    if (problem !== null) fail(`${match.match_id}: sheet: ${problem}`);
  }
  if (jcs(match.sheet as unknown as Json) !== jcs(sumSheetCounts(given.map((row) => row.sheet as NonNullable<RowV2["sheet"]>)) as unknown as Json)) fail(`${match.match_id}: sheet must be the sum of the game rows' counts`);
}

/**
 * ADR-026 section 5: a match of a search candidate (`search-<opponent>-<mode>`) carries the search identity hash and the sum of
 * its rows' per-game counts; against the self-no-search control, which is the same pair without search, the control's counts too
 * (searched decisions 0). No other match carries either; the sums recompute from the rows.
 */
function checkSearchOfMatch(match: MatchV2, rows: readonly RowV2[], identities: Set<string>): void {
  const control = match.opponent.kind === "self-no-search";
  if (match.search === undefined) {
    if (control || match.opponent_search !== undefined || rows.some((row) => row.search !== undefined || row.opponent_search !== undefined)) fail(`${match.match_id}: only a search match carries search counts, and the self-no-search control belongs to one`);
    return;
  }
  if (match.candidate_preview !== undefined) fail(`${match.match_id}: a search match has no Preview variant`);
  if (rows.some((row) => row.search === undefined)) fail(`${match.match_id}: a search match carries search counts in its summary and in every game row`);
  identities.add(match.search.identity_hash);
  const perGame = rows.map((row) => row.search as SearchCounts);
  perGame.forEach((counts, index) => checkSearchCounts(counts, `${match.match_id} game ${index}`));
  if (jcs(match.search.counts as unknown as Json) !== jcs(sumSearchCounts(perGame) as unknown as Json)) fail(`${match.match_id}: search.counts must be the sum of the game rows' counts`);
  if (!control) {
    if (match.opponent_search !== undefined || rows.some((row) => row.opponent_search !== undefined)) fail(`${match.match_id}: only a self-no-search match carries the control's counts`);
    return;
  }
  const opponent = match.opponent as Extract<MatchV2["opponent"], { kind: "self-no-search" }>;
  if (opponent.mode !== match.mode) fail(`${match.match_id}: the control plays the pair in the match's mode`);
  if (match.opponent_search === undefined || rows.some((row) => row.opponent_search === undefined)) fail(`${match.match_id}: a self-no-search match carries the control's counts in its summary and in every game row`);
  const found = match.opponent_search as NonNullable<MatchV2["opponent_search"]>;
  if (found.identity_hash !== match.search.identity_hash) fail(`${match.match_id}: the control's identity hash is the search policy's it belongs to`);
  const control_per_game = rows.map((row) => row.opponent_search as SearchCounts);
  control_per_game.forEach((counts, index) => checkControlCounts(counts, `${match.match_id} game ${index} control`));
  if (jcs(found.counts as unknown as Json) !== jcs(sumSearchCounts(control_per_game) as unknown as Json)) fail(`${match.match_id}: opponent_search.counts must be the sum of the game rows' counts`);
}

/**
 * ADR-029 section 8: a match of a Team Preview solver candidate (`psolve-<opponent>-<mode>`) carries the solver identity hash and
 * the sum of its rows' per-game counts; against the self-no-solve control, which is the same pair without the solver, the control's
 * counts too (solved 0). No other match carries either; the sums recompute from the rows.
 */
function checkSolveOfMatch(match: MatchV2, rows: readonly RowV2[], identities: Set<string>): void {
  const control = match.opponent.kind === "self-no-solve";
  if (match.solve === undefined) {
    if (control || match.opponent_solve !== undefined || rows.some((row) => row.solve !== undefined || row.opponent_solve !== undefined)) fail(`${match.match_id}: only a solver match carries solver counts, and the self-no-solve control belongs to one`);
    return;
  }
  if (match.candidate_preview !== undefined || match.search !== undefined) fail(`${match.match_id}: a solver match has no Preview variant and no search`);
  if (rows.some((row) => row.solve === undefined)) fail(`${match.match_id}: a solver match carries solver counts in its summary and in every game row`);
  identities.add(match.solve.identity_hash);
  const perGame = rows.map((row) => row.solve as SolveCounts);
  perGame.forEach((counts, index) => checkSolveCounts(counts, `${match.match_id} game ${index}`));
  if (jcs(match.solve.counts as unknown as Json) !== jcs(sumSolveCounts(perGame) as unknown as Json)) fail(`${match.match_id}: solve.counts must be the sum of the game rows' counts`);
  if (!control) {
    if (match.opponent_solve !== undefined || rows.some((row) => row.opponent_solve !== undefined)) fail(`${match.match_id}: only a self-no-solve match carries the control's counts`);
    return;
  }
  const opponent = match.opponent as Extract<MatchV2["opponent"], { kind: "self-no-solve" }>;
  if (opponent.mode !== match.mode) fail(`${match.match_id}: the control plays the pair in the match's mode`);
  if (match.opponent_solve === undefined || rows.some((row) => row.opponent_solve === undefined)) fail(`${match.match_id}: a self-no-solve match carries the control's counts in its summary and in every game row`);
  const found = match.opponent_solve as NonNullable<MatchV2["opponent_solve"]>;
  if (found.identity_hash !== match.solve.identity_hash) fail(`${match.match_id}: the control's identity hash is the solver policy's it belongs to`);
  const controlPerGame = rows.map((row) => row.opponent_solve as SolveCounts);
  controlPerGame.forEach((counts, index) => checkSolveControlCounts(counts, `${match.match_id} game ${index} control`));
  if (jcs(found.counts as unknown as Json) !== jcs(sumSolveCounts(controlPerGame) as unknown as Json)) fail(`${match.match_id}: opponent_solve.counts must be the sum of the game rows' counts`);
}

type Outcome = ProgressGameRecord["outcome"];

/** Read a ProgressGameRecord: the schema, then the rules; `chosen` is among its candidates and every hash recomputes. */
export function readProgressGameRecord(value: unknown): ProgressGameRecord {
  if (!validGame(value)) throw new ProgressRecordError(`invalid ProgressGameRecord: ${JSON.stringify(validGame.errors)}`);
  const record = structuredClone(value) as unknown as ProgressGameRecord;
  checkStoredGame(record);
  return record;
}

/** Read a ProgressGameRecordV2: version 1 of a run that trains on real teams, under the same rules. */
export function readProgressGameRecordV2(value: unknown): ProgressGameRecordV2 {
  if (!validGameV2(value)) throw new ProgressRecordError(`invalid ProgressGameRecordV2: ${JSON.stringify(validGameV2.errors)}`);
  const record = structuredClone(value) as unknown as ProgressGameRecordV2;
  checkStoredGame(record);
  return record;
}

function checkStoredGame(record: StoredGameRecord): void {
  for (const decision of record.decisions) {
    if (!decision.candidates.some((candidate) => candidate.choice === decision.chosen)) {
      fail(`the choice of ${decision.player} at request ${decision.request_seq} is not among its candidates`);
    }
  }
  for (const seat of ["p1", "p2"] as const) {
    if (teamHash(record.teams[seat].team as unknown as PokemonSet[]) !== record.teams[seat].team_hash) fail(`the team hash of ${seat} does not recompute`);
  }
  if (omniscientLogHash(record.omniscient_log) !== record.omniscient_log_sha256) fail("omniscient_log_sha256 does not recompute");
  const { baseline } = record;
  if (baseline !== undefined) {
    const other = baseline.seat === "p1" ? "p2" : "p1";
    if (!isDamageAware(record.policies[baseline.seat]) || isDamageAware(record.policies[other])) fail("baseline.seat must be the one seat whose policy is damage-aware");
    checkBaselineCounts(baseline.counts, "baseline");
    // The actor counts every request it answered; a forfeit can stop it on one it never answered.
    const answered = record.decisions.filter((decision) => decision.player === baseline.seat).length;
    const forfeited = record.outcome.kind === "forfeit" ? 1 : 0;
    if (baseline.counts.decisions < answered || baseline.counts.decisions > answered + forfeited) fail("baseline.counts.decisions must be the baseline seat's decisions");
  } else if (isDamageAware(record.policies.p1) || isDamageAware(record.policies.p2)) fail("a game with a damage-aware seat must carry the baseline counts");
  checkSearchOfGame(record);
  checkSolveOfGame(record);
  // A game of a both-seats evaluation names its pair: both games of a pair share the pair's seed.
  if (record.pair !== undefined && record.pair !== record.game >> 1) fail("pair must be the game index divided by two");
  // A declared evaluation key (#1177) replaces the run key in the seed; it belongs to a both-seats game and never equals the run key.
  if (record.evaluation_key !== undefined && (record.pair === undefined || record.evaluation_key === record.run_id)) fail("evaluation_key belongs to a both-seats game and must differ from run_id");
  if (progressGameStreams(record.evaluation_key ?? record.run_id, record.pair ?? record.game).seed !== record.seed) fail("the seed is not the one progress-seed/1 gives this game's pair (or game index)");
}

/**
 * A stored game's search fields (ADR-026 section 5): the search seat and the control seat are two seats with one identity hash;
 * the search seat's policy id carries the `search` member (not checkable here: the id is a hash), the control's counts are the
 * control's; the decisions count is the seat's recorded decisions (a forfeit can stop it on one it never answered).
 */
function checkSearchOfGame(record: StoredGameRecord): void {
  const { search, opponent_search: control } = record;
  if (search === undefined) {
    if (control !== undefined) fail("opponent_search belongs to a game that carries search");
    return;
  }
  const forfeited = record.outcome.kind === "forfeit" ? 1 : 0;
  const answered = (seat: "p1" | "p2"): number => record.decisions.filter((decision) => decision.player === seat).length;
  const decisionsOk = (seat: "p1" | "p2", counts: SearchCounts): boolean => counts.decisions >= answered(seat) && counts.decisions <= answered(seat) + forfeited;
  checkSearchCounts(search.counts, "search");
  if (!decisionsOk(search.seat, search.counts)) fail("search.counts.decisions must be the search seat's decisions");
  if (control === undefined) return;
  if (control.seat === search.seat) fail("opponent_search.seat must be the seat the search does not hold");
  if (control.identity_hash !== search.identity_hash) fail("the control's identity hash is the search policy's it belongs to");
  checkControlCounts(control.counts, "opponent_search");
  if (!decisionsOk(control.seat, control.counts)) fail("opponent_search.counts.decisions must be the control seat's decisions");
}

/** A stored game's solver fields (ADR-029 section 8): as the search's, one identity hash on two seats, the control's counts the control's. */
function checkSolveOfGame(record: StoredGameRecord): void {
  const { solve, opponent_solve: control } = record;
  if (solve === undefined) {
    if (control !== undefined) fail("opponent_solve belongs to a game that carries solve");
    return;
  }
  if (record.search !== undefined) fail("a game carries search or solver counts, never both");
  const forfeited = record.outcome.kind === "forfeit" ? 1 : 0;
  const answered = (seat: "p1" | "p2"): number => record.decisions.filter((decision) => decision.player === seat).length;
  const decisionsOk = (seat: "p1" | "p2", counts: SolveCounts): boolean => counts.decisions >= answered(seat) && counts.decisions <= answered(seat) + forfeited;
  checkSolveCounts(solve.counts, "solve");
  if (!decisionsOk(solve.seat, solve.counts)) fail("solve.counts.decisions must be the solver seat's decisions");
  if (control === undefined) return;
  if (control.seat === solve.seat) fail("opponent_solve.seat must be the seat the solver does not hold");
  if (control.identity_hash !== solve.identity_hash) fail("the control's identity hash is the solver policy's it belongs to");
  checkSolveControlCounts(control.counts, "opponent_solve");
  if (!decisionsOk(control.seat, control.counts)) fail("opponent_solve.counts.decisions must be the control seat's decisions");
}

/** The two seats of a game record's outcome as the engine's winner field: `p1`, `p2` or `null` for a tie. */
export const outcomeWinner = (outcome: Outcome): "p1" | "p2" | null =>
  outcome.kind === "played" ? (outcome.winner === "tie" ? null : outcome.winner) : outcome.loser === "p1" ? "p2" : "p1";
