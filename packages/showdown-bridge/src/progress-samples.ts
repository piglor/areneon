// The progress contracts' share of the sample corpus (ADR-008 section 2):
// valid, invalid (schema) and reader-invalid samples of the
// ProgressEvaluationRecord and the ProgressGameRecord. The game is a real
// golden-team battle played under the seed `progress-seed/1` gives it; the
// evaluation record is a small, consistent one around it (the run, dataset and
// generation hashes are placeholders that pin a shape).

// The mutators below edit nested sample fields by path, one fault per sample.
/* eslint-disable @typescript-eslint/no-explicit-any */

import type { Engine } from "./engine.ts";
import { playGame } from "./evaluation-harness.ts";
import { firstLegal } from "./golden.ts";
import { SAMPLE_FORMAT, sampleSyntheticTeam } from "./sample-inputs.ts";
import { buildProgressGameRecord } from "./progress-evaluation.ts";
import { omniscientLogHash, progressRecordHash, type SearchCounts, type SolveCounts, sumSearchCounts, sumSolveCounts } from "./progress-records.ts";
import { progressGameStreams } from "./progress-seed.ts";

const hexOf = (c: string): string => c.repeat(64);

/** A copy of `value` with `change` applied: one mutation per sample. */
function mutated<T>(value: T, change: (copy: Record<string, any>) => void): Record<string, unknown> {
  const copy = structuredClone(value) as unknown as Record<string, unknown>;
  change(copy);
  return copy;
}

export interface ProgressSamples {
  valid: Record<string, unknown>;
  invalid: Record<string, unknown>;
  readerInvalid: Record<string, unknown>;
}

export async function progressSamples(engine: Engine): Promise<ProgressSamples> {
  const run_id = "tiny-run";
  const team = sampleSyntheticTeam();
  const played = await playGame({
    engine,
    formatId: SAMPLE_FORMAT,
    seed: progressGameStreams(run_id, 0).seed,
    teams: { p1: team, p2: team },
    actors: { p1: firstLegal, p2: firstLegal },
    maxTurns: 3, // a short game keeps the corpus small: the turn cap ends it as a tie
  });
  const pair = `policy:${hexOf("a")}`;
  const game = buildProgressGameRecord({ run_id, generation: 1, match_id: "actor-rule-argmax", game: 0, teams: { p1: team, p2: team }, policies: { p1: pair, p2: "actor-rule@v1" }, played });
  // The sample game is played to an end; the candidate sits on p1, so a p1 win is the candidate's.
  const seen = { p1: "candidate", p2: "opponent", tie: "tie" } as const;
  const { winner, turns } = game.outcome as { winner: keyof typeof seen; turns: number };
  const candidateWins = seen[winner];
  const gameHash = progressRecordHash(game);
  const checkpoints = { preview: hexOf("1"), battle: hexOf("2") };
  const row = (match_id: string, index: number, outcome: unknown) => ({ match_id, game: index, pair: index, candidate_seat: index % 2 === 0 ? "p1" : "p2", outcome });
  const evaluation = {
    schema_version: 1,
    data_class: "synthetic",
    run_id,
    run_config_hash: hexOf("3"),
    generation: 1,
    generation_manifest_sha256: hexOf("4"),
    checkpoints,
    version_manifest: game.version_manifest,
    teams: { dataset_hash: hexOf("5"), split: "validation", pairs_used: 2 },
    plan: {
      seed_derivation: "progress-seed/1",
      pairing: "progress-pairing/1",
      games_per_match: 2,
      recorded_games_per_match: 1,
      max_turns: 100,
      latency_budget_ms: { preview_ms: 30000, battle_ms: 30000 },
    },
    matches: [
      {
        match_id: "actor-rule-argmax",
        policy_id: pair,
        opponent: { kind: "baseline", policy_id: "actor-rule@v1" },
        mode: "argmax",
        games: 2,
        // Game 1 is a forfeit by the candidate: one more loss.
        ...{ candidate: { wins: 1, ties: 0, losses: 1 }, tie: { wins: 0, ties: 1, losses: 1 }, opponent: { wins: 0, ties: 0, losses: 2 } }[candidateWins],
        turn_cap_ties: 0,
        turns_total: turns + 7,
        forfeits: [{ side: "candidate", cause: "latency_overrun", count: 1 }],
        game_record_hashes: [gameHash],
      },
    ],
    games: [
      row("actor-rule-argmax", 0, { kind: "played", winner: candidateWins, turns }),
      row("actor-rule-argmax", 1, { kind: "forfeit", loser: "candidate", cause: "latency_overrun", request_seq: 3, turns: 7 }),
    ],
  };
  const withPrevious = mutated(evaluation, (e) => {
    const previous = { kind: "previous", policy_id: `policy:${hexOf("b")}`, checkpoints: { preview: hexOf("6"), battle: hexOf("7") } };
    const match = { ...e.matches[0], match_id: "previous-sample", mode: "sample", opponent: previous, forfeits: [{ side: "opponent", cause: "crash", count: 1 }], wins: 2, losses: 0, ties: 0, game_record_hashes: [gameHash] };
    e.matches = [match];
    e.games = [row("previous-sample", 0, { kind: "played", winner: "candidate", turns }), row("previous-sample", 1, { kind: "forfeit", loser: "opponent", cause: "crash", request_seq: 2, turns: 7 })];
  });
  // Schema version 2 (ADR-017 erratum E2): every pair is played from both seats, so 2n games for n pairs. Two pairs here.
  const v2 = mutated(evaluation, (e) => {
    e.schema_version = 2;
    e.plan.games_per_match = 4;
    e.teams.pairs_used = 2;
    e.matches = [{ ...e.matches[0], games: 4, wins: 2, ties: 1, losses: 1, turn_cap_ties: 0, turns_total: 4 * turns, forfeits: [], game_record_hashes: [gameHash] }];
    e.games = (["candidate", "opponent", "candidate", "tie"] as const).map((winner, index) => ({ match_id: "actor-rule-argmax", game: index, pair: index >> 1, candidate_seat: index % 2 === 0 ? "p1" : "p2", outcome: { kind: "played", winner, turns } }));
  });
  const withV2 = (change?: (e: Record<string, any>) => void) => mutated(v2, (e) => change?.(e));
  const renameMatch = (e: Record<string, any>, id: string) => {
    e.matches[0].match_id = id;
    e.games.forEach((g: any) => (g.match_id = id));
  };
  const v2Previous = withV2((e) => {
    renameMatch(e, "previous-sample");
    Object.assign(e.matches[0], { mode: "sample", opponent: { kind: "previous", policy_id: `policy:${hexOf("b")}`, checkpoints: { preview: hexOf("6"), battle: hexOf("7") } } });
  });
  const v2Anchor = (change?: (e: Record<string, any>) => void) =>
    withV2((e) => {
      renameMatch(e, "anchor-g0-sample");
      Object.assign(e.matches[0], { mode: "sample", opponent: { kind: "anchor", generation: 0, policy_id: `policy:${hexOf("b")}`, checkpoints: { preview: hexOf("6"), battle: hexOf("7") } } });
      e.plan.anchor_games_per_match = 4;
      change?.(e);
    });
  // A cross-run match: another run's frozen pair (a different run key), run-<mode>.
  const v2Run = (change?: (e: Record<string, any>) => void) =>
    withV2((e) => {
      renameMatch(e, "run-sample");
      Object.assign(e.matches[0], { mode: "sample", opponent: { kind: "run", run_id: "other-run", run_config_hash: hexOf("c"), generation: 3, policy_id: `policy:${hexOf("b")}`, checkpoints: { preview: hexOf("6"), battle: hexOf("7") } } });
      e.plan.run_games_per_match = 4;
      change?.(e);
    });
  // An extra play mode (ADR-023 section 1, #1044): a sample at a declared temperature and threshold, named <opponent>-sample-t<ppm>-th<ppm>.
  const v2Extra = (change?: (e: Record<string, any>) => void) =>
    withV2((e) => {
      renameMatch(e, "actor-rule-sample-t500000-th30000");
      Object.assign(e.matches[0], { mode: "sample", temperature_ppm: 500000, truncation: { kind: "threshold", min_ppm: 30000 } });
      change?.(e);
    });
  // The Preview ablation (#940): one Battle network with three Previews against one baseline, argmax.
  const v2Ablation = (change?: (e: Record<string, any>) => void) =>
    withV2((e) => {
      const variant = (id: string, candidate_preview: unknown, policy_id: string) => ({ ...e.matches[0], match_id: id, policy_id, candidate_preview });
      const learned = variant("preview-learned-actor-rule-argmax", { kind: "learned" }, `policy:${hexOf("a")}`);
      const random = variant("preview-random-actor-rule-argmax", { kind: "random" }, `policy:${hexOf("c")}`);
      const earlier = variant("preview-g0-actor-rule-argmax", { kind: "generation", generation: 0, checkpoint: hexOf("8") }, `policy:${hexOf("d")}`);
      e.matches = [earlier, learned, random];
      e.games = e.matches.flatMap((m: any) => (["candidate", "opponent", "candidate", "tie"] as const).map((winner, index) => ({ match_id: m.match_id, game: index, pair: index >> 1, candidate_seat: index % 2 === 0 ? "p1" : "p2", outcome: { kind: "played", winner, turns } })));
      change?.(e);
    });
  // The damage-aware baseline (ADR-018 slice 4): the seat that is p2 here plays it, with its integer counts.
  const answeredByP2 = game.decisions.filter((d) => d.player === "p2").length;
  const gameCounts = { decisions: answeredByP2, preview_decisions: 1, scored_decisions: answeredByP2 - 1, queries: 12, probe_runs: 9, unsupported_queries: 2, reader_fallbacks: 0, assumed_set_fallbacks: 0, epsilon_plays: 0 };
  const identity = hexOf("9");
  const damageGame = mutated(game, (g) => {
    g.match_id = "damage-aware-argmax";
    g.policies.p2 = "damage-aware@v1";
    g.baseline = { seat: "p2", identity_hash: identity, counts: gameCounts };
  }) as unknown as typeof game;
  const damageHash = progressRecordHash(damageGame);
  // The same game against damage-aware@v3 (#1183): another policy id, so another record hash, and its match id cannot collide with v1's.
  const damageGameV3 = mutated(damageGame, (g) => {
    g.match_id = "damage-aware-v3-argmax";
    g.policies.p2 = "damage-aware@v3";
  }) as unknown as typeof game;
  const damageHashV3 = progressRecordHash(damageGameV3);
  // A faulty damage-aware game keeps a few lines, like the other faulty games; its counts are those of the short game.
  const shortDamage = (change: (g: Record<string, any>) => void) =>
    mutated(damageGame, (g) => {
      g.omniscient_log = g.omniscient_log.slice(0, 3);
      g.omniscient_log_sha256 = omniscientLogHash(g.omniscient_log);
      g.decisions = g.decisions.slice(0, 2);
      g.baseline.counts.decisions = g.decisions.filter((d: any) => d.player === "p2").length;
      g.baseline.counts.scored_decisions = 0;
      change(g);
    });
  const v2Damage = (change?: (e: Record<string, any>) => void) =>
    withV2((e) => {
      renameMatch(e, "damage-aware-argmax");
      Object.assign(e.matches[0], { opponent: { kind: "baseline", policy_id: "damage-aware@v1" }, game_record_hashes: [damageHash], baseline: { identity_hash: identity, counts: Object.fromEntries(Object.entries(gameCounts).map(([k, v]) => [k, v * 4])) } });
      e.games.forEach((g: any) => (g.baseline_counts = { ...gameCounts }));
      change?.(e);
    });
  const sheetGame = { requests: 10, refused: 1, refusals: [{ code: "reader_flagged", count: 1 }] };
  const v2Sheet = (change?: (e: Record<string, any>) => void) =>
    withV2((e) => {
      e.games.forEach((g: any) => (g.sheet = structuredClone(sheetGame)));
      e.matches[0].sheet = { requests: 10 * e.games.length, refused: e.games.length, refusals: [{ code: "reader_flagged", count: e.games.length }] };
      change?.(e);
    });
  // The open-sheet format (ADR-027 section 5a, ADR-017 erratum E4): the closed match and its open twin, on the same pairs, and both manifests.
  const openManifest = { ...(evaluation.version_manifest as unknown as Record<string, string>), format_id: "gen9championsvgc2026regmcbo3", ruleset_hash: hexOf("e"), format_rules_hash: hexOf("f") };
  const canon = (m: Record<string, string>) => JSON.stringify(Object.fromEntries(Object.entries(m).sort()));
  const manifestsOf = (...manifests: Record<string, string>[]) => manifests.sort((a, b) => (canon(a) < canon(b) ? -1 : 1));
  const v2Open = (change?: (e: Record<string, any>) => void) =>
    withV2((e) => {
      const twin = { ...structuredClone(e.matches[0]), match_id: "open-actor-rule-argmax", team_sheets: "open" };
      e.matches.push(twin);
      e.games.push(...e.games.map((g: any) => ({ ...structuredClone(g), match_id: "open-actor-rule-argmax" })));
      e.game_manifests = manifestsOf(e.version_manifest, openManifest);
      change?.(e);
    });
  const v2DamageV3 = () =>
    withV2((e) => {
      renameMatch(e, "damage-aware-v3-argmax");
      Object.assign(e.matches[0], { opponent: { kind: "baseline", policy_id: "damage-aware@v3" }, game_record_hashes: [damageHashV3], baseline: { identity_hash: identity, counts: Object.fromEntries(Object.entries(gameCounts).map(([k, v]) => [k, v * 4])) } });
      e.games.forEach((g: any) => (g.baseline_counts = { ...gameCounts }));
    });
  // Both modes of the baseline in one record: the matches sort as damage-aware-argmax, damage-aware-sample.
  const v2DamageBoth = (change?: (e: Record<string, any>) => void) =>
    v2Damage((e) => {
      const sample = structuredClone({ ...e.matches[0], match_id: "damage-aware-sample", mode: "sample" });
      e.matches.push(sample);
      e.games.push(...e.games.map((g: any) => ({ ...structuredClone(g), match_id: "damage-aware-sample" })));
      change?.(e);
    });
  // The decision-time search (ADR-026 slice P): the candidate's match against a baseline, and against the self-no-search control.
  const searchHash = hexOf("e");
  const answered = (seat: "p1" | "p2") => game.decisions.filter((d) => d.player === seat).length;
  const searchCountsOf = (decisions: number): SearchCounts => ({
    decisions,
    searched_decisions: decisions - 1,
    fallbacks: { team_preview: 1, forced_switch: 0, too_few_candidates: 0, clock_floor: 0, belief_refused: 0, below_min_valid: 0 },
    worlds_asked: 16,
    worlds_built: 14,
    worlds_refused: 2,
    redraws: 3,
    legality_redraws: 0,
    refusals: [{ key: "state_unwritten", count: 2 }],
    refusal_check_class: [{ key: "V3:locked", count: 2 }],
    belief_refusals: [],
    worlds_dropped: { reply_model: 0, choice_refused: 1 },
    resampled: [{ key: "bench_order", count: 7 }],
    worlds_scored: 13,
    turns: 130,
    wait_continuations: 1,
    leaf_queries: 90,
    leaf_memo_hits: 20,
    leaf_game_end: 3,
    leaf_hp_ko: 0,
    replies_max_damage: 13,
    replies_all_zero: 0,
    replies_uniform: 26,
  });
  const controlCountsOf = (decisions: number): SearchCounts => ({
    ...searchCountsOf(decisions),
    searched_decisions: 0,
    worlds_asked: 0, worlds_built: 0, worlds_refused: 0, redraws: 0, legality_redraws: 0, worlds_scored: 0, turns: 0, wait_continuations: 0, leaf_queries: 0, leaf_memo_hits: 0, leaf_game_end: 0, leaf_hp_ko: 0, replies_max_damage: 0, replies_all_zero: 0, replies_uniform: 0,
    refusals: [], refusal_check_class: [], resampled: [], worlds_dropped: { reply_model: 0, choice_refused: 0 },
  });
  const searchPolicyId = `policy:${hexOf("a")}`;
  // The candidate's match against `actor-rule`: the search counts of its four games and their sum.
  const v2Search = (change?: (e: Record<string, any>) => void) =>
    withV2((e) => {
      renameMatch(e, "search-actor-rule-argmax");
      const per = searchCountsOf(answered("p1"));
      Object.assign(e.matches[0], { policy_id: searchPolicyId, search: { identity_hash: searchHash, counts: sumSearchCounts([per, per, per, per]) } });
      e.games.forEach((g: any) => (g.search = structuredClone(per)));
      change?.(e);
    });
  // The same pair without search is the opponent: both sides' counts, the control's with no searched decision.
  const v2SearchControl = (change?: (e: Record<string, any>) => void) =>
    withV2((e) => {
      renameMatch(e, "search-self-no-search-argmax");
      const per = searchCountsOf(answered("p1"));
      const control = controlCountsOf(answered("p2"));
      Object.assign(e.matches[0], {
        policy_id: searchPolicyId,
        opponent: { kind: "self-no-search", policy_id: `policy:${hexOf("b")}`, checkpoints, mode: "argmax" },
        search: { identity_hash: searchHash, counts: sumSearchCounts([per, per, per, per]) },
        opponent_search: { identity_hash: searchHash, counts: sumSearchCounts([control, control, control, control]) },
      });
      e.games.forEach((g: any) => Object.assign(g, { search: structuredClone(per), opponent_search: structuredClone(control) }));
      change?.(e);
    });
  const searchGame = mutated(game, (g) => {
    g.match_id = "search-actor-rule-argmax";
    g.policies.p1 = searchPolicyId;
    g.search = { seat: "p1", identity_hash: searchHash, counts: searchCountsOf(answered("p1")) };
  }) as unknown as typeof game;
  const searchControlGame = mutated(searchGame, (g) => {
    g.match_id = "search-self-no-search-argmax";
    g.policies.p2 = `policy:${hexOf("b")}`;
    g.opponent_search = { seat: "p2", identity_hash: searchHash, counts: controlCountsOf(answered("p2")) };
  }) as unknown as typeof game;
  const shortSearch = (change: (g: Record<string, any>) => void) =>
    mutated(searchControlGame, (g) => {
      g.omniscient_log = g.omniscient_log.slice(0, 3);
      g.omniscient_log_sha256 = omniscientLogHash(g.omniscient_log);
      g.decisions = g.decisions.slice(0, 2);
      g.search.counts = searchCountsOf(g.decisions.filter((d: any) => d.player === "p1").length);
      g.opponent_search.counts = controlCountsOf(g.decisions.filter((d: any) => d.player === "p2").length);
      change(g);
    });
  // The Team Preview solver (ADR-029 section 8, #1260): the candidate's match against a baseline, and against the self-no-solve control.
  const solveHash = hexOf("c");
  const solvePolicyId = `policy:${hexOf("9")}`;
  const solveCountsOf = (decisions: number): SolveCounts => ({
    decisions,
    previews: 1,
    solved: 1,
    fallbacks: { belief_refusal: 0, clock_floor: 0, engine_failure: 0, too_few_worlds: 0, worker_failure: 0 },
    belief_refusals: [],
    worlds_asked: 16,
    worlds_refused: 1,
    worlds_unstarted: 0,
    payoff: { back_draws: 0, clamped: 2, clamped_high: 1, clamped_low: 1, engine_refusals: 0, entries: 900, entry_attempts: 900, game_end_entries: 0, missing_entries: 0, not_move_request: 0, preview_queries: 16, rollout_capped: 0, rollout_choices: 0, value_queries: 900, worlds_asked: 16, worlds_dropped: 0, worlds_used: 15 },
    exploitability_ppm: 4200,
    support_size: 3,
  });
  const solveControlCountsOf = (decisions: number): SolveCounts => ({
    ...solveCountsOf(decisions),
    solved: 0,
    worlds_asked: 0,
    worlds_refused: 0,
    payoff: { back_draws: 0, clamped: 0, clamped_high: 0, clamped_low: 0, engine_refusals: 0, entries: 0, entry_attempts: 0, game_end_entries: 0, missing_entries: 0, not_move_request: 0, preview_queries: 0, rollout_capped: 0, rollout_choices: 0, value_queries: 0, worlds_asked: 0, worlds_dropped: 0, worlds_used: 0 },
    exploitability_ppm: 0,
    support_size: 0,
  });
  const v2Solve = (change?: (e: Record<string, any>) => void) =>
    withV2((e) => {
      renameMatch(e, "psolve-actor-rule-argmax");
      const per = solveCountsOf(answered("p1"));
      e.plan.preview_solve_budget_ms = 30000;
      Object.assign(e.matches[0], { policy_id: solvePolicyId, solve: { identity_hash: solveHash, counts: sumSolveCounts([per, per, per, per]) } });
      e.games.forEach((g: any) => (g.solve = structuredClone(per)));
      change?.(e);
    });
  const v2SolveControl = (change?: (e: Record<string, any>) => void) =>
    withV2((e) => {
      renameMatch(e, "psolve-self-no-solve-argmax");
      const per = solveCountsOf(answered("p1"));
      const control = solveControlCountsOf(answered("p2"));
      e.plan.preview_solve_budget_ms = 30000;
      Object.assign(e.matches[0], {
        policy_id: solvePolicyId,
        opponent: { kind: "self-no-solve", policy_id: `policy:${hexOf("b")}`, checkpoints, mode: "argmax" },
        solve: { identity_hash: solveHash, counts: sumSolveCounts([per, per, per, per]) },
        opponent_solve: { identity_hash: solveHash, counts: sumSolveCounts([control, control, control, control]) },
      });
      e.games.forEach((g: any) => Object.assign(g, { solve: structuredClone(per), opponent_solve: structuredClone(control) }));
      change?.(e);
    });
  const solveGame = mutated(game, (g) => {
    g.match_id = "psolve-actor-rule-argmax";
    g.policies.p1 = solvePolicyId;
    g.solve = { seat: "p1", identity_hash: solveHash, counts: solveCountsOf(answered("p1")) };
  }) as unknown as typeof game;
  const solveControlGame = mutated(solveGame, (g) => {
    g.match_id = "psolve-self-no-solve-argmax";
    g.policies.p2 = `policy:${hexOf("b")}`;
    g.opponent_solve = { seat: "p2", identity_hash: solveHash, counts: solveControlCountsOf(answered("p2")) };
  }) as unknown as typeof game;
  const shortSolve = (change: (g: Record<string, any>) => void) =>
    mutated(solveControlGame, (g) => {
      g.omniscient_log = g.omniscient_log.slice(0, 3);
      g.omniscient_log_sha256 = omniscientLogHash(g.omniscient_log);
      g.decisions = g.decisions.slice(0, 2);
      g.solve.counts = solveCountsOf(g.decisions.filter((d: any) => d.player === "p1").length);
      g.opponent_solve.counts = solveControlCountsOf(g.decisions.filter((d: any) => d.player === "p2").length);
      change(g);
    });
  const withEval = (change: (e: Record<string, any>) => void) => mutated(evaluation, change);
  const withGame = (change: (g: Record<string, any>) => void) => mutated(game, change);
  // A faulty sample whose fault does not depend on the log's length carries a few lines, so the corpus stays small.
  const withShortGame = (change: (g: Record<string, any>) => void) =>
    withGame((g) => {
      g.omniscient_log = g.omniscient_log.slice(0, 3);
      g.omniscient_log_sha256 = omniscientLogHash(g.omniscient_log);
      g.decisions = g.decisions.slice(0, 2);
      change(g);
    });
  // A game of a both-seats evaluation: game 1 is pair 0 played again with the seats' policies swapped, on pair 0's seed.
  const pairGame = withGame((g) => ((g.game = 1), (g.pair = 0)));
  const pairKeyGame = withShortGame((g) => ((g.game = 1), (g.pair = 0), (g.evaluation_key = "paired-key"), (g.seed = progressGameStreams("paired-key", 0).seed)));
  const forfeitGame = withGame((g) => (g.outcome = { kind: "forfeit", loser: "p2", cause: "invalid_reply", request_seq: 4, turns: 3 }));
  return {
    valid: {
      "progress-evaluation-record/baseline-match": evaluation,
      "progress-evaluation-record/previous-match": withPrevious,
      "progress-evaluation-record-2/baseline-match": v2,
      "progress-evaluation-record-2/evaluation-dataset": withV2((e) => (e.teams.evaluation_dataset_hash = hexOf("6"))),
      "progress-evaluation-record-2/plan-label": withV2((e) => (e.plan.evaluation_key = "paired-key")),
      "progress-evaluation-record-2/previous-match": v2Previous,
      "progress-evaluation-record-2/anchor-match": v2Anchor(),
      "progress-evaluation-record-2/run-match": v2Run(),
      // The other run is a population run (ADR-021): the opponent names the member whose pair played.
      "progress-evaluation-record-2/run-match-member": v2Run((e) => (e.matches[0].opponent.member = "m2")),
      "progress-evaluation-record-2/ablation-match": v2Ablation(),
      "progress-evaluation-record-2/extra-mode-match": v2Extra(),
      "progress-evaluation-record-2/extra-mode-temperature-match": v2Extra((e) => {
        renameMatch(e, "actor-rule-sample-t250000");
        delete e.matches[0].truncation;
        e.matches[0].temperature_ppm = 250000;
      }),
      "progress-evaluation-record-2/extra-mode-run-match": v2Run((e) => {
        renameMatch(e, "run-sample-th30000");
        e.matches[0].truncation = { kind: "threshold", min_ppm: 30000 };
      }),
      "progress-evaluation-record-2/damage-aware-match": v2Damage(),
      "progress-evaluation-record-2/sheet-match": v2Sheet(),
      "progress-evaluation-record-2/open-match": v2Open(),
      "progress-evaluation-record-2/damage-aware-v3-match": v2DamageV3(),
      "progress-evaluation-record-2/search-match": v2Search(),
      "progress-evaluation-record-2/search-self-no-search-match": v2SearchControl(),
      "progress-evaluation-record-2/psolve-match": v2Solve(),
      "progress-evaluation-record-2/psolve-self-no-solve-match": v2SolveControl(),
      "progress-game-record/psolve": solveGame,
      "progress-game-record/psolve-control": solveControlGame,
      "progress-game-record/search": searchGame,
      "progress-game-record/search-control": searchControlGame,
      "progress-game-record/damage-aware": damageGame,
      "progress-game-record/damage-aware-v3": damageGameV3,
      "progress-game-record/played": game,
      "progress-game-record/played-pair": pairGame,
      // Game 1 of pair 0 on a declared evaluation key: the seed is progress-seed/1's for the key, not for the run id.
      "progress-game-record/plan-label": pairKeyGame,
      "progress-game-record/forfeit": forfeitGame,
    },
    invalid: {
      // The guard refuses a committed "private" label anywhere, so the sample says "public"; a test flips it to private.
      "progress-evaluation-record/public-class": withEval((e) => (e.data_class = "public")),
      "progress-evaluation-record/extra-field": withEval((e) => (e.notes = "x")),
      "progress-evaluation-record/fractional-wins": withEval((e) => (e.matches[0].wins = 0.5)),
      "progress-evaluation-record/next-seed-derivation": withEval((e) => (e.plan.seed_derivation = "progress-seed/2")),
      "progress-evaluation-record/test-split": withEval((e) => (e.teams.split = "dev")),
      "progress-evaluation-record/unknown-outcome": withEval((e) => (e.games[0].outcome = { kind: "abandoned", turns: 1 })),
      "progress-evaluation-record/no-manifest-hash": withEval((e) => delete e.generation_manifest_sha256),
      // A valid sample of a private record is not committed (see the rule above): tests make one from a public sample.
      "progress-evaluation-record-3/synthetic-class": withV2((e) => (e.schema_version = 3)),
      "progress-game-record-2/synthetic-class": withShortGame((g) => (g.schema_version = 2)),
      "progress-evaluation-record-2/public-class": withV2((e) => (e.data_class = "public")),
      "progress-evaluation-record-2/schema-version-1": withV2((e) => (e.schema_version = 1)),
      "progress-evaluation-record-2/evaluation-dataset-not-hash": withV2((e) => (e.teams.evaluation_dataset_hash = "not-a-hash")),
      "progress-evaluation-record-2/anchor-no-generation": v2Anchor((e) => delete e.matches[0].opponent.generation),
      "progress-evaluation-record-2/run-no-run-id": v2Run((e) => delete e.matches[0].opponent.run_id),
      "progress-evaluation-record-2/run-member-malformed": v2Run((e) => (e.matches[0].opponent.member = "top")),
      "progress-evaluation-record-2/ablation-no-checkpoint": v2Ablation((e) => delete e.matches[0].candidate_preview.checkpoint),
      "progress-evaluation-record-2/extra-mode-temperature-default": v2Extra((e) => (e.matches[0].temperature_ppm = 1000000)),
      "progress-evaluation-record-2/extra-mode-temperature-zero": v2Extra((e) => (e.matches[0].temperature_ppm = 0)),
      "progress-evaluation-record-2/extra-mode-temperature-fractional": v2Extra((e) => (e.matches[0].temperature_ppm = 0.5)),
      "progress-evaluation-record-2/extra-mode-truncation-kind": v2Extra((e) => (e.matches[0].truncation.kind = "top-k")),
      "progress-evaluation-record-2/extra-mode-truncation-no-threshold": v2Extra((e) => delete e.matches[0].truncation.min_ppm),
      "progress-evaluation-record-2/plan-label-malformed": withV2((e) => (e.plan.evaluation_key = "not a token")),
      "progress-evaluation-record/plan-label": withEval((e) => (e.plan.evaluation_key = "paired-key")),
      "progress-game-record/plan-label-malformed": withShortGame((g) => ((g.game = 1), (g.pair = 0), (g.evaluation_key = ""))),
      "progress-evaluation-record-2/fractional-wins": withV2((e) => (e.matches[0].wins = 0.5)),
      "progress-evaluation-record-2/baseline-fractional-count": v2Damage((e) => (e.games[0].baseline_counts.queries = 0.5)),
      "progress-evaluation-record-2/open-team-sheets-unknown": v2Open((e) => (e.matches[1].team_sheets = "both")),
      "progress-evaluation-record-2/open-one-manifest": v2Open((e) => (e.game_manifests = [e.version_manifest])),
      "progress-evaluation-record-2/open-manifest-extra-field": v2Open((e) => (e.game_manifests[0].note = "x")),
      "progress-evaluation-record-2/sheet-fractional-count": v2Sheet((e) => (e.games[0].sheet.requests = 0.5)),
      "progress-evaluation-record-2/sheet-unknown-field": v2Sheet((e) => (e.games[0].sheet.rate = 1)),
      "progress-evaluation-record-2/search-fractional-count": v2Search((e) => (e.games[0].search.turns = 0.5)),
      "progress-evaluation-record-2/search-no-fallbacks": v2Search((e) => delete e.games[0].search.fallbacks),
      "progress-evaluation-record-2/self-no-search-no-mode": v2SearchControl((e) => delete e.matches[0].opponent.mode),
      "progress-game-record/search-no-identity": shortSearch((g) => delete g.search.identity_hash),
      "progress-evaluation-record-2/psolve-fractional-count": v2Solve((e) => (e.games[0].solve.solved = 0.5)),
      "progress-evaluation-record-2/psolve-no-fallbacks": v2Solve((e) => delete e.games[0].solve.fallbacks),
      "progress-evaluation-record-2/psolve-unknown-payoff-field": v2Solve((e) => (e.games[0].solve.payoff.rate = 1)),
      "progress-evaluation-record-2/self-no-solve-no-mode": v2SolveControl((e) => delete e.matches[0].opponent.mode),
      "progress-game-record/psolve-no-identity": shortSolve((g) => delete g.solve.identity_hash),
      "progress-game-record/baseline-no-identity": shortDamage((g) => delete g.baseline.identity_hash),
      "progress-game-record/public-class": withShortGame((g) => (g.data_class = "public")),
      "progress-game-record/extra-field": withShortGame((g) => (g.notes = "x")),
      "progress-game-record/bad-seed-form": withShortGame((g) => (g.seed = "1,2,3,4")),
      "progress-game-record/unknown-outcome": withShortGame((g) => (g.outcome = { kind: "abandoned", turns: 1 })),
      "progress-game-record/no-log-hash": withShortGame((g) => delete g.omniscient_log_sha256),
    },
    readerInvalid: {
      "progress-evaluation-record/counts-disagree": withEval((e) => (e.matches[0].wins += 1)),
      "progress-evaluation-record/rows-incomplete": withEval((e) => e.games.pop()),
      "progress-evaluation-record/unsorted-matches": withEval((e) => (e.matches = [{ ...e.matches[0], match_id: "b-match" }, { ...e.matches[0], match_id: "a-match" }])),
      "progress-evaluation-record/turn-cap-ties-wrong": withEval((e) => (e.matches[0].turn_cap_ties = 1)),
      "progress-evaluation-record/forfeits-disagree": withEval((e) => (e.matches[0].forfeits = [{ side: "opponent", cause: "latency_overrun", count: 1 }])),
      "progress-evaluation-record/hashes-unsorted": withEval((e) => ((e.plan.recorded_games_per_match = 2), (e.matches[0].game_record_hashes = [hexOf("f"), hexOf("1")]))),
      "progress-evaluation-record/hash-count-wrong": withEval((e) => (e.matches[0].game_record_hashes = [])),
      "progress-evaluation-record/seat-wrong": withEval((e) => (e.games[1].candidate_seat = "p1")),
      "progress-evaluation-record/pairs-used-wrong": withEval((e) => (e.teams.pairs_used = 3)),
      "progress-evaluation-record-2/plan-label-is-run-id": withV2((e) => (e.plan.evaluation_key = e.run_id)),
      "progress-game-record/plan-label-is-run-id": withShortGame((g) => ((g.game = 1), (g.pair = 0), (g.evaluation_key = g.run_id))),
      "progress-game-record/plan-label-without-pair": withShortGame((g) => ((g.evaluation_key = "paired-key"), (g.seed = progressGameStreams("paired-key", 0).seed))),
      "progress-game-record/plan-label-seed-from-run-id": withShortGame((g) => ((g.game = 1), (g.pair = 0), (g.evaluation_key = "paired-key"), (g.seed = progressGameStreams(g.run_id, 0).seed))),
      "progress-evaluation-record-2/evaluation-dataset-is-own": withV2((e) => (e.teams.evaluation_dataset_hash = e.teams.dataset_hash)),
      "progress-evaluation-record-2/ablation-vs-anchor": v2Ablation((e) => ((e.plan.anchor_games_per_match = 4), (e.matches[0].opponent = { kind: "anchor", generation: 0, policy_id: `policy:${hexOf("b")}`, checkpoints: { preview: hexOf("6"), battle: hexOf("7") } }))),
      "progress-evaluation-record-2/ablation-misnamed": v2Ablation((e) => ((e.matches[0].match_id = "preview-g0-random-legal-argmax"), e.games.slice(0, 4).forEach((g: any) => (g.match_id = "preview-g0-random-legal-argmax")))),
      "progress-evaluation-record-2/extra-mode-on-argmax": v2Extra((e) => ((e.matches[0].mode = "argmax"), renameMatch(e, "actor-rule-argmax-t500000-th30000"))),
      "progress-evaluation-record-2/extra-mode-on-anchor": v2Anchor((e) => ((e.matches[0].temperature_ppm = 500000), renameMatch(e, "anchor-g0-sample-t500000"))),
      "progress-evaluation-record-2/extra-mode-on-previous": mutated(v2Previous, (e) => ((e.matches[0].temperature_ppm = 500000), renameMatch(e, "previous-sample-t500000"))),
      "progress-evaluation-record-2/extra-mode-misnamed": v2Extra((e) => renameMatch(e, "actor-rule-sample-t250000-th30000")),
      "progress-evaluation-record-2/extra-mode-name-without-settings": withV2((e) => (renameMatch(e, "actor-rule-sample-t500000"), (e.matches[0].mode = "sample"))),
      "progress-evaluation-record-2/extra-mode-run-misnamed": v2Run((e) => ((e.matches[0].temperature_ppm = 500000), renameMatch(e, "run-sample"))),
      "progress-evaluation-record-2/ablation-not-earlier": v2Ablation((e) => (e.matches[0].candidate_preview.generation = 1)),
      "progress-evaluation-record-2/counts-disagree": withV2((e) => (e.matches[0].wins += 1)),
      "progress-evaluation-record-2/pair-is-game": withV2((e) => (e.games[2].pair = 2)),
      "progress-evaluation-record-2/seat-wrong": withV2((e) => (e.games[1].candidate_seat = "p1")),
      "progress-evaluation-record-2/odd-games": withV2((e) => ((e.plan.games_per_match = 3), (e.matches[0].games = 3), (e.teams.pairs_used = 2), e.games.pop())),
      "progress-evaluation-record-2/pairs-used-wrong": withV2((e) => (e.teams.pairs_used = 3)),
      "progress-evaluation-record-2/rows-incomplete": withV2((e) => e.games.pop()),
      "progress-evaluation-record-2/anchor-games-missing": v2Anchor((e) => delete e.plan.anchor_games_per_match),
      "progress-evaluation-record-2/anchor-games-odd": v2Anchor((e) => (e.plan.anchor_games_per_match = 3)),
      "progress-evaluation-record-2/anchor-not-earlier": v2Anchor((e) => ((e.matches[0].opponent.generation = 1), renameMatch(e, "anchor-g1-sample"))),
      "progress-evaluation-record-2/anchor-misnamed": v2Anchor((e) => renameMatch(e, "anchor-g5-sample")),
      "progress-evaluation-record-2/run-games-missing": v2Run((e) => delete e.plan.run_games_per_match),
      "progress-evaluation-record-2/run-games-odd": v2Run((e) => (e.plan.run_games_per_match = 3)),
      "progress-evaluation-record-2/run-misnamed": v2Run((e) => renameMatch(e, "run-argmax")),
      "progress-evaluation-record-2/run-same-run-id": v2Run((e) => (e.matches[0].opponent.run_id = e.run_id)),
      "progress-evaluation-record-2/run-plan-without-match": withV2((e) => (e.plan.run_games_per_match = 4)),
      "progress-evaluation-record-2/anchor-plan-without-match": withV2((e) => (e.plan.anchor_games_per_match = 4)),
      "progress-evaluation-record-2/baseline-counts-disagree": v2Damage((e) => (e.matches[0].baseline.counts.queries += 1)),
      "progress-evaluation-record-2/baseline-row-missing": v2Damage((e) => delete e.games[0].baseline_counts),
      "progress-evaluation-record-2/baseline-on-other-match": withV2((e) => (e.matches[0].baseline = { identity_hash: identity, counts: gameCounts })),
      "progress-evaluation-record-2/baseline-probe-runs-exceed-queries": v2Damage((e) => ((e.games[0].baseline_counts.probe_runs = 13), (e.matches[0].baseline.counts.probe_runs += 4))),
      "progress-evaluation-record-2/baseline-identities-differ": v2DamageBoth((e) => (e.matches[1].baseline.identity_hash = hexOf("8"))),
      "progress-evaluation-record-2/open-stated-closed": v2Open((e) => (e.matches[0].team_sheets = "closed")),
      "progress-evaluation-record-2/open-misnamed": v2Open((e) => {
        e.matches[1].match_id = "random-legal-argmax";
        e.games.forEach((g: any, i: number) => i >= 4 && (g.match_id = "random-legal-argmax"));
      }),
      "progress-evaluation-record-2/open-name-without-field": v2Open((e) => delete e.matches[1].team_sheets),
      "progress-evaluation-record-2/open-manifests-missing": v2Open((e) => delete e.game_manifests),
      "progress-evaluation-record-2/manifests-without-open-match": withV2((e) => (e.game_manifests = manifestsOf(e.version_manifest, openManifest))),
      "progress-evaluation-record-2/open-manifests-unsorted": v2Open((e) => e.game_manifests.reverse()),
      "progress-evaluation-record-2/open-manifests-lack-closed": v2Open((e) => (e.game_manifests = manifestsOf(openManifest, { ...openManifest, format_id: "gen9championsvgc2026regmcbo5" }))),
      "progress-evaluation-record-2/open-manifests-one-format": v2Open((e) => (e.game_manifests = manifestsOf(e.version_manifest, { ...e.version_manifest, ruleset_hash: hexOf("e") }))),
      "progress-evaluation-record-2/open-manifests-other-commit": v2Open((e) => (e.game_manifests = manifestsOf(e.version_manifest, { ...openManifest, showdown_commit: hexOf("1").slice(0, 40) }))),
      "progress-evaluation-record-2/open-vs-anchor": v2Open((e) => {
        Object.assign(e.matches[1], { match_id: "open-anchor-g0-argmax", opponent: { kind: "anchor", generation: 0, policy_id: `policy:${hexOf("b")}`, checkpoints: { preview: hexOf("6"), battle: hexOf("7") } } });
        e.games.forEach((g: any, i: number) => i >= 4 && (g.match_id = "open-anchor-g0-argmax"));
        e.plan.anchor_games_per_match = 4;
      }),
      "progress-evaluation-record-2/open-with-sheet-counts": v2Open((e) => {
        e.games.forEach((g: any, i: number) => i >= 4 && (g.sheet = structuredClone(sheetGame)));
        e.matches[1].sheet = { requests: 40, refused: 4, refusals: [{ code: "reader_flagged", count: 4 }] };
      }),
      "progress-evaluation-record-2/sheet-counts-disagree": v2Sheet((e) => (e.matches[0].sheet.requests += 1)),
      "progress-evaluation-record-2/sheet-row-missing": v2Sheet((e) => delete e.games[0].sheet),
      "progress-evaluation-record-2/sheet-on-rows-only": withV2((e) => (e.games[0].sheet = structuredClone(sheetGame))),
      "progress-evaluation-record-2/sheet-refused-over-requests": v2Sheet((e) => ((e.games[0].sheet.requests = 0), (e.matches[0].sheet.requests -= 10))),
      "progress-evaluation-record-2/sheet-refusals-do-not-add-up": v2Sheet((e) => ((e.games[0].sheet.refusals[0].count = 2), (e.matches[0].sheet.refusals[0].count += 1))),
      "progress-evaluation-record-2/search-counts-disagree": v2Search((e) => (e.matches[0].search.counts.turns += 1)),
      "progress-evaluation-record-2/search-row-missing": v2Search((e) => delete e.games[0].search),
      "progress-evaluation-record-2/search-misnamed": v2Search((e) => renameMatch(e, "actor-rule-argmax")),
      "progress-evaluation-record-2/search-on-plain-match": withV2((e) => (e.matches[0].search = { identity_hash: searchHash, counts: searchCountsOf(5) })),
      // A plain match beside a search match: matches sort by id, so the plain one comes first.
      "progress-evaluation-record-2/search-mixed-with-plain": v2Search((e) => {
        const plain = { ...structuredClone(e.matches[0]), match_id: "random-legal-argmax" };
        delete plain.search;
        const rows = e.games.map((g: any) => {
          const row = { ...structuredClone(g), match_id: "random-legal-argmax" };
          delete row.search;
          return row;
        });
        e.matches = [plain, e.matches[0]];
        e.games = [...rows, ...e.games];
      }),
      "progress-evaluation-record-2/search-more-fallbacks-than-decisions": v2Search((e) => {
        e.games[0].search.fallbacks.below_min_valid = 99;
        e.matches[0].search.counts.fallbacks.below_min_valid += 99;
      }),
      "progress-evaluation-record-2/search-unsorted-table": v2Search((e) => {
        for (const c of [e.games[0].search, e.matches[0].search.counts]) c.refusals = [{ key: "b", count: 1 }, { key: "a", count: 1 }];
      }),
      "progress-evaluation-record-2/control-without-search": v2SearchControl((e) => {
        e.matches[0].match_id = "self-no-search-argmax";
        delete e.matches[0].search;
        e.games.forEach((g: any) => ((g.match_id = "self-no-search-argmax"), delete g.search));
      }),
      "progress-evaluation-record-2/control-row-missing": v2SearchControl((e) => delete e.games[0].opponent_search),
      "progress-evaluation-record-2/control-searches": v2SearchControl((e) => {
        e.games[0].opponent_search.searched_decisions = 1;
        e.matches[0].opponent_search.counts.searched_decisions += 1;
      }),
      "progress-evaluation-record-2/control-other-identity": v2SearchControl((e) => (e.matches[0].opponent_search.identity_hash = hexOf("d"))),
      "progress-evaluation-record-2/control-mode-differs": v2SearchControl((e) => (e.matches[0].opponent.mode = "sample")),
      "progress-evaluation-record-2/control-counts-on-baseline": v2Search((e) => (e.matches[0].opponent_search = { identity_hash: searchHash, counts: e.matches[0].search.counts })),
      "progress-game-record/search-decisions-differ": shortSearch((g) => (g.search.counts.decisions += 5)),
      "progress-game-record/search-control-same-seat": shortSearch((g) => (g.opponent_search.seat = "p1")),
      "progress-game-record/search-control-other-identity": shortSearch((g) => (g.opponent_search.identity_hash = hexOf("d"))),
      "progress-game-record/search-control-without-search": shortSearch((g) => delete g.search),
      "progress-evaluation-record-2/psolve-counts-disagree": v2Solve((e) => (e.matches[0].solve.counts.worlds_asked += 1)),
      "progress-evaluation-record-2/psolve-row-missing": v2Solve((e) => delete e.games[0].solve),
      "progress-evaluation-record-2/psolve-misnamed": v2Solve((e) => renameMatch(e, "actor-rule-argmax")),
      "progress-evaluation-record-2/psolve-on-plain-match": withV2((e) => ((e.plan.preview_solve_budget_ms = 30000), (e.matches[0].solve = { identity_hash: solveHash, counts: solveCountsOf(5) }))),
      "progress-evaluation-record-2/psolve-budget-below-preview": v2Solve((e) => (e.plan.preview_solve_budget_ms = e.plan.latency_budget_ms.preview_ms - 1)),
      "progress-evaluation-record-2/psolve-no-budget": v2Solve((e) => delete e.plan.preview_solve_budget_ms),
      "progress-evaluation-record-2/budget-on-plain-record": withV2((e) => (e.plan.preview_solve_budget_ms = 30000)),
      "progress-evaluation-record-2/psolve-mixed-with-plain": v2Solve((e) => {
        const plain = { ...structuredClone(e.matches[0]), match_id: "actor-rule-argmax" };
        delete plain.solve;
        const rows = e.games.map((g: any) => {
          const row = { ...structuredClone(g), match_id: "actor-rule-argmax" };
          delete row.solve;
          return row;
        });
        e.matches = [plain, e.matches[0]];
        e.games = [...rows, ...e.games];
      }),
      "progress-evaluation-record-2/psolve-solved-over-previews": v2Solve((e) => {
        e.games[0].solve.solved = 2;
        e.matches[0].solve.counts.solved += 1;
      }),
      "progress-evaluation-record-2/psolve-unsorted-refusals": v2Solve((e) => {
        for (const c of [e.games[0].solve, e.matches[0].solve.counts]) {
          c.previews = 2;
          c.fallbacks.belief_refusal = 2;
          c.solved = 0;
          c.belief_refusals = [{ key: "b", count: 1 }, { key: "a", count: 1 }];
        }
      }),
      "progress-evaluation-record-2/psolve-refusals-over-fallbacks": v2Solve((e) => {
        for (const c of [e.games[0].solve, e.matches[0].solve.counts]) c.belief_refusals = [{ key: "a", count: 1 }];
      }),
      "progress-evaluation-record-2/psolve-control-without-solve": v2SolveControl((e) => {
        e.matches[0].match_id = "self-no-solve-argmax";
        delete e.matches[0].solve;
        e.games.forEach((g: any) => ((g.match_id = "self-no-solve-argmax"), delete g.solve));
        delete e.plan.preview_solve_budget_ms;
      }),
      "progress-evaluation-record-2/psolve-control-row-missing": v2SolveControl((e) => delete e.games[0].opponent_solve),
      "progress-evaluation-record-2/psolve-control-solves": v2SolveControl((e) => {
        e.games[0].opponent_solve.solved = 1;
        e.matches[0].opponent_solve.counts.solved += 1;
      }),
      "progress-evaluation-record-2/psolve-control-other-identity": v2SolveControl((e) => (e.matches[0].opponent_solve.identity_hash = hexOf("d"))),
      "progress-evaluation-record-2/psolve-control-mode-differs": v2SolveControl((e) => (e.matches[0].opponent.mode = "sample")),
      "progress-evaluation-record-2/psolve-control-counts-on-baseline": v2Solve((e) => (e.matches[0].opponent_solve = { identity_hash: solveHash, counts: e.matches[0].solve.counts })),
      "progress-evaluation-record-2/psolve-with-search": v2Solve((e) => {
        e.matches[0].search = { identity_hash: searchHash, counts: sumSearchCounts([searchCountsOf(1)]) };
      }),
      "progress-game-record/psolve-decisions-differ": shortSolve((g) => (g.solve.counts.decisions += 5)),
      "progress-game-record/psolve-control-same-seat": shortSolve((g) => (g.opponent_solve.seat = "p1")),
      "progress-game-record/psolve-control-other-identity": shortSolve((g) => (g.opponent_solve.identity_hash = hexOf("d"))),
      "progress-game-record/psolve-control-without-solve": shortSolve((g) => delete g.solve),
      "progress-game-record/psolve-control-solves": shortSolve((g) => (g.opponent_solve.counts.solved = 1)),
      "progress-game-record/baseline-seat-wrong": shortDamage((g) => (g.baseline.seat = "p1")),
      "progress-game-record/baseline-missing": shortDamage((g) => delete g.baseline),
      "progress-game-record/baseline-decisions-differ": shortDamage((g) => (g.baseline.counts.decisions += 5)),
      "progress-game-record/pair-wrong": withShortGame((g) => ((g.game = 3), (g.pair = 0))),
      "progress-game-record/pair-seed-wrong": withShortGame((g) => ((g.game = 1), (g.pair = 0), (g.seed = progressGameStreams(g.run_id, 1).seed))),
      "progress-game-record/chosen-not-candidate": withShortGame((g) => (g.decisions[0].chosen = "not a choice")),
      "progress-game-record/team-hash-wrong": withShortGame((g) => (g.teams.p1.team_hash = hexOf("0"))),
      "progress-game-record/log-hash-wrong": withShortGame((g) => (g.omniscient_log_sha256 = hexOf("0"))),
      "progress-game-record/seed-wrong": withShortGame((g) => (g.seed = `sodium,${"0".repeat(32)}`)),
    },
  };
}
