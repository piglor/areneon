import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { jcs, type Json } from "../src/canonical-json.ts";
import { EpisodeError, readEpisode } from "../src/episode-io.ts";
import { omniscientLogHash, outcomeWinner, progressRecordHash, ProgressRecordError, readProgressEvaluationRecord,
  readProgressEvaluationRecordV2, readProgressEvaluationRecordV3, readProgressGameRecord, readProgressGameRecordV2 } from "../src/progress-records.ts";
import { SAMPLES_DIR } from "../src/samples.ts";
import { loadTrainingSet, TrainingLoaderError } from "../src/training-loader.ts";
import { SAMPLE_FORMAT } from "../src/sample-inputs.ts";

const sample = (name: string): Record<string, any> => JSON.parse(readFileSync(join(SAMPLES_DIR, `v1/${name}.json`), "utf8")) as Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any
const EVALUATION = "progress-evaluation-record";
const GAME = "progress-game-record";

describe("ProgressEvaluationRecord", () => {
  it.each(["baseline-match", "previous-match"])("reads the valid sample %s and hashes its JCS bytes", (name) => {
    const record = readProgressEvaluationRecord(sample(`${EVALUATION}/valid/${name}`));
    expect(record.data_class).toBe("synthetic");
    expect(progressRecordHash(record)).toMatch(/^[0-9a-f]{64}$/);
    expect(JSON.parse(jcs(record as unknown as Json))).toEqual(record);
  });

  it.each([
    ["counts-disagree", "wins + ties + losses must equal games"],
    ["forfeits-disagree", "forfeits must equal the forfeited game rows"],
    ["hash-count-wrong", "game_record_hashes must number recorded_games_per_match"],
    ["hashes-unsorted", "game_record_hashes must be sorted, each once"],
    ["pairs-used-wrong", "teams.pairs_used must equal plan.games_per_match"],
    ["rows-incomplete", "there must be one game row per game"],
    ["seat-wrong", "the candidate sits on p1 for an even game"],
    ["turn-cap-ties-wrong", "turn_cap_ties must equal"],
    ["unsorted-matches", "matches must be sorted by match_id, each once"],
  ])("refuses the reader-invalid sample %s", (name, message) => {
    expect(() => readProgressEvaluationRecord(sample(`${EVALUATION}/reader-invalid/${name}`))).toThrow(ProgressRecordError);
    expect(() => readProgressEvaluationRecord(sample(`${EVALUATION}/reader-invalid/${name}`))).toThrow(message);
  });

  it.each(["public-class", "extra-field", "fractional-wins", "next-seed-derivation", "test-split", "unknown-outcome", "no-manifest-hash"])("refuses the schema-invalid sample %s", (name) => {
    expect(() => readProgressEvaluationRecord(sample(`${EVALUATION}/invalid/${name}`))).toThrow(/invalid ProgressEvaluationRecord/);
  });

  it("refuses a private class, which no committed sample may carry", () => {
    const raw = sample(`${EVALUATION}/valid/baseline-match`);
    raw.data_class = "private";
    expect(() => readProgressEvaluationRecord(raw)).toThrow(/invalid ProgressEvaluationRecord/);
    const game = sample(`${GAME}/valid/played`);
    game.data_class = "private";
    expect(() => readProgressGameRecord(game)).toThrow(/invalid ProgressGameRecord/);
  });

  it("reads the records of a run with real teams as versions of their own, under the same rules", () => {
    const hidden = (path: string, schema_version: number) => ({ ...sample(path), schema_version, data_class: "private" });
    const evaluation = hidden("progress-evaluation-record-2/valid/baseline-match", 3);
    const game = hidden(`${GAME}/valid/played`, 2);
    expect(readProgressEvaluationRecordV3(evaluation)).toEqual(evaluation);
    expect(readProgressGameRecordV2(game)).toEqual(game);
    expect(() => readProgressEvaluationRecordV2(evaluation)).toThrow(/invalid ProgressEvaluationRecordV2/);
    expect(() => readProgressGameRecord(game)).toThrow(/invalid ProgressGameRecord/);
    for (const change of [{ data_class: "synthetic" }, { schema_version: 1 }]) {
      expect(() => readProgressEvaluationRecordV3({ ...evaluation, ...change })).toThrow(/invalid ProgressEvaluationRecordV3/);
      expect(() => readProgressGameRecordV2({ ...game, ...change, ...("schema_version" in change ? {} : { schema_version: 2 }) })).toThrow(/invalid ProgressGameRecordV2/);
    }
    expect(() => readProgressEvaluationRecordV3({ ...evaluation, games: [] })).toThrow(ProgressRecordError);
    expect(() => readProgressGameRecordV2({ ...game, omniscient_log_sha256: "0".repeat(64) })).toThrow("omniscient_log_sha256 does not recompute");
  });

  it("refuses the rules the samples do not reach", () => {
    const edit = (change: (r: Record<string, any>) => void): unknown => { // eslint-disable-line @typescript-eslint/no-explicit-any
      const raw = sample(`${EVALUATION}/valid/baseline-match`);
      change(raw);
      return raw;
    };
    expect(() => readProgressEvaluationRecord(edit((r) => (r.plan.recorded_games_per_match = 3)))).toThrow(/must not exceed/);
    expect(() => readProgressEvaluationRecord(edit((r) => (r.games[0].match_id = "zzz")))).toThrow(/unknown match/);
    expect(() => readProgressEvaluationRecord(edit((r) => (r.matches[0].games = 3)))).toThrow(/games must equal plan.games_per_match/);
    expect(() => readProgressEvaluationRecord(edit((r) => (r.matches[0].turns_total = 1)))).toThrow(/turns_total/);
    expect(() => readProgressEvaluationRecord(edit((r) => (r.games[1].pair = 0)))).toThrow(/pair equal to the game/);
    expect(() =>
      readProgressEvaluationRecord(
        edit((r) =>
          (r.matches[0].forfeits = [
            { side: "candidate", cause: "x", count: 1 },
            { side: "candidate", cause: "x", count: 1 },
          ]),
        ),
      ),
    ).toThrow(/forfeits must be sorted/);
  });

  it("counts a forfeit by the opponent as a win, and a tie past max_turns as a turn-cap tie", () => {
    const raw = sample(`${EVALUATION}/valid/baseline-match`);
    const match = raw.matches[0];
    Object.assign(match, { wins: 1, ties: 1, losses: 0, turn_cap_ties: 1, turns_total: 127, forfeits: [{ side: "opponent", cause: "crash", count: 1 }] });
    raw.games[0].outcome = { kind: "played", winner: "tie", turns: 120 };
    raw.games[1].outcome = { kind: "forfeit", loser: "opponent", cause: "crash", request_seq: 2, turns: 7 };
    expect(readProgressEvaluationRecord(raw).matches[0]?.turn_cap_ties).toBe(1);
  });
});

describe("ProgressEvaluationRecordV2 (both seats, ADR-017 erratum E2)", () => {
  const V2 = "progress-evaluation-record-2";
  it.each(["baseline-match", "previous-match", "anchor-match", "run-match", "ablation-match"])("reads the valid sample %s and hashes its JCS bytes", (name) => {
    const record = readProgressEvaluationRecordV2(sample(`${V2}/valid/${name}`));
    expect(record.schema_version).toBe(2);
    expect(progressRecordHash(record)).toMatch(/^[0-9a-f]{64}$/);
    expect(JSON.parse(jcs(record as unknown as Json))).toEqual(record);
  });

  it.each([
    ["counts-disagree", "wins + ties + losses must equal games"],
    ["pair-is-game", "pair equal to the game divided by two"],
    ["seat-wrong", "the candidate sits on p1 for an even game"],
    ["odd-games", "must be even"],
    ["pairs-used-wrong", "teams.pairs_used must be half the largest"],
    ["rows-incomplete", "there must be one game row per game"],
    ["anchor-games-missing", "present exactly when the record has anchor matches"],
    ["anchor-plan-without-match", "present exactly when the record has anchor matches"],
    ["anchor-games-odd", "must be even"],
    ["anchor-not-earlier", "plays an earlier generation"],
    ["anchor-misnamed", "is named anchor-g<generation>-<mode>"],
    ["run-games-missing", "present exactly when the record has cross-run matches"],
    ["run-plan-without-match", "present exactly when the record has cross-run matches"],
    ["run-games-odd", "must be even"],
    ["run-misnamed", "is named run-<mode>"],
    ["run-same-run-id", "is named run-<mode>"],
    ["ablation-vs-anchor", "an ablation match plays a scripted baseline"],
    ["ablation-misnamed", "named preview-<variant>-<baseline>-<mode>"],
    ["ablation-not-earlier", "comes from an earlier generation"],
  ])("refuses the reader-invalid sample %s", (name, message) => {
    expect(() => readProgressEvaluationRecordV2(sample(`${V2}/reader-invalid/${name}`))).toThrow(ProgressRecordError);
    expect(() => readProgressEvaluationRecordV2(sample(`${V2}/reader-invalid/${name}`))).toThrow(message);
  });

  it.each(["public-class", "schema-version-1", "fractional-wins", "anchor-no-generation", "run-no-run-id", "ablation-no-checkpoint"])("refuses the schema-invalid sample %s", (name) => {
    expect(() => readProgressEvaluationRecordV2(sample(`${V2}/invalid/${name}`))).toThrow(/invalid ProgressEvaluationRecordV2/);
  });

  it("plays an ablation in argmax only and never beside ordinary matches", () => {
    const sampleMode = sample(`${V2}/valid/ablation-match`);
    sampleMode.matches[0].mode = "sample";
    expect(() => readProgressEvaluationRecordV2(sampleMode)).toThrow(/played in argmax/);
    const mixed = sample(`${V2}/valid/ablation-match`);
    const ordinary = sample(`${V2}/valid/baseline-match`);
    mixed.matches.unshift(ordinary.matches[0]);
    mixed.games.unshift(...ordinary.games);
    expect(() => readProgressEvaluationRecordV2(mixed)).toThrow(/ablation matches only/);
  });

  it("is a different version from v1: each reader refuses the other's record", () => {
    expect(() => readProgressEvaluationRecord(sample(`${V2}/valid/baseline-match`))).toThrow(/invalid ProgressEvaluationRecord/);
    expect(() => readProgressEvaluationRecordV2(sample(`${EVALUATION}/valid/baseline-match`))).toThrow(/invalid ProgressEvaluationRecordV2/);
  });

  it("refuses unknown matches, unordered rows and a recorded count above the games", () => {
    const stray = sample(`${V2}/valid/baseline-match`);
    stray.games[0].match_id = "zzz";
    expect(() => readProgressEvaluationRecordV2(stray)).toThrow(/unknown match/);
    const unordered = sample(`${V2}/valid/anchor-match`);
    unordered.matches.push({ ...unordered.matches[0], match_id: "anchor-g0-argmax", mode: "argmax" });
    unordered.games.push(...unordered.games.map((g: Record<string, unknown>) => ({ ...g, match_id: "anchor-g0-argmax" })));
    unordered.games.reverse();
    expect(() => readProgressEvaluationRecordV2(unordered)).toThrow();
    const recorded = sample(`${V2}/valid/baseline-match`);
    recorded.plan.recorded_games_per_match = 5;
    expect(() => readProgressEvaluationRecordV2(recorded)).toThrow(/must not exceed/);
    const sorted = sample(`${V2}/valid/baseline-match`);
    sorted.matches.push({ ...sorted.matches[0], match_id: "a-first" });
    expect(() => readProgressEvaluationRecordV2(sorted)).toThrow(/sorted by match_id/);
    const hashes = sample(`${V2}/valid/baseline-match`);
    hashes.matches[0].game_record_hashes = [];
    expect(() => readProgressEvaluationRecordV2(hashes)).toThrow(/must number recorded_games_per_match/);
    const unsorted = sample(`${V2}/valid/baseline-match`);
    unsorted.plan.recorded_games_per_match = 2;
    unsorted.matches[0].game_record_hashes = ["f".repeat(64), "1".repeat(64)];
    expect(() => readProgressEvaluationRecordV2(unsorted)).toThrow(/sorted, each once/);
  });
});

describe("ProgressGameRecord", () => {
  it.each(["played", "forfeit", "played-pair"])("reads the valid sample %s", (name) => {
    const record = readProgressGameRecord(sample(`${GAME}/valid/${name}`));
    expect(record.data_class).toBe("synthetic");
    expect(record.omniscient_log_sha256).toBe(omniscientLogHash(record.omniscient_log));
  });

  it.each([
    ["chosen-not-candidate", "is not among its candidates"],
    ["log-hash-wrong", "omniscient_log_sha256 does not recompute"],
    ["seed-wrong", "progress-seed/1"],
    ["pair-seed-wrong", "progress-seed/1"],
    ["pair-wrong", "pair must be the game index divided by two"],
    ["team-hash-wrong", "team hash of p1"],
  ])("refuses the reader-invalid sample %s", (name, message) => {
    expect(() => readProgressGameRecord(sample(`${GAME}/reader-invalid/${name}`))).toThrow(message);
  });

  it.each(["public-class", "extra-field", "bad-seed-form", "unknown-outcome", "no-log-hash"])("refuses the schema-invalid sample %s", (name) => {
    expect(() => readProgressGameRecord(sample(`${GAME}/invalid/${name}`))).toThrow(/invalid ProgressGameRecord/);
  });

  it("gives the engine's winner of an outcome by seat", () => {
    expect(outcomeWinner({ kind: "played", winner: "p2", turns: 1 })).toBe("p2");
    expect(outcomeWinner({ kind: "played", winner: "tie", turns: 1 })).toBeNull();
    expect(outcomeWinner({ kind: "forfeit", loser: "p1", cause: "crash", request_seq: 1, turns: 1 })).toBe("p2");
    expect(outcomeWinner({ kind: "forfeit", loser: "p2", cause: "crash", request_seq: 1, turns: 1 })).toBe("p1");
  });

  it("is not an Episode: the Episode reader and the training loader refuse it", async () => {
    const game = readProgressGameRecord(sample(`${GAME}/valid/played`));
    await expect(readEpisode(game, { known_synthetic: new Set() })).rejects.toThrow(EpisodeError);
    await expect(loadTrainingSet({ episodes: [game as never], evaluation_manifests: [], known_synthetic: new Set(), behaviour_policy_id: "policy:x" })).rejects.toThrow(TrainingLoaderError);
  });
});

describe("the damage-aware baseline's counts (ADR-018 sections 4 and 5)", () => {
  const V2 = "progress-evaluation-record-2";
  it("reads the valid samples and hashes them", () => {
    const record = readProgressEvaluationRecordV2(sample(`${V2}/valid/damage-aware-match`));
    expect(record.matches[0]?.baseline?.identity_hash).toMatch(/^[0-9a-f]{64}$/);
    expect(readProgressGameRecord(sample(`${GAME}/valid/damage-aware`)).baseline?.seat).toBe("p2");
  });

  it("reads the damage-aware@v3 samples under their own match id (#1183)", () => {
    const record = readProgressEvaluationRecordV2(sample(`${V2}/valid/damage-aware-v3-match`));
    expect(record.matches[0]).toMatchObject({ match_id: "damage-aware-v3-argmax", opponent: { kind: "baseline", policy_id: "damage-aware@v3" } });
    expect(record.matches[0]?.baseline?.identity_hash).toMatch(/^[0-9a-f]{64}$/);
    const game = readProgressGameRecord(sample(`${GAME}/valid/damage-aware-v3`));
    expect(game).toMatchObject({ match_id: "damage-aware-v3-argmax", baseline: { seat: "p2" } });
    expect(game.policies.p2).toBe("damage-aware@v3");
  });

  it.each([
    ["baseline-counts-disagree", "baseline.counts must be the sum"],
    ["baseline-row-missing", "carries baseline counts in its summary and in every game row"],
    ["baseline-on-other-match", "only a damage-aware match carries baseline counts"],
    ["baseline-probe-runs-exceed-queries", "probe runs, unsupported queries and probe refusals cannot exceed queries"],
    ["baseline-identities-differ", "one baseline identity hash"],
  ])("refuses the evaluation sample %s", (name, message) => {
    expect(() => readProgressEvaluationRecordV2(sample(`${V2}/reader-invalid/${name}`))).toThrow(message);
  });

  it.each([
    ["baseline-seat-wrong", "baseline.seat must be the one seat"],
    ["baseline-missing", "must carry the baseline counts"],
    ["baseline-decisions-differ", "baseline.counts.decisions must be the baseline seat's decisions"],
  ])("refuses the game sample %s", (name, message) => {
    expect(() => readProgressGameRecord(sample(`${GAME}/reader-invalid/${name}`))).toThrow(message);
  });

  it("refuses preview and scored decisions above the decisions, and unsupported queries above the queries", () => {
    const game = sample(`${GAME}/valid/damage-aware`);
    game.baseline.counts.preview_decisions = game.baseline.counts.decisions;
    expect(() => readProgressGameRecord(game)).toThrow("preview and scored decisions cannot exceed decisions");
    const other = sample(`${GAME}/valid/damage-aware`);
    other.baseline.counts.unsupported_queries = other.baseline.counts.queries + 1;
    expect(() => readProgressGameRecord(other)).toThrow("unsupported queries and probe refusals cannot exceed queries");
  });

  it("allows one unanswered request when the game ended in a forfeit", () => {
    const game = sample(`${GAME}/valid/damage-aware`);
    game.outcome = { kind: "forfeit", loser: "p1", cause: "crash", request_seq: 9, turns: 3 };
    game.baseline.counts.decisions += 1;
    expect(() => readProgressGameRecord(game)).not.toThrow();
  });
});

describe("probe_refusals of the damage-aware counts (optional, written only above 0)", () => {
  it("is summed from the rows into the match, and may not exceed the queries", () => {
    const record = sample("progress-evaluation-record-2/valid/damage-aware-match");
    for (const row of record.games) row.baseline_counts.probe_refusals = 1;
    record.matches[0].baseline.counts.probe_refusals = record.games.length;
    expect(() => readProgressEvaluationRecordV2(record)).not.toThrow();
    record.matches[0].baseline.counts.probe_refusals += 1;
    expect(() => readProgressEvaluationRecordV2(record)).toThrow("baseline.counts must be the sum");
    const over = sample("progress-evaluation-record-2/valid/damage-aware-match");
    over.games[0].baseline_counts.probe_refusals = over.games[0].baseline_counts.queries + 1;
    over.matches[0].baseline.counts.probe_refusals = over.games[0].baseline_counts.probe_refusals;
    expect(() => readProgressEvaluationRecordV2(over)).toThrow("probe refusals cannot exceed queries");
  });
});

describe("the opponent sheet counts of a sheet pair (ADR-025 erratum E4 point 5)", () => {
  const V2 = "progress-evaluation-record-2";
  it("reads the valid sample: the candidate seat's counts in every row and summed in the match", () => {
    const record = readProgressEvaluationRecordV2(sample(`${V2}/valid/sheet-match`));
    expect(record.matches[0]?.sheet).toEqual({ requests: 40, refused: 4, refusals: [{ code: "reader_flagged", count: 4 }] });
    expect(record.games.every((g) => g.sheet?.requests === 10)).toBe(true);
  });

  it.each([
    ["sheet-counts-disagree", "sheet must be the sum of the game rows"],
    ["sheet-row-missing", "carries them in every game row"],
    ["sheet-on-rows-only", "only a match with sheet counts in its summary"],
    ["sheet-refused-over-requests", "more blocks refused than built"],
    ["sheet-refusals-do-not-add-up", "do not add up to refused"],
  ])("refuses the reader-invalid sample %s", (name, message) => {
    expect(() => readProgressEvaluationRecordV2(sample(`${V2}/reader-invalid/${name}`))).toThrow(message);
  });

  it.each(["sheet-fractional-count", "sheet-unknown-field"])("refuses the schema-invalid sample %s", (name) => {
    expect(() => readProgressEvaluationRecordV2(sample(`${V2}/invalid/${name}`))).toThrow(/invalid ProgressEvaluationRecordV2/);
  });
});

describe("the open-sheet matches and game_manifests (ADR-027 section 5a, ADR-017 erratum E4)", () => {
  const V2 = "progress-evaluation-record-2";
  it("reads the valid sample: the closed match and its open twin, both manifests listed", () => {
    const record = readProgressEvaluationRecordV2(sample(`${V2}/valid/open-match`));
    expect(record.matches.map((m) => [m.match_id, m.team_sheets])).toEqual([["actor-rule-argmax", undefined], ["open-actor-rule-argmax", "open"]]);
    expect(record.game_manifests?.map((m) => m.format_id).sort()).toEqual([SAMPLE_FORMAT, `${SAMPLE_FORMAT}bo3`]);
  });

  it.each([
    ["open-stated-closed", "never stated"],
    ["open-misnamed", "named open-<name> exactly when"],
    ["open-name-without-field", "present exactly when the record has open-sheet matches"],
    ["open-manifests-missing", "present exactly when the record has open-sheet matches"],
    ["manifests-without-open-match", "present exactly when the record has open-sheet matches"],
    ["open-manifests-unsorted", "sorted by their JCS bytes"],
    ["open-manifests-lack-closed", "version_manifest must be one of game_manifests"],
    ["open-manifests-one-format", "must hold two formats"],
    ["open-manifests-other-commit", "share one engine commit and one regulation"],
    ["open-vs-anchor", "scripted baseline or another run's pair"],
    ["open-with-sheet-counts", "names its source engine-sheet"]
  ])("refuses the reader-invalid sample %s", (name, message) => {
    expect(() => readProgressEvaluationRecordV2(sample(`${V2}/reader-invalid/${name}`))).toThrow(message);
  });

  it.each(["open-team-sheets-unknown", "open-one-manifest", "open-manifest-extra-field"])("refuses the schema-invalid sample %s", (name) => {
    expect(() => readProgressEvaluationRecordV2(sample(`${V2}/invalid/${name}`))).toThrow(/invalid ProgressEvaluationRecordV2/);
  });

  it("names the match of an open extra play mode by its closed twin's name", () => {
    const record = sample(`${V2}/valid/open-match`);
    const twin = record.matches[1];
    twin.match_id = "open-actor-rule-sample-t500000";
    twin.mode = "sample";
    twin.temperature_ppm = 500000;
    record.games.forEach((g: { match_id: string }, i: number) => i >= 4 && (g.match_id = twin.match_id));
    expect(readProgressEvaluationRecordV2(record).matches[1]?.temperature_ppm).toBe(500000);
  });
});

describe("the block source of a match and the oracle-sheet diagnostic (ADR-027 sections 5a and 7)", () => {
  type Loose = ReturnType<typeof sample>;
  const V2 = "progress-evaluation-record-2";
  const NOTICE = "oracle sheet: hidden information, diagnostic only, never a result";
  const HASH = "ab".repeat(32);
  /** The closed sheet match, with the given source named. */
  const closed = (source?: { kind: string; hash: string }): Loose => {
    const record = sample(`${V2}/valid/sheet-match`);
    if (source !== undefined) record.matches[0].sheet_source = source;
    return record;
  };
  /** The same match renamed (summary and rows). */
  const named = (record: Loose, id: string): Loose => {
    record.matches[0].match_id = id;
    for (const row of record.games) row.match_id = id;
    return record;
  };
  /** The open twin of the sample, with sheet counts in its rows and summary. */
  const openWithSheet = (source?: { kind: string; hash: string }): Loose => {
    const record = sample(`${V2}/valid/open-match`);
    const sheet = { requests: 40, refused: 4, refusals: [{ code: "reader_flagged", count: 4 }] };
    record.matches[1].sheet = sheet;
    if (source !== undefined) record.matches[1].sheet_source = source;
    for (const row of record.games) if (row.match_id === "open-actor-rule-argmax") row.sheet = { requests: 10, refused: 1, refusals: [{ code: "reader_flagged", count: 1 }] };
    return record;
  };

  it("reads a closed match naming belief or revealed-only, an open match naming engine-sheet, and a match that names none (an older record)", () => {
    expect(readProgressEvaluationRecordV2(closed({ kind: "belief", hash: HASH })).matches[0]?.sheet_source).toEqual({ kind: "belief", hash: HASH });
    expect(readProgressEvaluationRecordV2(closed({ kind: "revealed-only", hash: HASH })).matches[0]?.sheet_source?.kind).toBe("revealed-only");
    expect(readProgressEvaluationRecordV2(closed()).matches[0]?.sheet_source).toBeUndefined();
    expect(readProgressEvaluationRecordV2(openWithSheet({ kind: "engine-sheet", hash: HASH })).matches[1]?.sheet_source?.kind).toBe("engine-sheet");
  });

  it("reads an oracle match: closed, source oracle-diagnostic, the notice; the match is named oracle-<name>", () => {
    const record = named(closed({ kind: "oracle-diagnostic", hash: HASH }), "oracle-actor-rule-argmax");
    record.matches[0].diagnostic = NOTICE;
    const read = readProgressEvaluationRecordV2(record);
    expect(read.matches[0]?.diagnostic).toBe(NOTICE);
    expect(read.matches[0]?.sheet_source?.kind).toBe("oracle-diagnostic");
  });

  it("refuses a source that does not fit its match", () => {
    const sourceWithoutCounts = sample(`${V2}/valid/baseline-match`);
    sourceWithoutCounts.matches[0].sheet_source = { kind: "belief", hash: HASH };
    expect(() => readProgressEvaluationRecordV2(sourceWithoutCounts)).toThrow("sheet_source is present only with sheet counts");
    expect(() => readProgressEvaluationRecordV2(openWithSheet({ kind: "belief", hash: HASH }))).toThrow("names its source engine-sheet");
    expect(() => readProgressEvaluationRecordV2(closed({ kind: "engine-sheet", hash: HASH }))).toThrow("only an open-sheet match carries the engine-sheet source");
    expect(() => readProgressEvaluationRecordV2(closed({ kind: "oracle-diagnostic", hash: HASH }))).toThrow("only an oracle-<name> match carries the oracle-diagnostic source");
  });

  it("refuses an oracle match without its notice, the notice on any other match, and an oracle match that is not a closed baseline or run match with oracle counts", () => {
    const oracle = (change: (record: Loose) => void = () => undefined): Loose => {
      const record = named(closed({ kind: "oracle-diagnostic", hash: HASH }), "oracle-actor-rule-argmax");
      record.matches[0].diagnostic = NOTICE;
      change(record);
      return record;
    };
    expect(() => readProgressEvaluationRecordV2(oracle((r) => delete r.matches[0].diagnostic))).toThrow("the oracle notice is present exactly on an oracle-<name> match");
    const notOracle = closed({ kind: "belief", hash: HASH });
    notOracle.matches[0].diagnostic = NOTICE;
    expect(() => readProgressEvaluationRecordV2(notOracle)).toThrow("the oracle notice is present exactly on an oracle-<name> match");
    expect(() => readProgressEvaluationRecordV2(oracle((r) => (r.matches[0].sheet_source.kind = "belief")))).toThrow("carries sheet counts of source oracle-diagnostic");
    expect(() => readProgressEvaluationRecordV2(oracle((r) => { r.matches[0].opponent = { kind: "previous", policy_id: `policy:${HASH}`, checkpoints: { preview: "1".repeat(64), battle: "2".repeat(64) } }; }))).toThrow("plays a scripted baseline or another run's pair");
    expect(() => readProgressEvaluationRecordV2(oracle((r) => { r.matches[0].candidate_preview = { kind: "random" }; }))).toThrow("not a search, solver or ablation match");
    const wrongNotice = oracle();
    wrongNotice.matches[0].diagnostic = "a result";
    expect(() => readProgressEvaluationRecordV2(wrongNotice)).toThrow(/invalid ProgressEvaluationRecordV2/);
  });

  it("refuses an oracle match that has no sheet counts", () => {
    const noCounts = sample(`${V2}/valid/baseline-match`);
    named(noCounts, "oracle-actor-rule-argmax");
    noCounts.matches[0].diagnostic = NOTICE;
    expect(() => readProgressEvaluationRecordV2(noCounts)).toThrow("carries sheet counts of source oracle-diagnostic");
  });
});

describe("the search candidate's counts and the self-no-search control (ADR-026 section 5)", () => {
  const V2 = "progress-evaluation-record-2";
  it("reads the valid samples, the control's with its own counts", () => {
    const against = readProgressEvaluationRecordV2(sample(`${V2}/valid/search-match`));
    expect(against.matches[0]).toMatchObject({ match_id: "search-actor-rule-argmax", search: { identity_hash: "e".repeat(64) } });
    const control = readProgressEvaluationRecordV2(sample(`${V2}/valid/search-self-no-search-match`));
    expect(control.matches[0]?.opponent).toMatchObject({ kind: "self-no-search", mode: "argmax" });
    expect(control.matches[0]?.opponent_search?.counts.searched_decisions).toBe(0);
    expect(readProgressGameRecord(sample(`${GAME}/valid/search`)).search?.seat).toBe("p1");
    expect(readProgressGameRecord(sample(`${GAME}/valid/search-control`)).opponent_search?.seat).toBe("p2");
  });

  it.each([
    ["search-counts-disagree", "search.counts must be the sum"],
    ["search-row-missing", "carries search counts in its summary and in every game row"],
    ["search-misnamed", "named search-<opponent>-<mode> exactly when"],
    ["search-on-plain-match", "named search-<opponent>-<mode> exactly when"],
    ["search-mixed-with-plain", "search matches only"],
    ["search-more-fallbacks-than-decisions", "cannot exceed decisions"],
    ["search-unsorted-table", "refusals must be sorted by key"],
    ["control-without-search", "only a search match carries search counts"],
    ["control-row-missing", "carries the control's counts in its summary and in every game row"],
    ["control-searches", "the no-search control searches nothing"],
    ["control-other-identity", "the control's identity hash"],
    ["control-mode-differs", "plays the pair in the match's mode"],
    ["control-counts-on-baseline", "only a self-no-search match carries the control's counts"],
  ])("refuses the reader-invalid sample %s", (name, message) => {
    expect(() => readProgressEvaluationRecordV2(sample(`${V2}/reader-invalid/${name}`))).toThrow(message);
  });

  it.each(["search-fractional-count", "search-no-fallbacks", "self-no-search-no-mode"])("refuses the schema-invalid sample %s", (name) => {
    expect(() => readProgressEvaluationRecordV2(sample(`${V2}/invalid/${name}`))).toThrow(/invalid ProgressEvaluationRecordV2/);
  });

  it.each([
    ["search-decisions-differ", "search seat's decisions"],
    ["search-control-same-seat", "seat the search does not hold"],
    ["search-control-other-identity", "the control's identity hash"],
    ["search-control-without-search", "belongs to a game that carries search"],
  ])("refuses the stored game %s", (name, message) => {
    expect(() => readProgressGameRecord(sample(`${GAME}/reader-invalid/${name}`))).toThrow(message);
  });

  it("refuses a search-less game's control, a bad schema field and a search match with a Preview variant or two identities", () => {
    expect(() => readProgressGameRecord(sample(`${GAME}/invalid/search-no-identity`))).toThrow(/invalid ProgressGameRecord/);
    const preview = sample(`${V2}/valid/search-match`);
    preview.matches[0].candidate_preview = { kind: "random" };
    expect(() => readProgressEvaluationRecordV2(preview)).toThrow(/no Preview variant/);
    const two = sample(`${V2}/valid/search-match`);
    two.matches.push({ ...structuredClone(two.matches[0]), match_id: "search-random-legal-argmax", search: { ...two.matches[0].search, identity_hash: "d".repeat(64) } });
    two.games.push(...two.games.map((g: Record<string, unknown>) => ({ ...structuredClone(g), match_id: "search-random-legal-argmax" })));
    two.matches[1].game_record_hashes = two.matches[0].game_record_hashes;
    expect(() => readProgressEvaluationRecordV2(two)).toThrow(/one search identity hash/);
  });
});

describe("the Team Preview solver candidate's counts and the self-no-solve control (ADR-029 section 8)", () => {
  const V2 = "progress-evaluation-record-2";
  it("reads the valid samples, the control's with its own counts", () => {
    const against = readProgressEvaluationRecordV2(sample(`${V2}/valid/psolve-match`));
    expect(against.matches[0]).toMatchObject({ match_id: "psolve-actor-rule-argmax", solve: { identity_hash: "c".repeat(64) } });
    expect(against.plan.preview_solve_budget_ms).toBe(30000);
    const control = readProgressEvaluationRecordV2(sample(`${V2}/valid/psolve-self-no-solve-match`));
    expect(control.matches[0]?.opponent).toMatchObject({ kind: "self-no-solve", mode: "argmax" });
    expect(control.matches[0]?.opponent_solve?.counts.solved).toBe(0);
    expect(readProgressGameRecord(sample(`${GAME}/valid/psolve`)).solve?.seat).toBe("p1");
    expect(readProgressGameRecord(sample(`${GAME}/valid/psolve-control`)).opponent_solve?.seat).toBe("p2");
  });

  it.each([
    ["psolve-counts-disagree", "solve.counts must be the sum"],
    ["psolve-row-missing", "carries solver counts in its summary and in every game row"],
    ["psolve-misnamed", "named psolve-<opponent>-<mode> exactly when"],
    ["psolve-on-plain-match", "named psolve-<opponent>-<mode> exactly when"],
    ["psolve-mixed-with-plain", "solver matches only"],
    ["psolve-budget-below-preview", "at least latency_budget_ms.preview_ms"],
    ["psolve-no-budget", "preview_solve_budget_ms is present exactly when"],
    ["budget-on-plain-record", "preview_solve_budget_ms is present exactly when"],
    ["psolve-with-search", "never both"],
    ["psolve-solved-over-previews", "cannot exceed Team Previews"],
    ["psolve-unsorted-refusals", "belief_refusals must be sorted by key"],
    ["psolve-refusals-over-fallbacks", "cannot exceed the belief_refusal fallbacks"],
    ["psolve-control-without-solve", "only a solver match carries solver counts"],
    ["psolve-control-row-missing", "carries the control's counts in its summary and in every game row"],
    ["psolve-control-solves", "the no-solve control solves nothing"],
    ["psolve-control-other-identity", "the control's identity hash"],
    ["psolve-control-mode-differs", "plays the pair in the match's mode"],
    ["psolve-control-counts-on-baseline", "only a self-no-solve match carries the control's counts"],
  ])("refuses the reader-invalid sample %s", (name, message) => {
    expect(() => readProgressEvaluationRecordV2(sample(`${V2}/reader-invalid/${name}`))).toThrow(message);
  });

  it.each(["psolve-fractional-count", "psolve-no-fallbacks", "psolve-unknown-payoff-field", "self-no-solve-no-mode"])("refuses the schema-invalid sample %s", (name) => {
    expect(() => readProgressEvaluationRecordV2(sample(`${V2}/invalid/${name}`))).toThrow(/invalid ProgressEvaluationRecordV2/);
  });

  it.each([
    ["psolve-decisions-differ", "solver seat's decisions"],
    ["psolve-control-same-seat", "seat the solver does not hold"],
    ["psolve-control-other-identity", "the control's identity hash"],
    ["psolve-control-without-solve", "belongs to a game that carries solve"],
    ["psolve-control-solves", "the no-solve control solves nothing"],
  ])("refuses the stored game %s", (name, message) => {
    expect(() => readProgressGameRecord(sample(`${GAME}/reader-invalid/${name}`))).toThrow(message);
  });

  it("refuses a bad schema field, an extra play mode, two identities, too many worlds and a game with both search and solve", () => {
    expect(() => readProgressGameRecord(sample(`${GAME}/invalid/psolve-no-identity`))).toThrow(/invalid ProgressGameRecord/);
    const two = sample(`${V2}/valid/psolve-match`);
    two.matches.push({ ...structuredClone(two.matches[0]), match_id: "psolve-random-legal-argmax", solve: { ...two.matches[0].solve, identity_hash: "d".repeat(64) } });
    two.games.push(...two.games.map((g: Record<string, unknown>) => ({ ...structuredClone(g), match_id: "psolve-random-legal-argmax" })));
    two.matches[1].game_record_hashes = two.matches[0].game_record_hashes;
    expect(() => readProgressEvaluationRecordV2(two)).toThrow(/one solver identity hash/);
    const worlds = sample(`${V2}/valid/psolve-match`);
    for (const c of [worlds.games[0].solve, worlds.matches[0].solve.counts]) c.worlds_refused = 99;
    expect(() => readProgressEvaluationRecordV2(worlds)).toThrow(/cannot exceed worlds asked/);
    const extra = sample(`${V2}/valid/psolve-match`);
    extra.matches[0].mode = "sample";
    extra.matches[0].temperature_ppm = 250000;
    expect(() => readProgressEvaluationRecordV2(extra)).toThrow(/not a search, solver or ablation match/);
    const previews = sample(`${V2}/valid/psolve-match`);
    for (const c of [previews.games[0].solve, previews.matches[0].solve.counts]) c.previews = c.decisions + 1;
    expect(() => readProgressEvaluationRecordV2(previews)).toThrow(/Team Previews cannot exceed decisions/);
    const both = sample(`${GAME}/valid/psolve`);
    both.search = { seat: "p1", identity_hash: "e".repeat(64), counts: sample(`${V2}/valid/search-match`).games[0].search };
    expect(() => readProgressGameRecord(both)).toThrow(/never both/);
  });
});
