// The progress evaluation of a pair that reads the opponent sheet (ADR-025 erratum E4 point 5, ADR-027 slice 5): with the real engine,
// the real opponent model and a stand-in worker that states the source and re-reads every query as the real client does. The
// candidate seat's block counts are in each game row and summed in the match, the record reads back, a rerun gives the same bytes.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { ACTIVE_OPEN_FORMAT, actorRule, engineSheetHashOf, jcs, type Json, loadMechanicsConfig, loadRulesSnapshot, type PolicyClient, type PolicyQueryInput, playProgress, type ProgressOptions, readPolicyQuery, readProgressEvaluationRecordV2, REVEALED_ONLY_HASH, readTrainingRunConfig, resolveFormat } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { readerSha256 } from "../../public-state/src/index.ts";
import { goldenTeamVocabulary } from "../../showdown-bridge/src/golden.ts";
import { checkScenario } from "../../showdown-bridge/src/mechanics-scenario.ts";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { createBeliefFeatures } from "../src/belief-features.ts";
import { DATASETS_DIR } from "../src/fixtures.ts";
import { datasetValidationPool } from "../src/progress-pool.ts";
import { setupFor } from "./search-actor-support.ts";
import { engine, FORMAT } from "./support.ts";
import { activeFormatSample } from "@areneon/showdown-bridge";

const ROOT = new URL("../../..", import.meta.url).pathname;
const SOURCE = join(DATASETS_DIR(FORMAT), "fixtures-v1");
const tiny = activeFormatSample(JSON.parse(readFileSync(join(ROOT, "fixtures/contracts/v1/training-run-config/valid/tiny.json"), "utf8"))) as Record<string, unknown>;
const config = readTrainingRunConfig({ ...tiny, generation: { ...(tiny.generation as object), max_turns: 2 }, team_dataset: { path: SOURCE, dataset_hash: verifiedDatasetHash(engine, SOURCE, FORMAT) } });
const pool = datasetValidationPool(engine, config);
const checkpoints = { preview: "1".repeat(64), battle: "2".repeat(64) };
const vocabulary = goldenTeamVocabulary();
const manifest = resolveFormat(engine, FORMAT, loadRulesSnapshot(engine.commit)).manifest;
const port = createBeliefFeatures({ engine, vocabulary, reader_sha256: readerSha256(), manifest });
const sheet = { engine, vocabulary, port, scenario_id: checkScenario(engine, loadMechanicsConfig(FORMAT)) };

/** A worker that states the source, re-reads each query and plays the actor rule; it records the blocks it was sent. */
class Worker implements PolicyClient {
  readonly sheetSource: { feature_set: string; feature_set_hash: string };
  readonly blocks: unknown[] = [];
  /** The kinds of block the worker was sent. */
  readonly kinds = new Set<string>();
  constructor(stated: string = port.features_hash) {
    this.sheetSource = { feature_set: "opponent-sheet/1", feature_set_hash: stated };
  }
  beginGame(): Promise<void> {
    return Promise.resolve();
  }
  ask(_battle: string, query: PolicyQueryInput): ReturnType<PolicyClient["ask"]> {
    readPolicyQuery({ ...query, query_id: 1 });
    this.blocks.push(query.opponent_sheet);
    this.kinds.add(query.opponent_sheet?.source.kind as string);
    const open = query.candidates.filter((c) => !c.pending).map((c) => c.choice);
    const pending = query.candidates.filter((c) => c.pending).map((c) => c.choice);
    return Promise.resolve({ schema_version: 1 as const, identity: query.identity, choice: actorRule({ choices: open, pending }), source_policy_id: query.policy_id, elapsed_ms: 0, deadline_outcome: "in_budget" as const });
  }
}

const options = (client: Worker, change: Partial<ProgressOptions> = {}): ProgressOptions => ({
  engine,
  config,
  generation: 1,
  generation_manifest_sha256: "a".repeat(64),
  checkpoints,
  policy_ids: { sample: `policy:${"c".repeat(64)}`, argmax: `policy:${"d".repeat(64)}` },
  client,
  pool,
  games: 2,
  record_games: 2,
  training_teams: new Set(),
  league_seeds: new Set(),
  sheet,
  ...change,
});

describe("a sheet pair in the progress evaluation", () => {
  it("counts the candidate seat's blocks per game and per match, reads back and reruns to the same bytes", async () => {
    const worker = new Worker();
    const first = await playProgress(options(worker));
    const { record } = first;
    expect(record.matches.length).toBe(4); // two baselines, two modes
    for (const match of record.matches) {
      const rows = record.games.filter((g) => g.match_id === match.match_id);
      expect(rows).toHaveLength(2);
      expect(rows.every((g) => g.sheet !== undefined && g.sheet.requests > 0)).toBe(true);
      expect(match.sheet?.requests).toBe(rows.reduce((s, g) => s + (g.sheet?.requests ?? 0), 0));
      expect(match.sheet?.refused).toBe(rows.reduce((s, g) => s + (g.sheet?.refused ?? 0), 0));
    }
    expect(worker.blocks.length).toBeGreaterThan(0);
    expect(worker.blocks.every((b) => b !== undefined)).toBe(true);
    expect(readProgressEvaluationRecordV2(JSON.parse(jcs(record as unknown as Json)))).toEqual(record);
    const second = await playProgress(options(new Worker()));
    expect(jcs(second.record as unknown as Json)).toBe(jcs(record as unknown as Json));
  }, 600_000);

  it("a pair without the option has no counts, and a search candidate is refused beside a sheet pair", async () => {
    const plain = await playProgress(options(new Worker(), { sheet: undefined as never }));
    expect(plain.record.matches.every((m) => m.sheet === undefined)).toBe(true);
    await expect(playProgress(options(new Worker(), { search: { setup: setupFor(), mode: "argmax" } }))).rejects.toThrow(/opponent_sheet is not searched/);
  }, 600_000);
});

describe("the block source of a sheet pair, in both regimes (ADR-027 sections 5a and 8)", () => {
  const OPEN = ACTIVE_OPEN_FORMAT;
  const closedHash = port.features_hash;
  const openHash = engineSheetHashOf(port.features_hash);

  it("gives a closed match the belief and an open match the engine sheet, names each source in the match, and reruns to the same bytes", async () => {
    const worker = new Worker();
    const first = await playProgress(options(worker, { open_format: OPEN }));
    const { record } = first;
    const open = record.matches.filter((m) => m.team_sheets === "open");
    const closed = record.matches.filter((m) => m.team_sheets === undefined);
    expect(open.length).toBeGreaterThan(0);
    expect(closed.length).toBeGreaterThan(0);
    for (const match of closed) {
      expect(match.sheet_source, match.match_id).toEqual({ kind: "belief", hash: closedHash });
      expect(match.diagnostic).toBeUndefined();
    }
    for (const match of open) {
      expect(match.sheet_source, match.match_id).toEqual({ kind: "engine-sheet", hash: openHash });
      expect(match.sheet?.requests, match.match_id).toBeGreaterThan(0);
      const rows = record.games.filter((g) => g.match_id === match.match_id);
      expect(rows.every((g) => g.sheet !== undefined && g.sheet.requests > 0)).toBe(true);
    }
    expect([...worker.kinds].sort()).toEqual(["belief", "engine-sheet"]);
    expect(readProgressEvaluationRecordV2(JSON.parse(jcs(record as unknown as Json)))).toEqual(record);
    const second = await playProgress(options(new Worker(), { open_format: OPEN }));
    expect(jcs(second.record as unknown as Json)).toBe(jcs(record as unknown as Json));
    expect(new Set([...first.game_records.keys()]).size).toBe(first.game_records.size);
  }, 900_000);

  it("gives a closed match the revealed-only block when the run names that closed source, and reruns to the same bytes", async () => {
    const run = (): Promise<Awaited<ReturnType<typeof playProgress>>> => playProgress(options(new Worker(REVEALED_ONLY_HASH), { closed_sheet_source: "revealed-only" }));
    const first = await run();
    for (const match of first.record.matches) expect(match.sheet_source, match.match_id).toEqual({ kind: "revealed-only", hash: REVEALED_ONLY_HASH });
    expect(first.record.games.every((g) => g.sheet !== undefined && g.sheet.requests > 0 && g.sheet.refused === 0)).toBe(true);
    expect(jcs((await run()).record as unknown as Json)).toBe(jcs(first.record as unknown as Json));
  }, 900_000);
});

describe("the oracle-sheet diagnostic (E2 only, ADR-027 section 7)", () => {
  it("plays oracle-<name> closed matches whose seat reads the true sheet, labelled hidden information, and no other match sees an oracle block", async () => {
    const plain = new Worker();
    await playProgress(options(plain));
    expect(plain.kinds.has("oracle-diagnostic")).toBe(false);
    const worker = new Worker();
    const first = await playProgress(options(worker, { oracle_sheet: true }));
    const { record } = first;
    const oracle = record.matches.filter((m) => m.match_id.startsWith("oracle-"));
    expect(oracle.map((m) => m.match_id)).toEqual(["oracle-actor-rule-argmax", "oracle-actor-rule-sample", "oracle-random-legal-argmax", "oracle-random-legal-sample"]);
    for (const match of oracle) {
      expect(match.sheet_source).toEqual({ kind: "oracle-diagnostic", hash: port.features_hash });
      expect(match.diagnostic).toBe("oracle sheet: hidden information, diagnostic only, never a result");
      expect(match.team_sheets).toBeUndefined();
      expect(match.sheet?.refused).toBe(0);
    }
    for (const match of record.matches.filter((m) => !m.match_id.startsWith("oracle-"))) {
      expect(match.diagnostic).toBeUndefined();
      expect(match.sheet_source?.kind).toBe("belief");
    }
    expect([...worker.kinds].sort()).toEqual(["belief", "oracle-diagnostic"]);
    // the oracle's block holds the whole opponent sheet at source sheet, in the preview's order
    const oracleBlock = (worker.blocks as { source: { kind: string }; slots: { species: string; moves: { source: string; entries: unknown[] } }[] }[]).find((b) => b.source.kind === "oracle-diagnostic");
    expect(oracleBlock?.slots.length).toBeGreaterThan(0);
    expect(oracleBlock?.slots.every((slot) => slot.moves.source === "sheet" && slot.moves.entries.length > 0)).toBe(true);
    // the oracle's matches are played like any evaluation game: the result holds the records of an evaluation and nothing else
    expect(Object.keys(first).sort()).toEqual(["game_ms", "game_records", "record", "wall_ms"]);
    expect(readProgressEvaluationRecordV2(JSON.parse(jcs(record as unknown as Json)))).toEqual(record);
    const second = await playProgress(options(new Worker(), { oracle_sheet: true }));
    expect(jcs(second.record as unknown as Json)).toBe(jcs(record as unknown as Json));
  }, 900_000);

  it("is refused without a pair that reads opponent_sheet and beside the search candidate", async () => {
    await expect(playProgress(options(new Worker(), { sheet: undefined as never, oracle_sheet: true }))).rejects.toThrow(/needs a pair that reads opponent_sheet/);
    await expect(playProgress(options(new Worker(), { oracle_sheet: true, search: { setup: setupFor(), mode: "argmax" } }))).rejects.toThrow(/oracle-sheet diagnostic is not played with/);
  }, 600_000);
});
