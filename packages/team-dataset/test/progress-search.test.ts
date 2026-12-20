// The search candidate of the progress evaluation (ADR-026 slice P) with the real engine, the real opponent model and a stand-in
// worker (the real worker is driven by progress-search.python.test.ts): the matches, the counts of both sides, the control, the
// stored games, byte-identical reruns and the refusals.
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { actorRule, jcs, type Json, type PolicyClient, playProgress, ProgressError, type ProgressOptions, readProgressGameRecord, readTrainingRunConfig, runProgressCli, searchPolicy } from "@areneon/showdown-bridge";
import { afterAll, describe, expect, it } from "vitest";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { DATASETS_DIR } from "../src/fixtures.ts";
import { datasetValidationPool } from "../src/progress-pool.ts";
import { manifest, setupFor, StandInWorker } from "./search-actor-support.ts";
import { engine, FORMAT } from "./support.ts";
import { activeFormatSample } from "@areneon/showdown-bridge";

const ROOT = new URL("../../..", import.meta.url).pathname;
const SOURCE = join(DATASETS_DIR(FORMAT), "fixtures-v1");
const tiny = activeFormatSample(JSON.parse(readFileSync(join(ROOT, "fixtures/contracts/v1/training-run-config/valid/tiny.json"), "utf8"))) as Record<string, unknown>;
// A short game keeps the searched decisions few; the turn cap ends it as a tie.
const config = readTrainingRunConfig({ ...tiny, generation: { ...(tiny.generation as object), max_turns: 2 }, team_dataset: { path: SOURCE, dataset_hash: verifiedDatasetHash(engine, SOURCE, FORMAT) } });
const pool = datasetValidationPool(engine, config);
const checkpoints = { preview: "1".repeat(64), battle: "2".repeat(64) };

/** The stand-in worker of the search tests, with the full reply `ask` gives a policy seat. */
class Worker extends StandInWorker {
  beginGame(): Promise<void> {
    return Promise.resolve();
  }
  override ask(_battle: string, query: Parameters<PolicyClient["ask"]>[1]): ReturnType<PolicyClient["ask"]> {
    const open = query.candidates.filter((c) => !c.pending).map((c) => c.choice);
    const pending = query.candidates.filter((c) => c.pending).map((c) => c.choice);
    this.queries.push({ kind: "ask", log_lines: 0, candidates: 0, rows: false });
    return Promise.resolve({ schema_version: 1 as const, identity: query.identity, choice: actorRule({ choices: open, pending }), source_policy_id: query.policy_id, elapsed_ms: 0, deadline_outcome: "in_budget" as const });
  }
}

const options = (change: Partial<ProgressOptions> = {}): ProgressOptions => ({
  engine,
  config,
  generation: 1,
  generation_manifest_sha256: "a".repeat(64),
  checkpoints,
  policy_ids: { sample: `policy:${"c".repeat(64)}`, argmax: `policy:${"d".repeat(64)}` },
  client: new Worker(),
  pool,
  games: 2,
  record_games: 2,
  training_teams: new Set(),
  league_seeds: new Set(),
  search: { setup: setupFor(), mode: "argmax" },
  ...change,
});

describe("the search candidate of the progress evaluation", () => {
  it("plays the baselines and the no-search control, counts both sides and reruns to the same bytes", async () => {
    const first = await playProgress(options());
    const named = searchPolicy(setupFor(), manifest, checkpoints, "argmax");
    const { record } = first;
    expect(record.matches.map((m) => m.match_id)).toEqual(["search-actor-rule-argmax", "search-random-legal-argmax", "search-self-no-search-argmax"]);
    for (const match of record.matches) {
      expect(match.policy_id).toBe(named.policy_id);
      expect(match.mode).toBe("argmax");
      expect(match.search?.identity_hash).toBe(named.identity_hash);
      expect(match.search?.counts.decisions).toBeGreaterThan(0);
    }
    const control = record.matches[2];
    expect(control?.opponent).toEqual({ kind: "self-no-search", policy_id: `policy:${"d".repeat(64)}`, checkpoints, mode: "argmax" });
    expect(control?.opponent_search?.identity_hash).toBe(named.identity_hash);
    expect(control?.opponent_search?.counts.searched_decisions).toBe(0);
    expect(control?.opponent_search?.counts.decisions).toBeGreaterThan(0);
    expect(control?.opponent_search?.counts.fallbacks.team_preview).toBe(2); // one Preview per game
    expect(record.matches[0]?.opponent_search).toBeUndefined();
    // The stored games carry both seats' counts and read back.
    const stored = [...first.game_records.values()].filter((g) => g.match_id === "search-self-no-search-argmax");
    expect(stored).toHaveLength(2);
    for (const game of stored) {
      expect(game.search?.seat).toBe(game.policies.p1 === named.policy_id ? "p1" : "p2");
      expect(game.opponent_search?.seat).not.toBe(game.search?.seat);
      expect(readProgressGameRecord(JSON.parse(jcs(game as unknown as Json)))).toEqual(game);
    }
    const second = await playProgress(options());
    expect(jcs(second.record as unknown as Json)).toBe(jcs(record as unknown as Json));
  }, 600_000);

  it("is refused beside the ablation, for a features pair whose worker answers no value queries, and in an unknown mode", async () => {
    const worker = new Worker();
    const ablation = { generation: { generation: 0, checkpoint: "3".repeat(64), policy_id: `policy:${"e".repeat(64)}`, client: new Worker() }, random_policy_id: `policy:${"f".repeat(64)}` };
    await expect(playProgress(options({ client: worker, ablation }))).rejects.toThrow(/evaluated alone/);
    // A features pair is searched (#1307) when its worker states value queries; the actor refuses one that does not.
    const stating = Object.assign(new Worker(), { featureSet: { feature_set: "probe-damage/1", feature_set_hash: "c".repeat(64) } });
    await expect(playProgress(options({ client: stating, features: {} as never }))).rejects.toThrow(/answers value queries/);
    await expect(playProgress(options({ search: { setup: setupFor(), mode: "greedy" as never } }))).rejects.toThrow(ProgressError);
  });

  it("refuses a validation team that is a dev or training team of the run's own dataset", async () => {
    const own = pool.teams[0]?.canonical_team_hash as string;
    await expect(playProgress(options({ training_teams: new Set([own]) }))).rejects.toThrow(/dev or training team of the run's own dataset/);
  });
});

describe("the run's own dev and training teams", () => {
  it("are listed by canonical and played-form hash, validation teams are not", async () => {
    const { datasetTrainingHashes } = await import("../src/progress-pool.ts");
    const hashes = datasetTrainingHashes(engine, config);
    expect(hashes.size).toBeGreaterThan(0);
    // The committed layout has no training split: dev teams only, twice each (canonical and played form), never a validation team.
    for (const team of pool.teams) expect(hashes.has(team.canonical_team_hash)).toBe(false);
    expect(() => datasetTrainingHashes(engine, { ...config, team_dataset: undefined } as never)).toThrow(/names no team dataset/);
    expect(() => datasetTrainingHashes(engine, { ...config, team_dataset: { path: SOURCE, dataset_hash: "0".repeat(64) } })).toThrow(/hash is not the one/);
  });
});

describe("the command's search flags (usage errors come before any worker)", () => {
  const dir = mkdtempSync(join(tmpdir(), "progress-search-cli-"));
  afterAll(() => rmSync(dir, { recursive: true, force: true }));
  const configFile = join(dir, "config.json");
  const teamSet = join(dir, "team-set.json");
  writeFileSync(configFile, JSON.stringify({ ...tiny, team_dataset: { path: SOURCE, dataset_hash: verifiedDatasetHash(engine, SOURCE, FORMAT) } }));
  writeFileSync(teamSet, JSON.stringify({ teams: [] }));
  const flags = (...more: string[]): string[] => [
    ...["--config", configFile, "--generation", "1", "--preview", "1".repeat(64), "--battle", "2".repeat(64)],
    ...["--policy-id-sample", `policy:${"c".repeat(64)}`, "--policy-id-argmax", `policy:${"d".repeat(64)}`, "--generation-manifest-sha256", "a".repeat(64)],
    ...["--team-set", teamSet, "--run-dir", dir, "--engine-data", join(dir, "none.json"), "--encoder-version", "enc", "--worker-python", "python", "--games", "2", "--record-games", "0", "--out", join(dir, "out")],
    ...more,
  ];
  const run = (more: string[], ports = {}) => runProgressCli(flags(...more), () => undefined, datasetValidationPool, ports);

  it("refuses an unknown mode, a search beside anchors, previous flags or the ablation, and a command with no search setup", async () => {
    await expect(run(["--search-mode", "greedy"], { search: () => setupFor() })).rejects.toThrow(/argmax or sample/);
    await expect(run(["--search-mode", "argmax", "--anchor", "0,a,b,c,d", "--anchor-games", "2"], { search: () => setupFor() })).rejects.toThrow(/evaluated alone/);
    await expect(run(["--search-mode", "argmax", "--ablation-preview", "0,a,c", "--ablation-random-policy-id", "r"], { search: () => setupFor() })).rejects.toThrow(/evaluated alone/);
    await expect(run(["--search-mode", "argmax"])).rejects.toThrow(/no search setup/);
  });

  it("needs the run's own teams to read an evaluation dataset, and asks for them", async () => {
    const eval_dataset = ["--eval-dataset-dir", SOURCE, "--eval-dataset-hash", "0".repeat(64)];
    await expect(run(eval_dataset)).rejects.toThrow(/own teams/);
    const asked: string[] = [];
    const ports = { run_teams: () => (asked.push("run_teams"), new Set<string>()) };
    // The evaluation dataset is read after the ports are asked; the wrong hash then stops the command.
    await expect(run(eval_dataset, ports)).rejects.toThrow();
    expect(asked).toEqual(["run_teams"]);
  });
});

describe("the composition root and the play settings", () => {
  it("builds the committed setup for the committed format only", async () => {
    const { progressSearchSetup } = await import("../src/progress-search-setup.ts");
    const built = progressSearchSetup(engine, FORMAT);
    expect(built.config.format_id).toBe(FORMAT);
    expect(built.data_class).toBe("synthetic");
    expect(() => progressSearchSetup(engine, "gen9other")).toThrow(/vocabulary for/);
  });

  it("plays a sampled search with a temperature: another policy id, the same counts shape, both seats", async () => {
    const play = { temperature_ppm: 500_000 };
    const { record } = await playProgress(options({ search: { setup: setupFor(), mode: "sample", play }, games: 2, record_games: 0 }));
    const named = searchPolicy(setupFor(), manifest, checkpoints, "sample", play);
    expect(record.matches.map((m) => m.match_id)).toEqual(["search-actor-rule-sample", "search-random-legal-sample", "search-self-no-search-sample"]);
    expect(record.matches[0]?.policy_id).toBe(named.policy_id);
    expect(record.matches[2]?.opponent_search?.counts.searched_decisions).toBe(0);
  }, 600_000);
});
