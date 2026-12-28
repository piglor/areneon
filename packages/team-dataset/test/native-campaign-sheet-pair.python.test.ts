// The campaign's learned-pair mix with a pair that reads the opponent sheet, end to end on CPU: a tiny single-lineage run is trained for one
// generation, and its pair plays the pair battles of a shard behind the real policy worker, with blocks of the source the run config names.
// Showdown stands in for the native engine. Needs the project's Python environment (skipped without it, unless
// ARENEON_REQUIRE_PYTHON_WORKER=1, which the typescript CI job sets).
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { ACTIVE_OPEN_FORMAT, type Actor, activeFormatSample, type BeliefFeaturesFactory, goldenTeamVocabulary, resolveFormat, runBattle, showdownBattleBackend } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { interpretChannel, readerSha256 } from "../../public-state/src/index.ts";
import { createBeliefFeatures } from "../src/belief-features.ts";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { freshSpec } from "../src/differential-battle.ts";
import { AUDIT_FILES, type CampaignBattle, campaignSeed } from "../src/native-campaign.ts";
import { pairWorker, readShard, runCampaign } from "../src/native-campaign-cli.ts";
import { armPool } from "../src/native-engine-arm-cli.ts";
import { readPairIdentity } from "../src/native-campaign-pair.ts";
import { checkPairTestSources, readPairTests } from "../src/native-check-report.ts";
import { fromCampaign, passed, passingTests } from "./support/pair-tests.ts";
import { commitFork } from "./support/fork-repo.ts";
import { DATA, json, loop, PYTHON, ROOT, SOURCE } from "./support/progress-run.ts";
import { engine, FORMAT } from "./support.ts";

describe.skipIf(!existsSync(PYTHON) && process.env.ARENEON_REQUIRE_PYTHON_WORKER !== "1")("the pair mix with a pair that reads the opponent sheet", () => {
  let dir: string;
  let run: string;
  beforeAll(() => {
    dir = mkdtempSync(join(tmpdir(), "areneon-sheet-pair-"));
    run = join(dir, "run");
    const tiny = activeFormatSample(json<{ model: { encoder: Record<string, unknown> } }>(ROOT, "fixtures/contracts/v1/training-run-config/valid/tiny.json"));
    const hash = createBeliefFeatures({ engine, vocabulary: goldenTeamVocabulary(), reader_sha256: readerSha256(), manifest: resolveFormat(engine, FORMAT).manifest }).features_hash;
    const config = {
      ...tiny,
      team_dataset: { path: SOURCE, dataset_hash: verifiedDatasetHash(engine, SOURCE, FORMAT) },
      model: { ...tiny.model, encoder: { ...tiny.model.encoder, options: { opponent_sheet: { feature_set: "opponent-sheet/1", feature_set_hash: hash } } } },
    };
    writeFileSync(join(dir, "config.json"), JSON.stringify(config));
    loop("run", "--config", join(dir, "config.json"), "--run-dir", run, "--engine-data", DATA, "--generations", "1", "--node", process.execPath, "--worker-python", PYTHON);
  }, 600_000);
  afterAll(() => rmSync(dir, { recursive: true, force: true }));

  it("plays the pair battles with blocks, counts them, and the ledger takes the shard; a single-lineage run needs no member", async () => {
    const seams = { native: (() => Object.assign(showdownBattleBackend(engine), { close: () => undefined })) as never, regression_limit: 1 };
    const out = join(dir, "s.jsonl");
    const args = ["shard", "--fork-commit", "a".repeat(40), "--max-turns", "20", "--pair-run-dir", run, "--pair-generation", "1", "--pair-python", PYTHON, "--shard", "0/1", "--battles", "8", "--out", out, ...passed(readPairIdentity(run, 1, null, PYTHON, DATA).policy_id)];
    const made = (await runCampaign(args, ROOT, undefined, seams)) as { written: number; blocks?: unknown };
    expect(made.written).toBe(8);
    const lines = readShard(out) as CampaignBattle[];
    expect(lines.map((b) => b.battle_id.split("/")[1])).toEqual(["uniform-all", "random-legal", "pending-first", "pair", "uniform-all", "random-legal", "pending-first", "pair"]);
    expect(lines.map((b) => b.difference)).toEqual(lines.map(() => null));
    expect(lines[0]?.source.actor_mix?.pair?.member).toBeNull();
    // one of the two pair battles is an open-sheet game
    expect(lines.filter((b) => b.format_id === ACTIVE_OPEN_FORMAT).map((b) => b.battle_id.split("/")[1])).toEqual(["pair"]);
    // every request of the two pair battles, Team Preview included, had a block, and the shard states them over all its lines
    const requests = lines.reduce((n, b) => n + (b.blocks?.requests ?? 0), 0);
    expect(requests).toBeGreaterThan(8);
    expect(lines.map((b) => b.blocks !== undefined)).toEqual([false, false, false, true, false, false, false, true]);
    expect(made.blocks).toEqual({ requests, refused: 0, refused_ppm: 0, valid: true });
    expect(lines[0]?.source.actor_mix?.pair?.sheet_hash).toMatch(/^[0-9a-f]{64}$/);
  }, 900_000);

  it("marks a shard whose blocks the belief refused as invalid, and the ledger refuses it", async () => {
    const fork = mkdtempSync(join(dir, "fork-"));
    for (const file of Object.values(AUDIT_FILES)) {
      mkdirSync(dirname(join(fork, file)), { recursive: true });
      writeFileSync(join(fork, file), file);
    }
    const commit = commitFork(fork);
    /** The real belief's block with every field unknown, as the model gives one it refuses. */
    const refusing: BeliefFeaturesFactory = (context) => {
      const real = createBeliefFeatures(context);
      const unknown = { source: "unknown" as const, entries: [], other_ppm: 0 };
      return {
        ...real,
        features_hash: real.features_hash,
        sheet: (input) => {
          const slots = real.sheet(input).slots.map(({ species }) => ({ species, brought_ppm: 0, brought_source: "unknown", item: unknown, ability: unknown, nature: unknown, moves: { source: "unknown", entries: [], slots_known: 0 } }));
          return { source: { kind: "belief", hash: real.features_hash, refusal: "evidence_has_no_support" }, slots } as unknown as ReturnType<typeof real.sheet>;
        },
      };
    };
    const native = (() => Object.assign(showdownBattleBackend(engine), { close: () => undefined })) as never;
    const head = ["--fork-commit", commit, "--max-turns", "20", "--pair-run-dir", run, "--pair-generation", "1", "--pair-python", PYTHON, "--battles", "4", ...passed(readPairIdentity(run, 1, null, PYTHON, DATA).policy_id)];
    const said: string[] = [];
    const ledger = (shard: string, ...more: string[]): Promise<unknown> => runCampaign(fromCampaign(["ledger", ...head, ...more, "--shards", shard, "--out", `${shard}.ledger`, "--report", `${shard}.report`, "--fork-dir", fork]), ROOT, undefined, { native, regression_limit: 1 });
    const [bad, good] = [join(dir, "bad.jsonl"), join(dir, "good.jsonl")];
    const made = (await runCampaign(["shard", ...head, "--shard", "0/1", "--out", bad], ROOT, (line) => said.push(line), { native, belief: refusing })) as { written: number; blocks: { requests: number; refused: number; valid: boolean } };
    expect(made.written).toBe(4);
    expect(made.blocks.refused).toBe(made.blocks.requests);
    expect(made.blocks.valid).toBe(false);
    expect(said.at(-1)).toContain("INVALID");
    await expect(ledger(bad)).rejects.toThrow("more than the native check rule allows: no ledger");
    expect(existsSync(`${bad}.ledger`)).toBe(false);
    // The control: the same battles with the real belief give a ledger, whose report states the blocks.
    await runCampaign(["shard", ...head, "--shard", "0/1", "--out", good], ROOT, undefined, { native });
    type Report = { tier: string; pair: { policy_id: string; sheet_hash: string }; pair_tests: unknown; native_check_rule_sha256: string; pair_blocks: { refused: number; valid: boolean }; check_1: { met: boolean; floors: { id: string; found: number | null; met: boolean }[]; groups: Record<string, { battles: number }> } };
    const report = (await ledger(good)) as Report;
    expect(report.pair_blocks).toMatchObject({ refused: 0, valid: true });
    // The report names the pair by its hashes and shows every floor; four battles without the pair's tests are far from the rule, so the tier is provisional.
    const found = (r: Report, id: string) => r.check_1.floors.find((f) => f.id === id);
    expect(report.pair).toEqual(readPairIdentity(run, 1, null, PYTHON, DATA));
    expect(report.native_check_rule_sha256).toMatch(/^[0-9a-f]{64}$/);
    expect([report.tier, report.check_1.met]).toEqual(["provisional", false]);
    expect(report.pair_tests).toEqual(passingTests(report.pair.policy_id));
    expect(found(report, "battles")).toMatchObject({ found: 4, met: false });
    expect(found(report, "t2_score_lower_bound_ppm")).toMatchObject({ found: 700_000, met: true });
    expect(Object.values(report.check_1.groups).reduce((n, g) => n + g.battles, 0)).toBe(4);
    // Another pass of the same pair is another campaign's: the lines name the one they were played on.
    await expect(ledger(good, ...passed(report.pair.policy_id, { t2: { games: 402, score_lower_bound_ppm: 700_000, record_sha256: "2".repeat(64) } }))).rejects.toThrow("another corpus");
  }, 900_000);

  it("plays the test range's battles, which the pair's test command reads and the campaign's does not", async () => {
    const out = join(dir, "t3.jsonl");
    const native = (() => Object.assign(showdownBattleBackend(engine), { close: () => undefined })) as never;
    const first = 900_000;
    await runCampaign(["shard", "--fork-commit", "a".repeat(40), "--max-turns", "20", "--pair-run-dir", run, "--pair-generation", "1", "--pair-python", PYTHON, "--shard", "0/1", "--from", String(first), "--battles", String(first + 8), "--out", out], ROOT, undefined, { native });
    expect((readShard(out) as CampaignBattle[]).map((b) => b.index)).toEqual(Array.from({ length: 8 }, (_, i) => first + i));
    const judge = (shard: string): { status: number | null; out: { t3?: { steps_per_group: number; distance_ppm: number; scripted_distance_ppm: number }; missed: string[] }; err: string } => {
      const done = spawnSync(PYTHON, ["-I", "-m", "areneon_ml.loop.pair_tests", "--run-dir", run, "--generation", "1", "--engine-data", DATA, "--shards", shard, "--out", join(dir, "figures.json")], { encoding: "utf8" });
      return { status: done.status, out: JSON.parse(done.stdout), err: done.stderr };
    };
    const tested = judge(out);
    expect(tested.status).toBe(1); // eight battles are far from 30,000 steps, and there is no evaluation
    expect(tested.out.t3?.steps_per_group).toBeGreaterThan(5);
    expect(tested.out.t3?.distance_ppm).toBeGreaterThan(0);
    expect(tested.out.missed).toContain("T3");
    // What Python names as its source is what the ledger step finds the file to be.
    const written = JSON.parse(readFileSync(join(dir, "figures.json"), "utf8")) as { policy_id: string };
    expect(checkPairTestSources(readPairTests(written, written.policy_id), { t3: [out] })).toEqual({ t1: "not_given", t2: "not_given", t3: "checked" });
    // A battle of the campaign itself is not taken.
    const mixed = judge(join(dir, "s.jsonl"));
    expect(mixed.out.t3).toBeUndefined();
    expect(mixed.err).toContain("not of the range the rule keeps for these tests");
  }, 900_000);

  it("plays the check with the run's own model: every battle is that model's, half open, and the result is one the training loop reads", async () => {
    const [first, end] = [400_000, 400_006];
    const native = (() => Object.assign(showdownBattleBackend(engine), { close: () => undefined })) as never;
    const base = ["--fork-commit", "a".repeat(40), "--max-turns", "12", "--pair-run-dir", run, "--pair-generation", "1", "--pair-python", PYTHON, "--pool", `dataset:${SOURCE}`, "--from", String(first), "--battles", String(end)];
    const parts = [0, 1].map((k) => join(dir, `own-${k}.jsonl`));
    for (const [k, out] of parts.entries()) await runCampaign(["shard", ...base, "--shard", `${k}/2`, "--out", out], ROOT, undefined, { native });
    const lines = parts.flatMap((part) => readShard(part) as CampaignBattle[]);
    expect(lines.map((b) => b.battle_id.split("/")[1])).toEqual(lines.map(() => "pair"));
    expect(lines.filter((b) => b.format_id === ACTIVE_OPEN_FORMAT)).toHaveLength(3);
    const file = join(dir, "own.json");
    const check = ["check", ...base, "--shards", parts.join(), "--declared-last", String(end - 3), "--campaign-commit", "9".repeat(40), "--admission-hash", "e".repeat(64), "--out", file];
    const without = (option: string): string[] => check.filter((_, i) => check[i] !== option && check[i - 1] !== option);
    for (const option of ["--shards", "--declared-last", "--campaign-commit", "--admission-hash"]) await expect(runCampaign(without(option), ROOT, undefined, { native }), option).rejects.toThrow(option);
    vi.stubEnv("CLAUDECODE", "1");
    try {
      await expect(runCampaign([...check, "--pair-real-teams"], ROOT, undefined, { native })).rejects.toThrow("an agent session");
    } finally {
      vi.unstubAllEnvs();
    }
    await expect(runCampaign(["shard", ...base, "--from", "0", "--shard", "0/2", "--out", file, "--pair-real-teams"], ROOT, undefined, { native })).rejects.toThrow("own model only");
    await expect(runCampaign([...check, "--from", "0"], ROOT, undefined, { native })).rejects.toThrow("check takes battles 400000 to 899999");
    await expect(runCampaign(["shard", ...base, "--shard", "0/2", "--out", join(dir, "none.jsonl"), ...passed("policy:x")], ROOT, undefined, { native })).rejects.toThrow("takes no --pair-tests");
    const steps = lines.reduce((n, b) => n + b.steps, 0);
    expect(await runCampaign(check, ROOT, undefined, { native })).toEqual({ battles: 6, steps, differing_battles: 0 });
    const reader = "import sys; from pathlib import Path; from areneon_contracts.native_check_result import read_native_check_result_text as r; print(r(Path(sys.argv[1]).read_text())['corpus']['extra_steps'])";
    const read = spawnSync(PYTHON, ["-I", "-c", reader, file], { encoding: "utf8" });
    expect(read.stdout.trim()).toBe(String(lines.filter((b) => b.index > end - 3).reduce((n, b) => n + b.steps, 0)));
    // A battle the referee could not play is recorded again; this one plays, so the claim is refused.
    const [one] = lines as [CampaignBattle];
    writeFileSync(parts[0] as string, readFileSync(parts[0] as string, "utf8").split("\n").map((line) => (line !== "" && (JSON.parse(line) as CampaignBattle).index === one.index ? JSON.stringify({ source: one.source, index: one.index, unplayable: { phase: "record", engine_error: "pair-actor-forfeit" } }) : line)).join("\n"));
    await expect(runCampaign(check, ROOT, undefined, { native })).rejects.toThrow();
  }, 900_000);

  it("the worker refuses a foe that has shown four moves and Struggle: an encoder with four move places never hides one", async () => {
    // Battle 1 (random-legal, so no network decides it) of this commit's corpus: a foe runs out of usable moves late in the battle.
    const pool = armPool(engine);
    const spec = freshSpec(campaignSeed({ backend_commit: "19b".padStart(40, "0") }), pool, 1, FORMAT, 100);
    const worker = await pairWorker(engine, run, PYTHON, undefined, readPairIdentity(run, 1, null, PYTHON, DATA));
    const shown: string[][] = [];
    const answers: string[] = [];
    try {
      await worker.beginGame();
      const pair = worker.actors(pool.known_synthetic)(1, spec.seed, spec.teams as never, spec.format_id).p1;
      let most = 0;
      const p1: Actor = async (request, context) => {
        const { frames } = interpretChannel("p1", [...(context?.channel ?? [])]);
        const moves = (frames[frames.length - 1]?.state.opponent.roster ?? []).map((mon) => mon.moves_revealed).sort((a, b) => b.length - a.length)[0] ?? [];
        // Asked when the most moves any foe has shown grows to four and to five.
        if (moves.length > most && moves.length >= 4) {
          shown.push([...moves]);
          answers.push(await Promise.resolve(pair(request, context)).then(() => "answered", (error: Error) => error.message));
        }
        most = Math.max(most, moves.length);
        return spec.actors.p1(request, context);
      };
      await runBattle({ engine, formatId: spec.format_id, seed: spec.seed, teams: spec.teams, actors: { p1, p2: spec.actors.p2 }, maxTurns: spec.max_turns });
    } finally {
      await worker.close();
    }
    expect(shown.map((moves) => moves.length)).toEqual([4, 5]);
    expect(shown[1]?.at(-1)).toBe("struggle");
    expect(answers[0]).toBe("answered");
    expect(answers[1]).toContain("a Pokémon shows 5 moves, more than max_moves");
  }, 300_000);

  it("refuses a run config whose sheet source this checkout does not compute, before a worker starts", async () => {
    const identity = readPairIdentity(run, 1, null, PYTHON, DATA);
    const other = mkdtempSync(join(dir, "other-"));
    const config = JSON.parse(readFileSync(join(run, "run-config.json"), "utf8")) as { model: { encoder: { options: { opponent_sheet: { feature_set_hash: string } } } } };
    config.model.encoder.options.opponent_sheet.feature_set_hash = "0".repeat(64);
    writeFileSync(join(other, "run-config.json"), JSON.stringify(config));
    await expect(pairWorker(engine, other, "/no/python", undefined, identity)).rejects.toThrow(/opponent sheet source .* which this checkout computes as/);
  }, 120_000);
});
