// The progress evaluation with the Team Preview solver, a second dataset, another run's frozen pair (also under the version 2
// engine-data table), the extra play modes and the Team Preview ablation on CPU, through the Python `progress` command and
// the real policy worker. Its own tiny run (see support/progress-run.ts); the rest of the evaluation is in
// progress.python.test.ts. Skipped without the project's Python environment, unless ARENEON_REQUIRE_PYTHON_WORKER=1.
import { createHash } from "node:crypto";
import { execFileSync, spawnSync } from "node:child_process";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import {
  jcs,
  type ProgressGameRecord,
  type ProgressEvaluationRecordV2,
  readProgressEvaluationRecordV2,
  readProgressGameRecord,
  readTrainingRunConfig,
  teamHash,
  type Json,
} from "@areneon/showdown-bridge";
import { expect, it } from "vitest";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { loadFixtureInputs, readFixtureRun, recordedPilot, regenerate, writeFixtures } from "../src/fixtures.ts";
import { datasetValidationPool } from "../src/progress-pool.ts";
import { engine, FORMAT } from "./support.ts";
import { DATA, DATA2, PYTHON, ROOT, SOURCE, describeProgress, env, gen, json, loop, tree } from "./support/progress-run.ts";
import { activeFormatSample } from "@areneon/showdown-bridge";

describeProgress("the progress evaluation with the preview solver, a second dataset, other runs and extra modes, tiny and on CPU", (fx, progress) => {
  it("evaluates the pair with the Team Preview solver (ADR-029 section 8): both sides' counts, the control, byte-identical on rerun, refusals", () => {
    const a = join(fx.dir, "pa.progress");
    const b = join(fx.dir, "pb.progress");
    const more = ["--generation", "1", "--preview-solve", "argmax"];
    const printed = progress(a, ...more);
    expect(printed.generations[0]?.matches.map((m) => m.match_id)).toEqual(["psolve-actor-rule-argmax", "psolve-random-legal-argmax", "psolve-self-no-solve-argmax"]);
    progress(b, ...more);
    const files = tree(join(a, gen(1)));
    expect(tree(join(b, gen(1)))).toEqual(files);
    for (const file of files) expect(readFileSync(join(a, gen(1), file), "utf8"), file).toBe(readFileSync(join(b, gen(1), file), "utf8"));
    const record = readProgressEvaluationRecordV2(json<ProgressEvaluationRecordV2>(a, gen(1), "progress.json"));
    expect(record.plan.preview_solve_budget_ms).toBeGreaterThan(0);
    const control = record.matches.find((m) => m.match_id === "psolve-self-no-solve-argmax") as (typeof record.matches)[number];
    expect(control.opponent.kind).toBe("self-no-solve");
    expect(control.solve?.counts.decisions).toBeGreaterThan(0);
    expect(control.opponent_solve?.counts.solved).toBe(0);
    const stored = readProgressGameRecord(json(a, gen(1), "games", "psolve-self-no-solve-argmax-1.json"));
    expect(stored.solve?.identity_hash).toBe(control.solve?.identity_hash);
    expect(stored.opponent_solve?.seat).not.toBe(stored.solve?.seat);
    expect(progress(a, ...more).generations.map((g) => g.skipped)).toEqual([true]);
    // A solver record is its own kind; the solver is evaluated alone.
    const mixed = spawnSync(PYTHON, ["-I", "-m", "areneon_ml.loop", "progress", "--run-dir", fx.runDir, "--engine-data", DATA, "--generation", "1", "--games", "4", "--record-games", "2", "--progress-dir", a, "--node", process.execPath, "--worker-python", PYTHON], { encoding: "utf8", env, cwd: ROOT });
    expect(mixed.status).toBe(3);
    expect(mixed.stderr).toMatch(/solver record of another kind/);
    const alone = spawnSync(PYTHON, ["-I", "-m", "areneon_ml.loop", "progress", "--run-dir", fx.runDir, "--engine-data", DATA, "--generation", "1", "--preview-solve", "argmax", "--anchors", "0", "--progress-dir", join(fx.dir, "pc.progress")], { encoding: "utf8", env, cwd: ROOT });
    expect(alone.status).toBe(3);
    expect(alone.stderr).toMatch(/evaluated alone/);
  }, 900_000);

  it("evaluates on a second dataset's validation split (the eval-dataset option): named in the record, byte-identical on rerun, refusals", () => {
    const second = join(fx.dir, "second-dataset");
    const inputs = loadFixtureInputs(engine, FORMAT);
    writeFixtures(second, regenerate(inputs, { ...readFixtureRun(SOURCE), dataset_id: "eval-v1", generation_key: "11".repeat(32), assignment_key: "22".repeat(32) }, recordedPilot(inputs, SOURCE)));
    const secondHash = verifiedDatasetHash(engine, second, FORMAT);
    const option = ["--eval-dataset-dir", second, "--eval-dataset-hash", secondHash];
    const a = join(fx.dir, "ea.progress");
    const b = join(fx.dir, "eb.progress");
    const printed = progress(a, "--generation", "1", ...option) as unknown as { looks: number };
    expect(printed.looks).toBe(1);
    progress(b, "--generation", "1", ...option);
    const record = readProgressEvaluationRecordV2(json<ProgressEvaluationRecordV2>(a, gen(1), "progress.json"));
    expect(record.teams.evaluation_dataset_hash).toBe(secondHash);
    expect(record.teams.dataset_hash).toBe(verifiedDatasetHash(engine, SOURCE, FORMAT));
    // Every played team is one of the second dataset's validation teams.
    const pool = datasetValidationPool(engine, readTrainingRunConfig({ ...json<Record<string, unknown>>(fx.configFile), team_dataset: { path: second, dataset_hash: secondHash } }));
    const mine = new Set(pool.teams.map((t) => teamHash(t.sets)));
    const game = readProgressGameRecord(json(a, gen(1), "games", "actor-rule-sample-0.json"));
    for (const seat of ["p1", "p2"] as const) expect(mine.has(game.teams[seat].team_hash)).toBe(true);
    const files = tree(join(a, gen(1)));
    expect(tree(join(b, gen(1)))).toEqual(files);
    for (const file of files) expect(readFileSync(join(a, gen(1), file), "utf8"), file).toBe(readFileSync(join(b, gen(1), file), "utf8"));
    // A committed directory is kept for the same dataset and refused for none or another.
    expect(progress(a, "--generation", "1", ...option).generations.map((g) => g.skipped)).toEqual([true]);
    const none = spawnSync(PYTHON, ["-I", "-m", "areneon_ml.loop", "progress", "--run-dir", fx.runDir, "--engine-data", DATA, "--generation", "1", "--games", "4", "--record-games", "2", "--anchor-games", "4", "--progress-dir", a, "--node", process.execPath, "--worker-python", PYTHON], { encoding: "utf8", env, cwd: ROOT });
    expect(none.status).toBe(3);
    expect(none.stderr).toMatch(/another dataset's validation split/);
    // The run's own dataset through the option is a refusal.
    const own = spawnSync(PYTHON, ["-I", "-m", "areneon_ml.loop", "progress", "--run-dir", fx.runDir, "--engine-data", DATA, "--generation", "1", "--progress-dir", join(fx.dir, "ec.progress"), "--eval-dataset-dir", SOURCE, "--eval-dataset-hash", verifiedDatasetHash(engine, SOURCE, FORMAT)], { encoding: "utf8", env, cwd: ROOT });
    expect(own.status).toBe(3);
    expect(own.stderr).toMatch(/run's own training dataset/);
    // A wrong hash for the directory is refused by the Node side, which reads the dataset.
    const wrong = spawnSync(PYTHON, ["-I", "-m", "areneon_ml.loop", "progress", "--run-dir", fx.runDir, "--engine-data", DATA, "--generation", "1", "--games", "4", "--record-games", "2", "--anchor-games", "4", "--progress-dir", join(fx.dir, "ed.progress"), "--node", process.execPath, "--worker-python", PYTHON, "--eval-dataset-dir", second, "--eval-dataset-hash", "0".repeat(64)], { encoding: "utf8", env, cwd: ROOT });
    expect(wrong.status).not.toBe(0);
  }, 900_000);

  it("plays another run's frozen pair with the real workers: one worker per run, both seats, the other run untouched", () => {
    const otherDir = join(fx.dir, "other-run");
    const tiny = activeFormatSample(json<{ seeds: Record<string, unknown> }>(ROOT, "fixtures/contracts/v1/training-run-config/valid/tiny.json"));
    const otherConfig = join(fx.dir, "other-config.json");
    writeFileSync(otherConfig, JSON.stringify({ ...tiny, seeds: { ...tiny.seeds, run_key: "other-run", init_preview: 21, init_battle: 22 }, team_dataset: { path: SOURCE, dataset_hash: verifiedDatasetHash(engine, SOURCE, FORMAT) } }));
    loop("run", "--config", otherConfig, "--run-dir", otherDir, "--engine-data", DATA, "--generations", "1", "--node", process.execPath, "--worker-python", PYTHON);
    const before = tree(otherDir).map((f) => [f, readFileSync(join(otherDir, f), "utf8")]);
    const h = join(fx.dir, "h.progress");
    const printed = JSON.parse(loop("progress", "--run-dir", fx.runDir, "--engine-data", DATA, "--games", "4", "--record-games", "2", "--generation", "1", "--versus-run-dir", otherDir, "--versus-generation", "1", "--run-games", "4", "--progress-dir", h, "--node", process.execPath, "--worker-python", PYTHON)) as {
      generations: { head_to_head: { label: string; run_id: string; lineage: { label: string } }; matches: { match_id: string; interval_low_ppm?: number }[] }[];
      looks: number;
    };
    const done = printed.generations[0] as (typeof printed.generations)[number];
    expect(done.head_to_head).toMatchObject({ label: "cross-run comparison", run_id: "other-run", lineage: { label: "independent lineage" } });
    expect(done.matches.map((m) => m.match_id)).toEqual(["actor-rule-argmax", "actor-rule-sample", "random-legal-argmax", "random-legal-sample", "run-argmax", "run-sample"]);
    expect(printed.looks).toBe(1);
    const record = readProgressEvaluationRecordV2(json<ProgressEvaluationRecordV2>(h, gen(1), "progress.json"));
    expect(record.plan).toMatchObject({ games_per_match: 4, run_games_per_match: 4 });
    const g1 = json<{ checkpoints: Record<string, string> }>(otherDir, "generations", gen(1), "manifest.json").checkpoints;
    for (const m of record.matches.filter((x) => x.opponent.kind === "run")) expect(m.opponent).toMatchObject({ kind: "run", run_id: "other-run", generation: 1, checkpoints: g1 });
    // Each pair was played twice on one seed with the policies swapped, the other run's policy among them.
    const [a, b] = [0, 1].map((k) => readProgressGameRecord(json(h, gen(1), "games", `run-sample-${k}.json`)));
    const [first, second] = [a as ProgressGameRecord, b as ProgressGameRecord];
    expect(first.seed).toBe(second.seed);
    expect(first.policies.p1).toBe(second.policies.p2);
    expect(first.policies.p2).toBe(second.policies.p1);
    // Same bytes again, in a fresh progress root, and nothing written into either run.
    const again = join(fx.dir, "h2.progress");
    loop("progress", "--run-dir", fx.runDir, "--engine-data", DATA, "--games", "4", "--record-games", "2", "--generation", "1", "--versus-run-dir", otherDir, "--versus-generation", "1", "--run-games", "4", "--progress-dir", again, "--node", process.execPath, "--worker-python", PYTHON);
    for (const file of tree(join(h, gen(1)))) expect(readFileSync(join(h, gen(1), file), "utf8"), file).toBe(readFileSync(join(again, gen(1), file), "utf8"));
    expect(tree(otherDir).map((f) => [f, readFileSync(join(otherDir, f), "utf8")])).toEqual(before);
  }, 900_000);

  it("plays a run against another run with --versus-engine-data, byte-identical on rerun, and records that table's hash; a version 1 table is refused for this format (#1306)", () => {
    const otherDir = join(fx.dir, "v2-run");
    const tiny = activeFormatSample(json<{ seeds: Record<string, unknown>; model: { encoder: object } }>(ROOT, "fixtures/contracts/v1/training-run-config/valid/tiny.json"));
    const otherConfig = join(fx.dir, "v2-config.json");
    const model = { ...tiny.model, encoder: { ...tiny.model.encoder, options: { exact_volatiles: true } } };
    writeFileSync(otherConfig, JSON.stringify({ ...tiny, model, seeds: { ...tiny.seeds, run_key: "v2-table-run", init_preview: 31, init_battle: 32 }, team_dataset: { path: SOURCE, dataset_hash: verifiedDatasetHash(engine, SOURCE, FORMAT) } }));
    loop("run", "--config", otherConfig, "--run-dir", otherDir, "--engine-data", DATA2, "--generations", "1", "--node", process.execPath, "--worker-python", PYTHON);
    const flagsFor = (out: string, ...more: string[]): string[] => ["progress", "--run-dir", fx.runDir, "--engine-data", DATA, "--games", "4", "--record-games", "2", "--generation", "1", "--versus-run-dir", otherDir, "--versus-generation", "1", "--run-games", "4", "--progress-dir", out, "--node", process.execPath, "--worker-python", PYTHON, ...more];
    // Both runs read the table the format needs (version 2), so the other run's worker is given the evaluated
    // run's table and needs no option. A version 1 table is refused for this format, so no pair of runs differs
    // in its table here; the option is checked for what it records, and for its refusals below.
    const same = spawnSync(PYTHON, ["-I", "-m", "areneon_ml.loop", ...flagsFor(join(fx.dir, "t0.progress"))], { encoding: "utf8", env, cwd: ROOT });
    expect(same.status, same.stderr).toBe(0);
    const old = spawnSync(PYTHON, ["-I", "-m", "areneon_ml.loop", "run", "--config", otherConfig, "--run-dir", join(fx.dir, "v1-run"), "--engine-data", join(ROOT, "fixtures/showdown", FORMAT, "engine-data.json"), "--generations", "1", "--node", process.execPath, "--worker-python", PYTHON], { encoding: "utf8", env, cwd: ROOT });
    expect(old.status).not.toBe(0);
    expect(old.stderr).toMatch(/engine-data table is version 1/);
    const a = join(fx.dir, "t1.progress");
    const printed = JSON.parse(execFileSync(PYTHON, ["-I", "-m", "areneon_ml.loop", ...flagsFor(a, "--versus-engine-data", DATA2)], { encoding: "utf8", env, cwd: ROOT })) as { generations: { matches: { match_id: string }[] }[] };
    expect((printed.generations[0] as { matches: { match_id: string }[] }).matches.map((m) => m.match_id)).toEqual(expect.arrayContaining(["run-argmax", "run-sample"]));
    const tableHash = createHash("sha256").update(jcs(JSON.parse(readFileSync(DATA2, "utf8")) as Json)).digest("hex");
    expect((printed.generations[0] as unknown as { head_to_head: { engine_data_hash: string } }).head_to_head.engine_data_hash).toBe(tableHash);
    const record = readProgressEvaluationRecordV2(json<ProgressEvaluationRecordV2>(a, gen(1), "progress.json"));
    for (const m of record.matches.filter((x) => x.opponent.kind === "run")) expect(m.opponent).toMatchObject({ kind: "run", run_id: "v2-table-run" });
    const b = join(fx.dir, "t2.progress");
    execFileSync(PYTHON, ["-I", "-m", "areneon_ml.loop", ...flagsFor(b, "--versus-engine-data", DATA2)], { encoding: "utf8", env, cwd: ROOT });
    for (const file of tree(join(a, gen(1)))) expect(readFileSync(join(a, gen(1), file), "utf8"), file).toBe(readFileSync(join(b, gen(1), file), "utf8"));
    // The option alone, and an unreadable table, are refused before any work.
    const lone = spawnSync(PYTHON, ["-I", "-m", "areneon_ml.loop", "progress", "--run-dir", fx.runDir, "--engine-data", DATA, "--generation", "1", "--versus-engine-data", DATA2, "--progress-dir", join(fx.dir, "t3.progress")], { encoding: "utf8", env, cwd: ROOT });
    expect(lone.status).not.toBe(0);
    expect(lone.stderr).toMatch(/--versus-engine-data needs --versus-run-dir/);
    const junk = join(fx.dir, "junk.json");
    writeFileSync(junk, "{}");
    const bad = spawnSync(PYTHON, ["-I", "-m", "areneon_ml.loop", ...flagsFor(join(fx.dir, "t4.progress"), "--versus-engine-data", junk)], { encoding: "utf8", env, cwd: ROOT });
    expect(bad.status).not.toBe(0);
    expect(bad.stderr).toMatch(/--versus-engine-data is not a readable engine-data table/);
  }, 900_000);

  it("plays extra modes with the real workers (--modes): head to head in the mode on both sides, byte-identical on rerun, today's bytes without the flag (#1044)", () => {
    const otherDir = join(fx.dir, "other-run");
    if (!existsSync(otherDir)) {
      const tiny = activeFormatSample(json<{ seeds: Record<string, unknown> }>(ROOT, "fixtures/contracts/v1/training-run-config/valid/tiny.json"));
      const otherConfig = join(fx.dir, "other-config.json");
      writeFileSync(otherConfig, JSON.stringify({ ...tiny, seeds: { ...tiny.seeds, run_key: "other-run", init_preview: 21, init_battle: 22 }, team_dataset: { path: SOURCE, dataset_hash: verifiedDatasetHash(engine, SOURCE, FORMAT) } }));
      loop("run", "--config", otherConfig, "--run-dir", otherDir, "--engine-data", DATA, "--generations", "1", "--node", process.execPath, "--worker-python", PYTHON);
    }
    const flags = ["--generation", "1", "--versus-run-dir", otherDir, "--versus-generation", "1", "--run-games", "4"];
    const plain = join(fx.dir, "m0.progress");
    const first = join(fx.dir, "m1.progress");
    const second = join(fx.dir, "m2.progress");
    progress(plain, ...flags);
    const printed = progress(first, ...flags, "--modes", "argmax,sample:t500000,sample:t500000:th30000") as unknown as { generations: { matches: { match_id: string; mode: string }[]; play_mode_gap: { rows: { match_id: string; mode: string; pairs: number }[] } }[] };
    progress(second, ...flags, "--modes", "argmax,sample:t500000,sample:t500000:th30000");
    const done = printed.generations[0] as (typeof printed.generations)[number];
    expect(done.matches.map((m) => m.match_id)).toEqual(
      ["actor-rule", "random-legal", "run"].flatMap((o) => ["argmax", "sample", "sample-t500000", "sample-t500000-th30000"].map((m) => `${o}-${m}`)),
    );
    expect(done.matches.find((m) => m.match_id === "run-sample-t500000-th30000")?.mode).toBe("sample, T 0.5, threshold 0.03");
    expect(done.play_mode_gap.rows.map((r) => r.match_id)).toEqual(["actor-rule", "random-legal", "run"].flatMap((o) => ["sample", "sample-t500000", "sample-t500000-th30000"].map((m) => `${o}-${m}`)));
    const files = tree(join(first, gen(1)));
    expect(tree(join(second, gen(1)))).toEqual(files);
    for (const file of files) expect(readFileSync(join(first, gen(1), file), "utf8"), file).toBe(readFileSync(join(second, gen(1), file), "utf8"));
    // Both sides play the mode: the other run's pair carries its own temperature-0.5 policy id in the record.
    const record = readProgressEvaluationRecordV2(json<ProgressEvaluationRecordV2>(first, gen(1), "progress.json"));
    const run = record.matches.find((m) => m.match_id === "run-sample-t500000") as (typeof record.matches)[number];
    const plainRun = record.matches.find((m) => m.match_id === "run-sample") as (typeof record.matches)[number];
    expect(run).toMatchObject({ mode: "sample", temperature_ppm: 500_000 });
    expect(run.opponent).toMatchObject({ kind: "run" });
    expect((run.opponent as { policy_id: string }).policy_id).not.toBe((plainRun.opponent as { policy_id: string }).policy_id);
    expect(run.policy_id).not.toBe(plainRun.policy_id);
    // Without the flag the files are today's: the plain evaluation's matches equal the extended one's plain matches, byte for byte.
    const base = readProgressEvaluationRecordV2(json<ProgressEvaluationRecordV2>(plain, gen(1), "progress.json"));
    expect(base.matches.every((m) => m.temperature_ppm === undefined && m.truncation === undefined)).toBe(true);
    const kept = record.matches.filter((m) => m.temperature_ppm === undefined && m.truncation === undefined);
    expect(jcs(kept as unknown as Json)).toBe(jcs(base.matches as unknown as Json));
    for (const file of tree(join(plain, gen(1), "games"))) expect(readFileSync(join(plain, gen(1), "games", file), "utf8"), file).toBe(readFileSync(join(first, gen(1), "games", file), "utf8"));
    // A mode outside the grammar is a usage error (exit 3) before any work.
    const refused = spawnSync(PYTHON, ["-I", "-m", "areneon_ml.loop", "progress", "--run-dir", fx.runDir, "--engine-data", DATA, "--generation", "1", "--modes", "sample:t1000000", "--progress-dir", join(fx.dir, "m3.progress")], { encoding: "utf8", env, cwd: ROOT });
    expect(refused.status).toBe(3);
    expect(refused.stderr).toMatch(/--modes/);
  }, 1_200_000);

  it("plays the Team Preview ablation with the real worker: three Previews, the random one never asked of the worker", () => {
    const f = join(fx.dir, "f.progress");
    const printed = JSON.parse(loop("progress", "--run-dir", fx.runDir, "--engine-data", DATA, "--games", "4", "--record-games", "4", "--generation", "1", "--preview-ablation", "--progress-dir", f, "--node", process.execPath, "--worker-python", PYTHON)) as { generations: { matches: { match_id: string }[]; ablation: { baselines: Record<string, Record<string, { pairs: number; score_ppm: number }>> } }[] };
    const done = printed.generations[0] as (typeof printed.generations)[number];
    expect(done.matches.map((m) => m.match_id)).toHaveLength(6);
    expect(Object.keys(done.ablation.baselines).sort()).toEqual(["actor-rule", "random-legal"]);
    expect(Object.keys(done.ablation.baselines["actor-rule"] as object).sort()).toEqual(["g0", "learned", "random"]);
    const record = readProgressEvaluationRecordV2(json<ProgressEvaluationRecordV2>(f, gen(1), "progress.json"));
    expect(record.matches.map((m) => m.candidate_preview?.kind).sort()).toEqual(["generation", "generation", "learned", "learned", "random", "random"]);
    const g0 = json<{ checkpoints: Record<string, string> }>(fx.runDir, "generations", gen(0), "manifest.json").checkpoints;
    expect(record.matches.find((m) => m.candidate_preview?.kind === "generation")?.candidate_preview).toMatchObject({ generation: 0, checkpoint: g0.preview });
    // The random Preview is a legal Preview choice of the engine's own request, for the candidate on either seat.
    for (const k of [0, 1, 2, 3]) {
      const stored = readProgressGameRecord(json(f, gen(1), "games", `preview-random-actor-rule-argmax-${k}.json`));
      const seat = k % 2 === 0 ? "p1" : "p2";
      const first = stored.decisions.find((d) => d.player === seat && d.request_seq === 1) as ProgressGameRecord["decisions"][number];
      expect(first.candidates.map((c) => c.choice)).toContain(first.chosen);
      expect(first.chosen).toMatch(/^team /);
    }
    // Played alone: --all and anchors are refused, and a committed directory is kept.
    const refused = spawnSync(PYTHON, ["-I", "-m", "areneon_ml.loop", "progress", "--run-dir", fx.runDir, "--engine-data", DATA, "--generation", "1", "--preview-ablation", "--anchors", "0", "--progress-dir", join(fx.dir, "g.progress")], { encoding: "utf8", env, cwd: ROOT });
    expect(refused.status).toBe(3);
    expect(refused.stderr).toMatch(/played alone/);
  }, 600_000);
});
