// The progress evaluation with the opt-in opponents of the scripted family on CPU: the damage-aware baseline (v1 and v3), the
// open-sheet twins and the decision-time search candidate, through the Python `progress` command and the real policy worker.
// Its own tiny run (see support/progress-run.ts); the rest of the evaluation is in progress.python.test.ts. Skipped without the
// project's Python environment, unless ARENEON_REQUIRE_PYTHON_WORKER=1 (the typescript CI job sets it).
import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import {
  type ProgressEvaluationRecordV2,
  readProgressEvaluationRecordV2,
  readProgressGameRecord,
} from "@areneon/showdown-bridge";
import { expect, it } from "vitest";
import { DATA, PYTHON, ROOT, describeProgress, env, gen, json, tree } from "./support/progress-run.ts";

describeProgress("the progress evaluation with the damage-aware, open-sheet and search opponents, tiny and on CPU", (fx, progress) => {
  it("plays the damage-aware baseline when asked, twice with byte-identical files, and reports counts and times", () => {
    const a = join(fx.dir, "da.progress");
    const b = join(fx.dir, "db.progress");
    const printed = progress(a, "--generation", "1", "--damage-aware", "--damage-aware-budget-minutes", "30") as unknown as { generations: { matches: { match_id: string; baseline?: { counts: { decisions: number } } }[]; game_ms: Record<string, { mean: number; max: number }>; damage_aware: string }[] };
    const done = printed.generations[0] as (typeof printed.generations)[number];
    expect(done.matches.map((m) => m.match_id)).toEqual(["actor-rule-argmax", "actor-rule-sample", "damage-aware-argmax", "damage-aware-sample", "random-legal-argmax", "random-legal-sample"]);
    expect(done.damage_aware).toBe("played");
    expect(Object.keys(done.game_ms)).toContain("damage-aware-argmax");
    progress(b, "--generation", "1", "--damage-aware", "--damage-aware-budget-minutes", "30");
    const files = tree(join(a, gen(1)));
    expect(tree(join(b, gen(1)))).toEqual(files);
    for (const file of files) expect(readFileSync(join(a, gen(1), file), "utf8"), file).toBe(readFileSync(join(b, gen(1), file), "utf8"));
    const record = readProgressEvaluationRecordV2(json<ProgressEvaluationRecordV2>(a, gen(1), "progress.json"));
    const match = record.matches.find((m) => m.match_id === "damage-aware-sample") as (typeof record.matches)[number];
    expect(match.opponent).toEqual({ kind: "baseline", policy_id: "damage-aware@v1" });
    expect(match.baseline?.counts.decisions).toBeGreaterThan(0);
    const stored = readProgressGameRecord(json(a, gen(1), "games", "damage-aware-sample-1.json"));
    expect(stored.baseline).toMatchObject({ seat: "p1", identity_hash: match.baseline?.identity_hash });
    expect(stored.policies.p1).toBe("damage-aware@v1");
    // The records are those of a run without the baseline, plus its matches: a committed root without them is kept.
    expect(progress(a, "--generation", "1").generations.map((g) => g.skipped)).toEqual([true]);
    // A budget without the baseline is a usage error.
    const refused = spawnSync(PYTHON, ["-I", "-m", "areneon_ml.loop", "progress", "--run-dir", fx.runDir, "--engine-data", DATA, "--generation", "1", "--damage-aware-budget-minutes", "5", "--progress-dir", join(fx.dir, "dc.progress")], { encoding: "utf8", env, cwd: ROOT });
    expect(refused.status).toBe(3);
    expect(refused.stderr).toMatch(/needs --damage-aware/);
  }, 900_000);

  it("plays one match alone with --only-match through the Python command: the games the whole evaluation plays in it", () => {
    const whole = join(fx.dir, "whole.progress");
    const alone = join(fx.dir, "alone.progress");
    progress(whole, "--generation", "1");
    progress(alone, "--generation", "1", "--only-match", "actor-rule-argmax");
    const name = join(gen(1), "games", "actor-rule-argmax-0.json");
    expect(readFileSync(join(alone, name), "utf8")).toBe(readFileSync(join(whole, name), "utf8"));
    const [all, one] = [whole, alone].map((root) => readProgressEvaluationRecordV2(json<ProgressEvaluationRecordV2>(root, gen(1), "progress.json"))) as [ProgressEvaluationRecordV2, ProgressEvaluationRecordV2];
    expect(one.matches).toEqual(all.matches.filter((m) => m.match_id === "actor-rule-argmax"));
    expect(one.games).toEqual(all.games.filter((row) => row.match_id === "actor-rule-argmax"));
  }, 900_000);

  it("plays the open-sheet twins with --team-sheets open through the Python command: both manifests, a closed-versus-open row, byte-identical on rerun, never pooled (ADR-027 section 5a)", () => {
    const a = join(fx.dir, "oa.progress");
    const b = join(fx.dir, "ob.progress");
    const flags = ["--generation", "1", "--damage-aware", "--damage-aware-budget-minutes", "30", "--team-sheets", "open"];
    const printed = progress(a, ...flags) as unknown as { generations: { matches: { match_id: string; team_sheets?: string }[]; team_sheets: { rows: { opponent: string; mode: string; closed: { score_ppm: number }; open: { score_ppm: number } }[] } }[] };
    const done = printed.generations[0] as (typeof printed.generations)[number];
    const opened = ["actor-rule", "damage-aware", "random-legal"].flatMap((opponent) => ["argmax", "sample"].map((mode) => `open-${opponent}-${mode}`));
    expect(done.matches.filter((m) => m.team_sheets === "open").map((m) => m.match_id)).toEqual(opened);
    expect(done.team_sheets.rows.map((r) => [r.opponent, r.mode])).toEqual([["damage-aware@v1", "argmax"], ["damage-aware@v1", "sample"]]);
    progress(b, ...flags);
    const files = tree(join(a, gen(1)));
    expect(tree(join(b, gen(1)))).toEqual(files);
    for (const file of files) expect(readFileSync(join(a, gen(1), file), "utf8"), file).toBe(readFileSync(join(b, gen(1), file), "utf8"));
    const record = readProgressEvaluationRecordV2(json<ProgressEvaluationRecordV2>(a, gen(1), "progress.json"));
    expect(record.game_manifests).toHaveLength(2);
    const open = readProgressGameRecord(json(a, gen(1), "games", "open-damage-aware-sample-1.json"));
    const closed = readProgressGameRecord(json(a, gen(1), "games", "damage-aware-sample-1.json"));
    expect(open.version_manifest.format_id).not.toBe(closed.version_manifest.format_id);
    expect(open.seed).toBe(closed.seed);
    // A committed root is kept only for the same kind of request.
    expect(progress(a, "--generation", "1", "--damage-aware", "--damage-aware-budget-minutes", "30", "--team-sheets", "open").generations.map((g) => g.skipped)).toEqual([true]);
    const refused = spawnSync(PYTHON, ["-I", "-m", "areneon_ml.loop", "progress", "--run-dir", fx.runDir, "--engine-data", DATA, "--generation", "1", "--damage-aware", "--damage-aware-budget-minutes", "30", "--progress-dir", a], { encoding: "utf8", env, cwd: ROOT });
    expect(refused.status).toBe(3);
    expect(refused.stderr).toMatch(/already holds a record with open-sheet matches/);
  }, 1_200_000);

  it("plays damage-aware@v3 through the Python command, twice with byte-identical files, and a lone version is a usage error (#1183)", () => {
    const a = join(fx.dir, "d3a.progress");
    const b = join(fx.dir, "d3b.progress");
    const more = ["--generation", "1", "--damage-aware", "--damage-aware-version", "v3", "--damage-aware-budget-minutes", "30"];
    const printed = progress(a, ...more) as unknown as { generations: { matches: { match_id: string }[]; damage_aware: string }[] };
    const done = printed.generations[0] as (typeof printed.generations)[number];
    expect(done.matches.map((m) => m.match_id)).toEqual(["actor-rule-argmax", "actor-rule-sample", "damage-aware-v3-argmax", "damage-aware-v3-sample", "random-legal-argmax", "random-legal-sample"]);
    expect(done.damage_aware).toBe("played");
    progress(b, ...more);
    const files = tree(join(a, gen(1)));
    expect(tree(join(b, gen(1)))).toEqual(files);
    for (const file of files) expect(readFileSync(join(a, gen(1), file), "utf8"), file).toBe(readFileSync(join(b, gen(1), file), "utf8"));
    const record = readProgressEvaluationRecordV2(json<ProgressEvaluationRecordV2>(a, gen(1), "progress.json"));
    const match = record.matches.find((m) => m.match_id === "damage-aware-v3-sample") as (typeof record.matches)[number];
    expect(match.opponent).toEqual({ kind: "baseline", policy_id: "damage-aware@v3" });
    expect(readProgressGameRecord(json(a, gen(1), "games", "damage-aware-v3-sample-1.json")).policies.p1).toBe("damage-aware@v3");
    expect(progress(a, "--generation", "1").generations.map((g) => g.skipped)).toEqual([true]);
    const lone = spawnSync(PYTHON, ["-I", "-m", "areneon_ml.loop", "progress", "--run-dir", fx.runDir, "--engine-data", DATA, "--generation", "1", "--damage-aware-version", "v3", "--progress-dir", join(fx.dir, "d3c.progress")], { encoding: "utf8", env, cwd: ROOT });
    expect(lone.status).toBe(3);
    expect(lone.stderr).toMatch(/needs --damage-aware/);
  }, 900_000);

  it("evaluates the pair with decision-time search (ADR-026 slice P): both sides' counts, the control, byte-identical on rerun, refusals", () => {
    const a = join(fx.dir, "sa.progress");
    const b = join(fx.dir, "sb.progress");
    const more = ["--generation", "1", "--search-mode", "argmax"];
    const printed = progress(a, ...more);
    expect(printed.generations[0]?.matches.map((m) => m.match_id)).toEqual(["search-actor-rule-argmax", "search-random-legal-argmax", "search-self-no-search-argmax"]);
    progress(b, ...more);
    const files = tree(join(a, gen(1)));
    expect(tree(join(b, gen(1)))).toEqual(files);
    for (const file of files) expect(readFileSync(join(a, gen(1), file), "utf8"), file).toBe(readFileSync(join(b, gen(1), file), "utf8"));
    const record = readProgressEvaluationRecordV2(json<ProgressEvaluationRecordV2>(a, gen(1), "progress.json"));
    const control = record.matches.find((m) => m.match_id === "search-self-no-search-argmax") as (typeof record.matches)[number];
    expect(control.opponent.kind).toBe("self-no-search");
    expect(control.search?.counts.decisions).toBeGreaterThan(0);
    expect(control.opponent_search?.counts.searched_decisions).toBe(0);
    const stored = readProgressGameRecord(json(a, gen(1), "games", "search-self-no-search-argmax-1.json"));
    expect(stored.search?.identity_hash).toBe(control.search?.identity_hash);
    expect(stored.opponent_search?.seat).not.toBe(stored.search?.seat);
    expect(progress(a, ...more).generations.map((g) => g.skipped)).toEqual([true]);
    // A search record is its own kind; the search is evaluated alone.
    const mixed = spawnSync(PYTHON, ["-I", "-m", "areneon_ml.loop", "progress", "--run-dir", fx.runDir, "--engine-data", DATA, "--generation", "1", "--games", "4", "--record-games", "2", "--progress-dir", a, "--node", process.execPath, "--worker-python", PYTHON], { encoding: "utf8", env, cwd: ROOT });
    expect(mixed.status).toBe(3);
    expect(mixed.stderr).toMatch(/search record of another kind/);
    const alone = spawnSync(PYTHON, ["-I", "-m", "areneon_ml.loop", "progress", "--run-dir", fx.runDir, "--engine-data", DATA, "--generation", "1", "--search-mode", "argmax", "--anchors", "0", "--progress-dir", join(fx.dir, "sc.progress")], { encoding: "utf8", env, cwd: ROOT });
    expect(alone.status).toBe(3);
    expect(alone.stderr).toMatch(/evaluated alone/);
  }, 900_000);
});
