// The campaign's learned-pair mix (#1607, ADR-031 section 2: "a frozen pair's sampled play"): a fourth mix whose seats are a pair's
// sampled play behind a worker, the actor mix recorded in the shards' source, the pair read by the progress evaluation's rules (Python,
// read only), its policy id the loop's, and the worker path of the command.
import { readAdmissionLines, sha256Jcs } from "@areneon/differential";
import { createHash } from "node:crypto";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { ACTIVE_FORMAT, actorRule, ALLOWED_DIFFERING_FIELDS, computedFeatureSetup, engineDataHash, engineDataPath, featureSetIdentity, featureSetRebindSha256, featureSetup, loadEngine, type PolicyClient, policyId, type PolicyQueryInput, readEngineDataAny, readTrainingRunConfig, showdownBattleBackend, unchangedHash } from "@areneon/showdown-bridge";
import { beforeAll, describe, expect, it, vi } from "vitest";
import { jcs, type Json } from "../../showdown-bridge/src/canonical-json.ts";
import { FRESH_MIXES, type FreshMix, freshSpec, loadInteractionClasses, poolHash, traceOf } from "../src/differential-battle.ts";
import { AUDIT_FILES, campaignSeed, type CampaignBattle, type CampaignSource, expectedBattle } from "../src/native-campaign.ts";
import { CampaignUsageError, pairWorker, readShard, runCampaign, runShard } from "../src/native-campaign-cli.ts";
import { PAIR_MIXES, PairError, type PairIdentity, pairActorFactory, readPairIdentity, readPairIdentityFile } from "../src/native-campaign-pair.ts";
import { loadNativeCheckRule } from "../src/native-check-rule.ts";
import { PAIR_CAMPAIGN_ENDS } from "../src/pair-campaign-files.ts";
import { armPool } from "../src/native-engine-arm-cli.ts";
import { fromCampaign, passed, passingTests, sourceFiles } from "./support/pair-tests.ts";
import { approveForTest } from "../src/feature-set-rebind-verify.ts";
import { commitFork } from "./support/fork-repo.ts";

const FORMAT = ACTIVE_FORMAT;
const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const FIXTURE_RUN = join(ROOT, `fixtures/loop/${ACTIVE_FORMAT}/population-run`);
const FAKE_WORKER = join(ROOT, "packages/showdown-bridge/test/fake-policy-worker.ts");
const DATA_FILE = engineDataPath(FORMAT);
const ENCODER_RECORD = "encoder-rebind-6f3d19f02b0e-ed2e3d2e33d8.json";
/** A directory holding the committed encoder rebind record with a test approval (never the owner's): the fixture pair is of the old cut (#1636). */
const approvedEncoderRecords = (): string => {
  const dir = mkdtempSync(join(tmpdir(), "enc-rebind-"));
  const record = JSON.parse(readFileSync(join(ROOT, "config/identity", ENCODER_RECORD), "utf8")) as Record<string, unknown>;
  writeFileSync(join(dir, ENCODER_RECORD), JSON.stringify({ ...record, approval: { journal: 1, record_sha256: featureSetRebindSha256(record) } }));
  return dir;
};
const ENCODER_DIR = approvedEncoderRecords();

/**
 * A copy of the fixture run whose pair carries the encoder version of THIS checkout, so the fixture does not age with `ENCODER_FORMAT`: the
 * version is the harness configuration's, which the committed release file (`config/native-observation/bit-equality.json`, made by CI from the
 * code) holds, and each generation's manifest is sealed again over the changed records. The fixture itself is not touched.
 */
const currentFixtureRun = (): string => {
  const copy = join(tmp(), "run");
  cpSync(FIXTURE_RUN, copy, { recursive: true });
  const current = (JSON.parse(readFileSync(join(ROOT, "config/native-observation/bit-equality.json"), "utf8")) as { encoder_versions: Record<string, string> }).encoder_versions["harness-default"] as string;
  const files = (dir: string): string[] => readdirSync(dir, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? files(join(dir, e.name)).map((f) => join(e.name, f)) : [e.name]));
  for (const gen of readdirSync(join(copy, "generations"))) {
    const root = join(copy, "generations", gen);
    for (const f of files(root).filter((f) => /^members\/[^/]+\/records\/[a-z]+\.json$/.test(f.split("\\").join("/")))) {
      const record = JSON.parse(readFileSync(join(root, f), "utf8")) as { encoder_version?: string };
      if (record.encoder_version !== undefined) writeFileSync(join(root, f), `${jcs({ ...record, encoder_version: current } as Json)}\n`);
    }
    const manifestFile = join(root, "manifest.json");
    const manifest = JSON.parse(readFileSync(manifestFile, "utf8")) as Record<string, unknown>;
    const sealed: Record<string, string> = {};
    for (const f of files(root).filter((f) => f !== "manifest.json").sort()) sealed[f.split("\\").join("/")] = createHash("sha256").update(readFileSync(join(root, f))).digest("hex");
    writeFileSync(manifestFile, `${jcs({ ...manifest, files: sealed } as Json)}\n`);
  }
  return copy;
};
const engine = loadEngine();
const COMMIT = "a".repeat(40);
const tmp = (): string => mkdtempSync(join(tmpdir(), "pair-"));
// The Python of the worker environment: the root `.venv` (or the one the caller names); the tests that need it are skipped without one.
const PYTHON = process.env.ARENEON_PAIR_PYTHON ?? join(ROOT, ".venv/bin/python");
const HAVE_PYTHON = existsSync(PYTHON);
// Where `areneon_ml` is importable when the interpreter's own install is not this checkout (a local run beside another worktree).
const LOCAL_PATH = process.env.ARENEON_PAIR_PYTHONPATH ?? "";
let pool: ReturnType<typeof armPool>;
beforeAll(() => {
  pool = armPool(engine);
}, 120_000);

/** A fork checkout of its own: a git repository holding the three audit files, so the HEAD and the audit hashes are real and hermetic. */
function fakeFork(): { dir: string; commit: string } {
  const dir = tmp();
  for (const file of Object.values(AUDIT_FILES)) {
    mkdirSync(dirname(join(dir, file)), { recursive: true });
    writeFileSync(join(dir, file), `artifact ${file}`);
  }
  return { dir, commit: commitFork(dir) };
}

const walk = (dir: string): string[] => readdirSync(dir, { recursive: true }).map((p) => `${String(p)}:${statSync(join(dir, String(p))).mtimeMs}:${statSync(join(dir, String(p))).size}`).sort();

/** A "python" that answers the identity module with the real interpreter and everything else (the policy worker) with the fake worker. */
function wrapper(over: { checkpoints?: PairIdentity["checkpoints"]; encoder?: string; feature_set?: unknown; engine_hash?: string }): string {
  const path = join(tmp(), "python");
  const fake = [`FAKE_ENGINE_DATA_HASH=${over.engine_hash ?? engineDataHash(readEngineDataAny(JSON.parse(readFileSync(DATA_FILE, "utf8"))))}`];
  if (over.encoder !== undefined) fake.push(`FAKE_ENCODER_VERSION=${over.encoder}`);
  if (over.checkpoints !== undefined) fake.push(`FAKE_CHECKPOINTS='${JSON.stringify([{ role: "battle", checkpoint_id: over.checkpoints.battle }, { role: "preview", checkpoint_id: over.checkpoints.preview }])}'`);
  if (over.feature_set !== undefined) fake.push(`FAKE_FEATURE_SET='${JSON.stringify(over.feature_set)}'`);
  writeFileSync(
    path,
    [
      "#!/bin/sh",
      `case "$*" in *pair_identity*)`,
      `  if [ "$1" = "-I" ] && [ -n "${LOCAL_PATH}" ]; then shift; fi`,
      `  PYTHONPATH="${LOCAL_PATH}" exec "${PYTHON}" "$@";;`,
      "esac",
      `exec env ${fake.join(" ")} "${process.execPath}" "${FAKE_WORKER}" ok`,
      "",
    ].join("\n"),
    { mode: 0o755 },
  );
  return path;
}

function standIn(): PolicyClient & { queries: PolicyQueryInput[]; games: Set<string> } {
  const queries: PolicyQueryInput[] = [];
  const games = new Set<string>();
  return {
    queries,
    games,
    ask(battle, query) {
      queries.push(query);
      games.add(battle);
      const open = query.candidates.filter((c) => !c.pending).map((c) => c.choice);
      const pending = query.candidates.filter((c) => c.pending).map((c) => c.choice);
      return Promise.resolve({ schema_version: 1, identity: query.identity, choice: actorRule({ choices: open, pending }), source_policy_id: query.policy_id, elapsed_ms: 0, deadline_outcome: "in_budget" } as never);
    },
  };
}

describe("the learned-pair mix", () => {
  it("is the fourth mix: battle i takes the mixes in turn, and only battles 0 to 2 keep the draws of a three-mix corpus", () => {
    expect(PAIR_MIXES).toEqual([...FRESH_MIXES, "pair"]);
    const seed = campaignSeed({ backend_commit: COMMIT });
    for (const i of [0, 1, 2]) expect(freshSpec(seed, pool, i, FORMAT, 30, PAIR_MIXES).seed).toBe(freshSpec(seed, pool, i, FORMAT, 30).seed);
    expect(freshSpec(seed, pool, 0, FORMAT, 30, PAIR_MIXES).battle_id).toBe("fresh/uniform-all/0");
    expect(freshSpec(seed, pool, 3, FORMAT, 30, PAIR_MIXES).battle_id).toBe("fresh/pair/3");
    expect(freshSpec(seed, pool, 7, FORMAT, 30, PAIR_MIXES).battle_id).toBe("fresh/pair/7");
    // From battle 3 on the draws differ from the three-mix corpus's (mix 3 is another stream), which is why it is a new corpus.
    expect(freshSpec(seed, pool, 3, FORMAT, 30, PAIR_MIXES).seed).not.toBe(freshSpec(seed, pool, 3, FORMAT, 30).seed);
    // Without the argument the three mixes are drawn exactly as before.
    expect(freshSpec(seed, pool, 3, FORMAT, 30).battle_id).toBe("fresh/uniform-all/3");
  });

  it("gives the same seed and teams from the source's actor mix alone (the ledger's check needs no worker)", () => {
    const pair = {} as PairIdentity;
    const source: CampaignSource = { fork_commit: COMMIT, pool_hash: poolHash(pool), format_id: FORMAT, max_turns: 30, actor_mix: { mixes: [...PAIR_MIXES], pair } };
    const want = freshSpec(campaignSeed({ backend_commit: COMMIT }), pool, 3, FORMAT, 30, PAIR_MIXES);
    expect(expectedBattle(source, pool, 3).seed).toBe(want.seed);
    expect(expectedBattle({ fork_commit: COMMIT, pool_hash: source.pool_hash, format_id: FORMAT, max_turns: 30 }, pool, 3).seed).not.toBe(want.seed);
  });

  it("plays both seats of a pair battle through the client in sample mode with the run's play settings, one named game per seat", async () => {
    const client = standIn();
    const play = { temperature_ppm: 700000 };
    const factory = pairActorFactory({ engine, client, policy_id: `policy:${"b".repeat(64)}`, play, known_synthetic: pool.known_synthetic });
    const trace = await traceOf(engine, freshSpec(campaignSeed({ backend_commit: COMMIT }), pool, 3, FORMAT, 30, PAIR_MIXES, factory));
    expect(trace.battle_id).toBe("fresh/pair/3");
    expect(trace.steps.length).toBeGreaterThan(2);
    expect(client.queries.length).toBeGreaterThan(2);
    expect(client.queries.every((q) => q.sampling.kind === "sample" && (q.sampling as { temperature_ppm?: number }).temperature_ppm === 700000)).toBe(true);
    expect([...client.games].sort()).toEqual(["campaign-3-p1", "campaign-3-p2"]);
  }, 300_000);

  it("refuses to play a pair battle without a pair", () => {
    const spec = freshSpec(campaignSeed({ backend_commit: COMMIT }), pool, 3, FORMAT, 30, PAIR_MIXES);
    expect(() => (spec.actors.p1 as (...a: unknown[]) => unknown)({}, {})).toThrow("pair");
  });
});

describe("the pair's policy id", () => {
  const pair = { preview: "40caf620fdf2a752bf448fa6decde9159dc30c570f9347f4a440b86de873de62", battle: "e8bddde25ff21a5777f1765b38abb3e01ac528383ea3d5f70d7cc3109949dd12" };
  // Computed with the Python loop's `records.policy_id` (tests/ml/loop/test_pair_identity.py pins the same two).
  it("is the loop's for a tempered config and for a features config", () => {
    expect(policyId(pair, "sample", { temperature_ppm: 700000 })).toBe("policy:8fa4307313eee277f700e95f8fd0ab439d857395a3668d92e729b8b268ef5e4b");
    expect(policyId(pair, "sample", {}, "a".repeat(64))).toBe("policy:aa7b60e767d866c5998ca1714b099361701793b2bc60513fd96c7cb8aee8f2e2");
  });
});

describe("the shards record the actor mix", () => {
  it("every line's source carries it, a run with another mix is not resumed, and a source without one keeps today's bytes", async () => {
    const mixed: CampaignSource = { fork_commit: COMMIT, pool_hash: poolHash(pool), format_id: FORMAT, max_turns: 30, actor_mix: { mixes: [...FRESH_MIXES] } };
    const ports = (source: CampaignSource) => ({
      record: async (index: number) => ({ trace: await traceOf(engine, freshSpec(campaignSeed({ backend_commit: COMMIT }), pool, index, FORMAT, 30)), ms: 1 }),
      natural: showdownBattleBackend(engine) as never,
      forced: showdownBattleBackend(engine) as never,
      classes: loadInteractionClasses(),
      source,
    });
    const out = join(tmp(), "s.jsonl");
    await runShard(ports(mixed), [0, 1], 2, out);
    expect(readShard(out).every((b) => JSON.stringify(b.source.actor_mix) === JSON.stringify({ mixes: [...FRESH_MIXES] }))).toBe(true);
    await expect(runShard(ports({ ...mixed, actor_mix: { mixes: [...PAIR_MIXES] } }), [0, 1], 2, out)).rejects.toThrow("another corpus");
    const bare = join(tmp(), "b.jsonl");
    const { actor_mix: _drop, ...plain } = mixed;
    await runShard(ports(plain), [0, 1], 1, bare);
    expect(Object.keys(readShard(bare)[0]?.source ?? {})).toEqual(["fork_commit", "pool_hash", "format_id", "max_turns"]);
  }, 300_000);
});

describe("the pair's identity from a file (a scripted shard needs the corpus's source, not the worker)", () => {
  const identity: PairIdentity = { lineage_id: "l", run_config_hash: "c".repeat(64), generation: 2, member: "m0", checkpoints: { preview: "d".repeat(64), battle: "b".repeat(64) }, encoder_version: "e", features_hash: null, play: null, policy_id: `policy:${"e".repeat(64)}`, mode: "sample" };
  const file = (value: unknown): string => {
    const path = join(tmp(), "pair-identity.json");
    writeFileSync(path, typeof value === "string" ? value : `${JSON.stringify(value)}\n`);
    return path;
  };
  const stand = () => Object.assign(showdownBattleBackend(engine), { close: () => undefined });
  const seams = { native: stand as never, regression_limit: 2 };

  it("reads a well formed identity and refuses a file that is missing, not JSON, or not an identity (a rule, never the path)", () => {
    expect(readPairIdentityFile(file(identity))).toEqual(identity);
    expect(readPairIdentityFile(file({ ...identity, member: null }))).toEqual({ ...identity, member: null });
    expect(() => readPairIdentityFile("/nonexistent/pair-identity.json")).toThrow(new PairError("the pair identity file cannot be read"));
    expect(() => readPairIdentityFile(file("{not json"))).toThrow(new PairError("the pair identity file is not JSON"));
    for (const bad of [null, 3, [], { ...identity, generation: "2" }, { ...identity, checkpoints: { preview: "x", battle: "b".repeat(64) } }, { ...identity, policy_id: "policy:x" }, { ...identity, mode: "argmax" }, { ...identity, member: 1 }]) {
      expect(() => readPairIdentityFile(file(bad)), JSON.stringify(bad)).toThrow(new PairError("the pair identity file is not well formed"));
    }
  });

  it("records the actor mix without a worker: shards of the three scripted mixes, and a ledger over them, name the pair as the file does", async () => {
    const fork = fakeFork();
    const d = tmp();
    const head = ["--fork-commit", fork.commit, "--max-turns", "30", "--pair-identity", file(identity), ...passed(identity.policy_id)];
    for (const k of [0, 1, 2]) {
      const out = (await runCampaign(["shard", ...head, "--shard", `${k}/4`, "--battles", "3", "--out", join(d, `s${k}.jsonl`)], ROOT, undefined, seams)) as { written: number };
      expect(out.written).toBe(1);
    }
    const lines = [0, 1, 2].flatMap((k) => readShard(join(d, `s${k}.jsonl`)) as CampaignBattle[]);
    expect(lines.map((b) => b.battle_id.split("/")[1])).toEqual(["uniform-all", "random-legal", "pending-first"]);
    expect(lines.every((b) => JSON.stringify(b.source.actor_mix) === JSON.stringify({ mixes: [...PAIR_MIXES], pair: identity, draws: "pair-campaign", pair_tests_sha256: sha256Jcs(passingTests(identity.policy_id) as never) }))).toBe(true);
    const ledger = (...extra: string[]): string[] => ["ledger", ...head, ...extra, "--shards", [0, 1, 2].map((k) => join(d, `s${k}.jsonl`)).join(","), "--battles", "3", "--out", join(d, "l.jsonl"), "--report", join(d, "r.json"), "--fork-dir", fork.dir];
    const report = (await runCampaign(ledger(), ROOT, undefined, seams)) as { fresh: { battles: number; differences: number } };
    expect(report.fresh.battles).toBe(3);
    expect(report.fresh.differences).toBe(0);
    // A results file nobody can hold to its sources says so in the report; one given another file than it names makes no ledger.
    const files = (r: unknown): unknown => (r as { check_1: { floors: { id: string; found: number; met: boolean }[] } }).check_1.floors.filter((f) => f.id.endsWith("_files_checked")).map((f) => [f.id, f.found, f.met]);
    expect(report).toMatchObject({ pair_tests_sources: { t1: "not_given", t2: "not_given", t3: "not_given" } });
    expect(files(report)).toEqual([["t1_files_checked", 0, false], ["t2_files_checked", 0, false], ["t3_files_checked", 0, false]]);
    const held = await runCampaign(ledger(...sourceFiles()), ROOT, undefined, seams);
    expect(held).toMatchObject({ pair_tests_sources: { t1: "checked", t2: "checked", t3: "checked" } });
    expect(files(held)).toEqual([["t1_files_checked", 1, true], ["t2_files_checked", 1, true], ["t3_files_checked", 1, true]]);
    for (const [option, part] of [["health", "t1"], ["evaluation", "t2"], ["shards", "t3"]]) await expect(runCampaign(ledger(`--pair-tests-${option}`, join(d, "s0.jsonl")), ROOT, undefined, seams)).rejects.toThrow(`${part} of the pair's test results was not computed from`);
    await expect(runCampaign(["shard", ...head, "--shard", "0/4", "--battles", "3", "--out", join(d, "s0.jsonl"), "--pair-tests-health", join(d, "s0.jsonl")], ROOT, undefined, seams)).rejects.toThrow("go with the ledger step's --pair-tests");
    const written = readAdmissionLines(readFileSync(join(d, "l.jsonl"), "utf8"), { showdown_commit: engine.commit });
    expect(written.corpora.find((c) => c.kind === "fresh")?.actor_mix).toEqual(["pending-first", identity.policy_id, "random-legal", "uniform-all"].sort());
    // Another pair is another corpus, for the ledger.
    const other = join(tmp(), "other.json");
    writeFileSync(other, `${JSON.stringify({ ...identity, policy_id: `policy:${"f".repeat(64)}` })}\n`);
    await expect(runCampaign(["ledger", "--fork-commit", fork.commit, "--max-turns", "30", "--pair-identity", other, ...passed(`policy:${"f".repeat(64)}`), "--shards", [0, 1, 2].map((k) => join(d, `s${k}.jsonl`)).join(","), "--battles", "3", "--out", join(d, "l2.jsonl"), "--report", join(d, "r2.json"), "--fork-dir", fork.dir], ROOT, undefined, seams)).rejects.toThrow("another corpus");
  }, 300_000);

  it("plays no battle of a scripted campaign of the same engine commit: the scripted players draw seeds and teams of their own", () => {
    const seed = campaignSeed({ backend_commit: COMMIT });
    const { scripted_draws, check_1 } = loadNativeCheckRule();
    const drawn = (index: number, mixes: readonly FreshMix[], draws?: string) => freshSpec(seed, pool, index, FORMAT, 100, mixes, undefined, undefined, draws);
    const [N, STEP] = [6000, check_1.min_battles / 4];
    const scripted = new Set(Array.from({ length: N }, (_, i) => drawn(i, FRESH_MIXES).seed));
    // from the start and from further on in the range, against every battle of the scripted campaign, whatever its index
    for (const from of [0, STEP]) for (let i = from; i < from + N; i++) expect(scripted.has(drawn(i, PAIR_MIXES, scripted_draws).seed), `${i}`).toBe(false);
    // the control: without a word of its own a third of the scripted battles were that campaign's, with their seed, teams and players
    const same = Array.from({ length: 1200 }, (_, i) => i).filter((i) => i % 4 !== 3 && drawn(i, PAIR_MIXES).seed === drawn(i, FRESH_MIXES).seed && drawn(i, PAIR_MIXES).battle_id === drawn(i, FRESH_MIXES).battle_id);
    expect(same.length).toBe(300);
    // the pair's own battles are drawn as before, and teams change with the seed
    expect(drawn(3, PAIR_MIXES, scripted_draws).seed).toBe(drawn(3, PAIR_MIXES).seed);
    const teams = (draws?: string) => Array.from({ length: 12 }, (_, i) => drawn(i * 4, PAIR_MIXES, draws).teams);
    expect(teams(scripted_draws)).not.toEqual(teams());
  }, 120_000);

  it("starts only on a recorded pass of exactly this pair, and writes nothing without one", async () => {
    const out = join(tmp(), "s.jsonl");
    const start = (...more: string[]): Promise<unknown> => runCampaign(["shard", "--fork-commit", COMMIT, "--max-turns", "30", "--pair-identity", file(identity), "--shard", "0/4", "--out", out, ...more], ROOT, undefined, seams);
    const exception = loadNativeCheckRule().pair_exception;
    const excepted = (over: Parameters<typeof passed>[1]): Promise<unknown> => runCampaign(["shard", "--fork-commit", COMMIT, "--max-turns", "30", "--pair-identity", file({ ...identity, policy_id: exception.policy_id }), "--shard", "0/4", "--out", out, "--battles", "4", ...passed(exception.policy_id, over)], ROOT, undefined, seams);
    await expect(start("--battles", "4")).rejects.toThrow("starts on the pair's passed tests: give --pair-tests");
    await expect(start("--battles", "4", ...passed(`policy:${"0".repeat(64)}`))).rejects.toThrow("of another pair");
    await expect(start("--battles", "4", ...passed(identity.policy_id, { t2: { games: 400, score_lower_bound_ppm: 600_000, record_sha256: "2".repeat(64) } }))).rejects.toThrow("did not pass its tests (t2_score_lower_bound_ppm): the campaign does not start");
    // the rule's exception is of one pair: the same figure starts no other pair's campaign
    const t3 = { steps_per_group: 30_000, distance_ppm: exception.found_ppm, scripted_distance_ppm: 75_000, shards_sha256: ["3".repeat(64)] };
    await expect(start("--battles", "4", ...passed(identity.policy_id, { t3 }))).rejects.toThrow("did not pass its tests (t3_distance_ppm)");
    await expect(excepted({ t3: { ...t3, distance_ppm: exception.found_ppm + 1 } })).rejects.toThrow("did not pass its tests (t3_distance_ppm)");
    await expect(excepted({ t3, t1: { preview_alarm: true, battle_alarm: false, report_sha256: "1".repeat(64) } })).rejects.toThrow("did not pass its tests (t1_health_alarms, t3_distance_ppm)");
    // one that was not measured is not passed either
    await expect(start("--battles", "4", ...passed(identity.policy_id, { t1: undefined as never }))).rejects.toThrow("(t1_health_alarms)");
    expect(existsSync(out)).toBe(false);
    await expect(runCampaign(["shard", "--fork-commit", COMMIT, "--shard", "0/4", "--battles", "4", "--out", out, ...passed(identity.policy_id)], ROOT, undefined, seams)).rejects.toThrow("--pair-tests goes with a learned pair");
    await expect(start("--battles", "4", ...passed(identity.policy_id))).resolves.toEqual({ written: 1 });
    rmSync(out);
    await expect(excepted({ t3 })).resolves.toEqual({ written: 1 });
  }, 300_000);

  it("plays the battles the pair is tested on from a range of their own, without a pass, and never across a range's edge", async () => {
    const { battle_ranges: ranges } = loadNativeCheckRule();
    const out = join(tmp(), "t3.jsonl");
    const start = (from: number, end: number, ...more: string[]): Promise<unknown> => runCampaign(["shard", "--fork-commit", COMMIT, "--max-turns", "30", "--pair-identity", file(identity), "--shard", "0/4", "--out", out, "--from", String(from), "--battles", String(end), ...more], ROOT, undefined, seams);
    const { first, last } = ranges.pair_tests;
    for (const [from, end] of [[first - 1, first + 3], [last, last + 2], [ranges.check_1.last, ranges.check_1.last + 2], [ranges.check_2.last, ranges.check_2.last + 2]] as const) await expect(start(from, end), `${from}`).rejects.toThrow("a learned pair's battles are 0 to 399999, 400000 to 899999 for the check with the run's own model, or 900000 to 999999 for its tests");
    // All battles of the check with the run's own model are that model's, so it takes no identity alone.
    await expect(start(ranges.check_2.first, ranges.check_2.first + 4)).rejects.toThrow("it holds no scripted battle");
    await expect(start(first, first + 4, ...passed(identity.policy_id))).rejects.toThrow("take no --pair-tests");
    expect(existsSync(out)).toBe(false);
    await expect(start(first, first + 4)).resolves.toEqual({ written: 1 });
    const [line] = readShard(out) as CampaignBattle[];
    expect(line?.index).toBe(first);
    expect(line?.source.actor_mix?.pair_tests_sha256).toBeUndefined();
    // another seed and other teams than any battle of the campaign with the same place in its mix
    expect(line?.seed).not.toBe(freshSpec(campaignSeed({ backend_commit: COMMIT }), pool, 0, FORMAT, 30, PAIR_MIXES).seed);
  }, 300_000);

  it("refuses a shard that holds a pair battle (it has no worker), and refuses the file together with the run directory", async () => {
    const base = (shard: string): string[] => ["shard", "--fork-commit", COMMIT, "--pair-identity", file(identity), ...passed(identity.policy_id), "--shard", shard, "--battles", "8", "--out", join(tmp(), "s.jsonl")];
    // S a multiple of the mix count keeps one mix in a shard; only K mod 4 = 3 is the pair's.
    for (const shard of ["3/4", "7/8", "0/3", "0/1", "1/6"]) await expect(runCampaign(base(shard), ROOT, undefined, seams), shard).rejects.toThrow(new CampaignUsageError("--pair-identity (no worker) takes only shards of scripted battles: --shard K/S with S a multiple of 4 and K mod 4 not 3"));
    await expect(runCampaign([...base("0/4"), "--pair-run-dir", FIXTURE_RUN, "--pair-generation", "2", "--pair-member", "m0", "--pair-python", PYTHON], ROOT, undefined, seams)).rejects.toThrow(new CampaignUsageError("--pair-identity or --pair-run-dir, not both"));
    await expect(runCampaign([...base("0/4"), "--pair-generation", "2"], ROOT, undefined, seams)).rejects.toThrow("go with --pair-run-dir");
  }, 120_000);
});

describe("reading the pair's identity from the interpreter's output", () => {
  const good = { lineage_id: "l", run_config_hash: "c".repeat(64), generation: 2, member: "m0", checkpoints: { preview: "d".repeat(64), battle: "b".repeat(64) }, encoder_version: "e", features_hash: null, play: null, policy_id: `policy:${"e".repeat(64)}`, mode: "sample" };
  /** A "python" that prints the given text on stdout and exits 0, or prints stderr and exits 1. */
  const script = (stdout: string, stderr = "", code = 0): string => {
    const dir = tmp();
    writeFileSync(join(dir, "out"), stdout);
    writeFileSync(join(dir, "err"), stderr);
    const path = join(dir, "python");
    writeFileSync(path, `#!/bin/sh\ncat "${join(dir, "err")}" >&2\ncat "${join(dir, "out")}"\nexit ${code}\n`, { mode: 0o755 });
    return path;
  };
  const read = (python: string): PairIdentity => readPairIdentity("/nowhere", 2, "m0", python);
  it("returns a well formed identity", () => {
    expect(read(script(JSON.stringify(good)))).toEqual(good);
    expect(readPairIdentity("/nowhere", 2, null, script(JSON.stringify({ ...good, member: null })))).toEqual({ ...good, member: null });
  });
  it("asks for a generation without its games only when told to", () => {
    // it prints the options it got as its error
    const path = join(tmp(), "python");
    writeFileSync(path, '#!/bin/sh\necho "$@" >&2\nexit 1\n', { mode: 0o755 });
    expect(() => readPairIdentity("/nowhere", 2, null, path, undefined, undefined, true)).toThrow(/ --generation 2 --allow-pruned$/);
    expect(() => readPairIdentity("/nowhere", 2, null, path)).toThrow(/ --generation 2$/);
    vi.stubEnv("CLAUDECODE", "");
    vi.stubEnv("AI_AGENT", "");
    try {
      expect(() => readPairIdentity("/nowhere", 2, null, path, undefined, undefined, true, true)).toThrow(/ --allow-pruned --allow-private$/);
      vi.stubEnv("CLAUDECODE", "1");
      expect(() => readPairIdentity("/nowhere", 2, null, path, undefined, undefined, true, true)).toThrow("an agent session");
    } finally {
      vi.unstubAllEnvs();
    }
  });
  it("gives the interpreter's stderr when it fails, and a fixed message when it says nothing", () => {
    expect(() => read(script("", "no member m9\n", 1))).toThrow(new PairError("no member m9"));
    expect(() => read(script("", "", 1))).toThrow(new PairError("the pair's identity could not be read"));
    expect(() => read("/nonexistent/python")).toThrow(PairError);
  });
  it("wraps output that is not JSON (a traceback) or not an object as a fixed PairError", () => {
    expect(() => read(script("Traceback (most recent call last):\n  boom\n"))).toThrow(new PairError("the pair identity the run gave is not JSON"));
    for (const text of ["null", "3", "[]"]) expect(() => read(script(text))).toThrow(new PairError("the pair identity the run gave is not well formed"));
  });
  it("refuses each field that is missing or wrong", () => {
    const bad: Record<string, unknown>[] = [
      { generation: 3 },
      { generation: "2" },
      { checkpoints: undefined },
      { checkpoints: { preview: "d".repeat(64), battle: "x" } },
      { checkpoints: { preview: "x", battle: "b".repeat(64) } },
      { encoder_version: 1 },
      { policy_id: "policy:x" },
      { mode: "argmax" },
      { member: "m1" },
      { member: null },
    ];
    for (const over of bad) expect(() => read(script(JSON.stringify({ ...good, ...over }))), JSON.stringify(over)).toThrow(new PairError("the pair identity the run gave is not well formed"));
  });
});

describe.skipIf(!HAVE_PYTHON)("the pair of a committed run (read by the progress evaluation's rules)", () => {
  const read = (generation = 2, member: string | null = "m0", dir = FIXTURE_RUN): PairIdentity => readPairIdentity(dir, generation, member, wrapper({}));
  it("names the fixture run's member by its manifest and writes nothing under the run", () => {
    const before = walk(FIXTURE_RUN);
    const found = read();
    const manifest = JSON.parse(readFileSync(join(FIXTURE_RUN, "generations/g000002/manifest.json"), "utf8")) as { members: Record<string, { checkpoints: PairIdentity["checkpoints"] }> };
    expect(found.checkpoints).toEqual(manifest.members.m0?.checkpoints);
    expect(found.member).toBe("m0");
    expect(found.generation).toBe(2);
    expect(found.policy_id).toBe(policyId(found.checkpoints, "sample", {}, undefined));
    expect(walk(FIXTURE_RUN)).toEqual(before);
  });
  it("refuses a generation that is not committed, a member it does not have and a file that differs from the manifest", () => {
    expect(() => read(9)).toThrow(/not committed|generation 9/);
    expect(() => read(2, "m9")).toThrow("no member m9");
    const copy = join(tmp(), "run");
    cpSync(FIXTURE_RUN, copy, { recursive: true });
    const record = join(copy, "generations/g000002/members/m0/records/battle.json");
    writeFileSync(record, readFileSync(record, "utf8").replace('"synthetic"', '"private"'));
    expect(() => read(2, "m0", copy)).toThrow("differ from its manifest");
  });
  it("refuses a wrong checkpoint set (another member's records under the manifest's pair)", () => {
    const copy = join(tmp(), "run");
    cpSync(FIXTURE_RUN, copy, { recursive: true });
    cpSync(join(copy, "generations/g000002/members/m1/records/battle.json"), join(copy, "generations/g000002/members/m0/records/battle.json"));
    expect(() => read(2, "m0", copy)).toThrow("differ from its manifest");
  });
});

describe.skipIf(!HAVE_PYTHON)("the worker path of the command", () => {
  const featureHash = (): string => {
    try {
      featureSetup(engine, readTrainingRunConfig({ ...JSON.parse(readFileSync(join(FIXTURE_RUN, "run-config.json"), "utf8")), model: withFeatures("0".repeat(64)) }));
    } catch (error) {
      return /computes as ([0-9a-f]{64})/.exec((error as Error).message)?.[1] ?? "";
    }
    return "";
  };
  const withFeatures = (hash: string): unknown => {
    const config = JSON.parse(readFileSync(join(FIXTURE_RUN, "run-config.json"), "utf8")) as { model: { encoder: { options?: unknown } } };
    return { ...config.model, encoder: { ...config.model.encoder, options: { candidate_features: { feature_set: "probe-damage/1", feature_set_hash: hash } } } };
  };

  it("starts the worker (frozen-pair client, the config's feature statement), plays a pair battle with features, closes it and writes nothing under the run", async () => {
    // A run directory whose config names this checkout's feature set; the worker is the fake, which states the pair it was started for.
    const run = join(tmp(), "run");
    mkdirSync(run);
    const config = JSON.parse(readFileSync(join(FIXTURE_RUN, "run-config.json"), "utf8")) as Record<string, unknown>;
    writeFileSync(join(run, "run-config.json"), JSON.stringify({ ...config, model: withFeatures(featureHash()) }));
    const identity: PairIdentity = { lineage_id: "l", run_config_hash: "c".repeat(64), generation: 2, member: "m0", checkpoints: { preview: "d".repeat(64), battle: "b".repeat(64) }, encoder_version: "fake-1", features_hash: featureHash(), play: null, policy_id: `policy:${"e".repeat(64)}`, mode: "sample" };
    const statement = { feature_set: "probe-damage/1", feature_set_hash: featureHash() };
    const before = walk(run);
    const worker = await pairWorker(engine, run, wrapper({ feature_set: statement }), undefined, identity);
    try {
      await worker.beginGame();
      const trace = await traceOf(engine, freshSpec(campaignSeed({ backend_commit: COMMIT }), pool, 3, FORMAT, 30, PAIR_MIXES, worker.actors(pool.known_synthetic)));
      expect(trace.battle_id).toBe("fresh/pair/3");
      expect(trace.steps.length).toBeGreaterThan(2);
    } finally {
      await worker.close();
    }
    expect(walk(run)).toEqual(before);
  }, 300_000);

  it("starts a pair named for the old pin's feature set only through an approved rebind record, and plays with rows labelled as the run names them", async () => {
    // The l1 lineage's case (#1636): the config names the old pin's hash of probe-outcome/1; this checkout computes another.
    const OLD = "c0ba6961fb75fcca35b5c090cfb46de400bcecf7557b0a1b65f6b1945f489512";
    const run = join(tmp(), "run");
    mkdirSync(run);
    const raw = JSON.parse(readFileSync(join(FIXTURE_RUN, "run-config.json"), "utf8")) as { model: { encoder: { options?: unknown } } };
    const options = { candidate_features: { feature_set: "probe-outcome/1", feature_set_hash: OLD } };
    writeFileSync(join(run, "run-config.json"), JSON.stringify({ ...raw, model: { ...raw.model, encoder: { ...raw.model.encoder, options } } }));
    const computed = computedFeatureSetup(engine, readTrainingRunConfig(JSON.parse(readFileSync(join(run, "run-config.json"), "utf8"))));
    const found = (computed as NonNullable<typeof computed>).found;
    const fields = [...ALLOWED_DIFFERING_FIELDS];
    const side = (commit: string, hash: string) => ({ showdown_commit: commit, engine_data_hash: "1".repeat(64), feature_set_hash: hash });
    const record = {
      schema_version: 1,
      format_id: FORMAT,
      feature_set: "probe-outcome/1",
      old: side("1".repeat(40), OLD),
      new: side(engine.commit, found),
      identity: { differing_fields: fields, unchanged_hash: unchangedHash(featureSetIdentity(engine, (computed as NonNullable<typeof computed>).configs, "probe-outcome/1"), fields) },
      verification: { corpus: [{ id: "random", decisions: 4, differing: 0 }], corpus_digest: "c".repeat(64), decisions: 4, differing: 0, differing_share_ppm: 0, differences: [], differences_digest: "d".repeat(64), negative_control: { tampered: 3, tampered_caught: 3 } },
    };
    const dirOf = (r: object): string => {
      const dir = tmp();
      writeFileSync(join(dir, `feature-set-rebind-${OLD.slice(0, 12)}-${found.slice(0, 12)}.json`), JSON.stringify(r));
      return dir;
    };
    const approved = dirOf(approveForTest(record));
    const identity: PairIdentity = { lineage_id: "l", run_config_hash: "c".repeat(64), generation: 2, member: "m0", checkpoints: { preview: "d".repeat(64), battle: "b".repeat(64) }, encoder_version: "fake-1", features_hash: OLD, play: null, policy_id: `policy:${"e".repeat(64)}`, mode: "sample" };
    const statement = { feature_set: "probe-outcome/1", feature_set_hash: OLD };
    const python = wrapper({ feature_set: statement });
    // Refused with no record, with an unapproved one and with one for other content.
    await expect(pairWorker(engine, run, python, undefined, identity, tmp())).rejects.toThrow(/which this checkout computes as/);
    await expect(pairWorker(engine, run, python, undefined, identity, dirOf(record))).rejects.toThrow(/carries no approval/);
    await expect(pairWorker(engine, run, python, undefined, identity, dirOf({ ...approveForTest(record), format_id: "other" }))).rejects.toThrow(/approval names other content/);
    // Accepted through the approved one: the worker states the old hash, the battle is played, and the run is not written.
    const before = walk(run);
    const worker = await pairWorker(engine, run, python, undefined, identity, approved);
    try {
      await worker.beginGame();
      const trace = await traceOf(engine, freshSpec(campaignSeed({ backend_commit: COMMIT }), pool, 3, FORMAT, 30, PAIR_MIXES, worker.actors(pool.known_synthetic)));
      expect(trace.battle_id).toBe("fresh/pair/3");
      expect(trace.steps.length).toBeGreaterThan(2);
    } finally {
      await worker.close();
    }
    expect(walk(run)).toEqual(before);
  }, 300_000);

  it("re-records an unplayable pair-mix claim through the pair worker, and starts the worker only when such a claim exists", async () => {
    const run = currentFixtureRun();
    const fork = fakeFork();
    const found = readPairIdentity(run, 2, "m0", wrapper({}), DATA_FILE, ENCODER_DIR);
    const good = wrapper({ checkpoints: found.checkpoints, encoder: found.encoder_version });
    const broken = wrapper({ checkpoints: found.checkpoints, encoder: found.encoder_version, engine_hash: "0".repeat(64) });
    const head = ["--fork-commit", fork.commit, "--max-turns", "30"];
    const pairArgs = (py: string) => ["--pair-run-dir", run, "--pair-generation", "2", "--pair-member", "m0", "--pair-python", py, "--encoder-rebind-dir", ENCODER_DIR, ...passed(found.policy_id)];
    const stand = () => Object.assign(showdownBattleBackend(engine), { close: () => undefined });
    const seams = { native: stand as never, regression_limit: 1 };
    const d = tmp();
    await runCampaign(["shard", ...head, ...pairArgs(good), "--shard", "0/1", "--battles", "4", "--out", join(d, "s.jsonl")], ROOT, undefined, seams);
    const lines = readShard(join(d, "s.jsonl")) as CampaignBattle[];
    const ledger = (py: string, shards: string): string[] => fromCampaign(["ledger", ...head, ...pairArgs(py), "--shards", shards, "--battles", "4", "--out", join(d, "l.jsonl"), "--report", join(d, "r.json"), "--fork-dir", fork.dir]);
    // No unplayable line: no worker is started, so a worker that would refuse its handshake is never reached.
    await expect(runCampaign(ledger(broken, join(d, "s.jsonl")), ROOT, undefined, seams)).resolves.toBeTruthy();
    // Battle 3 is the pair mix. Claimed unplayable, it needs the worker: a broken one stops the ledger (and is closed), a good one plays the
    // battle, which does not crash, so the claim is refused.
    const claimed = { source: lines[3]?.source, index: 3, unplayable: { phase: "record", engine_error: "choices-done-after-request" } };
    writeFileSync(join(d, "forged.jsonl"), [...lines.slice(0, 3), claimed].map((b) => `${JSON.stringify(b)}\n`).join(""));
    await expect(runCampaign(ledger(broken, join(d, "forged.jsonl")), ROOT, undefined, seams)).rejects.toThrow("engine_data_hash");
    await expect(runCampaign(ledger(good, join(d, "forged.jsonl")), ROOT, undefined, seams)).rejects.toThrow("does not crash");
  }, 300_000);

  it("refuses a worker that states another pair than the run's, and starts no worker for a shard without the pair mix", async () => {
    const identity: PairIdentity = { lineage_id: "l", run_config_hash: "c".repeat(64), generation: 2, member: "m0", checkpoints: { preview: "d".repeat(64), battle: "b".repeat(64) }, encoder_version: "fake-1", features_hash: null, play: null, policy_id: `policy:${"e".repeat(64)}`, mode: "sample" };
    await expect(pairWorker(engine, FIXTURE_RUN, wrapper({ checkpoints: { preview: "1".repeat(64), battle: "2".repeat(64) } }), undefined, identity)).rejects.toThrow("the worker loaded other checkpoints");
  }, 120_000);

  it("runs a shard and a ledger of a corpus with the pair mix: the pair's battles are played by the worker, the source carries the mix, the ledger checks it", async () => {
    const run = currentFixtureRun();
    const fork = fakeFork();
    const found = readPairIdentity(run, 2, "m0", wrapper({}), DATA_FILE, ENCODER_DIR);
    const py = wrapper({ checkpoints: found.checkpoints, encoder: found.encoder_version });
    const d = tmp();
    const head = ["--fork-commit", fork.commit, "--max-turns", "30"];
    const pair = (generation: string) => ["--pair-run-dir", run, "--pair-generation", generation, "--pair-member", "m0", "--pair-python", py, "--encoder-rebind-dir", ENCODER_DIR, ...passed(readPairIdentity(run, Number(generation), "m0", wrapper({}), DATA_FILE, ENCODER_DIR).policy_id)];
    const stand = () => Object.assign(showdownBattleBackend(engine), { close: () => undefined });
    const seams = { native: stand as never, regression_limit: 2 };
    const out = (await runCampaign(["shard", ...head, ...pair("2"), "--shard", "0/1", "--battles", "5", "--out", join(d, "s.jsonl")], ROOT, undefined, seams)) as { written: number };
    expect(out).toEqual({ written: 5 }); // a pair without the sheet: the result has no other key
    const lines = readShard(join(d, "s.jsonl")) as CampaignBattle[];
    expect(lines.map((b) => b.battle_id.split("/")[1])).toEqual(["uniform-all", "random-legal", "pending-first", "pair", "uniform-all"]);
    expect(lines.every((b) => JSON.stringify(b.source.actor_mix?.pair?.checkpoints) === JSON.stringify(found.checkpoints) && b.source.actor_mix?.pair?.policy_id === found.policy_id)).toBe(true);
    // The ledger recomputes seed and teams from the recorded mixes and reads the same identity ...
    const ledger = (generation: string): string[] => fromCampaign(["ledger", ...head, ...pair(generation), "--shards", join(d, "s.jsonl"), "--battles", "5", "--out", join(d, "l.jsonl"), "--report", join(d, "r.json"), "--fork-dir", fork.dir]);
    // The pair's battles are evidence only as files of a campaign that passed.
    const bare = ledger("2").slice(0, -2);
    await expect(runCampaign(bare, ROOT, undefined, seams)).rejects.toThrow("needs the list of the pair's campaign");
    for (const state of PAIR_CAMPAIGN_ENDS.filter((end) => end !== "passed")) await expect(runCampaign(fromCampaign(bare, { list: state }), ROOT, undefined, seams), state).rejects.toThrow("only a campaign that passed is evidence");
    // A list that says passed is not enough: the campaign's own state says it too, of this pair, and is the file the list names.
    for (const fault of [{ own: "difference" }, { own: "stopped" }, { policy_id: `policy:${"0".repeat(64)}` }]) await expect(runCampaign(fromCampaign(bare, fault), ROOT, undefined, seams), JSON.stringify(fault)).rejects.toThrow("not that of a passed campaign of this pair");
    await expect(runCampaign(fromCampaign(bare, { unlisted: true }), ROOT, undefined, seams)).rejects.toThrow("(state) is not one its campaign's list names");
    const alone = join(tmp(), "files.json");
    writeFileSync(alone, readFileSync(ledger("2").at(-1) as string));
    await expect(runCampaign([...bare, "--pair-campaign", alone], ROOT, undefined, seams)).rejects.toThrow("is not beside its list");
    // A pair's battle that does not say who played is no scripted one: refused, with the list and without it.
    const nameless = join(d, "nameless.jsonl");
    const strip = (b: CampaignBattle): object => ({ ...b, source: { ...b.source, actor_mix: undefined } });
    writeFileSync(nameless, lines.map((b) => `${JSON.stringify(strip(b))}\n`).join(""));
    const withNameless = bare.map((word) => (word === join(d, "s.jsonl") ? nameless : word));
    for (const args of [withNameless, fromCampaign(withNameless)]) await expect(runCampaign(args, ROOT, undefined, seams)).rejects.toThrow("names no pair: it is of another corpus");
    const edited = join(d, "edited.jsonl");
    writeFileSync(edited, readFileSync(join(d, "s.jsonl"), "utf8").replace('"record":', '"record": '));
    await expect(runCampaign(ledger("2").map((word) => (word === join(d, "s.jsonl") ? edited : word)), ROOT, undefined, seams)).rejects.toThrow("(shards) is not one its campaign's list names");
    await expect(runCampaign([...ledger("2"), ...sourceFiles()], ROOT, undefined, seams)).rejects.toThrow(/\((tests|health|evaluation)\) is not one/);
    expect(existsSync(join(d, "l.jsonl"))).toBe(false);
    const report = (await runCampaign(ledger("2"), ROOT, undefined, seams)) as { fresh: { battles: number; differences: number } };
    expect(report.fresh.battles).toBe(5);
    expect(report.fresh.differences).toBe(0);
    const written = readAdmissionLines(readFileSync(join(d, "l.jsonl"), "utf8"), { showdown_commit: engine.commit });
    expect(written.tier).toBe("provisional");
    expect(written.corpora.find((c) => c.kind === "fresh")?.actor_mix).toEqual(["pending-first", found.policy_id, "random-legal", "uniform-all"].sort());
    // ... so another generation's pair, or no pair, is another corpus, for the shard (not resumed) and for the ledger.
    await expect(runCampaign(ledger("1"), ROOT, undefined, seams)).rejects.toThrow("another corpus");
    await expect(runCampaign(["ledger", ...head, "--shards", join(d, "s.jsonl"), "--battles", "5", "--out", join(d, "l2.jsonl"), "--report", join(d, "r2.json"), "--fork-dir", fork.dir], ROOT, undefined, seams)).rejects.toThrow("holds a battle of a pair's campaign: it is of another corpus");
    // One such line among scripted ones is enough, also when it is a scripted player's battle of the pair's campaign.
    const mixed = join(d, "mixed.jsonl");
    const plain = lines.map((b) => ({ ...b, source: { ...b.source, actor_mix: undefined } }));
    writeFileSync(mixed, [lines[0], ...plain.slice(1)].map((b) => `${JSON.stringify(b)}\n`).join(""));
    await expect(runCampaign(["ledger", ...head, "--shards", mixed, "--battles", "5", "--out", join(d, "l3.jsonl"), "--report", join(d, "r3.json"), "--fork-dir", fork.dir], ROOT, undefined, seams)).rejects.toThrow("holds a battle of a pair's campaign");
    expect(existsSync(join(d, "l3.jsonl"))).toBe(false);
    // A shard of another generation's pair stops at the worker (it states generation 2's checkpoints) or at the resume check; it never extends this file.
    const before = readFileSync(join(d, "s.jsonl"), "utf8");
    await expect(runCampaign(["shard", ...head, ...pair("1"), "--shard", "0/1", "--battles", "5", "--out", join(d, "s.jsonl")], ROOT, undefined, seams)).rejects.toThrow();
    expect(readFileSync(join(d, "s.jsonl"), "utf8")).toBe(before);
  }, 600_000);

  it("needs the generation and the interpreter named, and a population's member, and none of them without the run directory", async () => {
    const base = ["shard", "--fork-commit", COMMIT, "--shard", "0/1", "--battles", "1", "--out", join(tmp(), "s.jsonl")];
    const seams = { native: (() => Object.assign(showdownBattleBackend(engine), { close: () => undefined })) as never };
    await expect(runCampaign([...base, "--pair-run-dir", FIXTURE_RUN], ROOT, undefined, seams)).rejects.toThrow(CampaignUsageError);
    await expect(runCampaign([...base, "--pair-run-dir", FIXTURE_RUN, "--pair-member", "m0", "--pair-python", PYTHON], ROOT, undefined, seams)).rejects.toThrow("--pair-generation");
    await expect(runCampaign([...base, "--pair-run-dir", FIXTURE_RUN, "--pair-generation", "2", "--pair-python", wrapper({})], ROOT, undefined, seams)).rejects.toThrow("a population: name the member");
    await expect(runCampaign([...base, "--pair-generation", "2"], ROOT, undefined, seams)).rejects.toThrow("go with --pair-run-dir");
  }, 120_000);
});
