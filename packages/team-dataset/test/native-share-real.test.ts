// A generation played whole and the same generation played as two shares, on the real native engine: the inference service, its Rust workers, the tensor
// audit's Python process and the shadow replay on the pinned Showdown. The stand-in engine of `native-share.test.ts` cannot show that the seeds, the sheet
// blocks and the service's batching are the same when a share starts in the middle of the plan and other games fill the batches.
//
// The pair is a small untrained network on the CPU that reads the opponent sheet; half the games are played with open sheets. Compared, game by game of the
// plan: the outcomes, the hash of every Episode, the digest of every recorded tensor, and which decisions the sampled audit compares.
//
// Needs what `native-service-loop.python.test.ts` needs; the workflow `native-service-loop.yml` sets it and requires it (ARENEON_REQUIRE_NINJASK=1).
// Elsewhere the suite is skipped.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { admissionHash, LEVEL_2_RULE, readAdmissionLines } from "@areneon/differential";
import { readInteractionClasses } from "@areneon/differential/battle";
import { NATIVE_ACTOR_PREFIXES, nativeBattleBackend, nativeServerCommand, PLAY_JUDGE, resumeStanding, type ResumeInput, weightedShadowSample } from "@areneon/native-engine-bridge";
import {
  ACTIVE_FORMAT, ACTIVE_OPEN_FORMAT, activeFormatSample, battleBackendOf, engineDataPath, type GamePlan, goldenTeamVocabulary, interimPoolSource, loadEngine, type NativeGenerationContext, type NativeGenerationRunner,
  type PlayedEntry, readFormTable, readShardFile, readShareOrder, readTrainingRunConfig, resolveFormat, runGenerationCli, type ShareManifest, type ShareOrder,
} from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { HAVE_NATIVE, REQUIRED } from "../../native-engine-bridge/test/support.ts";
import { readerSha256 } from "../../public-state/src/index.ts";
import { SAMPLES_DIR } from "../../showdown-bridge/src/samples.ts";
import { createBeliefFeatures } from "../src/belief-features.ts";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { DATASETS_DIR } from "../src/fixtures.ts";
import { datasetPoolSource } from "../src/loop-pool.ts";
import { defaultAuditPort, type DigestPort } from "../src/native-audit-port.ts";
import { auditedSeat, defaultWaveHost, nativeRunnerWith, waveSampling } from "../src/native-run.ts";
import { type NativeSummary, playNativeGeneration } from "../src/native-generation.ts";
import { priorsDir } from "../src/native-rescore-priors.ts";
import { nativeRouting } from "../src/native-seam.ts";
import { type NativeOrderInput, type NativeShare, ownNativeOrder, playNativeShare } from "../src/native-share.ts";
import { nativeSheetConfig } from "../src/native-sheet-config.ts";
import { sheetRouteData } from "../src/native-sheet-route.ts";
import { WaveCounters } from "../src/native-wave-counters.ts";
import { waveBackend } from "../src/native-wave-host.ts";
import { DAMAGE_AWARE_POLICY_ID } from "../src/native-wave-request.ts";
import { checkShare } from "../src/share-checks.ts";
import { nativeShareManifest, playEnvironment } from "../src/share-manifest-writer.ts";
import { sheetBuild } from "../src/sheet-pool.ts";
import { routedPolicyIdOf } from "../src/throughput/loop-play.ts";
import { prepareStanding } from "../src/throughput/native-loop-arm.ts";
import { resolveIds } from "../src/throughput/showdown-arm.ts";
import { auditCommandOf } from "../src/throughput/wave-launcher.ts";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const python = process.env.ARENEON_WAVE_HOST_PYTHON as string;
const loopPy = process.env.ARENEON_LOOP_PY_PATH as string;
const ledgerPath = process.env.ARENEON_NATIVE_LEDGER as string;
const data = process.env.ARENEON_NINJASK_DATA as string;
const worker = process.env.ARENEON_WAVE_WORKER as string;
const ENGINE_DATA = engineDataPath(ACTIVE_FORMAT);
const available = HAVE_NATIVE && [python, loopPy, ledgerPath, data, worker].every((value) => value !== undefined) && existsSync(worker) && existsSync(ledgerPath);
if (!available && REQUIRED) throw new Error("ARENEON_REQUIRE_NINJASK=1: the native module, ARENEON_WAVE_HOST_PYTHON, ARENEON_LOOP_PY_PATH, ARENEON_WAVE_WORKER (a built worker) and ARENEON_NATIVE_LEDGER (a fetched ledger) are needed");

const GAMES = 12;
const SHARES = 2;
const STRIDE = 3;
const WORKERS = 2;
const WRITERS = 2;
const THREADS = 2;
/** Rows of one policy call. More than one, so that rows of different games share a call. */
const ROWS = 4;

const json = <T>(...path: string[]): T => JSON.parse(readFileSync(join(...path), "utf8")) as T;
const sha = (text: string): string => createHash("sha256").update(text).digest("hex");
const run = (command: string, args: readonly string[], env: Record<string, string> = {}): string => execFileSync(command, [...args], { env: { ...process.env, ...env }, encoding: "utf8", maxBuffer: 1 << 26 });

/** One comparison of the audit: the decision (by the player's own view) and the digest its rebuilt tensors have. */
interface Compared {
  decision: string;
  tensor_sha256: string;
}
/** The audit's own processes, with every comparison written down in the order it was asked for. */
function listening(seen: Compared[]): DigestPort {
  const port = defaultAuditPort(WRITERS);
  return {
    digest: async (observation, extras) => {
      const entry: Compared = { decision: sha(`${observation.player}\n${observation.log.join("\n")}`), tensor_sha256: "" };
      seen.push(entry);
      return (entry.tensor_sha256 = await port.digest(observation, extras));
    },
    close: () => port.close(),
  };
}

/** The hash of each Episode in a directory (its file's name), by the game's seed and the seat. */
const episodesOf = (directory: string): Map<string, string> =>
  new Map(
    readdirSync(directory).map((name) => {
      const { player, provenance } = json<{ player: string; provenance: { collection: { seed: string } } }>(directory, name);
      return [`${provenance.collection.seed} ${player}`, name.replace(/\.json$/, "")];
    }),
  );

describe.skipIf(!available)("a generation in two shares on the real native engine", () => {
  let dir: string;
  let argv: (out: string) => string[];
  const whole: Compared[] = [];
  const gathered: NativeSummary[] = [];
  const shares: { played: NativeShare; compared: Compared[]; dir: string; manifest: ShareManifest }[] = [];

  /** Plays through the play script's own command line, with `runner` in the place of the native runner: the shares get the very context a whole generation gets. */
  const play = async (out: string, runner: NativeGenerationRunner): Promise<void> => {
    const code = await runGenerationCli(argv(out), () => undefined, datasetPoolSource(interimPoolSource), undefined, undefined, (context) => createBeliefFeatures(context), undefined, runner);
    expect(code).toBe(0);
  };

  /** What `native-run.ts` builds for a generation on the wave path, for one process: a host, a service and an audit of its own. */
  const processRunner = (work: (process: { context: NativeGenerationContext; input: NativeOrderInput; audit: DigestPort; compared: Compared[]; environmentPath: string }) => Promise<void>): NativeGenerationRunner => async (context: NativeGenerationContext) => {
    const { engine, config, generation, pool, policy_id } = context;
    const native = battleBackendOf(config) as NonNullable<ReturnType<typeof battleBackendOf>>;
    const standing = resumeStanding(context.state as ResumeInput);
    const command = (format: string): ReturnType<typeof nativeServerCommand> =>
      nativeServerCommand({ repoRoot: ROOT, python: process.env.ARENEON_NINJASK_PYTHON as string, module: process.env.ARENEON_NINJASK_PYTHONPATH as string, data, format, threads: THREADS });
    const engineOf = (mode: "natural" | "forced", judge: typeof PLAY_JUDGE | "all") => (format: string): ReturnType<typeof nativeBattleBackend> => nativeBattleBackend(engine, { command: command(format), backend_commit: native.backend_commit, mode, judge });
    const environmentPath = join(context.out, "inference-env.json");
    const backend = waveBackend({
      host: defaultWaveHost(WORKERS, context.pair), engine, format_id: config.format_id, open_format: ACTIVE_OPEN_FORMAT, teams: pool.teams, team_hashes: pool.hashes, max_turns: config.generation.max_turns,
      backend_commit: native.backend_commit, policy_id, threads: THREADS, sampling: waveSampling(config), inference_env_path: environmentPath, natural: engineOf("natural", PLAY_JUDGE), forced: engineOf("forced", "all"), counters: new WaveCounters(),
    });
    const compared: Compared[] = [];
    const audit = listening(compared);
    try {
      const sheet = sheetRouteData(config);
      const input: NativeOrderInput = {
        options: { engine, config, generation, policy_id, client: context.client, pool, ...(context.sheet === undefined ? {} : { sheet: context.sheet }) },
        native_actors: [...NATIVE_ACTOR_PREFIXES, DAMAGE_AWARE_POLICY_ID],
        ...(sheet === undefined ? {} : { sheet }),
        standing,
        backend,
        forms: readFormTable(json(ROOT, "fixtures/showdown", config.format_id, "form-table.json"), { showdown_commit: engine.commit, format_id: config.format_id }),
        attempt: 1,
        pair: { preview: context.pair.preview, battle: context.pair.battle, of_generation: 0 },
        code_commit: run("git", ["-C", ROOT, "rev-parse", "HEAD"]).trim(),
      };
      await work({ context, input, audit, compared, environmentPath });
      return { training_set_hash: "", examples: 0, summary: {} };
    } finally {
      await backend.close();
      await audit.close();
    }
  };

  const playedWith = async ({ context, input, audit }: { context: NativeGenerationContext; input: NativeOrderInput; audit: DigestPort }) => ({
    routed_policy_id: context.routed_policy_id, writers: WRITERS, classes: readInteractionClasses(json(ROOT, "config/differential/battle-interaction-classes.v1.json")),
    ...(context.sheet === undefined ? {} : { sheet_build: await sheetBuild(input.options.config, WRITERS, input.options.generation) }),
    audit: { digest: (observation: Parameters<DigestPort["digest"]>[0], extras: Parameters<DigestPort["digest"]>[1]) => audit.digest(observation, extras), seat: auditedSeat(context.policy_id, context.routed_policy_id) },
  });

  const shareRunner = (share: number): NativeGenerationRunner =>
    processRunner(async ({ context, input, audit, compared, environmentPath }) => {
      const { standing, backend } = input;
      const own = await ownNativeOrder(input);
      const { play: mine, ...rest } = own;
      const plan = json<GamePlan[]>(dir, "whole", "plan.json").filter(({ game }) => mine.native_games.includes(game));
      const { entities } = nativeRouting(input);
      const sample = new Set(weightedShadowSample(plan.map((entry) => ({ id: backend.id(entry), entities: entities(entry) })), standing.ledger, LEVEL_2_RULE, standing.routing.routing_format));
      const order: ShareOrder = readShareOrder({
        schema_version: 1, data_class: "synthetic", ...rest, shares: SHARES,
        play: { kind: "native", backend_commit: mine.backend_commit, admission_hash: mine.admission_hash, audit: { kind: "sampled", stride: STRIDE }, shadow_games: plan.filter((entry) => sample.has(backend.id(entry))).map(({ game }) => game) },
      });
      const target = join(dir, `share-${share}`);
      const played = await playNativeShare({
        ...input, order, share, dir: target, ...(await playedWith({ context, input, audit })), priors_dir: priorsDir(context.out, 1),
      });
      const environment = playEnvironment(json(environmentPath));
      const manifest = await nativeShareManifest({ order, share, dir: target, played, environment });
      // Held to the environment the whole generation was played in.
      await checkShare(manifest, { order, own, share, environment: playEnvironment(json(dir, "whole", "inference-env.json")), dir: target });
      shares[share] = { played, compared, dir: target, manifest };
    });

  /** Puts the two shares together: no game is played, but the caps, the audit's floor, the re-score and the shadow are the whole generation's. */
  const gatherRunner: NativeGenerationRunner = processRunner(async ({ context, input, audit }) => {
    const { attempt: _attempt, pair, code_commit, ...rest } = input;
    const ran = await playNativeGeneration({
      ...rest, ...(await playedWith({ context, input, audit })), out: context.out, now: () => 1_800_000_000, rescore: { worker: context.batch1 as NonNullable<typeof context.batch1> },
      audit: { ...(await playedWith({ context, input, audit })).audit, mode: "sampled", stride: STRIDE },
      shares: {
        shares: SHARES, pair, code_commit, environment: playEnvironment(json(dir, "whole", "inference-env.json")),
        order: (proposed) => Promise.resolve(proposed),
        collect: () => {
          const copies = shares.map(({ dir: from, manifest }, share): [number, { manifest: unknown; dir: string }] => {
            const copy = join(dir, `copy-${share}`);
            cpSync(from, copy, { recursive: true });
            return [share, { manifest, dir: copy }];
          });
          return Promise.resolve(new Map(copies));
        },
        failures: () => Promise.resolve([]),
        replay: () => Promise.reject(new Error("no game was left out")),
      },
    });
    gathered.push(ran.summary);
  });

  beforeAll(async () => {
    dir = mkdtempSync(join(tmpdir(), "areneon-share-real-"));
    const engine = loadEngine();
    const { features_hash } = createBeliefFeatures({ engine, vocabulary: goldenTeamVocabulary(), reader_sha256: readerSha256(), manifest: resolveFormat(engine, ACTIVE_FORMAT).manifest });
    const ledger = readAdmissionLines(readFileSync(ledgerPath, "utf8"), { showdown_commit: engine.commit });
    const source = join(DATASETS_DIR(ACTIVE_FORMAT), "fixtures-v1");
    const tiny = activeFormatSample(json<{ generation: Record<string, unknown>; seeds: Record<string, unknown>; model: { encoder: object } }>(SAMPLES_DIR, "v1/training-run-config/valid/tiny.json"));
    const { backend_format, backend_commit } = ledger.backend;
    const config = {
      ...tiny,
      seeds: { ...tiny.seeds, run_key: "native-share-real" },
      // As many moves as a real run's network reads: a Pokemon can show more than its own four.
      model: { ...tiny.model, encoder: { ...tiny.model.encoder, max_moves: 8, options: { opponent_sheet: { feature_set: "opponent-sheet/1", feature_set_hash: features_hash } } } },
      ...(ledger.tier === "provisional" ? { experiment_arm: true } : {}),
      team_dataset: { path: source, dataset_hash: verifiedDatasetHash(engine, source, ACTIVE_FORMAT) },
      generation: { ...tiny.generation, games: GAMES, max_turns: 100, backends: [{ kind: "battle-native", backend_format, backend_commit, admission_hash: admissionHash(ledger), routing_format: 2, tier: ledger.tier }] },
      sheet_regimes: { open_format: ACTIVE_OPEN_FORMAT, closed_share_ppm: 500_000, open_only_generations: 0, closed_sheet_source: "belief" },
    };
    const configPath = join(dir, "config.json");
    writeFileSync(configPath, JSON.stringify(config));
    const sheetConfig = join(dir, "sheet-config.json");
    writeFileSync(sheetConfig, JSON.stringify(nativeSheetConfig(engine, readTrainingRunConfig(config))));
    // The untrained pair: the checkpoints of generation 0.
    const runDir = join(dir, "run");
    const { checkpoints } = JSON.parse(
      run(python, ["-I", "-m", "areneon_ml.loop", "run", "--config", configPath, "--run-dir", runDir, "--engine-data", ENGINE_DATA, "--generations", "0", "--node", process.execPath, "--worker-python", python, "--backend-ledger", ledgerPath]).trim().split("\n").at(-1) as string,
    ) as { checkpoints: { preview: string; battle: string } };
    const { preview, battle } = checkpoints;
    const state = join(dir, "native-state.json");
    prepareStanding({ python, repoRoot: ROOT, config: configPath, engineData: ENGINE_DATA, ledger: ledgerPath, runDir, generation: 1, statePath: state, threads: THREADS, writers: WRITERS }, run);
    const { policyId, encoderVersion } = resolveIds({ python, repoRoot: ROOT, config: configPath, engineData: ENGINE_DATA, preview, battle }, run);
    const environment = {
      ARENEON_NATIVE_AUDIT: `sampled:${STRIDE}`,
      ARENEON_RINV_CACHE: "", // every service runs the row-invariance check itself, as a machine of its own does
      ARENEON_AUDIT_COMMAND: auditCommandOf(python, configPath, ENGINE_DATA),
      ARENEON_WAVE_SERVICE_COMMAND: JSON.stringify([
        "env", `PYTHONPATH=${loopPy}`, python, "-m", "areneon_ml.native_play.service", "--worker-bin", worker, "--dex", `${data}/format/${ACTIVE_FORMAT}.json`, "--open-dex", `${data}/format/${ACTIVE_OPEN_FORMAT}.json`, "--root", ROOT,
        "--engine-data", ENGINE_DATA, "--sheet-config", sheetConfig, "--device", "cpu", "--rows", String(ROWS), "--rinv-checks", "50", "--rinv-views", "4",
      ]),
    };
    for (const [name, value] of Object.entries(environment)) vi.stubEnv(name, value);
    argv = (out) => [
      "--config", configPath, "--generation", "1", "--policy-id", policyId, "--preview", preview, "--battle", battle, "--run-dir", runDir, "--engine-data", ENGINE_DATA, "--encoder-version", encoderVersion, "--worker-python", python, "--out", out,
      "--native-state", state, "--native-wave", "--native-threads", String(THREADS), "--native-workers", String(WORKERS), "--native-summary", join(dir, `${out.split("/").at(-1)}-summary.json`), "--routed-policy-id", routedPolicyIdOf(policyId),
    ];
    await play(join(dir, "whole"), nativeRunnerWith({ audit: () => listening(whole) }));
    // The second share first: it starts in the middle of the plan and in another order than the whole generation.
    for (const share of [1, 0]) {
      const out = join(dir, `out-${share}`);
      mkdirSync(out);
      await play(out, shareRunner(share));
    }
    mkdirSync(join(dir, "gathered"));
    await play(join(dir, "gathered"), gatherRunner);
  }, 2_400_000);
  afterAll(() => {
    vi.unstubAllEnvs();
    if (dir !== undefined) rmSync(dir, { recursive: true, force: true });
  });

  const summary = (): { attempts: unknown[]; native: { native_games: number; shadow_games: number; divergences: number }; tensor_audit: { checked: number; mode: string }; audit_floor: { eligible: number; sampled: number } } => json(dir, "whole-summary.json");
  const plan = (): GamePlan[] => json(dir, "whole", "plan.json");
  const wholeRows = (): PlayedEntry["row"][] => json<{ games: PlayedEntry["row"][] }>(dir, "whole", "generation.json").games;
  const nativeGames = (): number[] => wholeRows().filter(({ engine }) => engine === "native").map(({ game }) => game);

  it("plays native games of both sheet regimes, in both shares, at the first attempt", () => {
    expect(summary().attempts).toHaveLength(1);
    const native = new Set(nativeGames());
    expect(native.size).toBe(summary().native.native_games);
    for (const share of [0, 1]) {
      const mine = plan().filter(({ game }) => native.has(game) && game % SHARES === share);
      expect(new Set(mine.map(({ format_id }) => format_id))).toEqual(new Set([ACTIVE_FORMAT, ACTIVE_OPEN_FORMAT]));
    }
  });

  it("gives every game of the plan the same winner and the same record hashes", () => {
    const rows = shares.flatMap((share) => readShardFile(join(share.dir, "game-rows.jsonl")) as PlayedEntry[]).sort((a, b) => a.game - b.game);
    expect(rows.map(({ game }) => game)).toEqual(plan().map(({ game }) => game));
    const result = ({ game, seed, outcome, winner, turns }: PlayedEntry["row"]): object => ({ game, seed, outcome, winner, turns });
    expect(rows.map(({ row }) => result(row))).toEqual(wholeRows().map(result));
    expect(wholeRows().some(({ winner }) => winner === "p1" || winner === "p2")).toBe(true);
    const ours = episodesOf(join(dir, "whole", "episodes"));
    const theirs = new Map(shares.flatMap((share) => [...episodesOf(join(share.dir, "episodes"))]));
    // Every game was played to an end, so every seat has an Episode: a key that is missing on both sides is not an equal one.
    const keys = plan().flatMap(({ seed }) => [`${seed} p1`, `${seed} p2`]).sort();
    expect([...ours.keys()].sort()).toEqual(keys);
    expect([...theirs.keys()].sort()).toEqual(keys);
    for (const key of keys) expect(theirs.get(key), key).toBe(ours.get(key));
  });

  it("puts the shares together into the files of the whole generation, with its audit, re-score and shadow", () => {
    const filesOf = (name: string): string[] => (readdirSync(join(dir, name), { recursive: true, encoding: "utf8" }) as string[]).filter((path) => path.includes(".") && !path.startsWith("inference-env")).sort();
    const files = filesOf("whole");
    expect(files).toContain("stream.jsonl");
    expect(filesOf("gathered")).toEqual(files);
    for (const file of files) expect(sha(readFileSync(join(dir, "gathered", file), "utf8")), file).toBe(sha(readFileSync(join(dir, "whole", file), "utf8")));
    const [{ native, audit_floor, tensor_audit, rescore, events }] = gathered as [NativeSummary];
    const alone = json<NativeSummary>(dir, "whole-summary.json");
    expect({ native, audit_floor, events, checked: tensor_audit.checked }).toEqual({ native: alone.native, audit_floor: alone.audit_floor, events: alone.events, checked: alone.tensor_audit.checked });
    expect(rescore?.sampled).toBeGreaterThan(0);
    expect({ ...rescore, ms: 0 }).toEqual({ ...alone.rescore, ms: 0 });
  });

  it("compares the same decisions in the sampled audit, on the same tensors", () => {
    const { audit_floor: floor, tensor_audit: audit } = summary();
    expect(audit.mode).toBe("sampled");
    expect(floor.sampled).toBeGreaterThan(0);
    expect(floor.sampled).toBeLessThan(floor.eligible);
    // The whole generation is below the least number of audited decisions, so after the sample it compared every other decision too.
    expect(audit.checked).toBe(floor.eligible);
    expect(whole).toHaveLength(floor.eligible);
    const lines = (entries: readonly Compared[]): string[] => entries.map(({ decision, tensor_sha256 }) => `${decision} ${tensor_sha256}`).sort();
    expect(lines(shares.flatMap(({ compared }) => compared))).toEqual(lines(whole.slice(0, floor.sampled)));
    expect(shares.reduce((sum, { played }) => sum + played.audit.checked, 0)).toBe(floor.sampled);
    expect(shares.reduce((sum, { played }) => sum + played.audit.eligible, 0)).toBe(floor.eligible);
    // Every decision's recorded tensor, audited in its share or not.
    const recorded = shares.flatMap((share) => readFileSync(join(share.dir, "tensor-digests.jsonl"), "utf8").trim().split("\n").flatMap((line) => (JSON.parse(line) as { decisions: { tensor_sha256: string }[] }).decisions.map(({ tensor_sha256 }) => tensor_sha256)));
    expect(recorded.sort()).toEqual(whole.map(({ tensor_sha256 }) => tensor_sha256).sort());
  });

  it("replays the same shadow games, with no difference", () => {
    // The generation is smaller than the least shadow sample, so the whole generation replayed each of its native games: their number says which they were.
    const native = nativeGames();
    expect(native.length).toBeGreaterThan(0);
    expect(summary().native.shadow_games).toBe(native.length);
    expect(shares.flatMap(({ played }) => [...played.shadow.replayed, ...played.shadow.reference_limit]).sort((a, b) => a - b)).toEqual(native);
    for (const { played } of shares) expect(played.shadow.replayed.length).toBeGreaterThan(0);
    expect(shares.flatMap(({ played }) => played.shadow.differing)).toEqual([]);
    expect(summary().native.divergences).toBe(0);
    console.log(
      `shares on the real engine: ${JSON.stringify({ games: GAMES, native_games: summary().native.native_games, episodes: readdirSync(join(dir, "whole", "episodes")).length, decisions: summary().audit_floor.eligible, audited_in_the_sample: summary().audit_floor.sampled, shadow_games: summary().native.shadow_games, rows_per_call: ROWS, shares: shares.map(({ manifest }) => manifest.games.played.length) })}`,
    );
  });
});
