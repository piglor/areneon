// A tiny native-wave training generation end to end (ADR-032, M-C MC-12) on the real engine: the launcher (`native-wave-arm.ts`, MC-10) prepares the
// standing and runs `play-generation.ts --native-state --native-wave`, which spawns the real wave host (`areneon_ml.native_play.wave_host`, MC-8 over the
// MC-5 binding) through `ARENEON_WAVE_HOST_COMMAND`, audits every recorded decision's tensor through `ARENEON_AUDIT_COMMAND` (`digest_service`, the
// launcher's default, full mode, MC-11) and shadow-replays the sampled games by native re-simulation (MC-9). A seeded untrained pair (the tiny config's generation-0
// checkpoints) plays a handful of games on the CPU, the plan's random-legal baseline games on seat code 2 among them.
//
// Needs the built native module (`ARENEON_NINJASK_*`), the built extension (`ARENEON_LOOP_PY_PATH`), a Python with areneon-ml and CPU torch
// (`ARENEON_WAVE_HOST_PYTHON`) and the full root ledger (`ARENEON_NATIVE_LEDGER`, from `native-campaign-ledger-asset.ts fetch`). The `ninjask` CI job sets
// them and requires them (ARENEON_REQUIRE_NINJASK=1); elsewhere the suite is skipped.
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { admissionHash, readAdmissionLines } from "@areneon/differential";
import { ACTIVE_FORMAT, ACTIVE_OPEN_FORMAT, computedFeatureSetup, engineDataPath, goldenTeamVocabulary, loadEngine, NATIVE_PROBE_FORMAT, nativeLedgerPath, PINNED_NINJASK_COMMIT, readArmReport, readEpisode, readTrainingExample, readTrainingRunConfig, resolveFormat } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { GOLDEN_FORMAT } from "../../showdown-bridge/src/golden.ts";
import { SAMPLES_DIR } from "../../showdown-bridge/src/samples.ts";
import { HAVE_NATIVE, REQUIRED } from "../../native-engine-bridge/test/support.ts";
import { readerSha256 } from "../../public-state/src/index.ts";
import { createBeliefFeatures } from "../src/belief-features.ts";
import { nativeFeaturesConfig } from "../src/native-features-config.ts";
import { nativeSheetConfig } from "../src/native-sheet-config.ts";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { DATASETS_DIR } from "../src/fixtures.ts";
import { datasetTeamPool } from "../src/loop-pool.ts";
import { runWaveLauncher, WaveLauncherError } from "../src/throughput/wave-launcher.ts";
import { activeFormatSample } from "@areneon/showdown-bridge";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const FORMAT = ACTIVE_FORMAT;
const python = process.env.ARENEON_WAVE_HOST_PYTHON;
const loopPy = process.env.ARENEON_LOOP_PY_PATH;
const ledgerPath = process.env.ARENEON_NATIVE_LEDGER;
const data = process.env.ARENEON_NINJASK_DATA;
const ENGINE_DATA = engineDataPath(GOLDEN_FORMAT);
const available = HAVE_NATIVE && python !== undefined && loopPy !== undefined && data !== undefined && ledgerPath !== undefined && existsSync(ledgerPath ?? "");
if (!available && REQUIRED) throw new Error("ARENEON_REQUIRE_NINJASK=1: the native module, ARENEON_WAVE_HOST_PYTHON, ARENEON_LOOP_PY_PATH and ARENEON_NATIVE_LEDGER (a fetched ledger) are needed");

const GAMES = 6;
// A host whose records the negative control corrupts on the way to the generation: every recorded tensor digest has its first hex digit changed.
const CORRUPTING_HOST = `
const { spawn } = require("node:child_process");
const { createInterface } = require("node:readline");
const child = spawn(process.argv[2], process.argv.slice(3), { stdio: ["pipe", "pipe", "inherit"] });
process.stdin.pipe(child.stdin);
createInterface({ input: child.stdout }).on("line", (line) => {
  const event = JSON.parse(line);
  if (event.kind === "record") for (const d of event.record.decisions) d.tensor_sha256 = (d.tensor_sha256[0] === "0" ? "1" : "0") + d.tensor_sha256.slice(1);
  process.stdout.write(JSON.stringify(event) + "\\n");
});
child.on("close", (code) => process.exit(code ?? 1));
`;

// The learner's own check of a stream (it raises on the first line or whole-stream rule that does not hold), then the number of examples it read.
const READ_STREAM = `
import json, sys
from areneon_contracts.training import read_stream
with open(sys.argv[1], encoding="utf-8") as stream, open(sys.argv[2], encoding="utf-8") as manifest:
    print(len(read_stream(stream.read(), json.load(manifest))))
`;

const OPEN_FORMAT = ACTIVE_OPEN_FORMAT;
// The closed format on the in-process host, and runs with `sheet_regimes` (half the games in the open-sheet format) on the inference service with a Rust worker. The encoder of some reads
// the opponent sheet (the belief's block in a closed game, the engine's sheet in an open one), and that of some the damage feature rows of `features`, which the worker builds with the run's
// own probe ledger. `probe-damage-sheet/1` needs the opponent sheet; a run without the sheet names one of the other sets.
const VARIANTS = [
  { name: "a tiny native-wave generation end to end", regimes: false, sheet: false, features: undefined },
  { name: "a tiny native-wave generation end to end with sheet_regimes", regimes: true, sheet: false, features: undefined },
  { name: "a tiny native-wave generation end to end with sheet_regimes and the opponent sheet", regimes: true, sheet: true, features: undefined },
  { name: "a tiny native-wave generation end to end with sheet_regimes, the opponent sheet and the damage feature rows", regimes: true, sheet: true, features: "probe-damage-sheet/1" },
  { name: "a tiny native-wave generation end to end with sheet_regimes and the damage feature rows, without the opponent sheet", regimes: true, sheet: false, features: "probe-damage/4" },
  { name: "a tiny native-wave generation end to end with sheet_regimes and the first damage feature rows, without the opponent sheet", regimes: true, sheet: false, features: "probe-damage/1" },
] as const;

for (const variant of VARIANTS) describe.skipIf(!available || (variant.regimes && (process.env.ARENEON_WAVE_WORKER === undefined || data === undefined || !existsSync(`${data}/format/${OPEN_FORMAT}.json`))))(variant.name, () => {
  let dir: string;
  let runDir: string;
  let configPath: string;
  let hostArgs: string[];
  let pool: ReturnType<typeof datasetTeamPool>;
  let engine: ReturnType<typeof loadEngine>;

  const run = (command: string, args: readonly string[], env: Record<string, string | undefined>): string => execFileSync(command, [...args], { env: { ...process.env, ...env }, encoding: "utf8", maxBuffer: 1 << 26 });
  const launch = (work: string, host: string[], more: Record<string, string> = {}): Promise<void> =>
    runWaveLauncher(
      [
        "--native-wave", "--native-threads", "2", ...(variant.regimes ? ["--native-workers", "1"] : []), "--arm-report", join(work, "report.json"), "--work-dir", join(work, "work"), "--config", configPath, "--run-dir", runDir,
        "--preview", preview, "--battle", battle, "--engine-data", ENGINE_DATA, "--worker-python", python as string, "--ids-python", python as string, "--backend-ledger", ledgerPath as string,
        ...(variant.regimes ? [] : ["--wave-host-command", JSON.stringify(host)]),
      ],
      { repoRoot: ROOT, env: variant.regimes ? { ...process.env, ...more, ARENEON_WAVE_SERVICE_COMMAND: JSON.stringify(host) } : process.env, run },
    );
  let preview = "";
  let battle = "";
  const json = <T>(...path: string[]): T => JSON.parse(readFileSync(join(...path), "utf8")) as T;

  beforeAll(() => {
    dir = mkdtempSync(join(tmpdir(), "areneon-wave-e2e-"));
    engine = loadEngine();
    const { features_hash } = createBeliefFeatures({ engine, vocabulary: goldenTeamVocabulary(), reader_sha256: readerSha256(), manifest: resolveFormat(engine, FORMAT).manifest });
    const ledger = readAdmissionLines(readFileSync(ledgerPath as string, "utf8"), { showdown_commit: engine.commit });
    const source = join(DATASETS_DIR(FORMAT), "fixtures-v1");
    const tiny = activeFormatSample(json<{ generation: Record<string, unknown>; seeds: Record<string, unknown>; model: { encoder: object } }>(SAMPLES_DIR, "v1/training-run-config/valid/tiny.json"));
    const backends = [{ kind: "battle-native", backend_format: ledger.backend.backend_format, backend_commit: ledger.backend.backend_commit, admission_hash: admissionHash(ledger), routing_format: 2, tier: ledger.tier }];
    const { admission_hash } = json<{ admission_hash: string }>(ROOT, nativeLedgerPath(FORMAT, "probe-report"));
    const probe = { kind: "probe-native", backend_format: NATIVE_PROBE_FORMAT, backend_commit: PINNED_NINJASK_COMMIT, admission_hash };
    const options = (feature_set_hash: string) => ({
      ...(variant.sheet ? { opponent_sheet: { feature_set: "opponent-sheet/1", feature_set_hash: features_hash } } : {}),
      ...(variant.features === undefined ? {} : { candidate_features: { feature_set: variant.features, feature_set_hash } }),
    });
    const modelOf = (feature_set_hash: string) => ({ ...tiny.model, encoder: { ...tiny.model.encoder, options: options(feature_set_hash) } });
    // What this checkout computes for the set, as a run config names it.
    const feature_set_hash = variant.features === undefined ? "" : (computedFeatureSetup(engine, readTrainingRunConfig({ ...tiny, model: modelOf("0".repeat(64)) }))?.found as string);
    const config = {
      ...tiny,
      seeds: { ...tiny.seeds, run_key: "native-wave-e2e" },
      ...(variant.sheet || variant.features !== undefined ? { model: modelOf(feature_set_hash) } : {}),
      // A provisional ledger routes entities in an experiment arm only.
      ...(ledger.tier === "provisional" ? { experiment_arm: true } : {}),
      team_dataset: { path: source, dataset_hash: verifiedDatasetHash(engine, source, FORMAT) },
      // The config's max_turns reaches the engine through the wave request, and the shadow replays under the same number. It stays 100, as the production configs do:
      // a game the engine's limit stops ends without the runner's `|tie` (docs/architecture/native-loop.md), so a limit these games reach would diverge from the shadow.
      generation: { ...tiny.generation, games: GAMES, max_turns: 100, backends: [...backends, ...(variant.features === undefined ? [] : [probe])] },
      ...(variant.regimes ? { sheet_regimes: { open_format: OPEN_FORMAT, closed_share_ppm: 500_000, open_only_generations: 0, closed_sheet_source: variant.sheet ? "belief" : "revealed-only/1" } } : {}),
    };
    configPath = join(dir, "config.json");
    writeFileSync(configPath, JSON.stringify(config));
    const sheetConfig = join(dir, "sheet-config.json");
    if (variant.sheet) writeFileSync(sheetConfig, JSON.stringify(nativeSheetConfig(engine, readTrainingRunConfig(config))));
    const featuresConfig = join(dir, "features-config.json");
    if (variant.features !== undefined) writeFileSync(featuresConfig, JSON.stringify(nativeFeaturesConfig(engine, readTrainingRunConfig(config), data as string)));
    pool = datasetTeamPool(engine, readTrainingRunConfig(config) as never);
    // The generation-0 checkpoints: the seeded untrained pair the generation plays with.
    runDir = join(dir, "run");
    const made = JSON.parse(run(python as string, ["-I", "-m", "areneon_ml.loop", "run", "--config", configPath, "--run-dir", runDir, "--engine-data", ENGINE_DATA, "--generations", "0", "--node", process.execPath, "--worker-python", python as string, "--backend-ledger", ledgerPath as string], {})) as { checkpoints: { preview: string; battle: string } };
    preview = made.checkpoints.preview;
    battle = made.checkpoints.battle;
    hostArgs = variant.regimes
      ? [
          "-m", "areneon_ml.native_play.service", "--worker-bin", process.env.ARENEON_WAVE_WORKER as string, "--dex", `${data}/format/${FORMAT}.json`, "--open-dex", `${data}/format/${OPEN_FORMAT}.json`, "--root", ROOT,
          "--run-dir", runDir, "--preview", preview, "--battle", battle, "--engine-data", ENGINE_DATA, "--device", "cpu", "--rows", "1", "--rinv-checks", "50", "--rinv-views", "4",
          ...(variant.sheet ? ["--sheet-config", sheetConfig] : []),
          ...(variant.features === undefined ? [] : ["--features-config", featuresConfig]),
        ]
      : [
      "-m", "areneon_ml.native_play.wave_host", "--dex", `${data}/format/${FORMAT}.json`, "--root", ROOT, "--run-dir", runDir, "--preview", preview, "--battle", battle,
      "--engine-data", ENGINE_DATA, "--device", "cpu", "--rows", "1", "--rinv-checks", "50", "--rinv-views", "4",
    ];
  }, 600_000);
  afterAll(() => {
    if (dir !== undefined) rmSync(dir, { recursive: true, force: true });
  });

  it("plays the generation on the real engine and commits it: Episodes read, audit clean, shadow clean, stages present", async () => {
    const work = join(dir, "good");
    mkdirSync(work);
    await launch(work, ["env", `PYTHONPATH=${loopPy}`, python as string, ...hostArgs]);

    const summary = json<{ attempts: unknown[]; committed_attempt: number; native: { native_games: number; routed_games: number; shadow_games: number; divergences: number }; tensor_audit: { mode: string; checked: number; mismatched: number }; routing: { games: number; native: number; showdown: number; details: { reason: string; detail: string; count: number }[] } | null; wave: { stages: Record<string, number>; host_stats: Record<string, number> } }>(work, "work", "native-summary.json");
    expect(summary.attempts).toHaveLength(1);
    expect(summary.tensor_audit.mode).toBe("full");
    // A wave game's decisions all go through the audit: a full audit that checked nothing voids the attempt, and a mismatch (the TS and the Rust candidate enumeration disagreeing, say) voids it too.
    expect(summary.tensor_audit.checked).toBeGreaterThan(0);
    expect(summary.tensor_audit.mismatched).toBe(0);
    expect(summary.native.native_games).toBeGreaterThan(0);
    expect(summary.native.shadow_games).toBeGreaterThan(0);
    expect(summary.native.divergences).toBe(0);
    // The summary says why each routed game went to Showdown (#1684): counts agree with the run record's, and the details add up.
    expect(summary.routing?.native).toBe(summary.native.native_games);
    expect(summary.routing?.showdown).toBe(summary.native.routed_games);
    expect(summary.routing?.details.reduce((sum, row) => sum + row.count, 0)).toBe(summary.native.routed_games);
    for (const stage of ["engine_ns", "reducer_encoder_ns", "policy_ns", "sampler_ns"]) expect(summary.wave.stages[stage], stage).toBeGreaterThan(0);
    // The blocks built in play are timed where there are any.
    if (variant.sheet) expect(summary.wave.host_stats.sheet_build_ns).toBeGreaterThan(0);
    else expect(summary.wave.host_stats.sheet_build_ns).toBe(0);

    const report = readArmReport(json(work, "report.json"));
    expect(report.stages.map((s) => s.name)).toEqual(["engine", "policy", "probes", "reducer_encoder", "sampler"]);
    expect(report.counts.games).toBe(summary.native.native_games + summary.native.routed_games);
    expect(report.counts.decisions).toBeGreaterThan(0);

    const episodes = join(work, "work", "play", "episodes");
    const names = readdirSync(episodes).filter((name) => name.endsWith(".json"));
    expect(names.length).toBeGreaterThan(0);
    for (const name of names) await readEpisode(json(episodes, name), { known_synthetic: pool.known_synthetic, engine });
    // A sheet_regimes run's native games are played in both formats, each Episode under its own format's manifest.
    if (variant.regimes) expect(new Set(names.map((name) => json<{ provenance: { manifest: { format_id: string } } }>(episodes, name).provenance.manifest.format_id))).toEqual(new Set([FORMAT, OPEN_FORMAT]));
    // Played by the native engine in each format, not only written in it: a run that routed every game of one format to Showdown would pass the line above.
    if (variant.regimes) {
      const formatOf = new Map(json<{ game: number; format_id?: string }[]>(work, "work", "play", "plan.json").map((entry) => [entry.game, entry.format_id]));
      const native = json<{ games: { game: number; engine?: string }[] }>(work, "work", "play", "generation.json").games.filter((game) => game.engine === "native").map((game) => formatOf.get(game.game));
      expect(new Set(native)).toEqual(new Set([FORMAT, OPEN_FORMAT]));
    }
  }, 1_200_000);

  it.skipIf(variant.features === undefined)("builds every native game's damage rows in the worker, and they are Showdown's: no game goes back for its rows", () => {
    const summary = json<{ unfeatured?: unknown; attempts: { canary_failed: boolean }[]; probe_rows: { games: number; episodes: number; rows: number; without_sidecar: number; differences: unknown[] }[] }>(dir, "good", "work", "native-summary.json");
    expect(summary.unfeatured).toBeUndefined();
    expect(summary.attempts.map((a) => a.canary_failed)).toEqual([false]);
    const [seen] = summary.probe_rows;
    expect(seen).toMatchObject({ without_sidecar: 0, differences: [] });
    expect(seen?.episodes).toBeGreaterThan(0);
    expect(seen?.rows).toBeGreaterThan(0);
    const lines = readFileSync(join(dir, "good", "work", "play", "stream.jsonl"), "utf8").split("\n").filter((text) => text !== "");
    const sets = lines.map((line) => readTrainingExample(JSON.parse(line)).candidate_features?.feature_set);
    expect(new Set(sets)).toEqual(new Set([variant.features]));
  });

  it("the learner's reader takes the generation's stream with its training set, every line", () => {
    const play = join(dir, "good", "work", "play");
    const read = run(python as string, ["-I", "-c", READ_STREAM, join(play, "stream.jsonl"), join(play, "training-set.json")], {});
    expect(Number(read)).toBe(readFileSync(join(play, "stream.jsonl"), "utf8").split("\n").filter((text) => text !== "").length);
    expect(Number(read)).toBeGreaterThan(0);
  });

  it.skipIf(!variant.regimes)("canary: a |showteam| line is in every open game's Episode and in no closed game's; with the opponent sheet, each example's block is of its game's regime", () => {
    const play = join(dir, "good", "work", "play");
    const seen = { open: 0, closed: 0 };
    for (const line of readFileSync(join(play, "stream.jsonl"), "utf8").split("\n").filter((text) => text !== "")) {
      const { observation, opponent_sheet } = readTrainingExample(JSON.parse(line));
      const open = observation.manifest.format_id === OPEN_FORMAT;
      seen[open ? "open" : "closed"]++;
      expect(observation.log.filter((text) => text.startsWith("|showteam|"))).toHaveLength(open ? 2 : 0);
      expect(opponent_sheet?.source.kind).toBe(variant.sheet ? (open ? "engine-sheet" : "belief") : undefined);
      const fields = (opponent_sheet?.slots ?? []).flatMap((slot) => [slot.item.source, slot.ability.source, slot.nature.source, slot.moves.source]);
      expect(fields.every((source) => (source === "sheet") === open)).toBe(true);
    }
    expect(seen.open).toBeGreaterThan(0);
    expect(seen.closed).toBeGreaterThan(0);
    // The whole channel of each closed Episode, both seats, played natively or on Showdown.
    for (const name of readdirSync(join(play, "episodes"))) {
      const text = readFileSync(join(play, "episodes", name), "utf8");
      const { provenance } = JSON.parse(text) as { provenance: { manifest: { format_id: string } } };
      expect(text.includes("|showteam|"), name).toBe(provenance.manifest.format_id === OPEN_FORMAT);
    }
  });

  it.skipIf(!variant.sheet)("is byte-identical on a rerun", async () => {
    const work = join(dir, "again");
    mkdirSync(work);
    await launch(work, ["env", `PYTHONPATH=${loopPy}`, python as string, ...hostArgs]);
    for (const name of ["stream.jsonl", "plan.json", "training-set.json", "generation.json", "league-run.json"]) expect(readFileSync(join(work, "work", "play", name), "utf8"), name).toBe(readFileSync(join(dir, "good", "work", "play", name), "utf8"));
  }, 1_200_000);

  it.skipIf(!variant.sheet)("is byte-identical when open and closed games are played at the same time: every Episode, and the stream with the damage rows", async () => {
    const work = join(dir, "together");
    mkdirSync(work);
    // The worker's options are kept on the way: without them, a setting that never reached it would pass here.
    const [worker, options] = [join(work, "worker.sh"), join(work, "options.txt")];
    writeFileSync(worker, `#!/bin/sh\necho "$*" >> '${options}'\nexec '${process.env.ARENEON_WAVE_WORKER as string}' "$@"\n`, { mode: 0o755 });
    const host = hostArgs.map((arg) => (arg === process.env.ARENEON_WAVE_WORKER ? worker : arg));
    await launch(work, ["env", `PYTHONPATH=${loopPy}`, python as string, ...host], { ARENEON_NATIVE_REGIMES: "together" });
    expect(readFileSync(options, "utf8")).toContain("--regimes together");
    const [one, other] = ["good", "together"].map((name) => join(dir, name, "work", "play")) as [string, string];
    for (const name of ["stream.jsonl", "plan.json", "training-set.json", "generation.json", "league-run.json"]) expect(readFileSync(join(other, name), "utf8"), name).toBe(readFileSync(join(one, name), "utf8"));
    const names = readdirSync(join(one, "episodes")).sort();
    expect(readdirSync(join(other, "episodes")).sort()).toEqual(names);
    expect(names.length).toBeGreaterThan(0);
    for (const name of names) expect(readFileSync(join(other, "episodes", name)).equals(readFileSync(join(one, "episodes", name))), name).toBe(true);
  }, 1_200_000);

  it.skipIf(variant.regimes)("voids the attempt when a recorded digest is corrupted: the canary fires, no report, and no native game's Episode is written", async () => {
    const work = join(dir, "bad");
    mkdirSync(work);
    const wrapper = join(work, "corrupting-host.cjs");
    writeFileSync(wrapper, CORRUPTING_HOST);
    // The run is void for the audit's reason, not for another one (an Episode that does not read, say).
    const voided = await launch(work, ["env", `PYTHONPATH=${loopPy}`, process.execPath, wrapper, python as string, ...hostArgs]).then(
      () => null,
      (error: unknown) => error,
    );
    expect(voided).toBeInstanceOf(WaveLauncherError);
    expect((voided as Error).message).not.toContain("invalid Episode");
    expect(existsSync(join(work, "report.json"))).toBe(false);
    const summaryPath = join(work, "work", "native-summary.json");
    expect(existsSync(summaryPath)).toBe(true);
    const summary = json<{ aborted?: boolean; attempts?: { canary_failed?: boolean }[] }>(summaryPath);
    expect(summary.aborted === true || summary.attempts?.[0]?.canary_failed === true).toBe(true);
    // Whatever a later attempt committed, no game of the corrupted native attempt reached the generation.
    const generation = join(work, "work", "play", "generation.json");
    if (existsSync(generation)) for (const game of json<{ games: { engine?: string }[] }>(generation).games) expect(game.engine).not.toBe("native");
  }, 1_200_000);
});
