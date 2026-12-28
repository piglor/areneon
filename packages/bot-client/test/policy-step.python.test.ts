// The policy step with a real, tiny, random network behind the real worker. Needs the project's Python environment (skipped without
// it, unless ARENEON_REQUIRE_PYTHON_WORKER=1, which the typescript CI job sets).
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { ACTIVE_FORMAT, activeFormatSample, createSheetBuilder, engineDataPath, goldenTeamVocabulary, loadEngine, loadRulesSnapshot, policyActor, type PokemonSet, type PolicyQueryInput, resolveFormat, sheetRegimeOf, stampTeam, type StampedTeam, teamHash, withTurnChoice, decodeRequest } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { openFrozenPair, readPairIdentity } from "@areneon/team-dataset/frozen-pair";
import { type A2BattleRecord, openPolicyStep, type OpenedPolicyStep, runA2Bot, type SessionLog } from "../src/index.ts";
import { playedTeam } from "../src/a2-episode.ts";
import { DATASETS_DIR } from "../../team-dataset/src/fixtures.ts";
import { verifiedDatasetHash } from "../../team-dataset/src/dataset-hash.ts";
import { createBeliefFeatures } from "../../team-dataset/src/belief-features.ts";
import { readerSha256 } from "@areneon/public-state";
import { fixtureTeam, startLocalServer } from "./local-battle.ts";
import { recordedQuestions } from "./support/recorded-questions.ts";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const PYTHON = join(ROOT, ".venv/bin/python");
const engine = loadEngine();
const snapshot = loadRulesSnapshot(engine.commit);

/** The team with a Florges of another colour in front: a forme the engine data has no row of its own for. */
const withFlorgesBlue = (team: PokemonSet[]): PokemonSet[] =>
  team.map((set, i) => (i === 0 ? { ...set, name: "", species: "Florges-Blue", gender: "F", ability: "Flower Veil", moves: ["Moonblast", "Psychic", "Protect"] } : set));

describe.skipIf(!existsSync(PYTHON) && process.env.ARENEON_REQUIRE_PYTHON_WORKER !== "1")("the policy step with a tiny network", () => {
  let dir: string;
  let run: string;
  let step: OpenedPolicyStep;

  beforeAll(async () => {
    dir = mkdtempSync(join(tmpdir(), "areneon-policy-step-"));
    run = join(dir, "run");
    const tiny = activeFormatSample(JSON.parse(readFileSync(join(ROOT, "fixtures/contracts/v1/training-run-config/valid/tiny.json"), "utf8")) as { model: { encoder: Record<string, unknown> } });
    const source = join(DATASETS_DIR(ACTIVE_FORMAT), "fixtures-v1");
    const sheet = createBeliefFeatures({ engine, vocabulary: goldenTeamVocabulary(), reader_sha256: readerSha256(), manifest: resolveFormat(engine, ACTIVE_FORMAT).manifest }).features_hash;
    const config = {
      ...tiny,
      team_dataset: { path: source, dataset_hash: verifiedDatasetHash(engine, source, ACTIVE_FORMAT) },
      model: { ...tiny.model, encoder: { ...tiny.model.encoder, options: { opponent_sheet: { feature_set: "opponent-sheet/1", feature_set_hash: sheet } } } },
    };
    writeFileSync(join(dir, "config.json"), JSON.stringify(config));
    const env = process.env.SHOWDOWN_DIR === undefined ? {} : { SHOWDOWN_DIR: process.env.SHOWDOWN_DIR };
    execFileSync(PYTHON, ["-I", "-m", "areneon_ml.loop", "run", "--config", join(dir, "config.json"), "--run-dir", run, "--engine-data", engineDataPath(ACTIVE_FORMAT), "--generations", "1", "--node", process.execPath, "--worker-python", PYTHON], { encoding: "utf8", env, cwd: ROOT });
    step = await openPolicyStep({ engine, snapshot, format: ACTIVE_FORMAT, runDir: run, python: PYTHON, sampling: "sample", session_key: "00ff" });
  }, 600_000);
  afterAll(async () => {
    await step?.close();
    rmSync(dir, { recursive: true, force: true });
  });

  it("gives the network the query a training game's seat gives it, and plays what that seat would play", async () => {
    const pair = readPairIdentity(run, 1, null, PYTHON, engineDataPath(ACTIVE_FORMAT));
    expect(step.generation).toBe(1);
    expect(step.policy_id).toBe(pair.policy_id);
    const { client, sheet, features } = await openFrozenPair({ engine, runDir: run, pair, python: PYTHON });
    try {
      const questions = recordedQuestions();
      const first = questions[0] as (typeof questions)[number];
      const manifest = resolveFormat(engine, ACTIVE_FORMAT, snapshot).manifest;
      const asked: PolicyQueryInput[] = [];
      const seat = policyActor({
        client, battle: "reference", player: "p1", manifest, channel_class: "synthetic", seed: "00ff", game: 1, policy_id: pair.policy_id, sampling: "sample", engine,
        team: playedTeam(stampTeam(structuredClone(first.team) as StampedTeam["team"], new Set([teamHash(first.team)])), first.channel.lines),
        ...(features === undefined ? {} : { features: { configs: features } }),
        ...(sheet === undefined ? {} : { sheet: { builder: createSheetBuilder(sheet, sheetRegimeOf(manifest.showdown_commit, manifest.format_id)) } }),
        on_answer: (query) => void asked.push(query),
      });
      expect(questions.length).toBeGreaterThan(3);
      for (const [i, q] of questions.entries()) {
        const { lines } = q.channel;
        const request = withTurnChoice(decodeRequest((lines.at(-1) as string).slice("|request|".length)), lines, undefined);
        const reference = await seat({ ...request, request_seq: lines.filter((l) => l.startsWith("|request|")).length }, { player: "p1", channel: lines });
        const result = await step.decide({ battle: "same", ...q, budget_ms: 60_000 });
        expect(result.choice).toBe(reference);
        expect(result.identity).toEqual(asked[i]?.identity);
        expect(result.candidates.map(({ choice, pending }) => ({ choice, pending }))).toEqual(asked[i]?.candidates);
        expect(asked[i]?.opponent_sheet).toBeDefined();
        const total = result.candidates.reduce((sum, c) => sum + c.share_ppm, 0);
        expect(Math.abs(total - 1_000_000)).toBeLessThanOrEqual(result.candidates.length);
      }
    } finally {
      await client.close();
    }
  }, 180_000);

  it("takes the likeliest candidate under an id of its own", async () => {
    const likeliest = await openPolicyStep({ engine, snapshot, format: ACTIVE_FORMAT, runDir: run, generation: 1, python: PYTHON, sampling: "argmax", session_key: "00ff" });
    try {
      expect(likeliest.policy_id).toMatch(/^policy:[0-9a-f]{64}$/);
      expect(likeliest.policy_id).not.toBe(step.policy_id);
      const [first] = recordedQuestions();
      const result = await likeliest.decide({ battle: "argmax", ...(first as NonNullable<typeof first>), budget_ms: 60_000 });
      const best = Math.max(...result.candidates.map((c) => c.share_ppm));
      expect(result.candidates.find((c) => c.choice === result.choice)?.share_ppm).toBe(best);
    } finally {
      await likeliest.close();
    }
  }, 120_000);

  it("plays a whole battle on the local server with a Florges-Blue on each side, every choice its own and none too late", async () => {
    const local = await startLocalServer();
    const logs: SessionLog[] = [];
    try {
      const suffix = local.server.session.bot_name_suffix;
      const [bot, rival] = [`Areneon-bot-${suffix}`, `Areneon-ch-${suffix}`];
      const team = withFlorgesBlue(fixtureTeam("legal-synthetic.txt"));
      const base = { engine, snapshot, url: local.ws, format: ACTIVE_FORMAT, battles: 1, mode: "harness" as const };
      const mine = runA2Bot({
        ...base, name: bot, challenger: rival, team: structuredClone(team), onLog: (entry) => logs.push(entry),
        policy: { policy_id: step.policy_id, decide: ({ room, channel, own_choices, budget_ms }) => step.decide({ battle: room, channel, own_choices, team, budget_ms }) },
      });
      await new Promise((done) => setTimeout(done, 500));
      const theirs = runA2Bot({ ...base, name: rival, challenger: bot, team: withFlorgesBlue(fixtureTeam("legal-opponent.txt")), challenge: bot });
      const [{ battles }] = await Promise.all([mine, theirs]);
      const record = battles[0] as A2BattleRecord;
      expect(["win", "loss", "tie"]).toContain(record.result);
      expect(record.channels[0]?.lines.filter((line) => /^\|poke\|p[12]\|Florges-Blue/.test(line))).toHaveLength(2);
      expect(record.server_auto_chooses).toEqual([]);
      expect(logs.filter((l) => l.event === "policy_fallback")).toEqual([]);
      expect(record.decisions.length).toBeGreaterThan(1);
      expect(record.decisions.map((d) => d.policy?.outcome)).toEqual(record.decisions.map(() => "answered"));
    } finally {
      await local.stop();
    }
  }, 240_000);
});
