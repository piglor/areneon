// The policy step with a real, tiny, random network behind the real worker. Needs the project's Python environment (skipped without
// it, unless ARENEON_REQUIRE_PYTHON_WORKER=1, which the typescript CI job sets).
import { execFileSync } from "node:child_process";
import { chmodSync, cpSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { ACTIVE_FORMAT, activeFormatSample, createSheetBuilder, engineDataPath, goldenTeamVocabulary, loadEngine, loadRulesSnapshot, policyActor, type PokemonSet, type PolicyQueryInput, resolveFormat, sheetRegimeOf, stampTeam, type StampedTeam, teamHash, withTurnChoice, decodeRequest } from "@areneon/showdown-bridge";
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { openFrozenPair, readPairIdentity } from "@areneon/team-dataset/frozen-pair";
import { type A2BattleRecord, openPolicyStep, type OpenedPolicyStep, PolicyStepLateError, runA2Bot, type SessionLog } from "../src/index.ts";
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

/** Marks the records of a copied run's generation 1 as private and writes its manifest anew: a stand-in for a run that learned on real teams. */
const MARK_PRIVATE = `
import json, sys
from pathlib import Path
from areneon_ml.loop import layout
path = Path(sys.argv[1]) / "generations" / "g000001"
for record in (path / "records").glob("*.json"):
    layout.write_json(record, {**json.loads(record.read_text()), "data_class": "private"})
manifest = json.loads((path / layout.MANIFEST).read_text())
layout.write_json(path / layout.MANIFEST, {**manifest, "files": layout.hash_tree(path)})
`;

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

  it("plays an older generation whose learner state the run has deleted", async () => {
    const pruned = join(dir, "pruned");
    cpSync(run, pruned, { recursive: true });
    const older = join(pruned, "generations", "g000000");
    const state = readdirSync(older).filter((name) => /^learner-\d+\.safetensors$/.test(name));
    expect(state).toHaveLength(1);
    rmSync(join(older, state[0] as string));
    const opened = await openPolicyStep({ engine, snapshot, format: ACTIVE_FORMAT, runDir: pruned, generation: 0, python: PYTHON, sampling: "sample", session_key: "00ff" });
    await opened.close();
    expect(opened.generation).toBe(0);
  }, 60_000);

  it("still decides in the turn a disguised Zoroark stands beside the Pokémon it looks like", async () => {
    const asked = recordedQuestions().filter(({ channel }) => channel.lines.some((line) => line.startsWith("|turn|")))[1] as ReturnType<typeof recordedQuestions>[number];
    const { lines } = asked.channel;
    const standing = lines.findLast((line) => line.startsWith("|switch|p2a: ")) as string;
    // The Pokémon in the other place comes in as the one that stands there already.
    const twin = standing.replace("|p2a: ", "|p2b: ");
    const channel = { ...asked.channel, lines: [...lines.slice(0, -1), twin, lines.at(-1) as string] } as typeof asked.channel;
    const opened = await openPolicyStep({ engine, snapshot, format: ACTIVE_FORMAT, runDir: run, python: PYTHON, sampling: "argmax", session_key: "00ff" });
    try {
      const { choice, candidates } = await opened.decide({ battle: "twin", ...asked, channel, budget_ms: 60_000 });
      expect(candidates.map((each) => each.choice)).toContain(choice);
      // The reader holds the second one for the rest of the battle, so a later turn needs an answer as well.
      const later = { ...channel, lines: [...channel.lines, "|turn|9", lines.at(-1) as string] } as typeof channel;
      const next = await opened.decide({ battle: "twin", ...asked, channel: later, budget_ms: 60_000 });
      expect(next.candidates.map((each) => each.choice)).toContain(next.choice);
    } finally {
      await opened.close();
    }
  }, 120_000);

  describe("and a run marked private", () => {
    let root: string;
    let marked: string;
    beforeAll(() => {
      root = join(dir, "private-data");
      marked = join(root, "run");
      mkdirSync(root, { mode: 0o700 });
      cpSync(run, marked, { recursive: true });
      chmodSync(marked, 0o700);
      execFileSync(PYTHON, ["-I", "-c", MARK_PRIVATE, marked]);
    });
    afterEach(() => vi.unstubAllEnvs());

    const open = (runDir: string, private_root?: string) =>
      openPolicyStep({ engine, snapshot, format: ACTIVE_FORMAT, runDir, python: PYTHON, sampling: "sample", session_key: "00ff", ...(private_root === undefined ? {} : { private_root }) });
    /** The stand-in holds no team of anyone, so the rule against an agent's session is lifted for it. */
    const asOwner = () => {
      vi.stubEnv("CLAUDECODE", "");
      vi.stubEnv("AI_AGENT", "");
    };

    it("is refused without the option, in the words it always had", async () => {
      asOwner();
      await expect(open(marked)).rejects.toThrow("the network of generation 1 cannot be used: pair-identity: a progress evaluation runs on synthetic, public-lineage runs only");
    });

    it("plays with the option what the same network plays unmarked", async () => {
      asOwner();
      const opened = await open(marked, root);
      try {
        const [first] = recordedQuestions();
        const question = { battle: "private", ...(first as NonNullable<typeof first>), budget_ms: 60_000 };
        const fresh = await open(run);
        try {
          expect(opened.policy_id).toBe(fresh.policy_id);
          expect(await opened.decide(question)).toEqual(await fresh.decide(question));
        } finally {
          await fresh.close();
        }
        // A failed decision goes to the log: without a hash.
        const failed = opened.decide({ ...question, battle: "failing", team: question.team.map((set) => ({ ...set, item: "ab".repeat(32) })) });
        await expect(failed).rejects.toThrow("(hash)");
        await expect(failed).rejects.not.toThrow(/[0-9a-f]{12}/);
        // Out of time stays out of time.
        await expect(opened.decide({ ...question, battle: "late", budget_ms: 0 })).rejects.toBeInstanceOf(PolicyStepLateError);
      } finally {
        await opened.close();
      }
    }, 120_000);

    it("is refused in an agent's session, option or not", async () => {
      asOwner();
      vi.stubEnv("CLAUDECODE", "1");
      await expect(open(marked, root)).rejects.toThrow("an agent session");
    });

    it("is refused outside the folder, through a link and when others can open it", async () => {
      asOwner();
      const words = "a private run is loaded only from a folder below private-data/";
      const elsewhere = join(dir, "other", "private-data");
      mkdirSync(elsewhere, { recursive: true, mode: 0o700 });
      const link = join(root, "link");
      symlinkSync(marked, link);
      // The folder itself is no run below it, and a run beside it does not count, though the path has a private-data part.
      for (const [from, below] of [[run, root], [marked, elsewhere], [link, root], [root, root], [join(root, "none"), root], [marked, join(dir, "missing")]] as const)
        await expect(open(from, below), from).rejects.toThrow(words);
      chmodSync(marked, 0o750);
      try {
        await expect(open(marked, root)).rejects.toThrow(words);
      } finally {
        chmodSync(marked, 0o700);
      }
    });

    it("names no hash when the run cannot be read", async () => {
      asOwner();
      const path = join(marked, "run-config.json");
      const whole = readFileSync(path, "utf8");
      const hash = "c0ffee".repeat(10) + "abcd";
      writeFileSync(path, JSON.stringify({ ...(JSON.parse(whole) as object), private_pool: { snapshot_hash: hash, wrong: hash } }));
      try {
        writeFileSync(`${path}.whole`, readFileSync(path));
        writeFileSync(path, `{"snapshot_hash": ${hash}`);
        await expect(open(marked, root)).rejects.toThrow(/^the run's run-config.json cannot be read$/);
        renameSync(`${path}.whole`, path);
        const error = await open(marked, root).then(() => undefined, (e: Error) => e);
        expect(error?.message).toMatch(/^the network of generation 1 cannot be used: /);
        expect(error?.message).not.toMatch(/[0-9a-f]{12}/);
        expect(error?.cause).toBeUndefined();
      } finally {
        writeFileSync(path, whole);
      }
    });
  });
});
