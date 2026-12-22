// The practice driver on the pinned engine with a tiny random pair behind the real policy worker. It needs the project's Python
// environment; without it the file is skipped, unless ARENEON_REQUIRE_PYTHON_WORKER=1 (the typescript CI job sets it).
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { activeFormatSample, pairFeatureSetup, policyId, readTrainingRunConfig } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { type Decision, decide, drawOpponents, type PreviewView } from "../src/preview-practice/decision.ts";
import { decisionStream, digest, type PracticeDesign, viewSeed } from "../src/preview-practice/design.ts";
import { type GameScore, playGame, previewChannel, shownLines } from "../src/preview-practice/games.ts";
import { answer } from "../src/preview-practice/jobs.ts";
import { type MatchupTeams, matchupTeams, sameDecision, shownGenders } from "../src/preview-practice/matchup.ts";
import { openSetup, type Setup, type SetupFiles } from "../src/preview-practice/setup.ts";
import { DATASETS, smallDesign } from "./preview-practice-support.ts";
import { engine, FORMAT } from "./support.ts";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const PYTHON = join(ROOT, ".venv/bin/python");
const SOURCES = join(ROOT, "packages/team-dataset/src/preview-practice");
const DATA = join(ROOT, "fixtures/showdown", FORMAT, "engine-data.json");

type RawConfig = Record<string, unknown> & { model: { encoder: { options?: unknown } } };
const rawConfig = (): RawConfig => activeFormatSample(JSON.parse(readFileSync(join(ROOT, "fixtures/contracts/v1/training-run-config/valid/tiny.json"), "utf8"))) as RawConfig;

/** The tiny config with the feature set this checkout computes, as its own refusal of a wrong hash states it. */
function featuresConfig(): { raw: RawConfig; hash: string } {
  const raw = rawConfig();
  const name = (hash: string): void => {
    raw.model.encoder.options = { candidate_features: { feature_set: "probe-outcome/1", feature_set_hash: hash } };
  };
  name("0".repeat(64));
  try {
    pairFeatureSetup(engine, readTrainingRunConfig(raw));
  } catch (error) {
    const hash = /computes as ([0-9a-f]{64})/.exec((error as Error).message)?.[1] ?? "";
    name(hash);
    return { raw, hash };
  }
  throw new Error("the wrong hash was not refused");
}

describe("the practice code never holds the real opponent", () => {
  const source = (file: string): string => readFileSync(join(SOURCES, file), "utf8");
  const imports = (file: string): string[] => [...source(file).matchAll(/from "(\.[^"]+)"/g)].map((m) => m[1] as string);

  it("the decision's code imports nothing that knows a matchup's teams, and its input has no field for them", () => {
    expect(imports("decision.ts").sort()).toEqual(["../opponent-teams.ts", "./choices.ts", "./design.ts", "./games.ts"]);
    expect(imports("choices.ts")).toEqual(["./design.ts"]);
    expect(source("decision.ts")).not.toMatch(/\bfoe\b|matchups|MatchupTeams|viewSeed|scoringSeed/);
    const keys: Record<keyof PreviewView, true> = { seat: true, team: true, channel: true };
    expect(Object.keys(keys)).toHaveLength(3);
  });

  it("a game process makes the decision from our player's view alone", () => {
    const jobs = source("jobs.ts");
    // One place decides for the run, and it passes our view, the matchup's stream and the design's numbers.
    expect(jobs.match(/job\.kind === "decide"/g)).toHaveLength(1);
    expect(jobs).toContain('if (job.kind === "decide") return decide(chooser, job.view, stream, design.games);');
    expect(jobs).toContain("const stream = decisionStream(design.key, job.matchup);");
    expect(jobs).toContain('{ readonly kind: "decide"; readonly matchup: number; readonly view: PreviewView }');
    // The real six are looked up for the matchup's teams only, and compared, never passed on, in the hidden-set check.
    expect(jobs.match(/matchup\.foe\b/g)).toHaveLength(1);
    expect(jobs.match(/teams\.foe\b/g)).toHaveLength(1);
    expect(jobs).toContain("JSON.stringify(other) === JSON.stringify(teams.foe)");
    const run = source("run.ts");
    expect(run).toContain('ask({ kind: "decide", matchup: m, view: teams.view })');
  });

  it("the run gives practice games the guesses and only scoring games the real six", () => {
    const run = source("run.ts");
    const part = (from: string, to: string): string => run.slice(run.indexOf(from), run.indexOf(to));
    expect(part("const practice = ", "const scoring = ")).not.toMatch(/\.foe\b/);
    expect(part("const scoring = ", "const decided = ")).toMatch(/made\.foe\b/);
    expect(run.match(/\.foe\b/g)).toHaveLength(2); // both in the scoring part
  });
});

describe.skipIf(!existsSync(PYTHON) && process.env.ARENEON_REQUIRE_PYTHON_WORKER !== "1")("the practice driver on the engine", () => {
  let dir: string;
  let files: SetupFiles;
  let design: PracticeDesign;
  let setup: Setup;
  let teams: MatchupTeams;
  let decision: Decision;

  beforeAll(async () => {
    dir = mkdtempSync(join(tmpdir(), "areneon-practice-"));
    const { raw, hash } = featuresConfig();
    writeFileSync(join(dir, "run-config.json"), JSON.stringify(raw));
    writeFileSync(join(dir, "model.json"), JSON.stringify(raw.model));
    const init = (role: string, seed: string): { checkpoint_id: string; encoder_version: string } =>
      JSON.parse(execFileSync(PYTHON, ["-I", "-m", "areneon_ml.checkpoint", "init", "--role", role, "--seed", seed, "--engine-data", DATA, "--model-config", join(dir, "model.json"), "--run-dir", dir], { encoding: "utf8" }));
    const [preview, battle] = [init("preview", "1"), init("battle", "2")];
    const pair = { preview: preview.checkpoint_id, battle: battle.checkpoint_id };
    const dataset_hash = verifiedDatasetHash(engine, join(DATASETS, "fixtures-v1"), FORMAT);
    const small = smallDesign();
    design = { ...small, showdown_commit: engine.commit, halves: small.halves.map((h) => ({ ...h, dataset_hash })), pair: { ...pair, sample_policy_id: policyId(pair, "sample", {}, hash), encoder_version: preview.encoder_version } };
    files = { run_dir: dir, datasets_dir: DATASETS, python: PYTHON };
    setup = openSetup(design, files);
    await setup.start();
    teams = (await answer(setup, { kind: "teams", matchup: 0 })) as MatchupTeams;
    decision = (await answer(setup, { kind: "decide", matchup: 0, view: teams.view })) as Decision;
  }, 300_000);
  afterAll(async () => {
    await setup.close();
    rmSync(dir, { recursive: true, force: true });
  });
  const chooser = () => setup.choosers.get("uniform") as NonNullable<ReturnType<Setup["choosers"]["get"]>>;
  const stream = () => decisionStream(design.key, 0);

  it("refuses files that are not the design's", () => {
    expect(() => openSetup({ ...design, showdown_commit: "0".repeat(40) }, files)).toThrow(/design's commit/);
    expect(() => openSetup({ ...design, format_id: "gen9other" }, files)).toThrow(/another format/);
    expect(() => openSetup({ ...design, pair: { ...design.pair, battle: "0".repeat(64) } }, files)).toThrow(/policy id/);
    expect(() => openSetup({ ...design, matchups: [{ ...design.matchups[0], own: "0".repeat(64) }] as never }, files)).toThrow(/does not hold/);
    const plain = mkdtempSync(join(tmpdir(), "areneon-practice-plain-"));
    writeFileSync(join(plain, "run-config.json"), JSON.stringify(rawConfig()));
    expect(() => openSetup(design, { ...files, run_dir: plain })).toThrow(/no candidate features/);
    rmSync(plain, { recursive: true, force: true });
  }, 120_000);

  it("fixes both teams' genders, so every battle shows the same Team Preview", async () => {
    const shown = shownLines(teams.view.channel);
    expect(shown).toHaveLength(12);
    expect(shownGenders(["|poke|p1|Gholdengo, L50|", "|poke|p2|Milotic, L50, F|", "|poke|p1|Incineroar, L50, M|", "|poke|p1|Milotic, L50, F"], "p1")).toEqual(["", "M", "F"]);
    expect(teams.view.team.map((set) => set.gender)).toEqual(shownGenders(teams.view.channel, "p1"));
    expect(teams.foe.map((set) => set.gender)).toEqual(shownGenders(teams.view.channel, "p2"));
    for (const seed of ["a", "b", "c", "d"]) {
      const channel = await previewChannel(chooser(), { p1: teams.view.team, p2: teams.foe }, "p1", viewSeed(seed, 1));
      expect(shownLines(channel)).toEqual(shown);
    }
    const second = (await answer(setup, { kind: "teams", matchup: 1 })) as MatchupTeams;
    expect(second.view.seat).toBe("p2");
    expect(second.view.channel.at(-1)).toMatch(/^\|request\|.*"id":"p2"/);
  }, 120_000);

  it("guesses opponents that show exactly what our player sees, with sets of their own", async () => {
    expect(decision.choices).toHaveLength(8);
    expect(decision.opponents).toHaveLength(2);
    for (const guess of decision.opponents) {
      expect(JSON.stringify(guess)).not.toBe(JSON.stringify(teams.foe));
      const channel = await previewChannel(chooser(), { p1: teams.view.team, p2: guess }, "p1", viewSeed("other", 9));
      expect(shownLines(channel)).toEqual(shownLines(teams.view.channel));
    }
  }, 120_000);

  it("the decision does not change with the opponent's hidden sets; a decision that peeked would", async () => {
    expect(await answer(setup, { kind: "hidden-check", matchup: 0, teams, decision })).toBe("same");
    // Negative control: a decision that really peeks. It is made by the same code, but its random stream is taken from the opponent's
    // sets, so its random choices and its guesses follow them. The check must see that.
    const other = decision.opponents[1] as Decision["opponents"][number];
    const { view } = await matchupTeams(chooser(), { own: teams.view.team, foe: other }, "p1", viewSeed(design.key, 0));
    expect(view).toEqual(teams.view);
    const peeking = (hidden: Decision["opponents"][number]): Promise<Decision> => decide(chooser(), view, Uint8Array.from(Buffer.from(digest(hidden), "hex")), design.games);
    const [peeked, elsewhere] = [await peeking(teams.foe), await peeking(other)];
    expect(peeked.choices.slice(0, 4)).toEqual(decision.choices.slice(0, 4)); // a full decision, network choices and all
    expect(sameDecision(peeked, elsewhere)).toBe(false);
    expect(await answer(setup, { kind: "hidden-check", matchup: 0, teams, decision: peeked })).toBe("changed");
    // And the check can see a change of what IS shown.
    const third = await matchupTeams(chooser(), { own: teams.view.team, foe: setup.teams.get(design.matchups[1]?.foe as string) as never }, "p1", viewSeed(design.key, 0));
    expect(sameDecision(await decide(chooser(), third.view, stream(), design.games), decision)).toBe(false);
  }, 240_000);

  it("counts refused draws, takes the next one, and gives up at the limit", async () => {
    const { source } = chooser().belief.open(read()) as Extract<ReturnType<ReturnType<typeof chooser>["belief"]["open"]>, { kind: "source" }>;
    function read(): never {
      let seen: unknown;
      drawOpponents({ ...chooser(), belief: { open: (input) => ((seen = input), { kind: "refused", code: "x" }) } }, teams.view, stream(), 1, 1);
      return seen as never;
    }
    const drawWith = (draw: typeof source.draw, limit = 6) => drawOpponents({ ...chooser(), belief: { open: () => ({ kind: "source", source: { draw } }) } }, teams.view, stream(), 2, limit);
    const odd = drawWith((s, i) => (i % 2 === 0 ? { kind: "refused", code: "illegal" } : source.draw(s, i)));
    expect(odd.opponents).toHaveLength(2);
    expect(odd.draws).toEqual({ asked: 4, refused: { illegal: 2 }, invalid: 0 });
    const twin = drawWith((s, i) => {
      const drawn = source.draw(s, i);
      if (drawn.kind !== "team") return drawn;
      const [first] = drawn.team.sets;
      return { ...drawn, team: { sets: drawn.team.sets.map(() => first as NonNullable<typeof first>) } }; // six of one species
    }, 3);
    expect(twin).toMatchObject({ opponents: [], draws: { asked: 3, invalid: 3 } });
    const none = { ...setup, choosers: new Map([["uniform", { ...chooser(), belief: { open: () => ({ kind: "refused" as const, code: "species_not_in_prior" }) } }]]) };
    expect(await answer(none, { kind: "hidden-check", matchup: 0, teams, decision })).toBe("unavailable");
    expect(drawOpponents(none.choosers.get("uniform") as never, teams.view, stream(), 2, 6)).toEqual({ opponents: [], draws: { asked: 1, refused: { species_not_in_prior: 1 }, invalid: 0 } });
  }, 120_000);

  it("plays our order and the network's own, the same on a rerun", async () => {
    const order = decision.choices[7]?.order as string;
    const game = { seat: "p1" as const, own: teams.view.team, foe: teams.foe, seed: viewSeed("game", 0), game: 0, order, shown: shownLines(teams.view.channel) };
    const first = (await answer(setup, { kind: "game", half: "uniform", game })) as GameScore;
    expect(first.own_order).toBe(order);
    expect(first.foe_order).toMatch(/^[1-6]{4}$/);
    expect(await playGame(chooser(), game)).toEqual(first);
    const own = await playGame(chooser(), { ...game, order: null });
    expect(own.foe_order).toBe(first.foe_order);
    expect([0, 1, 2]).toContain(own.score2);
    await expect(playGame(chooser(), { ...game, shown: [] })).rejects.toThrow(/another Team Preview/);
  }, 300_000);

  it("counts a request the policy cannot describe as a loss, and stops at any other failure", async () => {
    const { ForfeitSignal } = await import("@areneon/showdown-bridge");
    const game = { seat: "p1" as const, own: teams.view.team, foe: teams.foe, seed: viewSeed("game", 0), game: 0, order: "1234", shown: shownLines(teams.view.channel) };
    const failing = (detail: string) => {
      const { client } = chooser();
      const ask: typeof client.ask = () => Promise.reject(new ForfeitSignal("crash", detail));
      return { ...chooser(), client: { featureSet: client.featureSet ?? null, beginGame: () => Promise.resolve(), ask } };
    };
    // The opponent's Team Preview is the first request the worker is asked for, so the opponent loses.
    expect(await playGame(failing("no candidate features: x"), game)).toMatchObject({ score2: 2, forfeit: "foe" });
    await expect(playGame(failing("the worker is gone"), game)).rejects.toThrow(/reason of the machine/);
    expect(await playGame(chooser(), { ...game, own: [] })).toEqual({ score2: 0, own_order: "", foe_order: "", turns: 0, incident: "invalid_team" });
    await expect(previewChannel({ ...chooser(), format_id: FORMAT }, { p1: [], p2: [] }, "p1", viewSeed("x", 0))).rejects.toThrow(/no Team Preview/);
    await expect(answer(setup, { kind: "teams", matchup: 9 })).rejects.toThrow(/no such matchup/);
  }, 120_000);
});
