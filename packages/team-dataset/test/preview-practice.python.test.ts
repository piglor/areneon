// The practice driver on the pinned engine with a tiny random pair behind the real policy worker. It needs the project's Python
// environment; without it the file is skipped, unless ARENEON_REQUIRE_PYTHON_WORKER=1 (the typescript CI job sets it).
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { activeFormatSample, engineDataPath, pairFeatureSetup, type PolicyQueryInput, policyId, readTrainingExample, readTrainingRunConfig } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { readEpisode } from "../../showdown-bridge/src/episode-io.ts";
import { runLabels } from "../src/preview-labels/run.ts";
import { groupOf } from "../src/preview-practice/choices.ts";
import { type Decision, decide, drawOpponents, previewQuery, type PreviewView } from "../src/preview-practice/decision.ts";
import { decisionStream, digest, type PracticeDesign, type Seat, viewSeed } from "../src/preview-practice/design.ts";
import { foeSix, type GameScore, NO_KNOWN_TEAMS, type Pair, playGame, previewChannel, shownLines, withFoes } from "../src/preview-practice/games.ts";
import { type Answer, answer, type Ask, type Job } from "../src/preview-practice/jobs.ts";
import { type MatchupTeams, matchupTeams, sameDecision, shownGenders } from "../src/preview-practice/matchup.ts";
import { openSetup, type Setup, type SetupFiles } from "../src/preview-practice/setup.ts";
import { runPractice } from "../src/preview-practice/run.ts";
import { DATASETS, fakeAsk, smallDesign } from "./preview-practice-support.ts";
import { engine, FORMAT } from "./support.ts";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const PYTHON = join(ROOT, ".venv/bin/python");
const SOURCES = join(ROOT, "packages/team-dataset/src/preview-practice");
const DATA = engineDataPath(FORMAT);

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
    expect(jobs.match(/case "decide"/g)).toHaveLength(1);
    expect(jobs).toMatch(/case "decide":\n\s+return decide\(chooser, job\.view, stream, \(design as PracticeDesign\)\.games\);/);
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

describe.skipIf(!existsSync(PYTHON) && process.env.ARENEON_REQUIRE_PYTHON_WORKER !== "1")("a schedule in the analysis", () => {
  it("replayed on the lines of a full run gives the result of the run that played it", async () => {
    const score = ({ seed, order }: { seed: string; order: string | null }): Partial<GameScore> => ({ score2: (Number.parseInt(digest([seed, order]).slice(0, 6), 16) % 3) as 0 | 1 | 2 });
    const sizes = { rounds: 6, draw_limit: 8, scoring: 2, network_scoring: 4 };
    const schedule = [{ rounds: 2, choices: 8 }, { rounds: 1, choices: 4 }, { rounds: 3, choices: 2 }];
    const dir = mkdtempSync(join(tmpdir(), "areneon-schedule-"));
    try {
      const program = [
        "import json, sys; from pathlib import Path; sys.path[:0] = [sys.argv[1]]",
        "from scripts import preview_practice_analysis as pa",
        "read = lambda n: (json.loads(Path(sys.argv[2], n + '.json').read_text()), pa.whole_lines(Path(sys.argv[2], n + '.jsonl')))",
        "full, played = read('full'), read('played')",
        "schedule = played[0]['games']['schedule']",
        "rows = [pa.read_rows(lines) for _, lines in (full, played)]",
        "print(json.dumps([pa.gains(full[0], rows[0], 6, pa.mix, schedule), pa.gains(played[0], rows[1], 6, pa.mix), pa.gains(full[0], rows[0], 6, pa.mix), pa.analyse(*played)['games']]))",
      ].join("\n");
      let differs = 0;
      for (let k = 0; k < 6; k += 1) {
        for (const [name, games] of Object.entries({ full: sizes, played: { ...sizes, schedule } })) {
          const design = smallDesign({ key: `schedule/${k}` }, games);
          const lines = [JSON.stringify({ id: "design", design_sha256: digest(design) })];
          await runPractice({ design, ask: fakeAsk(design, { score }).ask, processes: 2, finished: [], machine: "here", line: (text) => lines.push(text), progress: () => undefined, now: () => 0 });
          writeFileSync(join(dir, `${name}.json`), JSON.stringify(design));
          writeFileSync(join(dir, `${name}.jsonl`), `${lines.join("\n")}\n`);
        }
        const [replayed, played, everything, count] = JSON.parse(execFileSync(PYTHON, ["-I", "-c", program, ROOT, dir], { encoding: "utf8" })) as [unknown, unknown, unknown, number];
        expect(replayed).toEqual(played);
        expect(count).toBe(2 * (16 + 4 + 6 + 16 + 4));
        differs += JSON.stringify(everything) === JSON.stringify(played) ? 0 : 1;
      }
      expect(differs).toBeGreaterThan(0);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe.skipIf(!existsSync(PYTHON) && process.env.ARENEON_REQUIRE_PYTHON_WORKER !== "1")("the practice driver on the engine", () => {
  let dir: string;
  let files: SetupFiles;
  let design: PracticeDesign;
  let setup: Setup;
  let teams: MatchupTeams;
  let decision: Decision;
  let other: PracticeDesign["pair"];

  beforeAll(async () => {
    dir = mkdtempSync(join(tmpdir(), "areneon-practice-"));
    const { raw, hash } = featuresConfig();
    writeFileSync(join(dir, "run-config.json"), JSON.stringify(raw));
    writeFileSync(join(dir, "model.json"), JSON.stringify(raw.model));
    const init = (role: string, seed: string): { checkpoint_id: string; encoder_version: string } =>
      JSON.parse(execFileSync(PYTHON, ["-I", "-m", "areneon_ml.checkpoint", "init", "--role", role, "--seed", seed, "--engine-data", DATA, "--model-config", join(dir, "model.json"), "--run-dir", dir], { encoding: "utf8" }));
    const [preview, battle] = [init("preview", "1"), init("battle", "2")];
    const pair = { preview: preview.checkpoint_id, battle: battle.checkpoint_id };
    const second = { preview: init("preview", "3").checkpoint_id, battle: battle.checkpoint_id };
    other = { ...second, sample_policy_id: policyId(second, "sample", {}, hash), encoder_version: preview.encoder_version };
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

  it("label games: eight different groups, the random ones in a drawn lead order, and a line without the opponent's sets", async () => {
    const labels = { ...design, choices: { network: 4, random: 4 }, kept_back_every: 2 };
    const asked = (job: Job) => answer({ ...setup, design: labels }, job);
    const made = (await asked({ kind: "choices", matchup: 0 })) as Answer<Extract<Job, { kind: "choices" }>>;
    expect(new Set(made.choices.map((c) => groupOf(c.order))).size).toBe(8);
    expect(made.choices.map((c) => groupOf(c.order))).toEqual(decision.choices.map((c) => groupOf(c.order)));
    const lines: string[] = [];
    const only = { ...labels, matchups: labels.matchups.slice(0, 1), choices: { network: 1, random: 1 } };
    let last: Promise<unknown> = Promise.resolve(); // one process answers one job at a time
    const ask = (job: Job): Promise<unknown> => (last = last.then(() => answer({ ...setup, design: only }, job)));
    await runLabels({ design: only, ask: ask as Ask, processes: 1, finished: [], line: (text) => lines.push(text), progress: () => undefined });
    const row = JSON.parse(lines[0] as string) as { view: PreviewView; scores: number[] };
    expect(row.scores).toHaveLength(2);
    // The training query is a function of the row's own view: the same whatever the opponent holds, and no set of the opponent is in it.
    const query = await previewQuery(chooser(), row.view);
    expect(await ask({ kind: "query", matchup: 0 })).toEqual(query);
    const guess = decision.opponents[1] as Decision["opponents"][number];
    const again = await matchupTeams(chooser(), { own: teams.view.team, foe: guess }, "p1", viewSeed(design.key, 0));
    expect(await previewQuery(chooser(), again.view)).toEqual(query);
    const leaking = (view: PreviewView, foe: Decision["opponents"][number]): PreviewView => ({ ...view, channel: [...view.channel, `|${foe.map((set) => set.item).join()}`] });
    expect(leaking(teams.view, teams.foe)).not.toEqual(leaking(again.view, guess)); // negative control
    // The training loaders take neither a label line nor its query.
    expect(() => readTrainingExample(JSON.parse(lines[0] as string))).toThrow();
    expect(() => readTrainingExample(query)).toThrow();
    await expect(readEpisode(JSON.parse(lines[0] as string), { known_synthetic: NO_KNOWN_TEAMS })).rejects.toThrow();
  }, 300_000);

  it("a query may show another six; only the opponent's lines change", async () => {
    const six = foeSix(third(), "p2");
    function third(): readonly string[] {
      return [1, 2, 3, 4, 5, 6].map((k) => teams.view.channel.filter((line) => line.startsWith("|poke|p1|"))[6 - k] as string);
    }
    const query = (await answer(setup, { kind: "query", matchup: 0, six })) as PolicyQueryInput;
    const real = (await answer(setup, { kind: "query", matchup: 0 })) as PolicyQueryInput;
    const log = (q: PolicyQueryInput): string[] => (q.observation as unknown as { log: string[] }).log;
    const different = log(query).filter((line, k) => line !== log(real)[k]);
    expect(different.every((line) => line.startsWith("|poke|p2|"))).toBe(true);
    expect(foeSix(log(query), "p1")).toEqual(six);
    expect(() => withFoes(teams.view.channel, "p1", ["one"])).toThrow(/1 opponents cannot replace the 6/);
  }, 120_000);

  it("a match plays two pairs; a blind one is shown the fixed six at Team Preview and the real opponent in battle", async () => {
    const six = foeSix(teams.view.channel, "p1");
    const match = { ...design, opponent_pair: { ...other, blind_to: six } };
    const open = openSetup(match, files);
    await open.start();
    const seen: { kind: string; log: string[]; policy: string }[] = [];
    const player = open.choosers.get("role-set") as NonNullable<ReturnType<Setup["choosers"]["get"]>>;
    for (const pair of [player, player.opponent as Pair]) {
      const { ask } = pair.client;
      pair.client.ask = (battle, query) => {
        const { kind, log } = query.observation as unknown as { kind: string; log: string[] };
        seen.push({ kind, log, policy: query.policy_id });
        return ask.call(pair.client, battle, query);
      };
    }
    const games = [];
    for (const exchanged of [false, true]) games.push((await answer(open, { kind: "match", matchup: 1, exchanged })) as GameScore);
    await open.close();
    expect(games.every((game) => [0, 1, 2].includes(game.score2))).toBe(true);
    const blind = seen.filter((ask) => ask.policy === other.sample_policy_id);
    const shown = (asks: typeof seen, kind: string): Set<string> => new Set(asks.filter((ask) => ask.kind === kind).map((ask) => { const own = ask.log.find((line) => line.startsWith("|request|"))?.includes('"id":"p1"') ? "p1" : "p2"; return foeSix(ask.log, own as Seat).join(); }));
    expect(shown(blind, "preview")).toEqual(new Set([six.join()]));
    expect(shown(blind, "battle").has(six.join())).toBe(false);
    expect(shown(blind, "battle").size).toBe(2); // the real opponents of its two games
    expect(shown(seen.filter((ask) => ask.policy !== other.sample_policy_id), "preview").has(six.join())).toBe(false);
  }, 300_000);
});
