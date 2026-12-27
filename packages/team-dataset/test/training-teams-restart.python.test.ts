// A run on real teams that loses its machine. A real tiny run on CPU (the Python driver, Node and the policy worker) plays with the training teams
// file and no snapshot. Its driver's process group is killed in generation 2 and everything the machine had is deleted. The next machine gets what a
// store without games keeps (`splitGames`), the list of what is missing and the same file, and must end byte for byte where an uninterrupted run
// ends. Generated teams stand in for the real ones. How such a run is stored, encrypted, is not part of this: the public archive refuses it.
// It needs the project's Python environment; without it the file is skipped, unless ARENEON_REQUIRE_PYTHON_WORKER=1.
import { execFileSync, spawn, spawnSync } from "node:child_process";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { ACTIVE_FORMAT, engineDataPath, generationName, importPaste, type PokemonSet, readTrainingRunConfig } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { buildPublicTeams, readIntake, writePublicTeams } from "../src/public-teams-build.ts";
import { readPublicTeams } from "../src/public-teams.ts";
import { sha256Of } from "../src/run-archive.ts";
import { leftOutFile, splitGames } from "../src/run-archive-without-games.ts";
import { trainingTeamsPath } from "../src/training-teams-file.ts";
import { configFor, configText, SOURCE } from "./run-inputs-support.ts";
import { engine, FORMAT } from "./support.ts";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const PYTHON = join(ROOT, ".venv/bin/python");
const env = { ...(process.env.SHOWDOWN_DIR ? { SHOWDOWN_DIR: process.env.SHOWDOWN_DIR } : {}) };
const today = new Date().toISOString().slice(0, 10);

/** Generated teams with another nature on the first set: whole, legal and not in the dataset. */
const teams = readFileSync(join(SOURCE, "teams-dev.jsonl"), "utf8").trim().split("\n").slice(0, 12).map((line) => {
  const team = importPaste(engine, (JSON.parse(line) as { paste: string }).paste);
  const first = team[0] as PokemonSet;
  first.nature = ["Bold", "Timid"].find((nature) => nature !== first.nature) as string;
  return team;
});

describe.skipIf(!existsSync(PYTHON) && process.env.ARENEON_REQUIRE_PYTHON_WORKER !== "1")("a run on real teams that loses its machine", () => {
  const root = mkdtempSync(join(tmpdir(), "real-teams-machine-"));
  afterAll(() => rmSync(root, { recursive: true, force: true }));
  /** The path is in the run config, so every machine uses the same one. */
  const machine = join(root, "private-data");
  const snapshots = join(machine, "public");
  /** What stays at home: the snapshot and the file made from it. */
  const home = join(root, "home");
  const run = join(machine, "run");
  const config = join(root, "config.json");
  const generation = (n: number, ...path: string[]): string => join(run, "generations", generationName(n), ...path);
  const args = (generations: number): string[] => [
    "-I", "-m", "areneon_ml.loop", "run", "--config", config, "--run-dir", run, "--engine-data", engineDataPath(ACTIVE_FORMAT),
    "--generations", String(generations), "--node", process.execPath, "--worker-python", PYTHON,
  ];
  const play = (generations: number): { learner_state_hash: string; resumed_from: number | null; played: number[] } =>
    JSON.parse(execFileSync(PYTHON, args(generations), { encoding: "utf8", env, stdio: ["ignore", "pipe", "pipe"] })) as never;
  const filesOf = (dir: string): string[] =>
    readdirSync(dir, { recursive: true, withFileTypes: true }).filter((entry) => entry.isFile()).map((entry) => join(entry.parentPath, entry.name).slice(dir.length + 1)).sort();
  /** Every file by hash; the metrics are wall-clock times. */
  const tree = (): Record<string, string> =>
    Object.fromEntries(filesOf(run).filter((path) => !path.startsWith("metrics/") && path !== ".lock").map((path) => [path, sha256Of(readFileSync(join(run, path)))]));
  const newMachine = (): void => {
    rmSync(machine, { recursive: true, force: true });
    mkdirSync(snapshots, { recursive: true, mode: 0o700 });
  };
  const giveFile = (): void => {
    mkdirSync(dirname(file), { mode: 0o700 });
    cpSync(join(home, "public/training-teams", basename(file)), file);
  };

  let snapshot_hash: string;
  let file: string;
  let uninterrupted: Record<string, string>;
  let learnerState: string;

  beforeAll(() => {
    const built = buildPublicTeams({
      engine,
      intake: readIntake(
        {
          format: "public-teams-intake/1", data_class: "private", format_id: FORMAT, split: { shared_species: 5, holdout_ppm: 250_000, seed: "restart/split" }, completion: { seed: "restart/spreads", min_points: 1, usage_table_hash: null },
          sources: [{ source_id: "league", url: "https://example.invalid/teams", retrieved_on: today, delete_after: "9999-12-31", content_sha256: "a".repeat(64), terms: null, grant_ref: "a decision" }],
          teams: teams.map((team, i) => ({
            source_id: "league", item_id: `t${i}`, result: null,
            sets: team.map((set) => ({ species: set.species, item: set.item === "" ? null : set.item, ability: set.ability, nature: set.nature, gender: set.gender === "" ? null : set.gender, moves: [...set.moves], stat_points: { ...set.evs } })),
          })),
        },
        today,
      ),
    });
    snapshot_hash = built.snapshot_hash;
    newMachine();
    writePublicTeams(snapshots, built);
    const raw = configFor(SOURCE, (c) => (c.public_teams = { path: snapshots, snapshot_hash, share_permille: 700 }));
    writeFileSync(config, configText(raw));
    // At home, where the snapshot is: the file, then a first generation from the snapshot itself.
    execFileSync(process.execPath, [join(ROOT, "packages/team-dataset/scripts/training-teams.ts"), "--config", config], { env: { ...process.env, ...env }, stdio: "pipe" });
    file = trainingTeamsPath(snapshots, readTrainingRunConfig(raw));
    cpSync(snapshots, join(home, "public"), { recursive: true });
    rmSync(dirname(file), { recursive: true });
    play(1);
    const atHome = ["stream.jsonl", "plan.json", "training-set.json"].map((name) => sha256Of(readFileSync(generation(1, name))));
    expect(existsSync(generation(1, "training-teams.json"))).toBe(false);

    // On the machine: the file, no snapshot, and the same games.
    newMachine();
    giveFile();
    expect(existsSync(join(snapshots, snapshot_hash))).toBe(false);
    learnerState = play(2).learner_state_hash;
    expect(["stream.jsonl", "plan.json", "training-set.json"].map((name) => sha256Of(readFileSync(generation(1, name))))).toEqual(atHome);
    uninterrupted = tree();
  }, 300_000);

  it("goes on elsewhere to the same bytes from what is stored without games, and only with the same file", async () => {
    // The first machine again, killed in generation 2.
    newMachine();
    giveFile();
    play(1);
    const child = spawn(PYTHON, args(2), { env, detached: true, stdio: "ignore" });
    const ended = new Promise<void>((resolve) => child.once("close", () => resolve()));
    for (const deadline = Date.now() + 240_000; !existsSync(join(run, "generations", `.${generationName(2)}.partial`)); ) {
      if (child.exitCode !== null || Date.now() > deadline) throw new Error("the driver ended or stalled before the kill point");
      await new Promise((resolve) => setTimeout(resolve, 2));
    }
    process.kill(-(child.pid as number), "SIGKILL");
    await ended;
    expect(existsSync(generation(2))).toBe(false);

    // What a store without games holds, and what it says is missing.
    const store = join(root, "store");
    const missing = [0, 1].map((n) => {
      const { stored, games } = splitGames(filesOf(generation(n)));
      for (const name of stored) cpSync(generation(n, name), join(store, "generations", generationName(n), name));
      return [String(n), { files: Object.fromEntries(games.map((name) => [name, sha256Of(readFileSync(generation(n, name)))])), refused_games: { refused_choice: 0, wrong_list: 0 } }] as const;
    });
    for (const name of filesOf(run).filter((path) => !path.startsWith("generations/") && path !== ".lock")) cpSync(join(run, name), join(store, name));
    const gone = missing.flatMap(([n, { files }]) => Object.keys(files).map((name) => `generations/${generationName(Number(n))}/${name}`));
    expect(gone).toContain("generations/g000001/stream.jsonl");

    // No real team in it. The control: the games that stay behind do hold them.
    const real = readPublicTeams({ engine, format_id: FORMAT, root: join(home, "public"), snapshot_hash, today }).teams;
    const said = (paths: string[]): string => paths.filter((path) => /\.jsonl?$/.test(path)).map((path) => readFileSync(path, "utf8")).join("\n");
    const kept = said(filesOf(store).map((path) => join(store, path)));
    const games = said(gone.map((path) => join(run, path)));
    const words = [...new Set(real.flatMap(({ sets }) => sets.flatMap((set) => [set.species, set.item, set.ability, ...set.moves])))].filter((word) => word !== "");
    expect(words.filter((word) => kept.includes(`"${word}"`))).toEqual([]);
    expect(real.filter(({ hash }) => kept.includes(hash))).toEqual([]);
    expect(words.some((word) => games.includes(word))).toBe(true);

    // The next machine.
    newMachine();
    cpSync(store, run, { recursive: true });
    writeFileSync(leftOutFile(run), `${JSON.stringify({ format: "run-left-out/1", generations: Object.fromEntries(missing) })}\n`);
    const refused = (): string => {
      const { status, stderr } = spawnSync(PYTHON, args(2), { encoding: "utf8", env });
      expect(status).not.toBe(0);
      expect(existsSync(generation(2))).toBe(false);
      return stderr;
    };
    expect(refused()).toContain("the training teams file this run has played with is not there");
    giveFile();
    const text = readFileSync(file, "utf8");
    writeFileSync(file, `${text}\n`);
    expect(refused()).toContain("the training teams file is not the one this run has played with");
    writeFileSync(file, text);
    expect(play(2)).toMatchObject({ resumed_from: 1, played: [2], learner_state_hash: learnerState });
    expect(tree()).toEqual(Object.fromEntries(Object.entries(uninterrupted).filter(([path]) => !gone.includes(path))));
  }, 300_000);
});
