import { chmodSync, cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, relative } from "node:path";
import { fileURLToPath } from "node:url";
import { admissionHash, admissionLines } from "@areneon/differential";
import { gameEntities, newStanding } from "@areneon/native-engine-bridge";
import {
  actorRule,
  planGeneration,
  poolShape,
  privateCount,
  GenerationError,
  playGeneration,
  type PokemonSet,
  type PolicyClient,
  readFormTable,
  readTrainingRunConfig,
  stampTeam,
  importPaste,
  jcs,
  resolveFormat,
  teamHash,
  type TeamRecord,
  type TrainingRunConfig,
  OwnerSessionError,
  showdownBattleBackend,
  validateTeam,
} from "@areneon/showdown-bridge";
import type { BattleBackend } from "@areneon/differential/battle";
import { afterAll, beforeEach, describe, expect, it, vi } from "vitest";
import { BACKEND, ledgerOf } from "../../native-engine-bridge/test/shadow-support.ts";
import { MANIFEST_FILE, readDataset, takeJudgedTeam, teamsFile } from "../src/dataset-reader.ts";
import { writeDataset } from "../src/dataset-io.ts";
import { DATASETS_DIR, loadFixtureInputs, readFixtureRun, recordedPilot } from "../src/fixtures.ts";
import { generate } from "../src/generate.ts";
import { KnownHashes, referencePoolHash } from "../src/dedupe.ts";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import * as reader from "../src/dataset-reader.ts";
import { datasetPoolDetail, datasetPoolSource, datasetTeamPool, readPoolDetail, withPublicTeams } from "../src/loop-pool.ts";
import { publicTrainingTeams, trainingTeamsMain, type TrainingTeamsPorts } from "../src/training-teams-command.ts";
import { joinTrainingTeams, poolKey, TrainingTeamsError, trainingTeamsPath, trainingTeamsText } from "../src/training-teams-file.ts";
import { buildPublicTeams, readIntake, writePublicTeams } from "../src/public-teams-build.ts";
import { compareBattlesOf, compareEngines, comparisonPlan, type ComparisonTask } from "../src/engine-comparison.ts";
import { comparisonMain, type ComparisonPorts } from "../src/engine-comparison-command.ts";
import { mixedPoolCheck } from "../src/mixed-pool-check.ts";
import { mixedPoolCommand } from "../src/mixed-pool-command.ts";
import { publicPool, readPublicTeams } from "../src/public-teams.ts";
import { engine, FORMAT } from "./support.ts";
import { activeFormatSample, PINNED_NINJASK_COMMIT } from "@areneon/showdown-bridge";

const ROOT = fileURLToPath(new URL("../../..", import.meta.url));
const SOURCE = join(DATASETS_DIR(FORMAT), "fixtures-v1");
const inputs = loadFixtureInputs(engine, FORMAT);
const scratch = mkdtempSync(join(tmpdir(), "loop-pool-"));
afterAll(() => rmSync(scratch, { recursive: true, force: true }));

const tiny = activeFormatSample(JSON.parse(readFileSync(join(ROOT, "fixtures/contracts/v1/training-run-config/valid/tiny.json"), "utf8"))) as Record<string, unknown>;
const format = resolveFormat(engine, FORMAT);
/** The hash of the team a battle starts with: the paste's sets as the validator normalises them. */
const playedHash = (paste: string): string => {
  const team = importPaste(engine, paste);
  validateTeam(engine, format, team);
  return teamHash(team);
};
const pastes = (file: string): string[] => readFileSync(file, "utf8").split("\n").filter((l) => l !== "").map((l) => JSON.parse(l).paste as string);
const pinned = (dir: string): string => verifiedDatasetHash(engine, dir, FORMAT);
const configFor = (dir: string, change: (c: Record<string, unknown>) => void = () => undefined): TrainingRunConfig => {
  const raw = structuredClone(tiny);
  (raw.generation as Record<string, unknown>).excluded_abilities = [];
  raw.team_dataset = { path: dir, dataset_hash: pinned(dir) };
  change(raw);
  return readTrainingRunConfig(raw);
};

/** The dataset directory `generate` writes (records.<split>.jsonl for dev, validation and training), made from the committed fixture run. */
const made = new Map<string, string>();
function generatedDataset(name = "generated", keys?: { generation_key: string; assignment_key: string }): string {
  const known = made.get(name);
  if (known !== undefined) return known;
  const dir = join(scratch, name);
  made.set(name, dir);
  mkdirSync(dir);
  const run = { ...readFixtureRun(SOURCE), ...keys };
  const result = generate({
    engine, format: inputs.format, table: inputs.table, vocabulary: inputs.vocabulary, labelSet: inputs.labelSet, config: inputs.config,
    generationKey: run.generation_key, assignmentKey: run.assignment_key, datasetId: run.dataset_id, planId: run.dataset_id, sizes: run.sizes,
    generatorCommit: run.generator_commit, reference: { hash: referencePoolHash([]), known: new KnownHashes([]) }, pilot: recordedPilot(inputs, SOURCE), logDir: dir,
  });
  writeDataset(dir, result);
  return dir;
}

describe("the committed fixtures as a team pool", () => {
  const config = configFor(SOURCE);
  const pool = datasetTeamPool(engine, config);
  const dev = pastes(join(SOURCE, teamsFile("dev"))).map(playedHash);
  const validation = pastes(join(SOURCE, teamsFile("validation"))).map(playedHash);

  it("holds the dev teams only, sorted by team hash, each proven synthetic", () => {
    expect(pool.hashes).toEqual([...new Set(dev)].sort());
    expect(pool.teams.map(teamHash)).toEqual([...pool.hashes]);
    for (const hash of pool.hashes) expect(pool.known_synthetic.has(hash)).toBe(true);
  });

  it("proves nothing else synthetic: not a validation team, not a team outside the dataset", () => {
    for (const hash of validation) expect(pool.known_synthetic.has(hash)).toBe(false);
    expect(pool.known_synthetic.size).toBe(pool.hashes.length);
    // A team outside the pool (here a validation team, as a stand-in for any other) is stamped private, not synthetic.
    const paste = JSON.parse(readFileSync(join(SOURCE, teamsFile("validation")), "utf8").split("\n")[0] as string).paste as string;
    expect(stampTeam(importPaste(engine, paste) as never, pool.known_synthetic).data_class).toBe("private");
    expect(stampTeam(pool.teams[0] as never, pool.known_synthetic).data_class).toBe("synthetic");
  });

  it("has the pinned validator judge each record once: the pool reuses the reader's normalised team, to the same pool", () => {
    const judge = vi.spyOn(Object.getPrototypeOf(engine.sim.TeamValidator.get(FORMAT)) as { validateTeam: (team: unknown) => unknown }, "validateTeam");
    try {
      const again = datasetTeamPool(engine, config);
      const records = [dev.length, validation.length].reduce((a, b) => a + b, 0);
      expect(judge.mock.calls.length).toBe(records);
      expect(again.hashes).toEqual(pool.hashes);
      expect(again.teams).toEqual(pool.teams);
    } finally {
      judge.mockRestore();
    }
  });

  it("still refuses a record the validator refuses, through the kept validator", () => {
    const proto = Object.getPrototypeOf(engine.sim.TeamValidator.get(FORMAT)) as { validateTeam: (team: unknown) => unknown };
    const real = proto.validateTeam;
    let calls = 0;
    const judge = vi.spyOn(proto, "validateTeam").mockImplementation(function (this: unknown, team: unknown) {
      calls++;
      return calls === 3 ? ["the pinned validator says no"] : real.call(this, team);
    });
    try {
      expect(() => readDataset(SOURCE, inputs)).toThrow(/the pinned validator refuses the team: the pinned validator says no/);
      expect(calls).toBe(3);
    } finally {
      judge.mockRestore();
    }
    expect(() => readDataset(SOURCE, inputs)).not.toThrow();
  });

  it("hands a judged team over once, and only under the format it was judged for", () => {
    const record = readDataset(SOURCE, inputs).splits.dev[0] as TeamRecord;
    expect(takeJudgedTeam(record, "gen9other")).toBeUndefined();
    expect(takeJudgedTeam(record, FORMAT)?.length).toBeGreaterThan(0);
    expect(takeJudgedTeam(record, FORMAT)).toBeUndefined();
  });

  it("imports each paste once, and the team it hands over is the engine's import as the validator left it", () => {
    const imports = vi.spyOn(engine.sim.Teams, "import");
    const read = readDataset(SOURCE, inputs);
    const calls = imports.mock.calls.length;
    imports.mockRestore();
    expect(calls).toBe([read.splits.dev, read.splits.validation, read.training ?? []].reduce((n, list) => n + list.length, 0));
    for (const record of [...read.splits.dev, ...read.splits.validation]) {
      const fresh = importPaste(engine, record.paste);
      validateTeam(engine, format, fresh);
      expect(takeJudgedTeam(record, FORMAT)).toEqual(fresh);
    }
  });

  it("pools a directory whose hash the caller does not know: the same pool and the hash the reader computes", () => {
    const config = configFor(SOURCE);
    const named = datasetPoolDetail(engine, config);
    const read = readPoolDetail(engine, config, SOURCE);
    expect(read.pool).toEqual(named.pool);
    expect(read.dataset_hash).toBe(pinned(SOURCE));
    expect(read.records_before).toBe(named.records_before);
  });

  it("judges and normalises the record itself when the reader kept no judgement of it, to the same pool", () => {
    const config = configFor(SOURCE);
    const kept = datasetTeamPool(engine, config);
    const none = vi.spyOn(reader, "takeJudgedTeam").mockReturnValue(undefined);
    try {
      expect(datasetTeamPool(engine, config)).toEqual(kept);
      expect(none).toHaveBeenCalled();
    } finally {
      none.mockRestore();
    }
  });

  it("leaves out teams with an excluded ability, and refuses a pool that is empty after it", () => {
    const ability = (pool.teams[0] ?? [])[0]?.ability as string;
    const fewer = datasetTeamPool(engine, configFor(SOURCE, (c) => ((c.generation as Record<string, unknown>).excluded_abilities = [ability])));
    expect(fewer.hashes.length).toBeLessThan(pool.hashes.length);
    expect(fewer.teams.every((team) => team.every((set) => set.ability !== ability))).toBe(true);
    const every = [...new Set(pool.teams.flatMap((team) => team.map((set) => set.ability)))];
    expect(() => datasetTeamPool(engine, configFor(SOURCE, (c) => ((c.generation as Record<string, unknown>).excluded_abilities = every)))).toThrow(GenerationError);
  });

  it("refuses a dataset whose manifest is not the one the config names, or a config that names none", () => {
    const wrong = readTrainingRunConfig({ ...tiny, team_dataset: { path: SOURCE, dataset_hash: "0".repeat(64) } });
    expect(() => datasetTeamPool(engine, wrong)).toThrow(/hash is not the one/);
    expect(() => datasetTeamPool(engine, readTrainingRunConfig(tiny))).toThrow(/names no team dataset/);
  });

  it("refuses a forged dataset directory: a validation team copied into dev", () => {
    const dir = join(scratch, "forged");
    cpSync(SOURCE, dir, { recursive: true });
    const first = readFileSync(join(SOURCE, teamsFile("validation")), "utf8").split("\n")[0] as string;
    const dev = readFileSync(join(SOURCE, teamsFile("dev")), "utf8").split("\n").filter((l) => l !== "");
    writeFileSync(join(dir, teamsFile("dev")), [first, ...dev.slice(1)].map((l) => `${l}\n`).join(""));
    expect(() => readDataset(dir, inputs)).toThrow();
    writeFileSync(join(dir, MANIFEST_FILE), "{}");
    expect(() => datasetTeamPool(engine, readTrainingRunConfig({ ...tiny, team_dataset: { path: dir, dataset_hash: "0".repeat(64) } }))).toThrow();
  });

  it("pins every record: a consistent forgery of one training line changes the dataset hash and is refused", () => {
    // Swap one training team for another engine-legal team of the same stratum from a second dataset (other keys),
    // under the first line's origin; every hash is the record's own, so the reader accepts the result.
    const dir = join(scratch, "forged-training");
    cpSync(generatedDataset(), dir, { recursive: true });
    const file = join(dir, "records.training.jsonl");
    const rows = readFileSync(file, "utf8").split("\n").filter((l) => l !== "");
    const parsed = rows.map((r) => JSON.parse(r));
    const stratumOf = (row: { labels: { value: string }[] }): string => row.labels.map((l) => l.value).join();
    const known = new Set(parsed.map((r) => r.canonical_team_hash as string));
    const elsewhere = generatedDataset("second", { generation_key: "1".repeat(64), assignment_key: "2".repeat(64) });
    const others = readFileSync(join(elsewhere, "records.training.jsonl"), "utf8").split("\n").filter((l) => l !== "").map((l) => JSON.parse(l));
    const target = parsed.findIndex((row) => others.some((r) => stratumOf(r) === stratumOf(row) && !known.has(r.canonical_team_hash)));
    expect(target).toBeGreaterThanOrEqual(0);
    const donor = others.find((r) => stratumOf(r) === stratumOf(parsed[target]) && !known.has(r.canonical_team_hash));
    const swapped = rows.map((row, i) => (i === target ? jcs({ ...donor, origin: parsed[target].origin }) : row));
    const honest = pinned(dir);
    writeFileSync(file, swapped.map((r) => `${r}\n`).join(""));
    expect(() => pinned(dir)).not.toThrow(); // the reader accepts the forgery: it is consistent
    const stolen = pinned(dir);
    expect(stolen).not.toBe(honest);
    const config = readTrainingRunConfig({ ...tiny, team_dataset: { path: dir, dataset_hash: honest } });
    expect(() => datasetTeamPool(engine, config)).toThrow(/hash is not the one/);
  }, 240_000);

  it("is the port's choice only when the config names a dataset", () => {
    const interim = () => ({ teams: [], hashes: [], known_synthetic: new Set<string>() });
    expect(datasetPoolSource(interim)(engine, readTrainingRunConfig(tiny))).toEqual(interim());
    expect(datasetPoolSource(interim)(engine, config).hashes).toEqual(pool.hashes);
  });
});

describe("a generated dataset directory with a training split", () => {
  const dir = generatedDataset();
  const config = configFor(dir);
  const pool = datasetTeamPool(engine, config);
  const lines = (split: string): string[] => pastes(join(dir, `records.${split}.jsonl`)).map(playedHash);

  it("pools the dev and training teams and never the validation teams", () => {
    expect(new Set(pool.hashes)).toEqual(new Set([...lines("dev"), ...lines("training")]));
    expect(lines("training").length).toBeGreaterThan(0);
    for (const hash of lines("validation")) expect(pool.known_synthetic.has(hash)).toBe(false);
  });

  it("plays a generation on those teams and records them", async () => {
    const client = {
      beginGame: () => Promise.resolve(),
      ask: (_battle, query) =>
        Promise.resolve({
          schema_version: 1 as const,
          identity: query.identity,
          choice: actorRule({ choices: query.candidates.filter((c) => !c.pending).map((c) => c.choice), pending: query.candidates.filter((c) => c.pending).map((c) => c.choice) }),
          source_policy_id: query.policy_id,
          elapsed_ms: 0,
          deadline_outcome: "in_budget" as const,
        }),
    } satisfies PolicyClient & { beginGame: () => Promise<void> };
    const small = readTrainingRunConfig({ ...config, generation: { ...config.generation, games: 2, baseline_games: [] } });
    const result = await playGeneration({ engine, config: small, generation: 1, policy_id: `policy:${"c".repeat(64)}`, client, pool });
    expect(result.team_hashes.length).toBeGreaterThan(0);
    for (const hash of result.team_hashes) expect(pool.hashes).toContain(hash);
    expect(result.episodes.every((e) => e.data_class === "synthetic")).toBe(true);
  });
});

describe("a teacher run's pool request (no TrainingRunConfig)", () => {
  it("gives the same pool as the run config that names the same dataset, and refuses another dataset hash", () => {
    const config = configFor(SOURCE);
    const request = { format_id: FORMAT, team_dataset: { path: SOURCE, dataset_hash: pinned(SOURCE) }, generation: { excluded_abilities: [] as string[] } };
    expect(datasetTeamPool(engine, request).hashes).toEqual(datasetTeamPool(engine, config).hashes);
    expect(() => datasetTeamPool(engine, { ...request, team_dataset: { path: SOURCE, dataset_hash: "0".repeat(64) } })).toThrow(GenerationError);
  });
});

describe("public teams beside the dataset", () => {
  const TODAY = "2026-12-27";
  const root = join(scratch, "public");
  /** Generated teams with another nature on the first set play the published ones: whole, legal and not in the dataset. */
  const NATURES = ["Bold", "Timid", "Jolly"];
  const published = pastes(join(SOURCE, "teams-dev.jsonl")).slice(0, 12).map((paste) => {
    const team = importPaste(engine, paste);
    const first = team[0] as (typeof team)[number];
    first.nature = NATURES.find((nature) => nature !== first.nature) as string;
    return team;
  });
  const source = (source_id: string) => ({
    source_id, url: "https://example.invalid/teams", retrieved_on: TODAY, delete_after: "2027-12-27", content_sha256: "a".repeat(64),
    terms: { url: "https://example.invalid/terms", sha256: "b".repeat(64) }, grant_ref: "a decision",
  });
  const built = buildPublicTeams({
    engine,
    intake: readIntake(
      {
        format: "public-teams-intake/1", data_class: "private", format_id: FORMAT, sources: [source("league-a"), source("league-b")],
        split: { shared_species: 5, holdout_ppm: 250_000, seed: "loop/split" }, completion: { seed: "loop/spreads", min_points: 1, usage_table_hash: null },
        teams: published.map((team, i) => ({
          source_id: i < 4 ? "league-a" : "league-b", item_id: `t${i}`, result: null,
          sets: team.map((set) => ({
            species: set.species, item: set.item === "" ? null : set.item, ability: set.ability, nature: set.nature, gender: set.gender === "" ? null : set.gender,
            moves: [...set.moves], stat_points: { ...set.evs },
          })),
        })),
      },
      TODAY,
    ),
  });
  writePublicTeams(root, built);
  const snapshot = readPublicTeams({ engine, format_id: FORMAT, root, snapshot_hash: built.snapshot_hash, today: TODAY });
  const named = (change: object = {}) => ({ path: root, snapshot_hash: built.snapshot_hash, share_permille: 300, ...change });
  const interim = (): never => {
    throw new Error("the interim pool is not asked");
  };
  const poolWith = (change: object = {}, edit: (c: Record<string, unknown>) => void = () => undefined, today = TODAY) => {
    const config = configFor(generatedDataset(), (c) => {
      c.public_teams = named(change);
      edit(c);
    });
    return { config, pool: datasetPoolSource(interim, () => today)(engine, config) };
  };

  it("joins the training side whole, private, after the dataset's teams", () => {
    const { pool, config } = poolWith();
    const plain = datasetTeamPool(engine, config);
    const training = publicPool(snapshot, "training", []);
    expect(pool.hashes).toEqual([...plain.hashes, ...training.hashes]);
    expect(pool.teams.slice(plain.teams.length)).toEqual(training.teams);
    expect(pool.private).toEqual([{ source: "public", snapshot_hash: built.snapshot_hash, count: training.teams.length, share_permille: 300, holdout: training.teams.map(() => false) }]);
    for (const team of training.teams) expect(stampTeam(team as never, pool.known_synthetic).data_class).toBe("private");
    expect(stampTeam(pool.teams[0] as never, pool.known_synthetic).data_class).toBe("synthetic");
  });

  it("never plans a held-out team, and plans about the stated share of the seats", () => {
    const { pool, config } = poolWith();
    const held = publicPool(snapshot, "holdout", []).hashes;
    expect(held.length).toBeGreaterThan(0);
    const seats = [1, 2, 3].flatMap((generation) =>
      planGeneration({ ...config, generation: { ...config.generation, games: 1000 } }, generation, poolShape(pool)).flatMap((entry) => [entry.teams.p1, entry.teams.p2]),
    );
    expect(seats.map((index) => pool.hashes[index]).filter((hash) => held.includes(hash as string))).toEqual([]);
    const from = pool.teams.length - privateCount(pool);
    const drawn = seats.filter((index) => index >= from).length;
    expect(Math.abs(drawn - seats.length * 0.3)).toBeLessThan(5 * Math.sqrt(seats.length * 0.3 * 0.7));
  });

  describe("how much of such a run the native engine plays", () => {
    const forms = readFormTable(JSON.parse(readFileSync(join(ROOT, `fixtures/showdown/${FORMAT}/form-table.json`), "utf8")), { showdown_commit: engine.commit, format_id: FORMAT });
    const entities = (teams: readonly (readonly PokemonSet[])[]): string[] => [...new Set(teams.flatMap((team) => gameEntities(team, team, forms)))].sort();
    const { pool, config } = poolWith();
    const real = pool.teams.slice(-privateCount(pool));
    const generated = pool.teams.slice(0, -privateCount(pool));
    const known = entities(generated);
    /** What only one of the public teams brings. */
    const odd = entities(real).filter((entity) => real.filter((team) => entities([team]).includes(entity)).length === 1);
    /** Few entities an item: a ledger lists the pairs of each item, and these games are routed by the entities alone. */
    const ledger = (admitted: string[]) =>
      ledgerOf(Array.from({ length: Math.ceil(admitted.length / 8) }, (_, i) => ({ count: 60, entities: admitted.slice(8 * i, 8 * i + 8) })));
    const check = (admitted: string[]) => mixedPoolCheck({ config, pool, forms, standing: newStanding(ledger(admitted), "native", { routing_format: 2, tier: "provisional", experiment_arm: true }) });
    const all = [...new Set([...known, ...entities(real)])].sort();
    const games = planGeneration(config, 1, poolShape(pool)).length;

    it("plays all of it when the ledger knows every team", () => {
      const result = check(all);
      expect(result).toMatchObject({ games, native_share_ppm: 1_000_000, reasons: [], games_with_real_teams: { native_share_ppm: 1_000_000 } });
      expect(result.sources).toEqual([{ source: "public", training_teams: real.length, left_out: 0, not_admitted: 0 }]);
    });

    it("counts the teams and the games it cannot play, without a name", () => {
      const missing = odd[0] as string;
      const result = check(all.filter((entity) => entity !== missing));
      expect(result.sources[0]?.not_admitted).toBe(1);
      expect(check(["filler:y"])).toMatchObject({ native_share_ppm: 0, reasons: [{ reason: "entity", count: games }], sources: [{ not_admitted: real.length }] });
      expect(JSON.stringify(result)).not.toContain(missing.split(":").at(-1));
      const plain = mixedPoolCheck({ config, pool: datasetTeamPool(engine, config), forms, standing: newStanding(ledger(known), "native", { routing_format: 2, tier: "provisional", experiment_arm: true }) });
      expect(plain).toMatchObject({ games_with_real_teams: { games: 0, native_share_ppm: 1_000_000 }, sources: [] });
    });

    it("reads the config's own pool, ledger and routing, and says how many teams were completed", () => {
      const admitted = ledger(all);
      const raw = (change: (c: Record<string, unknown>) => void = () => undefined): Record<string, unknown> => {
        const made = structuredClone(config) as unknown as Record<string, unknown>;
        made.experiment_arm = true;
        (made.generation as Record<string, unknown>).backends = [{ kind: "battle-native", backend_format: 1, backend_commit: BACKEND.backend_commit, admission_hash: admissionHash(admitted), routing_format: 2, tier: "provisional" }];
        change(made);
        return made;
      };
      const command = (config: unknown, lines = admissionLines(admitted)) => mixedPoolCommand({ config, ledger: lines, engine, today: TODAY });
      expect(command(raw())).toMatchObject({ native_share_ppm: 1_000_000, completed_public_teams: { completed: 0, training_teams: real.length } });
      expect(() => command(raw((c) => delete c.public_teams))).toThrow("names no public teams");
      expect(() => command(raw((c) => delete (c.generation as Record<string, unknown>).backends))).toThrow("declares no native battle backend");
      expect(() => command(raw(), admissionLines(ledger(["filler:y"])))).toThrow("the ledger is not the one the run config names");
      const owners = { data_class: "private", snapshot_hash: "a".repeat(64), pool_commitment: "b".repeat(64), share_permille: 100 };
      expect(() => command(raw((c) => Object.assign(c, { private_pool: owners, lineage_id: "private-x" })))).toThrow("never reads the owner's teams");
    });

    describe("compared on both engines", () => {
      const admitted = ledger(all);
      const named = (lines = admitted): TrainingRunConfig => {
        const made = structuredClone(config) as unknown as Record<string, unknown>;
        made.experiment_arm = true;
        (made.generation as Record<string, unknown>).backends = [{ kind: "battle-native", backend_format: 1, backend_commit: PINNED_NINJASK_COMMIT, admission_hash: admissionHash(lines), routing_format: 2, tier: "provisional" }];
        return readTrainingRunConfig(made);
      };
      const plan = (lines = admitted, of = pool) => comparisonPlan({ config: named(lines), pool: of, ledger: admissionLines(lines), engine });
      const showdown = showdownBattleBackend(engine);
      /** Showdown as the other engine, which has lost a choice in the first battle of every batch. */
      const faulty: BattleBackend = {
        ...showdown,
        step: (batch) => showdown.step(batch).map((out, n) => {
          if (n > 0 || !out.ok) return out;
          const p1 = out.result.requests.p1.map((r) => (r.mask === undefined ? r : { ...r, mask: r.mask.slice(1) }));
          return { ...out, result: { ...out.result, requests: { ...out.result.requests, p1 } } };
        }),
      };

      it("takes the real teams alone, and of those only what the ledger admits", () => {
        const { task, teams } = plan();
        expect(teams).toEqual({ compared: real.length, not_admitted: 0 });
        expect(task.hashes).toEqual(pool.hashes.slice(-real.length));
        expect(plan(ledger(all.filter((entity) => entity !== odd[0]))).teams).toEqual({ compared: real.length - 1, not_admitted: 1 });
        expect(() => plan(ledger(["filler:y"]))).toThrow("the native engine plays none of these teams");
        expect(() => plan(admitted, datasetTeamPool(engine, config))).toThrow("the run config names no real teams");
        expect(() => comparisonPlan({ config: { ...named(), format_id: "other" }, pool, ledger: "", engine })).toThrow("in the active format only");
      });

      it("plays every battle once, under both sheet rules, however it is split", async () => {
        const opened: string[] = [];
        const run = (task: ComparisonTask) => compareBattlesOf(engine, task, (format) => { opened.push(format); return showdown; });
        // Three battles under one sheet rule, the fourth under the other.
        const one = await compareEngines(plan(), 4, 1, run);
        expect(one).toMatchObject({ battles: 4, differing_battles: 0, first_differences: [] });
        expect(one.steps).toBeGreaterThan(4);
        expect(new Set(opened).size).toBe(2);
        expect(await compareEngines(plan(), 4, 3, run)).toEqual(one);
        expect(await compareEngines(plan(), 1, 12, run)).toMatchObject({ battles: 1 });
        await expect(compareEngines(plan(), 8, 2, () => Promise.resolve({ battles: 3, steps: 1, differences: [] }))).rejects.toThrow("not every battle was compared");
      }, 300_000);

      it("counts the battles that differ and names no team", async () => {
        const report = await compareEngines(plan(), 4, 1, (task) => compareBattlesOf(engine, task, () => faulty));
        expect(report.differing_battles).toBeGreaterThan(0);
        expect(report.first_differences.map(({ battle }) => battle)).toEqual([...report.first_differences.map(({ battle }) => battle)].sort((a, b) => a - b));
        for (const one of report.first_differences) expect(Object.keys(one).sort()).toEqual(["battle", "kind", "step"]);
      }, 300_000);

      describe("from the command line", () => {
        const thread = (body: string): URL => new URL(`data:text/javascript,${encodeURIComponent(`import { parentPort, workerData as t } from "node:worker_threads"; ${body}`)}`);
        const counting = (differences: string) => thread(`parentPort.postMessage({ battles: Math.ceil((t.battles - t.first) / t.step), steps: 5, differences: ${differences} });`);
        const files = (raw: unknown): string[] => {
          writeFileSync(join(scratch, "compare.json"), JSON.stringify(raw));
          writeFileSync(join(scratch, "compare.jsonl"), admissionLines(admitted));
          return ["--config", join(scratch, "compare.json"), "--ledger", join(scratch, "compare.jsonl"), "--battles", "7", "--processes", "2"];
        };
        const main = async (argv: string[], change: Partial<ComparisonPorts> = {}) => {
          const said: string[] = [];
          const say = (text: string) => void said.push(text);
          const code = await comparisonMain(argv, { env: { ARENEON_NINJASK_PYTHONPATH: join(scratch, "ninjask/python") }, source: () => Promise.resolve(() => pool), owners: false, thread: counting("[]"), engine, out: say, err: say, ...change });
          return { code, said: said.join("\n") };
        };

        const built = (record: object | null): void => {
          mkdirSync(join(scratch, "ninjask"), { recursive: true });
          rmSync(join(scratch, "ninjask/build.json"), { force: true });
          if (record !== null) writeFileSync(join(scratch, "ninjask/build.json"), JSON.stringify(record));
        };
        beforeEach(() => built({ fork_commit: PINNED_NINJASK_COMMIT, fork_clean: true }));

        it.each([
          ["without a build record", null, "has no build record"],
          ["of another commit", { fork_commit: "1".repeat(40), fork_clean: true }, "was built from another commit"],
          ["with uncommitted changes", { fork_commit: PINNED_NINJASK_COMMIT, fork_clean: false }, "was built from a fork checkout with uncommitted changes"],
        ])("compares no module %s", async (_, record, words) => {
          built(record);
          expect(await main(files(named()), { thread: thread("throw new Error()") })).toEqual({ code: 2, said: expect.stringContaining(`the native module ${words}`) as string });
        });

        it("compares no other engine than the one the run would play with", async () => {
          const other = structuredClone(named()) as unknown as { generation: { backends: { backend_commit: string }[] } };
          (other.generation.backends[0] as { backend_commit: string }).backend_commit = "1".repeat(40);
          expect(await main(files(other))).toEqual({ code: 2, said: "compare-engines: the run config names another native engine than the pinned one" });
          expect(await main(files(named()), { env: {} })).toEqual({ code: 2, said: "compare-engines: ARENEON_NINJASK_PYTHONPATH names no native module" });
        });

        it("ends with 0 without a difference and with 1 with one", async () => {
          const equal = await main(files(named()));
          expect(equal.code).toBe(0);
          expect(JSON.parse(equal.said)).toMatchObject({ battles: 7, steps: 10, differing_battles: 0 });
          const differs = await main(files(named()), { thread: counting('t.first === 0 ? [{ battle: 2, kind: "mask", step: 1 }] : []') });
          expect(differs.code).toBe(1);
          expect(JSON.parse(differs.said)).toMatchObject({ differing_battles: 1, first_differences: [{ battle: 2 }] });
        });

        it("ends with 2 and fixed words when it cannot be made", async () => {
          const owners = { data_class: "private", snapshot_hash: "a".repeat(64), pool_commitment: "b".repeat(64), share_permille: 100 };
          expect(await main(["--config", "x"])).toEqual({ code: 2, said: expect.stringContaining("--config CONFIG.json --ledger") as string });
          expect((await main(files({ ...named(), private_pool: owners, lineage_id: "private-x" }))).said).toContain("they start the comparison with their own command");
          for (const broken of [thread('console.error("SECRET"); throw new Error("SECRET");'), thread("")]) {
            expect(await main(files(named()), { thread: broken })).toEqual({ code: 2, said: "compare-engines: a part of the comparison failed; the reason is withheld because it can name a team" });
          }
          const secret = await main(files(named()), { source: () => Promise.reject(new Error("SECRET")) });
          expect(secret).toEqual({ code: 2, said: "compare-engines: failed before a battle was played; the reason is withheld because it can name a team" });
          expect((await main([], { source: () => Promise.reject(new OwnerSessionError("not_a_terminal")) })).said).not.toContain("withheld");
        });
      });
    });
  });

  it("weighs the teams of a source, and refuses a source that has no training team", () => {
    const { pool } = poolWith({ source_weights: [{ source_id: "league-a", weight: 5 }] });
    expect(pool.private?.[0]?.weights).toEqual(publicPool(snapshot, "training", []).sources.map((one) => (one === "league-a" ? 5 : 1)));
    expect(new Set(pool.private?.[0]?.weights)).toEqual(new Set([1, 5]));
    expect(() => poolWith({ source_weights: [{ source_id: "league-c", weight: 5 }] })).toThrow("source_weights names a source without a training team");
  });

  it("leaves out a team with an excluded ability", () => {
    const { ability } = (publicPool(snapshot, "training", []).teams[0] as (typeof published)[number])[0] as { ability: string };
    const { pool } = poolWith({}, (c) => ((c.generation as Record<string, unknown>).excluded_abilities = [ability]));
    expect(pool.teams.flat().map((set) => set.ability)).not.toContain(ability);
    expect(pool.private?.[0]?.count).toBeGreaterThan(0);
  });

  it("refuses another snapshot, one past its last day and a team that is also generated", () => {
    expect(() => poolWith({ snapshot_hash: "0".repeat(64) })).toThrow("a file of the snapshot");
    expect(() => poolWith({}, undefined, "2028-01-01")).toThrow("past the day its teams have to be deleted");
    const { pool, config } = poolWith();
    const base = { ...datasetTeamPool(engine, config), known_synthetic: new Set(pool.hashes) } as never;
    expect(() => withPublicTeams(engine, config, base, TODAY)).toThrow("public teams: synthetic_overlap 1");
    expect(() => withPublicTeams(engine, config, pool, TODAY)).toThrow("public teams: pool_has_private_component");
  });

  describe("in a training teams file", () => {
    const place = join(scratch, "elsewhere", "private-data");
    mkdirSync(place, { recursive: true, mode: 0o700 });
    cpSync(root, join(place, "public"), { recursive: true });
    chmodSync(join(place, "public"), 0o700);
    const path = join(place, "public");
    const { config, pool: made } = poolWith({ path, source_weights: [{ source_id: "league-a", weight: 4 }] });
    const config_path = join(place, "config.json");
    writeFileSync(config_path, JSON.stringify(config));
    const command = async (raw: string = config_path, change: Partial<TrainingTeamsPorts> = {}) => {
      const lines: string[] = [];
      const say = (text: string) => void lines.push(text);
      return [await trainingTeamsMain(["--config", raw], { source: publicTrainingTeams(interim), owners: false, engine, today: TODAY, out: say, err: say, ...change }), lines.join()] as const;
    };
    const file = trainingTeamsPath(path, config);
    const pool = (today = TODAY) => datasetPoolSource(interim, () => today)(engine, config);

    it("gives the same pool without the snapshot, and no held-out team is in it", async () => {
      expect((await command())[0]).toBe(0);
      expect((await command())[0]).toBe(0); // the same file again
      const text = readFileSync(file, "utf8");
      for (const { hash, row } of snapshot.teams) expect(text.includes(hash)).toBe(!row.holdout);
      expect(snapshot.teams.some(({ row }) => row.holdout)).toBe(true);
      rmSync(join(path, built.snapshot_hash), { recursive: true });
      expect(pool()).toEqual(made);
      expect(() => pool("2027-12-28")).toThrow("a source is past its last day");
      expect(pool("2027-12-27")).toEqual(made);
      cpSync(join(root, built.snapshot_hash), join(path, built.snapshot_hash), { recursive: true });
    });

    it("is found when the config names the snapshots' place by a relative path", async () => {
      const near = { ...config, public_teams: { ...named({ source_weights: [{ source_id: "league-a", weight: 4 }] }), path: relative(process.cwd(), path) } };
      const raw = join(place, "relative.json");
      writeFileSync(raw, JSON.stringify(near));
      rmSync(dirname(file), { recursive: true, force: true });
      expect((await command(raw))[0]).toBe(0);
      expect(existsSync(file)).toBe(true);
      rmSync(join(path, built.snapshot_hash), { recursive: true });
      expect(datasetPoolSource(interim, () => TODAY)(engine, near)).toEqual(made);
      cpSync(join(root, built.snapshot_hash), join(path, built.snapshot_hash), { recursive: true });
    });

    it("leaves nothing in a place that is not private", async () => {
      const raw = join(place, "open.json");
      writeFileSync(raw, JSON.stringify({ ...config, public_teams: { ...config.public_teams, path: root } }));
      expect((await command(raw))[1]).toContain("training-teams: refusing");
      expect(existsSync(join(root, "training-teams"))).toBe(false);
    });

    it("is for one pool: the settings that decide it, not the place of the snapshot", () => {
      expect(poolKey({ ...config, public_teams: { ...named({ source_weights: [{ source_id: "league-a", weight: 4 }] }), path: "/other" } })).toBe(poolKey(config));
      const generation = { excluded_abilities: ["Levitate"] };
      for (const change of [{ public_teams: named() }, { generation }, { format_id: "other" }, { private_pool: { data_class: "private", snapshot_hash: "0".repeat(64), pool_commitment: "0".repeat(64), share_permille: 1 } as const }, { team_dataset: { path: "", dataset_hash: "0".repeat(64) } }]) {
        expect(poolKey({ ...config, ...change })).not.toBe(poolKey(config));
      }
    });

    it("has the key that the driver computes (tests/ml/loop/test_training_teams.py)", () => {
      const sample = (name: string) => readTrainingRunConfig(JSON.parse(readFileSync(join(ROOT, `fixtures/contracts/v1/training-run-config/valid/${name}.json`), "utf8")));
      expect(["tiny", "public-teams", "public-teams-weights"].map((name) => poolKey(sample(name)))).toEqual([
        "b7d539ffc00bc589dbc8718e4bd6c68e758207f456aecf34e1685705cb922b66",
        "1035bbc813b9afbfad1fcc8bc83227e3393d512315dd8bfd1ae1ebebd5082c34",
        "b810950215872d61bfc866b2aafa9f599285bbf81d5284689c9b913bb9bf56ab",
      ]);
      const owners = { data_class: "private", snapshot_hash: "a".repeat(64), pool_commitment: "a".repeat(64), share_permille: 1 } as const;
      expect(poolKey({ ...sample("tiny"), private_pool: owners })).toBe("bc6159828d849c37b8b2682d2de311dca2cce426036d6aa9c3c2cbcdc0ca9847");
    });

    it("refuses a file that was changed, or made for something else, with fixed words", () => {
      const plain = datasetTeamPool(engine, config);
      const good = JSON.parse(trainingTeamsText(engine, config, made, null)) as Record<string, unknown> & { components: { teams: PokemonSet[][]; hashes: string[] }[] };
      const refusal = (edit: (raw: typeof good) => unknown, line = (raw: unknown) => `${jcs(raw as never)}\n`): string => {
        const raw = structuredClone(good);
        edit(raw);
        try {
          joinTrainingTeams(engine, config, line(raw), plain, "9999-12-31");
          return "accepted";
        } catch (error) {
          return error instanceof TrainingTeamsError ? error.code : String(error);
        }
      };
      const [first] = good.components as [(typeof good.components)[number]];
      expect(refusal(() => undefined)).toBe("accepted"); // without public sources there is no last day
      expect(refusal(() => undefined, () => "{")).toBe("bad_value");
      expect(refusal(() => undefined, (raw) => JSON.stringify(raw, null, 1))).toBe("bad_value");
      expect(refusal((raw) => (raw.note = "x"))).toBe("bad_value");
      expect(refusal((raw) => (raw.format = "training-teams/2"))).toBe("bad_value");
      expect(refusal((raw) => ((raw.components as unknown[])[0] = {}))).toBe("bad_value");
      expect(refusal((raw) => (raw.pool_key = "0".repeat(64)))).toBe("other_pool");
      expect(refusal((raw) => (raw.showdown_commit = "0".repeat(40)))).toBe("other_engine");
      expect(refusal((raw) => ((raw.components[0] as typeof first).hashes[0] = "0".repeat(64)))).toBe("team_invalid");
      expect(refusal((raw) => ((raw.components[0] as typeof first).teams[0] as PokemonSet[]).pop())).toBe("team_invalid");
      expect(refusal((raw) => ((raw.components[0] as unknown as { share_permille: number }).share_permille = 1000))).toBe("pool_differs");
      expect(refusal((raw) => raw.components.push(structuredClone(first)))).toBe("pool_differs");
      expect(refusal((raw) => (raw.components = []))).toBe("pool_differs");
    });

    it("is not written with a held-out team, or for a pool without real ones", () => {
      const [component] = made.private as [NonNullable<typeof made.private>[number]];
      const held = { ...made, private: [{ ...component, holdout: component.holdout.map((_, i) => i === 0) }] };
      expect(() => trainingTeamsText(engine, config, held, null)).toThrow("the pool holds a held-out team");
      expect(() => trainingTeamsText(engine, config, { ...made, private: [{ ...component, holdout: [] }] }, null)).toThrow("the pool holds a held-out team");
      expect(() => trainingTeamsText(engine, config, datasetTeamPool(engine, config), null)).toThrow("names no real teams");
    });

    it("is read from a private directory only, and never written over", async () => {
      expect((await command())[0]).toBe(0);
      const kept = readFileSync(file, "utf8");
      writeFileSync(file, "x");
      expect(await command()).toEqual([2, "training-teams: another file is there for this config: move it away first"]);
      expect(() => pool()).toThrow("training teams: the file does not have the form this version writes");
      rmSync(file);
      mkdirSync(file);
      expect(() => pool()).toThrow("training teams: the file cannot be read");
      rmSync(file, { recursive: true });
      writeFileSync(file, kept);
      chmodSync(dirname(file), 0o755);
      expect(() => pool()).toThrow("must have mode 0700");
      expect((await command())[1]).toContain("must have mode 0700");
      chmodSync(dirname(file), 0o700);
    });

    it("says what is wrong with the request, and withholds any other reason", async () => {
      const other = (raw: object): string => {
        writeFileSync(join(place, "other.json"), JSON.stringify(raw));
        return join(place, "other.json");
      };
      const { public_teams: _none, ...without } = config;
      expect((await command(other(without)))[1]).toContain("names no real teams");
      expect((await command(config_path, { owners: true }))[1]).toContain("does not name the owner's teams");
      const owners = { ...config, lineage_id: "private-x", private_pool: { data_class: "private", snapshot_hash: "0".repeat(64), pool_commitment: "0".repeat(64), share_permille: 1 } };
      expect((await command(other(owners)))[1]).toContain("they make the file with their own command");
      expect((await command("/does/not/exist"))[1]).toBe("training-teams: failed; the reason is withheld because it can name a team");
      const said: string[] = [];
      expect(await trainingTeamsMain([], { source: publicTrainingTeams(interim), owners: false, err: (text) => void said.push(text) })).toBe(2);
      expect(said).toEqual(["training-teams: --config CONFIG.json"]);
    });
  });

  it("is today's by the clock unless told otherwise, and is not asked for without the field", () => {
    const config = configFor(generatedDataset());
    expect(datasetPoolSource(interim)(engine, config)).toEqual(datasetTeamPool(engine, config));
  });
});
