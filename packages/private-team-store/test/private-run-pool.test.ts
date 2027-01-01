// The team pool of a run on the owner's own teams, on synthetic stand-in teams only: what joins, what is left out, who may ask.
import { spawnSync } from "node:child_process";
import { chmodSync, mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { canonicalTeamHash, canonicalJson, checkPrivateComponents, exportPaste, holdoutFlag, importPaste, OwnerSessionError, type PokemonSet, type PrivateTeamRecord, readTrainingRunConfig, stampTeam, teamHash, teamVocabularyHash, type TrainingRunConfig, validateTeam } from "@areneon/showdown-bridge";
import { activeFormatSample } from "@areneon/showdown-bridge";
import { buildPublicTeams, datasetHash, datasetPoolSource, labelTeam, loadFixtureInputs, readDataset, readIntake, readPublicTeams, TRAINING_TEAMS_FORMAT, trainingTeamsMain, trainingTeamsPath, writePublicTeams } from "@areneon/team-dataset";
import { interimPoolSource } from "@areneon/showdown-bridge";
import { describe, expect, it, vi } from "vitest";
import { writeLocalCopy } from "../src/local-copy.ts";
import { OWN_TEAM_RULES } from "../src/own-team-check.ts";
import { ensurePoolSalt, poolCommitment, readPoolSalt } from "../src/pool-commitment.ts";
import { PrivatePoolRefusal } from "../src/private-pool.ts";
import { privateRunPool } from "../src/private-run-pool.ts";
import { ownTrainingTeams, privateRunSource } from "../src/private-run-source.ts";
import { writePrivateSnapshot } from "../src/snapshot-writer.ts";
import { at, engine, format, FORMAT_ID, HOLDOUT_KEY, hex32, input, labelSet, pastes, ROOT, scratchRoot, standIn } from "./snapshot-support.ts";

vi.setConfig({ testTimeout: 120_000 });

const TODAY = "2026-12-27";
const DATASET = join(ROOT, "fixtures/teams", FORMAT_ID, "datasets/fixtures-v1");
const vocabularyHash = teamVocabularyHash(loadFixtureInputs(engine, FORMAT_ID).vocabulary);
const NATURES = ["Bold", "Timid", "Jolly", "Calm"];
type Team = PokemonSet[];
/** Generated teams with another nature on one set: whole and legal, and in no synthetic set. */
const teams: Team[] = pastes.slice(0, 40).map((paste) => {
  const team = importPaste(engine, paste);
  const first = at(team, 0);
  first.nature = at(NATURES.filter((nature) => nature !== first.nature), 0);
  return team;
});
/** The hash of the form a battle starts with, which is what a pool holds. */
const played = (team: Team): string => {
  const copy = structuredClone(team);
  validateTeam(engine, format, copy);
  return teamHash(copy);
};
const { mod } = engine.sim.Dex.formats.get(FORMAT_ID);
const baseOf = (set: PokemonSet): string => engine.sim.Dex.mod(mod).species.get(set.species).baseSpecies;
const speciesOf = (team: Team): Set<string> => new Set(team.map(baseOf));
const shared = (a: Team, b: Team): number => [...speciesOf(a)].filter((name) => speciesOf(b).has(name)).length;
/** Teams of which no two share five species. */
const apart = teams.reduce<Team[]>((kept, team) => (kept.some((other) => shared(other, team) >= 5) ? kept : [...kept, team]), []);
/** `team` with the last Pokemon of another one: five of six species are the same. */
const nearly = (team: Team): Team => {
  for (const other of apart) {
    const last = other.find((set) => !speciesOf(team).has(baseOf(set)) && !team.slice(0, 5).some((mine) => mine.item === set.item));
    if (last !== undefined && !(last.item.endsWith("ite") && team.slice(0, 5).some((mine) => mine.item.endsWith("ite")))) return [...team.slice(0, 5), last];
  }
  throw new Error("no near copy can be made");
};

/** The `n`th id that the hold-out rule puts on the wanted side. */
const idOf = (n: number, holdout: boolean): string => at(Array.from({ length: 400 }, (_, k) => hex32(k + 1)).filter((id) => holdoutFlag(HOLDOUT_KEY, id) === holdout), n);
const record = (team: Team, n: number, change: Partial<PrivateTeamRecord> = {}): PrivateTeamRecord =>
  ({
    schema_version: 1, data_class: "private", team_id: idOf(n, change.holdout === true), revision: 1, supersedes_record_hash: null, team_hash: teamHash(team), canonical_team_hash: canonicalTeamHash(team),
    paste: exportPaste(engine, team), status: "active", tags: [], holdout: false, labels: labelTeam(labelSet, team).map((l) => ({ label_id: l.label_id, value: l.value })), ...change,
  }) as PrivateTeamRecord;

const tiny = activeFormatSample(JSON.parse(readFileSync(join(ROOT, "fixtures/contracts/v1/training-run-config/valid/tiny.json"), "utf8"))) as Record<string, unknown>;

interface World {
  config: TrainingRunConfig;
  snapshotsDir: string;
  privateDir: string;
}

/** An owner's `private-data/` with one snapshot, a public snapshot beside it and the run config that names both. */
async function world(own: PrivateTeamRecord[], published: { team: Team; holdout: boolean }[], change: (raw: Record<string, unknown>) => void = () => undefined): Promise<World> {
  const base = mkdtempSync(join(scratchRoot, "run-pool-"));
  const privateDir = join(base, "private-data");
  const snapshotsDir = join(privateDir, "snapshots");
  mkdirSync(snapshotsDir, { recursive: true, mode: 0o700 });
  const w = await writePrivateSnapshot(input({ records: own, vocabularyHash }, standIn()));
  writeLocalCopy(snapshotsDir, w.snapshotHash, new TextEncoder().encode(canonicalJson(w.manifest as never)), w.shards);
  const raw = structuredClone(tiny);
  (raw.generation as Record<string, unknown>).excluded_abilities = [];
  raw.team_dataset = { path: DATASET, dataset_hash: datasetHash(readDataset(DATASET, loadFixtureInputs(engine, FORMAT_ID))) };
  raw.lineage_id = "private-test";
  raw.private_pool = { data_class: "private", snapshot_hash: w.snapshotHash, pool_commitment: poolCommitment(ensurePoolSalt(privateDir), own), share_permille: 150 };
  if (published.length > 0) {
    // The split's seed decides the held-out side: look for one that holds out what the test wants.
    const intake = (seed: string) =>
      readIntake(
        {
          format: "public-teams-intake/1", data_class: "private", format_id: FORMAT_ID, split: { shared_species: 6, holdout_ppm: published.some(({ holdout }) => holdout) ? 500_000 : 1, seed }, completion: { seed: "s", min_points: 1, usage_table_hash: null },
          sources: [{ source_id: "league", url: "https://example.invalid/teams", retrieved_on: TODAY, delete_after: "2027-12-27", content_sha256: "a".repeat(64), terms: null, grant_ref: "a decision" }],
          teams: published.map(({ team }, i) => ({
            source_id: "league", item_id: `t${i}`, result: null,
            sets: team.map((set) => ({ species: set.species, item: set.item === "" ? null : set.item, ability: set.ability, nature: set.nature, gender: set.gender === "" ? null : set.gender, moves: [...set.moves], stat_points: { ...set.evs } })),
          })),
        },
        TODAY,
      );
    const wanted = new Set(published.filter(({ holdout }) => holdout).map(({ team }) => played(team)));
    for (let k = 0; ; k++) {
      if (k === 400) throw new Error("no seed gives the wanted split");
      const built = buildPublicTeams({ engine, intake: intake(`seed-${k}`) });
      writePublicTeams(join(base, "public"), built);
      const snapshot = readPublicTeams({ engine, format_id: FORMAT_ID, root: join(base, "public"), snapshot_hash: built.snapshot_hash, today: TODAY });
      const flags = snapshot.teams.map((team) => [team.row.holdout, wanted.has(team.hash)] as const);
      if (!flags.every(([a, b]) => a === b)) continue;
      raw.public_teams = { path: join(base, "public"), snapshot_hash: built.snapshot_hash, share_permille: 150 };
      break;
    }
  }
  change(raw);
  return { config: readTrainingRunConfig(raw), snapshotsDir, privateDir };
}

const base = datasetPoolSource(interimPoolSource, () => TODAY);
const poolOf = async ({ config, snapshotsDir }: World) => (await privateRunPool({ engine, config, snapshotsDir, base, today: TODAY }))(engine, config);
const refusal = async (run: () => Promise<unknown>): Promise<string> => {
  try {
    await run();
  } catch (error) {
    if (error instanceof PrivatePoolRefusal) return error.message;
    throw error;
  }
  return "no error";
};
const [A, B, C, D, E, F] = apart as [Team, Team, Team, Team, Team, Team];

describe("the pool of a run on the owner's teams", () => {
  // The validator gives a Greninja with Battle Bond a forme name of its own; with another ability it keeps its name.
  it.each([["Battle Bond", "Torrent"], ["Battle Bond", "Protean"], ["Torrent", "Battle Bond"], ["Protean", "Battle Bond"], ["Battle Bond", "Battle Bond"]])("leaves out a near copy of a test team: Greninja with %s there, with %s here", async (theirs, mine) => {
    const greninja = (ability: string): PokemonSet => at(importPaste(engine, `Greninja @ Focus Sash\nAbility: ${ability}\nEVs: 2 HP / 32 SpA / 32 Spe\nTimid Nature\n- Protect\n- Ice Beam\n- Dark Pulse\n- Hydro Pump`), 0);
    const free = at(apart.filter((team) => !team.some((set) => baseOf(set) === "Greninja" || set.item === "Focus Sash")), 0);
    const team = (ability: string, last: number): Team => [greninja(ability), ...free.slice(0, 4), at(free, last)];
    expect(validateTeam(engine, format, structuredClone(team(mine, 4))).valid).toBe(true);
    const other = at(apart.filter((one) => one !== free && shared(one, team(mine, 4)) < 4 && shared(one, team(mine, 5)) < 4), 0);
    const pool = await poolOf(await world([record(team(mine, 4), 1), record(team(theirs, 5), 2, { holdout: true }), record(other, 3)], []));
    expect(pool.private).toMatchObject([{ source: "owner", count: 1, left_out: 1 }]);
  });

  it("joins the training teams of both snapshots, private, and its guard accepts it", async () => {
    const made = await world([record(A, 1), record(B, 2), record(C, 3, { holdout: true }), record(D, 4, { status: "retired" })], [{ team: E, holdout: false }, { team: F, holdout: true }]);
    const pool = await poolOf(made);
    expect(pool.private).toMatchObject([
      { source: "public", count: 1, share_permille: 150, holdout: [false], left_out: 0 },
      { source: "owner", count: 2, share_permille: 150, holdout: [false, false], left_out: 0 },
    ]);
    expect(at(pool.hashes.slice(-3), 0)).toBe(played(E));
    expect(new Set(pool.hashes.slice(-2))).toEqual(new Set([played(A), played(B)]));
    for (const team of pool.teams.slice(-3)) expect(stampTeam(team as never, pool.known_synthetic).data_class).toBe("private");
    expect(() => checkPrivateComponents(pool, made.config, {})).not.toThrow();
    // An agent session is stopped here too, whatever it did to get the pool.
    expect(() => checkPrivateComponents(pool, made.config, { CLAUDECODE: "1" })).toThrow(OwnerSessionError);
  });

  it("leaves out a team that is nearly a held-out one of either source, and counts it", async () => {
    const made = await world(
      // Nearly: the owner's own held-out team, the public held-out one, and a held-out team the owner took out.
      [record(A, 1), record(nearly(C), 2), record(nearly(F), 3), record(nearly(D), 4), record(C, 5, { holdout: true }), record(D, 6, { holdout: true, status: "retired" })],
      [{ team: E, holdout: false }, { team: nearly(C), holdout: false }, { team: F, holdout: true }],
    );
    const pool = await poolOf(made);
    expect(pool.hashes.slice(-2)).toEqual([played(E), played(A)]);
    expect(pool.private).toMatchObject([{ source: "public", count: 1, left_out: 1 }, { source: "owner", count: 1, left_out: 3 }]);
  });

  it("takes a team that both sources hold from the owner's only, and keeps the weights of the rest", async () => {
    const weights = (raw: Record<string, unknown>): void => {
      raw.public_teams = { ...(raw.public_teams as object), source_weights: [{ source_id: "league", weight: 4 }] };
    };
    const pool = await poolOf(await world([record(A, 1)], [{ team: A, holdout: false }, { team: E, holdout: false }], weights));
    expect(pool.private).toMatchObject([{ source: "public", count: 1, weights: [4], left_out: 1 }, { source: "owner", count: 1, left_out: 0 }]);
    expect(pool.hashes.slice(-2)).toEqual([played(E), played(A)]);
  });

  it("works without public teams, and refuses when nothing is left to train on", async () => {
    expect((await poolOf(await world([record(A, 1), record(B, 2)], []))).private).toMatchObject([{ source: "owner", count: 2 }]);
    const none = await world([record(nearly(C), 1), record(C, 2, { holdout: true })], []);
    expect(await refusal(() => poolOf(none))).toBe("private-pool: source_empty");
  });

  it("refuses teams the config does not commit to, a missing salt or snapshot and a config that names none", async () => {
    const made = await world([record(A, 1)], []);
    const named = made.config.private_pool as NonNullable<TrainingRunConfig["private_pool"]>;
    const other = (change: Partial<typeof named>): World => ({ ...made, config: { ...made.config, private_pool: { ...named, ...change } } });
    expect(await refusal(() => poolOf(other({ pool_commitment: "0".repeat(64) })))).toBe("private-pool: commitment_differs");
    expect(await refusal(() => poolOf(other({ snapshot_hash: "0".repeat(64) })))).toBe("private-pool: source_unreadable");
    const { private_pool: _named, ...rest } = made.config;
    expect(await refusal(() => poolOf({ ...made, config: rest }))).toBe("private-pool: not_named");
    writeFileSync(join(made.privateDir, "pool-salt"), "short");
    expect(await refusal(() => poolOf(made))).toBe("private-pool: salt_unreadable");
  });
});

describe("the commitment", () => {
  it("is over the training teams and the salt, not their order, and the salt is made once", () => {
    const dir = join(mkdtempSync(join(scratchRoot, "salt-")), "private-data");
    mkdirSync(dir, { mode: 0o700 });
    expect(() => readPoolSalt(dir)).toThrow("salt_unreadable");
    const salt = ensurePoolSalt(dir);
    expect(ensurePoolSalt(dir)).toBe(salt);
    const one = poolCommitment(salt, [record(A, 1), record(B, 2)]);
    expect(poolCommitment(salt, [record(B, 7), record(A, 8), record(C, 3, { holdout: true }), record(D, 4, { status: "retired" })])).toBe(one);
    expect(poolCommitment(salt, [record(A, 1)])).not.toBe(one);
    expect(poolCommitment("0".repeat(64), [record(A, 1), record(B, 2)])).not.toBe(one);
  });
});

describe("the loop script's way to the owner's teams", () => {
  const start = async (): Promise<{ made: World; argv: string[]; runDir: string }> => {
    const made = await world([record(A, 1), record(B, 2)], []);
    const runDir = join(made.privateDir, "run");
    mkdirSync(runDir, { mode: 0o700 });
    writeFileSync(join(runDir, "config.json"), JSON.stringify(made.config));
    return { made, runDir, argv: ["--config", join(runDir, "config.json"), "--generation", "1"] };
  };

  it("an agent session gets nothing, before any file is read", async () => {
    for (const env of [{ CLAUDECODE: "1" }, { AI_AGENT: "x" }]) {
      const engineAsked = vi.fn(() => engine);
      await expect(privateRunSource(["--config", "/does/not/exist"], base, { env, engine: engineAsked })).rejects.toThrow(OwnerSessionError);
      expect(engineAsked).not.toHaveBeenCalled();
    }
  });

  it("the script itself stops an agent session with fixed words", () => {
    const script = join(ROOT, "packages/private-team-store/scripts/private-play-generation.ts");
    const done = spawnSync(process.execPath, [script, "--config", "/does/not/exist"], { encoding: "utf8", env: { ...process.env, CLAUDECODE: "1" } });
    expect([done.status, done.stdout]).toEqual([1, ""]);
    expect(done.stderr.trim()).toMatch(/^play-generation: refusing: an agent session is running this[a-z; ]*$/);
  });

  it.each(["compare-engines", "private-compare-engines"])("the engine comparison (%s) stops an agent session too", (name) => {
    const script = join(ROOT, `packages/private-team-store/scripts/${name}.ts`);
    const done = spawnSync(process.execPath, [script, "--config", "unread", "--ledger", "unread"], { encoding: "utf8", env: { ...process.env, CLAUDECODE: "1" } });
    expect(done.status).toBe(2);
    expect(done.stderr).toContain("an agent session is running this");
  });

  it("reads the snapshot beside a private run directory", async () => {
    const { made, argv } = await start();
    const source = await privateRunSource(argv, base, { env: {}, engine: () => engine, today: TODAY });
    expect(source(engine, made.config).private).toMatchObject([{ source: "owner", count: 2 }]);
    vi.stubEnv("CLAUDECODE", "");
    vi.stubEnv("AI_AGENT", "");
    try {
      expect((await privateRunSource(argv, base))(engine, made.config).private).toMatchObject([{ source: "owner", count: 2 }]);
    } finally {
      vi.unstubAllEnvs();
    }
  });

  it("refuses a run directory others can read, and a config without the owner's teams", async () => {
    const { argv, runDir, made } = await start();
    const ports = { env: {}, engine: () => engine, today: TODAY };
    expect(await refusal(() => privateRunSource(["--generation", "1"], base, ports))).toBe("private-pool: not_named");
    expect(await refusal(() => privateRunSource(["--config"], base, ports))).toBe("private-pool: not_named");
    const plain = { ...made.config, lineage_id: "plain", private_pool: undefined };
    writeFileSync(join(runDir, "plain.json"), JSON.stringify(plain));
    expect(await refusal(() => privateRunSource(["--config", join(runDir, "plain.json")], base, ports))).toBe("private-pool: not_named");
    chmodSync(runDir, 0o755);
    await expect(privateRunSource(argv, base, ports)).rejects.toThrow("must have mode 0700");
    expect(dirname(runDir)).toBe(made.privateDir);
  });
});

describe("the training teams file", () => {
  it("gives a machine without the snapshots the same pool, and holds no held-out team", async () => {
    const made = await world(
      [record(A, 1), record(B, 2), record(nearly(C), 3), record(C, 4, { holdout: true }), record(D, 5, { status: "retired" })],
      [{ team: E, holdout: false }, { team: F, holdout: true }],
      (raw) => (raw.public_teams = { ...(raw.public_teams as object), source_weights: [{ source_id: "league", weight: 4 }] }),
    );
    const runDir = join(made.privateDir, "run");
    mkdirSync(runDir, { mode: 0o700 });
    const config = join(runDir, "config.json");
    writeFileSync(config, JSON.stringify(made.config));
    const ports = { env: {}, engine: () => engine, today: TODAY };
    const before = (await privateRunSource(["--config", config], base, ports))(engine, made.config);
    const lines: string[] = [];
    const asked = { source: ownTrainingTeams, owners: true, engine, today: TODAY, out: (text: string) => void lines.push(text), err: (text: string) => void lines.push(text) };
    expect(await trainingTeamsMain(["--config", config], asked)).toBe(0);
    const path = trainingTeamsPath(made.privateDir, made.config);
    const text = readFileSync(path, "utf8");
    expect(statSync(path).mode & 0o777).toBe(0o600);
    expect(JSON.parse(lines[0] as string)).toMatchObject({ file: path, delete_after: "2027-12-27", components: [{ source: "public", training_teams: 1, left_out: 0 }, { source: "owner", training_teams: 2, left_out: 1 }] });
    // The four that must stay at home, by hash and by the one thing no other team here has: the control finds the teams that train.
    for (const team of [C, nearly(C), D, F]) expect(text).not.toContain(played(team));
    for (const team of [A, B, E]) expect(text).toContain(played(team));

    // The other machine: the run directory and this file, no snapshot.
    rmSync(made.snapshotsDir, { recursive: true });
    rmSync((made.config.public_teams as { path: string }).path, { recursive: true });
    const there = (await privateRunSource(["--config", config], base, ports))(engine, made.config);
    expect(there).toEqual(before);
    expect(() => checkPrivateComponents(there, made.config, {})).not.toThrow();
    // Making it again needs the snapshots: it is never made from an earlier file.
    expect(await trainingTeamsMain(["--config", config], asked)).toBe(2);
    expect(lines[1]).toBe("training-teams: failed; the reason is withheld because it can name a team");
  });

  it("has a format of its own for each rule that keeps near copies out", () => {
    // Another number of shared species needs another format, or a file made by the old rule is still accepted.
    expect([TRAINING_TEAMS_FORMAT, OWN_TEAM_RULES.shared_species]).toEqual(["training-teams/1", 5]);
  });

  it("has no last day without public teams, and says so on the terminal", async () => {
    const made = await world([record(A, 1)], []);
    const config = join(made.privateDir, "config.json");
    writeFileSync(config, JSON.stringify(made.config));
    const out = vi.spyOn(console, "log").mockImplementation(() => undefined);
    const err = vi.spyOn(console, "error").mockImplementation(() => undefined);
    try {
      expect(await trainingTeamsMain(["--config", config], { source: ownTrainingTeams, owners: true })).toBe(0);
      expect(JSON.parse(out.mock.calls[0]?.[0] as string)).toMatchObject({ delete_after: null, components: [{ source: "owner", training_teams: 1 }] });
      expect(await trainingTeamsMain([], { source: ownTrainingTeams, owners: true })).toBe(2);
      expect(err).toHaveBeenCalledWith("training-teams: --config CONFIG.json");
    } finally {
      vi.restoreAllMocks();
    }
    const there = await privateRunSource(["--config", config], base, { env: {}, engine: () => engine, today: "9999-12-31" });
    expect(there(engine, made.config).private).toMatchObject([{ source: "owner", count: 1 }]);
  });

  it("is the owner's to make: the script stops an agent session", async () => {
    const made = await world([record(A, 1)], []);
    const config = join(made.privateDir, "config.json");
    writeFileSync(config, JSON.stringify(made.config));
    const script = join(ROOT, "packages/private-team-store/scripts/training-teams.ts");
    const done = spawnSync(process.execPath, [script, "--config", config], { encoding: "utf8", env: { ...process.env, CLAUDECODE: "1" } });
    expect([done.status, done.stdout]).toEqual([2, ""]);
    expect(done.stderr).toContain("an agent session is running this");
  });
});
