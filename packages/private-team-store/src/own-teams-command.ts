// The owner's command for their own teams: `check` says which files are ready, `snapshot` makes the fixed, local
// copy a run names. It reads `private-data/teams/*.txt`, writes only below `private-data/`, uses no
// network and no token, and refuses an agent without the owner's permission before it looks at any file. What it prints is numbers,
// fixed words and the snapshot's hash.
//
// A later snapshot goes on from the last one: a team keeps its id, and with it its side of the split
// (training or test), also when it was taken out and comes back. New teams that are alike go to one side together (`holdout-sides.ts`).

import { randomBytes } from "node:crypto";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import {
  ACTIVE_FORMAT,
  AGENTS_WITH_OWN_TEAMS,
  assertOwnerSession,
  assertPrivateRoot,
  canonicalJson,
  canonicalTeamHash,
  type Engine,
  HOLDOUT_PPM,
  holdoutFlag,
  importPaste,
  type OwnerSession,
  OwnerSessionError,
  PrivateRootError,
  type PrivateTeamRecord,
  resolveFormat,
  teamFiles,
  teamVocabularyHash,
  validateTeam,
} from "@areneon/showdown-bridge";
import { type DuckdbPin, DuckdbWriter, labelTeam, lineUp, loadFixtureInputs, locateDuckdb, nearCopy, readPin } from "@areneon/team-dataset";
import { type Sides, sidesOf } from "./holdout-sides.ts";
import { ImportPlanError } from "./import-error.ts";
import { planImport } from "./import-plan.ts";
import { ensurePrivateDirectory, writeLocalCopy } from "./local-copy.ts";
import { checkOwnTeams, OWN_TEAM_RULES, reportLines } from "./own-team-check.ts";
import { ensurePoolSalt, poolCommitment } from "./pool-commitment.ts";
import { PrivatePoolRefusal } from "./private-pool.ts";
import { SnapshotIoError } from "./snapshot-io-error.ts";
import { INSPECT_ONLY, readPrivateSnapshot, type SnapshotRead } from "./snapshot-reader.ts";
import { writePrivateSnapshot } from "./snapshot-writer.ts";
import { parseStagedFile, type StagedFile } from "./staged-file.ts";

const REFUSALS = {
  usage: "usage: own-teams.ts check | snapshot [--retire-missing]   [--private-dir DIR]",
  teams_unreadable: "the folder private-data/teams cannot be read, holds no .txt file, or holds something that is not a plain file",
  duckdb_missing: "the DuckDB tool was not found or is not the version this project uses; see docs/own-teams.md",
  earlier_unreadable: "an earlier snapshot in private-data/snapshots cannot be read or fails its check",
  earlier_unclear: "private-data/snapshots holds more than one latest snapshot; keep the one to go on from",
  old_team_not_allowed: "a team of the earlier snapshot is no longer allowed by the rules and has no file here; run again with --retire-missing",
} as const;

export class OwnTeamsError extends Error {
  override name = "OwnTeamsError";
  readonly code: keyof typeof REFUSALS;
  constructor(code: keyof typeof REFUSALS) {
    super(REFUSALS[code]);
    this.code = code;
  }
}

/** What the command needs from outside; the last two are seams for tests. */
export interface OwnTeamsPorts {
  readonly loadEngine: () => Engine;
  readonly defaultPrivateDir: string;
  readonly print: (line: string) => void;
  readonly session?: OwnerSession;
  readonly duckdb?: { readonly writer: DuckdbWriter; readonly pin: DuckdbPin };
}

function guarded<T>(code: keyof typeof REFUSALS, run: () => T): T {
  try {
    return run();
  } catch {
    throw new OwnTeamsError(code);
  }
}

function parseArgs(argv: readonly string[], defaultDir: string): { snapshot: boolean; retireMissing: boolean; privateDir: string } {
  const [command, ...rest] = argv;
  const args = { snapshot: command === "snapshot", retireMissing: false, privateDir: defaultDir };
  if (command !== "check" && command !== "snapshot") throw new OwnTeamsError("usage");
  while (rest.length > 0) {
    const flag = rest.shift();
    const value = flag === "--private-dir" ? rest.shift() : undefined;
    if (value !== undefined) args.privateDir = value;
    else if (flag === "--retire-missing" && args.snapshot) args.retireMissing = true;
    else throw new OwnTeamsError("usage");
  }
  return args;
}

function openDuckdb(): { writer: DuckdbWriter; pin: DuckdbPin } {
  return guarded("duckdb_missing", () => {
    const pin = readPin();
    const writer = DuckdbWriter.open(locateDuckdb() as string);
    writer.requirePinned(pin);
    return { writer, pin };
  });
}

/** The snapshot no other local snapshot goes on from, fully checked; null when there is none yet. */
async function latestSnapshot(engine: Engine, snapshotsDir: string, labelSet: Parameters<typeof readPrivateSnapshot>[0]["labelSet"]): Promise<{ read: SnapshotRead | null; count: number }> {
  if (!existsSync(snapshotsDir)) return { read: null, count: 0 };
  const manifests = guarded("earlier_unreadable", () =>
    readdirSync(snapshotsDir)
      .filter((name) => /^[0-9a-f]{64}$/.test(name))
      .map((hash) => ({ hash, manifest: JSON.parse(readFileSync(join(snapshotsDir, hash, "manifest.json"), "utf8")) as { parent_snapshot_hash?: string } })),
  );
  const parents = new Set(manifests.map(({ manifest }) => manifest.parent_snapshot_hash));
  const latest = manifests.filter(({ hash }) => !parents.has(hash));
  if (latest.length > 1) throw new OwnTeamsError("earlier_unclear");
  const [last] = latest;
  if (last === undefined) return { read: null, count: 0 };
  try {
    const read = await readPrivateSnapshot({
      engine,
      manifest: last.manifest,
      shard: (index) => new Uint8Array(readFileSync(join(snapshotsDir, last.hash, "shards", `${index}.parquet`))),
      labelSet,
      expectedSnapshotHash: last.hash,
      // It may have been made with an older engine; each of its active teams is judged again below.
      expected: INSPECT_ONLY,
    });
    return { read, count: manifests.length };
  } catch {
    throw new OwnTeamsError("earlier_unreadable");
  }
}

/** A file whose team was retired earlier gets that team's id back, so it keeps its side of the split. */
function withEarlierIds(engine: Engine, files: readonly StagedFile[], earlier: readonly PrivateTeamRecord[]): { staged: StagedFile[]; missing: string[] } {
  const active = earlier.filter((record) => record.status === "active");
  const present = new Set<string>();
  const activeHashes = new Set(active.map((record) => record.canonical_team_hash));
  const retired = new Map(earlier.filter((record) => record.status === "retired").map((record) => [record.canonical_team_hash, record.team_id]));
  const staged = files.map((file, i) => {
    const { team_id, tags, paste } = parseStagedFile(file.text, i + 1);
    const hash = canonicalTeamHash(importPaste(engine, paste));
    present.add(team_id ?? hash);
    const id = retired.get(hash);
    if (team_id !== null || id === undefined || activeHashes.has(hash)) return file;
    return { name: file.name, text: `#! team_id=${id}${tags === null ? "" : ` tags=${tags.join(",")}`}\n${paste}` };
  });
  return { staged, missing: active.filter((record) => !present.has(record.canonical_team_hash) && !present.has(record.team_id)).map((record) => record.team_id) };
}

async function makeSnapshot(engine: Engine, files: readonly StagedFile[], privateDir: string, retireMissing: boolean, ports: OwnTeamsPorts): Promise<void> {
  const { writer, pin } = ports.duckdb ?? openDuckdb();
  const { format, labelSet, vocabulary } = loadFixtureInputs(engine, ACTIVE_FORMAT);
  const expected = { manifest: format.manifest, vocabularyHash: teamVocabularyHash(vocabulary) };
  const snapshotsDir = join(privateDir, "snapshots");
  const { read: parent, count } = await latestSnapshot(engine, snapshotsDir, labelSet);
  const { staged, missing } = withEarlierIds(engine, files, parent?.records ?? []);
  const holdoutKey = parent?.manifest.holdout.key ?? randomBytes(32).toString("hex");
  const { mod } = engine.sim.Dex.formats.get(ACTIVE_FORMAT);
  const lineUpOf = ({ paste }: Pick<PrivateTeamRecord, "paste">): ReturnType<typeof lineUp> => lineUp(engine, mod, importPaste(engine, paste));
  const newTeamId = (): string => randomBytes(16).toString("hex");
  let split = {} as Sides; // the planner always asks for the sides
  const { records, summary } = planImport({
    engine,
    format,
    staged,
    parent: parent?.records ?? null,
    retire: retireMissing ? missing : [],
    labels: (sets) => labelTeam(labelSet, sets).map(({ label_id, value }) => ({ label_id, value })),
    holdout: (teamId) => holdoutFlag(holdoutKey, teamId),
    newTeamId,
    sides: (known, fresh) => {
      const there = known.map((record) => ({ lineUp: lineUpOf(record), holdout: record.holdout }));
      split = sidesOf({ known: there, fresh: fresh.map(lineUpOf), shared: OWN_TEAM_RULES.shared_species, ppm: HOLDOUT_PPM, draw: newTeamId });
      return split.holdout;
    },
  });
  const active = records.filter((record) => record.status === "active");
  if (active.some((record) => !validateTeam(engine, format, importPaste(engine, record.paste)).valid)) throw new OwnTeamsError("old_team_not_allowed");

  let hash = parent?.snapshotHash;
  const sameVersion = parent !== null && canonicalJson(parent.manifest.manifest as never) === canonicalJson(expected.manifest as never) && parent.manifest.vocabulary_hash === expected.vocabularyHash;
  if (sameVersion && summary.new + summary.revised + summary.retired === 0) {
    ports.print("Nothing has changed since the last snapshot, so no new one was made.");
  } else {
    const workDir = join(privateDir, "work");
    ensurePrivateDirectory(workDir);
    const written = await writePrivateSnapshot({
      records,
      holdoutKey,
      parentSnapshotHash: parent?.snapshotHash ?? null,
      snapshotId: `owner-${count + 1}`,
      labelSet,
      manifest: expected.manifest,
      vocabularyHash: expected.vocabularyHash,
      shardKey: parent?.manifest.shard_key ?? randomBytes(32).toString("hex"),
      writer,
      pin,
      workDir,
    });
    // Only bytes that pass the one snapshot check are kept.
    await readPrivateSnapshot({ engine, manifest: written.manifest, shard: (index) => new Uint8Array(written.shards[index] as Uint8Array), labelSet, expectedSnapshotHash: written.snapshotHash, expected });
    writeLocalCopy(snapshotsDir, written.snapshotHash, new TextEncoder().encode(canonicalJson(written.manifest as never)), written.shards);
    hash = written.snapshotHash;
    ports.print(`Snapshot made: ${summary.new} new, ${summary.revised} changed or back again, ${summary.retired} taken out.`);
  }

  const test = records.filter((record) => record.holdout).map(lineUpOf);
  const training = active.filter((record) => !record.holdout).map(lineUpOf);
  const near = training.filter((one) => test.some((other) => nearCopy(one, other, OWN_TEAM_RULES.shared_species))).length;
  ports.print(`Teams in it: ${active.length}. For training: ${training.length - near}. Kept back for testing: ${active.length - training.length}. Too much like a test team to train on: ${near}.`);
  ports.print(`Groups of teams that are alike: ${split.groups}. The largest has ${split.largest} teams. Too large to be kept back: ${split.too_large}.`);
  if (!retireMissing && missing.length > 0) ports.print(`${missing.length} teams of the last snapshot have no file here any more; they stay in. To take them out, add --retire-missing.`);
  ports.print(`Snapshot hash: ${hash}`);
  ports.print(`Pool commitment: ${poolCommitment(ensurePoolSalt(privateDir), records)}`);
}

async function run(argv: readonly string[], ports: OwnTeamsPorts): Promise<number> {
  const args = parseArgs(argv, ports.defaultPrivateDir);
  assertOwnerSession(ports.session, AGENTS_WITH_OWN_TEAMS);
  if (args.snapshot) assertPrivateRoot(args.privateDir);
  // A byte order mark, as some Windows editors write it, is not part of the team.
  const files = guarded("teams_unreadable", () => teamFiles(join(args.privateDir, "teams")).map((file, i) => ({ name: String(i).padStart(8, "0"), text: readFileSync(file, "utf8").replace(/^\uFEFF/, "") })));
  const engine = ports.loadEngine();
  const report = checkOwnTeams(engine, resolveFormat(engine, ACTIVE_FORMAT), files);
  reportLines(report).forEach(ports.print);
  const allReady = report.ready === files.length;
  if (!args.snapshot) return allReady ? 0 : 1;
  if (!allReady) {
    ports.print("No snapshot was made. Fix the files above, or move them out of the folder, and run it again.");
    return 1;
  }
  await makeSnapshot(engine, files, args.privateDir, args.retireMissing, ports);
  return 0;
}

/** Run the command; returns the exit code: 0 all well, 1 something to fix or refused, 2 wrong use. */
export async function runOwnTeams(argv: readonly string[], ports: OwnTeamsPorts): Promise<number> {
  try {
    return await run(argv, ports);
  } catch (error) {
    // These carry fixed words only. Anything else could quote a team, so its text is dropped.
    const known = [OwnTeamsError, OwnerSessionError, PrivateRootError, SnapshotIoError, ImportPlanError, PrivatePoolRefusal].some((type) => error instanceof type);
    ports.print(known ? (error as Error).message : "stopped: an unexpected fault; its text is withheld because it can quote a team");
    return error instanceof OwnTeamsError && error.code === "usage" ? 2 : 1;
  }
}
