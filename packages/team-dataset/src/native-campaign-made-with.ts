// What a new battle ledger was made with (`made_with` of the contract): one hash over the reviewed list of source and data files that
// record, enumerate, compare and count battles, and the hashes of the engine builds that played its parts. The step that makes a ledger
// and the check of a new one hold it to their checkout; a run never does, so a later change of a listed file ends no run.
// The list is reviewed data: a file missing from it is not seen. Who chose an action (the actors) is not on it: both engines get the
// same recorded choices, whoever made them.
import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join, relative } from "node:path";
import { type BackendAdmission, sha256Jcs } from "@areneon/differential";
import { ACTIVE_FORMAT } from "@areneon/showdown-bridge";
import { type CampaignBattle, CampaignError, type CampaignLine, isUnplayable } from "./native-campaign.ts";

export type MadeWith = NonNullable<BackendAdmission["made_with"]>;

export const LEDGER_SOURCES_FILE = "config/differential/ledger-sources.v1.json";
/** The engine builds a person has reviewed: the digest `native-campaign.ts host` prints on the machine that has the build. */
export const NATIVE_BUILDS_FILE = "config/differential/native-builds.v1.json";

const sha256 = (file: string): string => createHash("sha256").update(readFileSync(file)).digest("hex");

/** The files the hash is over, relative to the repository root: the list's own, with the active format in their names, and the list. */
export function ledgerSourceFiles(root: string): string[] {
  const { files } = JSON.parse(readFileSync(join(root, LEDGER_SOURCES_FILE), "utf8")) as { files: string[] };
  return [...files.map((file) => file.replace("{format}", ACTIVE_FORMAT)), LEDGER_SOURCES_FILE].sort();
}

/** One hash over the comparing sources of a checkout: the JCS SHA-256 of each file's SHA-256 by its path. */
export const ledgerSourcesHash = (root: string): string => sha256Jcs(Object.fromEntries(ledgerSourceFiles(root).map((file) => [file, sha256(join(root, file))])));

/** One hash over an engine build, its module and its data, wherever the two directories lie. What a start leaves behind is no part of it. */
export function buildHash(built: { module: string; data: string }): string {
  if (!existsSync(built.module)) throw new CampaignError("the native module is not installed");
  const files = (["data", "module"] as const).flatMap((part) =>
    readdirSync(built[part], { recursive: true, withFileTypes: true })
      .filter((e) => e.isFile() && !e.parentPath.includes("__pycache__"))
      .map((e) => join(e.parentPath, e.name))
      .map((file) => [`${part}/${relative(built[part], file)}`, sha256(file)]),
  );
  return sha256Jcs(Object.fromEntries(files));
}

/** The reviewed builds of one engine commit. */
export function reviewedBuilds(root: string, fork_commit: string): string[] {
  const list = JSON.parse(readFileSync(join(root, NATIVE_BUILDS_FILE), "utf8")) as { schema_version?: unknown; builds?: unknown };
  const ok = (row: unknown): row is { fork_commit: string; build_sha256: string } => {
    const r = row as Record<string, unknown> | null;
    return typeof r === "object" && r !== null && Object.keys(r).sort().join() === "build_sha256,fork_commit" && /^[0-9a-f]{40}$/.test(String(r.fork_commit)) && /^[0-9a-f]{64}$/.test(String(r.build_sha256));
  };
  if (list.schema_version !== 1 || !Array.isArray(list.builds) || !list.builds.every(ok)) throw new CampaignError(`${NATIVE_BUILDS_FILE} lists each build as a fork_commit and a build_sha256`);
  return list.builds.filter((b) => b.fork_commit === fork_commit).map((b) => b.build_sha256);
}

const OTHER_CODE = `other comparing code than this checkout's (${LEDGER_SOURCES_FILE})`;

/** Refuse a shard line that other comparing code wrote. */
export function assertComparingCode(lines: readonly CampaignLine[], sources_sha256: string | undefined): void {
  const other = lines.find((b) => b.source.sources_sha256 !== sources_sha256);
  if (other !== undefined) throw new CampaignError(`battle ${other.index} was recorded and compared by ${OTHER_CODE}: parts of different code are never put together`);
}

/** What the parts of a ledger were made with; refused when one comes from other code, or from a build that is neither the step's own nor reviewed. */
export function madeWith(lines: readonly CampaignLine[], here: { sources_sha256: string; own_build: string; reviewed: readonly string[]; own_plays: boolean }): MadeWith {
  assertComparingCode(lines, here.sources_sha256);
  const played = lines.filter((b): b is CampaignBattle => !isUnplayable(b));
  const other = played.find((b) => b.build_sha256 === undefined || (b.build_sha256 !== here.own_build && !here.reviewed.includes(b.build_sha256)));
  if (other !== undefined) throw new CampaignError(`battle ${other.index} was played by an engine build that is neither this checkout's nor a reviewed one (${NATIVE_BUILDS_FILE})`);
  const builds = new Set(played.map((b) => b.build_sha256 as string));
  if (here.own_plays) builds.add(here.own_build);
  return { sources_sha256: here.sources_sha256, builds: [...builds].sort() as MadeWith["builds"] };
}

/** The check of a new ledger before it is merged: it names this checkout's comparing code, and only reviewed builds. */
export function checkMadeWith(made: MadeWith | undefined, here: { sources_sha256: string; builds: readonly string[] }): void {
  if (made === undefined) throw new CampaignError("the ledger does not name what it was made with: a new ledger does");
  if (made.sources_sha256 !== here.sources_sha256) throw new CampaignError(`the ledger was made with ${OTHER_CODE}`);
  if (!made.builds.every((build) => here.builds.includes(build))) throw new CampaignError(`a part of the ledger was played by an engine build that is not a reviewed one (${NATIVE_BUILDS_FILE})`);
}
