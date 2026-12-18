// The committed synthetic team fixtures of one format (`fixtures/teams/<format>/`): its pastes, its manifest and its
// datasets. The format is always an argument, so a reader names the format it reads and nothing here follows the
// active regulation. Imports Node built-ins and the manifest types only.

import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import type { Engine, PokemonSet } from "./engine.ts";
import type { TeamFixtureManifest } from "./golden.ts";
import { teamHash } from "./team-class.ts";
import { importPaste } from "./teams.ts";

export class TeamFixturesError extends Error {
  override name = "TeamFixturesError";
}

export const TEAM_FIXTURES_ROOT = fileURLToPath(new URL("../../../fixtures/teams", import.meta.url));

const FORMAT_ID = /^[a-z0-9]{1,64}$/;
const PLAIN_NAME = /^[A-Za-z0-9][A-Za-z0-9._-]*$/;

export interface TeamFixtures {
  format_id: string;
  /** The directory of the format's fixtures. */
  dir: string;
  /** The paste files there are, sorted. */
  files(): string[];
  /** The text of one paste (or any other plain file of the directory). */
  paste(file: string): string;
  /** The manifest of the pastes. */
  manifest(): TeamFixtureManifest;
  /** The hashes of the synthetic teams there are: `golden` (named by the caller) and every paste of the format. */
  syntheticHashes(engine: Engine, golden: PokemonSet[]): Set<string>;
  /** The directory of one committed dataset. */
  datasetDir(name: string): string;
}

const plain = (name: string, what: string): string => {
  if (typeof name !== "string" || !PLAIN_NAME.test(name) || name.includes("..")) throw new TeamFixturesError(`the ${what} is not a plain name`);
  return name;
};

/** The fixtures of `formatId` under `root`; there is no default format, and a format with no directory is refused. */
export function teamFixtures(formatId: string, root: string = TEAM_FIXTURES_ROOT): TeamFixtures {
  if (typeof formatId !== "string" || !FORMAT_ID.test(formatId)) throw new TeamFixturesError("the format id is not a plain id");
  const dir = join(root, formatId);
  if (!existsSync(dir)) throw new TeamFixturesError("the format has no team fixtures");
  const files = (): string[] => readdirSync(dir).filter((file) => file.endsWith(".txt")).sort();
  return {
    format_id: formatId,
    dir,
    files,
    paste: (file) => readFileSync(join(dir, plain(file, "file name")), "utf8"),
    syntheticHashes: (engine, golden) => new Set([golden, ...files().map((file) => importPaste(engine, readFileSync(join(dir, file), "utf8")))].map(teamHash)),
    manifest: () => JSON.parse(readFileSync(join(dir, "manifest.json"), "utf8")) as TeamFixtureManifest,
    datasetDir: (name) => join(dir, "datasets", plain(name, "dataset name")),
  };
}
