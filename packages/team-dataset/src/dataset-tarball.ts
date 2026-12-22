// A published synthetic dataset (a Release asset, `<id>.tar.gz`) opened the way the native-campaign workflow opens it: the file's
// SHA-256 is checked against the pinned value before anything is read, only plain files of one top directory are accepted, and
// the manifest must say `synthetic`. Nothing is committed: the data stays in the directory the caller names.

import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

export class DatasetTarballError extends Error {
  override name = "DatasetTarballError";
}

const ENTRY = /^[A-Za-z0-9_][A-Za-z0-9._-]*$/;

/** Extract `tarball` into `outDir` and return the dataset directory `outDir/<id>`; refuse a file whose SHA-256 is not `sha256`, any other entry than `<id>/<plain file>`, and a manifest that is not synthetic. */
export function extractDatasetTarball(tarball: string, sha256: string, id: string, outDir: string): string {
  if (!/^[0-9a-f]{64}$/.test(sha256)) throw new DatasetTarballError("the pinned SHA-256 is 64 lower-case hexadecimal digits");
  if (createHash("sha256").update(readFileSync(tarball)).digest("hex") !== sha256) throw new DatasetTarballError("the tarball is not the pinned file (SHA-256 differs)");
  const names = execFileSync("tar", ["-tzf", tarball], { encoding: "utf8" }).split("\n").filter((line) => line !== "");
  const kinds = execFileSync("tar", ["-tvzf", tarball], { encoding: "utf8" }).split("\n").filter((line) => line !== "");
  if (kinds.some((line) => !/^[-d]/.test(line))) throw new DatasetTarballError("the tarball holds a link or special file");
  for (const name of names) {
    const rest = name.startsWith(`${id}/`) ? name.slice(id.length + 1) : name === `${id}/` ? "" : null;
    if (rest === null || (rest !== "" && !ENTRY.test(rest))) throw new DatasetTarballError("the tarball holds an unexpected entry");
  }
  mkdirSync(outDir, { recursive: true });
  execFileSync("tar", ["-xzf", tarball, "-C", outDir, "--no-same-owner", "--no-same-permissions"]);
  const dir = join(outDir, id);
  if ((JSON.parse(readFileSync(join(dir, "manifest.json"), "utf8")) as { data_class?: unknown }).data_class !== "synthetic") throw new DatasetTarballError("the dataset is not synthetic");
  return dir;
}
