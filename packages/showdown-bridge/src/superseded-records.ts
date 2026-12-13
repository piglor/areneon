// The records kept as history after the Showdown pin bump (#1636), listed in config/identity/superseded-records.json: each
// (path, SHA-256 of its bytes, replacement or null). A record bound to the old engine data never reads against the current
// vocabulary, so a directory scan skips it. The list is its own committed file, independent of the encoder-rebind record and
// of its approval. tests/scripts/test_verify_encoder_rebind.py holds each byte-identical.

import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const REPO_ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const FILE = join(REPO_ROOT, "config", "identity", "superseded-records.json");

export class SupersededRecordsError extends Error {}

/** The absolute paths of the superseded records. A list that is not `{schema_version: 1, records: [{path, sha256, replaced_by}]}` is refused. */
export function supersededRecords(file: string = FILE): Set<string> {
  const list = JSON.parse(readFileSync(file, "utf8")) as { schema_version?: unknown; records?: unknown };
  if (list.schema_version !== 1 || !Array.isArray(list.records)) throw new SupersededRecordsError("the superseded-records list is not a version 1 list");
  return new Set(
    list.records.map((entry: { path?: unknown }) => {
      if (typeof entry.path !== "string") throw new SupersededRecordsError("a superseded record names no path");
      return resolve(REPO_ROOT, entry.path);
    }),
  );
}
