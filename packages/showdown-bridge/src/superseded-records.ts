// The records kept as history after the Showdown pin bump (#1636). The encoder-rebind record under config/identity lists each
// (path, SHA-256 of its bytes, replacement): a record bound to the old engine data never reads against the current vocabulary,
// so a directory scan skips it. tests/scripts/test_verify_encoder_rebind.py holds each byte-identical.

import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const REPO_ROOT = fileURLToPath(new URL("../../../", import.meta.url));

/** The absolute paths of the superseded records of every committed encoder-rebind record. */
export function supersededRecords(): Set<string> {
  const dir = join(REPO_ROOT, "config", "identity");
  const out = new Set<string>();
  if (!existsSync(dir)) return out;
  for (const file of readdirSync(dir).filter((f) => /^encoder-rebind-.*\.json$/.test(f))) {
    const record = JSON.parse(readFileSync(join(dir, file), "utf8")) as { superseded: { path: string }[] };
    for (const entry of record.superseded) out.add(resolve(REPO_ROOT, entry.path));
  }
  return out;
}
