// What a run config says of the owner's training teams without telling them: SHA-256 over a secret salt and the sorted canonical hashes of the
// active teams that are not held out. The salt is made once and stays in the owner's `private-data/pool-salt`: without it, somebody who
// guesses a team could test the guess against the config.

import { randomBytes } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { type PrivateTeamRecord, recordHash, writePrivateFile } from "@areneon/showdown-bridge";
import { PrivatePoolRefusal } from "./private-pool.ts";

const SALT_FILE = "pool-salt";

export function readPoolSalt(privateDir: string): string {
  let salt = "";
  try {
    salt = readFileSync(join(privateDir, SALT_FILE), "utf8").trim();
  } catch {
    // the refusal below
  }
  if (!/^[0-9a-f]{64}$/.test(salt)) throw new PrivatePoolRefusal("salt_unreadable");
  return salt;
}

/** The salt of `privateDir`, made (mode 0600) when there is none yet. */
export function ensurePoolSalt(privateDir: string): string {
  if (!existsSync(join(privateDir, SALT_FILE))) writePrivateFile(privateDir, SALT_FILE, `${randomBytes(32).toString("hex")}\n`);
  return readPoolSalt(privateDir);
}

export const poolCommitment = (salt: string, records: readonly PrivateTeamRecord[]): string =>
  recordHash({ salt, teams: records.filter((record) => record.status === "active" && !record.holdout).map((record) => record.canonical_team_hash).sort() });
