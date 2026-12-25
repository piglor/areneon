// Which machine goes on with a run: numbered claims in the results bucket, written once and only where nothing is stored.
//
// A machine claims the run before it pulls it, or at the first push of a run it began. It keeps its claim beside the run
// (`<run-dir>.claim.json`). The highest number holds. A machine that finds a higher one than its own has been replaced: its
// push ends with `superseded`, and the watchdog then stops the run. That is how a machine that was taken for lost, and was
// not, stops itself. A claim is no lock: two machines can both play for the moment between two looks, and what
// they stored is still decided by the chain of the archived generations, whose keys are written once.

import { randomBytes } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import { type ObjectStore, ObjectStoreError } from "@areneon/object-store";
import { readRunClaim, type RunClaim, runClaimBytes } from "@areneon/showdown-bridge";
import { type ArchivedRun, claimKey, claimsPrefix, indexesPrefix, RunArchiveError } from "./run-archive.ts";

/** This machine's own claim, beside the run: a copy of the stored record. */
export const claimFile = (runDir: string): string => `${runDir}.claim.json`;

function readClaim(run: ArchivedRun, bytes: Uint8Array, number?: number): RunClaim {
  let claim: RunClaim;
  try {
    claim = readRunClaim(JSON.parse(Buffer.from(bytes).toString("utf8")));
  } catch {
    throw new RunArchiveError("claim_invalid");
  }
  if (claim.run_key !== run.runKey || claim.run_config_hash !== run.configHash || (number !== undefined && claim.claim !== number)) throw new RunArchiveError("claim_invalid");
  return claim;
}

/** The highest number stored, 0 for none; refused when the numbers have a gap. */
async function newestClaim(store: ObjectStore, run: ArchivedRun): Promise<number> {
  const keys = await store.list(claimsPrefix(run.runKey));
  if (keys.some((key, at) => key !== claimKey(run.runKey, at + 1))) throw new RunArchiveError("claim_invalid");
  return keys.length;
}

/** Refuse when another machine has claimed the run after this one. */
export async function holdClaim(store: ObjectStore, run: ArchivedRun, claim: RunClaim): Promise<void> {
  const newest = await newestClaim(store, run);
  if (newest > claim.claim) throw new RunArchiveError("superseded");
  if (newest < claim.claim) throw new RunArchiveError("claim_invalid"); // what this machine stored is gone
}

/**
 * This machine's claim on the run: the one it has, if it still holds, or a new one. Only with `takeOverFor`, where the run is or
 * will be on this machine, is a run taken from the machine that has it: a push or a release from a mere copy must not end it.
 */
export async function takeClaim(store: ObjectStore, run: ArchivedRun, takeOverFor?: string): Promise<RunClaim> {
  const file = claimFile(takeOverFor ?? run.dir);
  const partial = `${file}.partial`;
  if (existsSync(file)) {
    const own = readClaim(run, readFileSync(file));
    await holdClaim(store, run, own);
    return own;
  }
  mkdirSync(dirname(file), { recursive: true });
  for (;;) {
    const newest = await newestClaim(store, run);
    if (newest > 0) {
      const stored = Buffer.from((await store.get(claimKey(run.runKey, newest))) ?? new Uint8Array());
      const held = readClaim(run, stored, newest); // of this very run
      if (existsSync(partial) && stored.equals(readFileSync(partial))) {
        renameSync(partial, file); // made here before, and its answer was lost
        return held;
      }
      if (takeOverFor === undefined) throw new RunArchiveError("not_claimed");
    }
    const generations = (await store.list(indexesPrefix(run.runKey))).length;
    const claim = readRunClaim({
      schema_version: 1,
      data_class: "synthetic",
      run_key: run.runKey,
      run_config_hash: run.configHash,
      claim: newest + 1,
      holder: randomBytes(16).toString("hex"),
      ...(generations === 0 ? {} : { from_generation: generations - 1 }),
    });
    const [key, bytes] = [claimKey(run.runKey, claim.claim), runClaimBytes(claim)];
    writeFileSync(partial, bytes, { flush: true }); // first: a machine that cannot keep a claim must not store one
    try {
      await store.putIfAbsent(key, bytes);
    } catch (error) {
      if (!(error instanceof ObjectStoreError) || error.code !== "exists") throw error;
      // Another machine was faster, or this write was made and its answer lost: the holder says which.
    }
    const there = await store.get(key);
    if (there === null) throw new RunArchiveError("claim_invalid");
    if (!Buffer.from(there).equals(bytes)) continue;
    renameSync(partial, file);
    return claim;
  }
}
