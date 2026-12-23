// A push in a process of its own, for a test to kill: the real command, on a bucket that is a directory. It says on
// stdout what it is about to store, and the object with the number it is told to stop at is never stored: the upload
// hangs, and the test kills the process there.
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { type ObjectStore, ObjectStoreError } from "@areneon/object-store";
import { runArchiveCli } from "../src/run-archive-cli.ts";

export function directoryStore(dir: string, before: (key: string) => Promise<void> = () => Promise.resolve()): ObjectStore {
  const get = (key: string): Uint8Array | null => (existsSync(join(dir, key)) ? new Uint8Array(readFileSync(join(dir, key))) : null);
  return {
    putIfAbsent: async (key, body) => {
      await before(key);
      if (existsSync(join(dir, key))) throw new ObjectStoreError("exists");
      mkdirSync(dirname(join(dir, key)), { recursive: true });
      writeFileSync(join(dir, key), body);
    },
    get: (key) => Promise.resolve(get(key)),
    head: (key) => Promise.resolve(existsSync(join(dir, key)) ? { bytes: (get(key) as Uint8Array).byteLength } : null),
    list: (prefix) => Promise.resolve(existsSync(join(dir, prefix)) ? readdirSync(join(dir, prefix)).map((name) => prefix + name).sort() : []),
    overwriteCurrent: () => Promise.reject(new ObjectStoreError("denied")),
  };
}

if (import.meta.main) {
  const [bucket, runDir, name, stopAt] = process.argv.slice(2) as [string, string, string, string];
  let count = 0;
  const store = directoryStore(bucket, (key) => {
    process.stdout.write(`${key}\n`);
    return count++ === Number(stopAt) ? new Promise(() => setInterval(() => undefined, 1000)) : Promise.resolve();
  });
  const unwanted = (): never => {
    throw new Error("not used by a push");
  };
  process.exitCode = await runArchiveCli(["push", "--run-dir", runDir, "--bucket", name], {
    env: process.env, openStore: () => store, deleteIsDenied: () => Promise.resolve(true), provenance: unwanted, sheetConfig: unwanted, alive: unwanted, syntheticDataset: unwanted, syntheticTeams: unwanted, sleep: unwanted, out: () => undefined, err: (line) => process.stderr.write(`${line}\n`),
  });
}
