// The results archive of a training run: see src/run-archive-cli.ts for the
// commands; the credentials come from the environment only.
import { execFileSync } from "node:child_process";
import { setTimeout as sleep } from "node:timers/promises";
import { deleteIsDenied, R2ObjectStore } from "@areneon/object-store";
import { jcs, type Json, loadEngine } from "@areneon/showdown-bridge";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { datasetTeamPool } from "../src/loop-pool.ts";
import { nativeSheetConfig } from "../src/native-sheet-config.ts";
import { runArchiveCli } from "../src/run-archive-cli.ts";

process.exitCode = await runArchiveCli(process.argv.slice(2), {
  env: process.env,
  openStore: (settings, layout) => new R2ObjectStore(settings, layout),
  deleteIsDenied: (settings, key) => deleteIsDenied(settings, key),
  // The checked run is data and the program is ours; it needs no credential, so it gets none.
  provenance: (python, runDir, outDir) =>
    void execFileSync(python, ["-m", "areneon_ml.loop", "provenance", "--run-dir", runDir, "--out", outDir], {
      env: Object.fromEntries(Object.entries(process.env).filter(([name]) => !name.startsWith("AWS_"))),
      stdio: ["ignore", "ignore", "inherit"],
    }),
  sheetConfig: (config) => `${jcs(nativeSheetConfig(loadEngine(process.env.SHOWDOWN_DIR || undefined), config) as unknown as Json)}\n`,
  syntheticTeams: (config) => new Set(datasetTeamPool(loadEngine(process.env.SHOWDOWN_DIR || undefined), config).hashes),
  syntheticDataset: (dir, formatId) => verifiedDatasetHash(loadEngine(process.env.SHOWDOWN_DIR || undefined), dir, formatId),
  alive: (pid) => {
    try {
      return process.kill(pid, 0);
    } catch (error) {
      return (error as NodeJS.ErrnoException).code === "EPERM"; // there, and another user's
    }
  },
  sleep: (ms) => sleep(ms),
  out: (line) => process.stdout.write(`${line}\n`),
  err: (line) => process.stderr.write(`${line}\n`),
});
