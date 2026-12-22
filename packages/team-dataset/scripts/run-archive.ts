// The results archive of a training run: see src/run-archive-cli.ts for the
// commands; the credentials come from the environment only.
import { setTimeout as sleep } from "node:timers/promises";
import { deleteIsDenied, R2ObjectStore } from "@areneon/object-store";
import { runArchiveCli } from "../src/run-archive-cli.ts";

process.exitCode = await runArchiveCli(process.argv.slice(2), {
  env: process.env,
  openStore: (settings, layout) => new R2ObjectStore(settings, layout),
  deleteIsDenied: (settings, key) => deleteIsDenied(settings, key),
  sleep: (ms) => sleep(ms),
  out: (line) => process.stdout.write(`${line}\n`),
  err: (line) => process.stderr.write(`${line}\n`),
});
