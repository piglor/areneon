// The owner's delete of a run's results after a verified pull: see
// src/run-archive-delete.ts; the credentials come from the environment only.
import { R2ObjectStore } from "@areneon/object-store";
import { R2ObjectRemover } from "@areneon/object-store/remover";
import { runArchiveDeleteCli } from "../src/run-archive-delete.ts";

process.exitCode = await runArchiveDeleteCli(process.argv.slice(2), {
  env: process.env,
  openStore: (settings, layout) => new R2ObjectStore(settings, layout),
  openRemover: (settings, layout) => new R2ObjectRemover(settings, layout),
  out: (line) => process.stdout.write(`${line}\n`),
  err: (line) => process.stderr.write(`${line}\n`),
});
