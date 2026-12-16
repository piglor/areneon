// One generation of A1 play for the Python training driver, for a run whose
// config names a team dataset (`team_dataset`); without one it plays the
// interim pool exactly as packages/showdown-bridge/scripts/play-generation.ts.
//   node packages/team-dataset/scripts/play-generation.ts --config … --generation N …
import { interimPoolSource, runGenerationCli, UsageError } from "@areneon/showdown-bridge";
import { beliefWorldsFactory } from "../src/damage-aware-worlds.ts";
import { createBeliefFeatures } from "../src/belief-features.ts";
import { progressSearchSetup } from "../src/progress-search-setup.ts";
import { nativeGenerationRunner } from "../src/native-run.ts";
import { datasetPoolSource } from "../src/loop-pool.ts";

try {
  process.exitCode = await runGenerationCli(process.argv.slice(2), console.log, datasetPoolSource(interimPoolSource), process.argv[1], beliefWorldsFactory, (context) => createBeliefFeatures(context), progressSearchSetup, nativeGenerationRunner);
} catch (error) {
  console.error(`play-generation: ${(error as Error).message}`);
  process.exitCode = error instanceof UsageError ? 2 : 1;
}
// A failed generation ends the process now: a game that was still running when it failed must not keep it (and its workers) alive (#1100).
// A session ends the same way: the generation an `end` request abandoned may still be running.
if ((process.exitCode !== 0 && process.exitCode !== undefined) || process.argv.includes("--session")) process.exit();
