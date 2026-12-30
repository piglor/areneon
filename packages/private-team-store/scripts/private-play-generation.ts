// One generation of a run on the owner's own teams (`private_pool`). Do not run it by hand: `python -m areneon_ml.loop run` starts it, after
// it has checked the owner's terminal and that the run directory is a private one. It is the dataset loop's script with the owner's teams in the
// pool. The driver keeps what is written to stderr out of the terminal.
import { interimPoolSource, runGenerationCli, UsageError } from "@areneon/showdown-bridge";
import { beliefWorldsFactory, createBeliefFeatures, datasetPoolSource, progressSearchSetup } from "@areneon/team-dataset";
import { nativeGenerationRunner } from "@areneon/team-dataset/native-training";
import { privateRunSource } from "../src/private-run-source.ts";

try {
  const source = await privateRunSource(process.argv.slice(2), datasetPoolSource(interimPoolSource));
  process.exitCode = await runGenerationCli(process.argv.slice(2), console.log, source, process.argv[1], beliefWorldsFactory, (context) => createBeliefFeatures(context), progressSearchSetup, nativeGenerationRunner);
} catch (error) {
  console.error(`play-generation: ${(error as Error).message}`);
  process.exitCode = error instanceof UsageError ? 2 : 1;
}
// As in the dataset loop's script: a failed generation, and a session, ends the process now.
if ((process.exitCode !== 0 && process.exitCode !== undefined) || process.argv.includes("--session")) process.exit();
