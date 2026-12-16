// The further game process a session test starts (`--game-processes 2`): the interim fixture pool. Not a test.
import { runGenerationCli, UsageError } from "../src/generation-cli.ts";
import { trainingTeamPool } from "../src/league-generation.ts";

try {
  process.exitCode = await runGenerationCli(process.argv.slice(2), console.log, (engine, config) => trainingTeamPool(engine, config.generation.excluded_abilities), process.argv[1]);
} catch (error) {
  console.error(`play-generation: ${(error as Error).message}`);
  process.exitCode = error instanceof UsageError ? 2 : 1;
}
if (process.exitCode !== 0 && process.exitCode !== undefined) process.exit();
