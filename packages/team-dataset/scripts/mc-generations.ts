// One run of the M-C window of generations: one `play-generation.ts --session` process plays the plan's generations for one arm and setting, and the
// launcher measures each from the process tree. See `src/throughput/generation-launcher.ts` and docs/training-run.md, "The M-C measurement window".
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { UsageError } from "../src/throughput/errors.ts";
import { GenerationRefusal } from "../src/throughput/generation-facts.ts";
import { runGenerationLauncher } from "../src/throughput/generation-launcher.ts";

try {
  const { outcome, path } = await runGenerationLauncher(process.argv.slice(2), {
    repoRoot: fileURLToPath(new URL("../../..", import.meta.url)),
    env: process.env,
    run: (command, args, env) => execFileSync(command, [...args], { env: { ...process.env, ...env }, encoding: "utf8" }),
  });
  console.log(outcome.status === "ok" ? `mc-generations: ${outcome.run.run_id}: ${outcome.run.generations.length} generations, record ${path}` : `mc-generations: ${outcome.run_id}: void (${outcome.reason}), record ${path}`);
  process.exitCode = outcome.status === "ok" ? 0 : 1;
} catch (error) {
  console.error(`mc-generations: ${(error as Error).message}`);
  process.exitCode = error instanceof UsageError || error instanceof GenerationRefusal ? 2 : 1;
}
