// The cold-start preflight of the M-C window: one short native run measures the cold fixed CPU and fails above a share of the plan's ceiling, so a
// window that would miss it is refused before it starts. See `src/throughput/cold-preflight.ts` and docs/training-run.md, "The M-C measurement window".
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { runColdPreflight } from "../src/throughput/cold-preflight.ts";
import { UsageError } from "../src/throughput/errors.ts";
import { GenerationRefusal } from "../src/throughput/generation-facts.ts";

try {
  const { code, text } = await runColdPreflight(process.argv.slice(2), {
    repoRoot: fileURLToPath(new URL("../../..", import.meta.url)),
    env: process.env,
    run: (command, args, env) => execFileSync(command, [...args], { env: { ...process.env, ...env }, encoding: "utf8" }),
  });
  process.stdout.write(text);
  process.exitCode = code;
} catch (error) {
  console.error(`mc-cold-preflight: ${(error as Error).message}`);
  process.exitCode = error instanceof UsageError || error instanceof GenerationRefusal ? 2 : 1;
}
