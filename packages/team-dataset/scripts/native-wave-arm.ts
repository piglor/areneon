// The command of the M-C arm (`throughput-bench.ts run --arm mc -- native-wave-arm.ts --native-wave --native-threads {threads} --arm-report {report} ...`):
// prepare the standing, play one generation on the native wave path and leave an ArmReport. See `src/throughput/wave-launcher.ts`.
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { UsageError } from "../src/throughput/errors.ts";
import { runWaveLauncher } from "../src/throughput/wave-launcher.ts";

try {
  await runWaveLauncher(process.argv.slice(2), {
    repoRoot: fileURLToPath(new URL("../../..", import.meta.url)),
    env: process.env,
    run: (command, args, env) => execFileSync(command, [...args], { env: { ...process.env, ...env }, encoding: "utf8" }),
  });
} catch (error) {
  console.error(`native-wave-arm: ${(error as Error).message}`);
  process.exit(error instanceof UsageError ? 2 : 1);
}
