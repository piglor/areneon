// An engine-swap arm of the throughput comparison (#1533 part d; docs/architecture/native-battle.md): see `src/native-engine-arm-cli.ts`.
import { fileURLToPath } from "node:url";
import { ArmUsageError, runEngineArm } from "../src/native-engine-arm-cli.ts";

try {
  await runEngineArm(process.argv.slice(2), fileURLToPath(new URL("../../..", import.meta.url)));
} catch (error) {
  console.error(`engine-arm: ${(error as Error).message}`);
  process.exit(error instanceof ArmUsageError ? 2 : 1);
}
