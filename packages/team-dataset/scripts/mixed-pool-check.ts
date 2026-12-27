// How much of a run with public teams the native engine will play, before any machine is rented (docs/public-teams.md):
//   node packages/team-dataset/scripts/mixed-pool-check.ts --config CONFIG.json --ledger LEDGER.jsonl [--min-native-ppm 990000]
// Prints counts only. Exit 1 when the native share is below the least one, 2 for a usage or input error.
import { readFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { loadEngine } from "@areneon/showdown-bridge";
import { mixedPoolCommand } from "../src/mixed-pool-command.ts";

try {
  const { values } = parseArgs({ options: { config: { type: "string" }, ledger: { type: "string" }, "min-native-ppm": { type: "string", default: "990000" } } });
  const least = Number(values["min-native-ppm"]);
  if (values.config === undefined || values.ledger === undefined || !Number.isInteger(least) || least < 0 || least > 1_000_000) throw new Error("--config FILE --ledger FILE [--min-native-ppm 0..1000000]");
  const result = mixedPoolCommand({ config: JSON.parse(readFileSync(values.config, "utf8")), ledger: readFileSync(values.ledger, "utf8"), engine: loadEngine(), today: new Date().toISOString().slice(0, 10) });
  console.log(JSON.stringify(result, null, 2));
  if (result.native_share_ppm < least) {
    console.error(`mixed-pool-check: the native engine would play ${result.native_share_ppm} of 1000000 games, fewer than ${least}`);
    process.exitCode = 1;
  }
} catch (error) {
  console.error(`mixed-pool-check: ${(error as Error).message}`);
  process.exitCode = 2;
}
