// Write the sheet configuration of a run whose encoder reads `opponent_sheet`, for the inference service of its native generations:
//   node packages/team-dataset/scripts/native-sheet-config.ts --config RUN_CONFIG --out FILE
// then add `--sheet-config FILE` (and `--open-dex`, for a run with `sheet_regimes`) to the service command.
import { readFileSync, writeFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { jcs, type Json, loadEngine, readTrainingRunConfig } from "@areneon/showdown-bridge";
import { nativeSheetConfig } from "../src/native-sheet-config.ts";

try {
  const { config, out } = parseArgs({ options: { config: { type: "string" }, out: { type: "string" } }, strict: true }).values;
  if (config === undefined || out === undefined) throw new Error("--config and --out are required");
  const found = nativeSheetConfig(loadEngine(process.env.SHOWDOWN_DIR || undefined), readTrainingRunConfig(JSON.parse(readFileSync(config, "utf8"))));
  writeFileSync(out, `${jcs(found as unknown as Json)}\n`);
} catch (error) {
  console.error(`native-sheet-config: ${(error as Error).message}`);
  process.exitCode = 1;
}
