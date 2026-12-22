// Write the features configuration of a run whose encoder reads `candidate_features`, for the inference service of its native generations:
//   node packages/team-dataset/scripts/native-features-config.ts --config RUN_CONFIG --ninjask-data DIR --out FILE [--pinned-processes N]
// then add `--features-config FILE` to the service command. DIR is the directory `make ninjask` writes the format exports under
// (`.tmp/ninjask/data`); N is how many pinned probe processes each worker may start (default 1; it changes no row).
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { parseArgs } from "node:util";
import { jcs, type Json, loadEngine, readTrainingRunConfig } from "@areneon/showdown-bridge";
import { nativeFeaturesConfig } from "../src/native-features-config.ts";

try {
  const text = { type: "string" } as const;
  const given = parseArgs({ options: { config: text, "ninjask-data": text, out: text, "pinned-processes": text }, strict: true }).values;
  const { config, out, "ninjask-data": data } = given;
  if (config === undefined || out === undefined || data === undefined) throw new Error("--config, --ninjask-data and --out are required");
  const run = readTrainingRunConfig(JSON.parse(readFileSync(config, "utf8")));
  const found = nativeFeaturesConfig(loadEngine(process.env.SHOWDOWN_DIR || undefined), run, resolve(data), Number(given["pinned-processes"] ?? "1"));
  writeFileSync(out, `${jcs(found as unknown as Json)}\n`);
} catch (error) {
  console.error(`native-features-config: ${(error as Error).message}`);
  process.exitCode = 1;
}
