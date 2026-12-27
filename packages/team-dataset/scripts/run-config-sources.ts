// Print a run config with the hashes of this checkout's sources in place of the placeholders (src/run-config-sources.ts):
//   node packages/team-dataset/scripts/run-config-sources.ts --config FILE > my-run.json
import { readFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { loadEngine } from "@areneon/showdown-bridge";
import { withSourceHashes } from "../src/run-config-sources.ts";

const { config } = parseArgs({ options: { config: { type: "string" } }, strict: true }).values;
if (config === undefined) throw new Error("--config is required");
console.log(JSON.stringify(withSourceHashes(loadEngine(process.env.SHOWDOWN_DIR || undefined), JSON.parse(readFileSync(config, "utf8"))), null, 2));
