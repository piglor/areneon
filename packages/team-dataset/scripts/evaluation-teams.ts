// Generate the two evaluation datasets of `config/evaluation/sheet-policy-teams.json`, check them and print a report of hashes and counts:
//   node packages/team-dataset/scripts/evaluation-teams.ts --training DIR --out DIR [--config FILE] [--repeat]
// --training is the training dataset's directory (train-md-v1); --repeat generates each set twice and requires the same hash. The datasets stay in
// --out; nothing is uploaded and no team is printed.
import { readFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { loadEngine } from "@areneon/showdown-bridge";
import { EVALUATION_TEAMS_FILE, makeEvaluationTeams, readEvaluationTeams } from "../src/evaluation-teams.ts";

try {
  const { training, out, config, repeat } = parseArgs({ options: { training: { type: "string" }, out: { type: "string" }, config: { type: "string" }, repeat: { type: "boolean" } }, strict: true }).values;
  if (training === undefined || out === undefined) throw new Error("--training and --out are required");
  const file = readEvaluationTeams(JSON.parse(readFileSync(config ?? EVALUATION_TEAMS_FILE, "utf8")));
  const sets = makeEvaluationTeams({ engine: loadEngine(process.env.SHOWDOWN_DIR || undefined), config: file, training, out, repeat: repeat === true, log: (line) => console.error(line) });
  console.log(JSON.stringify({ training: file.training, sets }, null, 2));
} catch (error) {
  console.error(`evaluation-teams: ${(error as Error).message}`);
  process.exitCode = 1;
}
