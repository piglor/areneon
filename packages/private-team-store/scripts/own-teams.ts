// The owner's check and snapshot of their own teams. Run it yourself, in your own terminal; see docs/own-teams.md:
//   node packages/private-team-store/scripts/own-teams.ts check
//   node packages/private-team-store/scripts/own-teams.ts snapshot [--retire-missing]
import { fileURLToPath } from "node:url";
import { loadEngine } from "@areneon/showdown-bridge";
import { runOwnTeams } from "../src/own-teams-command.ts";

process.exitCode = await runOwnTeams(process.argv.slice(2), {
  loadEngine: () => loadEngine(),
  defaultPrivateDir: fileURLToPath(new URL("../../../private-data", import.meta.url)),
  print: (line) => process.stdout.write(`${line}\n`),
});
