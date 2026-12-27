// Writes the public training teams of a run into one private file, for a machine that must not hold the held-out ones (docs/public-teams.md):
//   node packages/team-dataset/scripts/training-teams.ts --config CONFIG.json
// Prints counts and hashes only. Exit 2 when no file was made.
import { interimPoolSource } from "@areneon/showdown-bridge";
import { publicTrainingTeams, trainingTeamsMain } from "../src/training-teams-command.ts";

process.exitCode = await trainingTeamsMain(process.argv.slice(2), { source: publicTrainingTeams(interimPoolSource), owners: false });
