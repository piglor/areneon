// Writes the training teams of a run on the owner's own teams into one private file, for a machine that must not hold the held-out ones
// (docs/own-teams.md): node packages/private-team-store/scripts/training-teams.ts --config CONFIG.json
// It asks for the owner's terminal, or their permission for agents, before it reads a team, and prints counts and hashes only. The config lies in the run's private directory.
import { AGENTS_WITH_OWN_TEAMS, assertOwnerSession } from "@areneon/showdown-bridge";
import { trainingTeamsMain } from "@areneon/team-dataset";
import { ownTrainingTeams } from "../src/private-run-source.ts";

process.exitCode = await trainingTeamsMain(process.argv.slice(2), {
  source: (asked) => {
    assertOwnerSession(undefined, AGENTS_WITH_OWN_TEAMS);
    return ownTrainingTeams(asked);
  },
  owners: true,
});
