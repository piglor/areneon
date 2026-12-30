// The owner's own form of the engine comparison (docs/own-teams.md): their training teams and the public ones a run names, on the native engine
// and on Showdown. It takes the arguments of the script for public teams; the config lies in the run's private directory.
// It asks for the owner's terminal before it reads anything, and prints counts only.
import { assertOwnerSession, interimPoolSource } from "@areneon/showdown-bridge";
import { datasetPoolSource } from "@areneon/team-dataset";
import { comparisonMain } from "@areneon/team-dataset/native-training";
import { privateRunSource } from "../src/private-run-source.ts";

const argv = process.argv.slice(2);
process.exitCode = await comparisonMain(argv, {
  source: () => {
    assertOwnerSession();
    return privateRunSource(argv, datasetPoolSource(interimPoolSource));
  },
  owners: true,
  thread: new URL("../../team-dataset/scripts/compare-engines-thread.ts", import.meta.url),
});
