// The engine comparison of a run on the owner's own teams, on a machine without their terminal. Do not run it by hand: `python -m
// scripts.compare_engines` starts it, after it has checked the owner's terminal or their start permit, and keeps its numbers for the run's start.
// By hand, in the owner's terminal, it is `compare-engines.ts`.
import { interimPoolSource } from "@areneon/showdown-bridge";
import { datasetPoolSource } from "@areneon/team-dataset";
import { comparisonMain } from "@areneon/team-dataset/native-training";
import { privateRunSource } from "../src/private-run-source.ts";

const argv = process.argv.slice(2);
process.exitCode = await comparisonMain(argv, {
  // It refuses an agent's session, and a config that is not in a private run directory, before it reads a team.
  source: () => privateRunSource(argv, datasetPoolSource(interimPoolSource)),
  owners: true,
  thread: new URL("../../team-dataset/scripts/compare-engines-thread.ts", import.meta.url),
});
