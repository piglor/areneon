// The Node child of `python -m areneon_ml.loop public-test` (docs/public-teams.md). Do not run it by hand: the Python command verifies the run
// directories. It reads one JSON request from stdin and prints one JSON line of counts; a failure is one line on stderr.
import { readFileSync } from "node:fs";
import { createBeliefFeatures } from "../src/belief-features.ts";
import { beliefWorldsFactory } from "../src/damage-aware-worlds.ts";
import { playPublicTest, publicTestFailure, type PublicTestRequest } from "../src/public-team-test.ts";

try {
  const request = JSON.parse(readFileSync(0, "utf8")) as PublicTestRequest;
  console.log(JSON.stringify(await playPublicTest(request, { belief_worlds: beliefWorldsFactory, belief_features: (context) => createBeliefFeatures(context) })));
} catch (error) {
  console.error(publicTestFailure(error));
  process.exitCode = 1;
}
