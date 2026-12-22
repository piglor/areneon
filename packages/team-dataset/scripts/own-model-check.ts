// The training loop's driver asks what a difference in the check with the run's own model revokes and taints (`../src/own-model-check.ts`):
//   node packages/team-dataset/scripts/own-model-check.ts --state FILE --result FILE --at SECONDS
import { ownModelCheckCommand } from "../src/own-model-check.ts";

process.stdout.write(ownModelCheckCommand(process.argv.slice(2)));
