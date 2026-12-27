// Compares the installed native engine with the pinned Showdown on the public training teams of a run (docs/public-teams.md):
//   node packages/team-dataset/scripts/compare-engines.ts --config CONFIG.json --ledger LEDGER.jsonl [--battles 10000] [--processes 4]
// The native module is named by ARENEON_NINJASK_PYTHON, ARENEON_NINJASK_PYTHONPATH and ARENEON_NINJASK_DATA, as for a run.
// Prints counts only. Exit 1 when a battle differs, 2 when the comparison could not be made.
import { interimPoolSource } from "@areneon/showdown-bridge";
import { comparisonMain } from "../src/engine-comparison-command.ts";
import { datasetPoolSource } from "../src/loop-pool.ts";

process.exitCode = await comparisonMain(process.argv.slice(2), { source: () => Promise.resolve(datasetPoolSource(interimPoolSource)), owners: false, thread: new URL("./compare-engines-thread.ts", import.meta.url) });
