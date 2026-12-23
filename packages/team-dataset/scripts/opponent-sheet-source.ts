// Print the `opponent_sheet` encoder option a run config needs at this checkout, as one JSON line:
//   node packages/team-dataset/scripts/opponent-sheet-source.ts
import { jcs, type Json, loadEngine } from "@areneon/showdown-bridge";
import { opponentSheetSource } from "../src/opponent-sheet-source.ts";

console.log(jcs(opponentSheetSource(loadEngine(process.env.SHOWDOWN_DIR || undefined)) as unknown as Json));
