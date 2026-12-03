// Regenerate the PlayerView reference cases (ADR-033 step A1):
//   node packages/showdown-bridge/scripts/native-player-view-cases.ts
// Writes fixtures/native-observation/player-view/cases.json; review the diff.
import { writeFileSync } from "node:fs";
import { buildPlayerViewCases, PLAYER_VIEW_CASES_FILE } from "../src/player-view-cases.ts";

const cases = await buildPlayerViewCases();
writeFileSync(PLAYER_VIEW_CASES_FILE, `${JSON.stringify({ data_class: "synthetic", cases }, null, 1)}\n`);
console.log(`wrote ${cases.length} cases`);
