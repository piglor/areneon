// Write the lists of the native campaign's targeted battles from the pinned engine: node packages/team-dataset/scripts/export-targeted-list.ts
import { writeFileSync } from "node:fs";
import { loadEngine } from "@areneon/showdown-bridge";
import { deriveTargetedList, TARGETED_LIST_FILE, targetedListText } from "../src/differential-targeted-list.ts";

writeFileSync(TARGETED_LIST_FILE, targetedListText(deriveTargetedList(loadEngine(process.env.SHOWDOWN_DIR || undefined))));
