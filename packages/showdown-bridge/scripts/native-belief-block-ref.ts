// The reference of the native closed-regime block at each request of a channel (the loop crate, `SeatRows::belief_sheet`): the
// TypeScript belief and `opponentSheet` over the shared reader's state at every request of the first closed-regime battles, both
// seats. A request that is a move request is `unserved` (the native belief leaves it to Showdown: the own trapping flags are read
// through the engine); every other request has the SHA-256 of the block's JCS. The Rust test replays the same channels through
// the loop's own reader and holds every outcome equal.
//
// Usage: node packages/showdown-bridge/scripts/native-belief-block-ref.ts [--check]
//   writes fixtures/native-loop/belief-blocks.json, or with --check fails when the committed file is not what this run gives.
import { readFileSync, writeFileSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { interpretChannel, shownSpecies } from "@areneon/public-state";
import type { UsagePrior } from "@areneon/schema/types/v1/usage-prior.ts";
import type { TeamVocabulary } from "@areneon/schema/types/v1/team-vocabulary.ts";
import type { BeliefConfig } from "@areneon/schema/types/v1/belief-config.ts";
import { digest } from "../../opponent-model/src/canonical.ts";
import { belief } from "../../opponent-model/src/belief.ts";
import { SHEET_K, opponentSheet, refusedSheet, sheetRefusalOf } from "../../opponent-model/src/sheet.ts";
import { closedSheetFiles } from "../src/closed-sheet-prior.ts";
import { loadRandomCorpus, type RandomBattleFile } from "../src/random-corpus.ts";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../../..");
const OUT = join(root, "fixtures/native-loop/belief-blocks.json");
const BATTLES = 4;
const active = JSON.parse(readFileSync(join(root, "config/regulation/active.json"), "utf8")) as { format_id: string };
const FORMAT = active.format_id;
const vocabularyFile = JSON.parse(readFileSync(join(root, "fixtures/showdown", FORMAT, "team-vocabulary.json"), "utf8")) as TeamVocabulary;
const vocabularyHash = (JSON.parse(readFileSync(join(root, "fixtures/showdown", FORMAT, "team-vocabulary.summary.json"), "utf8")) as { vocabulary_hash: string }).vocabulary_hash;
const vocabulary = { ...vocabularyFile, vocabulary_hash: vocabularyHash, shown_species: shownSpecies(FORMAT) };
const PRIOR_NAME = basename(closedSheetFiles(root, FORMAT).generator_prior_file);
const prior = JSON.parse(readFileSync(join(root, "config/opponent-model", FORMAT, PRIOR_NAME), "utf8")) as UsagePrior;
const CONFIG_NAME = "belief.v1.json";
const config = JSON.parse(readFileSync(join(root, "config/opponent-model", FORMAT, CONFIG_NAME), "utf8")) as BeliefConfig;
const BLOCK_HASH = "d".repeat(64);

type Outcome = { line: number; unserved: true } | { line: number; sha256: string; refusal: string | null };

/** The rule the native belief serves by: a move request (it has `active`, and is not a wait, a team preview or a forced switch) is left to Showdown. */
function isMoveRequest(text: string): boolean {
  const request = JSON.parse(text.slice("|request|".length)) as { active?: unknown; wait?: boolean; teamPreview?: boolean; forceSwitch?: unknown };
  return request.active !== undefined && request.wait !== true && request.teamPreview !== true && request.forceSwitch === undefined;
}

function reference(file: RandomBattleFile, player: "p1" | "p2"): { player: string; outcomes: Outcome[] } {
  const lines = file.channels[player].lines;
  const outcomes: Outcome[] = [];
  lines.forEach((text, line) => {
    if (!text.startsWith("|request|") || text.startsWith("|request|null")) return;
    if (isMoveRequest(text)) {
      outcomes.push({ line, unserved: true });
      return;
    }
    const run = interpretChannel(player, lines.slice(0, line + 1));
    const frame = run.frames[run.frames.length - 1];
    if (frame === undefined || frame.kind !== "request") throw new Error("the channel does not end in a request");
    const opponent = frame.state.opponent;
    try {
      const block = opponentSheet(belief({ prior, vocabulary, config, opponent, flags: run.flags }), opponent, BLOCK_HASH, SHEET_K);
      outcomes.push({ line, sha256: digest(block), refusal: null });
    } catch (error) {
      const code = sheetRefusalOf(error);
      if (code === null) throw error;
      outcomes.push({ line, sha256: digest(refusedSheet(opponent, code, BLOCK_HASH)), refusal: code });
    }
  });
  return { player, outcomes };
}

export function build(): unknown {
  return {
    prior: PRIOR_NAME,
    config: CONFIG_NAME,
    block_hash: BLOCK_HASH,
    battles: loadRandomCorpus()
      .slice(0, BATTLES)
      .map((file) => ({ id: file.id, seats: (["p1", "p2"] as const).map((player) => reference(file, player)) })),
  };
}

const text = `${JSON.stringify(build(), null, 1)}\n`;
if (process.argv.includes("--check")) {
  if (readFileSync(OUT, "utf8") !== text) {
    process.stderr.write("fixtures/native-loop/belief-blocks.json is not what the belief gives: regenerate it\n");
    process.exit(1);
  }
} else {
  writeFileSync(OUT, text);
}
