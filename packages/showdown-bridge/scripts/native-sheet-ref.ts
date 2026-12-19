// The reference of the native open-sheet builder (crates/areneon-loop/src/sheet_open.rs): the TypeScript `sheetFromChannel`
// run over the committed open-regime corpus (both seats) and over closed-regime channels, at every move request of each
// channel. A file holds, per (battle, seat), the outcome at each request line: the SHA-256 of the JCS of the block it built, or the
// words of the builder's refusal; and the whole block at the last request. The Rust test replays the same channels through the
// loop's own reader and holds every outcome equal.
//
// Usage: node packages/showdown-bridge/scripts/native-sheet-ref.ts [--check]
//   writes fixtures/native-loop/open-sheet.json, or with --check fails when the committed file is not what this run gives.
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { type Json, jcs } from "../src/canonical-json.ts";
import { loadOpenSheetCorpus, OPEN_SHEET_FORMAT } from "../src/open-sheet-corpus.ts";
import { playerChannel } from "../src/player-channel.ts";
import { loadRandomCorpus, type RandomBattleFile } from "../src/random-corpus.ts";
import { SheetBuildError, sheetFromChannel } from "../src/sheet-builders.ts";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../../..");
const OUT = join(root, "fixtures/native-loop/open-sheet.json");
/** The closed-regime channels read as the canary: the first battles of the random corpus. */
const CLOSED_BATTLES = 2;

type Outcome = { line: number; sha256: string } | { line: number; refusal: string };

function reference(file: RandomBattleFile, player: "p1" | "p2", regime: "open" | "closed"): { player: string; outcomes: Outcome[]; last: unknown } {
  const log = file.channels[player];
  const outcomes: Outcome[] = [];
  let last: unknown = null;
  log.lines.forEach((text, line) => {
    if (!text.startsWith("|request|") || text.startsWith("|request|null")) return;
    const channel = playerChannel({ ...log, lines: log.lines.slice(0, line + 1) }, regime);
    try {
      const block = sheetFromChannel(channel, { team_sheets: "open" });
      outcomes.push({ line, sha256: createHash("sha256").update(jcs(block as unknown as Json)).digest("hex") });
      last = block;
    } catch (error) {
      if (!(error instanceof SheetBuildError)) throw error;
      outcomes.push({ line, refusal: error.message });
      last = null;
    }
  });
  return { player, outcomes, last };
}

export function build(): unknown {
  const group = (files: RandomBattleFile[], regime: "open" | "closed") =>
    files.map((file) => ({ id: file.id, seats: (["p1", "p2"] as const).map((player) => reference(file, player, regime)) }));
  return {
    format: OPEN_SHEET_FORMAT,
    open: group(loadOpenSheetCorpus(), "open"),
    closed: group(loadRandomCorpus().slice(0, CLOSED_BATTLES), "closed"),
  };
}

const text = `${JSON.stringify(build(), null, 1)}\n`;
if (process.argv.includes("--check")) {
  if (readFileSync(OUT, "utf8") !== text) {
    process.stderr.write("fixtures/native-loop/open-sheet.json is not what the builders give: regenerate it\n");
    process.exit(1);
  }
} else {
  writeFileSync(OUT, text);
}
