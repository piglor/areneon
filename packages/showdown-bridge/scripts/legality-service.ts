// The long-lived legality service of the native observation path (ADR-033 section 5, step A4):
//   node packages/showdown-bridge/scripts/legality-service.ts [--format <id>]
// Reads one JSON request per line on stdin and writes one JSON response per line on stdout, in order (see
// `src/legality-service.ts`). It answers `validateSet`, `exportPaste` and the `importPaste` round trip on the pinned engine.
import { createInterface } from "node:readline";
import { loadEngine } from "../src/engine.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { runLegalityService } from "../src/legality-service.ts";

const args = process.argv.slice(2);
let format: string = GOLDEN_FORMAT;
if (args.length > 0) {
  if (args.length !== 2 || args[0] !== "--format" || args[1] === undefined || args[1] === "") {
    console.error("usage: legality-service.ts [--format <id>]");
    process.exit(2);
  }
  format = args[1];
}
const engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
await runLegalityService(engine, format, createInterface({ input: process.stdin, crlfDelay: Infinity }), (line) => void process.stdout.write(line));
