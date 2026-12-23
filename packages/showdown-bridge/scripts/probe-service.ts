// The pinned mechanics probe as a line service (ADR-032 step L4b-2b-ii, #1588): one line of JSON in per probe query (the
// `MechanicsQuery.query` object), one line of JSON out (`serveLine`). The native loop's `LineTransport` starts it for the queries the
// native probe does not answer. Reads nothing but the pinned engine, the committed mechanics config and the rules snapshot; a query that
// does not parse ends the process (nothing is guessed). SHOWDOWN_DIR points at a built checkout.
//
//   node packages/showdown-bridge/scripts/probe-service.ts [--format <format>] [--whole]
//
// --whole: the replies the native feature rows read (the whole answer) in place of the scorer's.
import { createInterface } from "node:readline";
import { loadEngine } from "../src/engine.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { loadMechanicsConfig } from "../src/mechanics-config.ts";
import { serveLine } from "../src/probe-service.ts";
import { loadRulesSnapshot } from "../src/rules-load.ts";

const at = process.argv.indexOf("--format");
const format = at >= 0 ? (process.argv[at + 1] ?? GOLDEN_FORMAT) : GOLDEN_FORMAT;
const engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
const options = { context: { engine, config: loadMechanicsConfig(format), snapshot: loadRulesSnapshot(engine.commit) }, format_id: format, data_class: "synthetic", replies: process.argv.includes("--whole") ? "whole" : "scorer" } as const;
for await (const line of createInterface({ input: process.stdin })) {
  if (line === "") continue;
  process.stdout.write(`${serveLine(options, line)}\n`);
}
