// The share of a feature set's probe queries that a committed probe ledger admits (`src/differential-native-share.ts`):
//
//   node packages/team-dataset/scripts/differential-native-share.ts --ledger LEDGER.jsonl [--set probe-damage/1] [--battles N]
//                                                                   [--pool fixtures|dataset:DIR --seed WORD]
//
// Without --pool the battles are the first N of the committed random corpus. With --pool they are N scripted battles drawn from that pool
// with --seed, which must not be a fresh corpus's seed: a share read on the battles a ledger was built from says nothing about others.
// The battles are open-sheet ones for `probe-damage-sheet/1` (it needs --pool: the committed corpus is closed) and closed ones otherwise.
// Prints one JSON object. The pinned probe answers every query, about 2 ms each, so 300 battles take some minutes.
import { readFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { readAdmissionLines } from "@areneon/differential";
import { ACTIVE_FORMAT, ACTIVE_OPEN_FORMAT, isFeatureSetId, loadEngine, recordBattleTrace } from "@areneon/showdown-bridge";
import { freshSpec } from "../src/differential-battle.ts";
import { COMMITTED_CORPORA, corpusBattles, harnessConfigs } from "../src/differential-mechanics.ts";
import { SHEET_FEATURE_SET } from "../src/differential-native.ts";
import { freshPool } from "../src/differential-native-fresh.ts";
import { measureShare } from "../src/differential-native-share.ts";

const { values } = parseArgs({ options: { ledger: { type: "string" }, set: { type: "string", default: "probe-damage/1" }, battles: { type: "string", default: "40" }, pool: { type: "string" }, seed: { type: "string" } } });
const count = Number(values.battles);
if (values.ledger === undefined || !isFeatureSetId(values.set) || !Number.isSafeInteger(count) || count < 1 || (values.pool === undefined) !== (values.seed === undefined)) {
  console.error("differential-native-share: --ledger FILE [--set SET] [--battles N] [--pool fixtures|dataset:DIR --seed WORD]");
  process.exit(2);
}
const sheets = values.set === SHEET_FEATURE_SET ? "open" : "closed";
if (sheets === "open" && values.pool === undefined) {
  console.error("differential-native-share: probe-damage-sheet/1 is measured on open-sheet battles: give --pool and --seed");
  process.exit(2);
}
const engine = loadEngine();
const ledger = readAdmissionLines(readFileSync(values.ledger, "utf8"), { showdown_commit: engine.commit });
let battles: Parameters<typeof measureShare>[3];
if (values.pool === undefined) {
  battles = corpusBattles((COMMITTED_CORPORA[0] as { dir: string }).dir, count);
} else {
  const pool = freshPool(engine, ACTIVE_FORMAT, values.pool);
  const drawn = [];
  for (let i = 0; i < count; i++) {
    const spec = freshSpec(values.seed as string, pool, i, sheets === "open" ? ACTIVE_OPEN_FORMAT : ACTIVE_FORMAT, 100);
    const { record } = await recordBattleTrace(engine, spec);
    drawn.push({ teams: spec.teams, channels: { p1: { lines: record.channels.p1 }, p2: { lines: record.channels.p2 } } });
  }
  battles = drawn as never;
}
console.log(JSON.stringify(measureShare(engine, harnessConfigs(engine, ACTIVE_FORMAT), ledger, battles, values.set, 25, sheets), null, 1));
