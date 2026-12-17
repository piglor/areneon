// The history-facts gate fixtures of the native observation path (ADR-033 step A2b):
//   node packages/showdown-bridge/scripts/native-history-gate.ts
// Writes fixtures/native-observation/history-facts/data.json (the reviewed engine data the reference takes) and
// expected.json (the SHA-256 of the JCS bytes of each record the reference gives, for every channel of every channel
// corpus and both seats). The Rust test recomputes the records from the same data and channels and compares the digests,
// so the comparison runs without Node; test/native-history-gate.test.ts holds these files equal to a fresh reference run.
import { ACTIVE_FORMAT } from "../src/active-regulation.ts";
import { createHash } from "node:crypto";
import { readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { jcs, type Json } from "../src/canonical-json.ts";
import { goldenHistoryFactsData } from "../src/history-facts-data.ts";
import { historyRecords, readBattle } from "./native-observation-ref.ts";

export const GATE_DIR = join(import.meta.dirname, "..", "..", "..", "fixtures", "native-observation", "history-facts");
const FORMAT_DIR = join(import.meta.dirname, "..", "..", "..", "fixtures", "showdown", ACTIVE_FORMAT);
/** The channel corpora (the harness's `Kind::Channels`): directory and whether the files are `b<N>.json` or `battle.json`. */
const CORPORA: readonly [string, boolean][] = [["random", true], ["unavailable", true], ["illusion", false], ["transform", false], ["baton-pass", false], ["fling", false], ["revival", false], ["search-fidelity", true]];

export type Expected = Record<string, [number, string][]>;

export function buildHistoryGate(): { data: unknown; expected: Expected } {
  const expected: Expected = {};
  for (const [dir, numbered] of CORPORA) {
    const names = readdirSync(join(FORMAT_DIR, dir)).filter((n) => (numbered ? /^b\d+\.json$/.test(n) : n === "battle.json")).sort();
    for (const name of names) {
      const file = `fixtures/showdown/${ACTIVE_FORMAT}/${dir}/${name}`;
      for (const seat of ["p1", "p2"]) {
        const { lines } = readBattle({ view: "history-facts", root: join(import.meta.dirname, "..", "..", ".."), corpus: dir, file, seat });
        expected[`${file}|${seat}`] = [...historyRecords(seat, lines)].map((r) => [r.index, createHash("sha256").update(jcs(r as unknown as Json)).digest("hex")]);
      }
    }
  }
  // Hand-written channels that reach the reference's branches the corpora never do (both seats read the same lines).
  const casesDir = join(GATE_DIR, "cases");
  for (const name of readdirSync(casesDir).filter((n) => n.endsWith(".json")).sort()) {
    const file = `fixtures/native-observation/history-facts/cases/${name}`;
    for (const seat of ["p1", "p2"]) {
      const { lines } = readBattle({ view: "history-facts", root: join(import.meta.dirname, "..", "..", ".."), corpus: "cases", file, seat });
      expected[`${file}|${seat}`] = [...historyRecords(seat, lines)].map((r) => [r.index, createHash("sha256").update(jcs(r as unknown as Json)).digest("hex")]);
    }
  }
  return { data: JSON.parse(JSON.stringify(goldenHistoryFactsData())), expected };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const { data, expected } = buildHistoryGate();
  writeFileSync(join(GATE_DIR, "data.json"), `${JSON.stringify(data, null, 1)}\n`);
  writeFileSync(join(GATE_DIR, "expected.json"), `${JSON.stringify({ data_class: "synthetic", records: expected })}\n`);
  console.log(`wrote ${Object.keys(expected).length} jobs`);
}
