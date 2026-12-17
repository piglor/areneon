// The public-view gate fixtures of the native observation path (ADR-033 step A2d):
//   node packages/showdown-bridge/scripts/native-public-gate.ts
// Writes fixtures/native-observation/public-view/data.json (the reviewed data the reference's wrapper adds: the committed
// volatile-copy table) and expected.json (the SHA-256 of the JCS bytes of each record the reference gives, for every
// channel of every channel corpus and both seats, and for the hand-written cases). A record is the interpreter's frame
// after a `|request|` line, with the flags so far, and one at the end of the channel (`publicRecords`). The Rust test
// recomputes the records from the same data and channels and compares the digests, so the comparison runs without Node;
// test/native-public-gate.test.ts holds these files equal to a fresh reference run.
import { ACTIVE_FORMAT } from "../src/active-regulation.ts";
import { createHash } from "node:crypto";
import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { onlyVolatileCopy, type PublicDex } from "@areneon/public-state";
import { jcs, type Json } from "../src/canonical-json.ts";
import { OBJECT_PROTOTYPE_NAMES, publicRecords, readBattle } from "./native-observation-ref.ts";

const ROOT = join(import.meta.dirname, "..", "..", "..");
export const GATE_DIR = join(ROOT, "fixtures", "native-observation", "public-view");
const FORMAT_DIR = join(ROOT, "fixtures", "showdown", ACTIVE_FORMAT);
/** The channel corpora (the harness's `Kind::Channels`): directory and whether the files are `b<N>.json` or `battle.json`. */
const CORPORA: readonly [string, boolean][] = [["random", true], ["unavailable", true], ["illusion", false], ["transform", false], ["baton-pass", false], ["fling", false], ["revival", false], ["search-fidelity", true]];

export type Expected = Record<string, [number, string][]>;

interface CaseFile {
  data_class: string;
  channels: Record<string, { lines: string[] } | undefined>;
  /** The reference's `dex` of the case, over the committed volatile-copy table. */
  dex?: PublicDex;
  /** The case reads the raw interpreter: nothing is added to its dex. */
  raw?: boolean;
  /** A record after every line, not only at the requests and the end. */
  every_line?: boolean;
}

const digest = (record: unknown): string => createHash("sha256").update(jcs(record as Json)).digest("hex");

export function buildPublicGate(): { data: unknown; expected: Expected } {
  const expected: Expected = {};
  for (const [dir, numbered] of CORPORA) {
    const names = readdirSync(join(FORMAT_DIR, dir)).filter((n) => (numbered ? /^b\d+\.json$/.test(n) : n === "battle.json")).sort();
    for (const name of names) {
      const file = `fixtures/showdown/${ACTIVE_FORMAT}/${dir}/${name}`;
      for (const seat of ["p1", "p2"]) {
        const { lines } = readBattle({ view: "public", root: ROOT, corpus: dir, file, seat });
        expected[`${file}|${seat}`] = [...publicRecords(seat, lines)].map((r) => [r.index, digest(r)]);
      }
    }
  }
  // Hand-written channels that reach the interpreter's branches the corpora never do. Each seat reads its own lines.
  const casesDir = join(GATE_DIR, "cases");
  for (const name of readdirSync(casesDir).filter((n) => n.endsWith(".json")).sort()) {
    const file = `fixtures/native-observation/public-view/cases/${name}`;
    const doc = JSON.parse(readFileSync(join(casesDir, name), "utf8")) as CaseFile;
    for (const seat of ["p1", "p2"]) {
      const lines = doc.channels[seat]?.lines;
      if (lines === undefined) throw new Error(`${file}: no channel for seat ${seat}`);
      expected[`${file}|${seat}`] = [...publicRecords(seat, lines, { ...(doc.dex !== undefined && { dex: doc.dex }), ...(doc.raw !== undefined && { raw: doc.raw }), ...(doc.every_line !== undefined && { everyLine: doc.every_line }) })].map((r) => [r.index, digest(r)]);
    }
  }
  return { data: { object_prototype_names: OBJECT_PROTOTYPE_NAMES, volatile_copy: onlyVolatileCopy() }, expected };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const { data, expected } = buildPublicGate();
  writeFileSync(join(GATE_DIR, "data.json"), `${JSON.stringify(data, null, 1)}\n`);
  writeFileSync(join(GATE_DIR, "expected.json"), `${JSON.stringify({ data_class: "synthetic", records: expected })}\n`);
  console.log(`wrote ${Object.keys(expected).length} jobs`);
}
