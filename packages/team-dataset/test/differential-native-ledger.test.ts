// The ledger step of the native probe over small shards, with a stand-in for the native probe: what it counts, what it refuses, and the
// ledger's exact bytes, so that a change of how the shards are read or counted is seen.
import { createHash } from "node:crypto";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ACTIVE_FORMAT, jcs, type MechanicsResult, type NativeProbeBackend, probeBackend, type Settled } from "@areneon/showdown-bridge";
import { afterAll, describe, expect, it } from "vitest";
import { type NativeHarness, nativeQueries } from "../src/differential-native.ts";
import { freshCorpusSpec, parseFeatureSets, recordOracle, shardTag } from "../src/differential-native-fresh.ts";
import { ledgerCounts, probeLedger, runSummary } from "../src/differential-native-ledger.ts";
import { newProfile } from "../src/differential-native-profile.ts";
import { harnessConfigs, mechanicsHarnessLevel } from "../src/differential-mechanics.ts";
import { CLASS_FAMILIES, type ClassQuery, classSweep, newClassShard, readClassShards } from "../src/native-probe-classes.ts";
import { readKnownErrors } from "../src/native-probe-known-errors.ts";
import { ledgerOf } from "../../native-engine-bridge/test/shadow-support.ts";
import { engine } from "./support.ts";

// Not the live pin: the ledger's bytes then move only with the engine, the rule of the ledger or the way the shards are read.
const COMMIT = "a".repeat(40);
const configs = harnessConfigs(engine);
const pinned = probeBackend(engine, { config: configs.oracle, snapshot: configs.snapshot });
const known = readKnownErrors(engine, { format: "native-probe-known-errors/1", backend_commit: COMMIT, errors: [{ entity: "item:focusband", showdown: "unsupported random_effect", native: "computed", reason: "a stand-in", found_in: "this test" }] }, COMMIT);
const zero = { kind: "computed", answer: { kind: "damage" } } as unknown as MechanicsResult;

/** The native probe of these tests: the pinned one's answers, but for the queries `wrong` names. */
function harness(wrong: (q: ClassQuery["query"]) => boolean): NativeHarness {
  const run = (batch: readonly ClassQuery["query"][]): Settled[] => pinned.run(batch).map((answer, i) => (wrong(batch[i] as ClassQuery["query"]) ? ({ ok: true, result: zero } as Settled) : answer));
  return { engine, configs, level: mechanicsHarnessLevel(engine), native: { id: "stand-in", backend_format: 1, backend_commit: COMMIT, run } as unknown as NativeProbeBackend };
}

const take = (family: (typeof CLASS_FAMILIES)[number], n: number, accept: (q: ClassQuery) => boolean = () => true): ClassQuery["query"][] => {
  const out: ClassQuery["query"][] = [];
  for (const q of classSweep(engine, ACTIVE_FORMAT, () => null, [family])) if (accept(q) && out.push(q.query) === n) break;
  return out;
};
/** Failed kicks whose user holds a Focus Band: the known error of these tests. */
const kickOf = (move: string) => take("user-item", 1, (q) => q.effect === "focusband" && (q.query.query as { move: string }).move === move)[0] as ClassQuery["query"];
const kick = kickOf("highjumpkick");
const kicks = [kick, kickOf("axekick")];
const isKick = (q: ClassQuery["query"]): boolean => kicks.some((k) => JSON.stringify(q) === JSON.stringify(k));
const band = (q: ClassQuery): boolean => q.effect !== "focusband";
const queries = [...take("user-item", 200, band), ...take("target-ability", 80), ...take("speed-order", 20)];

const directory = mkdtempSync(join(tmpdir(), "probe-ledger-"));
afterAll(() => rmSync(directory, { recursive: true, force: true }));

const featureSets = parseFeatureSets("probe-damage/2");
const scope = { left_out: ["item:focusband"] };
const spec = freshCorpusSpec({ backend_format: 1, backend_commit: COMMIT }, "f".repeat(64), featureSets, scope);
/** Six battles over two shards, 50 queries each, both kicks in the second and the first query again in the third; one more that only one shard
 * has reached; and a line that was cut off. */
const files = [0, 1].map((shard) => {
  const lines = [0, 1, 2, 3, 4, 5, 6].filter((battle) => battle % 2 === shard).flatMap((battle) => {
    const own = [...queries.slice(battle * 50, battle * 50 + 50), ...(battle === 1 ? kicks : []), ...(battle === 2 ? queries.slice(0, 1) : [])];
    return [...own.map((query) => ({ battle, query, oracle: recordOracle(pinned.run([query])[0] as Settled) })), { battle, done: true, ...shardTag(spec), queries: own.length + 1, lines: own.length, covered: own.length, ability: 0 }];
  });
  const path = join(directory, `shard-${shard}.jsonl`);
  writeFileSync(path, `${lines.map((line) => JSON.stringify(line)).join("\n")}\n${shard === 1 ? '{"battle":7,"que' : ""}`);
  return path;
});
const whole = newClassShard({ backend_commit: COMMIT, record_hash: known.hash, shard: 0, shards: 1 });
for (const family of CLASS_FAMILIES) whole.asked[family] = whole.compared[family] = 1;
const classes = readClassShards([whole], COMMIT, known.hash);

const step = (h: NativeHarness, change: { size?: number; files?: string[]; regressions?: () => ReturnType<typeof nativeQueries>[] } = {}) =>
  probeLedger(h, { files, size: 300, spec, featureSets, known, scope, classes, profile: newProfile(engine, ACTIVE_FORMAT), regressions: () => [nativeQueries(h, "small", queries.slice(0, 10))], ...change });

describe("the ledger step over small shards", () => {
  it("counts each query once, compares the known error apart, and writes the same bytes as ever", () => {
    const { lines, report } = step(harness(isKick));
    expect(report.fresh).toEqual({ battles: 6, queries: 309, answered: 300, differences: 0, note_differences: {}, count_mismatches: 0 });
    expect(report.left_out).toMatchObject({ queries: 2, by_entity: { "item:focusband": 2 }, explained: { "item:focusband": 2 }, unexplained: [] });
    expect(report.regression.small).toMatchObject({ answered: { damage: 10 }, differences: 0 });
    expect(report.entities.admitted).toBe(0); // 300 queries admit nothing
    // The order of the shards is not the corpus's.
    expect(step(harness(isKick), { files: [...files].reverse() }).lines).toBe(lines);
    // A change of these bytes changes every ledger built from now on: it is meant, or it is a defect.
    expect(createHash("sha256").update(lines).digest("hex")).toBe("de2603bb543d53fe653969562e0044bba08d062b7c570ecbabfaaf7a36a085ad");
    expect(createHash("sha256").update(jcs({ by_sheets: report.by_sheets, classes: report.classes, entities: report.entities, pairs: report.pairs } as never)).digest("hex")).toBe("aa2b26f7169716918ac58cd6b737f8f40978732dd5e04493b673846c57eef955");
  }, 120_000);

  it("reports a query that differs with the query itself, in the batch it was compared in, and revokes its entities", () => {
    const late = JSON.stringify(queries[270]);
    const { report } = step(harness((q) => isKick(q) || JSON.stringify(q) === late));
    expect(report.fresh.differences).toBe(1);
    expect(report.differing).toEqual([queries[270]?.query]);
    expect(report.revoked).toBeGreaterThan(0);
  }, 120_000);

  it("holds a left-out query that differs in no known way as unexplained", () => {
    const h = harness(() => false);
    const refusing = { ...h, native: { ...h.native, run: (batch: readonly ClassQuery["query"][]) => h.native.run(batch).map((answer, i) => (isKick(batch[i] as ClassQuery["query"]) ? { ok: true, result: { kind: "unsupported", reason: "query_kind", position: null } } : answer)) } } as unknown as NativeHarness;
    expect(step(refusing).report.left_out).toMatchObject({ explained: {}, unexplained: kicks });
  }, 120_000);

  it("counts what a ledger admits by kind, and names a run's most frequent abstentions first", () => {
    const ledger = ledgerOf([{ count: 60, entities: ["move:one", "move:two", "species:three"] }]);
    const counts = ledgerCounts(ledger);
    expect(counts.entities.by_kind).toMatchObject({ move: 2, species: 1 });
    expect(counts.entities.admitted).toBe(ledger.entities.filter((e) => e.admitted).length);
    expect(counts.pairs).toEqual({ listed: ledger.pairs.length, admitted: ledger.pairs.length });
    expect(counts.revoked).toBe(0);
    const run = { ...nativeQueries(harness(isKick), "none", []), abstained: new Map([["move:rare", 1], ["move:common", 7]]) };
    expect(Object.keys(runSummary(run).abstained_top)).toEqual(["move:common", "move:rare"]);
  }, 120_000);

  it("refuses shards with too few queries and a regression that differs", () => {
    expect(() => step(harness(isKick), { size: 301 })).toThrow("the shards hold 300 distinct answered queries, below 301");
    const h = harness(isKick);
    const broken = harness((q) => JSON.stringify(q) === JSON.stringify(queries[3]));
    expect(() => step(h, { regressions: () => [nativeQueries(broken, "small", queries.slice(0, 10))] })).toThrow("small: 1 differences");
  }, 120_000);
});
