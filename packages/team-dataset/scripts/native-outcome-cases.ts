// Writes the move_outcome test cases of the vendored fork (`tests/declared_outcome.rs`, `tests/fixtures/declared/outcome.jsonl`): each
// line is one history VARIANT of a `move_outcome` query the `probe-outcome/1` builder issues, in the layer's own form (sets numbered from
// 0), with the answer the PINNED PROBE gave that variant (`probeOutcomeVariant`), or `abstain` where the probe throws. Needs no native
// binary: the fork's test requires native == expected wherever native answers (and abstain where the probe throws).
//
//   node packages/team-dataset/scripts/native-outcome-cases.ts --out OUTCOME.jsonl [--battles N] [--stride K]
import { writeFileSync } from "node:fs";
import { FEATURE_SET_OUTCOME, loadEngine, mechanicsQueryHash, nativeOutcomeCases, probeBackend, probeOutcomeVariant, MechanicsProbeError } from "@areneon/showdown-bridge";
import { COMMITTED_CORPORA, corpusBattles, remembering } from "../src/differential-mechanics.ts";
import { builderQueries, nativeHarness } from "../src/differential-native.ts";

const args = process.argv.slice(2);
const flag = (name: string, fallback: string): string => {
  const i = args.indexOf(`--${name}`);
  return i < 0 ? fallback : (args[i + 1] as string);
};
const engine = loadEngine();
// The harness needs a command only for its native backend, which this script never calls.
const h = nativeHarness(engine, "0".repeat(40), { bin: "/nonexistent", dex: "unused" });
const context = { engine, config: h.configs.oracle, snapshot: h.configs.snapshot };
const oracle = remembering(probeBackend(engine, { config: h.configs.oracle, snapshot: h.configs.snapshot }));
const lines: string[] = [];
const seen = new Set<string>();
const tally: Record<string, number> = {};
const stride = Number(flag("stride", "1"));
for (const corpus of COMMITTED_CORPORA) {
  const queries = builderQueries(h, corpusBattles(corpus.dir, Number(flag("battles", "2"))), oracle, FEATURE_SET_OUTCOME).filter((q) => q.query.kind === "move_outcome");
  for (const [i, query] of queries.entries()) {
    if (i % stride !== 0) continue;
    const key = mechanicsQueryHash(query);
    if (seen.has(key)) continue;
    seen.add(key);
    const wire = nativeOutcomeCases(context, query);
    if (wire === null) continue;
    for (const [v, c] of wire.cases.entries()) {
      let expected: unknown;
      try {
        const o = probeOutcomeVariant(context, query, c.resolved) as { kind: string; answer?: unknown; reason?: string; position?: number | null };
        expected = o.kind === "computed" ? { kind: "computed", answer: o.answer } : { kind: "unsupported", reason: o.reason, position: o.position ?? null };
      } catch (error) {
        if (!(error instanceof MechanicsProbeError)) throw error;
        expected = { kind: "abstain" };
      }
      const kind = (expected as { kind: string }).kind;
      tally[kind] = (tally[kind] ?? 0) + 1;
      lines.push(JSON.stringify({ id: `${corpus.id}:${key.slice(0, 12)}:${v}`, sets: wire.sets, query: c.query, expected }));
    }
  }
}
writeFileSync(flag("out", ""), `${lines.join("\n")}\n`);
console.log(JSON.stringify({ cases: lines.length, ...tally }));
