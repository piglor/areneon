// The native probe's admission run and its speed measurement (#1534, the Ninjask track of #1530). Read-only on the repository but for the
// files named by --out; never part of a training run. The binary and the format export come from the environment
// (ARENEON_NINJASK_PROBE, ARENEON_NINJASK_DATA: the fork's `ninjask-probe` and the export `make ninjask` writes) or --bin and --dex, so
// no path of the vendored fork is named here.
//
//   node packages/team-dataset/scripts/differential-native-admission.ts regression [--limit N] [--json FILE]
//       every committed corpus as a regression corpus, once per feature set the self-differential runs (probe-damage/2 and
//       probe-outcome/1): coverage, differences, abstentions by entity.
//   node packages/team-dataset/scripts/differential-native-admission.ts sweeps [--speed N] [--seed S] [--json FILE]
//       the move sweep, the speed sweep, the interaction sweep and the targeted corpus.
//   node packages/team-dataset/scripts/differential-native-admission.ts fresh --fork-commit SHA --shard K/S --out SHARD.jsonl [--size N]
//                                                                    [--pool fixtures|dataset:DIR] [--feature-sets probe-damage/2,probe-outcome/1]
//                                                                    [--first N] [--known-errors FILE]
//       one shard of the fresh corpus: battles K, K+S, ... of the backend version's fresh draw on the pool (default: the fixtures-v1
//       generator pool; dataset:DIR is a verified dataset's dev and training splits, as native-campaign-cli reads it), each distinct
//       answered query of the builders of the named feature sets (default both) with the probe's answer.
//   node packages/team-dataset/scripts/differential-native-admission.ts ledger --fork-commit SHA --shards A.jsonl,B.jsonl [--size N]
//                                                                    [--pool ...] [--feature-sets ...] [--first N] [--known-errors FILE] --classes C0.json,C1.json --out LEDGER.jsonl --report REPORT.json
//       the fresh corpus from the shards in battle order (the same --pool and --feature-sets as the shards: a shard of another corpus
//       or pool is refused), the native backend compared with the recorded probe answers; plus the committed corpora (per feature
//       set) and sweeps as regression corpora; writes the BackendAdmission ledger (lines form) and a counts report.
//   node packages/team-dataset/scripts/differential-native-admission.ts classes --fork-commit SHA --shard K/S --json FILE [--known-errors FILE]
//       the class sweep (`native-probe-classes.ts`): every move with every item and ability on either side, low hit points, the conditions, ability pairs and the turn order; each
//       difference that is no known error with both answers. No evidence, but `ledger` needs every shard of it.
//   node packages/team-dataset/scripts/differential-native-admission.ts bench [--n N]
//       per-query microseconds: the probe, the native backend end to end and the native layer alone, on the same queries.
import { ACTIVE_FORMAT } from "@areneon/showdown-bridge";
import { closeSync, openSync, readFileSync, writeFileSync, writeSync } from "node:fs";
import { performance } from "node:perf_hooks";
import { addBatch, admissionHash, admissionLines, type Backend, newTally } from "@areneon/differential";
import { jcs, type NativeAbstain, type Json, loadEngine, type MechanicsResult, mechanicsQueryHash, nativeAbstained, type ParsedMechanicsQuery, probeBackend, readMechanicsQuery, type Settled } from "@areneon/showdown-bridge";
import { freshBattle, moveSweep, nativeHarness, nativeLedger, type NativeCorpusRun, nativeQueries, builderQueries, poolHash, speedSweep, COMMITTED_CORPORA } from "../src/differential-native.ts";
import { compareNoted } from "../src/differential-native.ts";
import { checkShardTag, freshCorpusSpec, freshPool, freshQueries, freshSheets, parseFeatureSets, parseScope, readRecordedOracle, recordOracle, regressionRuns, shardTag } from "../src/differential-native-fresh.ts";
import { addToShard, classSweep, maxHpOf, newClassShard, readClassShards } from "../src/native-probe-classes.ts";
import { type KnownErrors, readKnownErrors } from "../src/native-probe-known-errors.ts";
import { newProfile } from "../src/differential-native-profile.ts";
import { interactionSweep, specQuery, targetedSpecs } from "../src/differential-kernel.ts";
import { remembering } from "../src/differential-mechanics.ts";
import { eachLine } from "../src/dataset-io.ts";

const FORMAT = ACTIVE_FORMAT;
const args = process.argv.slice(2);
const mode = args[0];
const flag = (name: string, fallback?: string): string => {
  const i = args.indexOf(`--${name}`);
  const value = i < 0 ? fallback : args[i + 1];
  if (value === undefined) {
    console.error(`differential-native-admission: --${name} is required`);
    process.exit(2);
  }
  return value;
};
const command = { bin: flag("bin", process.env.ARENEON_NINJASK_PROBE), dex: flag("dex", process.env.ARENEON_NINJASK_DATA === undefined ? undefined : `${process.env.ARENEON_NINJASK_DATA}/format/${FORMAT}.json`) };
const engine = loadEngine();

const optional = (name: string): string | undefined => (args.includes(`--${name}`) ? flag(name) : undefined);
const knownErrors = (forkCommit: string): KnownErrors => {
  const file = optional("known-errors");
  return readKnownErrors(engine, file === undefined || file === "" ? null : (JSON.parse(readFileSync(file, "utf8")) as unknown), forkCommit);
};
const corpusChoice = () => {
  const known = knownErrors(flag("fork-commit"));
  return { pool: freshPool(engine, FORMAT, optional("pool")), featureSets: parseFeatureSets(optional("feature-sets")), known, scope: parseScope(optional("first"), known.errors) };
};

const summary = (r: NativeCorpusRun) => ({ battles: r.battles, queries: r.queries, answered: r.answered, differences: r.tally.differences.length, note_differences: r.note_differences, abstained_top: Object.fromEntries([...r.abstained].sort((a, b) => b[1] - a[1]).slice(0, 25)) });

function sweeps(h: ReturnType<typeof nativeHarness>, speed: number, seed: number): NativeCorpusRun[] {
  const targeted = targetedSpecs().map((spec) => specQuery(engine, spec, FORMAT));
  const interaction = interactionSweep(engine, FORMAT).flatMap((spec) => {
    try {
      return [specQuery(engine, spec, FORMAT)];
    } catch {
      return [];
    }
  });
  return [nativeQueries(h, "targeted", targeted), nativeQueries(h, "interaction-sweep", interaction), nativeQueries(h, "move-sweep", moveSweep(engine, FORMAT)), nativeQueries(h, `speed-sweep-${seed}`, speedSweep(engine, FORMAT, speed, seed))];
}

if (mode === "regression") {
  const h = nativeHarness(engine, "0".repeat(40), command);
  const limit = args.includes("--limit") ? Number(flag("limit")) : undefined;
  const out: Record<string, unknown> = {};
  for (const run of regressionRuns(h, limit)) {
    out[run.tally.spec.id] = summary(run);
    console.log(run.tally.spec.id, JSON.stringify(out[run.tally.spec.id]));
  }
  if (args.includes("--json")) writeFileSync(flag("json"), `${JSON.stringify(out, null, 2)}\n`);
  h.native.close();
} else if (mode === "sweeps") {
  const h = nativeHarness(engine, "0".repeat(40), command);
  const out: Record<string, unknown> = {};
  for (const run of sweeps(h, Number(flag("speed", "20000")), Number(flag("seed", "20261125")))) {
    out[run.tally.spec.id] = summary(run);
    console.log(run.tally.spec.id, JSON.stringify(out[run.tally.spec.id]));
  }
  if (args.includes("--json")) writeFileSync(flag("json"), `${JSON.stringify(out, null, 2)}\n`);
  h.native.close();
} else if (mode === "fresh") {
  const h = nativeHarness(engine, flag("fork-commit"), command);
  const [k, s] = flag("shard").split("/").map(Number) as [number, number];
  const target = Math.ceil((Number(flag("size", "200000")) / s) * 1.05) + 2000;
  const { pool, featureSets, known, scope } = corpusChoice();
  const spec = freshCorpusSpec(h.native, poolHash(pool), featureSets, scope);
  const fd = openSync(flag("out"), "w");
  const seen = new Set<string>();
  let covered = 0;
  for (let index = (scope.first ?? 0) + k; covered < target; index += s) {
    const sheets = freshSheets(spec.seed, featureSets, index);
    const battle = await freshBattle(h, pool, index, undefined, sheets);
    let issued = 0;
    let mine = 0;
    let ability = 0;
    const oracle = remembering(probeBackend(engine, { config: h.configs.oracle, snapshot: h.configs.snapshot }));
    for (const query of freshQueries(h, [battle], oracle, featureSets, sheets)) {
      const key = mechanicsQueryHash(query);
      if (seen.has(key)) continue;
      seen.add(key);
      issued++;
      const native = h.native.run([query])[0] as Settled;
      if (nativeAbstained(native)) {
        // A declared ability is the pinned probe's alone: counted, so the report states its share.
        if (((native as { error: unknown }).error as NativeAbstain).entity === "query:ability") ability++;
        continue;
      }
      writeSync(fd, `${JSON.stringify({ battle: index, query, oracle: recordOracle(oracle.run([query])[0] as Settled) })}\n`);
      if (known.names(query).length > 0) continue;
      covered++;
      mine++;
    }
    writeSync(fd, `${JSON.stringify({ battle: index, done: true, ...shardTag(spec), queries: issued, covered: mine, ability })}\n`);
    console.error(`shard ${k}/${s} battle ${index}: ${covered} covered`);
  }
  closeSync(fd);
  h.native.close();
} else if (mode === "ledger") {
  const h = nativeHarness(engine, flag("fork-commit"), command);
  const size = Number(flag("size", "200000"));
  const { pool, featureSets, known, scope } = corpusChoice();
  const spec = freshCorpusSpec(h.native, poolHash(pool), featureSets, scope);
  const left = { spec: { ...spec, id: `${spec.id}-left-out` }, items: [] as ParsedMechanicsQuery[], by_entity: {} as Record<string, number> };
  const classes = readClassShards(flag("classes").split(",").map((file) => JSON.parse(readFileSync(file, "utf8")) as unknown), h.native.backend_commit, known.hash);
  type Line = { battle: number; corpus?: string; pool?: string; query?: ParsedMechanicsQuery; oracle?: unknown; done?: boolean; queries?: number; covered?: number; ability?: number };
  // Read line by line: a 600k-query shard exceeds the largest string Node can hold.
  const shards = flag("shards").split(",").map((file) => { const out: Line[] = []; eachLine(file, (l) => { if (l !== "") out.push(JSON.parse(l) as Line); }); return out; });
  for (const lines of shards) for (const l of lines) if (l.done) checkShardTag(l, spec);
  const last = Math.min(...shards.map((lines) => Math.max(...lines.filter((l) => l.done).map((l) => l.battle))));
  const lines = shards.flat().filter((l) => l.battle <= last).sort((a, b) => a.battle - b.battle);
  const answers = new Map<string, Settled>();
  const items: ParsedMechanicsQuery[] = [];
  const seen = new Set<string>();
  let issued = 0;
  let battles = 0;
  const profile = newProfile(engine, FORMAT);
  for (const l of lines) {
    const sheets = freshSheets(spec.seed, featureSets, l.battle);
    if (l.done) {
      profile.battle(sheets, l.queries ?? 0, l.ability ?? 0);
      issued += l.queries ?? 0;
      battles += 1;
      continue;
    }
    const q = readMechanicsQuery(l.query);
    const key = mechanicsQueryHash(q);
    if (seen.has(key) || items.length >= size) continue;
    seen.add(key);
    // Known errors of the backend: compared below on their own, and no evidence.
    const concerned = known.names(q);
    if (concerned.length > 0) {
      left.items.push(q);
      for (const id of concerned) left.by_entity[id] = (left.by_entity[id] ?? 0) + 1;
      answers.set(key, readRecordedOracle(l.oracle));
      continue;
    }
    items.push(q);
    const answer = readRecordedOracle(l.oracle);
    answers.set(key, answer);
    profile.query(sheets, q, answer.ok);
  }
  if (items.length < size) throw new Error(`the shards hold ${items.length} distinct answered queries, below ${size}: run them longer`);
  const recorded: Backend<ParsedMechanicsQuery, MechanicsResult> = { id: "showdown-probe-recorded", backend_format: 2, backend_commit: engine.commit, run: (batch) => batch.map((q) => answers.get(mechanicsQueryHash(q)) as Settled) as never };
  const tally = newTally(spec);
  const noteDifferences: Record<string, number> = {};
  for (let first = 0; first < items.length; first += 256) addBatch(tally, compareNoted(h.level, recorded, h.native as Backend<ParsedMechanicsQuery, MechanicsResult>, items.slice(first, first + 256), first, noteDifferences));
  const apart = newTally(left.spec);
  for (let first = 0; first < left.items.length; first += 256) addBatch(apart, compareNoted(h.level, recorded, h.native as Backend<ParsedMechanicsQuery, MechanicsResult>, left.items.slice(first, first + 256), first, noteDifferences));
  const explained: Record<string, number> = {};
  const unexplained: ParsedMechanicsQuery[] = [];
  for (const { position } of apart.differences) {
    const query = left.items[position] as ParsedMechanicsQuery;
    const cause = known.explains(query, answers.get(mechanicsQueryHash(query)) as Settled, h.native.run([query])[0] as Settled);
    if (cause === null) unexplained.push(query);
    else explained[cause] = (explained[cause] ?? 0) + 1;
  }
  const regressions = [...regressionRuns(h, undefined, featureSets), ...sweeps(h, Number(flag("speed", "20000")), Number(flag("seed", "20261125")))];
  for (const run of regressions) if (run.tally.differences.length > 0) throw new Error(`${run.tally.spec.id}: ${run.tally.differences.length} differences; fix the layer and add a regression test: ${JSON.stringify(run.tally.differences.slice(0, 5))}`);
  const ledger = nativeLedger(h, [{ tally, queries: {}, answered: {}, abstained: new Map(), battles, note_differences: noteDifferences }, ...regressions]);
  writeFileSync(flag("out"), admissionLines(ledger));
  const admitted = ledger.entities.filter((e) => e.admitted);
  const report = {
    admission_hash: admissionHash(ledger),
    corpus: { id: spec.id, first_battle: scope.first ?? 0, feature_sets: featureSets, pool_hash: spec.pool },
    differing: tally.differences.slice(0, 200).map((d) => items[d.position]?.query),
    fresh: { battles, queries: issued, answered: items.length, differences: tally.differences.length, note_differences: noteDifferences, count_mismatches: tally.count_mismatches },
    by_sheets: profile.report,
    // Queries of the entities a known error concerns: no evidence, compared apart. `unexplained` holds any that differs in another way.
    left_out: { known_errors: known.errors, record_hash: known.hash, queries: left.items.length, by_entity: left.by_entity, explained, unexplained },
    classes,
    regression: Object.fromEntries(regressions.map((r) => [r.tally.spec.id, summary(r)])),
    entities: { listed: ledger.entities.length, admitted: admitted.length, by_kind: Object.fromEntries([...new Set(admitted.map((e) => e.id.split(":")[0] as string))].map((kind) => [kind, admitted.filter((e) => e.id.startsWith(`${kind}:`)).length])) },
    pairs: { listed: ledger.pairs.length, admitted: ledger.pairs.filter((p) => p.admitted).length },
    revoked: ledger.revoked.length,
  };
  writeFileSync(flag("report"), `${JSON.stringify(report, null, 2)}\n`);
  console.log(JSON.stringify(report));
  h.native.close();
} else if (mode === "classes") {
  const forkCommit = flag("fork-commit");
  const h = nativeHarness(engine, forkCommit, command);
  const known = knownErrors(forkCommit);
  const [k, s] = flag("shard").split("/").map(Number) as [number, number];
  const probe = probeBackend(engine, { config: h.configs.oracle, snapshot: h.configs.snapshot });
  const shard = newClassShard({ backend_commit: forkCommit, record_hash: known.hash, shard: k, shards: s });
  let index = 0;
  for (const asked of classSweep(engine, FORMAT, maxHpOf(probe, FORMAT))) {
    shard.asked[asked.family] = (shard.asked[asked.family] ?? 0) + 1;
    if (index++ % s !== k) continue;
    const native = h.native.run([asked.query])[0] as Settled;
    addToShard(shard, asked, nativeAbstained(native) ? null : { showdown: probe.run([asked.query])[0] as Settled, native }, known);
  }
  writeFileSync(flag("json"), `${JSON.stringify(shard, null, 1)}\n`);
  console.log(JSON.stringify({ ...shard, unexplained: shard.unexplained.length }));
  h.native.close();
} else if (mode === "bench") {
  const h = nativeHarness(engine, "0".repeat(40), command);
  const n = Number(flag("n", "3000"));
  const battles = (await import("../src/differential-mechanics.ts")).corpusBattles(COMMITTED_CORPORA[0]?.dir as string).slice(0, 8);
  const probe = probeBackend(engine, { config: h.configs.oracle, snapshot: h.configs.snapshot });
  const every = builderQueries(h, battles, remembering(probe)).filter((q) => q.query.kind !== "stats").slice(0, n);
  const answered = every.filter((q) => !nativeAbstained(h.native.run([q])[0] as Settled));
  const time = (list: readonly ParsedMechanicsQuery[], run: (q: ParsedMechanicsQuery) => unknown): number[] =>
    list.map((q) => {
      const t = performance.now();
      run(q);
      return performance.now() - t;
    });
  for (const q of every.slice(0, 200)) {
    probe.run([q]);
    h.native.run([q]);
  }
  const single = time(answered, (q) => h.native.run([q]));
  const p = time(answered, (q) => probe.run([q]));
  // Batches of 256: the way the batch seam calls it.
  const t0 = performance.now();
  for (let first = 0; first < answered.length; first += 256) h.native.run(answered.slice(first, first + 256));
  const batched = ((performance.now() - t0) / answered.length) * 1000;
  let differing = 0;
  for (const q of answered) if (jcs((h.native.run([q])[0] as unknown as { result: Json }).result) !== jcs((probe.run([q])[0] as unknown as { result: Json }).result)) differing++;
  const stats = (xs: number[]) => {
    const s = [...xs].sort((a, b) => a - b);
    const at = (f: number) => s[Math.min(s.length - 1, Math.floor(f * s.length))] as number;
    return { median_us: Math.round(at(0.5) * 1000), p99_us: Math.round(at(0.99) * 1000), mean_us: Math.round((xs.reduce((a, b) => a + b, 0) / xs.length) * 1000) };
  };
  console.log(JSON.stringify({ queries: every.length, answered: answered.length, differing, native_single_call: stats(single), probe: stats(p), native_batch_of_256_mean_us: Math.round(batched), counts: { ...h.native.counts, by_entity: undefined } }));
  h.native.close();
} else {
  console.error("differential-native-admission: regression | sweeps | classes | fresh | ledger | bench");
  process.exit(2);
}
