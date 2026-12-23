// The admission ledger of the native probe from the shards of its fresh corpus: the recorded answers of the pinned probe compared with the
// native ones, query by query, with the regression runs beside them (`scripts/differential-native-admission.ts ledger`).
import { addBatch, admissionHash, admissionLines, type Backend, type BackendAdmission, type CorpusSpec, newTally } from "@areneon/differential";
import { type MechanicsResult, mechanicsQueryHash, type ParsedMechanicsQuery, readMechanicsQuery, type Settled } from "@areneon/showdown-bridge";
import { compareNoted, type NativeCorpusRun, type NativeHarness, nativeLedger } from "./differential-native.ts";
import { checkShardTag, type FreshScope, freshSheets, type parseFeatureSets, readRecordedOracle } from "./differential-native-fresh.ts";
import type { newProfile } from "./differential-native-profile.ts";
import type { readClassShards } from "./native-probe-classes.ts";
import type { KnownErrors } from "./native-probe-known-errors.ts";
import { endCounts, mergedShards } from "./native-probe-shards.ts";

export const runSummary = (r: NativeCorpusRun) => ({ battles: r.battles, queries: r.queries, answered: r.answered, differences: r.tally.differences.length, note_differences: r.note_differences, abstained_top: Object.fromEntries([...r.abstained].sort((a, b) => b[1] - a[1]).slice(0, 25)) });

/** How much a ledger lists, admits (entities by kind) and has revoked. */
export function ledgerCounts(ledger: BackendAdmission) {
  const admitted = ledger.entities.filter((e) => e.admitted);
  const by_kind: Record<string, number> = {};
  for (const { id } of admitted) {
    const kind = id.slice(0, id.indexOf(":"));
    by_kind[kind] = (by_kind[kind] ?? 0) + 1;
  }
  return {
    entities: { listed: ledger.entities.length, admitted: admitted.length, by_kind },
    pairs: { listed: ledger.pairs.length, admitted: ledger.pairs.filter((p) => p.admitted).length },
    revoked: ledger.revoked.length,
  };
}

export interface ProbeLedgerInput {
  /** The shards of the fresh corpus `spec`. */
  files: readonly string[];
  /** How many distinct answered queries the corpus holds: the first ones in battle order. */
  size: number;
  spec: CorpusSpec;
  featureSets: ReturnType<typeof parseFeatureSets>;
  known: KnownErrors;
  scope: FreshScope;
  classes: ReturnType<typeof readClassShards>;
  profile: ReturnType<typeof newProfile>;
  /** The regression runs, asked for once the fresh corpus is whole. */
  regressions(): NativeCorpusRun[];
}

/** The ledger in its lines form, and the report of its counts. Refused: shards that hold too few queries, and a regression that differs. */
export function probeLedger(h: NativeHarness, input: ProbeLedgerInput) {
  const { files, size, spec, featureSets, known, scope, classes, profile } = input;
  const left = { spec: { ...spec, id: `${spec.id}-left-out` }, items: [] as ParsedMechanicsQuery[], by_entity: {} as Record<string, number> };
  // The answers of the queries not yet compared, and of those left out: the corpus itself is never held whole.
  const answers = new Map<string, Settled>();
  const recorded: Backend<ParsedMechanicsQuery, MechanicsResult> = { id: "showdown-probe-recorded", backend_format: 2, backend_commit: h.engine.commit, run: (batch) => batch.map((q) => answers.get(mechanicsQueryHash(q)) as Settled) as never };
  const tally = newTally(spec);
  const noteDifferences: Record<string, number> = {};
  const differing: ParsedMechanicsQuery[] = [];
  let compared = 0;
  let batch: ParsedMechanicsQuery[] = [];
  const compare = (): void => {
    if (batch.length === 0) return;
    const before = tally.differences.length;
    addBatch(tally, compareNoted(h.level, recorded, h.native as Backend<ParsedMechanicsQuery, MechanicsResult>, batch, compared, noteDifferences));
    for (const { position } of tally.differences.slice(before)) if (differing.length < 200) differing.push(batch[position - compared] as ParsedMechanicsQuery);
    for (const q of batch) answers.delete(mechanicsQueryHash(q));
    compared += batch.length;
    batch = [];
  };
  const seen = new Set<string>();
  let issued = 0;
  let battles = 0;
  for (const l of mergedShards(files, (end) => checkShardTag(end, spec))) {
    const sheets = freshSheets(spec.seed, featureSets, l.battle);
    if (l.done) {
      const counts = endCounts(l);
      profile.battle(sheets, counts.queries, counts.ability);
      issued += counts.queries;
      battles += 1;
      continue;
    }
    const q = readMechanicsQuery(l.query);
    const key = mechanicsQueryHash(q);
    if (seen.has(key) || compared + batch.length >= size) continue;
    seen.add(key);
    // Known errors of the backend: compared below on their own, and no evidence.
    const concerned = known.names(q);
    if (concerned.length > 0) {
      left.items.push(q);
      for (const id of concerned) left.by_entity[id] = (left.by_entity[id] ?? 0) + 1;
      answers.set(key, readRecordedOracle(l.oracle));
      continue;
    }
    batch.push(q);
    const answer = readRecordedOracle(l.oracle);
    answers.set(key, answer);
    profile.query(sheets, q, answer.ok);
    if (batch.length === 256) compare();
  }
  compare();
  if (compared < size) throw new Error(`the shards hold ${compared} distinct answered queries, below ${size}: run them longer`);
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
  const regressions = input.regressions();
  for (const run of regressions) if (run.tally.differences.length > 0) throw new Error(`${run.tally.spec.id}: ${run.tally.differences.length} differences; fix the layer and add a regression test: ${JSON.stringify(run.tally.differences.slice(0, 5))}`);
  const ledger = nativeLedger(h, [{ tally, queries: {}, answered: {}, abstained: new Map(), battles, note_differences: noteDifferences }, ...regressions]);
  const report = {
    admission_hash: admissionHash(ledger),
    corpus: { id: spec.id, first_battle: scope.first ?? 0, feature_sets: featureSets, pool_hash: spec.pool },
    differing: differing.map((q) => q.query),
    fresh: { battles, queries: issued, answered: compared, differences: tally.differences.length, note_differences: noteDifferences, count_mismatches: tally.count_mismatches },
    by_sheets: profile.report,
    // Queries of the entities a known error concerns: no evidence, compared apart. `unexplained` holds any that differs in another way.
    left_out: { known_errors: known.errors, record_hash: known.hash, queries: left.items.length, by_entity: left.by_entity, explained, unexplained },
    classes,
    regression: Object.fromEntries(regressions.map((r) => [r.tally.spec.id, runSummary(r)])),
    ...ledgerCounts(ledger),
  };
  return { lines: admissionLines(ledger), report };
}
