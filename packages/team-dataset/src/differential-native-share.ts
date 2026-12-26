// How much of a feature set's probe work a native-probe admission ledger covers: the set's own builder runs over battles, and each query
// it asks is routed by the ledger's rule (`admissionRouter`), with the pinned probe answering, so the builder asks exactly what it asks in
// a run. Nothing is asked of the native probe: a query counts as admitted by the ledger's word alone. The refused queries are sorted by
// what the ledger lacks, which tells whether a larger fresh corpus can help (`count`, `kind`, `pair_few`) or content the corpus never
// exercised is in the way (`pair_none`). Integers and rule words only; no team, query or seed is in the result.
import { type BackendAdmission, admissionRouter, mechanicsEntities } from "@areneon/differential";
import {
  buildFeaturesG,
  createFeatureMemo,
  decodeRequest,
  driveSync,
  type Engine,
  enumerateCandidates,
  withRecordedSwitches,
  FeatureBuildError,
  type FeatureSetId,
  mechanicsQueryHash,
  type ParsedMechanicsQuery,
  playerChannel,
  type PokemonSet,
  probeBackend,
  queryFacts,
  type RandomBattleFile,
  type Settled,
  type TeamSheets,
} from "@areneon/showdown-bridge";
import type { HarnessConfigs } from "./differential-mechanics.ts";
import { NATIVE_FEATURE_SET, refusalReason } from "./differential-native.ts";

/** Why the ledger refuses a query, by what it lacks. */
export interface RefusedBy {
  /** An entity it does not admit. */
  entity: number;
  /** An admitted entity too rarely exercised with the query's kind. */
  kind: number;
  /** Only pairs exercised together, but fewer than five times (`N_PAIR`). */
  pair_few: number;
  /** At least one listed pair never exercised together. */
  pair_none: number;
}

export interface ShareReport {
  feature_set: FeatureSetId;
  battles: number;
  decisions: number;
  /** Requests the builder itself refuses. */
  unfeatured: number;
  /** Queries asked of the probe (after the memo of the game and seat), how many the ledger admits, and the same per kind. */
  asked: number;
  admitted: number;
  by_kind: Record<string, { asked: number; admitted: number }>;
  refused_by: RefusedBy;
  /** Decisions whose every query is admitted (a decision with no query counts). */
  decisions_all_admitted: number;
  /** Queries an earlier battle asked too. */
  repeated_across_battles: number;
  /** The most frequent refusals, by the first reason the router gives. */
  top_reasons: Record<string, number>;
}

/** What `ledger` lacks to serve a query of `entities`, or null when it serves it. */
export function shortfall(ledger: BackendAdmission): (entities: readonly string[]) => keyof RefusedBy | null {
  const router = admissionRouter(ledger);
  const admitted = new Set(ledger.entities.filter((e) => e.admitted).map((e) => e.id));
  const together = new Map(ledger.pairs.filter((p) => !p.admitted).map((p) => [`${p.a}|${p.b}`, p.co_exercised]));
  return (entities) => {
    const refusal = router.route(entities);
    if (refusal === null) return null;
    if (entities.some((id) => !admitted.has(id))) return "entity";
    if ("kinds" in refusal || ("pair" in refusal && refusal.pair[0].startsWith("kind:"))) return "kind";
    const sorted = [...new Set(entities)].sort();
    const counts = sorted.flatMap((a, i) => sorted.slice(i + 1).flatMap((b) => together.get(`${a}|${b}`) ?? []));
    return counts.some((n) => n === 0) ? "pair_none" : "pair_few";
  };
}

/** Run `set`'s builder over both seats of `battles` and count what `ledger` admits of its queries. */
export function measureShare(engine: Engine, configs: HarnessConfigs, ledger: BackendAdmission, battles: readonly Pick<RandomBattleFile, "channels" | "teams">[], set: FeatureSetId, top = 25, sheets: TeamSheets = "closed"): ShareReport {
  const router = admissionRouter(ledger);
  const lacks = shortfall(ledger);
  const facts = queryFacts(engine);
  const probe = probeBackend(engine, { config: configs.oracle, snapshot: configs.snapshot });
  const report: ShareReport = { feature_set: set, battles: battles.length, decisions: 0, unfeatured: 0, asked: 0, admitted: 0, by_kind: {}, refused_by: { entity: 0, kind: 0, pair_few: 0, pair_none: 0 }, decisions_all_admitted: 0, repeated_across_battles: 0, top_reasons: {} };
  const answers = new Map<string, { settled: Settled; lacks: keyof RefusedBy | null; reason: string }>();
  const reasons = new Map<string, number>();
  const earlier = new Set<string>();
  for (const battle of battles) {
    const here = new Set<string>();
    for (const player of ["p1", "p2"] as const) {
      const memo = createFeatureMemo();
      const lines = battle.channels[player].lines;
      lines.forEach((line, i) => {
        if (!line.startsWith("|request|")) return;
        const decoded = decodeRequest(line.slice("|request|".length));
        if (decoded.phase === "wait") return;
        const candidates = enumerateCandidates(withRecordedSwitches(decoded, lines, i)).candidates.map(({ choice, pending }) => ({ choice, pending }));
        const channel = playerChannel({ schema_version: 1, data_class: "synthetic", player, lines: lines.slice(0, i + 1) }, sheets);
        let refused = 0;
        const ask = (query: ParsedMechanicsQuery): unknown => {
          const key = mechanicsQueryHash(query);
          let known = answers.get(key);
          if (known === undefined) {
            const entities = mechanicsEntities(facts.describe(query));
            const refusal = router.route(entities);
            known = { settled: probe.run([query])[0] as Settled, lacks: lacks(entities), reason: refusal === null ? "" : refusalReason(refusal) };
            answers.set(key, known);
          }
          const kind = (report.by_kind[query.query.kind] ??= { asked: 0, admitted: 0 });
          kind.asked++;
          report.asked++;
          if (earlier.has(key)) report.repeated_across_battles++;
          here.add(key);
          if (known.lacks === null) {
            kind.admitted++;
            report.admitted++;
          } else {
            refused++;
            report.refused_by[known.lacks]++;
            reasons.set(known.reason, (reasons.get(known.reason) ?? 0) + 1);
          }
          if (!known.settled.ok) throw known.settled.error;
          return known.settled.result;
        };
        try {
          driveSync(buildFeaturesG(engine, configs.sets[NATIVE_FEATURE_SET], channel, battle.teams[player] as PokemonSet[], candidates, memo, set), ask as never);
          report.decisions++;
          if (refused === 0) report.decisions_all_admitted++;
        } catch (error) {
          if (!(error instanceof FeatureBuildError)) throw error;
          report.unfeatured++;
        }
      });
    }
    for (const key of here) earlier.add(key);
  }
  report.top_reasons = Object.fromEntries([...reasons].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)).slice(0, top));
  return report;
}
