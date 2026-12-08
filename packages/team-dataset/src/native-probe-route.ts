// The ledger-aware native probe router (M-B item PA of #1539; the Ninjask track of #1530, native rows path of #1535): a
// `probe_batch` (`GenerationOptions.probe_batch`) whose mechanics queries go to the native probe only where the committed probe
// admission ledger admits every entity of the query, and to the pinned probe everywhere else. A native abstention falls back to
// the pinned probe, so each answer is the pinned probe's (the differential admits only what is byte-equal) and the rows and
// `feature_set_hash` equal the reference builder's. Operational: no config field, no hash moves. Training games only: it lives
// here because `@areneon/showdown-bridge` cannot import `@areneon/differential`, and no evaluation, progress, search, sealed or
// admission path imports it (a source scan in `test/native-probe-route.test.ts`).
//
// The entities of a query are the differential's own (`mechanicsEntities` over `queryFacts(engine).describe`, the #1614 rule), so
// a query is routed by exactly the facts its admission was counted on. A null ledger admits nothing: every query is the pinned
// probe's. Nothing here reads a team, a log or a seed: the router sees parsed queries.
import { type BackendAdmission, admissionRouter, mechanicsEntities, readAdmissionLines, type Refusal } from "@areneon/differential";
import {
  batchRunnerOf,
  type BatchRunner,
  type Engine,
  type FeatureConfigs,
  mechanicsQueryHash,
  type NativeAbstain,
  nativeAbstained,
  nativeBatchRunnerOf,
  type NativeProbeBackend,
  type ParsedMechanicsQuery,
  queryFacts,
  type Settled,
} from "@areneon/showdown-bridge";

/** Where one distinct query went. */
export interface RouteCounts {
  /** Answered by the native probe. */
  native: number;
  /** Sent to the pinned probe because the ledger does not admit the query. */
  ledger_routed: number;
  /** Sent to the native probe, abstained, and answered by the pinned probe. */
  abstained: number;
}

/** What a router routed (integers and rule words only: never a query, a team or a seed). */
export interface RouteSummary extends RouteCounts {
  /** Queries asked of the batch, and the distinct ones among them (equal queries of a batch are one). */
  queries: number;
  distinct: number;
  /** Per query kind (`damage`, `speed_order`, `move_outcome`, `stats`). */
  by_kind: Record<string, RouteCounts>;
  /** Why a query did not stay native, counted: `ledger:<entity or pair or kinds>` and `abstained:<entity the layer named>`. */
  by_reason: Record<string, number>;
}

export interface NativeProbeRoute {
  /** The `GenerationOptions.probe_batch` of a run. */
  probe_batch: (engine: Engine, configs: FeatureConfigs) => { configs: FeatureConfigs; batch: BatchRunner };
  /** The counts so far (a copy, keys sorted). */
  summary(): RouteSummary;
}

const sortedRecord = <T>(table: Map<string, T>): Record<string, T> => Object.fromEntries([...table.keys()].sort().map((key) => [key, table.get(key) as T]));

/** A refusal as a reason word: the entity, pair or kind count the router named. */
export function refusalReason(refusal: NonNullable<Refusal>): string {
  if ("entity" in refusal) return `ledger:${refusal.entity}`;
  if ("pair" in refusal) return `ledger:${refusal.pair[0]}|${refusal.pair[1]}`;
  return `ledger:kinds=${refusal.kinds}`;
}

/** The ledger a committed probe admission file holds, read through `readAdmissionLines` for the engine's pin (refused if it is another's). */
export function readProbeLedger(text: string, engine: Pick<Engine, "commit">): BackendAdmission {
  return readAdmissionLines(text, { showdown_commit: engine.commit });
}

/**
 * The router over `native` and `ledger` (null or absent: nothing is admitted). One router may serve many waves: its counts add up.
 */
export function nativeProbeRoute(options: { native: NativeProbeBackend; ledger?: BackendAdmission | null }): NativeProbeRoute {
  const router = admissionRouter(options.ledger ?? null);
  const kinds = new Map<string, RouteCounts>();
  const reasons = new Map<string, number>();
  const total = { queries: 0, distinct: 0 };
  const kindOf = (kind: string): RouteCounts => {
    let counts = kinds.get(kind);
    if (counts === undefined) {
      counts = { native: 0, ledger_routed: 0, abstained: 0 };
      kinds.set(kind, counts);
    }
    return counts;
  };
  const why = (reason: string): void => void reasons.set(reason, (reasons.get(reason) ?? 0) + 1);

  const probe_batch: NativeProbeRoute["probe_batch"] = (engine, configs) => {
    const facts = queryFacts(engine);
    const pinned = batchRunnerOf(engine, configs);
    // The native side is the rows path's own runner: it answers where the layer does and falls back to the pinned probe where it abstains. The wrapper only notes which entity an abstention named.
    const abstentions = new Map<string, string>();
    const watched: NativeProbeBackend = {
      ...options.native,
      run: (batch) =>
        options.native.run(batch).map((settled, i): Settled => {
          if (nativeAbstained(settled)) abstentions.set(mechanicsQueryHash(batch[i] as ParsedMechanicsQuery), (settled as { error: NativeAbstain }).error.entity);
          return settled;
        }),
    };
    const native = nativeBatchRunnerOf(engine, configs, watched);
    const batch: BatchRunner = (queries) => {
      const distinct = new Map<string, ParsedMechanicsQuery>();
      const keys = queries.map((query) => {
        const key = mechanicsQueryHash(query);
        if (!distinct.has(key)) distinct.set(key, query);
        return key;
      });
      total.queries += queries.length;
      total.distinct += distinct.size;
      const toNative: ParsedMechanicsQuery[] = [];
      const toPinned: ParsedMechanicsQuery[] = [];
      for (const query of distinct.values()) {
        const refusal = router.route(mechanicsEntities(facts.describe(query)));
        if (refusal === null) {
          toNative.push(query);
        } else {
          toPinned.push(query);
          kindOf(query.query.kind).ledger_routed += 1;
          why(refusalReason(refusal));
        }
      }
      const answers = new Map<string, Settled>();
      const record = (list: readonly ParsedMechanicsQuery[], settled: readonly Settled[]): void => list.forEach((query, i) => answers.set(mechanicsQueryHash(query), settled[i] as Settled));
      abstentions.clear();
      record(toNative, toNative.length === 0 ? [] : native.batch(toNative));
      for (const query of toNative) {
        const entity = abstentions.get(mechanicsQueryHash(query));
        if (entity === undefined) {
          kindOf(query.query.kind).native += 1;
        } else {
          kindOf(query.query.kind).abstained += 1;
          why(`abstained:${entity}`);
        }
      }
      record(toPinned, toPinned.length === 0 ? [] : pinned.batch(toPinned));
      return keys.map((key) => answers.get(key) as Settled);
    };
    return { configs: pinned.configs, batch };
  };

  return {
    probe_batch,
    summary() {
      const sum: RouteCounts = { native: 0, ledger_routed: 0, abstained: 0 };
      for (const c of kinds.values()) {
        sum.native += c.native;
        sum.ledger_routed += c.ledger_routed;
        sum.abstained += c.abstained;
      }
      return { ...sum, ...total, by_kind: sortedRecord(new Map([...kinds].map(([kind, c]) => [kind, { ...c }]))), by_reason: sortedRecord(reasons) };
    },
  };
}
