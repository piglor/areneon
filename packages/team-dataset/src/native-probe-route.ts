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
import { AdmissionError, admissionHash, type BackendAdmission, admissionRouter, mechanicsEntities, readAdmissionLines, type Refusal } from "@areneon/differential";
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
import { NATIVE_KIND } from "./differential-native.ts";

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
  /** Frames the native process answered and restarts after a dead process (read off the backend): a restart is a dead process, not a layer abstention. */
  frames: number;
  restarts: number;
}

/** The counts of the router alone (what `drain` returns): the backend's frames and restarts are cumulative and only in `summary`. */
export type RouteDrain = Omit<RouteSummary, "frames" | "restarts">;

export interface NativeProbeRoute {
  /** The `GenerationOptions.probe_batch` of a run. */
  probe_batch: (engine: Engine, configs: FeatureConfigs) => { configs: FeatureConfigs; batch: BatchRunner };
  /** The counts so far (a copy, keys sorted). */
  summary(): RouteSummary;
  /** The counts since the last `drain` (a wave's), then reset; `summary` stays cumulative. */
  drain(): RouteDrain;
  /** Closes the native backend. */
  close(): void;
}

const sortedRecord = <T>(table: Map<string, T>): Record<string, T> => Object.fromEntries([...table.keys()].sort().map((key) => [key, table.get(key) as T]));

/** A refusal as a reason word: the entity, pair or kind count the router named. */
export function refusalReason(refusal: NonNullable<Refusal>): string {
  if ("entity" in refusal) return `ledger:${refusal.entity}`;
  if ("pair" in refusal) return `ledger:${refusal.pair[0]}|${refusal.pair[1]}`;
  return `ledger:kinds=${refusal.kinds}`;
}

/**
 * The ledger a committed probe admission file holds, read through `readAdmissionLines` for the engine's pin and refused (fail
 * closed) unless it is a native-probe, mechanics-query ledger of the live backend's format and commit and, when named, of the
 * expected `admission_hash`.
 */
export function readProbeLedger(text: string, engine: Pick<Engine, "commit">, native: Pick<NativeProbeBackend, "backend_format" | "backend_commit">, expected: { admission_hash?: string } = {}): BackendAdmission {
  const ledger = readAdmissionLines(text, { showdown_commit: engine.commit });
  if (ledger.backend.kind !== NATIVE_KIND) throw new AdmissionError(`the ledger is for a ${ledger.backend.kind} backend, not the native probe`);
  if (ledger.level !== "mechanics-query") throw new AdmissionError(`the ledger is of level ${ledger.level}, not mechanics-query`);
  if (ledger.backend.backend_format !== native.backend_format) throw new AdmissionError("the ledger is for another backend format than the live native probe");
  if (ledger.backend.backend_commit !== native.backend_commit) throw new AdmissionError("the ledger is for another backend commit than the live native probe");
  if (expected.admission_hash !== undefined && admissionHash(ledger) !== expected.admission_hash) throw new AdmissionError("the ledger is not the one named: its admission_hash differs");
  return ledger;
}

/**
 * The router over `native` and `ledger` (null or absent: nothing is admitted). One router may serve many waves: its counts add up.
 */
export function nativeProbeRoute(options: { native: NativeProbeBackend; ledger?: BackendAdmission | null }): NativeProbeRoute {
  const router = admissionRouter(options.ledger ?? null);
  interface Window {
    kinds: Map<string, RouteCounts>;
    reasons: Map<string, number>;
    queries: number;
    distinct: number;
  }
  const fresh = (): Window => ({ kinds: new Map(), reasons: new Map(), queries: 0, distinct: 0 });
  const all = fresh();
  let wave = fresh();
  const kindOf = (kind: string): RouteCounts[] =>
    [all, wave].map((w) => {
      let counts = w.kinds.get(kind);
      if (counts === undefined) {
        counts = { native: 0, ledger_routed: 0, abstained: 0 };
        w.kinds.set(kind, counts);
      }
      return counts;
    });
  const bump = (kind: string, field: keyof RouteCounts): void => kindOf(kind).forEach((c) => void (c[field] += 1));
  const why = (reason: string): void => [all, wave].forEach((w) => void w.reasons.set(reason, (w.reasons.get(reason) ?? 0) + 1));

  const probe_batch: NativeProbeRoute["probe_batch"] = (engine, configs) => {
    const facts = queryFacts(engine);
    const pinned = batchRunnerOf(engine, configs);
    // The native side is the rows path's own runner: it answers where the layer does and falls back to the pinned probe where it abstains. The wrapper only notes which entity an abstention named.
    // Shared by the batches of this wave: sound because a batch runs synchronously to its end (no await, one thread), so no two batches interleave. `NativeAbstain.entity` is a bounded id (`<kind>:<id>` of a rule entity or a fixed word such as `native:process`), never a value from a query.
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
      for (const w of [all, wave]) {
        w.queries += queries.length;
        w.distinct += distinct.size;
      }
      const toNative: ParsedMechanicsQuery[] = [];
      const toPinned: ParsedMechanicsQuery[] = [];
      for (const query of distinct.values()) {
        let refusal: string | null;
        try {
          const found = router.route(mechanicsEntities(facts.describe(query)));
          refusal = found === null ? null : refusalReason(found);
        } catch {
          // A query whose entities cannot be read is never the native probe's: the pinned probe answers (or refuses) it.
          refusal = "ledger:undescribable";
        }
        if (refusal === null) {
          toNative.push(query);
        } else {
          toPinned.push(query);
          bump(query.query.kind, "ledger_routed");
          why(refusal);
        }
      }
      const answers = new Map<string, Settled>();
      const record = (list: readonly ParsedMechanicsQuery[], settled: readonly Settled[]): void => list.forEach((query, i) => answers.set(mechanicsQueryHash(query), settled[i] as Settled));
      abstentions.clear();
      record(toNative, toNative.length === 0 ? [] : native.batch(toNative));
      for (const query of toNative) {
        const entity = abstentions.get(mechanicsQueryHash(query));
        if (entity === undefined) {
          bump(query.query.kind, "native");
        } else {
          bump(query.query.kind, "abstained");
          why(`abstained:${entity}`);
        }
      }
      record(toPinned, toPinned.length === 0 ? [] : pinned.batch(toPinned));
      return keys.map((key) => answers.get(key) as Settled);
    };
    return { configs: pinned.configs, batch };
  };

  const report = (w: Window): RouteDrain => {
    const sum: RouteCounts = { native: 0, ledger_routed: 0, abstained: 0 };
    for (const c of w.kinds.values()) {
      sum.native += c.native;
      sum.ledger_routed += c.ledger_routed;
      sum.abstained += c.abstained;
    }
    return { ...sum, queries: w.queries, distinct: w.distinct, by_kind: sortedRecord(new Map([...w.kinds].map(([kind, c]) => [kind, { ...c }]))), by_reason: sortedRecord(w.reasons) };
  };

  return {
    probe_batch,
    summary: () => ({ ...report(all), frames: options.native.counts.frames, restarts: options.native.counts.restarts }),
    drain() {
      const out = report(wave);
      wave = fresh();
      return out;
    },
    close: () => options.native.close(),
  };
}
