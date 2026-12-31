// The writer of finished native games in a thread of its own (`writer-pool.ts` runs one per writer): it owns the engine, the feature set and an audit digest process, and
// writes one record at a time with the function the play process uses without threads (`writeRecordTask`), so the files, the checks and what fails are the same. The
// feature set is the run's own (`featureSetup` of its config); a thread that computes another hash than the play process writes nothing.
import { configuredSetHash, type Engine, featureSetup, loadEngine, NativeAuditError, NativeRecordError, type AuditDifference, type NativeRecordCode, type RecordTask, syntheticTeamHashes, type TrainingRunConfig, type WrittenRecord, writeRecordTask } from "@areneon/showdown-bridge";
import { createBeliefFeatures } from "./belief-features.ts";
import type { ThreadService } from "./check-threads.ts";
import { beliefWorldsFactory } from "./damage-aware-worlds.ts";
import { AuditPortError, defaultAuditPort, type DigestPort } from "./native-audit-port.ts";

/** What a thread is started with. */
export interface WriterServiceSpec {
  config: TrainingRunConfig;
  /** The pinned engine and the feature set of the play process; null for a pair without one. */
  showdown_commit: string;
  feature_set_hash: string | null;
  /** The hashes of the known synthetic teams. */
  known_synthetic: readonly string[];
}

/** An error in a form that crosses threads: the kinds the generation tells apart, and the name and message of any other. */
export type WriterFailure = { kind: "audit"; seen: AuditDifference } | { kind: "record"; code: NativeRecordCode } | { kind: "port"; message: string } | { kind: "other"; name: string; message: string };

/** `digest_ms`: the time the audit's digests took, waiting included, as the play process counts it. */
export type WriterAnswer = { digest_ms: number } & ({ written: WrittenRecord } | { failure: WriterFailure });

export function failureOf(error: unknown): WriterFailure {
  if (error instanceof NativeAuditError) return { kind: "audit", seen: error.seen };
  if (error instanceof NativeRecordError) return { kind: "record", code: error.code };
  if (error instanceof AuditPortError) return { kind: "port", message: error.message };
  const { name, message } = error instanceof Error ? error : new Error("a writer of native games failed");
  return { kind: "other", name, message };
}

/** The error `failure` stands for. */
export function errorOf(failure: WriterFailure): Error {
  if (failure.kind === "audit") return new NativeAuditError(failure.seen);
  if (failure.kind === "record") return new NativeRecordError(failure.code);
  if (failure.kind === "port") return new AuditPortError(failure.message);
  return Object.assign(new Error(failure.message), { name: failure.name });
}

/** `engine`, `port`: test seams. */
export function createWriterService({ config, showdown_commit, feature_set_hash, known_synthetic }: WriterServiceSpec, engine: Engine = loadEngine(process.env.SHOWDOWN_DIR || undefined), port: () => DigestPort = defaultAuditPort): ThreadService<RecordTask, WriterAnswer> {
  if (engine.commit !== showdown_commit) throw new Error("a thread that writes native games loaded another Showdown than the play process");
  const configs = feature_set_hash === null ? undefined : featureSetup(engine, config, beliefWorldsFactory, createBeliefFeatures)?.configs;
  if ((configs === undefined ? null : configuredSetHash(engine, configs)) !== feature_set_hash) throw new Error("a thread that writes native games has another feature set than the play process");
  const known = syntheticTeamHashes(known_synthetic);
  // Opened by the first audited game: without one there is no digest process to start.
  let opened: DigestPort | undefined;
  return {
    async answer(task) {
      let digest_ms = 0;
      try {
        const written = await writeRecordTask(task, {
          engine,
          ...(configs === undefined ? {} : { configs }),
          known_synthetic: known,
          digest: async (...asked) => {
            const began = performance.now();
            try {
              return await (opened ??= port()).digest(...asked);
            } finally {
              digest_ms += performance.now() - began;
            }
          },
        });
        return { digest_ms, written };
      } catch (error) {
        return { digest_ms, failure: failureOf(error) };
      }
    },
    async close() {
      await opened?.close();
    },
  };
}
