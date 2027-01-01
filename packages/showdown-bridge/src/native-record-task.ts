// Writing one finished native game somewhere else than in the play process's own thread: what such a writer is told of the attempt and of the game, as plain data, and
// the call of `writeRecord` it makes from that. There is one way to write a record; this only carries its options across. What cannot be carried (the engine, the feature
// set, the encoder behind the audit) the writer has of its own (`RecordTools`), and whoever starts it holds them to the play process's.
//
// Opponent sheet blocks are not carried: a run that reads them is refused.
import type { FeatureConfigs } from "./candidate-features.ts";
import type { ChunkLimits } from "./chunked-file.ts";
import type { Engine, PokemonSet } from "./engine.ts";
import type { VersionManifest } from "./formats.ts";
import type { TrainingPool } from "./league-generation.ts";
import type { HeldRecord, NativeGameRecord } from "./native-episode.ts";
import type { AuditDigest } from "./native-rows.ts";
import { type WrittenRecord, writeRecord } from "./native-writer.ts";
import { readFeatureRows } from "./feature-recompute.ts";
import type { Player } from "./runner.ts";
import type { SyntheticTeamHashes } from "./team-class.ts";

/** What every record of an attempt is written with. */
export interface AttemptTask {
  dir: string;
  run_id: string;
  /** The pool holds private teams: an Episode is then never of a lower class. */
  private_pool: boolean;
  /** The behaviour ids of the run's own pair: the seats whose rows and training examples are written. */
  own: { policy_id: string; routed_policy_id?: string };
  /** The rows files' directory, for a pair with a feature set. */
  features_dir?: string;
  /** The training examples: their directory and what the loader's setup has beside the pair, the teams and the feature set. */
  train?: { spool_dir: string; private_run?: string; formats?: readonly string[]; limits: ChunkLimits };
}

/** One record and what the plan and the pool say of its game. */
export interface RecordTask {
  attempt: AttemptTask;
  record: NativeGameRecord;
  manifest: VersionManifest;
  sides: Record<Player, string>;
  /** The two teams of the game, as the pool holds them. */
  teams: Record<Player, readonly PokemonSet[]>;
  /** The behaviour ids whose seats of this game have their tensor digests recomputed; none for a game the audit leaves out. */
  audited: readonly string[];
  /** Give back the text of the training examples, not only their file. */
  keep: boolean;
}

/** A `RecordTask` whose record may be held by the thread that writes it. */
export type HeldTask = Omit<RecordTask, "record"> & { record: NativeGameRecord | HeldRecord };

/** Writes the records of an attempt elsewhere; the errors are those of `writeRecord`. */
export type RecordWriter = (task: HeldTask) => Promise<WrittenRecord>;

export interface RecordTools {
  engine: Engine;
  /** The run's feature set; absent for a pair without one. */
  configs?: FeatureConfigs;
  known_synthetic: SyntheticTeamHashes;
  digest: AuditDigest;
}

/** Writes the record of `task` as the play process would. */
export async function writeRecordTask({ attempt, record, manifest, sides, teams, audited, keep }: RecordTask, { engine, configs, known_synthetic, digest }: RecordTools): Promise<WrittenRecord> {
  if ((attempt.features_dir === undefined) !== (configs === undefined)) throw new Error("a record is written with the run's feature set exactly when the run has one");
  // The pool as this one game needs it: its two teams, at the places the record names.
  const held: TrainingPool["teams"][number][] = [];
  for (const player of ["p1", "p2"] as const) held[record.team_indices[player]] = teams[player] as TrainingPool["teams"][number];
  const pool: TrainingPool = { teams: held, hashes: [], known_synthetic, ...(attempt.private_pool ? { private: [] } : {}) };
  const { policy_id, routed_policy_id } = attempt.own;
  const own = (side: string): boolean => side === policy_id || side === routed_policy_id;
  const { train } = attempt;
  const features = attempt.features_dir === undefined || configs === undefined ? undefined : { engine, configs, dir: attempt.features_dir };
  const written = await writeRecord(record, {
    dir: attempt.dir,
    pool,
    run_id: attempt.run_id,
    manifest,
    sides: () => sides,
    ...(features === undefined ? {} : { features, rowsSeat: own }),
    ...(audited.length === 0 ? {} : { audit: digest, auditSeat: (side: string) => audited.includes(side) }),
    ...(train === undefined
      ? {}
      : {
          train: {
            setup: {
              known_synthetic,
              behaviour_policy_id: policy_id,
              ...(routed_policy_id === undefined ? {} : { routed_behaviour_policy_id: routed_policy_id }),
              ...(train.private_run === undefined ? {} : { private_run: train.private_run }),
              ...(features === undefined ? {} : { features: { engine, configs: features.configs, precomputed: readFeatureRows(engine, features.configs, features.dir) } }),
              ...(train.formats === undefined ? {} : { formats: [...train.formats] }),
            },
            spool_dir: train.spool_dir,
            seat: own,
            limits: train.limits,
          },
        }),
  });
  return keep ? written : { ...written, spooled: [] };
}
