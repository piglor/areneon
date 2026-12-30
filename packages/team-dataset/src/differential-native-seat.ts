// The admission of the native `damage-aware@v3` seat (ADR-032 step L4b-2b-ii, ADR-031 `admission/1`, ADR-030 rule 7; #1588): the fresh
// corpus it is held to, and the reader of its record.
//
// The seat is the Rust port in the Rust seat crate (its `native_probe`, `observed` and `damage_aware` modules); the oracle is the TypeScript
// `damage-aware@v3` actor over the pinned probe. The fresh corpus is a function of the backend version alone (`freshSeed`, purpose
// `differential-fresh/1`): the seeded battles of the generator pool whose decisions the TypeScript actor plays and records
// (`recordFreshShard`), and the Rust example `native_seat_admission` replays them through the native seat and writes the record this
// module reads (`readSeatAdmission`). The backend version is the areneon commit of the code under test and the vendored fork's commit
// the native probe is built from: a new commit is a new corpus, never a reused one.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join, relative } from "node:path";
import { jcs } from "@areneon/showdown-bridge";
import { freshCorpusId, freshSeed, readAdmissionLines, sha256Jcs, type Json } from "@areneon/differential";
import {
  ACTIVE_FORMAT,
  type DamageAwareConfig,
  type Engine,
  engineDataPath,
  type GameSpec,
  type GamesRecord,
  type GenerationTeamPool,
  GOLDEN_FORMAT,
  leagueGameStreams,
  loadDamageAwareConfig,
  loadMechanicsConfig,
  newRecordedInto,
  playRecorded,
  type RecorderContext,
  recordedTables,
  type RulesSnapshot,
  type TeamVocabulary,
} from "@areneon/showdown-bridge";

const REPO = new URL("../../..", import.meta.url).pathname;

export const NATIVE_SEAT_KIND = "native-damage-aware";
/** Bumped when the seat's port or the way a decision is compared changes (a new fresh corpus follows from it). */
export const NATIVE_SEAT_FORMAT = 1;
/** The least number of fresh decisions an admission needs (ADR-031 `admission/1`'s item floor for a battle-level backend). */
export const ADMISSION_FLOOR = 200_000;
export const SEAT_RULE = "admission/1";
/** The native probe must have answered at least this share (ppm) of the queries it was asked, the rest abstaining at the layer. */
export const MIN_NATIVE_SHARE_PPM = 500_000;
/** A probe that never started or died is at most this share (ppm) of those queries. */
export const MAX_PROCESS_FAILURE_PPM = 10_000;

export class SeatAdmissionError extends Error {
  override name = "SeatAdmissionError";
}

const COMMIT = /^[0-9a-f]{40}$/;
const identity = (backend_commit: string) => {
  if (!COMMIT.test(backend_commit)) throw new SeatAdmissionError("a backend commit is 40 hex digits");
  return { backend_commit, backend_format: NATIVE_SEAT_FORMAT };
};

/** The fresh corpus of a backend version: its purpose, seed and id. */
export function seatFresh(backend_commit: string, pool: string): { purpose: "differential-fresh/1"; seed: string; corpus_id: string; pool_hash: string } {
  const backend = identity(backend_commit);
  return { purpose: "differential-fresh/1", seed: freshSeed(backend), corpus_id: freshCorpusId(backend), pool_hash: pool };
}

/** The identity of the pool a corpus draws from: the team hashes in pool order. */
export const seatPoolHash = (pool: GenerationTeamPool): string => sha256Jcs({ hashes: [...pool.hashes], purpose: "native-seat-pool/1" });

/**
 * The battle at `index` of the fresh corpus: a function of the fresh seed and the pool alone. The seat the actor plays alternates, the
 * other seat alternates between `random-legal` and `pending-first` (so refused pending candidates are met).
 */
export function freshSpec(pool: GenerationTeamPool, seed: string, index: number): GameSpec {
  const streams = leagueGameStreams(`fresh-${seed}/native-seat`, 1, index);
  const teams = { p1: pool.teams[streams.team_draws.p1 % pool.teams.length] as GameSpec["teams"]["p1"], p2: pool.teams[streams.team_draws.p2 % pool.teams.length] as GameSpec["teams"]["p2"] };
  return {
    corpus: "fresh",
    battle: `f${index}`,
    pair: null,
    seat: index % 2 === 0 ? "p1" : "p2",
    opponent: Math.floor(index / 2) % 2 === 0 ? "random-legal" : "pending-first",
    seed: streams.seed,
    teams,
    actor_seeds: { p1: streams.baseline_seed, p2: (streams.baseline_seed ^ 0x9e3779b9) >>> 0 },
  };
}

export interface FreshShardOptions {
  engine: Engine;
  vocabulary: TeamVocabulary;
  snapshot: RulesSnapshot;
  pool: GenerationTeamPool;
  backend_commit: string;
  /** This shard's index and the number of shards: battles `index`, `index + of`, ... */
  shard: { index: number; of: number };
  /** Play battles until the shard holds at least this many decisions. */
  decisions: number;
  max_turns: number;
}

export interface FreshShard extends GamesRecord {
  fresh: ReturnType<typeof seatFresh>;
  shard: { index: number; of: number };
}

/** One shard of the fresh corpus: the TypeScript actor's recorded games (the format of `fixtures/loop/<format>/damage-aware-v3/games.json` plus `fresh` and `shard`). */
export async function recordFreshShard(options: FreshShardOptions): Promise<FreshShard> {
  const { engine, vocabulary, snapshot, pool, shard } = options;
  if (!Number.isInteger(shard.index) || !Number.isInteger(shard.of) || shard.of < 1 || shard.index < 0 || shard.index >= shard.of) throw new SeatAdmissionError("a shard is index/of with 0 <= index < of");
  const fresh = seatFresh(options.backend_commit, seatPoolHash(pool));
  const ctx: RecorderContext = { engine, vocabulary, snapshot, config: loadDamageAwareConfig("v3", vocabulary) as DamageAwareConfig, mechanics: loadMechanicsConfig(GOLDEN_FORMAT) };
  const into = newRecordedInto();
  const games: GamesRecord["games"] = [];
  let decisions = 0;
  for (let index = shard.index; decisions < options.decisions; index += shard.of) {
    const game = await playRecorded(ctx, into, freshSpec(pool, fresh.seed, index), options.max_turns);
    games.push(game);
    decisions += game.decisions.length;
  }
  const tables = recordedTables(ctx, into);
  return { schema_version: 1, kind: "damage-aware-games", data_class: "synthetic", policy_id: "damage-aware@v3", format_id: GOLDEN_FORMAT, engine_commit: engine.commit, max_turns: options.max_turns, fresh, shard, games, legality: tables.legality, probe: tables.probe };
}

/** The longest shard text written: V8's string limit is 2^29 - 24 UTF-16 units (about 536 million); a shard of that size is too big to read back in one piece too. */
export const MAX_SHARD_CHARS = 2 ** 29 - 24;

/**
 * The bytes of a shard file: its canonical form and a newline (the same bytes the script always wrote). A shard is one string, so one with
 * too many decisions passes the engine's string limit; that fails closed here with the rule, never with a bare `RangeError` out of `jcs`.
 */
export function shardText(shard: FreshShard, maxChars: number = MAX_SHARD_CHARS): string {
  const rule = new SeatAdmissionError("a shard is one string and must stay under the engine's string limit: record it with fewer decisions (more shards)");
  let text: string;
  try {
    text = `${jcs(shard as unknown as Json)}\n`;
  } catch (error) {
    if (error instanceof RangeError && error.message.includes("Invalid string length")) throw rule;
    throw error;
  }
  if (text.length > maxChars) throw rule;
  return text;
}

/** The record the Rust example writes, as one line `{record, record_hash}`. */
export interface SeatAdmission {
  schema_version: 1;
  kind: typeof NATIVE_SEAT_KIND | "native-seat-admission";
  rule: typeof SEAT_RULE;
  policy_id: "damage-aware@v3";
  backend: { kind: typeof NATIVE_SEAT_KIND; backend_format: number; backend_commit: string; probe_commit: string };
  /** SHA-256 of the bytes of the ledger the run routed by (the verifier reads that ledger in full). */
  ledger_sha256: string;
  /** SHA-256 of the bytes of the engine's form table the run named Mega formes by (#1687); absent when the run named none. */
  form_table_sha256?: string;
  /** The hash of the tables the seat read (`seatTablesSha256`); absent in a record made before it was written. */
  seat_tables_sha256?: string;
  showdown_commit: string;
  fresh: ReturnType<typeof seatFresh>;
  games: number;
  decisions: number;
  scored_decisions: number;
  choice_differences: number;
  count_differences: number;
  query_sequence_differences: number;
  structure_differences: number;
  examples: string[];
  queries: { compared: number; abstained: number; differing: number; differing_key_hashes: string[] };
  routing: { native: number; unadmitted: number; abstained: Record<string, number> };
  shadow: { rate_ppm: number; sampled: number; equal: number; differences: number; reference_errors: number };
  min_decisions: number;
  admitted: boolean;
}

/**
 * The files the seat reads its tables from, by what they are, relative to the repository root: what `seat_tables_sha256` of
 * `crates/areneon-loop/src/observed.rs` reads (CI compares the two hashes).
 */
export function seatTableFiles(root: string, format: string = ACTIVE_FORMAT): Record<string, string> {
  const golden = (name: string): string => `fixtures/showdown/${format}/${name}`;
  const vocabulary = golden("team-vocabulary.json");
  const { showdown_commit } = JSON.parse(readFileSync(join(root, vocabulary), "utf8")) as { showdown_commit: string };
  return {
    assumed_config: `config/baselines/damage-aware.v1.${showdown_commit.slice(0, 8)}.json`,
    assumed_names: golden("assumed-set-names.json"),
    baseline: "config/baselines/damage-aware.v3.json",
    cosmetic_forms: golden("cosmetic-forms.json"),
    engine_data: relative(REPO, engineDataPath(format)),
    mechanics: `config/mechanics/${format}.json`,
    reader_names: "fixtures/native-observation/public-view/data.json",
    team_vocabulary: vocabulary,
    volatile_copy: `ml/areneon_ml/reducer/data/volatile-copy.${format}.json`,
  };
}

/** One hash over the seat's tables: SHA-256 of the canonical JSON of each table's SHA-256 by its name. */
export const seatTablesSha256 = (root: string, format: string = ACTIVE_FORMAT): string =>
  sha256Jcs(Object.fromEntries(Object.entries(seatTableFiles(root, format)).map(([name, file]) => [name, createHash("sha256").update(readFileSync(join(root, file))).digest("hex")])));

/** Total differences of every kind: an admission has none. */
export const seatDifferences = (r: SeatAdmission): number => r.choice_differences + r.count_differences + r.query_sequence_differences + r.structure_differences + r.queries.differing + r.shadow.differences;

/** Whether the native probe took part: it answered, was compared, was shadowed, mostly answered what it was asked and mostly started. */
export function nativeParticipated(r: SeatAdmission): boolean {
  const abstained = Object.values(r.routing.abstained).reduce((n, v) => n + v, 0);
  const attempted = r.routing.native + abstained;
  const failures = r.routing.abstained["native:process"] ?? 0;
  return (
    r.queries.compared > 0 &&
    r.routing.native > 0 &&
    r.shadow.sampled > 0 &&
    BigInt(r.routing.native) * 1_000_000n >= BigInt(attempted) * BigInt(MIN_NATIVE_SHARE_PPM) &&
    BigInt(failures) * 1_000_000n <= BigInt(attempted) * BigInt(MAX_PROCESS_FAILURE_PPM)
  );
}

/**
 * Read the admission record of a backend version: the line is `{record, record_hash}`, the hash is the SHA-256 of the record's
 * canonical JSON, the fresh corpus is the version's own, the ledger the run routed by is the file given (`ledger`: its bytes hash to
 * `ledger_sha256`, and it is read in full as a `BackendAdmission` of the vendored fork's commit and the pinned engine, so a doctored
 * ledger is refused), and `admitted` is what the floors say: zero differences of any kind, at least `ADMISSION_FLOOR` decisions, and
 * evidence that the native probe took part (`nativeParticipated`). A record that names the tables its seat read is held to
 * `seat_tables`, the hash of this checkout's; one made before that has no such field and is read as before. The record's `min_decisions` may be lower than the floor (a smoke
 * run) but then it is not admitted.
 */
export function readSeatAdmission(text: string, expected: { backend_commit: string; probe_commit: string; showdown_commit: string; ledger: string; form_table?: string; seat_tables?: string }): SeatAdmission {
  const lines = text.split("\n").filter((line) => line !== "");
  if (lines.length !== 1) throw new SeatAdmissionError("an admission record is one line");
  const wrapped = JSON.parse(lines[0] as string) as { record: SeatAdmission; record_hash: string };
  const r = wrapped.record;
  if (sha256Jcs(r as unknown as Json) !== wrapped.record_hash) throw new SeatAdmissionError("the record does not match its hash");
  if (r.rule !== SEAT_RULE || r.policy_id !== "damage-aware@v3" || r.backend.kind !== NATIVE_SEAT_KIND || r.backend.backend_format !== NATIVE_SEAT_FORMAT) throw new SeatAdmissionError("the record is of another backend or rule");
  if (r.backend.backend_commit !== expected.backend_commit || r.backend.probe_commit !== expected.probe_commit || r.showdown_commit !== expected.showdown_commit) throw new SeatAdmissionError("the record is of another backend version");
  if (createHash("sha256").update(expected.ledger).digest("hex") !== r.ledger_sha256) throw new SeatAdmissionError("the record was made under another ledger");
  const forms = expected.form_table === undefined ? undefined : createHash("sha256").update(expected.form_table).digest("hex");
  if (r.form_table_sha256 !== forms) throw new SeatAdmissionError("the record was made under another form table");
  if (r.seat_tables_sha256 !== undefined && r.seat_tables_sha256 !== expected.seat_tables) throw new SeatAdmissionError("the record was made with other seat tables");
  try {
    readAdmissionLines(expected.ledger, { showdown_commit: expected.showdown_commit });
  } catch (error) {
    throw new SeatAdmissionError(`the ledger does not verify: ${(error as Error).message}`);
  }
  const fresh = seatFresh(expected.backend_commit, r.fresh.pool_hash);
  if (r.fresh.seed !== fresh.seed || r.fresh.corpus_id !== fresh.corpus_id || r.fresh.purpose !== fresh.purpose) throw new SeatAdmissionError("the fresh corpus is not the backend version's fresh draw");
  if (r.queries.compared < 0 || r.decisions < 0) throw new SeatAdmissionError("negative counts");
  const admitted = seatDifferences(r) === 0 && r.decisions >= ADMISSION_FLOOR && r.min_decisions >= ADMISSION_FLOOR && nativeParticipated(r);
  if (r.admitted !== admitted) throw new SeatAdmissionError("the record's verdict is not what its counts say");
  return r;
}
