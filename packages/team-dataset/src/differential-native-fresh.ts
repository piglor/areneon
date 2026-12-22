// The fresh admission corpus of the native probe, chosen by the run (M-B item P2, #1539): which feature sets' queries it holds and which
// team pool its battles are drawn from. A ledger admits only the entities its corpus reaches, so the corpus must hold the queries a run
// asks (`probe-outcome/1`'s `move_outcome`, not only `probe-damage/2`'s damage, speed order and stats) on the pool the run plays.
//
// Identity. `verifyLedger` binds a fresh corpus's `seed` to the backend version (`freshSeed`), so the seed cannot carry the feature sets;
// the corpus id does: it is `freshCorpusId(backend)` for `probe-damage/2` alone (the original corpus, unchanged bytes) and a hash of the
// seed and the sorted feature sets otherwise, so a ledger of one corpus is never mistaken for another's. The pool is the corpus's `pool`
// (`poolHash`: the team hashes in pool order).
import { ACTIVE_FORMAT } from "@areneon/showdown-bridge";
import { freshCorpusId, freshSeed, type CorpusSpec, mechanicsEntities, sha256Jcs } from "@areneon/differential";
import { type Engine, type GenerationTeamPool, type TeamSheets, type MechanicsResult, noteObservation, observationOf, type ProbeBackend, queryFacts, type RandomBattleFile, type ParsedMechanicsQuery, type Settled } from "@areneon/showdown-bridge";
import { datasetHash, readDataset } from "./dataset-reader.ts";
import { isOpenPairBattle } from "./differential-battle.ts";
import { builderQueries, CAMPAIGN_FEATURE_SETS, type CampaignFeatureSet, SHEET_FEATURE_SET, nativeRegression, type NativeCorpusRun, type NativeHarness } from "./differential-native.ts";
import { COMMITTED_CORPORA, DIFFERENTIAL_FEATURE_SETS } from "./differential-mechanics.ts";
import { loadFixtureInputs } from "./fixtures.ts";
import { datasetPoolDetail } from "./loop-pool.ts";
import { armPoolDetail, parsePoolSpec } from "./native-engine-arm-cli.ts";

export type FeatureSetId = CampaignFeatureSet;

export class FreshCorpusError extends Error {
  override name = "FreshCorpusError";
}

/** The feature sets of the original fresh corpus: the one `probe-damage/2` builds (it holds `/1`'s rows by the same code). */
export const ORIGINAL_FEATURE_SETS: readonly FeatureSetId[] = ["probe-damage/2"];

/**
 * `--feature-sets` as a list: absent means every set the self-differential runs; otherwise a comma list of them, each once. The result
 * is in `CAMPAIGN_FEATURE_SETS`' order, so the id does not depend on how the list was spelled.
 */
export function parseFeatureSets(text: string | undefined): FeatureSetId[] {
  if (text === undefined) return [...DIFFERENTIAL_FEATURE_SETS];
  const named = text.split(",");
  for (const name of named) if (!(CAMPAIGN_FEATURE_SETS as readonly string[]).includes(name)) throw new FreshCorpusError(`--feature-sets names only ${CAMPAIGN_FEATURE_SETS.join(", ")} (comma separated)`);
  if (new Set(named).size !== named.length) throw new FreshCorpusError("--feature-sets names each feature set once");
  return CAMPAIGN_FEATURE_SETS.filter((set) => named.includes(set));
}

/** What a fresh corpus holds beside its feature sets; absent members leave its id as it always was. */
export interface FreshScope {
  /**
   * The number of its first battle (default 0). The seed is bound to the backend version, so a second corpus of one version takes other
   * battles of the same seed: a battle's teams and draws come from a hash of the seed and its number.
   */
  first?: number;
  /**
   * Entities a known error of the backend concerns (sorted): a query that names one is compared and reported, but is no evidence, so the
   * ledger does not admit the entity and every reader sends its queries to the pinned probe.
   */
  left_out?: readonly string[];
}

/** `--first` and `--leave-out` as a scope: a battle number, and a comma list of entity ids, each once. */
export function parseScope(first: string | undefined, leftOut: string | undefined): FreshScope {
  const from = Number(first ?? "0");
  if (!Number.isSafeInteger(from) || from < 0) throw new FreshCorpusError("--first is the number of a battle, from 0");
  const ids = leftOut === undefined || leftOut === "" ? [] : leftOut.split(",").sort();
  if (ids.some((id) => !/^(ability|item|move|species|status):[a-z0-9]+$/.test(id))) throw new FreshCorpusError("--leave-out names entities (<kind>:<id>, comma separated): an ability, an item, a move, a species or a status");
  if (new Set(ids).size !== ids.length) throw new FreshCorpusError("--leave-out names each entity once");
  return { ...(from === 0 ? {} : { first: from }), ...(ids.length === 0 ? {} : { left_out: ids }) };
}

/** The spec of the fresh corpus of a backend version over `pool` holding the queries of `featureSets` in `scope` (the original corpus's, id and all, for `probe-damage/2` alone in the whole scope). */
export function freshCorpusSpec(backend: Parameters<typeof freshSeed>[0], pool: string, featureSets: readonly FeatureSetId[], scope: FreshScope = {}): CorpusSpec {
  if (featureSets.length === 0) throw new FreshCorpusError("a fresh corpus holds the queries of at least one feature set");
  const seed = freshSeed(backend);
  const original = Object.keys(scope).length === 0 && featureSets.length === ORIGINAL_FEATURE_SETS.length && featureSets.every((set, i) => set === ORIGINAL_FEATURE_SETS[i]);
  const id = original ? freshCorpusId(backend) : `fresh-${sha256Jcs({ ...(scope.first === undefined ? {} : { first: scope.first }), feature_sets: [...featureSets], ...(scope.left_out === undefined ? {} : { left_out: [...scope.left_out] }), purpose: "native-probe-fresh/2", seed }).slice(0, 16)}`;
  return { id, kind: "fresh", seed, pool };
}

/**
 * The regime battle `index` of a fresh corpus is played in: open for `probe-damage-sheet/1`, closed for every other set; a corpus with
 * both kinds plays one of every two battles open, which of the two by the seed (so every split into shards agrees).
 */
export function freshSheets(seed: string, featureSets: readonly FeatureSetId[], index: number): TeamSheets {
  if (!featureSets.includes(SHEET_FEATURE_SET)) return "closed";
  return featureSets.length === 1 || isOpenPairBattle(seed, index, 1) ? "open" : "closed";
}

/**
 * The queries the builders of `featureSets` issue at every request of both seats of `battles`, the oracle answering each as asked (one memo
 * per game, seat and set). Open-sheet battles are asked by `probe-damage-sheet/1` alone and closed ones by the other sets.
 */
export function freshQueries(h: Pick<NativeHarness, "engine" | "configs">, battles: readonly RandomBattleFile[], oracle: ProbeBackend, featureSets: readonly FeatureSetId[], sheets: TeamSheets = "closed"): ParsedMechanicsQuery[] {
  return featureSets.filter((set) => (set === SHEET_FEATURE_SET) === (sheets === "open")).flatMap((set) => builderQueries(h as NativeHarness, battles, oracle, set, sheets));
}

/** The committed corpora as regression corpora of `featureSets` (default: every set the self-differential runs), corpus by corpus. */
export function regressionRuns(h: NativeHarness, limit?: number, featureSets: readonly FeatureSetId[] = DIFFERENTIAL_FEATURE_SETS, run: typeof nativeRegression = nativeRegression): NativeCorpusRun[] {
  return COMMITTED_CORPORA.flatMap((corpus) => featureSets.map((set) => run(h, corpus, limit, set)));
}

const FIXTURES_DIR = new URL(`../../../fixtures/teams/${ACTIVE_FORMAT}/datasets/fixtures-v1/`, import.meta.url).pathname;

/**
 * The team pool of a fresh corpus: `fixtures` (the default: the committed fixtures-v1 dataset, as before) or `dataset:<dir>` (a verified
 * dataset's dev and training splits through the loop's own pool function, with its `excluded_abilities`; never validation). The pool
 * is what the ledger's corpus names by `poolHash`.
 */
export function freshPool(engine: Engine, format: string, spec: string | undefined): GenerationTeamPool {
  const parsed = parsePoolSpec(spec);
  if (parsed.kind === "dataset") return armPoolDetail(engine, parsed.dir).pool;
  const dataset = readDataset(FIXTURES_DIR, loadFixtureInputs(engine, format, FIXTURES_DIR));
  return datasetPoolDetail(engine, { format_id: format, team_dataset: { path: FIXTURES_DIR, dataset_hash: datasetHash(dataset) }, generation: { excluded_abilities: ["Illusion"] } } as never).pool;
}

/** The entities of a query that `scope` leaves out of the evidence. */
export function leftOutOf(engine: Engine, scope: FreshScope): (query: ParsedMechanicsQuery) => string[] {
  const facts = queryFacts(engine);
  const known = new Set(scope.left_out ?? []);
  return known.size === 0 ? () => [] : (query) => mechanicsEntities(facts.describe(query)).filter((id) => known.has(id));
}

/** What a shard's `done` line names of the corpus it belongs to; the `ledger` run refuses a shard of another corpus (feature sets, backend version) or pool. */
export const shardTag = (spec: CorpusSpec): { corpus: string; pool: string } => ({ corpus: spec.id, pool: spec.pool });

export function checkShardTag(line: { battle: number; corpus?: string; pool?: string }, spec: CorpusSpec): void {
  if (line.corpus !== spec.id || line.pool !== spec.pool) throw new FreshCorpusError(`shard battle ${line.battle} belongs to another fresh corpus or pool (feature sets, fork commit or pool differ): regenerate the shards`);
}

/** A shard line's `oracle`: the pinned probe's settled answer, with the `queue_read` note the probe registered on it (absent when none). */
export function recordOracle(s: Settled): unknown {
  if (!s.ok) return { ok: false, error: { name: (s.error as Error).name, message: (s.error as Error).message } };
  const note = observationOf(s.result as MechanicsResult);
  return { ok: true, result: s.result, ...(note === undefined ? {} : { queue_read: note.queue_read }) };
}

/** A shard line's `oracle` read back: the recorded result with its note re-attached, or the refusal; anything else is refused. */
export function readRecordedOracle(value: unknown): Settled {
  if (typeof value !== "object" || value === null) throw new FreshCorpusError("a shard line's oracle must be an object");
  const o = value as { ok?: unknown; result?: unknown; queue_read?: unknown; error?: { name?: unknown; message?: unknown } };
  if (o.ok === true) {
    if (typeof o.result !== "object" || o.result === null) throw new FreshCorpusError("a shard line's answered oracle must carry a result");
    if (o.queue_read !== undefined && typeof o.queue_read !== "boolean") throw new FreshCorpusError("a shard line's queue_read note must be a boolean when present");
    const result = o.result as MechanicsResult;
    if (typeof o.queue_read === "boolean") noteObservation(result, { queue_read: o.queue_read });
    return { ok: true, result };
  }
  if (o.ok === false && typeof o.error?.name === "string" && typeof o.error.message === "string") return { ok: false, error: Object.assign(new Error(o.error.message), { name: o.error.name }) };
  throw new FreshCorpusError("a shard line's oracle must be an answer or a refusal");
}
