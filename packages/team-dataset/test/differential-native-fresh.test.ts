// The fresh admission corpus of the native probe over chosen feature sets and a chosen pool (M-B item P2, #1539). Pinned side only: no
// native binary is needed (the byte-equality of the native answers is `differential-native.test.ts`'s, in the `ninjask` CI job).
import { admissionLines, buildLedger, freshCorpusId, freshSeed, readAdmissionLines, addItem, newTally, MIN_FRESH_ITEMS, N_EXERCISED, admissionRouter } from "@areneon/differential";
import { loadEngine, mechanicsQueryHash, probeBackend, queryFacts } from "@areneon/showdown-bridge";
import { mechanicsEntities } from "@areneon/differential";
import { describe, expect, it } from "vitest";
import { datasetHash, readDataset } from "../src/dataset-reader.ts";
import { COMMITTED_CORPORA, corpusBattles, DIFFERENTIAL_FEATURE_SETS, harnessConfigs, remembering } from "../src/differential-mechanics.ts";
import { poolHash } from "../src/differential-native.ts";
import { checkShardTag, freshCorpusSpec, freshPool, freshQueries, FreshCorpusError, parseFeatureSets, regressionRuns, shardTag } from "../src/differential-native-fresh.ts";
import { loadFixtureInputs } from "../src/fixtures.ts";
import { datasetPoolDetail } from "../src/loop-pool.ts";
import { PoolSpecError } from "../src/native-engine-arm-cli.ts";

const FORMAT = "gen9championsvgc2026regmc";
const engine = loadEngine();
const backend = { backend_commit: "c".repeat(40), backend_format: 1 };
const FIXTURES = new URL("../../../fixtures/teams/gen9championsvgc2026regmc/datasets/fixtures-v1/", import.meta.url).pathname;
const POOL = "9".repeat(64);

describe("the feature sets of a fresh corpus", () => {
  it("default to every set the self-differential runs, in its order, whatever the spelling", () => {
    expect(parseFeatureSets(undefined)).toEqual([...DIFFERENTIAL_FEATURE_SETS]);
    expect(parseFeatureSets("probe-outcome/1,probe-damage/2")).toEqual([...DIFFERENTIAL_FEATURE_SETS]);
    expect(parseFeatureSets("probe-outcome/1")).toEqual(["probe-outcome/1"]);
  });
  it("refuse an unknown set and a repeated one", () => {
    expect(() => parseFeatureSets("probe-damage/9")).toThrow(FreshCorpusError);
    expect(() => parseFeatureSets("probe-damage/2,probe-damage/2")).toThrow(/once/);
  });
});

describe("the identity of a fresh corpus", () => {
  it("is the original corpus's for probe-damage/2 alone, so its ledger keeps its bytes", () => {
    const spec = freshCorpusSpec(backend, POOL, ["probe-damage/2"]);
    expect(spec).toEqual({ id: freshCorpusId(backend), kind: "fresh", seed: freshSeed(backend), pool: POOL });
  });
  it("names the feature sets: another set or another list is another corpus id, the seed stays the backend version's (verifyLedger binds it) and the pool is in the spec", () => {
    const both = freshCorpusSpec(backend, POOL, [...DIFFERENTIAL_FEATURE_SETS]);
    const outcome = freshCorpusSpec(backend, POOL, ["probe-outcome/1"]);
    const original = freshCorpusSpec(backend, POOL, ["probe-damage/2"]);
    expect(new Set([both.id, outcome.id, original.id]).size).toBe(3);
    expect(both.seed).toBe(freshSeed(backend));
    expect(both.pool).toBe(POOL);
    expect(freshCorpusSpec({ ...backend, backend_commit: "d".repeat(40) }, POOL, [...DIFFERENTIAL_FEATURE_SETS]).id).not.toBe(both.id);
    expect(() => freshCorpusSpec(backend, POOL, [])).toThrow(FreshCorpusError);
  });
  it("is checked on every shard line: another corpus or another pool is refused", () => {
    const spec = freshCorpusSpec(backend, POOL, [...DIFFERENTIAL_FEATURE_SETS]);
    expect(() => checkShardTag({ battle: 3, ...shardTag(spec) }, spec)).not.toThrow();
    expect(() => checkShardTag({ battle: 3, ...shardTag(freshCorpusSpec(backend, POOL, ["probe-damage/2"])) }, spec)).toThrow(/another fresh corpus/);
    expect(() => checkShardTag({ battle: 3, ...shardTag({ ...spec, pool: "8".repeat(64) }) }, spec)).toThrow(/another fresh corpus/);
    expect(() => checkShardTag({ battle: 3 }, spec)).toThrow(/another fresh corpus/);
  });
});

describe("the regression corpora", () => {
  it("run once per committed corpus and per feature set the self-differential runs, corpus by corpus", () => {
    const seen: string[] = [];
    const run = ((_h: unknown, corpus: { id: string }, limit: number | undefined, set: string) => (seen.push(`${corpus.id} ${set} ${limit}`), { tally: { spec: { id: `${corpus.id}/${set}` } } })) as never;
    const runs = regressionRuns({} as never, 1, undefined, run);
    expect(runs).toHaveLength(COMMITTED_CORPORA.length * DIFFERENTIAL_FEATURE_SETS.length);
    expect(seen).toEqual(COMMITTED_CORPORA.flatMap((c) => DIFFERENTIAL_FEATURE_SETS.map((set) => `${c.id} ${set} 1`)));
    expect(regressionRuns({} as never, undefined, ["probe-outcome/1"], run)).toHaveLength(COMMITTED_CORPORA.length);
  });
});

describe("the pool of a fresh corpus", () => {
  it("defaults to today's pool, and `fixtures` is the same pool", () => {
    const dataset = readDataset(FIXTURES, loadFixtureInputs(engine, FORMAT, FIXTURES));
    const today = datasetPoolDetail(engine, { format_id: FORMAT, team_dataset: { path: FIXTURES, dataset_hash: datasetHash(dataset) }, generation: { excluded_abilities: ["Illusion"] } } as never).pool;
    expect(poolHash(freshPool(engine, FORMAT, undefined))).toBe(poolHash(today));
    expect(poolHash(freshPool(engine, FORMAT, "fixtures"))).toBe(poolHash(today));
  }, 120_000);
  it("dataset:DIR reads a verified dataset through the loop's pool (the fixtures directory gives the default pool), and refuses another spelling", () => {
    expect(poolHash(freshPool(engine, FORMAT, `dataset:${FIXTURES}`))).toBe(poolHash(freshPool(engine, FORMAT, undefined)));
    expect(() => freshPool(engine, FORMAT, "elsewhere")).toThrow(PoolSpecError);
    expect(() => freshPool(engine, FORMAT, "dataset:")).toThrow(PoolSpecError);
  }, 120_000);
});

describe("the queries of the fresh corpus, answered by the pinned probe alone", () => {
  const h = { engine, configs: harnessConfigs(engine) };
  const battles = corpusBattles((COMMITTED_CORPORA[0] as { dir: string }).dir, 1);
  const kinds = (sets: Parameters<typeof freshQueries>[3]) => {
    const oracle = remembering(probeBackend(engine, { config: h.configs.oracle, snapshot: h.configs.snapshot }));
    const queries = freshQueries(h, battles, oracle, sets);
    return { queries, kinds: new Set(queries.map((q) => q.query.kind)) };
  };

  it("hold no move_outcome query for probe-damage/2 and do for probe-outcome/1", () => {
    const damage = kinds(["probe-damage/2"]);
    expect(damage.kinds.has("move_outcome")).toBe(false);
    expect(damage.kinds.has("damage")).toBe(true);
    const both = kinds([...DIFFERENTIAL_FEATURE_SETS]);
    expect(both.kinds.has("move_outcome")).toBe(true);
    // Both sets: every query of probe-damage/2 is there (the corpus only grows).
    const hashes = new Set(both.queries.map((q) => mechanicsQueryHash(q)));
    expect(damage.queries.every((q) => hashes.has(mechanicsQueryHash(q)))).toBe(true);
  }, 600_000);

  it("make a ledger admit kind:move_outcome once its fresh items are equal and exercise it", () => {
    const { queries } = kinds([...DIFFERENTIAL_FEATURE_SETS]);
    const facts = queryFacts(engine);
    const outcome = queries.filter((q) => q.query.kind === "move_outcome");
    expect(outcome.length).toBeGreaterThanOrEqual(N_EXERCISED);
    const entityLists = outcome.map((q) => mechanicsEntities(facts.describe(q)));
    expect(entityLists.every((e) => e.includes("kind:move_outcome"))).toBe(true);
    const spec = freshCorpusSpec({ backend_commit: "b".repeat(40), backend_format: 1 }, POOL, [...DIFFERENTIAL_FEATURE_SETS]);
    const tally = newTally(spec);
    let n = 0;
    for (const entities of entityLists) addItem(tally, { position: n, key: String(n++), entities, exercised: entities, difference: null });
    for (; n < MIN_FRESH_ITEMS["mechanics-query"]; ) addItem(tally, { position: n, key: String(n++), entities: ["filler:item"], exercised: ["filler:item"], difference: null });
    const ledger = buildLedger({ level: "mechanics-query", backend: { kind: "native-probe", backend_format: 1, backend_commit: "b".repeat(40) }, showdown_commit: engine.commit, tallies: [tally] });
    const router = admissionRouter(readAdmissionLines(admissionLines(ledger), { showdown_commit: engine.commit }));
    expect(ledger.entities.find((e) => e.id === "kind:move_outcome")?.admitted).toBe(true);
    // A ledger without those items does not admit the kind: its queries go to the pinned probe.
    const empty = newTally(spec);
    for (let k = 0; k < MIN_FRESH_ITEMS["mechanics-query"]; k++) addItem(empty, { position: k, key: String(k), entities: ["filler:item"], exercised: ["filler:item"], difference: null });
    const without = admissionRouter(buildLedger({ level: "mechanics-query", backend: { kind: "native-probe", backend_format: 1, backend_commit: "b".repeat(40) }, showdown_commit: engine.commit, tallies: [empty] }));
    expect(without.route(entityLists[0] as string[])).not.toBeNull();
    expect(router.route(["kind:move_outcome"])).toBeNull();
    expect(without.route(["kind:move_outcome"])).not.toBeNull();
  }, 600_000);
});
