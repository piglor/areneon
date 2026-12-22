// The fresh admission corpus of the native probe over chosen feature sets and a chosen pool (M-B item P2, #1539). Pinned side only: no
// native binary is needed (the byte-equality of the native answers is `differential-native.test.ts`'s, in the `ninjask` CI job).
import { admissionLines, buildLedger, freshCorpusId, freshSeed, readAdmissionLines, addItem, newTally, MIN_FRESH_ITEMS, N_EXERCISED, admissionRouter } from "@areneon/differential";
import { type Backend } from "@areneon/differential";
import { ACTIVE_FORMAT, loadEngine, type MechanicsResult, mechanicsQueryHash, noteObservation, observationOf, type ParsedMechanicsQuery, probeBackend, queryFacts, type Settled, teamFixtures } from "@areneon/showdown-bridge";
import { mechanicsEntities } from "@areneon/differential";
import { describe, expect, it } from "vitest";
import { datasetHash, readDataset } from "../src/dataset-reader.ts";
import { COMMITTED_CORPORA, corpusBattles, DIFFERENTIAL_FEATURE_SETS, harnessConfigs, mechanicsHarnessLevel, remembering } from "../src/differential-mechanics.ts";
import { newProfile } from "../src/differential-native-profile.ts";
import { measureShare } from "../src/differential-native-share.ts";
import { compareNoted, freshBattle, type NativeHarness, poolHash } from "../src/differential-native.ts";
import { checkShardTag, freshCorpusSpec, freshPool, freshQueries, FreshCorpusError, freshSheets, leftOutOf, parseScope, parseFeatureSets, readRecordedOracle, recordOracle, regressionRuns, shardTag } from "../src/differential-native-fresh.ts";
import { loadFixtureInputs } from "../src/fixtures.ts";
import { datasetPoolDetail } from "../src/loop-pool.ts";
import { PoolSpecError } from "../src/native-engine-arm-cli.ts";

const FORMAT = ACTIVE_FORMAT;
const engine = loadEngine();
const backend = { backend_commit: "c".repeat(40), backend_format: 1 };
const FIXTURES = `${teamFixtures(FORMAT).datasetDir("fixtures-v1")}/`;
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

describe("the queue_read note is compared like the bytes (negative control, pinned probe against a stub native)", () => {
  const h = { engine, configs: harnessConfigs(engine) };
  const level = mechanicsHarnessLevel(engine);
  const oracle = remembering(probeBackend(engine, { config: h.configs.oracle, snapshot: h.configs.snapshot }));
  const battles = corpusBattles((COMMITTED_CORPORA[0] as { dir: string }).dir, 1);
  const all = freshQueries(h, battles, oracle, ["probe-outcome/1"]);
  const outcomes = all.filter((q) => q.query.kind === "move_outcome" && observationOf((oracle.run([q])[0] as { result: object }).result) !== undefined).slice(0, 6);
  const others = all.filter((q) => q.query.kind !== "move_outcome").slice(0, 3);
  /** A native stand-in answering as the pinned probe does (equal bytes), its note set by `note(query, pinnedNote)`: `undefined` removes it. */
  const stub = (note: (pinned: boolean | undefined) => boolean | undefined): Backend<ParsedMechanicsQuery, MechanicsResult> => ({
    id: "stub",
    backend_format: 1,
    backend_commit: "a".repeat(40),
    run: (batch) =>
      batch.map((q) => {
        const settled = oracle.run([q])[0] as Settled;
        if (!settled.ok) return settled;
        const result = structuredClone(settled.result);
        const pinned = observationOf(settled.result)?.queue_read;
        const given = note(pinned);
        if (given !== undefined) noteObservation(result, { queue_read: given });
        return { ok: true, result };
      }) as never,
  });
  const run = (backend: Backend<ParsedMechanicsQuery, MechanicsResult>, inputs: ParsedMechanicsQuery[]) => {
    const notes: Record<string, number> = {};
    return { cmp: compareNoted(level, oracle as never, backend, inputs, 0, notes), notes };
  };

  it("has move_outcome queries with a pinned note to test on", () => {
    expect(outcomes.length).toBeGreaterThan(2);
    expect(others.length).toBeGreaterThan(0);
  });
  it("counts equal notes as equal", () => {
    const { cmp, notes } = run(stub((p) => p), [...outcomes, ...others]);
    expect(cmp.items.every((i) => i.difference === null)).toBe(true);
    expect(notes).toEqual({});
  });
  it("catches a flipped note as a difference of its item, counted by kind, revoking its entities", () => {
    const { cmp, notes } = run(stub((p) => (p === undefined ? undefined : !p)), [...outcomes, ...others]);
    outcomes.forEach((_, i) => expect(cmp.items[i]?.difference).toMatchObject({ reason: "value", field: "$note.queue_read", entities: cmp.items[i]?.entities }));
    expect(cmp.items.slice(outcomes.length).every((i) => i.difference === null)).toBe(true);
    expect(notes).toEqual({ move_outcome: outcomes.length });
  });
  it("catches a note on one side only, in either direction", () => {
    const dropped = run(stub(() => undefined), outcomes);
    expect(dropped.cmp.items.every((i) => i.difference?.field === "$note.queue_read")).toBe(true);
    expect(dropped.notes.move_outcome).toBe(outcomes.length);
  });
  it("counts no note on both sides as equal, and leaves a byte difference as the byte difference", () => {
    const bare = (base: Backend<ParsedMechanicsQuery, MechanicsResult>): Backend<ParsedMechanicsQuery, MechanicsResult> => ({ id: "bare", backend_format: 1, backend_commit: "a".repeat(40), run: (batch) => base.run(batch).map((s) => (s.ok ? { ok: true, result: structuredClone(s.result) } : s)) as never });
    const noNotes = compareNoted(level, bare(oracle as never), bare(oracle as never), outcomes, 0, {});
    expect(noNotes.items.every((i) => i.difference === null)).toBe(true);
    const flipped = stub((p) => (p === undefined ? undefined : !p));
    const bytes = run({ ...flipped, run: (batch) => flipped.run(batch).map((s) => (s.ok ? { ok: true, result: { ...structuredClone(s.result), kind: "refused" } } : s)) as never }, outcomes.slice(0, 1));
    expect(bytes.cmp.items[0]?.difference?.field).not.toBe("$note.queue_read");
    expect(bytes.notes).toEqual({});
  });
});

describe("a shard line records the pinned answer with its queue_read note, and the ledger reads it back", () => {
  const result = { kind: "computed", answer: { kind: "stats", stats: [1, 2, 3, 4, 5, 6] } } as unknown as MechanicsResult;
  const roundTrip = (s: Settled): Settled => readRecordedOracle(JSON.parse(JSON.stringify(recordOracle(s))));
  it("keeps a note of either value through the JSON, and the result bytes are unchanged", () => {
    for (const queue_read of [true, false]) {
      const noted = structuredClone(result);
      noteObservation(noted, { queue_read });
      const back = roundTrip({ ok: true, result: noted });
      expect(back.ok).toBe(true);
      if (back.ok) {
        expect(observationOf(back.result)).toEqual({ queue_read });
        expect(JSON.stringify(back.result)).toBe(JSON.stringify(result));
      }
    }
  });
  it("keeps no note as no note (a partial run registers none)", () => {
    const back = roundTrip({ ok: true, result: structuredClone(result) });
    expect(back.ok && observationOf(back.result)).toBe(undefined);
  });
  it("keeps a refusal's name and message", () => {
    const back = roundTrip({ ok: false, error: Object.assign(new Error("no such move"), { name: "MechanicsProbeError" }) });
    expect(back.ok).toBe(false);
    if (!back.ok) expect([(back.error as Error).name, (back.error as Error).message]).toEqual(["MechanicsProbeError", "no such move"]);
  });
  it("refuses a recorded note that is not a boolean, and a line with neither a result nor an error", () => {
    for (const queue_read of [null, "true", 1]) expect(() => readRecordedOracle({ ok: true, result, queue_read })).toThrow(FreshCorpusError);
    expect(() => readRecordedOracle({ ok: true })).toThrow(FreshCorpusError);
    expect(() => readRecordedOracle({ ok: false })).toThrow(FreshCorpusError);
    expect(() => readRecordedOracle(null)).toThrow(FreshCorpusError);
  });
});

describe("the scope of a fresh corpus", () => {
  it("names other battles and what is no evidence, and changes the corpus's id with each; without a scope the id is the old one", () => {
    expect(parseScope(undefined, undefined)).toEqual({});
    expect(parseScope("0", "")).toEqual({});
    const scope = parseScope("1000000", "species:kangaskhanmega,item:focusband");
    expect(scope).toEqual({ first: 1_000_000, left_out: ["item:focusband", "species:kangaskhanmega"] });
    for (const first of ["-1", "x", "1.5"]) expect(() => parseScope(first, undefined)).toThrow(FreshCorpusError);
    for (const left of ["focusband", "kind:damage", "item:a,item:a", "item:"]) expect(() => parseScope(undefined, left)).toThrow(FreshCorpusError);
    const id = (of: ReturnType<typeof parseScope>): string => freshCorpusSpec(backend, POOL, ["probe-damage/2"], of).id;
    expect(id({})).toBe(freshCorpusId(backend));
    expect(new Set([id({}), id(scope), id({ first: 1_000_000 }), id({ left_out: ["item:focusband"] })]).size).toBe(4);
    expect(freshCorpusSpec(backend, POOL, ["probe-damage/2"], scope).seed).toBe(freshSeed(backend));
  });

  it("finds the entities left out on either side of a query, a Mega Evolution by its forme", () => {
    const paste = (species: string, item: string, ability: string, move: string): string => `${species}${item === "" ? "" : ` @ ${item}`}\nAbility: ${ability}\nLevel: 50\nEVs: 1 HP\nHardy Nature\n- ${move}\n`;
    const mon = (set: string, mega = false) => ({ set, boosts: { atk: 0, def: 0, spa: 0, spd: 0, spe: 0 }, status: null, hp: null, mega });
    const side = { aurora_veil: false, light_screen: false, reflect: false, tailwind: false };
    const damage = (attacker: object, defender: object): ParsedMechanicsQuery =>
      ({ schema_version: 1, data_class: "synthetic", format_id: FORMAT, query: { kind: "damage", attacker, defender, move: "earthquake", state: { weather: null, terrain: null, trick_room: false, sides: [side, side] } } }) as unknown as ParsedMechanicsQuery;
    const chomp = mon(paste("Garchomp", "", "Rough Skin", "Earthquake"));
    const kangaskhan = (mega: boolean) => mon(paste("Kangaskhan", "Kangaskhanite", "Scrappy", "Earthquake"), mega);
    const names = leftOutOf(engine, { left_out: ["item:focusband", "species:kangaskhanmega"] });
    expect(names(damage(chomp, chomp))).toEqual([]);
    expect(names(damage(chomp, mon(paste("Garchomp", "Focus Band", "Rough Skin", "Earthquake"))))).toEqual(["item:focusband"]);
    expect(names(damage(kangaskhan(false), chomp))).toEqual([]);
    expect(names(damage(kangaskhan(true), chomp))).toEqual(["species:kangaskhanmega"]);
    expect(leftOutOf(engine, {})(damage(kangaskhan(true), chomp))).toEqual([]);
  });
});

describe("a corpus with open-sheet battles", () => {
  const both = ["probe-damage/4", "probe-damage-sheet/1"] as const;
  const seed = freshSeed(backend);
  const h = { engine, configs: harnessConfigs(engine, FORMAT), native: backend } as unknown as NativeHarness;
  const oracle = remembering(probeBackend(engine, { config: h.configs.oracle, snapshot: h.configs.snapshot }));

  it("plays one of every two battles open when both kinds are asked, and one kind alone otherwise", () => {
    expect(parseFeatureSets("probe-damage-sheet/1,probe-damage/4")).toEqual([...both]);
    const sheets = Array.from({ length: 40 }, (_, i) => freshSheets(seed, both, i));
    for (let i = 0; i < 40; i += 2) expect([...sheets.slice(i, i + 2)].sort()).toEqual(["closed", "open"]);
    expect(freshSheets(seed, ["probe-damage-sheet/1"], 0)).toBe("open");
    expect(freshSheets(seed, ["probe-damage/2", "probe-damage/4"], 1)).toBe("closed");
  });

  it("asks the opponent's sheet in open battles only, and the report counts both kinds apart", async () => {
    const pool = freshPool(engine, FORMAT, undefined);
    const closed = await freshBattle(h, pool, 0);
    const open = await freshBattle(h, pool, 0, undefined, "open");
    expect(open.channels.p1.lines.some((l) => l.startsWith("|showteam|"))).toBe(true);
    // Neither kind of battle is read as the other.
    expect(() => freshQueries(h, [open], oracle, both)).toThrow();
    expect(() => freshQueries(h, [closed], oracle, both, "open")).toThrow();
    const asked = { closed: freshQueries(h, [closed], oracle, both), open: freshQueries(h, [open], oracle, both, "open") };
    expect(asked.closed).toEqual(freshQueries(h, [closed], oracle, ["probe-damage/4"]));
    const keys = new Set(asked.closed.map((q) => mechanicsQueryHash(q)));
    expect(asked.open.some((q) => !keys.has(mechanicsQueryHash(q)))).toBe(true);

    const profile = newProfile(engine, FORMAT);
    for (const sheets of ["closed", "open"] as const) {
      profile.battle(sheets, asked[sheets].length, 1);
      for (const q of asked[sheets]) profile.query(sheets, q, oracle.run([q])[0]?.ok === true);
    }
    const damage = asked.open.find((q) => q.query.kind === "damage") as ParsedMechanicsQuery;
    const defender = (damage.query as { defender: object }).defender;
    profile.query("open", { ...damage, query: { ...damage.query, defender: { ...defender, mega: true, status: "brn" } } } as ParsedMechanicsQuery, false);
    const { report } = profile;
    expect(report.closed).toMatchObject({ battles: 1, issued: asked.closed.length, declared_ability: 1, taken: asked.closed.length });
    expect(report.open.taken).toBe(asked.open.length + 1);
    expect(report.open.refused).toBeGreaterThanOrEqual(1);
    expect(report.open.mega_defenders).toBeGreaterThanOrEqual(1);
    expect(report.open.defenders_with_status).toBeGreaterThanOrEqual(1);
    expect(report.open.defender_items).toBeGreaterThan(1);
    expect(report.open.defender_abilities).toBeGreaterThan(1);
    expect(Object.keys(report.open.forms)).toEqual(expect.arrayContaining(["aegislashblade", "mimikyubusted", "morpekohangry", "palafinhero"]));
    expect(report.closed.forms.aegislashblade).toEqual({ attacker: expect.any(Number), defender: expect.any(Number) });

    const empty = buildLedger({ level: "mechanics-query", backend: { kind: "native-probe", ...backend }, showdown_commit: engine.commit, tallies: [newTally(freshCorpusSpec(backend, POOL, both))] });
    const share = measureShare(engine, h.configs, empty, [open], "probe-damage-sheet/1", 5, "open");
    expect(share).toMatchObject({ feature_set: "probe-damage-sheet/1", battles: 1, asked: asked.open.length, admitted: 0 });
  }, 600_000);
});
