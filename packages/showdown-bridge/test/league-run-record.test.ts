import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import {
  buildLeagueRunRecord,
  checkLeagueRunRecord,
  FORFEIT_CAUSES,
  LEAGUE_SEED_DERIVATION,
  LeagueRunRecordError,
  leagueRunRecordHash,
  readAnyLeagueRunRecord,
  readLeagueRunRecord,
  readLeagueRunRecordV2,
  readTrainingRunConfig,
  runConfigHash,
} from "../src/index.ts";
import { SAMPLES_DIR } from "../src/samples.ts";

const sample = (contract: string, name: string): Record<string, unknown> =>
  JSON.parse(readFileSync(join(SAMPLES_DIR, `v1/${contract}/valid/${name}.json`), "utf8")) as Record<string, unknown>;

const readerInvalid = (name: string): Record<string, unknown> =>
  JSON.parse(readFileSync(join(SAMPLES_DIR, `v1/league-run-record/reader-invalid/${name}.json`), "utf8")) as Record<string, unknown>;

const config = () => readTrainingRunConfig(sample("training-run-config", "tiny"));

describe("the LeagueRunRecord reader (ADR-009 §3)", () => {
  it("reads the valid samples and hands back a copy", () => {
    const raw = sample("league-run-record", "tiny");
    const record = readLeagueRunRecord(raw);
    expect(record).toEqual(raw);
    expect(record).not.toBe(raw);
    expect(readLeagueRunRecord(sample("league-run-record", "self-play-only")).forfeits).toBe(0);
  });

  it("reads the cause totals and refuses the ones the profile cannot check", () => {
    expect(readLeagueRunRecord(sample("league-run-record", "mixed-causes")).forfeit_causes).toEqual([{ cause: "crash", count: 1 }, { cause: "latency_overrun", count: 2 }]);
    expect(() => readLeagueRunRecord(readerInvalid("causes-do-not-sum"))).toThrow(/sum to forfeits/);
    expect(() => readLeagueRunRecord(readerInvalid("unsorted-causes"))).toThrow(/sorted by cause/);
    expect(() => readLeagueRunRecord(readerInvalid("duplicate-cause"))).toThrow(/sorted by cause/);
  });

  it("reads the damage-aware baseline entry and refuses the ones the profile cannot check", () => {
    const record = readLeagueRunRecord(sample("league-run-record", "damage-aware"));
    expect(record.baselines).toHaveLength(1);
    expect(record.baselines?.[0]).toMatchObject({ policy_id: "damage-aware@v1", games: 3 });
    expect(readLeagueRunRecord(sample("league-run-record", "tiny")).baselines).toBeUndefined();
    for (const [name, message] of [
      ["baselines-unsorted", /baselines must be sorted/],
      ["baseline-duplicate", /baselines must be sorted/],
      ["baseline-games-disagree", /games must equal/],
      ["baseline-not-an-opponent", /games must equal/],
      ["baseline-probe-runs-exceed-queries", /cannot exceed its queries/],
      ["baseline-unsupported-exceed-queries", /cannot exceed its queries/],
      ["baseline-refusals-exceed-queries", /cannot exceed its queries/],
      ["baseline-decisions-exceed", /cannot exceed its decisions/],
    ] as const) {
      expect(() => readLeagueRunRecord(readerInvalid(name)), name).toThrow(message);
    }
  });

  it("keeps the schema's cause enum equal to the harness's ForfeitCause list", () => {
    const schema = JSON.parse(readFileSync(join(SAMPLES_DIR, "../../packages/schema/contracts/v1/league-run-record.schema.json"), "utf8")) as {
      $defs: { ForfeitCauseCount: { properties: { cause: { enum: string[] } } } };
    };
    expect([...schema.$defs.ForfeitCauseCount.properties.cause.enum].sort()).toEqual([...FORFEIT_CAUSES].sort());
  });

  it("refuses a record the schema refuses and an unknown derivation", () => {
    expect(() => readLeagueRunRecord({ ...sample("league-run-record", "tiny"), notes: "x" })).toThrow(LeagueRunRecordError);
    expect(() => readLeagueRunRecord(null)).toThrow(/invalid LeagueRunRecord/);
  });

  it("hashes the JCS bytes: key order does not matter, a changed count does", async () => {
    const record = readLeagueRunRecord(sample("league-run-record", "tiny"));
    const reordered = readLeagueRunRecord(Object.fromEntries(Object.entries(record).reverse()));
    expect(await leagueRunRecordHash(reordered)).toBe(await leagueRunRecordHash(record));
    expect(await leagueRunRecordHash(record)).toMatch(/^[0-9a-f]{64}$/);
    expect(await leagueRunRecordHash({ ...record, generation: 2 })).not.toBe(await leagueRunRecordHash(record));
  });

  it("belongs to a config by its run key and its hash", async () => {
    const record = readLeagueRunRecord(sample("league-run-record", "tiny"));
    await expect(checkLeagueRunRecord(record, config())).resolves.toBeUndefined();
    await expect(checkLeagueRunRecord({ ...record, run_id: "other" }, config())).rejects.toThrow(/run key/);
    await expect(checkLeagueRunRecord({ ...record, run_config_hash: "0".repeat(64) }, config())).rejects.toThrow(/config's hash/);
  });

  it("ties baselines to the config's damage-aware entries, in both directions", async () => {
    const damageConfig = readTrainingRunConfig(sample("training-run-config", "damage-aware"));
    const withHash = { ...readLeagueRunRecord(sample("league-run-record", "damage-aware")), run_config_hash: await runConfigHash(damageConfig) };
    const fitted = readLeagueRunRecord({ ...withHash, baselines: (withHash.baselines ?? []).map((entry) => ({ ...entry, games: 2 })), games: 8, played: 7, episodes: 14, opponents: withHash.opponents.map((o) => (o.games === 3 ? { ...o, games: 2 } : o)) });
    await expect(checkLeagueRunRecord(fitted, damageConfig)).resolves.toBeUndefined();
    const { baselines: _dropped, ...without } = fitted;
    await expect(checkLeagueRunRecord(without, damageConfig)).rejects.toThrow(/exactly the config's damage-aware/);
    const tiny = readLeagueRunRecord(sample("league-run-record", "tiny"));
    await expect(checkLeagueRunRecord({ ...tiny, ...(fitted.baselines === undefined ? {} : { baselines: fitted.baselines }) }, config())).rejects.toThrow(/exactly the config's damage-aware/);
  });
});

describe("buildLeagueRunRecord", () => {
  const pair = `policy:${"a".repeat(64)}`;
  const counts = (queries: number) => ({ decisions: 10, preview_decisions: 1, scored_decisions: 8, queries, probe_runs: queries - 1, unsupported_queries: 2, reader_fallbacks: 0, assumed_set_fallbacks: 1, epsilon_plays: 0 });

  it("sums a damage-aware baseline's per-game counts under its identity hash, and only then writes baselines", async () => {
    const games = [
      { opponent: "damage-aware@v1", outcome: "played" as const },
      { opponent: "damage-aware@v1", outcome: "played" as const },
      { opponent: pair, outcome: "played" as const },
    ];
    const reports = [
      { policy_id: "damage-aware@v1", identity_hash: "c".repeat(64), counts: counts(5) },
      { policy_id: "damage-aware@v1", identity_hash: "c".repeat(64), counts: counts(7) },
    ];
    const facts = { config: config(), generation: 1, pair_policy_id: pair, plan: [], games };
    const record = await buildLeagueRunRecord({ ...facts, baseline_reports: reports });
    expect(record.baselines).toEqual([{ policy_id: "damage-aware@v1", identity_hash: "c".repeat(64), games: 2, counts: { ...counts(12), decisions: 20, preview_decisions: 2, scored_decisions: 16, probe_runs: 10, unsupported_queries: 4, assumed_set_fallbacks: 2 } }]);
    // probe_refusals is written only above 0 (the bytes of a run without refusals do not change), and summed when it is
    const refused = await buildLeagueRunRecord({ ...facts, baseline_reports: [{ ...(reports[0] as (typeof reports)[0]), counts: { ...counts(5), probe_refusals: 2 } }, { ...(reports[1] as (typeof reports)[0]), counts: { ...counts(7), probe_refusals: 3 } }] });
    expect(refused.baselines?.[0]?.counts.probe_refusals).toBe(5);
    const zeros = await buildLeagueRunRecord({ ...facts, baseline_reports: reports.map((r) => ({ ...r, counts: { ...r.counts, probe_refusals: 0 } })) });
    expect("probe_refusals" in (zeros.baselines?.[0]?.counts ?? {})).toBe(false);
    expect(readLeagueRunRecord(sample("league-run-record", "damage-aware-refusals")).baselines?.[0]?.counts.probe_refusals).toBe(4);
    expect("baselines" in (await buildLeagueRunRecord(facts))).toBe(false);
    expect("baselines" in (await buildLeagueRunRecord({ ...facts, baseline_reports: [] }))).toBe(false);
    await expect(
      buildLeagueRunRecord({ ...facts, baseline_reports: [reports[0] as (typeof reports)[0], { ...(reports[1] as (typeof reports)[0]), identity_hash: "d".repeat(64) }] }),
    ).rejects.toThrow(/two identity hashes/);
  });

  it("counts what a generation played and names the config, derivation and plan", async () => {
    const plan = [{ game: 0 }, { game: 1 }, { game: 2 }];
    const record = await buildLeagueRunRecord({
      config: config(),
      generation: 2,
      pair_policy_id: pair,
      plan,
      games: [
        { opponent: "random-legal@tiny", outcome: "played" },
        { opponent: pair, outcome: "forfeit", forfeit: { cause: "crash" } },
        { opponent: pair, outcome: "played" },
      ],
    });
    expect(record.forfeit_causes).toEqual([{ cause: "crash", count: 1 }]);
    expect(record).toMatchObject({
      run_id: "tiny-run",
      generation: 2,
      seed_derivation: LEAGUE_SEED_DERIVATION,
      games: 3,
      played: 2,
      forfeits: 1,
      episodes: 4,
      opponents: [
        { opponent_policy_id: pair, games: 2 },
        { opponent_policy_id: "random-legal@tiny", games: 1 },
      ],
    });
    expect(record.run_config_hash).toBe(await runConfigHash(config()));
    expect(record.plan_hash).toMatch(/^[0-9a-f]{64}$/);
    await checkLeagueRunRecord(record, config());
  });

  it("totals the forfeits by cause, sorted, and writes none for a forfeit-free generation", async () => {
    const forfeit = (cause: "crash" | "latency_overrun") => ({ opponent: pair, outcome: "forfeit" as const, forfeit: { cause } });
    const base = { config: config(), generation: 1, pair_policy_id: pair, plan: [] };
    const record = await buildLeagueRunRecord({
      ...base,
      games: [forfeit("latency_overrun"), forfeit("crash"), forfeit("latency_overrun"), { opponent: pair, outcome: "played" }],
    });
    expect(record.forfeit_causes).toEqual([{ cause: "crash", count: 1 }, { cause: "latency_overrun", count: 2 }]);
    const clean = await buildLeagueRunRecord({ ...base, games: [{ opponent: pair, outcome: "played" }] });
    expect(clean).not.toHaveProperty("forfeit_causes");
  });

  it("refuses a forfeit that names no cause: the totals would not sum", async () => {
    await expect(
      buildLeagueRunRecord({ config: config(), generation: 1, pair_policy_id: pair, plan: [], games: [{ opponent: pair, outcome: "forfeit" }, { opponent: pair, outcome: "played" }] }),
    ).rejects.toThrow(/invalid LeagueRunRecord/);
  });

  it("refuses a generation that played nothing", async () => {
    await expect(buildLeagueRunRecord({ config: config(), generation: 1, pair_policy_id: pair, plan: [], games: [] })).rejects.toThrow(LeagueRunRecordError);
  });
});

const sampleV2 = (name: string, kind = "valid"): Record<string, unknown> =>
  JSON.parse(readFileSync(join(SAMPLES_DIR, `v1/league-run-record-2/${kind}/${name}.json`), "utf8")) as Record<string, unknown>;

// The committed population sample, with the numbers of members and exploiters of the record's samples (2 and 1): the sample generator hashes the same edit.
const populationConfig = (members: number, exploiters: number) => {
  const raw = sample("training-run-config", "population") as { population: { members: number; exploiters: number } };
  raw.population.members = members;
  raw.population.exploiters = exploiters;
  return readTrainingRunConfig(raw);
};

describe("the LeagueRunRecord version 2 reader (ADR-021 §8)", () => {
  it("reads the valid samples and hands back a copy; version 1 reads unchanged", () => {
    const raw = sampleV2("population");
    const record = readLeagueRunRecordV2(raw);
    expect(record).toEqual(raw);
    expect(record).not.toBe(raw);
    expect(record.members.map((m) => m.member)).toEqual(["m0", "m1", "x0"]);
    expect(readLeagueRunRecordV2(sampleV2("single-member")).copy_decision_hash).toBeNull();
    expect(readAnyLeagueRunRecord(raw)).toEqual(raw);
    expect(readAnyLeagueRunRecord(sample("league-run-record", "tiny")).schema_version).toBe(1);
  });

  it("dispatches on schema_version and refuses an unknown one", () => {
    for (const bad of [null, 3, { schema_version: 3 }, {}, "x"]) {
      expect(() => readAnyLeagueRunRecord(bad)).toThrow(/schema_version 1 or 2/);
    }
    expect(() => readLeagueRunRecord(sampleV2("population"))).toThrow(LeagueRunRecordError);
    expect(() => readLeagueRunRecordV2(sample("league-run-record", "tiny"))).toThrow(LeagueRunRecordError);
    expect(() => readLeagueRunRecordV2(null)).toThrow(/invalid LeagueRunRecordV2/);
  });

  it("refuses every schema-invalid sample", () => {
    for (const name of readdirSync(join(SAMPLES_DIR, "v1/league-run-record-2/invalid")).map((f) => f.replace(".json", ""))) {
      expect(() => readLeagueRunRecordV2(sampleV2(name, "invalid")), name).toThrow(/invalid LeagueRunRecordV2/);
    }
  });

  it("hashes the JCS bytes of either version", async () => {
    const record = readLeagueRunRecordV2(sampleV2("population"));
    expect(await leagueRunRecordHash(record)).toMatch(/^[0-9a-f]{64}$/);
    expect(await leagueRunRecordHash({ ...record, copy_decision_hash: null })).not.toBe(await leagueRunRecordHash(record));
  });

  it("belongs to a config by run key, hash and the numbers of members and exploiters", async () => {
    const record = readLeagueRunRecordV2(sampleV2("population"));
    const config = populationConfig(2, 1);
    await expect(checkLeagueRunRecord(record, config)).resolves.toBeUndefined();
    await expect(checkLeagueRunRecord({ ...record, run_id: "other" }, config)).rejects.toThrow(/run key/);
    await expect(checkLeagueRunRecord({ ...record, run_config_hash: "0".repeat(64) }, config)).rejects.toThrow(/config's hash/);
    const more = populationConfig(3, 1);
    await expect(checkLeagueRunRecord({ ...record, run_config_hash: await runConfigHash(more) }, more)).rejects.toThrow(/population\.members/);
    const noExploiter = populationConfig(2, 0);
    await expect(checkLeagueRunRecord({ ...record, run_config_hash: await runConfigHash(noExploiter) }, noExploiter)).rejects.toThrow(/population\.exploiters/);
    const single = readLeagueRunRecordV2(sampleV2("single-member"));
    await expect(checkLeagueRunRecord(single, readTrainingRunConfig(sample("training-run-config", "population-single")))).resolves.toBeUndefined();
    const plain = readTrainingRunConfig(sample("training-run-config", "tiny"));
    await expect(checkLeagueRunRecord({ ...record, run_config_hash: await runConfigHash(plain) }, plain)).rejects.toThrow(/has a population/);
  });

  it("refuses member ids with a gap", async () => {
    const raw = sampleV2("population") as { members: { member: string; opponents: { member?: string }[] }[] };
    const renamed = JSON.parse(JSON.stringify(raw).replaceAll('"m1"', '"m3"')) as unknown;
    const gap = readLeagueRunRecordV2(renamed);
    await expect(checkLeagueRunRecord(gap, populationConfig(2, 1))).rejects.toThrow(/without gaps/);
  });

  it("counts distinct games at the root and a member's own seats per member", () => {
    const record = readLeagueRunRecordV2(sampleV2("population"));
    expect(record.members.reduce((sum, m) => sum + m.games, 0)).toBe(15);
    expect(record.games).toBe(10);
    // m1 holds 6 played games and one of them is a self-play game: 7 own-seat Episodes; the root writes two per played game.
    expect(record.members[1]?.episodes).toBe(7);
    expect(record.episodes).toBe(2 * record.played);
  });
});

describe("the native counts (ADR-032, ADR-031 erratum E31.1)", () => {
  const nativeConfig = () => readTrainingRunConfig(sample("training-run-config", "native-backend-arm"));
  const native = () => readLeagueRunRecord(sample("league-run-record", "native"));
  const bad = (name: string): Record<string, unknown> => readerInvalid(name);

  it("reads the sample, which belongs to a config with a native battle backend and to none without", async () => {
    const record = native();
    expect(record.native).toEqual({ native_games: 5, routed_games: 1, shadow_games: 2, divergences: 0, unadmitted_pair_games: 4, unadmitted_pair_sum: 310, shadow_unadmitted_games: 2 });
    await expect(checkLeagueRunRecord(record, nativeConfig())).resolves.toBeUndefined();
    await expect(checkLeagueRunRecord({ ...record, run_config_hash: await runConfigHash(config()) }, config())).rejects.toThrow(/exactly for a config with a native battle backend/);
    const tiny = readLeagueRunRecord(sample("league-run-record", "tiny"));
    await expect(checkLeagueRunRecord({ ...tiny, run_config_hash: await runConfigHash(nativeConfig()) }, nativeConfig())).rejects.toThrow(/exactly for a config with a native battle backend/);
  });

  it.each([
    ["native-games-do-not-sum", /native_games \+ routed_games must equal games/],
    ["refused-skips-do-not-sum", /played \+ forfeits \+ refused_choice_skips must equal games/],
    ["skips-do-not-sum", /played \+ forfeits \+ reader_capacity_skips must equal games/],
    ["refused-skips-exceed-native", /refused_choice_skips cannot exceed native_games/],
    ["native-shadow-exceeds-native", /shadow_games cannot exceed native_games/],
    ["native-divergences-exceed-shadow", /divergences cannot exceed shadow_games/],
    ["native-unadmitted-exceeds-native", /unadmitted_pair_games cannot exceed native_games/],
    ["native-shadow-unadmitted-exceeds", /shadow_unadmitted_games cannot exceed/],
    ["native-sum-below-games", /unadmitted_pair_sum must be at least/],
    ["native-sum-without-games", /and 0 exactly when that is 0/],
  ])("refuses %s", (name, message) => {
    expect(() => readLeagueRunRecord(bad(name))).toThrow(message);
  });

  it("reads the sample with a skipped native game", () => {
    const record = readLeagueRunRecord(sample("league-run-record", "native-skipped"));
    expect(record).toMatchObject({ games: 6, played: 4, forfeits: 1, episodes: 8, reader_capacity_skips: 1 });
  });

  it("reads the bounded-exposure figure (E31.1 / ADR-031 section 3): p_bound and ceil(native_games x p_bound)", () => {
    const record = readLeagueRunRecord(sample("league-run-record", "native-exposure"));
    expect(record.native).toMatchObject({ native_games: 5, exposure_p_bound_ppb: 150_000_000, max_expected_contaminated: 1 });
  });

  it.each([
    ["native-exposure-max-wrong", /max_expected_contaminated must be ceil/],
    ["native-exposure-half", /exposure_p_bound_ppb and max_expected_contaminated come together/],
  ])("refuses %s", (name, message) => {
    expect(() => readLeagueRunRecord(bad(name))).toThrow(message);
  });

  const exposureCases = [0, 1, 2, 3, 4, 5, 6].flatMap((games) => [1, 150_000_000, 333_333_334, 500_000_000, 1_000_000_000].map((p) => [games, p] as const));
  it.each(exposureCases)("the maximum for %i native games at %i ppb is ceil(native_games x p / 10^9), and only that", (nativeGames, p) => {
    const base = sample("league-run-record", "native-exposure") as { games: number; native: Record<string, number> };
    const exact = Number((BigInt(nativeGames) * BigInt(p) + 999_999_999n) / 1_000_000_000n);
    const withMax = (value: number): unknown => ({
      ...base,
      native: { ...base.native, native_games: nativeGames, routed_games: base.games - nativeGames, shadow_games: 0, divergences: 0, unadmitted_pair_games: 0, unadmitted_pair_sum: 0, shadow_unadmitted_games: 0, exposure_p_bound_ppb: p, max_expected_contaminated: value },
    });
    expect(readLeagueRunRecord(withMax(exact)).native).toMatchObject({ max_expected_contaminated: exact });
    for (const wrong of new Set([exact + 1, Math.max(exact - 1, 0)])) {
      if (wrong !== exact) expect(() => readLeagueRunRecord(withMax(wrong))).toThrow(/max_expected_contaminated must be ceil/);
    }
  });

  it("refuses a bound above 10^9 parts per billion at the schema", () => {
    const record = sample("league-run-record", "native-exposure") as { native: Record<string, number> };
    expect(() => readLeagueRunRecord({ ...record, native: { ...record.native, exposure_p_bound_ppb: 1_000_000_001 } })).toThrow();
  });

  it("accepts zero native games with a zero maximum", () => {
    const zero = { native_games: 0, routed_games: 6, shadow_games: 0, divergences: 0, unadmitted_pair_games: 0, unadmitted_pair_sum: 0, shadow_unadmitted_games: 0, exposure_p_bound_ppb: 150_000_000, max_expected_contaminated: 0 };
    expect(readLeagueRunRecord({ ...sample("league-run-record", "native"), native: zero }).native).toEqual(zero);
  });

  it("accepts zeros (a native run whose generation routed everything away)", () => {
    const zero = { native_games: 0, routed_games: 6, shadow_games: 0, divergences: 0, unadmitted_pair_games: 0, unadmitted_pair_sum: 0, shadow_unadmitted_games: 0 };
    expect(readLeagueRunRecord({ ...sample("league-run-record", "native"), native: zero }).native).toEqual(zero);
  });

  it("builds the counts into the record only when given, so every other record keeps its bytes", async () => {
    const pair = `policy:${"a".repeat(64)}`;
    const games = [{ opponent: pair, outcome: "played" as const }];
    const facts = { config: nativeConfig(), generation: 1, pair_policy_id: pair, plan: [], games };
    const plain = await buildLeagueRunRecord(facts);
    expect("native" in plain).toBe(false);
    const counts = { native_games: 1, routed_games: 0, shadow_games: 1, divergences: 0, unadmitted_pair_games: 0, unadmitted_pair_sum: 0, shadow_unadmitted_games: 0 };
    const built = await buildLeagueRunRecord({ ...facts, native: counts });
    expect(built.native).toEqual(counts);
    const { native: _native, ...rest } = built;
    expect(await leagueRunRecordHash(rest as typeof built)).toBe(await leagueRunRecordHash(plain));
    await expect(buildLeagueRunRecord({ ...facts, native: { ...counts, routed_games: 1 } })).rejects.toThrow(/native_games \+ routed_games/);
  });

  it("leaves every committed record that predates the field without it (pinned)", () => {
    for (const name of ["tiny", "self-play-only", "mixed-causes", "damage-aware", "damage-aware-refusals", "sheet-regimes"]) {
      expect("native" in sample("league-run-record", name), name).toBe(false);
    }
  });
});

describe("games the native host skipped for a reader capacity refusal", () => {
  const pair = `policy:${"a".repeat(64)}`;
  const nativeConfig = () => readTrainingRunConfig(sample("training-run-config", "native-backend-arm"));
  const counts = { native_games: 3, routed_games: 0, shadow_games: 1, divergences: 0, unadmitted_pair_games: 0, unadmitted_pair_sum: 0, shadow_unadmitted_games: 0 };
  const facts = (games: { opponent: string; outcome: "played" | "forfeit" | "skipped"; skip_cause?: "refused_choice"; forfeit?: { cause: "crash" } }[]) => ({ config: nativeConfig(), generation: 1, pair_policy_id: pair, plan: [], games, native: counts });

  it("are counted apart: played + forfeits + reader_capacity_skips = games, two Episodes per played game, and no forfeit cause for them", async () => {
    const record = await buildLeagueRunRecord(facts([{ opponent: pair, outcome: "played" }, { opponent: pair, outcome: "skipped" }, { opponent: pair, outcome: "played" }]));
    expect(record).toMatchObject({ games: 3, played: 2, forfeits: 0, episodes: 4, reader_capacity_skips: 1 });
    expect(record).not.toHaveProperty("forfeit_causes");
    const mixed = await buildLeagueRunRecord(facts([{ opponent: pair, outcome: "forfeit", forfeit: { cause: "crash" } }, { opponent: pair, outcome: "skipped" }, { opponent: pair, outcome: "played" }]));
    expect(mixed).toMatchObject({ games: 3, played: 1, forfeits: 1, episodes: 2, reader_capacity_skips: 1, forfeit_causes: [{ cause: "crash", count: 1 }] });
  });

  it("have a count of their own when the engine refused a listed choice", async () => {
    const refused = { opponent: pair, outcome: "skipped" as const, skip_cause: "refused_choice" as const };
    const one = await buildLeagueRunRecord(facts([{ opponent: pair, outcome: "played" }, refused, { opponent: pair, outcome: "played" }]));
    expect(one).toMatchObject({ games: 3, played: 2, forfeits: 0, episodes: 4, refused_choice_skips: 1 });
    expect(one).not.toHaveProperty("reader_capacity_skips");
    const both = await buildLeagueRunRecord(facts([{ opponent: pair, outcome: "played" }, refused, { opponent: pair, outcome: "skipped" }]));
    expect(both).toMatchObject({ played: 1, episodes: 2, reader_capacity_skips: 1, refused_choice_skips: 1 });
    expect(() => readLeagueRunRecord({ ...both, refused_choice_skips: 2 })).toThrow(/played \+ forfeits \+ reader_capacity_skips \+ refused_choice_skips must equal games/);
    expect(() => readLeagueRunRecord({ ...both, native: { ...counts, native_games: 0, routed_games: 3 } })).toThrow(/refused_choice_skips cannot exceed native_games/);
  });

  it("are written only when there is one, so every other record keeps its bytes", async () => {
    const plain = await buildLeagueRunRecord(facts([{ opponent: pair, outcome: "played" }, { opponent: pair, outcome: "played" }, { opponent: pair, outcome: "played" }]));
    expect("reader_capacity_skips" in plain).toBe(false);
  });

  it("are refused when the counts do not add up", async () => {
    const built = await buildLeagueRunRecord(facts([{ opponent: pair, outcome: "played" }, { opponent: pair, outcome: "skipped" }, { opponent: pair, outcome: "played" }]));
    expect(() => readLeagueRunRecord({ ...built, reader_capacity_skips: 2 })).toThrow(/played \+ forfeits \+ reader_capacity_skips must equal games/);
    const { reader_capacity_skips: _gone, ...without } = built;
    expect(() => readLeagueRunRecord(without)).toThrow(/played \+ forfeits must equal games/);
    expect(() => readLeagueRunRecord({ ...built, reader_capacity_skips: 0 })).toThrow(/invalid LeagueRunRecord/);
    // Showdown skips a game for the encoder's capacity too, so these are not bounded by the native games.
    expect(readLeagueRunRecord({ ...built, native: { ...counts, native_games: 0, routed_games: 3, shadow_games: 0 } }).reader_capacity_skips).toBe(1);
  });
});
