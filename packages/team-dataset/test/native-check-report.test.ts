// The report of a campaign with a learned pair: each floor of the versioned rule at its mark, one that fails and one that passes; a figure
// that is missing is a floor not met; and the pair's test results are read closed. The battles are made up, small, and judged by a small rule.
import { createHash } from "node:crypto";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import type { CampaignBattle, CampaignLine, CampaignSource } from "../src/native-campaign.ts";
import { checkOfLedger, checkOne, type CheckOneReport, checkPairTestSources, type PairTests, PairTestsError, type PairTestSources, readPairTests } from "../src/native-check-report.ts";
import { inRange, loadNativeCheckRule, type NativeCheckRule, readNativeCheckRule } from "../src/native-check-rule.ts";

const POLICY = `policy:${"e".repeat(64)}`;
const HASH = "a".repeat(64);
const OPEN = "open-format";
const pair = { lineage_id: "l", run_config_hash: "c".repeat(64), generation: 40, member: null, checkpoints: { preview: "d".repeat(64), battle: "b".repeat(64) }, encoder_version: "enc", features_hash: null, play: null, policy_id: POLICY, mode: "sample" as const };
const MIXES = ["uniform-all", "random-legal", "pending-first", "pair"];
const source = (sheet = true): CampaignSource => ({ fork_commit: "f".repeat(40), pool_hash: HASH, format_id: "closed-format", max_turns: 100, actor_mix: { mixes: MIXES, pair: { ...pair, ...(sheet ? { sheet_hash: HASH } : {}) }, ...(sheet ? { open_format: OPEN } : {}) } });
const classes = { classes: [{ id: "speed" }, { id: "redirection" }] } as unknown as Parameters<typeof checkOne>[3];
const AUDITS = ["1", "2", "3"];
/** 16 battles of 5 steps: 4 of the pair (2 open), so 20 pair steps and 60 scripted ones; every step shows both classes. */
const RULE: NativeCheckRule = {
  schema_version: 3,
  scripted_draws: "own",
  max_refused_block_ppm: 10_000,
  check_1: { min_battles: 16, min_pair_battles: 4, min_pair_steps: 20, min_scripted_steps: 60, min_class_steps: 80, min_pair_class_steps: 20, audits: 3, max_differences: 0 },
  check_2: { min_steps: 1, min_class_steps: 1, max_extra_steps: 1, max_differences: 0, min_generation: 1, deadline_generation: 2 },
  pair_tests: { t2_games: 400, t2_score_lower_bound_above_ppm: 600_000, t3_steps_per_group: 30_000, t3_min_distance_ppm: 200_000, t3_scripted_distance_below_ppm: 100_000 },
  pair_exception: { policy_id: POLICY, test: "t3_distance_ppm", found_ppm: 190_000, decision: "ADR-000 E1.1" },
  battle_ranges: { check_1: { first: 0, last: 15 }, check_2: { first: 16, last: 31 }, pair_tests: { first: 32, last: 47 } },
};
const TESTS: PairTests = { format: "pair-tests/1", policy_id: POLICY, t1: { preview_alarm: false, battle_alarm: false, report_sha256: HASH }, t2: { games: 400, score_lower_bound_ppm: 600_001, record_sha256: HASH }, t3: { steps_per_group: 30_000, distance_ppm: 200_000, scripted_distance_ppm: 99_999, shards_sha256: [HASH] } };
const battle = (index: number, over: Partial<CampaignBattle> = {}, sheet = true): CampaignBattle => {
  const mine = index % 4 === 3;
  return {
    source: source(sheet), index, battle_id: `fresh/${MIXES[index % 4]}/${index}`, seed: "s", team_hashes: { p1: HASH, p2: HASH }, steps: 5, base: [],
    exercised: Array.from({ length: 5 }, () => (mine ? ["move:a", "move:b", "move:only-the-pair"] : ["move:a", "move:b"])),
    classes: Array.from({ length: 5 }, () => ["speed", "redirection"]), difference: null, ms: { record: 1, natural: 1, forced: 1 },
    ...(sheet ? { format_id: mine && index % 8 === 7 ? OPEN : "closed-format" } : {}),
    ...(sheet && mine ? { blocks: { requests: 100, refused: 1 } } : {}),
    ...over,
  };
};
const corpus = (edit: (b: CampaignBattle) => CampaignLine = (b) => b, sheet = true): CampaignLine[] => Array.from({ length: 16 }, (_, i) => edit(battle(i, {}, sheet)));
const CHECKED: PairTestSources = { t1: "checked", t2: "checked", t3: "checked" };
const judge = (lines = corpus(), over: { rule?: Partial<NativeCheckRule["check_1"]>; audits?: string[]; tests?: PairTests | undefined; sources?: Partial<PairTestSources>; sheet?: boolean } = {}): CheckOneReport =>
  checkOne({ ...RULE, check_1: { ...RULE.check_1, ...over.rule } }, source(over.sheet ?? true), lines, classes, over.audits ?? AUDITS, "tests" in over ? over.tests : TESTS, "tests" in over && over.tests === undefined ? undefined : { ...CHECKED, ...over.sources }) as CheckOneReport;
const missed = (report: CheckOneReport): string[] => report.floors.filter((f) => !f.met).map((f) => f.id);

describe("a campaign held to the rule", () => {
  it("meets every floor exactly at its mark, and gives the steps of each group", () => {
    const report = judge();
    expect(missed(report)).toEqual([]);
    expect(report.met).toBe(true);
    expect(report.groups).toEqual({ "uniform-all": { battles: 4, steps: 20 }, "random-legal": { battles: 4, steps: 20 }, "pending-first": { battles: 4, steps: 20 }, "pair-closed": { battles: 2, steps: 10 }, "pair-open": { battles: 2, steps: 10 } });
    expect(report.pair_classes).toEqual({ speed: 20, redirection: 20 });
    // two of the pair's three combinations hold the move only it uses
    expect(report.new_combinations).toEqual({ pairs: 2, share_ppm: 666_666 });
  });

  it.each([
    ["battles", { min_battles: 17 }],
    ["pair_battles", { min_pair_battles: 5 }],
    ["pair_steps", { min_pair_steps: 21 }],
    ["scripted_steps", { min_scripted_steps: 61 }],
    ["rarest_class_steps", { min_class_steps: 81 }],
    ["rarest_class_steps_of_the_pair", { min_pair_class_steps: 21 }],
  ] as const)("misses %s one below its mark, and only that", (id, rule) => {
    const report = judge(corpus(), { rule });
    expect(missed(report)).toEqual([id]);
    expect(report.met).toBe(false);
  });

  it("misses the audits when one is absent or one too many", () => {
    for (const audits of [["1", "2"], ["1", "2", "3", "4"], []]) expect(missed(judge(corpus(), { audits }))).toEqual(["audits"]);
  });

  it("misses on a single difference, and counts no step after it", () => {
    const difference = { mode: "forced", kind: "draws", step: 1, seat: null, where: "x" } as const;
    const report = judge(corpus((b) => (b.index === 0 ? { ...b, difference } : b)));
    expect(report.floors.find((f) => f.id === "differences")).toMatchObject({ found: 1, met: false });
    expect(report.groups["uniform-all"]).toEqual({ battles: 4, steps: 17 });
    expect(missed(report)).toEqual(["scripted_steps", "rarest_class_steps", "differences"]);
  });

  it("does not count a battle the referee could not play", () => {
    const gone = (b: CampaignBattle): CampaignLine => ({ source: b.source, index: b.index, unplayable: { phase: "record", engine_error: "choices-done-after-request" } });
    expect(missed(judge(corpus((b) => (b.index === 0 ? gone(b) : b))))).toEqual(["battles", "scripted_steps", "rarest_class_steps"]);
    // the one open battle that is left is what the draw asks of three
    expect(judge(corpus((b) => (b.index === 7 ? gone(b) : b))).floors.find((f) => f.id === "pair_open_battles")).toMatchObject({ need: 1, found: 1, met: true });
  });

  it("holds a sheet pair to its open half and to the blocks it read, on the integers", () => {
    const closed = judge(corpus((b) => ({ ...b, format_id: "closed-format" })));
    expect(missed(closed)).toEqual(["pair_open_battles"]);
    // 5 of 400 blocks: 1.25%
    expect(missed(judge(corpus((b) => (b.index === 3 ? { ...b, blocks: { requests: 100, refused: 2 } } : b))))).toEqual(["refused_block_ppm"]);
    const none = judge(corpus((b) => (b.blocks === undefined ? b : { ...b, blocks: { requests: 0, refused: 0 } })));
    expect(none.floors.find((f) => f.id === "refused_block_ppm")).toMatchObject({ found: 0, met: false });
  });

  it("asks neither of a pair without the sheet, and says nothing about a corpus no pair played", () => {
    const report = judge(corpus((b) => b, false), { sheet: false });
    expect(report.met).toBe(true);
    expect(report.floors.map((f) => f.id)).not.toContain("refused_block_ppm");
    expect(Object.keys(report.groups)).toEqual(["uniform-all", "random-legal", "pending-first", "pair-closed"]);
    const { actor_mix: _none, ...scripted } = source();
    expect(checkOne(RULE, scripted, corpus(), classes, AUDITS, undefined, undefined)).toBeUndefined();
  });

  it("counts a figure that is missing as not met, and says that it is missing", () => {
    const t = ["t1_health_alarms", "t2_games", "t2_score_lower_bound_ppm", "t3_steps_per_group", "t3_distance_ppm", "t3_scripted_distance_ppm", "t1_files_checked", "t2_files_checked", "t3_files_checked"];
    const none = judge(corpus(), { tests: undefined });
    expect(missed(none)).toEqual(t);
    expect(none.floors.filter((f) => t.includes(f.id)).every((f) => f.found === null)).toBe(true);
    const { t2: _t2, ...partial } = TESTS;
    expect(missed(judge(corpus(), { tests: partial }))).toEqual(["t2_games", "t2_score_lower_bound_ppm"]);
    const empty = checkOne(RULE, source(), corpus(), { classes: [] } as never, AUDITS, TESTS, CHECKED) as CheckOneReport;
    // the battles name classes the file does not have: the figure is of those, never of nothing
    expect(empty.floors.filter((f) => f.id.startsWith("rarest")).map((f) => f.found)).toEqual([80, 20]);
    const silent = checkOne(RULE, source(), corpus((b) => ({ ...b, classes: b.classes.map(() => []) })), { classes: [] } as never, AUDITS, TESTS, CHECKED) as CheckOneReport;
    expect(silent.floors.filter((f) => f.id.startsWith("rarest"))).toMatchObject([{ found: null, met: false }, { found: null, met: false }]);
  });

  it.each([
    ["t1_health_alarms", { t1: { preview_alarm: true, battle_alarm: false, report_sha256: HASH } }],
    ["t1_health_alarms", { t1: { preview_alarm: false, battle_alarm: true, report_sha256: HASH } }],
    ["t2_games", { t2: { games: 399, score_lower_bound_ppm: 600_001, record_sha256: HASH } }],
    ["t2_score_lower_bound_ppm", { t2: { games: 400, score_lower_bound_ppm: 600_000, record_sha256: HASH } }],
    ["t3_steps_per_group", { t3: { steps_per_group: 29_999, distance_ppm: 200_000, scripted_distance_ppm: 0, shards_sha256: [HASH] } }],
    ["t3_distance_ppm", { t3: { steps_per_group: 30_000, distance_ppm: 199_999, scripted_distance_ppm: 0, shards_sha256: [HASH] } }],
    ["t3_scripted_distance_ppm", { t3: { steps_per_group: 30_000, distance_ppm: 200_000, scripted_distance_ppm: 100_000, shards_sha256: [HASH] } }],
  ] as [string, Partial<PairTests>][])("misses %s at the pair's own mark", (id, over) => {
    expect(missed(judge(corpus(), { tests: { ...TESTS, ...over } }))).toEqual([id]);
  });

  it("does not count a test whose files were not given, whatever its figures", () => {
    for (const part of ["t1", "t2", "t3"] as const) {
      const report = judge(corpus(), { sources: { [part]: "not_given" } });
      expect(report.met).toBe(false);
      expect(missed(report)).toEqual([`${part}_files_checked`]);
      expect(report.floors.find((f) => f.id === `${part}_files_checked`)).toEqual({ id: `${part}_files_checked`, rule: "exactly", need: 1, found: 0, met: false });
    }
  });
});

describe("the rule's exception for one pair", () => {
  const near = (over: Partial<NonNullable<PairTests["t3"]>> = {}): PairTests => ({ ...TESTS, t3: { ...(TESTS.t3 as NonNullable<PairTests["t3"]>), distance_ppm: 190_000, ...over } });

  it("lets the ledger count the pair's battles for the full tier, and names itself there with its rule", () => {
    const rule_sha256 = "5".repeat(64);
    const report = judge(corpus(), { tests: near() });
    expect(report.met).toBe(false);
    expect(checkOfLedger(report, rule_sha256)).toEqual({ check_met: true, pair_exception: { ...report.exception, rule_sha256 } });
    // without one, the check speaks for itself
    expect(checkOfLedger(judge(), rule_sha256)).toEqual({ check_met: true });
    expect(checkOfLedger(judge(corpus(), { tests: near({ distance_ppm: 189_999 }) }), rule_sha256)).toEqual({ check_met: false });
  });

  it("names the missed mark and never calls it met", () => {
    const report = judge(corpus(), { tests: near() });
    expect(missed(report)).toEqual(["t3_distance_ppm"]);
    expect(report.met).toBe(false);
    expect(report.exception).toEqual({ policy_id: POLICY, test: "t3_distance_ppm", needed_ppm: 200_000, found_ppm: 190_000, decision: "ADR-000 E1.1" });
  });

  it("is absent when every floor is met", () => {
    expect(judge()).not.toHaveProperty("exception");
  });

  it.each([
    ["one ppm less", { tests: near({ distance_ppm: 189_999 }) }],
    ["one ppm more", { tests: near({ distance_ppm: 190_001 }) }],
    ["another mark of T3 missed", { tests: near({ scripted_distance_ppm: 100_000 }) }],
    ["too few steps in T3", { tests: near({ steps_per_group: 29_999 }) }],
    ["T1 missed", { tests: { ...near(), t1: { preview_alarm: true, battle_alarm: false, report_sha256: HASH } } }],
    ["T2 missed", { tests: { ...near(), t2: { games: 400, score_lower_bound_ppm: 600_000, record_sha256: HASH } } }],
    ["another pair", { tests: { ...near(), policy_id: `policy:${"0".repeat(64)}` } }],
    ["T3's files not given", { tests: near(), sources: { t3: "not_given" as const } }],
    ["an audit missing", { tests: near(), audits: ["1", "2"] }],
    ["too few battles", { tests: near(), rule: { min_battles: 17 } }],
    ["no tests at all", { tests: undefined }],
  ])("does not hold with %s", (_name, over) => {
    const report = judge(corpus(), over);
    expect(report.met).toBe(false);
    expect(report).not.toHaveProperty("exception");
  });

  it("does not hold with a difference", () => {
    const difference = { mode: "forced", kind: "draws", step: 4, seat: null, where: "x" } as const;
    expect(judge(corpus((b) => (b.index === 0 ? { ...b, difference } : b)), { tests: near() })).not.toHaveProperty("exception");
  });
});

describe("the committed rule", () => {
  it("excepts one pair by its id, one test and one figure below the mark, and refuses anything wider", () => {
    const rule = loadNativeCheckRule();
    const other = (over: object) => () => readNativeCheckRule({ ...rule, pair_exception: { ...rule.pair_exception, ...over } });
    for (const pair_exception of [undefined, null, [rule.pair_exception]]) expect(() => readNativeCheckRule({ ...rule, pair_exception })).toThrow("pair_exception does not have exactly its known keys");
    expect(other({ more: 1 })).toThrow("pair_exception does not have exactly its known keys");
    for (const over of [{ policy_id: "policy:*" }, { policy_id: null }, { test: "t2_games" }, { decision: "yes" }, { decision: 1 }]) expect(other(over)).toThrow("pair_exception does not name one pair, test and decision");
    for (const found_ppm of [1.5, -1, "1"]) expect(other({ found_ppm })).toThrow("pair_exception.found_ppm is not a whole number");
    expect(other({ found_ppm: 200_000 })).toThrow("is not below the mark");
    expect(other({ found_ppm: 199_999 })()).toBeTruthy();
    expect(() => readNativeCheckRule({ ...rule, schema_version: 2 })).toThrow("not a version 3 record");
  });

  it("holds the accepted marks", () => {
    expect(loadNativeCheckRule()).toEqual({
      schema_version: 3,
      scripted_draws: "pair-campaign",
      max_refused_block_ppm: 10_000,
      check_1: { min_battles: 200_000, min_pair_battles: 50_000, min_pair_steps: 500_000, min_scripted_steps: 2_600_000, min_class_steps: 200, min_pair_class_steps: 200, audits: 3, max_differences: 0 },
      check_2: { min_steps: 250_000, min_class_steps: 200, max_extra_steps: 100_000, max_differences: 0, min_generation: 30, deadline_generation: 50 },
      pair_tests: { t2_games: 400, t2_score_lower_bound_above_ppm: 600_000, t3_steps_per_group: 30_000, t3_min_distance_ppm: 200_000, t3_scripted_distance_below_ppm: 100_000 },
      pair_exception: { policy_id: "policy:e5eeeb7683e172af19946c1261138b668669674eeeb2a77d1cc24f7b77d631d8", test: "t3_distance_ppm", found_ppm: 193_164, decision: "ADR-031 E31.6" },
      battle_ranges: { check_1: { first: 0, last: 399_999 }, check_2: { first: 400_000, last: 899_999 }, pair_tests: { first: 900_000, last: 999_999 } },
    });
  });

  it("names the scripted players' own draws by a word", () => {
    const rule = loadNativeCheckRule();
    for (const scripted_draws of [undefined, 1, "", "Two words", "a/b"]) expect(() => readNativeCheckRule({ ...rule, scripted_draws })).toThrow("scripted_draws is not a word");
  });

  it("sets the second check's generation before its deadline", () => {
    const rule = loadNativeCheckRule();
    for (const min_generation of [50, 51]) expect(() => readNativeCheckRule({ ...rule, check_2: { ...rule.check_2, min_generation } })).toThrow("not before its deadline_generation");
    expect(readNativeCheckRule({ ...rule, check_2: { ...rule.check_2, min_generation: 49 } })).toBeTruthy();
  });

  it("keeps the three purposes' battles apart", () => {
    const rule = loadNativeCheckRule();
    const ranges = (over: object) => () => readNativeCheckRule({ ...rule, battle_ranges: { ...rule.battle_ranges, ...over } });
    expect(ranges({ pair_tests: { first: 1_000_000, last: 1_000_000 } })()).toBeTruthy();
    for (const over of [{ pair_tests: { first: 899_999, last: 999_999 } }, { check_2: { first: 399_999, last: 500_000 } }, { check_2: { first: 500_000, last: 499_999 } }]) expect(ranges(over)).toThrow("not disjoint ranges");
    expect(ranges({ more: { first: 1, last: 2 } })).toThrow("battle_ranges does not have exactly its known keys");
    expect(ranges({ check_1: { first: 0 } })).toThrow("battle_ranges.check_1 does not have exactly its known keys");
    const range = { first: 10, last: 19 };
    expect([[10, 20], [19, 20], [9, 12], [15, 21], [12, 12]].map(([from, end]) => inRange(range, from as number, end as number))).toEqual([true, true, false, false, false]);
  });
});

describe("the pair's test results", () => {
  it("are read closed, and are of this very pair", () => {
    expect(readPairTests(TESTS, POLICY)).toEqual(TESTS);
    expect(readPairTests({ format: "pair-tests/1", policy_id: POLICY }, POLICY)).toEqual({ format: "pair-tests/1", policy_id: POLICY });
    expect(() => readPairTests(TESTS, `policy:${"0".repeat(64)}`)).toThrow("of another pair");
    for (const raw of [null, 3, {}, { ...TESTS, format: "pair-tests/2" }, { ...TESTS, verdict: true }]) expect(() => readPairTests(raw, POLICY)).toThrow(PairTestsError);
    for (const part of [{ t1: null }, { t1: { preview_alarm: false } }, { t1: { preview_alarm: 0, battle_alarm: false } }, { t2: { games: 1.5, score_lower_bound_ppm: 1 } }, { t2: { games: 1, score_lower_bound_ppm: 1_000_001 } }, { t3: { steps_per_group: -1, distance_ppm: 1, scripted_distance_ppm: 1 } }, { t2: { games: 1, score_lower_bound_ppm: 1, more: 1 } }]) {
      expect(() => readPairTests({ ...TESTS, ...part }, POLICY)).toThrow("does not have exactly its figures");
    }
    // each test names what it came from
    for (const part of [{ t1: { ...TESTS.t1, report_sha256: undefined } }, { t1: { ...TESTS.t1, report_sha256: "x" } }, { t2: { ...TESTS.t2, record_sha256: 1 } }, ...[[], HASH, [HASH, 1]].map((shards_sha256) => ({ t3: { ...TESTS.t3, shards_sha256 } }))]) expect(() => readPairTests({ ...TESTS, ...part }, POLICY)).toThrow("does not have exactly its figures");
  });

  it("are held to the files they name, as far as those are given, and say which were not", () => {
    const dir = mkdtempSync(join(tmpdir(), "pair-sources-"));
    const file = (name: string): string => {
      writeFileSync(join(dir, name), name);
      return join(dir, name);
    };
    const sha = (name: string): string => createHash("sha256").update(name).digest("hex");
    const [t1, t2, a, b] = ["health", "record", "shard-a", "shard-b"].map(file) as [string, string, string, string];
    const tests = { ...TESTS, t1: { ...TESTS.t1, report_sha256: sha("health") }, t2: { ...TESTS.t2, record_sha256: sha("record") }, t3: { ...TESTS.t3, shards_sha256: [sha("shard-a"), sha("shard-b")] } } as PairTests;
    expect(checkPairTestSources(tests, { t1, t2, t3: [b, a] })).toEqual({ t1: "checked", t2: "checked", t3: "checked" });
    expect(checkPairTestSources(tests, {})).toEqual({ t1: "not_given", t2: "not_given", t3: "not_given" });
    expect(checkPairTestSources(tests, { t2 })).toEqual({ t1: "not_given", t2: "checked", t3: "not_given" });
    for (const [part, files] of [["t1", { t1: t2 }], ["t2", { t2: t1 }], ["t3", { t3: [a] }], ["t3", { t3: [a, b, b] }], ["t3", { t3: [a, t1] }]] as const) expect(() => checkPairTestSources(tests, files)).toThrow(`${part} of the pair's test results was not computed from the files given for it`);
    expect(() => checkPairTestSources({ format: "pair-tests/1", policy_id: POLICY }, { t1 })).toThrow("t1 of the pair's test results was not computed from");
    expect(() => checkPairTestSources(tests, { t1: join(dir, "none") })).toThrow(new PairTestsError("a file given for t1 of the pair's tests cannot be read"));
  });
});
