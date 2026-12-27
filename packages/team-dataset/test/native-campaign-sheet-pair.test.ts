// The pair mix with and without the opponent sheet, with stand-ins for the policy worker and the native engine (Showdown): a pair that reads
// no sheet gives the bytes it gave before the campaign could play one that does; a sheet pair's blocks and choices do not move with what the
// opponent hides; and blocks the belief refused are counted per battle and held to the versioned rule. The real worker is in
// `native-campaign-sheet-pair.python.test.ts`.
import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { ACTIVE_FORMAT, ACTIVE_OPEN_FORMAT, activeFormatSample, actorRule, type BeliefFeaturesPort, computedFeatureSetup, goldenTeamVocabulary, jcs, type Json, loadEngine, pairFeatureSetup, pairSheetSetup, readTrainingRunConfig, type TrainingRunConfig, type PokemonSet, type PolicyClient, type PolicyQueryInput, resolveFormat, type SheetSetup, sheetStatement, showdownBattleBackend, teamHash } from "@areneon/showdown-bridge";
import { beforeAll, describe, expect, it } from "vitest";
import { readerSha256 } from "../../public-state/src/index.ts";
import { loadMechanicsConfig } from "../../showdown-bridge/src/mechanics-config.ts";
import { checkScenario } from "../../showdown-bridge/src/mechanics-scenario.ts";
import { SAMPLES_DIR } from "../../showdown-bridge/src/samples.ts";
import { createBeliefFeatures } from "../src/belief-features.ts";
import { freshSpec, isOpenPairBattle, loadInteractionClasses, poolHash, traceOf } from "../src/differential-battle.ts";
import { assertSheets, battleVerifier, type CampaignBattle, type CampaignSource, campaignSeed, pairBlocks } from "../src/native-campaign.ts";
import { readShard, runShard } from "../src/native-campaign-cli.ts";
import { openFormatOfPair, PAIR_MIXES, type PairIdentity, pairActorFactory } from "../src/native-campaign-pair.ts";
import { judgeBlocks, loadNativeCheckRule, NativeCheckRuleError, readNativeCheckRule } from "../src/native-check-rule.ts";
import { armPool } from "../src/native-engine-arm-cli.ts";

const FORMAT = ACTIVE_FORMAT;
const COMMIT = "a".repeat(40);
const engine = loadEngine();
const seed = campaignSeed({ backend_commit: COMMIT });
const tmp = (): string => mkdtempSync(join(tmpdir(), "sheet-pair-"));
const EXPECTED = fileURLToPath(new URL("../../../fixtures/backends/native-campaign-plain-pair.json", import.meta.url));
let pool: ReturnType<typeof armPool>;
let sheet: SheetSetup;
beforeAll(() => {
  pool = armPool(engine);
  const vocabulary = goldenTeamVocabulary();
  const port = createBeliefFeatures({ engine, vocabulary, reader_sha256: readerSha256(), manifest: resolveFormat(engine, FORMAT).manifest });
  sheet = { engine, vocabulary, port, scenario_id: checkScenario(engine, loadMechanicsConfig(FORMAT)) };
}, 240_000);

/** A client that keeps every query and answers with the scripted rule; with a sheet source it asks for blocks as a sheet pair's worker does. */
function client(setup?: SheetSetup): PolicyClient & { asked: { battle: string; query: PolicyQueryInput; choice: string }[] } {
  const asked: { battle: string; query: PolicyQueryInput; choice: string }[] = [];
  return {
    asked,
    ...(setup === undefined ? {} : { sheetSource: sheetStatement(setup) }),
    ask(battle, query) {
      const of = (pending: boolean): string[] => query.candidates.filter((c) => c.pending === pending).map((c) => c.choice);
      const choice = actorRule({ choices: of(false), pending: of(true) });
      asked.push({ battle, query, choice });
      return Promise.resolve({ schema_version: 1, identity: query.identity, choice, source_policy_id: query.policy_id, elapsed_ms: 0, deadline_outcome: "in_budget" } as never);
    },
  };
}
const identity = (over: Partial<PairIdentity> = {}): PairIdentity => ({ lineage_id: "l", run_config_hash: "c".repeat(64), generation: 2, member: null, checkpoints: { preview: "d".repeat(64), battle: "b".repeat(64) }, encoder_version: "fake-1", features_hash: null, play: null, policy_id: `policy:${"e".repeat(64)}`, mode: "sample", ...over });
const sourceOf = (pair: PairIdentity): CampaignSource => ({ fork_commit: COMMIT, pool_hash: poolHash(pool), format_id: FORMAT, max_turns: 12, actor_mix: { mixes: [...PAIR_MIXES], pair, ...(openFormatOfPair(pair) === undefined ? {} : { open_format: openFormatOfPair(pair) as string }) } });

/** Battles 0 to 7 of a corpus with the pair mix, played and written as the command writes them. */
async function shard(pair: PairIdentity, setup?: SheetSetup, [k, s]: [number, number] = [0, 1]): Promise<{ lines: CampaignBattle[]; asked: ReturnType<typeof client>["asked"] }> {
  const worker = client(setup);
  const out = join(tmp(), "s.jsonl");
  const native = showdownBattleBackend(engine);
  const record = async (index: number) => {
    const builders: { counts(): { requests: number; refused: number } }[] = [];
    const actors = pairActorFactory({ engine, client: worker, policy_id: pair.policy_id, known_synthetic: pool.known_synthetic, ...(setup === undefined ? {} : { sheet: setup, on_builder: (b) => void builders.push(b) }) });
    const trace = await traceOf(engine, freshSpec(seed, pool, index, FORMAT, 12, PAIR_MIXES, actors, openFormatOfPair(pair)));
    const counts = builders.map((b) => b.counts());
    return { trace, ms: 0, ...(counts.length === 0 ? {} : { blocks: { requests: counts.reduce((n, c) => n + c.requests, 0), refused: counts.reduce((n, c) => n + c.refused, 0) } }) };
  };
  await runShard({ record, natural: native, forced: native, open: { natural: native, forced: native }, classes: loadInteractionClasses(), source: sourceOf(pair) }, [k, s], 8, out);
  return { lines: readShard(out) as CampaignBattle[], asked: worker.asked };
}
const sha = (value: unknown): string => createHash("sha256").update(jcs(value as Json)).digest("hex");

describe("a pair that reads no sheet", () => {
  it("gives the bytes the campaign gave before it could play a pair that does", async () => {
    const { lines, asked } = await shard(identity());
    // The clock is the one part of a line that is not a function of the corpus.
    const found = {
      battles: lines.map(({ ms: _ms, ...line }) => ({ battle_id: line.battle_id, steps: line.steps, keys: Object.keys(line), sha256: sha(line) })),
      queries: { count: asked.length, sha256: sha(asked) },
    };
    if (process.env.ARENEON_WRITE_PLAIN_PAIR === "1") writeFileSync(EXPECTED, `${JSON.stringify(found, null, 1)}\n`);
    expect(found).toEqual(JSON.parse(readFileSync(EXPECTED, "utf8")));
    expect(pairBlocks(loadNativeCheckRule(), sourceOf(identity()), lines)).toBeUndefined();
  }, 300_000);
});

describe("what the opponent hides never reaches a sheet pair's seat", () => {
  /** One pair battle: `p2` brings its first four by the scripted rule, so its fifth and sixth Pokemon are shown at Team Preview and never again. */
  const play = async (edit: (team: PokemonSet[]) => void, setup: (teams: Record<"p1" | "p2", PokemonSet[]>) => SheetSetup = () => sheet) => {
    const base = freshSpec(seed, pool, 3, FORMAT, 12, PAIR_MIXES);
    const teams = { p1: structuredClone(base.teams.p1) as PokemonSet[], p2: structuredClone(base.teams.p2) as PokemonSet[] };
    edit(teams.p2);
    const used = setup(teams);
    const worker = client(used);
    // The edited team is no pool team: it is named synthetic here, as the pool's are.
    const known = new Set([...pool.known_synthetic, teamHash(teams.p2)]) as unknown as typeof pool.known_synthetic;
    const actors = pairActorFactory({ engine, client: worker, policy_id: identity().policy_id, known_synthetic: known, sheet: used });
    await traceOf(engine, { ...base, teams, actors: actors(3, base.seed, teams, base.format_id) });
    const mine = worker.asked.filter((a) => a.battle.endsWith("-p1"));
    return { queries: mine.map((a) => a.query), blocks: mine.map((a) => a.query.opponent_sheet), choices: mine.map((a) => a.choice), other: worker.asked.filter((a) => a.battle.endsWith("-p2")).map((a) => a.query) };
  };
  /** Another nature and swapped items on the two Pokemon that stay at home: hidden from the other player in a closed battle. */
  const hide = (team: PokemonSet[]): void => {
    const [fifth, sixth] = [team[4] as PokemonSet, team[5] as PokemonSet];
    [fifth.item, sixth.item] = [sixth.item, fifth.item];
    for (const set of [fifth, sixth]) set.nature = set.nature === "Bold" ? "Calm" : "Bold";
  };

  it("gives the same queries, blocks and choices at every request, while the opponent's own queries do change", async () => {
    const [before, after] = [await play(() => undefined), await play(hide)];
    expect(before.blocks.length).toBeGreaterThan(4);
    expect(before.blocks.every((block) => block?.source.kind === "belief" && block.source.refusal === undefined)).toBe(true);
    expect(after.blocks).toEqual(before.blocks);
    expect(after.choices).toEqual(before.choices);
    expect(after.queries).toEqual(before.queries);
    expect(after.other).not.toEqual(before.other);
  }, 300_000);

  it("negative control: a belief that looks at the opponent's real team is caught by the same comparison", async () => {
    const leaky = (teams: Record<"p1" | "p2", PokemonSet[]>): SheetSetup => {
      const real = sheet.port;
      const port: BeliefFeaturesPort = {
        ...real,
        features_hash: real.features_hash,
        sheet: (input) => {
          const block = real.sheet(input);
          const slots = block.slots.map((slot, i) => (i === 5 && teams.p2[5]?.nature === "Bold" ? { ...slot, brought_ppm: 0, brought_source: "unknown" as const } : slot));
          return { ...block, slots: slots as typeof block.slots };
        },
      };
      return { ...sheet, port };
    };
    const [before, after] = [await play(() => undefined, leaky), await play(hide, leaky)];
    expect(after.blocks).not.toEqual(before.blocks);
  }, 300_000);
});

const reads = (): PairIdentity => identity({ sheet_hash: sheet.port.features_hash });

describe("the open-sheet half of a sheet pair's battles", () => {
  it("is exactly one of every two pair battles in a row, drawn by the seed, and never a scripted battle", () => {
    const open = (from: string): boolean[] => Array.from({ length: 400 }, (_, i) => isOpenPairBattle(from, i, 4));
    const drawn = open(seed);
    expect(drawn.some((yes, i) => yes && i % 4 !== 3)).toBe(false);
    const pairs = drawn.filter((_, i) => i % 4 === 3);
    for (let i = 0; i < pairs.length; i += 2) expect([pairs[i], pairs[i + 1]].filter(Boolean)).toHaveLength(1);
    expect(new Set(pairs.filter((_, i) => i % 2 === 0)).size).toBe(2); // not simply every second one
    expect(open(`${seed}x`)).not.toEqual(drawn);
    // seeds and teams are the closed corpus's, battle for battle
    for (const i of [0, 3, 7]) {
      const [plain, half] = [freshSpec(seed, pool, i, FORMAT, 12, PAIR_MIXES), freshSpec(seed, pool, i, FORMAT, 12, PAIR_MIXES, undefined, ACTIVE_OPEN_FORMAT)];
      expect([half.seed, half.teams, half.battle_id]).toEqual([plain.seed, plain.teams, plain.battle_id]);
      expect(half.format_id).toBe(drawn[i] === true ? ACTIVE_OPEN_FORMAT : FORMAT);
    }
  });

  it("is played with the sheet in the block, named in every line, and the same from any split into shards", async () => {
    const whole = await shard(reads(), sheet);
    expect(whole.lines.map((b) => b.format_id)).toEqual(whole.lines.map((b) => (isOpenPairBattle(seed, b.index, 4) ? ACTIVE_OPEN_FORMAT : FORMAT)));
    expect(whole.lines.filter((b) => b.format_id === ACTIVE_OPEN_FORMAT)).toHaveLength(1);
    const open = whole.lines.find((b) => b.format_id === ACTIVE_OPEN_FORMAT) as CampaignBattle;
    const kinds = (index: number): string[] => [...new Set(whole.asked.filter((a) => a.battle.startsWith(`campaign-${index}-`)).map((a) => a.query.opponent_sheet?.source.kind as string))];
    expect(kinds(open.index)).toEqual(["engine-sheet"]);
    expect(kinds(open.index === 3 ? 7 : 3)).toEqual(["belief"]);
    expect(whole.lines.map((b) => b.difference)).toEqual(whole.lines.map(() => null));
    const plain = (lines: CampaignBattle[]) => lines.map(({ ms: _ms, ...line }) => line).sort((a, b) => a.index - b.index);
    const parts = [...(await shard(reads(), sheet, [0, 3])).lines, ...(await shard(reads(), sheet, [1, 3])).lines, ...(await shard(reads(), sheet, [2, 3])).lines];
    expect(plain(parts)).toEqual(plain(whole.lines));
    // the ledger's check: the format a battle states is the one its index draws
    const verify = battleVerifier(sourceOf(reads()), pool);
    for (const line of whole.lines) verify(line);
    const { format_id: _gone, ...silent } = open;
    for (const line of [{ ...open, format_id: FORMAT }, silent, { ...(whole.lines[0] as CampaignBattle), format_id: ACTIVE_OPEN_FORMAT }]) expect(() => verify(line as CampaignBattle)).toThrow("not of the format its index draws");
  }, 900_000);

  it("shows both sheets to both players, and no closed battle shows one: a trace that does otherwise is refused", async () => {
    const source = sourceOf(reads());
    const at = [3, 7].find((i) => isOpenPairBattle(seed, i, 4)) as number;
    const rule = pairActorFactory({ engine, client: client(), policy_id: reads().policy_id, known_synthetic: pool.known_synthetic });
    const open = await traceOf(engine, freshSpec(seed, pool, at, FORMAT, 12, PAIR_MIXES, rule, ACTIVE_OPEN_FORMAT));
    const closed = await traceOf(engine, freshSpec(seed, pool, 0, FORMAT, 12, PAIR_MIXES));
    assertSheets(source, open);
    assertSheets(source, closed);
    const line = open.steps.flatMap((step) => step.channels.p1).find((l) => l.startsWith("|showteam|")) as string;
    const leaking = structuredClone(closed);
    (leaking.steps[1] as { channels: Record<"p2", string[]> }).channels.p2.push(line);
    expect(() => assertSheets(source, leaking)).toThrow("a closed battle shows a team sheet");
    expect(() => assertSheets(source, { ...closed, format_id: ACTIVE_OPEN_FORMAT })).toThrow("does not show both team sheets");
    expect(() => assertSheets(source, { ...closed, format_id: "other" })).toThrow("neither format");
    // a corpus without open battles takes none
    expect(() => assertSheets(sourceOf(identity()), open)).toThrow("a closed battle shows a team sheet");
  }, 300_000);
});

describe("a pair that reads the damage rows of the state on the field, set up from its run config (pairFeatureSetup)", () => {
  const config = (set: string, hash: string): TrainingRunConfig => {
    const raw = activeFormatSample(JSON.parse(readFileSync(join(SAMPLES_DIR, "v1/training-run-config/valid/tiny.json"), "utf8"))) as { model: { encoder: { options?: unknown } } };
    raw.model.encoder.options = { candidate_features: { feature_set: set, feature_set_hash: hash }, ...(set === "probe-damage-sheet/1" ? { opponent_sheet: { feature_set: "opponent-sheet/1", feature_set_hash: sheet.port.features_hash } } : {}) };
    return readTrainingRunConfig(raw);
  };
  /** The start of one pair battle in `format`, by the seats the campaign makes from the run config: every query the worker was asked. */
  const play = async (set: string, format: string): Promise<PolicyQueryInput[]> => {
    const named = config(set, computedFeatureSetup(engine, config(set, "0".repeat(64)))?.found as string);
    const features = pairFeatureSetup(engine, named) as NonNullable<ReturnType<typeof pairFeatureSetup>>;
    const reads = pairSheetSetup(engine, named, createBeliefFeatures);
    const worker = { ...client(reads?.setup), featureSet: features.statement };
    const base = freshSpec(seed, pool, 3, format, 5, PAIR_MIXES);
    const actors = pairActorFactory({ engine, client: worker, policy_id: identity().policy_id, features: features.configs, known_synthetic: pool.known_synthetic, ...(reads === undefined ? {} : { sheet: reads.setup }) });
    await traceOf(engine, { ...base, actors: actors(3, base.seed, base.teams, format) });
    for (const { query } of worker.asked) expect(query.candidate_features).toMatchObject(features.statement);
    return worker.asked.map((a) => a.query);
  };
  const rows = (queries: PolicyQueryInput[]) => queries.map((q) => q.candidate_features?.rows);

  it("plays closed and open games with either set, and only the sheet's set reads the sheet of an open game", async () => {
    const closed = { damage: await play("probe-damage/4", FORMAT), sheet: await play("probe-damage-sheet/1", FORMAT) };
    const open = { damage: await play("probe-damage/4", ACTIVE_OPEN_FORMAT), sheet: await play("probe-damage-sheet/1", ACTIVE_OPEN_FORMAT) };
    for (const queries of [closed.damage, closed.sheet, open.damage, open.sheet]) expect(rows(queries).flat().filter((row) => row !== undefined).length).toBeGreaterThan(20);
    // The stand-in's choices do not read the rows, so both sets are asked at the same requests of the same battle.
    expect(rows(closed.sheet)).toEqual(rows(closed.damage));
    expect(rows(open.damage)).toEqual(rows(closed.damage));
    expect(rows(open.sheet)).not.toEqual(rows(open.damage));
    expect(open.sheet.every((q) => q.opponent_sheet?.source.kind === "engine-sheet")).toBe(true);
    expect(closed.sheet.every((q) => q.opponent_sheet?.source.kind === "belief")).toBe(true);
    expect([...closed.damage, ...open.damage].every((q) => q.opponent_sheet === undefined)).toBe(true);
  }, 600_000);
});

describe("blocks the belief refused", () => {
  /** The real belief, refusing every block from the `from`-th on. */
  const refusing = (from: number): SheetSetup => {
    let n = 0;
    const unknown = { source: "unknown" as const, entries: [], other_ppm: 0 };
    const port: BeliefFeaturesPort = {
      ...sheet.port,
      features_hash: sheet.port.features_hash,
      sheet: (input) => {
        const block = sheet.port.sheet(input);
        if (n++ < from) return block;
        const slots = block.slots.map(({ species }) => ({ species, brought_ppm: 0, brought_source: "unknown" as const, item: unknown, ability: unknown, nature: unknown, moves: { source: "unknown" as const, entries: [], slots_known: 0 } }));
        return { source: { kind: "belief", hash: sheet.port.features_hash, refusal: "evidence_has_no_support" }, slots: slots as unknown as typeof block.slots } as unknown as ReturnType<BeliefFeaturesPort["sheet"]>;
      },
    };
    return { ...sheet, port };
  };

  it("are counted in the pair's battles alone, and the whole shard is judged", async () => {
    const good = await shard(reads(), sheet);
    expect(good.lines.map((b) => b.blocks !== undefined)).toEqual([false, false, false, true, false, false, false, true]);
    const pairQueries = good.asked.length;
    expect(pairBlocks(loadNativeCheckRule(), sourceOf(reads()), good.lines)).toEqual({ requests: pairQueries, refused: 0, refused_ppm: 0, valid: true });
    const bad = await shard(reads(), refusing(6));
    const verdict = pairBlocks(loadNativeCheckRule(), sourceOf(reads()), bad.lines);
    expect(verdict).toMatchObject({ requests: bad.asked.length, refused: bad.asked.length - 6, valid: false });
    // The seats played on: in a closed game a refusal is a block that says so; in an open one the sheet stays and the share brought is unknown.
    const late = bad.asked.slice(6).map((a) => a.query.opponent_sheet);
    expect(new Set(late.map((block) => block?.source.kind))).toEqual(new Set(["belief", "engine-sheet"]));
    for (const block of late) {
      if (block?.source.kind === "belief") expect(block.source.refusal).toBe("evidence_has_no_support");
      else expect(block?.slots.every((slot) => slot.item.source === "sheet" && slot.brought_source === "unknown")).toBe(true);
    }
    // A pair battle that states no counts, counts in a scripted battle and impossible counts are refused.
    const [scripted, pair] = [good.lines[0] as CampaignBattle, good.lines[3] as CampaignBattle];
    const { blocks: _gone, ...silent } = pair;
    for (const line of [silent, { ...scripted, blocks: { requests: 1, refused: 0 } }, { ...pair, blocks: { requests: 1, refused: 2 } }, { ...pair, blocks: { requests: 1.5, refused: 0 } }]) {
      expect(() => pairBlocks(loadNativeCheckRule(), sourceOf(reads()), [line as CampaignBattle])).toThrow("does not state the sheet blocks");
    }
  }, 600_000);

  it("are held to the committed limit, exactly at the mark", () => {
    const rule = loadNativeCheckRule();
    expect(rule.max_refused_block_ppm).toBe(10_000);
    expect(judgeBlocks(rule, { requests: 10_000, refused: 100 })).toEqual({ requests: 10_000, refused: 100, refused_ppm: 10_000, valid: true });
    expect(judgeBlocks(rule, { requests: 10_000, refused: 101 }).valid).toBe(false);
    // 10,000.9 parts per million: shown rounded down, judged on the integers
    expect(judgeBlocks(rule, { requests: 9_999, refused: 100 })).toMatchObject({ refused_ppm: 10_001, valid: false });
    expect(judgeBlocks(rule, { requests: 0, refused: 0 }).valid).toBe(false);
  });

  it("have a rule that is read closed", () => {
    const rule = loadNativeCheckRule();
    for (const raw of [null, 1, {}, { ...rule, schema_version: 1 }, { ...rule, more: 1 }, { ...rule, check_1: undefined }, { ...rule, check_2: { ...rule.check_2, more: 1 } }, { ...rule, pair_tests: null }]) expect(() => readNativeCheckRule(raw)).toThrow(NativeCheckRuleError);
    for (const ppm of [-1, 0.5, 1_000_001, "1"]) expect(() => readNativeCheckRule({ ...rule, max_refused_block_ppm: ppm })).toThrow("not a whole number in its range");
    expect(() => readNativeCheckRule({ ...rule, check_1: { ...rule.check_1, min_battles: 1.5 } })).toThrow("check_1.min_battles is not a whole number");
  });
});
