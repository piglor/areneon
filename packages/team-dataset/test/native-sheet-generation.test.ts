// A natively played generation of a pair that reads the opponent sheet, in both sheet regimes (ADR-027 section 5): the driver's own native
// generation code with the pinned Showdown standing in for the native engine. The blocks the writers recompute from the written Episodes are
// the ones the seats played with: the tensor audit is held to them, the stream carries them and the batch-1 re-score is asked with them.
import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { newStanding } from "@areneon/native-engine-bridge";
import {
  ACTIVE_FORMAT, ACTIVE_OPEN_FORMAT, activeFormatSample, actorRule, engineSheetHashOf, type Episode, jcs, type Json, type NativeGameRecord, type PolicyClient, type PolicyQueryInput, readPolicyQuery,
  readTrainingExample, readTrainingRunConfig, resolveFormat, sheetSetup, showdownBattleBackend, spoolExamples, type TrainingRunConfig,
} from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { BACKEND, classes, entitiesOf, ledgerOf, traceNamed } from "../../native-engine-bridge/test/shadow-support.ts";
import { readerSha256 } from "../../public-state/src/index.ts";
import { goldenTeamVocabulary } from "../../showdown-bridge/src/golden.ts";
import { SAMPLES_DIR } from "../../showdown-bridge/src/samples.ts";
import { createBeliefFeatures } from "../src/belief-features.ts";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { DATASETS_DIR } from "../src/fixtures.ts";
import { datasetTeamPool } from "../src/loop-pool.ts";
import { type NativeAuditInput, playNativeGeneration } from "../src/native-generation.ts";
import { nativeHost, type NativeBackend } from "../src/native-host.ts";
import { rescoreAttempt, type RescoreInput, type RescoreWorker } from "../src/native-rescore.ts";
import { SheetPool } from "../src/sheet-pool.ts";
import { engine } from "./support.ts";

const POLICY = `policy:${"c".repeat(64)}`;
const ROUTED = `policy:${"d".repeat(64)}`;
const TEAM = entitiesOf(traceNamed("x"));
const DATASET = join(DATASETS_DIR(ACTIVE_FORMAT), "fixtures-v1");
const json = (path: string) => JSON.parse(readFileSync(join(SAMPLES_DIR, path), "utf8")) as { generation: Record<string, unknown>; model: { encoder: { options?: unknown } } };
const sha = (value: unknown): string => createHash("sha256").update(jcs(value as Json)).digest("hex");
const factory = (context: Parameters<typeof createBeliefFeatures>[0]) => createBeliefFeatures(context);

let config: TrainingRunConfig;
let setup: NonNullable<ReturnType<typeof sheetSetup>>;
let pool: ReturnType<typeof datasetTeamPool>;
let ledger: ReturnType<typeof ledgerOf>;
let dir: string;

beforeAll(() => {
  dir = mkdtempSync(join(tmpdir(), "areneon-native-sheet-"));
  const { features_hash } = createBeliefFeatures({ engine, vocabulary: goldenTeamVocabulary(), reader_sha256: readerSha256(), manifest: resolveFormat(engine, ACTIVE_FORMAT).manifest });
  const tiny = activeFormatSample(json("v1/training-run-config/valid/tiny.json"));
  const { backends } = json("v1/training-run-config/valid/native-backend-full.json").generation;
  config = readTrainingRunConfig({
    ...tiny,
    generation: { ...tiny.generation, games: 4, baseline_games: [], excluded_abilities: ["Illusion"], backends },
    team_dataset: { path: DATASET, dataset_hash: verifiedDatasetHash(engine, DATASET, ACTIVE_FORMAT) },
    // Half open, half closed from the first generation: the production mix.
    sheet_regimes: { open_format: ACTIVE_OPEN_FORMAT, closed_share_ppm: 500_000, open_only_generations: 0, closed_sheet_source: "belief" },
    model: { ...tiny.model, encoder: { ...tiny.model.encoder, options: { opponent_sheet: { feature_set: "opponent-sheet/1", feature_set_hash: features_hash } } } },
  });
  setup = sheetSetup(engine, config, factory) as typeof setup;
  pool = datasetTeamPool(engine, config);
  ledger = ledgerOf([{ count: 60, entities: TEAM }, { count: 22, entities: ["ability:p", "ability:q"], exercised: ["ability:p"] }, { count: 25, entities: ["ability:p"] }, { count: 25, entities: ["ability:q"] }]);
});
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const choiceOf = (query: PolicyQueryInput): string =>
  actorRule({ choices: query.candidates.filter((c) => !c.pending).map((c) => c.choice), pending: query.candidates.filter((c) => c.pending).map((c) => c.choice) });

/** The pair's worker: it states the run's sheet source, re-reads every query and keeps the block of each request it was asked. */
function worker(): PolicyClient & { beginGame: () => Promise<void>; blocks: Map<string, PolicyQueryInput["opponent_sheet"]> } {
  const blocks = new Map<string, PolicyQueryInput["opponent_sheet"]>();
  return {
    blocks,
    beginGame: () => Promise.resolve(),
    sheetSource: setup.statement,
    ask(battle, query) {
      readPolicyQuery({ ...query, query_id: 1 });
      blocks.set(`${battle}/${query.identity.request_seq}`, query.opponent_sheet);
      return Promise.resolve({ schema_version: 1, identity: query.identity, choice: choiceOf(query), source_policy_id: query.policy_id, elapsed_ms: 0, deadline_outcome: "in_budget" });
    },
  };
}

/** The block a native check would make that wrongly ruled an ability out: the first ability of a slot that may have several is gone, its share with the rest. */
function withoutAnAbility(block: PolicyQueryInput["opponent_sheet"]): PolicyQueryInput["opponent_sheet"] | undefined {
  if (block === undefined) return undefined;
  const wrong = structuredClone(block) as unknown as { slots: { ability: { entries: { ppm: number }[]; other_ppm: number } }[] };
  const ability = wrong.slots.find((slot) => slot.ability.entries.length > 1)?.ability;
  if (ability === undefined) return undefined;
  ability.other_ppm += (ability.entries.shift() as { ppm: number }).ppm;
  return wrong as unknown as PolicyQueryInput["opponent_sheet"];
}

type Tamper = "digest" | "sheet" | "no-hash" | "block";

/** The stand-in engine, whose records name for each decision the block its seat was asked with, as a native loop's do (its hash, and the digest of what was fed). */
function backendOf(client: ReturnType<typeof worker>, tamper: Tamper | undefined): NativeBackend {
  const real = showdownBattleBackend(engine) as unknown as ReturnType<NonNullable<Parameters<typeof nativeHost>[0]["natural"]>>;
  const host = nativeHost({ engine, command: { bin: "x", prefix: [], dex: "x" }, backend_commit: BACKEND.backend_commit, format_id: ACTIVE_FORMAT, teams: pool.teams, max_turns: config.generation.max_turns, natural: () => real, forcedBackend: () => real });
  return {
    ...host,
    sheet_hashes: true,
    async *play(entries, tools, context) {
      let planted = false;
      for await (const record of host.play(entries, tools, context)) {
        if (!("decisions" in record)) {
          yield record;
          continue;
        }
        const decisions: NativeGameRecord["decisions"] = record.choices.map(({ player, request_seq }) => {
          const block = sha(client.blocks.get(`game-${record.plan_index}-${player}/${request_seq}`));
          return { player, request_seq, rows: null, tensor_sha256: block, sheet_sha256: block };
        });
        // The last game of the plan alone, which the sampled audit below does not read.
        const touched = record.plan_index === 3 ? decisions[0] : undefined;
        // The wrong block is what native play fed and what it names: only the rebuild can tell.
        for (const decision of tamper === "block" && !planted ? decisions : []) {
          const wrong = withoutAnAbility(client.blocks.get(`game-${record.plan_index}-${decision.player}/${decision.request_seq}`));
          if (wrong === undefined) continue;
          decision.tensor_sha256 = decision.sheet_sha256 = sha(wrong);
          planted = true;
          break;
        }
        if (touched !== undefined && tamper === "digest") touched.tensor_sha256 = "0".repeat(64);
        if (touched !== undefined && tamper === "sheet") touched.sheet_sha256 = "0".repeat(64);
        if (touched !== undefined && tamper === "no-hash") delete touched.sheet_sha256;
        yield { ...record, decisions } as NativeGameRecord;
      }
    },
  };
}

async function play(name: string, tamper?: Tamper, mode: Pick<NativeAuditInput, "mode" | "stride" | "floor"> = { mode: "full" }, sheets?: SheetPool) {
  const client = worker();
  const rescored: PolicyQueryInput[] = [];
  const batch1 = (): RescoreWorker => ({
    start: () => Promise.resolve(),
    close: () => Promise.resolve(),
    ask: () => Promise.reject(new Error("one forward answers both")),
    evaluate: (_battle, query) => {
      rescored.push(query as unknown as PolicyQueryInput);
      return Promise.resolve({ identity: query.identity, prior_ppm: query.candidates.map(() => 0), value_ppm: 0, choice: choiceOf(query as unknown as PolicyQueryInput) }) as never;
    },
  });
  const counted: number[] = [];
  const audit: NativeAuditInput = { ...mode, digest: (_observation, extras) => Promise.resolve(sha(extras?.opponent_sheet)) };
  const out = join(dir, name);
  const ran = await playNativeGeneration({
    options: { engine, config, generation: 1, policy_id: POLICY, client, pool, sheet: setup.setup, on_sheet_counts: (game) => void counted.push(game) },
    routed_policy_id: ROUTED,
    out,
    standing: newStanding(ledger),
    backend: backendOf(client, tamper),
    forms: { forms: [] } as never,
    classes,
    writers: sheets?.size ?? 2,
    ...(sheets === undefined ? {} : { sheet_build: (task) => sheets.build(1, task) }),
    now: () => 1_800_000_000,
    // One game stays on Showdown, under the routed id: both paths of one generation.
    route: (plan, { mode }) => new Set(mode === "showdown" ? [] : plan.filter((e) => e.game !== 0).map((e) => e.game)),
    entities: () => TEAM,
    audit,
    rescore: { worker: batch1, played: (decisions) => new Map(decisions.map(({ key, query }) => [key, query.candidates.map(() => 0)])) },
  });
  const examples = readFileSync(join(out, "stream.jsonl"), "utf8").split("\n").filter((line) => line !== "").map((line) => readTrainingExample(JSON.parse(line)));
  return { ran, client, rescored, counted, examples, out };
}

describe("a native generation of a pair that reads the opponent sheet, half open and half closed", () => {
  let first: Awaited<ReturnType<typeof play>>;
  beforeAll(async () => void (first = await play("first")), 1_200_000);

  it("commits its first attempt: every audited decision's block is the one its seat played with", () => {
    const { summary } = first.ran;
    expect(summary.attempts).toHaveLength(1);
    expect(summary.native).toMatchObject({ native_games: 3, routed_games: 1, divergences: 0 });
    expect(summary.tensor_audit).toMatchObject({ mode: "full", mismatched: 0 });
    expect(summary.tensor_audit.checked).toBeGreaterThan(0);
    // Every audited decision has a block and every block is built again; the game played on Showdown is not in the count.
    expect(summary.sheet_blocks).toEqual({ decisions: summary.tensor_audit.checked, recomputed: summary.tensor_audit.checked, ms: expect.any(Number) });
    expect(Number.isInteger(summary.sheet_blocks?.ms)).toBe(true);
    expect(first.ran.result.run_record.regimes).toEqual({ open: 2, closed: 2 });
  });

  it("writes the played blocks into the stream, each of its game's regime, and no |showteam| or sheet field reaches a closed game", () => {
    const sent = new Set([...first.client.blocks.values()].map((block) => jcs(block as unknown as Json)));
    const { feature_set_hash } = setup.statement;
    const seen = { open: 0, closed: 0 };
    for (const { observation, opponent_sheet } of first.examples) {
      const regime = observation.manifest.format_id === ACTIVE_OPEN_FORMAT ? "open" : "closed";
      seen[regime]++;
      expect(sent.has(jcs(opponent_sheet as unknown as Json))).toBe(true);
      expect(opponent_sheet?.source).toMatchObject(regime === "open" ? { kind: "engine-sheet", hash: engineSheetHashOf(feature_set_hash) } : { kind: "belief", hash: feature_set_hash });
      expect(observation.log.filter((line) => line.startsWith("|showteam|"))).toHaveLength(regime === "open" ? 2 : 0);
      const sources = (opponent_sheet?.slots ?? []).flatMap((slot) => [slot.item.source, slot.ability.source, slot.nature.source, slot.moves.source]);
      expect(sources.every((source) => (source === "sheet") === (regime === "open"))).toBe(true);
    }
    expect(seen.open).toBeGreaterThan(0);
    expect(seen.closed).toBeGreaterThan(0);
  });

  it("counts the blocks of every game, whichever engine played it, and asks the re-score with the played blocks", () => {
    expect(first.ran.result.games).toHaveLength(4);
    for (const game of first.ran.result.games) {
      expect(game.sheet?.requests, `game ${game.game}`).toBeGreaterThan(0);
      expect(game.sheet?.refused, `game ${game.game}`).toBe(0);
    }
    expect([...new Set(first.counted)].sort()).toEqual([0, 1, 2, 3]);
    expect(first.rescored.length).toBeGreaterThan(0);
    const sent = new Set([...first.client.blocks.values()].map((block) => jcs(block as unknown as Json)));
    for (const query of first.rescored) expect(sent.has(jcs(query.opponent_sheet as unknown as Json))).toBe(true);
    // The sidecars and the spool are scratch: a committed generation holds none.
    expect(readdirSync(first.out)).not.toContain("features");
  });

  it("is byte-identical on a rerun", async () => {
    const second = await play("second");
    for (const name of ["stream.jsonl", "plan.json", "league-run.json", "generation.json", "training-set.json"]) expect(readFileSync(join(second.out, name), "utf8"), name).toBe(readFileSync(join(first.out, name), "utf8"));
    expect(readdirSync(join(second.out, "episodes")).sort()).toEqual(readdirSync(join(first.out, "episodes")).sort());
  }, 1_200_000);

  it.each([1, 4])("writes the same bytes with %i worker threads building the blocks, and holds them to the played ones", async (size) => {
    const sheets = new SheetPool(size, { config });
    try {
      const built = await play(`workers-${size}`, undefined, undefined, sheets);
      for (const name of ["stream.jsonl", "plan.json", "league-run.json", "generation.json", "training-set.json"]) expect(readFileSync(join(built.out, name), "utf8"), name).toBe(readFileSync(join(first.out, name), "utf8"));
      expect(readdirSync(join(built.out, "episodes")).sort()).toEqual(readdirSync(join(first.out, "episodes")).sort());
      expect(built.ran.summary.sheet_blocks).toEqual({ ...first.ran.summary.sheet_blocks, ms: expect.any(Number) });
      expect(built.ran.summary.sheet_blocks?.ms).toBeGreaterThan(0);
      if (size === 4) expect((await play("workers-tampered", "sheet", undefined, sheets)).ran.summary.attempts[0]).toMatchObject({ canary_failed: true });
    } finally {
      await sheets.close();
    }
  }, 1_200_000);

  it("with scenarios left out, writes the same bytes, counts them, and still finds a block that a wrong native trapping answer made", async () => {
    const sheets = new SheetPool(2, { config, scenarios: "needed" });
    try {
      const built = await play("needed", undefined, undefined, sheets);
      for (const name of ["stream.jsonl", "plan.json", "league-run.json", "generation.json", "training-set.json"]) expect(readFileSync(join(built.out, name), "utf8"), name).toBe(readFileSync(join(first.out, name), "utf8"));
      const { recomputed, decisions } = first.ran.summary.sheet_blocks ?? {};
      expect(built.ran.summary.sheet_blocks).toEqual({ recomputed, decisions, ms: expect.any(Number), scenarios: { skipped: expect.any(Number), replayed: expect.any(Number) } });
      expect(built.ran.summary.sheet_blocks?.scenarios?.skipped).toBeGreaterThan(0);
      const { summary } = (await play("needed-wrong", "block", undefined, sheets)).ran;
      expect(summary.attempts[0]).toMatchObject({ canary_failed: true });
      expect(summary.native.native_games).toBe(0);
      expect(summary.audit_failures).toEqual([{ attempt: 1, comparison: "sheet_block_hash", plan_index: expect.any(Number), player: expect.any(String), request_seqs: [expect.any(Number)] }]);
    } finally {
      await sheets.close();
    }
  }, 1_200_000);

  it("commits nothing when a worker thread fails", async () => {
    const sheets = new SheetPool(2, { config }, "data:text/javascript,export const createSheetService = () => ({ answer() { process.exit(3); } });");
    await expect(play("workers-ended", undefined, undefined, sheets)).rejects.toThrow("an opponent sheet worker ended");
    expect(existsSync(join(dir, "workers-ended", "stream.jsonl"))).toBe(false);
    await sheets.close();
  }, 1_200_000);

  it("re-scores an Episode with no spool file with the blocks recomputed from it, and refuses a spool file that holds none", async () => {
    const episodes = join(first.out, "episodes");
    const read = (name: string) => JSON.parse(readFileSync(join(episodes, name), "utf8")) as Episode;
    const name = readdirSync(episodes).find((file) => read(file).provenance.behaviour_policy_id === POLICY) as string;
    const hash = name.replace(".json", "");
    const { player, decisions } = read(name);
    // What the writer held of the seat: the sample is chosen from it without reading the Episode.
    const seats = [{ hash, player, decisions: decisions.map((d) => ({ request_seq: d.identity.request_seq, source_policy_id: d.source_policy_id })) }];
    const asked: PolicyQueryInput[] = [];
    const input = (spool?: string): RescoreInput => ({
      attempt: 1,
      dir: first.out,
      engine,
      pool,
      bound_ppm: 1,
      played: (decisions) => new Map(decisions.map(({ key, query }) => [key, query.candidates.map(() => 0)])),
      policy_id: POLICY,
      sheet: { setup: setup.setup, formats: [ACTIVE_FORMAT, ACTIVE_OPEN_FORMAT] },
      written: { games: [{ plan_index: 1, stored: [{ hash, behaviour_policy_id: POLICY }], seats }], audit: { checked: 0, mismatched: [] } },
      seeds: new Map([[1, "seed"]]),
      worker: () => ({
        start: () => Promise.resolve(),
        close: () => Promise.resolve(),
        ask: () => Promise.reject(new Error("one forward answers both")),
        evaluate: (_battle, query) => {
          asked.push(query as unknown as PolicyQueryInput);
          return Promise.resolve({ identity: query.identity, prior_ppm: query.candidates.map(() => 0), value_ppm: 0, choice: "x" }) as never;
        },
      }),
      ...(spool === undefined ? {} : { spool }),
    });
    expect((await rescoreAttempt(input())).sampled).toBe(asked.length);
    const sent = new Set([...first.client.blocks.values()].map((block) => jcs(block as unknown as Json)));
    expect(asked.length).toBeGreaterThan(0);
    for (const query of asked) expect(sent.has(jcs(query.opponent_sheet as unknown as Json))).toBe(true);
    const spool = mkdtempSync(join(dir, "spool-"));
    const bare = { known_synthetic: pool.known_synthetic, behaviour_policy_id: POLICY, formats: [ACTIVE_FORMAT, ACTIVE_OPEN_FORMAT] };
    await spoolExamples({ episode: read(name), observations: undefined }, hash, bare, {}, join(spool, `${hash}.jsonl`));
    await expect(rescoreAttempt(input(spool))).rejects.toThrow("block a sampled decision was played with is missing");
  }, 600_000);

  // The sampled audit reads the games at multiples of 2; the tampered game is 3, which it never compares: these cases leave its floor out.
  const sampled = { mode: "sampled" as const, stride: 2, floor: () => 0 };

  it("holds every recomputed block to the played one in a game the sampled audit does not read", async () => {
    const clean = await play("sampled", undefined, sampled);
    expect(clean.ran.summary.attempts).toHaveLength(1);
    expect(readFileSync(join(clean.out, "stream.jsonl"), "utf8")).toBe(readFileSync(join(first.out, "stream.jsonl"), "utf8"));
    // The same game's tensor digest is not read there: this is what the block's own hash is for.
    expect((await play("sampled-digest", "digest", sampled)).ran.summary.native.native_games).toBe(3);
  }, 1_200_000);

  it("audits the games its floor adds over the blocks they were played with, open and closed", async () => {
    // So few decisions fall under the floor, so every game the sample left out is audited as well.
    const whole = await play("floor", undefined, { mode: "sampled", stride: 2 });
    expect(whole.ran.summary.attempts).toHaveLength(1);
    expect(whole.ran.summary.native.native_games).toBe(3);
    const { audit_floor: floor, tensor_audit: audited } = whole.ran.summary;
    expect(audited).toMatchObject({ checked: floor?.eligible, mismatched: 0 });
    expect(floor?.sampled).toBeLessThan(floor?.required as number);
    // The floor builds the added seats' blocks once more: that is time, not further blocks.
    expect(whole.ran.summary.sheet_blocks).toEqual({ decisions: floor?.eligible, recomputed: floor?.eligible, ms: expect.any(Number) });
    expect(Number.isInteger(whole.ran.summary.sheet_blocks?.ms)).toBe(true);
    // And there the wrong digest in game 3 is found.
    const { summary } = (await play("floor-digest", "digest", { mode: "sampled", stride: 2 })).ran;
    expect(summary.attempts[0]).toMatchObject({ canary_failed: true });
    expect(summary.audit_failures).toEqual([{ attempt: 1, comparison: "tensor_digest", plan_index: 3, player: expect.any(String), request_seqs: [expect.any(Number)] }]);
  }, 1_200_000);

  it.each([["one decision's digest covers another block, full audit", "digest", undefined], ["one block is not the played one, sampled audit", "sheet", sampled], ["one decision names no block, sampled audit", "no-hash", sampled]] as const)(
    "negative control: %s: the attempt is void and no native game is committed",
    async (_name, tamper, mode) => {
      const { ran } = await play(`tampered-${tamper}`, tamper, mode);
      expect(ran.summary.attempts[0]).toMatchObject({ canary_failed: true });
      expect(ran.summary.native.native_games).toBe(0);
      const comparison = tamper === "digest" ? "tensor_digest" : "sheet_block_hash";
      expect(ran.summary.audit_failures).toEqual([{ attempt: 1, comparison, plan_index: 3, player: expect.any(String), request_seqs: [expect.any(Number)] }]);
    },
    1_200_000,
  );
});
