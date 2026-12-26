// The belief as the sheet source of a mixed-regime run (ADR-027 sections 2, 3 and 5, slice 6): the closed games carry the belief's
// block, the open games the engine-sent sheet with brought_ppm from the belief given the sheet as hard evidence (ADR-025 erratum E1),
// at play time and in the loader's recompute, byte for byte; and the cost-gate measurement script runs on a tiny input.
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  actorRule,
  createSheetBuilder,
  engineSheetHashOf,
  jcs,
  type Json,
  type PolicyClient,
  type PolicyQueryInput,
  randomLegalActor,
  readOpponentSheet,
  readPolicyQuery,
  readTrainingExample,
  readTrainingRunConfig,
  resolveFormat,
  type SheetSetup,
  sheetForChannel,
  sheetFromChannel,
  sheetSetup,
  teamHash,
  type TrainingRunConfig,
  trainingTeamPool,
} from "@areneon/showdown-bridge";
import { beforeAll, describe, expect, it } from "vitest";
import { interpretChannel, readerSha256 } from "../../public-state/src/index.ts";
import type { PokemonSet } from "../../showdown-bridge/src/engine.ts";
import { GOLDEN_FORMAT, goldenTeamVocabulary } from "../../showdown-bridge/src/golden.ts";
import { loadMechanicsConfig } from "../../showdown-bridge/src/mechanics-config.ts";
import { checkScenario } from "../../showdown-bridge/src/mechanics-scenario.ts";
import { type GenerationResult, playGeneration, writeGeneration } from "../../showdown-bridge/src/league-generation.ts";
import { loadOpenSheetCorpus, OPEN_SHEET_FORMAT } from "../../showdown-bridge/src/open-sheet-corpus.ts";
import { playRandomBattle, type RandomBattleFile } from "../../showdown-bridge/src/random-corpus.ts";
import { SAMPLES_DIR } from "../../showdown-bridge/src/samples.ts";
import { createBeliefFeatures } from "../src/belief-features.ts";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { DATASETS_DIR } from "../src/fixtures.ts";
import { datasetTeamPool } from "../src/loop-pool.ts";
import { playSweepBattle } from "../src/reducer-sweep.ts";
import { measureSheetCost, runSheetCost, SHEET_COST_CAPS } from "../scripts/sheet-cost.ts";
import { engine, FORMAT } from "./support.ts";
import { activeFormatSample } from "@areneon/showdown-bridge";

const POLICY = `policy:${"d".repeat(64)}`;
const tiny = activeFormatSample(JSON.parse(readFileSync(join(SAMPLES_DIR, "v1/training-run-config/valid/tiny.json"), "utf8"))) as { model: { encoder: { options?: unknown } }; sheet_regimes?: unknown };
const manifest = resolveFormat(engine, GOLDEN_FORMAT).manifest;
const newPort = () => createBeliefFeatures({ engine, vocabulary: goldenTeamVocabulary(), reader_sha256: readerSha256(), manifest });
const factory = (context: Parameters<typeof createBeliefFeatures>[0]) => createBeliefFeatures(context);
const scenario_id = checkScenario(engine, loadMechanicsConfig(GOLDEN_FORMAT));

// The teams the committed generator-matched prior is derived for: the verified generator dataset the loop's own pool function reads.
const DATASET = join(DATASETS_DIR(FORMAT), "fixtures-v1");

function mixedConfig(hash: string): TrainingRunConfig {
  const raw = structuredClone(tiny) as typeof tiny & { generation: Record<string, unknown>; team_dataset?: unknown };
  raw.generation.excluded_abilities = ["Illusion"];
  raw.team_dataset = { path: DATASET, dataset_hash: verifiedDatasetHash(engine, DATASET, FORMAT) };
  raw.sheet_regimes = { open_format: OPEN_SHEET_FORMAT, closed_share_ppm: 500_000, open_only_generations: 1, closed_sheet_source: "belief" };
  raw.model.encoder.options = { opponent_sheet: { feature_set: "opponent-sheet/1", feature_set_hash: hash } };
  return readTrainingRunConfig(raw);
}

/** The lines of a player's channel up to each of its requests (the first, then every `every`-th). */
function prefixes(battle: { channels: Record<"p1" | "p2", { lines: string[] } | string[]> }, player: "p1" | "p2", every: number): string[][] {
  const channel = battle.channels[player];
  const lines = Array.isArray(channel) ? channel : channel.lines;
  const found: string[][] = [];
  let k = 0;
  lines.forEach((line, i) => {
    if (!line.startsWith("|request|") || line.startsWith("|request|null")) return;
    if (k++ % every === 0) found.push(lines.slice(0, i + 1));
  });
  return found;
}

describe("the open-regime block over open games between generator-drawn teams", () => {
  const port = newPort();
  const setup: SheetSetup = { engine, vocabulary: goldenTeamVocabulary(), port, scenario_id };
  const open = loadOpenSheetCorpus().slice(0, 3);

  it("is the engine sheet field for field, with brought_ppm from the belief (never refused), a source naming the belief, and a valid block", async () => {
    const pool = datasetTeamPool(engine, mixedConfig(port.features_hash));
    let checked = 0;
    let swapped = 0;
    // The games where a team holds a Greninja-Bond (announced as Greninja, listed as Greninja-Bond on the sheet): checked like the rest.
    const hidden: number[] = [];
    for (let index = 0; index < 16; index++) {
      const battle = await playSweepBattle(engine, OPEN_SHEET_FORMAT, pool, { run_key: "sheet-belief", mix: "random-legal", index, max_turns: 60 });
      expect(battle.failure).toBeUndefined();
      if ((["p1", "p2"] as const).some((seat) => (battle.teams[seat] as unknown as PokemonSet[]).some((set) => set.species === "Greninja-Bond"))) hidden.push(index);
      for (const player of ["p1", "p2"] as const) {
        const team = battle.teams[player] as unknown as PokemonSet[];
        for (const lines of prefixes(battle, player, 4)) {
          const where = `game ${index} ${player} line ${lines.length}`;
          const block = sheetForChannel(createSheetBuilder(setup, "open"), { player, lines, team });
          expect(block.source, where).toEqual({ kind: "engine-sheet", hash: engineSheetHashOf(port.features_hash) });
          expect(readOpponentSheet(JSON.parse(JSON.stringify(block)))).toEqual(block);
          const sheet = sheetFromChannel({ schema_version: 1, data_class: "synthetic", player, lines } as never, { team_sheets: "open" });
          block.slots.forEach((slot, i) => expect({ ...slot, brought_ppm: 0, brought_source: "unknown" }, where).toEqual(sheet.slots[i]));
          // The belief explains the sheet: every share is stated (predicted), P(brought) sums to the number brought (four), each slot rounded alone.
          // A Skill Swap hands the Pokemon another ability with no `[from]` on the line that shows it (the reader keeps it as the Pokemon's own):
          // a revealed ability that differs from the sheet is an in-battle change, so the belief explains these requests too.
          if (lines.some((line) => /^\|-activate\|[^|]*\|(move: )?Skill Swap\|/.test(line))) swapped++;
          expect(block.slots.every((s) => s.brought_source === "predicted"), where).toBe(true);
          expect(Math.abs(block.slots.reduce((sum, s) => sum + s.brought_ppm, 0) - 4_000_000), where).toBeLessThanOrEqual(6);
          expect(block.slots.some((s) => s.brought_ppm > 0), where).toBe(true);
          checked++;
        }
      }
    }
    expect(checked).toBeGreaterThan(100);
    expect(swapped).toBeGreaterThan(0);
    expect(hidden).toEqual([4]);
  }, 600_000);

  it("a closed-regime builder refuses an open channel, and an open-regime builder a closed one", () => {
    const [battle] = open as [RandomBattleFile];
    const [lines] = prefixes(battle, "p1", 4) as [string[]];
    const team = battle.teams.p1 as unknown as PokemonSet[];
    expect(() => sheetForChannel(createSheetBuilder(setup), { player: "p1", lines, team })).toThrow(/closed-format/);
    const stripped = lines.filter((l) => !l.startsWith("|showteam|"));
    expect(() => sheetForChannel(createSheetBuilder(setup, "open"), { player: "p1", lines: stripped, team })).toThrow(/no opponent team sheet/);
    expect(interpretChannel("p1", lines).flags).toEqual([]);
  }, 300_000);

  it("is invariant to the opponent's Stat Points, and reads the sheet (negative control: the nature)", async () => {
    const spec = open[0] as RandomBattleFile;
    const changed = structuredClone(spec.teams);
    for (const set of changed.p2) {
      const evs = { ...(set.evs ?? {}) } as Record<string, number>;
      [evs.atk, evs.def] = [evs.def ?? 0, evs.atk ?? 0];
      set.evs = evs as never;
    }
    const natured = structuredClone(spec.teams);
    for (const set of natured.p2) set.nature = set.nature === "Timid" ? "Jolly" : "Timid";
    const first = async (teams: RandomBattleFile["teams"]): Promise<string> => {
      const record = await playRandomBattle(engine, { ...spec, teams }, randomLegalActor, OPEN_SHEET_FORMAT);
      const lines = record.channels.p1;
      const upto = lines.findIndex((l) => l.startsWith("|request|")) + 1;
      return JSON.stringify(sheetForChannel(createSheetBuilder(setup, "open"), { player: "p1", lines: lines.slice(0, upto), team: teams.p1 as unknown as PokemonSet[] }));
    };
    const base = await first(spec.teams);
    expect(await first(changed)).toBe(base);
    expect(await first(natured)).not.toBe(base);
    // the block is the training example's opponent_sheet field: the reader of an example takes it as it is
    expect(readOpponentSheet(JSON.parse(await first(changed)))).toEqual(readOpponentSheet(JSON.parse(base)));
  }, 600_000);
});

describe("the open-regime block over teams the generator never draws", () => {
  const port = newPort();
  const setup: SheetSetup = { engine, vocabulary: goldenTeamVocabulary(), port, scenario_id };

  /** Every request of both seats (the first, then every `every`-th) is explained: no refusal, every share stated, four brought. Returns the number of requests checked. */
  const explained = (battle: { channels: Record<"p1" | "p2", { lines: string[] } | string[]>; teams: Record<"p1" | "p2", unknown> }, label: string, every: number): number => {
    let checked = 0;
    for (const player of ["p1", "p2"] as const) {
      const team = battle.teams[player] as unknown as PokemonSet[];
      for (const lines of prefixes(battle, player, every)) {
        const where = `${label} ${player} line ${lines.length}`;
        const block = sheetForChannel(createSheetBuilder(setup, "open"), { player, lines, team });
        expect(block.source.kind, where).toBe("engine-sheet");
        expect(block.slots.every((s) => s.brought_source === "predicted"), where).toBe(true);
        expect(Math.abs(block.slots.reduce((sum, s) => sum + s.brought_ppm, 0) - 4_000_000), where).toBeLessThanOrEqual(6);
        expect(block.slots.some((s) => s.brought_ppm > 0), where).toBe(true);
        checked++;
      }
    }
    return checked;
  };

  it("the interim pool's teams (golden, paste fixtures, random corpus) are explained at every request of every open game: refused is zero", async () => {
    const pool = trainingTeamPool(engine, ["Illusion"]);
    let checked = 0;
    for (let index = 0; index < 12; index++) {
      const battle = await playSweepBattle(engine, OPEN_SHEET_FORMAT, pool, { run_key: "sheet-interim", mix: "random-legal", index, max_turns: 60 });
      expect(battle.failure).toBeUndefined();
      checked += explained(battle, `interim game ${index}`, 4);
    }
    expect(checked).toBeGreaterThan(100);
  }, 900_000);

  it("the committed open-sheet corpus (random-corpus teams, stones on other species) is explained at every request: refused is zero", () => {
    let checked = 0;
    for (const battle of loadOpenSheetCorpus().filter((b) => !b.channels.p1.lines.some((l) => /Illusion/.test(l)))) checked += explained(battle, battle.id, 2);
    expect(checked).toBeGreaterThan(40);
  }, 900_000);

  it("negative control: a sheet that holds an item the format does not have is still refused, every share unknown", () => {
    const [battle] = loadOpenSheetCorpus() as [RandomBattleFile];
    const [lines] = prefixes(battle, "p1", 4) as [string[]];
    const team = battle.teams.p1 as unknown as PokemonSet[];
    const honest = sheetForChannel(createSheetBuilder(setup, "open"), { player: "p1", lines, team });
    expect(honest.slots.every((s) => s.brought_source === "predicted")).toBe(true);
    const wrong = lines.map((line) => (line.startsWith("|showteam|p2|") ? line.replace(/^(\|showteam\|p2\|[^|]*\|[^|]*\|)[^|]*/, "$1Nonesuch") : line));
    expect(wrong).not.toEqual(lines);
    const refused = sheetForChannel(createSheetBuilder(setup, "open"), { player: "p1", lines: wrong, team });
    expect(refused.slots.every((s) => s.brought_source === "unknown" && s.brought_ppm === 0)).toBe(true);
  }, 300_000);
});

/** A worker stand-in: the shared actor rule over the query's own candidates, stating the run's sheet source. */
function standIn(source: { feature_set: string; feature_set_hash: string }): PolicyClient & { queries: PolicyQueryInput[] } {
  const queries: PolicyQueryInput[] = [];
  return {
    queries,
    sheetSource: source,
    ask(_battle, query) {
      readPolicyQuery({ ...query, query_id: queries.length + 1 });
      queries.push(query);
      const open = query.candidates.filter((c) => !c.pending).map((c) => c.choice);
      const pending = query.candidates.filter((c) => c.pending).map((c) => c.choice);
      return Promise.resolve({ schema_version: 1, identity: query.identity, choice: actorRule({ choices: open, pending }), source_policy_id: query.policy_id, elapsed_ms: 0, deadline_outcome: "in_budget" });
    },
  };
}

describe("a tiny mixed-regime generation with the belief as the closed source", () => {
  let config: TrainingRunConfig;
  let setup: NonNullable<ReturnType<typeof sheetSetup>>;
  let pool: ReturnType<typeof datasetTeamPool>;
  let features_hash: string;
  const runs: { client: ReturnType<typeof standIn>; result: GenerationResult }[] = [];

  beforeAll(async () => {
    features_hash = newPort().features_hash;
    config = mixedConfig(features_hash);
    const found = sheetSetup(engine, config, factory);
    if (found === undefined) throw new Error("no sheet setup");
    setup = found;
    pool = datasetTeamPool(engine, config);
    // generation 2 is half closed (2 open and 4 closed games with the tiny config); the second play is the byte-identical rerun
    for (let run = 0; run < 2; run++) {
      const client = standIn(setup.statement);
      runs.push({ client, result: await playGeneration({ engine, config, generation: 2, policy_id: POLICY, client, pool, sheet: setup.setup }) });
    }
  }, 2_400_000);

  it("sends the engine-sheet block for an open game and the belief block for a closed one, each of the run's source", () => {
    const [{ client, result }] = runs as [(typeof runs)[number]];
    expect(result.run_record.regimes).toEqual({ open: 2, closed: 4 });
    expect(client.queries.length).toBeGreaterThan(0);
    const kinds = new Set<string>();
    for (const query of client.queries) {
      const block = query.opponent_sheet;
      expect(block).toBeDefined();
      kinds.add(block?.source.kind ?? "none");
      expect(block?.source.hash).toBe(block?.source.kind === "engine-sheet" ? engineSheetHashOf(features_hash) : features_hash);
    }
    expect([...kinds].sort()).toEqual(["belief", "engine-sheet"]);
  });

  it("writes the very blocks that were sent into the stream (play time and loader recompute agree, both regimes)", () => {
    const [{ client, result }] = runs as [(typeof runs)[number]];
    const examples = (result.stream as string).split("\n").filter((line) => line !== "").map((line) => readTrainingExample(JSON.parse(line)));
    expect(examples.length).toBeGreaterThan(0);
    const sent = new Set(client.queries.map((query) => jcs(query.opponent_sheet as unknown as Json)));
    for (const example of examples) expect(sent.has(jcs(example.opponent_sheet as unknown as Json))).toBe(true);
    expect(examples.some((example) => example.opponent_sheet?.source.kind === "engine-sheet")).toBe(true);
    // an open game's belief explains the sheet: every share is stated and some slot is brought with a positive share
    for (const example of examples) {
      if (example.opponent_sheet?.source.kind !== "engine-sheet") continue;
      expect(example.opponent_sheet.slots.every((slot) => slot.brought_source === "predicted")).toBe(true);
      expect(example.opponent_sheet.slots.some((slot) => slot.brought_ppm > 0)).toBe(true);
    }
    expect(examples.some((example) => example.opponent_sheet?.source.kind === "belief")).toBe(true);
  });

  it("is byte-identical on a rerun", () => {
    const [one, two] = runs as [(typeof runs)[number], (typeof runs)[number]];
    expect(two.result.stream).toBe(one.result.stream);
    expect(jcs({ plan: two.result.plan, run: two.result.run_record, set: two.result.set } as unknown as Json)).toBe(jcs({ plan: one.result.plan, run: one.result.run_record, set: one.result.set } as unknown as Json));
    expect(two.client.queries.map((q) => jcs(q.opponent_sheet as unknown as Json))).toEqual(one.client.queries.map((q) => jcs(q.opponent_sheet as unknown as Json)));
  });

  it("canary: no |showteam| line and no sheet-source field in any closed-regime channel or example; every open example has both", () => {
    const [{ result }] = runs as [(typeof runs)[number]];
    const closedFormat = config.format_id;
    const examples = (result.stream as string).split("\n").filter((line) => line !== "").map((line) => readTrainingExample(JSON.parse(line)));
    let closed = 0;
    let opened = 0;
    for (const example of examples) {
      const hasShowteam = example.observation.log.some((line) => line.startsWith("|showteam|"));
      const fields = (example.opponent_sheet?.slots ?? []).flatMap((s) => [s.item.source, s.ability.source, s.nature.source, s.moves.source]);
      if (example.opponent_sheet?.source.kind === "belief") {
        closed++;
        expect(hasShowteam).toBe(false);
        expect(fields).not.toContain("sheet");
      } else {
        opened++;
        expect(example.opponent_sheet?.source.kind).toBe("engine-sheet");
        expect(hasShowteam).toBe(true);
        expect(fields.every((f) => f === "sheet")).toBe(true);
      }
    }
    expect(closed).toBeGreaterThan(0);
    expect(opened).toBeGreaterThan(0);
    // the closed format's Episodes exist and none of their channels holds a sheet
    expect(result.episodes.some((e) => e.provenance.manifest.format_id === closedFormat)).toBe(true);
  });

  it("counts the blocks of every game that read one", () => {
    const [{ result }] = runs as [(typeof runs)[number]];
    const own = result.games.filter((game) => game.sheet !== undefined);
    expect(own.length).toBeGreaterThan(0);
    for (const game of own) {
      expect(game.sheet?.requests).toBeGreaterThan(0);
      expect(game.sheet?.refused).toBe(0);
    }
  });

  it("the cost-gate measurement runs on this tiny input and reports both regimes, the load phase and the verdict against the caps", async () => {
    const [{ result }] = runs as [(typeof runs)[number]];
    const own = result.episodes.filter((e) => e.provenance.behaviour_policy_id === POLICY);
    const report = await measureSheetCost({
      engine,
      config,
      policy_id: POLICY,
      episodes: own,
      known_synthetic: pool.known_synthetic,
      makeSetup: () => ({ ...setup.setup, port: newPort() }),
      repeats: 1,
    });
    expect(SHEET_COST_CAPS).toEqual({ p99_ms: 200, extra_load_pct: 25 });
    expect(report.requests.open.n).toBeGreaterThan(0);
    expect(report.requests.closed.n).toBeGreaterThan(0);
    expect(report.requests.all.n).toBe(report.requests.open.n + report.requests.closed.n);
    expect(report.refused).toBe(0);
    for (const p of [report.requests.open, report.requests.closed, report.requests.all]) expect(p.median_ms).toBeLessThanOrEqual(p.p99_ms);
    expect(report.load.without_ms).toBeGreaterThan(0);
    // the loader reads the saved blocks: building them again takes longer by far
    expect(report.load.saved.ms).toBeGreaterThan(0);
    expect(report.load.rebuilt.ms).toBeGreaterThan(report.load.saved.ms);
    expect(report.load.saved.rebuilt_episodes).toBe(0);
    expect(report.load.rebuilt.rebuilt_episodes).toBe(report.episodes);
    expect(report.load.examples).toBeGreaterThan(0);
    expect(report.caps).toEqual(SHEET_COST_CAPS);
    expect(report.within_caps).toEqual({ p99: report.requests.all.p99_ms <= 200, load_saved: report.load.saved.extra_pct <= 25, load_rebuilt: report.load.rebuilt.extra_pct <= 25 });
    expect(report.belief_features_hash).toBe(features_hash);
  }, 1_200_000);

  it("the cost-gate command reads a stored generation whose teams come from the run's own dataset", async () => {
    const [{ result }] = runs as [(typeof runs)[number]];
    const dir = mkdtempSync(join(tmpdir(), "sheet-cost-"));
    try {
      writeFileSync(join(dir, "run-config.json"), JSON.stringify(config));
      mkdirSync(join(dir, "generations"));
      writeGeneration(join(dir, "generations", "g000002"), result);
      // the control: a team of these games is not in the pool a run without a dataset plays
      const interim = trainingTeamPool(engine, config.generation.excluded_abilities).known_synthetic;
      expect(result.episodes.some((e) => !interim.has(teamHash(e.team.team)))).toBe(true);
      const printed: string[] = [];
      await runSheetCost(["--run-dir", dir, "--generation", "2", "--episodes", "4", "--repeats", "1"], (line) => void printed.push(line));
      expect(printed).toHaveLength(1);
      const report = JSON.parse(printed[0] as string) as { run_dir_generation: number; episodes: number; load: { examples: number } };
      expect(report.run_dir_generation).toBe(2);
      expect(report.episodes).toBeGreaterThan(0);
      expect(report.load.examples).toBeGreaterThan(0);
      await expect(runSheetCost(["--run-dir", dir])).rejects.toThrow("usage: sheet-cost.ts");
      await expect(runSheetCost(["--run-dir", dir, "--generation", "two"])).rejects.toThrow("--generation needs a non-negative integer");
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 1_200_000);
});
