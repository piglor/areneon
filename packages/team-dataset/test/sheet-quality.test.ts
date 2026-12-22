// The sheet-source measure (evaluation-only): one field worked by hand, seeded games on a dev split through the production block builder, and the output.
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { ACTIVE_FORMAT, checkScenario, goldenTeamVocabulary, loadMechanicsConfig, resolveFormat } from "@areneon/showdown-bridge";
import { afterAll, describe, expect, it } from "vitest";
import { readerSha256 } from "../../public-state/src/index.ts";
import { createBeliefFeatures } from "../src/belief-features.ts";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { DATASETS_DIR } from "../src/fixtures.ts";
import { datasetPoolDetail } from "../src/loop-pool.ts";
import { type OracleGame, qualityContext, seededGames } from "../src/prediction-quality.ts";
import { devPool, judgeField, MAX_K, POINTS, type QualitySetup, scoreSheets, SHEET_FIELDS, sheetQuality, sheetQualityReport, SLOT_SETS, SOURCES, UNCUT } from "../src/sheet-quality.ts";
import { engine } from "./support.ts";

const vocabulary = goldenTeamVocabulary();
const context = { engine, vocabulary, reader_sha256: readerSha256(), manifest: resolveFormat(engine, ACTIVE_FORMAT).manifest };
const port = createBeliefFeatures({ ...context, k: UNCUT });
const setup: QualitySetup = { engine, sheet: { engine, vocabulary, port, scenario_id: checkScenario(engine, loadMechanicsConfig(ACTIVE_FORMAT)) }, rule: qualityContext(engine, vocabulary).v1 };
const dir = join(DATASETS_DIR(ACTIVE_FORMAT), "fixtures-v1");
const named = { format_id: ACTIVE_FORMAT, team_dataset: { path: dir, dataset_hash: verifiedDatasetHash(engine, dir, ACTIVE_FORMAT) }, generation: { excluded_abilities: [] } };
const pool = devPool(engine, named);
const games = await seededGames(engine, ACTIVE_FORMAT, pool, 0, 3);
const measure = (list: readonly OracleGame[], change: Partial<QualitySetup> = {}) => {
  const found = sheetQuality();
  for (const game of list) scoreSheets({ ...setup, ...change }, game, found);
  return found;
};

/** The cell of one field judged alone. */
function judged(entries: { id: string | null; ppm: number }[], truth: (string | null)[]) {
  const found = sheetQuality();
  const cell = { n: 0, hit_ppm: 0, values: 0, loss_n: 0, loss_micro: 0, covered: Array.from({ length: MAX_K }, () => 0), bins: Array.from({ length: 10 }, () => ({ n: 0, p_ppm: 0, true: 0 })) };
  judgeField(cell, entries, truth);
  found.cells.set("brought/preview/item/belief", cell);
  return sheetQualityReport(found);
}

describe("one field, worked by hand", () => {
  it("covers a true value from its place in the block's order on, and takes its loss from its own ppm", () => {
    const report = judged([{ id: "a", ppm: 500_000 }, { id: "b", ppm: 250_000 }, { id: null, ppm: 125_000 }], ["b"]);
    expect(report.rows).toEqual([
      // -ln(1/4) = 1.386294; the first entry is at 1/2 and wrong, so the expected calibration error is 1/2
      expect.objectContaining({ n: 1, top1_ppm: 0, log_loss_micro: 1_386_294, no_mass: 0, coverage_ppm: [0, ...Array.from({ length: 7 }, () => 1_000_000)], ece_ppm: 500_000 }),
    ]);
    expect(report.chosen_k.item).toEqual({ k: 2, reached: true });
    expect(report.chosen_k.nature).toEqual({ k: MAX_K, reached: false }); // nothing measured is nothing reached
  });

  it("counts a true value with no entry, holds the share of a set of moves, and splits a tie at the top", () => {
    const report = judged([{ id: "m1", ppm: 500_000 }, { id: "m2", ppm: 500_000 }, { id: "m3", ppm: 100_000 }], ["m1", "m3", "m4", "m5"]);
    expect(report.rows[0]).toMatchObject({ top1_ppm: 500_000, no_mass: 2, coverage_ppm: [250_000, 250_000, 500_000, 500_000, 500_000, 500_000, 500_000, 500_000] });
    // m1 at 1/2 (0.693147) and m3 at 1/10 (2.302585)
    expect(report.rows[0]?.log_loss_micro).toBe(1_497_866);
    expect(report.chosen_k.item).toEqual({ k: MAX_K, reached: false });
  });

  it("scores an unknown field as a miss with nothing to calibrate", () => {
    expect(judged([], ["a"]).rows[0]).toMatchObject({ top1_ppm: 0, log_loss_micro: null, no_mass: 1, ece_ppm: 0 });
  });
});

describe("the dev split", () => {
  it("is what the pool holds, and nothing of another split of the same dataset", () => {
    const { records, pool: whole } = datasetPoolDetail(engine, named);
    expect(pool.teams.length).toBe([...records.values()].filter((record) => record.origin.split === "dev").length);
    expect(pool.hashes.every((hash) => records.get(hash)?.origin.split === "dev")).toBe(true);
    expect(pool.hashes.map((hash) => whole.hashes.indexOf(hash)).every((at, i) => JSON.stringify(whole.teams[at]) === JSON.stringify(pool.teams[i]))).toBe(true);
  });
});

describe("seeded closed games through the production block builder", () => {
  const found = measure(games);
  const report = sheetQualityReport(found);
  const row = (slots: string, point: string, field: string, source: string) => report.rows.find((r) => r.slots === slots && r.point === point && r.field === field && r.source === source);

  it("judges the four points of both seats, on the brought four and on all six", () => {
    expect(report.games).toBe(3);
    expect(report.points.preview).toBe(6);
    expect(report.points["turn-1"]).toBe(6);
    expect(report.refusals).toEqual({});
    expect(report.no_truth).toBe(0);
    for (const point of POINTS) {
      expect(row("brought", point, "item", "belief")?.n).toBe(4 * report.points[point]);
      expect(row("all", point, "item", "belief")?.n).toBe(6 * report.points[point]);
    }
  });

  it("has the belief equal to the prior at Team Preview and better informed later; the shown facts alone are never wrong", () => {
    for (const field of SHEET_FIELDS) expect(row("brought", "preview", field, "belief")).toEqual({ ...row("brought", "preview", field, "prior"), source: "belief" });
    expect(row("brought", "turn-5", "moves", "belief")?.coverage_ppm[3]).toBeGreaterThan(row("brought", "turn-5", "moves", "prior")?.coverage_ppm[3] as number);
    for (const shown of report.rows.filter((r) => r.source === "revealed-only")) expect(shown.log_loss_micro ?? 0).toBe(0);
    for (const rule of report.rows.filter((r) => r.source === "rule")) expect(rule).toMatchObject({ log_loss_micro: null, no_mass: null, ece_ppm: null, bins: null });
    for (const { coverage_ppm } of report.rows) expect([...coverage_ppm].sort((a, b) => a - b)).toEqual(coverage_ppm);
  });

  it("the coverage at k is that of the block a run with that k is given", () => {
    const cut = measure(games, { sheet: { ...setup.sheet, port: createBeliefFeatures({ ...context, k: { item: 2, ability: 2, nature: 2, moves: 2 } }) } });
    const cutRow = sheetQualityReport(cut).rows.find((r) => r.slots === "brought" && r.point === "turn-3" && r.field === "item" && r.source === "belief");
    const whole = row("brought", "turn-3", "item", "belief");
    expect(cutRow?.coverage_ppm.slice(0, 2)).toEqual(whole?.coverage_ppm.slice(0, 2));
    expect(cutRow?.coverage_ppm.at(-1)).toBe(whole?.coverage_ppm[1]);
  });

  it("is deterministic, and reads the real team (negative control: other items)", () => {
    expect(sheetQualityReport(measure(games))).toEqual(report);
    const bare = (team: OracleGame["teams"]["p1"]) => team.map((set) => ({ ...set, item: "" }));
    const changed = sheetQualityReport(measure(games.map((game) => ({ ...game, teams: { p1: bare(game.teams.p1), p2: bare(game.teams.p2) } }))));
    expect(changed.rows.find((r) => r.point === "preview" && r.field === "item" && r.source === "belief")).not.toEqual(row("brought", "preview", "item", "belief"));
  });

  it("holds counts and integers only: nothing of a team is in the output", () => {
    const text = JSON.stringify(report).toLowerCase();
    for (const game of games) for (const set of [...game.teams.p1, ...game.teams.p2]) for (const word of [set.species, set.item, ...set.moves]) if (word.length > 4) expect(text).not.toContain(word.toLowerCase());
    const leaves: unknown[] = [];
    const walk = (value: unknown): void => (value !== null && typeof value === "object" ? Object.values(value).forEach(walk) : void leaves.push(value));
    walk(report);
    const words: readonly unknown[] = [...SLOT_SETS, ...POINTS, ...SHEET_FIELDS, ...SOURCES, null, true, false];
    expect(leaves.every((leaf) => Number.isInteger(leaf) || words.includes(leaf))).toBe(true);
  });

  it("counts what it cannot judge: a refused belief, a preview that is not the team's, a Pokemon the rule places nowhere", () => {
    const game = games[0] as OracleGame;
    const at = game.channels.p1.findIndex((line) => line.startsWith("|request|"));
    const after = { ...game, channels: { ...game.channels, p1: [...game.channels.p1.slice(0, at + 1), "|zzunknownline|x", ...game.channels.p1.slice(at + 1)] } };
    expect(measure([after]).refusals.reader_flagged).toBeGreaterThan(0);
    const swapped = { ...game, teams: { p1: game.teams.p1, p2: game.teams.p2.map((set) => ({ ...set, species: "Pikachu", name: "" })) } };
    expect(measure([swapped]).no_truth).toBeGreaterThan(0);
    expect(measure([game], { rule: { ...setup.rule, vocabulary: { ...vocabulary, roster: [] } } }).rule_failures).toBeGreaterThan(0);
  });
});

describe("the command", () => {
  const scratch = mkdtempSync(join(tmpdir(), "areneon-sheet-quality-"));
  afterAll(() => rmSync(scratch, { recursive: true, force: true }));
  const script = fileURLToPath(new URL("../scripts/sheet-quality.ts", import.meta.url));

  it("measures the belief the run configs name, and names the split, the identities and the time a block takes", () => {
    const out = join(scratch, "report.json");
    const ran = spawnSync(process.execPath, [script, "--committed", "--games", "1", "--out", out], { encoding: "utf8" });
    expect(ran.stderr).toBe("");
    const result = JSON.parse(readFileSync(out, "utf8")) as Record<string, Record<string, unknown>>;
    expect(result.set).toMatchObject({ split: "dev", count: 1, teams: pool.teams.length });
    expect(result.identity).toMatchObject({ features_hash_today: createBeliefFeatures(context).features_hash, belief_config_hash: port.belief_config_hash });
    expect(result.points).toMatchObject({ preview: 2 });
    expect((result.machine as { block_us: { preview: { n: number } } }).block_us.preview.n).toBe(2);
  }, 120_000);

  it("refuses a call that names no dataset, two, or a file without its hash", () => {
    for (const args of [[], ["--committed", "--dataset-tarball", "x", "--dataset-sha256", "y"], ["--dataset-tarball", "x"]]) expect(spawnSync(process.execPath, [script, ...args], { encoding: "utf8" }).stderr).toContain("name the dataset once");
    expect(spawnSync(process.execPath, [script, "--committed", "--games", "0"], { encoding: "utf8" }).stderr).toContain("--games needs an integer");
  }, 120_000);
});
