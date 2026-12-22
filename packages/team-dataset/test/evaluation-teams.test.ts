// The evaluation teams command on small sets: the uniform config with its recorded pilot, and the committed fixture dataset in the training
// dataset's place. The file itself is generated and checked at full size by the `evaluation-teams` workflow.
import { cpSync, existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { importPaste, type PokemonSet, recordHash } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { runCli } from "../src/command.ts";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { EVALUATION_TEAMS_FILE, evaluationDatasetHashes, EvaluationTeamsError, type EvaluationTeamsConfig, type EvaluationTeamsInput, makeEvaluationTeams, nearCopies, readEvaluationTeams } from "../src/evaluation-teams.ts";
import { DATASETS_DIR } from "../src/fixtures.ts";
import { config as generatorConfig, engine, FORMAT } from "./support.ts";

const SOURCE = join(DATASETS_DIR(FORMAT), "fixtures-v1");
const scratch = mkdtempSync(join(tmpdir(), "evaluation-teams-"));
afterAll(() => rmSync(scratch, { recursive: true, force: true }));
const committed = JSON.parse(readFileSync(EVALUATION_TEAMS_FILE, "utf8")) as EvaluationTeamsConfig;
const trainingHash = verifiedDatasetHash(engine, SOURCE, FORMAT);

const small = (hashes: readonly string[], change: Partial<EvaluationTeamsConfig> = {}): EvaluationTeamsConfig =>
  readEvaluationTeams({
    ...committed,
    format_id: FORMAT,
    generator_config: `config/teams/${FORMAT}/generator.json`,
    generator_config_hash: recordHash(generatorConfig),
    training: { dataset_id: "fixtures-v1", dataset_hash: trainingHash },
    usable_teams_min: 1,
    sizes: { dev: 1, validation: 1, training: 1 },
    sets: hashes.map((dataset_hash, i) => ({ dataset_id: `small-${i}`, generation_seed: `small-${i}/generation`, assignment_seed: `small-${i}/assignment`, dataset_hash })),
    ...change,
  });
type Generate = NonNullable<EvaluationTeamsInput["generate"]>;
const argOf = (argv: readonly string[], flag: string): string => argv[argv.indexOf(flag) + 1] as string;
const kept = join(scratch, "kept");
/** A copy of a kept set in the asked directory, as if it had been generated there. */
const copyOf = (id: string): Generate => (argv) => (cpSync(join(kept, id), argOf(argv, "--out"), { recursive: true }), 0);
/** The real generator with the recorded pilot, once per set (tens of seconds); after that its files are copied. */
const withPilot: Generate = (argv, io) => {
  const id = argOf(argv, "--dataset-id");
  if (existsSync(join(kept, id))) return copyOf(id)(argv, io);
  const code = runCli([...argv, "--pilot", join(SOURCE, "pilot.json")], io);
  cpSync(argOf(argv, "--out"), join(kept, id), { recursive: true });
  return code;
};
let runs = 0;
const make = (config: EvaluationTeamsConfig, change: Partial<EvaluationTeamsInput> = {}) => makeEvaluationTeams({ engine, config, training: SOURCE, out: join(scratch, String(runs++)), repeat: false, log: () => {}, generate: withPilot, ...change });
/** The hash a refused run found. */
const foundHash = (config: EvaluationTeamsConfig): string => {
  try {
    make(config);
  } catch (error) {
    const found = /the dataset hash is ([0-9a-f]{64}), not the recorded/.exec((error as Error).message);
    if (found !== null) return found[1] as string;
    throw error;
  }
  throw new Error("the run was not refused");
};

describe("the committed file", () => {
  it("reads, and names two sets of at least 1,070 usable teams with a recorded hash each", () => {
    const file = readEvaluationTeams(committed);
    expect(file.sets).toHaveLength(2);
    expect(file.usable_teams_min).toBe(1070);
    expect(evaluationDatasetHashes()).toEqual(new Set(file.sets.map((set) => set.dataset_hash)));
    expect(recordHash(JSON.parse(readFileSync(join(import.meta.dirname, "../../..", file.generator_config), "utf8")))).toBe(file.generator_config_hash);
  });

  const [first, second] = committed.sets as [EvaluationTeamsConfig["sets"][number], EvaluationTeamsConfig["sets"][number]];
  it.each([
    ["a set without a hash", { ...committed, sets: [{ ...first, dataset_hash: null }, second] }, "dataset_hash"],
    ["a set whose hash is empty", { ...committed, sets: [{ ...first, dataset_hash: "" }, second] }, "dataset_hash"],
    ["a set that leaves the hash out", { ...committed, sets: [{ dataset_id: first.dataset_id, generation_seed: first.generation_seed, assignment_seed: first.assignment_seed }] }, "exactly the fields"],
    ["two sets with one seed", { ...committed, sets: [first, { ...second, generation_seed: first.generation_seed }] }, "same generation_seed"],
    ["no set", { ...committed, sets: [] }, "sets is not a list"],
    ["a size of 0", { ...committed, sizes: { ...committed.sizes, dev: 0 } }, "sizes.dev"],
    ["another field", { ...committed, note: "x" }, "exactly the fields"],
    ["another version", { ...committed, schema_version: 2 }, "schema_version"],
    ["a list", [], "not an object"],
  ])("refuses %s", (_name, value, message) => {
    expect(() => readEvaluationTeams(value)).toThrow(message);
  });
});

describe("makeEvaluationTeams", () => {
  const zero = "0".repeat(64);
  let one = "";
  let two = "";
  beforeAll(() => {
    one = foundHash(small([zero]));
    two = foundHash(small([one, zero]));
  }, 600_000);

  it("makes both sets, twice each, with the recorded hashes and no shared team", () => {
    const out = join(scratch, "both");
    const report = make(small([one, two]), { out, repeat: true });
    expect(report.map((set) => set.dataset_hash)).toEqual([one, two]);
    for (const set of report) {
      expect(set).toMatchObject({ repeated: true, repeats: 0 });
      expect(set.usable).toBeGreaterThan(0);
      expect(set.usable).toBeLessThanOrEqual(set.teams.validation);
    }
    const hashes = (dir: string): string[] => ["dev", "validation", "training"].flatMap((split) => readFileSync(join(dir, `records.${split}.jsonl`), "utf8").trim().split("\n").map((line) => (JSON.parse(line) as { canonical_team_hash: string }).canonical_team_hash));
    const [a, b] = [hashes(join(out, "small-0")), hashes(join(out, "small-1"))];
    expect(a.filter((hash) => b.includes(hash))).toEqual([]);
    // The second set's own references hold the first set, so its reader refuses a repeat by itself.
    const references = readFileSync(join(out, "small-1", "reference-hashes.txt"), "utf8");
    expect(a.every((hash) => references.includes(hash))).toBe(true);
    // The report has no team in it.
    expect(JSON.stringify(report)).not.toContain("Ability");
  });

  it("refuses a hash that is not the recorded one and names what it found", () => {
    expect(() => make(small([zero]))).toThrow(`small-0: the dataset hash is ${one}, not the recorded ${zero}`);
  });

  it("refuses too few usable teams, another training dataset, another generator config, a used directory and a failed generator", () => {
    expect(() => make(small([one], { usable_teams_min: 5000 }))).toThrow("5000 are needed");
    expect(() => make(small([one], { training: { dataset_id: "fixtures-v1", dataset_hash: zero } }))).toThrow("the training dataset is not the one");
    expect(() => make(small([one], { generator_config_hash: zero }))).toThrow("the generator config is not the one");
    const out = join(scratch, "used");
    make(small([one]), { out });
    expect(() => make(small([one]), { out })).toThrow("already exists");
    expect(() => make(small([one]), { generate: () => 1 })).toThrow(EvaluationTeamsError);
  });

  it("refuses a second generation that comes out differently", () => {
    let call = 0;
    // The second call leaves the other set's files: what a generator that is not deterministic would look like.
    const drifting: Generate = (argv, io) => copyOf(++call === 1 ? "small-0" : "small-1")(argv, io);
    expect(() => make(small([one]), { repeat: true, generate: drifting })).toThrow("a second generation gave another dataset hash");
  });

  it("refuses a team of the training dataset even when the generator let it through", () => {
    // The training dataset is the first set itself, and the generator gives that very set.
    const config = small([one], { training: { dataset_id: "small-0", dataset_hash: one } });
    expect(() => make(config, { training: join(kept, "small-0") })).toThrow(/^small-0: \d+ teams are also in the training dataset or an earlier set$/);
  });
});

describe("nearCopies", () => {
  const team = importPaste(engine, (JSON.parse(readFileSync(join(SOURCE, "teams-dev.jsonl"), "utf8").split("\n")[0] as string) as { paste: string }).paste);
  const changed = (count: number, change: Partial<PokemonSet>): PokemonSet[] => team.map((set, i) => (i < count ? { ...structuredClone(set), ...change } : structuredClone(set)));

  it("counts a team that differs in one Pokemon, and one that differs in spreads only, in any order", () => {
    expect(nearCopies([changed(1, { item: "none" }).reverse()], [team])).toEqual({ one_pokemon_differs: 1, only_spreads_differ: 0 });
    expect(nearCopies([changed(6, { nature: "none" }).reverse()], [team])).toEqual({ one_pokemon_differs: 0, only_spreads_differ: 1 });
    expect(nearCopies([changed(1, { nature: "none" })], [team])).toEqual({ one_pokemon_differs: 1, only_spreads_differ: 1 });
    expect(nearCopies([changed(2, { item: "none" })], [team])).toEqual({ one_pokemon_differs: 0, only_spreads_differ: 0 });
  });
});
