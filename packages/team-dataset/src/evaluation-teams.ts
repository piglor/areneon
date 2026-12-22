// The evaluation teams of the sheet policy experiment: two generated datasets whose validation splits are two disjoint sets of teams, both free of
// every team of the training dataset. The evaluation pairs a whole validation split by a keyed shuffle and has no way to take a part of the pairs,
// so two disjoint sets of pairs are two datasets, the second with the first's teams as references.
//
// What is generated is stated in a reviewed file (`config/evaluation/sheet-policy-teams.json`): the generator config, the seeds, the sizes and
// each dataset's hash. Generation is seeded, so nobody has to pass the teams on: whoever needs them generates them and the hash is checked. The same
// hashes are what the training pools refuse (`evaluationDatasetHashes`). The report holds counts and hashes, never a team.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { type Engine, importPaste, type PokemonSet, recordHash, type TeamRecord } from "@areneon/showdown-bridge";
import { type CliIo, runCli } from "./command.ts";
import { recordsFile } from "./dataset-io.ts";
import { datasetHash, readDataset, teamsFile } from "./dataset-reader.ts";
import { loadFixtureInputs } from "./fixtures.ts";
import { datasetValidationPool } from "./progress-pool.ts";

const REPO_ROOT = fileURLToPath(new URL("../../..", import.meta.url));
export const EVALUATION_TEAMS_FILE = join(REPO_ROOT, "config/evaluation/sheet-policy-teams.json");

export class EvaluationTeamsError extends Error {
  override name = "EvaluationTeamsError";
}

const fail = (message: string): never => {
  throw new EvaluationTeamsError(message);
};

const SPLIT_NAMES = ["dev", "validation", "training"] as const;

export interface EvaluationTeamsConfig {
  schema_version: 1;
  format_id: string;
  /** Path under the repository root, and the hash the file must have. */
  generator_config: string;
  generator_config_hash: string;
  /** Written into each manifest, so into the dataset's hash: the commit that last changed what is generated. */
  generator_commit: string;
  /** The dataset the evaluated runs train on: no team of any of its splits may be in a set. */
  training: { dataset_id: string; dataset_hash: string };
  /** The abilities the evaluation leaves out, as the run configs do. */
  excluded_abilities: string[];
  /** The least number of validation teams each set must have once those are left out. */
  usable_teams_min: number;
  sizes: Record<(typeof SPLIT_NAMES)[number], number>;
  /** The sets in the order they are made: each has every earlier one's teams as references. The generator's two public keys are the SHA-256 of the seed texts.*/
  sets: { dataset_id: string; generation_seed: string; assignment_seed: string; dataset_hash: string }[];
}

const keysOf = (value: unknown, keys: readonly string[], what: string): Record<string, unknown> => {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return fail(`${what} is not an object`);
  if (Object.keys(value).sort().join() !== [...keys].sort().join()) fail(`${what} must have exactly the fields ${keys.join(", ")}`);
  return value as Record<string, unknown>;
};
const text = (value: unknown, pattern: RegExp, what: string): string => (typeof value === "string" && pattern.test(value) ? value : fail(`${what} is not of its form`));
const positive = (value: unknown, what: string): number => (Number.isSafeInteger(value) && (value as number) > 0 ? (value as number) : fail(`${what} is not a whole number above 0`));
const list = (value: unknown, what: string): unknown[] => (Array.isArray(value) && value.length > 0 ? (value as unknown[]) : fail(`${what} is not a list with an entry`));
const HASH = /^[0-9a-f]{64}$/;
const SEED = /^[a-z0-9][a-z0-9./-]{0,127}$/;
const ID = /^[a-z0-9][a-z0-9.-]{0,63}$/;

/** The file's value, closed: another field, a wrong form or two sets with one id or key is refused. */
export function readEvaluationTeams(value: unknown): EvaluationTeamsConfig {
  const raw = keysOf(value, ["schema_version", "format_id", "generator_config", "generator_config_hash", "generator_commit", "training", "excluded_abilities", "usable_teams_min", "sizes", "sets"], "the file");
  if (raw.schema_version !== 1) fail("schema_version is not 1");
  const training = keysOf(raw.training, ["dataset_id", "dataset_hash"], "training");
  const sizes = keysOf(raw.sizes, SPLIT_NAMES, "sizes");
  const sets = list(raw.sets, "sets").map((one) => {
    const set = keysOf(one, ["dataset_id", "generation_seed", "assignment_seed", "dataset_hash"], "a set");
    return {
      dataset_id: text(set.dataset_id, ID, "a set's dataset_id"),
      generation_seed: text(set.generation_seed, SEED, "a set's generation_seed"),
      assignment_seed: text(set.assignment_seed, SEED, "a set's assignment_seed"),
      dataset_hash: text(set.dataset_hash, HASH, "a set's dataset_hash"),
    };
  });
  for (const field of ["dataset_id", "generation_seed", "dataset_hash"] as const) if (new Set(sets.map((set) => set[field])).size !== sets.length) fail(`two sets have the same ${field}`);
  return {
    schema_version: 1,
    format_id: text(raw.format_id, /^[a-z0-9]+$/, "format_id"),
    generator_config: text(raw.generator_config, /^config\/teams\/[A-Za-z0-9._/-]+\.json$/, "generator_config"),
    generator_config_hash: text(raw.generator_config_hash, HASH, "generator_config_hash"),
    generator_commit: text(raw.generator_commit, /^[0-9a-f]{40}$/, "generator_commit"),
    training: { dataset_id: text(training.dataset_id, ID, "training.dataset_id"), dataset_hash: text(training.dataset_hash, HASH, "training.dataset_hash") },
    excluded_abilities: list(raw.excluded_abilities, "excluded_abilities").map((ability) => text(ability, /\S/, "an excluded ability")),
    usable_teams_min: positive(raw.usable_teams_min, "usable_teams_min"),
    sizes: { dev: positive(sizes.dev, "sizes.dev"), validation: positive(sizes.validation, "sizes.validation"), training: positive(sizes.training, "sizes.training") },
    sets,
  };
}

/** The dataset hashes no training pool may be made of: the file's sets. */
export const evaluationDatasetHashes = (path = EVALUATION_TEAMS_FILE): ReadonlySet<string> => new Set(readEvaluationTeams(JSON.parse(readFileSync(path, "utf8"))).sets.map((set) => set.dataset_hash));

/** How close a set's teams come to a training team without being one. For information, never a refusal. */
export interface NearCopies {
  /** Teams that share all Pokemon but one with some training team, each shared one in every field. */
  one_pokemon_differs: number;
  /** Teams that differ from some training team only in nature and Stat Points. */
  only_spreads_differ: number;
}

const wholeSet = (set: PokemonSet): string => JSON.stringify([set.species, set.item, set.ability, [...set.moves].sort(), set.nature, set.evs, set.gender, set.level]);
const withoutSpread = (set: PokemonSet): string => JSON.stringify([set.species, set.item, set.ability, [...set.moves].sort(), set.gender, set.level]);
const allOf = (keys: readonly string[]): string => [...keys].sort().join("\n");
const allButOne = (keys: readonly string[]): string[] => keys.map((_, left) => allOf(keys.filter((_key, i) => i !== left)));

export function nearCopies(teams: readonly (readonly PokemonSet[])[], training: readonly (readonly PokemonSet[])[]): NearCopies {
  const fives = new Set(training.flatMap((team) => allButOne(team.map(wholeSet))));
  const plain = new Set(training.map((team) => allOf(team.map(withoutSpread))));
  return {
    one_pokemon_differs: teams.filter((team) => allButOne(team.map(wholeSet)).some((key) => fives.has(key))).length,
    only_spreads_differ: teams.filter((team) => plain.has(allOf(team.map(withoutSpread)))).length,
  };
}

const keyOf = (seed: string): string => createHash("sha256").update(seed).digest("hex");

export interface EvaluationSetReport {
  dataset_id: string;
  /** The recorded hash, which the generated dataset has (another one is refused). */
  dataset_hash: string;
  /** Whether a second generation in another directory gave the same hash; null when none was asked for. */
  repeated: true | null;
  teams: Record<(typeof SPLIT_NAMES)[number], number>;
  /** Validation teams the evaluation can play: without the excluded abilities. */
  usable: number;
  /** Teams of any split that are also in the training dataset or an earlier set: always 0, a repeat is refused. */
  repeats: number;
  near_copies: NearCopies;
}

export interface EvaluationTeamsInput {
  engine: Engine;
  config: EvaluationTeamsConfig;
  /** The training dataset's directory; read and checked against the file's hash. */
  training: string;
  /** Each set is written to `<out>/<dataset_id>`, which must not exist yet. */
  out: string;
  /** Generate each set a second time under `<out>/repeat` and require the same hash. */
  repeat: boolean;
  log: (line: string) => void;
  /** Test seam: the generator's command line (default `runCli`). */
  generate?: (argv: readonly string[], io: CliIo) => number;
}

/** Generate every set of the file, check it and report. Any check that fails is an `EvaluationTeamsError`. */
export function makeEvaluationTeams(input: EvaluationTeamsInput): EvaluationSetReport[] {
  const { engine, config, out, log } = input;
  const generate = input.generate ?? runCli;
  const generatorConfig = join(REPO_ROOT, config.generator_config);
  if (recordHash(JSON.parse(readFileSync(generatorConfig, "utf8")) as never) !== config.generator_config_hash) fail("the generator config is not the one the file names");
  const read = (dir: string) => {
    const dataset = readDataset(dir, loadFixtureInputs(engine, config.format_id, dir));
    return { dataset, hash: datasetHash(dataset), records: { dev: dataset.splits.dev, validation: dataset.splits.validation, training: dataset.training ?? [] } };
  };
  const recordFiles = (dir: string): string[] => SPLIT_NAMES.flatMap((split) => [recordsFile(split), teamsFile(split)]).map((name) => join(dir, name)).filter((path) => existsSync(path));
  const canonical = (records: Record<string, readonly TeamRecord[]>): string[] => Object.values(records).flatMap((split) => split.map((record) => record.canonical_team_hash));

  const trained = read(input.training);
  if (trained.hash !== config.training.dataset_hash) fail("the training dataset is not the one the file names");
  const trainingTeams = Object.values(trained.records).flatMap((split) => split.map((record) => importPaste(engine, record.paste)));
  const taken = new Set(canonical(trained.records));
  const references = recordFiles(input.training);

  const make = (set: EvaluationTeamsConfig["sets"][number], dir: string): ReturnType<typeof read> => {
    if (existsSync(dir)) fail(`${dir} already exists`);
    mkdirSync(dir, { recursive: true });
    const argv = [
      "generate", "--config", generatorConfig, "--labels", join(REPO_ROOT, "config/teams", config.format_id, "labels.json"), "--format", config.format_id, "--out", dir, "--dataset-id", set.dataset_id,
      "--generation-key", keyOf(set.generation_seed), "--assignment-key", keyOf(set.assignment_seed), "--generator-commit", config.generator_commit,
      ...SPLIT_NAMES.flatMap((split) => [`--${split}`, String(config.sizes[split])]), ...references.flatMap((path) => ["--reference", path]),
    ];
    if (generate(argv, { out: () => {}, err: log, engine }) !== 0) fail(`${set.dataset_id}: the generator failed`);
    return read(dir);
  };

  return config.sets.map((set) => {
    const dir = join(out, set.dataset_id);
    const made = make(set, dir);
    if (input.repeat && make(set, join(out, "repeat", set.dataset_id)).hash !== made.hash) fail(`${set.dataset_id}: a second generation gave another dataset hash`);
    if (set.dataset_hash !== made.hash) fail(`${set.dataset_id}: the dataset hash is ${made.hash}, not the recorded ${set.dataset_hash}`);
    const repeats = canonical(made.records).filter((hash) => taken.has(hash)).length;
    if (repeats > 0) fail(`${set.dataset_id}: ${repeats} teams are also in the training dataset or an earlier set`);
    // The pool the evaluation itself plays: the validation split without the excluded abilities.
    const usable = datasetValidationPool(engine, { format_id: config.format_id, team_dataset: { path: dir, dataset_hash: made.hash }, generation: { excluded_abilities: config.excluded_abilities } }).teams.length;
    if (usable < config.usable_teams_min) fail(`${set.dataset_id}: ${usable} usable validation teams, ${config.usable_teams_min} are needed`);
    for (const hash of canonical(made.records)) taken.add(hash);
    references.push(...recordFiles(dir));
    return {
      dataset_id: set.dataset_id,
      dataset_hash: made.hash,
      repeated: input.repeat ? true : null,
      teams: { dev: made.records.dev.length, validation: made.records.validation.length, training: made.records.training.length },
      usable,
      repeats,
      near_copies: nearCopies(made.records.validation.map((record) => importPaste(engine, record.paste)), trainingTeams),
    };
  });
}
