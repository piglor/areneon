// The verifier of the dataset rebind (Redmine #1636). `collectPinFacts` re-reads EVERY team of a dataset under
// ONE engine (a Showdown checkout at any commit, not necessarily the repository's pin) and records, per team,
// what that engine says: the paste round trip, the validator's verdict, the recomputed team and canonical
// hashes, the labeller's output and the record's own hash. It runs once per pin; `compareFacts` proves the two
// results byte-identical (or lists each difference) and builds the record body. It never goes through
// `readDataset`, so the gate it justifies cannot be a precondition of the proof.
//
// A negative control runs through the same collector under each engine: a record with a flipped team hash and a
// self-consistent record whose team the validator refuses (duplicate item, unknown move) must be caught.

import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import {
  canonicalTeamHash,
  type Engine,
  exportPaste,
  exportTeamVocabulary,
  importPaste,
  jcs,
  type PokemonSet,
  readTeamRecord,
  recordHash,
  resolveFormat,
  type ResolvedFormat,
  type TeamLabelSet,
  type TeamRecord,
  teamHash,
  type TeamVocabulary,
  teamVocabularyHash,
  validateTeam,
  type VersionManifest,
} from "@areneon/showdown-bridge";
import { eachLine, recordsFile } from "./dataset-io.ts";
import { MANIFEST_FILE, teamsFile } from "./dataset-reader.ts";
import { type DatasetRebind, DatasetRebindError, ENGINE_BOUND_FIELDS, REBIND_SPLITS, type RebindSplit, type SplitCounts, vocabularyUnchangedHash } from "./dataset-rebind.ts";
import { labelTeam } from "./labeller.ts";

const bad = (message: string): never => {
  throw new DatasetRebindError(message);
};

/** What one engine says about one team. A flag is 1 when the check holds. */
export interface TeamFact {
  /** Hash of the whole record (the JCS line): the same under every engine. */
  record_hash: string;
  /** Recomputed from the paste's sets, "" when the engine refuses the paste. */
  team_hash: string;
  canonical_team_hash: string;
  /** SHA-256 of the engine's own export of the paste's sets. */
  export_sha256: string;
  jcs: 0 | 1;
  round_trip: 0 | 1;
  valid: 0 | 1;
  /** The record's own team_hash and canonical_team_hash are the recomputed ones. */
  hashes: 0 | 1;
  /** The bridge's reader accepts the record (schema, round trip, both hashes, labels follow the set). */
  record: 0 | 1;
  labels: 0 | 1;
}

export interface NegativeControl {
  tampered: number;
  tampered_caught: number;
  illegal: number;
  illegal_caught: number;
}

export interface PinFacts {
  schema_version: 1;
  /** The commit of the engine that produced the facts. */
  pin: string;
  format_manifest: VersionManifest;
  /** The version manifest the dataset's own manifest names. */
  dataset_manifest: VersionManifest;
  dataset_id: string;
  dataset_hash: string;
  /** The vocabulary hash the dataset's manifest names. */
  dataset_vocabulary_hash: string;
  /** The vocabulary this engine exports for the format. */
  vocabulary: TeamVocabulary;
  splits: Partial<Record<RebindSplit, TeamFact[]>>;
  negative_control: NegativeControl;
}

const sha256 = (text: string): string => createHash("sha256").update(text, "utf8").digest("hex");
const bit = (v: boolean): 0 | 1 => (v ? 1 : 0);

/** The facts of one record line. Never throws: a refusal is a flag at 0. */
export function teamFact(engine: Engine, format: ResolvedFormat, labelSet: TeamLabelSet, line: string): TeamFact {
  const fact: TeamFact = { record_hash: "", team_hash: "", canonical_team_hash: "", export_sha256: "", jcs: 0, round_trip: 0, valid: 0, hashes: 0, record: 0, labels: 0 };
  let value: TeamRecord;
  try {
    value = JSON.parse(line) as TeamRecord;
    fact.record_hash = recordHash(value);
    fact.jcs = bit(jcs(value as never) === line);
  } catch {
    return fact;
  }
  let sets: PokemonSet[];
  try {
    sets = importPaste(engine, value.paste);
    const exported = exportPaste(engine, sets);
    fact.export_sha256 = sha256(exported);
    fact.round_trip = bit(exported === value.paste);
    fact.team_hash = teamHash(sets);
    fact.canonical_team_hash = canonicalTeamHash(sets);
    fact.hashes = bit(fact.team_hash === value.team_hash && fact.canonical_team_hash === value.canonical_team_hash);
    // The validator may normalise the sets it is given in place, so each check reads a fresh import.
    fact.labels = bit(JSON.stringify(labelTeam(labelSet, importPaste(engine, value.paste))) === JSON.stringify(value.labels));
    fact.valid = bit(validateTeam(engine, format, importPaste(engine, value.paste)).valid);
  } catch {
    return fact;
  }
  try {
    readTeamRecord(engine, value, labelSet);
    fact.record = 1;
  } catch {
    // stays 0
  }
  return fact;
}

const allOk = (f: TeamFact): boolean => f.jcs + f.round_trip + f.valid + f.hashes + f.record + f.labels === 6;

function flipped(hash: string): string {
  return `${hash.startsWith("0") ? "1" : "0"}${hash.slice(1)}`;
}

/** The negative control: corrupt records through `teamFact` and count the ones it flags. */
export function negativeControl(engine: Engine, format: ResolvedFormat, labelSet: TeamLabelSet, sample: string): NegativeControl {
  // The sample itself must pass, or "caught" would mean nothing.
  if (!allOk(teamFact(engine, format, labelSet, sample))) bad("the negative control's sample is not clean");
  const record = JSON.parse(sample) as TeamRecord;
  const tampered = [{ ...record, team_hash: flipped(record.team_hash) }, { ...record, canonical_team_hash: flipped(record.canonical_team_hash) }];
  const sets = importPaste(engine, record.paste);
  const first = sets[0] as PokemonSet;
  const illegalSets = [sets.map((s) => ({ ...s, item: first.item })), sets.map((s, i) => (i === 0 ? { ...s, moves: ["nonexistentmove"] } : s))];
  const illegal = illegalSets.map((mutated) => {
    // Self-consistent where the engine allows it (the hashes follow the paste), so only the validator can refuse it.
    let paste = record.paste;
    try {
      paste = exportPaste(engine, mutated);
    } catch {
      // an unexportable team: the record keeps the paste and the hashes of the original, which the checks refuse too
    }
    return { ...record, paste, team_hash: teamHash(mutated), canonical_team_hash: canonicalTeamHash(mutated) };
  });
  // A tampered record is caught by its hashes; a self-consistent illegal one only by the validator (its hashes hold).
  const facts = (records: TeamRecord[]): TeamFact[] => records.map((r) => teamFact(engine, format, labelSet, jcs(r as never)));
  const tamperedCaught = facts(tampered).filter((f) => f.hashes === 0 && f.record === 0).length;
  const illegalCaught = facts(illegal).filter((f) => f.valid === 0 && f.hashes === 1).length;
  return { tampered: tampered.length, tampered_caught: tamperedCaught, illegal: illegal.length, illegal_caught: illegalCaught };
}

function splitFile(dir: string, split: RebindSplit, generated: boolean): string {
  return join(dir, generated ? recordsFile(split) : teamsFile(split));
}

/** Re-read every team of the dataset in `dir` under `engine`. */
export function collectPinFacts(engine: Engine, dir: string, formatId: string, labelSet: TeamLabelSet): PinFacts {
  const format = resolveFormat(engine, formatId);
  const manifest = JSON.parse(readFileSync(join(dir, MANIFEST_FILE), "utf8")) as { dataset_id: string; generator: { manifest: VersionManifest; vocabulary_hash: string } };
  const generated = existsSync(join(dir, recordsFile("dev")));
  const splits: PinFacts["splits"] = {};
  let sample: string | undefined;
  for (const split of REBIND_SPLITS) {
    if (split === "training" && !generated) continue;
    const facts: TeamFact[] = [];
    eachLine(splitFile(dir, split, generated), (line) => {
      sample ??= line;
      facts.push(teamFact(engine, format, labelSet, line));
    });
    splits[split] = facts;
  }
  if (sample === undefined) bad("the dataset holds no team");
  const list = (split: RebindSplit): string[] => (splits[split] ?? []).map((f) => f.record_hash).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  const dataset_hash = recordHash({ manifest_hash: recordHash(manifest), splits: { dev: list("dev"), validation: list("validation"), training: list("training") } } as never);
  // Checked before the slow vocabulary export, so an unclean sample refuses at once.
  const negative_control = negativeControl(engine, format, labelSet, sample as string);
  return {
    schema_version: 1,
    pin: engine.commit,
    format_manifest: format.manifest,
    dataset_manifest: manifest.generator.manifest,
    dataset_id: manifest.dataset_id,
    dataset_hash,
    dataset_vocabulary_hash: manifest.generator.vocabulary_hash,
    vocabulary: exportTeamVocabulary(engine, formatId),
    splits,
    negative_control,
  };
}

const FIELDS = ["record_hash", "team_hash", "canonical_team_hash", "export_sha256", "jcs", "round_trip", "valid", "hashes", "record", "labels"] as const;

export interface CompareOptions {
  /** Declare each difference in the record instead of failing (the owner's approval then covers them). */
  declareDifferences?: boolean;
  /** The dataset hash the caller expects (the release's). */
  datasetHash?: string;
}

/**
 * The vocabulary binding: the dataset was drawn from the old pin's vocabulary (its manifest names that hash), and the two
 * pins' vocabularies differ only in the engine-bound fields. A changed roster entry, move pool, item, nature or rule value
 * refuses: such a dataset is not the same dataset under the new pin.
 */
export function compareVocabularies(old: PinFacts, next: PinFacts): DatasetRebind["vocabulary"] {
  const [a, b] = [old.vocabulary, next.vocabulary];
  if (teamVocabularyHash(a) !== old.dataset_vocabulary_hash) bad("the old pin's vocabulary is not the one the dataset's manifest names");
  if (a.showdown_commit !== old.pin || b.showdown_commit !== next.pin) bad("a pin's vocabulary names another commit than its engine");
  if (next.dataset_vocabulary_hash !== old.dataset_vocabulary_hash) bad("the two pins read different dataset manifests");
  const bound = new Set<string>(ENGINE_BOUND_FIELDS);
  const keys = [...new Set([...Object.keys(a), ...Object.keys(b)])].sort();
  const differing = keys.filter((k) => jcs(((a as never)[k] ?? null) as never) !== jcs(((b as never)[k] ?? null) as never));
  const beyond = differing.filter((k) => !bound.has(k));
  if (beyond.length > 0) bad(`the two pins' vocabularies differ in more than the engine-bound fields: ${beyond.join(", ")}`);
  return {
    old_hash: teamVocabularyHash(a),
    new_hash: teamVocabularyHash(b),
    old_engine_data_hash: a.engine_data_hash,
    new_engine_data_hash: b.engine_data_hash,
    differing_fields: differing as DatasetRebind["vocabulary"]["differing_fields"],
    unchanged_hash: vocabularyUnchangedHash(a),
  };
}

/**
 * Prove the facts of the old pin and of the new pin identical and build the record body (no approval). Fails closed:
 * a negative control that is not fully caught, a team that is not clean under either pin, a manifest or dataset hash
 * that does not follow from the pins, or a difference (unless declared) refuses.
 */
export function compareFacts(old: PinFacts, next: PinFacts, options: CompareOptions = {}): DatasetRebind {
  if (old.dataset_id !== next.dataset_id || old.dataset_hash !== next.dataset_hash) bad("the two pins read different datasets");
  if (options.datasetHash !== undefined && old.dataset_hash !== options.datasetHash) bad("the dataset hash is not the expected one");
  if (jcs(old.dataset_manifest as never) !== jcs(old.format_manifest as never)) bad("the old pin's version manifest is not the one the dataset names");
  if (old.pin !== old.dataset_manifest.showdown_commit || next.pin !== next.format_manifest.showdown_commit) bad("a pin's facts name another commit than its engine");
  if (old.pin === next.pin) bad("both facts come from the same pin");
  const { showdown_commit: _a, ...oldRest } = old.format_manifest;
  const { showdown_commit: _b, ...newRest } = next.format_manifest;
  if (jcs(oldRest as never) !== jcs(newRest as never)) bad("the two pins differ in more than the Showdown commit (format, ruleset or format rules)");
  const vocabulary = compareVocabularies(old, next);
  for (const [name, control] of [["old", old.negative_control], ["new", next.negative_control]] as const) {
    if (control.tampered < 1 || control.illegal < 1 || control.tampered_caught !== control.tampered || control.illegal_caught !== control.illegal) {
      bad(`the negative control is not fully caught under the ${name} pin`);
    }
  }
  if (jcs(old.negative_control as never) !== jcs(next.negative_control as never)) bad("the negative control differs between the pins");
  const splits: SplitCounts[] = [];
  const differences: DatasetRebind["verification"]["differences"] = [];
  for (const split of REBIND_SPLITS) {
    const a = old.splits[split];
    const b = next.splits[split];
    if (a === undefined && b === undefined) continue;
    if (a === undefined || b === undefined || a.length !== b.length || a.length === 0) bad(`the pins hold different ${split} splits`);
    const [x, y] = [a as TeamFact[], b as TeamFact[]];
    let differing = 0;
    y.forEach((fact, index) => {
      const fields = FIELDS.filter((f) => (x[index] as TeamFact)[f] !== fact[f]);
      if (fields.length > 0) {
        differing += 1;
        differences.push({ split, index, fields: [...fields] as [string, ...string[]] });
      }
    });
    const count = (pick: (f: TeamFact) => boolean): number => Math.min(x.filter(pick).length, y.filter(pick).length);
    splits.push({
      split,
      teams: y.length,
      round_trip: count((f) => f.round_trip === 1),
      valid: count((f) => f.valid === 1),
      team_hash: count((f) => f.hashes === 1 && f.team_hash !== ""),
      canonical_team_hash: count((f) => f.hashes === 1 && f.canonical_team_hash !== ""),
      labels: count((f) => f.labels === 1),
      record_set: y.filter((f, i) => f.record_hash === (x[i] as TeamFact).record_hash).length,
      differing,
    });
  }
  if (differences.length > 0 && options.declareDifferences !== true) bad(`${differences.length} team(s) read differently under the two pins`);
  for (const s of splits) {
    for (const key of ["round_trip", "valid", "team_hash", "canonical_team_hash", "labels"] as const) {
      if (s[key] !== s.teams && options.declareDifferences !== true) bad(`${s.split}: ${key} holds for ${s[key]} of ${s.teams} teams`);
    }
  }
  for (const split of REBIND_SPLITS) {
    for (const facts of [old.splits[split], next.splits[split]]) {
      if (facts?.some((f) => f.jcs !== 1 || f.record !== 1) && options.declareDifferences !== true) bad(`${split}: a team is not in canonical form or is refused by the record reader`);
    }
  }
  const digest = recordHash({ dataset_hash: next.dataset_hash, new_version_manifest: next.format_manifest, splits: next.splits } as never);
  const [first, ...others] = splits;
  if (first === undefined) return bad("the dataset holds no split");
  return {
    schema_version: 1,
    format_id: next.format_manifest.format_id,
    dataset_id: next.dataset_id,
    dataset_hash: next.dataset_hash,
    old_version_manifest: old.format_manifest,
    new_version_manifest: next.format_manifest,
    vocabulary,
    verification: { splits: [first, ...others], differences, negative_control: next.negative_control, digest },
  };
}

/** The file a record is committed as: config/identity/dataset-rebind-<dataset 12>-<old 8>-<new 8>.json. */
export const rebindFileName = (record: DatasetRebind): string =>
  `dataset-rebind-${record.dataset_hash.slice(0, 12)}-${record.old_version_manifest.showdown_commit.slice(0, 8)}-${record.new_version_manifest.showdown_commit.slice(0, 8)}.json`;
