// The reference of the native feature rows (ADR-033 step A5a, #1598): the TypeScript builders `probe-damage/1` and `/2` run over
// the committed channel corpora (the open-sheet games included), with the probe's answers and the own sets' exports recorded, so the Rust query-round builder
// (crates/areneon-observe/src/rows_driver.rs) is held to the same rows without a Node process of its own.
//
// An open-sheet game is built as play and training build it: its channel is judged by the sheet regime of its own format, and every
// table (mechanics, assumed-set rules, vocabulary, the queries' format) is the run's, that is the closed format's. The rows assume the
// typical set of an opposing Pokemon there too: the `|showteam|` lines change none of them (test/native-rows-ref.test.ts).
//
// Usage: node packages/showdown-bridge/scripts/native-rows-ref.ts <out dir> [--field-state] [<battle file> ...]
// With `--field-state` the rows are those of `probe-damage/4` and `probe-damage-sheet/1`, the sets that take each Pokemon as it is on the field now.
//
// Writes one JSON file per (battle file, seat) into <out dir>, nothing else, and nothing that is committed: the CI job that
// runs the Rust gate makes the directory in $RUNNER_TEMP. A file holds
//   file, seat          where it came from (the path under the repository root);
//   team_sheets         the sheet regime its channel was judged by, `closed` or `open`;
//   hashes              `feature_set_hash` of each set (a run reads them once from its configuration; the Rust builder is given them);
//   records             the reference's rows view of the channel (`rowRecords` of native-observation-ref.ts): one per move request, the
//                       sets' features, and the refusal that ends the stream;
//   requests            per move request the engine could enumerate: its line index and its candidates (a request whose enumeration
//                       or channel check throws has none, and its refusal is the reference's alone);
//   answers             the probe's answer to every query the builders asked in this game, by query hash: the result, or the
//                       words of the probe's refusal (a refusal is part of an answer);
//   pastes              the sets the builders exported as PokePaste (the set as exported and the engine's text);
//   legality            the validator's outcome of each pre-validation set the assumed-set builder asked about, by legality key.
//
// Some battles are written once more into <out dir>/forms/, with a cosmetic form in the place of its base species on both sides (`cosmeticVariant`): no committed
// battle has one, and the engine data has no row for them. Such a file also holds the changed channel and team (`lines`, `team`).
// This file decides nothing: every value is a builder's or the probe's own.
import { withoutTurnChoice } from "../src/waiting-switches.ts";
import { ACTIVE_FORMAT, ACTIVE_OPEN_FORMAT } from "../src/active-regulation.ts";
import type { FeatureConfigs } from "../src/candidate-features.ts";
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../../..");
const FORMATS_DIR = "fixtures/showdown/";
const FORMAT_DIR = `${FORMATS_DIR}${ACTIVE_FORMAT}/`;
const OPEN_DIR = `${FORMATS_DIR}${ACTIVE_OPEN_FORMAT}/open-regime`;
type SetId = "probe-damage/1" | "probe-damage/2" | "probe-damage/4" | "probe-damage-sheet/1";
const SETS: readonly SetId[] = ["probe-damage/1", "probe-damage/2"];
/** The sets of the state on the field, written to a directory of their own (`--field-state`): the reference of the other sets stays as it is. */
export const FIELD_STATE_SETS: readonly SetId[] = ["probe-damage/4", "probe-damage-sheet/1"];
const REQUEST = "|request|";

export interface Recorded {
  hash: string;
  ok?: unknown;
  refused?: { message: string; code: string | null };
}

/** The battle files of the committed corpora, as the release file lists them (the ones that hold channels and teams). */
export function corpusFiles(release: { corpora: { files: { path: string }[] }[] }): string[] {
  const out: string[] = [];
  for (const corpus of release.corpora) {
    for (const { path } of corpus.files) {
      if (!path.startsWith(FORMAT_DIR) || path.includes("/reduced/") || path.endsWith("a2-pairs.json")) continue;
      out.push(path);
    }
  }
  return out;
}

/** The committed open-sheet games, in id order. */
export const openSheetFiles = (): string[] =>
  readdirSync(join(root, OPEN_DIR))
    .filter((name) => /^o\d+\.json$/.test(name))
    .sort()
    .map((name) => `${OPEN_DIR}/${name}`);

/** Games with a foe whose status the probe refuses, so that no legal set can be it and it has no number: a burnt Regice whose Lum Berry the player's Unnerve holds
 * back, and a sleeping Raichu that started Electric Terrain by its Mega Evolution. `probe-damage/1` and `/2` refuse such a request, so the games are in the reference of
 * the sets of the state on the field alone. */
export const REFUSED_STATUS_FILES = ["held-berry", "asleep-in-terrain"].map((name) => `${FORMAT_DIR}${name}/battle.json`);

/** The format a battle file was played in, which its directory names. */
export const formatOf = (file: string): string => file.slice(FORMATS_DIR.length).split("/")[0] as string;

/** A reference file's name: the battle file's path under its format's directory, and the seat. */
export const referenceName = (file: string, seat: string): string => `${file.slice(FORMATS_DIR.length + formatOf(file).length + 1).replaceAll("/", "__")}.${seat}.json`;

export interface BattleDocument {
  channels: { [seat: string]: { lines: string[] } | undefined };
  teams: { [seat: string]: unknown[] | undefined };
}

export const battleDocument = (file: string): BattleDocument => JSON.parse(readFileSync(join(root, file), "utf8")) as BattleDocument;

/** The reference of one seat of `document`, played in `format`. `assume` replaces the assumed-set source (the tests' negative controls). */
export async function rowsReference(file: string, seat: string, document: BattleDocument = battleDocument(file), format: string = formatOf(file), assume?: FeatureConfigs["assume"], sets: readonly SetId[] = SETS): Promise<{ [key: string]: unknown }> {
  const [{ loadEngine }, { goldenTeamVocabulary, GOLDEN_FORMAT }, { loadDamageAwareConfig }, { loadMechanicsConfig }, { loadRulesSnapshot }, features, { playerChannel }, { enumerateCandidates }, { decodeRequest }, { sheetRegimeOf }, { createFeatureMemo, featureSetHash, featureSetIdentity }, { probeMechanics }, { mechanicsQueryHash }, { MechanicsProbeError }, { legalityKey, legalityOutcome }] = await Promise.all([
    import("../src/engine.ts"),
    import("../src/golden.ts"),
    import("../src/damage-aware-config.ts"),
    import("../src/mechanics-config.ts"),
    import("../src/rules-load.ts"),
    import("../src/feature-build.ts"),
    import("../src/player-channel.ts"),
    import("../src/choices.ts"),
    import("../src/request.ts"),
    import("../src/team-sheet-binding.ts"),
    import("../src/candidate-features.ts"),
    import("../src/mechanics-probe.ts"),
    import("../src/mechanics-query.ts"),
    import("../src/mechanics-error.ts"),
    import("../src/legality-service.ts"),
  ]);
  const lines = document.channels[seat]?.lines;
  const team = document.teams[seat];
  if (lines === undefined || team === undefined) throw new Error(`no channel or team for seat ${seat}`);

  const engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
  const vocabulary = goldenTeamVocabulary();
  const config = loadDamageAwareConfig("v1", vocabulary);
  const mechanics = loadMechanicsConfig(GOLDEN_FORMAT);
  const snapshot = loadRulesSnapshot(engine.commit);
  const answers = new Map<string, Recorded>();
  const probe: NonNullable<Parameters<typeof features.buildFeatures>[1]["probe"]> = (context, query) => {
    const hash = mechanicsQueryHash(query);
    try {
      const outcome = probeMechanics(context, query);
      if (!answers.has(hash)) answers.set(hash, { hash, ok: outcome.result });
      return outcome;
    } catch (error) {
      if (error instanceof MechanicsProbeError && !answers.has(hash)) answers.set(hash, { hash, refused: { message: error.message, code: error.code } });
      throw error;
    }
  };
  const configs = { vocabulary, config, mechanics, snapshot, data_class: "synthetic" as const, probe, ...(assume === undefined ? {} : { assume }) };
  const team_sheets = sheetRegimeOf(engine.commit, format);
  const hashes: { [set: string]: string } = {};
  for (const set of sets) hashes[set] = featureSetHash(featureSetIdentity(engine, configs, set));
  // The own sets the builders export: the engine's `exportPaste` of the one-set team, recorded as it is called.
  const pastes = new Map<string, { set: unknown; paste: string }>();
  const exported = engine.sim.Teams.export.bind(engine.sim.Teams);
  engine.sim.Teams.export = (sets: never[]): string => {
    const paste = exported(sets);
    if (sets.length === 1) pastes.set(JSON.stringify(sets[0]), { set: structuredClone(sets[0]), paste });
    return paste;
  };
  // The pre-validation sets the assumed-set builder asks the validator about: the engine the builders see records them.
  const validated: unknown[] = [];
  const spied = {
    commit: engine.commit,
    sim: new Proxy(engine.sim, {
      get(target, property, receiver) {
        if (property !== "TeamValidator") return Reflect.get(target, property, receiver) as unknown;
        return {
          get: (formatId: string) => {
            const validator = target.TeamValidator.get(formatId);
            return {
              validateSet: (set: unknown, has: { [key: string]: number }) => {
                validated.push(JSON.parse(JSON.stringify(set)));
                return validator.validateSet(set as never, has);
              },
            };
          },
        };
      },
    }),
  } as typeof engine;

  const memo = createFeatureMemo();
  const records: { index: number; value?: unknown; refusal?: { class: string; message: string; line: number | null } }[] = [];
  const requests: { index: number; candidates: string[] }[] = [];
  for (const [index, line] of lines.entries()) {
    if (!line.startsWith(REQUEST)) continue;
    try {
      const upTo = lines.slice(0, index + 1);
      const decoded = decodeRequest(line.slice(REQUEST.length));
      if (decoded.phase !== "move") continue;
      const candidates = enumerateCandidates(withoutTurnChoice(decoded)).candidates.map(({ choice, pending }) => ({ choice, pending }));
      const channel = playerChannel({ schema_version: 1, data_class: "synthetic", player: seat, lines: upTo }, team_sheets);
      requests.push({ index, candidates: candidates.map((c) => c.choice) });
      const value: { [set: string]: unknown } = {};
      for (const set of sets) value[set] = features.buildFeatures(spied, configs, channel, team as never, candidates, memo, set);
      records.push({ index, value });
    } catch (error) {
      records.push({ index, refusal: { class: error instanceof Error ? error.name : "Error", message: error instanceof Error ? error.message : String(error), line: null } });
      break;
    }
  }
  engine.sim.Teams.export = exported;
  const legality: { [key: string]: unknown } = {};
  for (const set of validated) legality[legalityKey(GOLDEN_FORMAT, engine.commit, set as never)] ??= legalityOutcome(engine, GOLDEN_FORMAT, set as never);
  return { file, seat, team_sheets, hashes, records, requests, answers: [...answers.values()], pastes: [...pastes.values()], legality };
}

/** How many battles are written again with cosmetic forms. */
const FORM_BATTLES = 6;

/**
 * `document` with every Pokemon that has a cosmetic form in that form, as the engine would print it, or null when none of them enters the field. A form keeps the name of its
 * base species: only a details field (`|Name, L50, F|`, `"details":"Name, L50"`) and the set name the form.
 */
export function cosmeticVariant(document: BattleDocument, forms: ReadonlyMap<string, string>): BattleDocument | null {
  let entered = false;
  const formOf = (whole: string, before: string, base: string): string => (forms.has(base) ? `${before}${forms.get(base)}` : whole);
  const inForms = (line: string): string => {
    const now = line.replace(/([|"])([A-Z][A-Za-z]+)(?=, )/g, formOf);
    entered ||= now !== line && line.startsWith("|switch|");
    return now;
  };
  const channels: BattleDocument["channels"] = {};
  for (const [seat, channel] of Object.entries(document.channels)) {
    if (channel !== undefined) channels[seat] = { lines: channel.lines.map(inForms) };
  }
  const teams: BattleDocument["teams"] = {};
  for (const [seat, team] of Object.entries(document.teams)) {
    teams[seat] = (team as { species: string }[] | undefined)?.map((set) => ({ ...set, species: forms.get(set.species) ?? set.species }));
  }
  return entered ? { ...document, channels, teams } : null;
}

/** A cosmetic form for each base species that has one, by the names the engine prints. */
export async function cosmeticFormNames(): Promise<Map<string, string>> {
  const [{ loadEngine }, { cosmeticForms }] = await Promise.all([import("../src/engine.ts"), import("@areneon/public-state")]);
  const dex = loadEngine(process.env.SHOWDOWN_DIR || undefined).sim.Dex;
  const { species } = dex.mod(dex.formats.get(ACTIVE_FORMAT).mod);
  return new Map(Object.entries(cosmeticForms(ACTIVE_FORMAT)).map(([form, base]) => [species.get(base).name, species.get(form).name]));
}

async function main(): Promise<void> {
  const args = process.argv.slice(2);
  const fieldState = args.includes("--field-state");
  const sets = fieldState ? FIELD_STATE_SETS : SETS;
  const [out, ...only] = args.filter((arg) => arg !== "--field-state");
  if (out === undefined) throw new Error("usage: native-rows-ref.ts <out dir> [--field-state] [<battle file> ...]");
  const release = JSON.parse(readFileSync(join(root, "config/native-observation/bit-equality.json"), "utf8")) as Parameters<typeof corpusFiles>[0];
  const files = only.length > 0 ? only : [...corpusFiles(release), ...openSheetFiles(), ...(fieldState ? REFUSED_STATUS_FILES : [])];
  mkdirSync(out, { recursive: true });
  let written = 0;
  for (const file of files) {
    if (!existsSync(join(root, file))) throw new Error(`no such corpus file ${file}`);
    const document = battleDocument(file);
    const seats = Object.keys(document.channels ?? {}).sort();
    for (const seat of seats) {
      const result = await rowsReference(file, seat, document, formatOf(file), undefined, sets);
      writeFileSync(join(out, referenceName(file, seat)), `${JSON.stringify(result)}\n`);
      written += 1;
    }
  }
  const forms = await cosmeticFormNames();
  const variants = files.flatMap((file) => {
    const document = cosmeticVariant(battleDocument(file), forms);
    return document === null ? [] : [{ file, document }];
  });
  mkdirSync(join(out, "forms"), { recursive: true });
  for (const { file, document } of variants.slice(0, FORM_BATTLES)) {
    for (const seat of Object.keys(document.channels).sort()) {
      const result = await rowsReference(file, seat, document, formatOf(file), undefined, sets);
      writeFileSync(join(out, "forms", referenceName(file, seat)), `${JSON.stringify({ ...result, lines: document.channels[seat]?.lines, team: document.teams[seat] })}\n`);
      written += 1;
    }
  }
  process.stdout.write(`native-rows-ref: ${written} files in ${out}\n`);
}

if (import.meta.url === `file://${process.argv[1]}`) {
  main().catch((error: unknown) => {
    process.stderr.write(`native-rows-ref: ${error instanceof Error ? error.message : String(error)}\n`);
    process.exit(2);
  });
}
