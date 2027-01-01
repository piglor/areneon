// The shared player-perspective state reader (ADR-018 section 2). One clean-room reader turns ONE
// player's own channel into a state after every line; the replay pages inline the very same file
// (`interpreter.cjs`, a classic script) and the parity tests hold it equal to the Python reducer.
// This module is engine-free and imports nothing from the bridge. It reads a channel it is given and
// nothing else: it takes no team, no omniscient log and no seed.
import { createRequire } from "node:module";
import { createHash } from "node:crypto";
import { readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { isShowteam, PLACEHOLDER, SheetTracker } from "./sheet-layer.ts";
import { COSMETIC_FORMS_ROOT, CosmeticFormsError, cosmeticForms } from "./cosmetic-forms.ts";
import { SHOWN_SPECIES_ROOT, ShownSpeciesError, shownSpecies } from "./shown-species.ts";

/** One Pokemon as the reader shows it (the reducer's snake_case shape). */
export interface PublicMon {
  own: boolean;
  name: string | null;
  base_species: string;
  species: string | null;
  temp_species: string | null;
  level: number | null;
  gender: string | null;
  shiny: boolean;
  /** Shown hit points: out of 100 for the opponent, exact for the player's own Pokemon. */
  hp_num: number | null;
  hp_den: number | null;
  status: string | null;
  fainted: boolean;
  brought: boolean | null;
  active_slot: string | null;
  boosts: Record<string, number>;
  volatiles: string[];
  moves_revealed: string[];
  item: string | null;
  item_known: boolean;
  item_lost: boolean;
  /** The item came from another Pokemon or effect (`-item` with a `[from]` but Frisk's): not the Pokemon's own. Sticky. */
  item_received: boolean;
  ability: string | null;
  /** The ability was given or copied by a move or ability (`-ability` with `[from]` or `[of]`): not the Pokemon's own. Sticky. */
  ability_received: boolean;
  ability_suppressed: boolean;
  mega: boolean;
  mega_stone: string | null;
  stats: Record<string, number> | null;
  moves_own: string[] | null;
  pp: Record<string, number>;
  can_mega_evo: boolean;
  phantom?: boolean;
}

/** One Pokemon of an engine-sent team sheet (open-sheet formats, ADR-027): the team as built, ids only. */
export interface PublicSheetMon {
  species: string;
  item: string | null;
  ability: string;
  moves: string[];
  nature: string | null;
  gender: string | null;
  level: number;
}

export interface PublicSide {
  player: string;
  username: string | null;
  teamsize: number | null;
  roster: PublicMon[];
  slots: Record<string, number | null>;
  conditions: Record<string, number>;
  /** The engine's team sheet of this side, kept apart from what the battle reveals; absent in a closed format. */
  sheet?: PublicSheetMon[];
  /** The roster says what each Pokemon's set holds, not what is on it now (`set-facts.ts`): the format it was derived with. */
  set_facts?: string;
}

export interface PublicState {
  player: string;
  format_name: string | null;
  gametype: string | null;
  turn: number;
  started: boolean;
  request_kind: string | null;
  weather: string | null;
  terrain: string | null;
  field_conditions: string[];
  winner: string | null;
  own: PublicSide;
  opponent: PublicSide;
  labels: Record<string, string>;
  omniscient?: boolean;
}

export interface PublicFrame {
  index: number;
  line: string;
  kind: string;
  caption: string | null;
  /** The reason the line could not be taken; null when it was. A flagged line is kept, never dropped. */
  flagged: string | null;
  request: number;
  state: PublicState;
}

export interface PublicFlag {
  index: number;
  line: string;
  reason: string;
}

export interface VolatileCopyDex {
  not_copied: string[];
  shed_tail_copies: string[];
}

export interface PublicDex {
  species?: Record<string, { name?: string; base: string; types: string[] }>;
  terrains?: string[];
  /** The engine's volatile-copy rule for a Baton Pass or Shed Tail switch (the committed table, #1102). */
  volatile_copy?: VolatileCopyDex;
  /**
   * Species id -> the species id the engine shows it as, for the species it announces as another one (the committed
   * shown-species table). Read by the sheet layer only (a sheet lists the team as built); the interpreter never reads it.
   */
  shown_species?: Readonly<Record<string, string>>;
}

export interface PublicRun {
  frames: PublicFrame[];
  flags: PublicFlag[];
  requests: unknown[];
}

export interface PublicInterpreter {
  feed(raw: string): { kind: string; caption: string | null; flagged: string | null };
  snapshot(): PublicState;
  requestCount(): number;
  requests(): unknown[];
}

export interface PublicStateApi {
  toId(text: string): string;
  parseLine(raw: string): { raw: string; kind: string; args: string[]; tags: Record<string, string> };
  createInterpreter(options: { player: string; dex?: PublicDex }): PublicInterpreter;
  interpretChannel(player: string, lines: readonly string[], dex?: PublicDex, omniscient?: false): PublicRun;
}

/** The reader's file: the page inlines these exact bytes, and the baseline identity (ADR-018 section 5) hashes them. */
export const INTERPRETER_PATH = join(dirname(fileURLToPath(import.meta.url)), "interpreter.cjs");

const COPY_DIR = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "..", "ml", "areneon_ml", "reducer", "data");

/** The committed volatile-copy table of a format, as the dex field the reader takes (null when none is committed). */
export function volatileCopyDex(formatId: string, dir: string = COPY_DIR): VolatileCopyDex | null {
  try {
    const table = JSON.parse(readFileSync(join(dir, `volatile-copy.${formatId}.json`), "utf8")) as VolatileCopyDex;
    return { not_copied: table.not_copied, shed_tail_copies: table.shed_tail_copies };
  } catch {
    return null;
  }
}

const ACTIVE_FILE = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "..", "config", "regulation", "active.json");

/** The active regulation's format id (`config/regulation/active.json`), read here because this package depends on no other. */
function activeFormatId(): string | null {
  try {
    const record = JSON.parse(readFileSync(ACTIVE_FILE, "utf8")) as { format_id?: unknown };
    return typeof record.format_id === "string" ? record.format_id : null;
  } catch {
    return null;
  }
}

/**
 * The default table of a reader given none: the active regulation's table when `dir` holds it, else the one committed table when
 * exactly one format has one in `dir`, else null. (A history regulation's table stays beside the active one, so "the only one" is not enough.)
 */
export function onlyVolatileCopy(dir: string = COPY_DIR, formatId: string | null = activeFormatId()): VolatileCopyDex | null {
  const active = formatId === null ? null : volatileCopyDex(formatId, dir);
  if (active !== null) return active;
  const formats = readdirSync(dir)
    .map((f) => /^volatile-copy\.(.+)\.json$/.exec(f)?.[1])
    .filter((f): f is string => f !== undefined);
  return formats.length === 1 ? volatileCopyDex(formats[0] as string, dir) : null;
}

/** `dex` with the table added when it carries none (a dex that has one is returned as it is). */
export function applyVolatileCopy(dex: PublicDex | undefined, table: VolatileCopyDex | null): PublicDex | undefined {
  if (dex?.volatile_copy !== undefined || table === null) return dex;
  return { ...dex, volatile_copy: table };
}

/** The active regulation's shown-species table, or null when none is committed (a sheet naming a hidden forme is then flagged). */
export function activeShownSpecies(root: string = SHOWN_SPECIES_ROOT, formatId: string | null = activeFormatId()): Readonly<Record<string, string>> | null {
  if (formatId === null) return null;
  try {
    return shownSpecies(formatId, root);
  } catch (error) {
    if (error instanceof ShownSpeciesError) return null;
    throw error;
  }
}

/** `dex` with the shown-species table added when it carries none (a dex that has one is returned as it is). */
export function applyShownSpecies(dex: PublicDex | undefined, table: Readonly<Record<string, string>> | null): PublicDex | undefined {
  if (dex?.shown_species !== undefined || table === null) return dex;
  return { ...dex, shown_species: table };
}

/** The active regulation's cosmetic-forms table (form id -> base species id), or null when none is committed. */
export function activeCosmeticForms(root: string = COSMETIC_FORMS_ROOT, formatId: string | null = activeFormatId(), commit?: string): Readonly<Record<string, string>> | null {
  if (formatId === null) return null;
  try {
    return cosmeticForms(formatId, root, commit);
  } catch (error) {
    if (error instanceof CosmeticFormsError) return null;
    throw error;
  }
}

/**
 * `dex` with each cosmetic forme added to its species table as a row of its base species (`{ base }`: the interpreter and the sheet
 * layer read the species table by id, only for the id a line names, so no other id's answer moves). A species the dex already holds
 * keeps its own row, and a dex with no table gets one that lists the formes only.
 */
export function applyCosmeticForms(dex: PublicDex | undefined, table: Readonly<Record<string, string>> | null): PublicDex | undefined {
  if (table === null) return dex;
  const forms = Object.entries(table);
  if (forms.length === 0) return dex;
  const species: NonNullable<PublicDex["species"]> = {};
  for (const [id, base] of forms) species[id] = { base, types: [] };
  return { ...dex, species: { ...species, ...dex?.species } };
}

let committed: VolatileCopyDex | null | undefined;
let committedShown: Readonly<Record<string, string>> | null | undefined;
let committedForms: Readonly<Record<string, string>> | null | undefined;
const withCopy = (dex?: PublicDex): PublicDex | undefined => {
  committed ??= onlyVolatileCopy();
  committedShown ??= activeShownSpecies();
  committedForms ??= activeCosmeticForms();
  return applyCosmeticForms(applyShownSpecies(applyVolatileCopy(dex, committed), committedShown), committedForms);
};

function withDex<T extends { dex?: PublicDex }>(options: T): T {
  const dex = withCopy(options.dex);
  return dex === undefined ? options : { ...options, dex };
}

const api = createRequire(import.meta.url)("./interpreter.cjs") as PublicStateApi;

export const toId = api.toId;
export const parseLine = api.parseLine;
/**
 * The incremental reader. A `|showteam|` line (open-sheet formats, ADR-027) is handled by the sheet layer,
 * not the interpreter, which sees an inert line in its place; the sheets are attached to the snapshots.
 */
export const createInterpreter: PublicStateApi["createInterpreter"] = (options) => {
  const inner = api.createInterpreter(withDex(options));
  const tracker = new SheetTracker(options.player, withDex(options).dex);
  return {
    feed(raw) {
      if (!isShowteam(raw)) return inner.feed(raw);
      const before = inner.snapshot();
      inner.feed(PLACEHOLDER);
      return { kind: "showteam", caption: null, flagged: tracker.take(raw, before) };
    },
    snapshot: () => tracker.attach(inner.snapshot()),
    requestCount: () => inner.requestCount(),
    requests: () => inner.requests(),
  };
};

/**
 * The state after every line of one player's own channel (a flagged line is kept and listed in `flags`).
 * The engine-sent `|showteam|` lines of an open-sheet format are read by the sheet layer into a per-side
 * `sheet` part; a channel without one goes to the interpreter untouched.
 */
export function interpretChannel(player: string, lines: readonly string[], dex?: PublicDex): PublicRun {
  const used = withCopy(dex);
  if (!lines.some(isShowteam)) return api.interpretChannel(player, lines, used, false);
  const run = api.interpretChannel(player, lines.map((l) => (isShowteam(l) ? PLACEHOLDER : l)), used, false);
  const tracker = new SheetTracker(player, used);
  const flags = run.flags.slice();
  const frames = run.frames.map((frame, k) => {
    const raw = k === 0 ? undefined : (lines[k - 1] as string);
    if (raw === undefined || !isShowteam(raw)) return { ...frame, state: tracker.attach(frame.state) };
    const reason = tracker.take(raw, (run.frames[k - 1] as PublicFrame).state);
    if (reason !== null) flags.push({ index: k - 1, line: raw, reason });
    return { ...frame, line: raw, kind: "showteam", caption: null, flagged: reason, state: tracker.attach(frame.state) };
  });
  flags.sort((a, b) => a.index - b.index);
  return { frames, flags, requests: run.requests };
}

/** SHA-256 of the reader file's bytes: a change to the reader is a change to any baseline that uses it. */
export function readerSha256(): string {
  return createHash("sha256").update(readFileSync(INTERPRETER_PATH)).digest("hex");
}

export * from "./world-facts.ts";
export * from "./stay-facts.ts";
export { parseSheet, SheetError } from "./sheet.ts";
export { COSMETIC_FORMS_FILE, COSMETIC_FORMS_ROOT, type CosmeticForms, CosmeticFormsError, cosmeticForms, cosmeticFormsPath, cosmeticFormsRecord, readCosmeticForms } from "./cosmetic-forms.ts";
export { readShownSpecies, SHOWN_SPECIES_FILE, SHOWN_SPECIES_ROOT, type ShownSpecies, ShownSpeciesError, shownSpecies, shownSpeciesPath } from "./shown-species.ts";

/** The world-facts module's file path: its own file, so the reader's hash and the replay pages do not move with it. */
export const WORLD_FACTS_PATH = join(dirname(fileURLToPath(import.meta.url)), "world-facts.ts");

/** SHA-256 of the world-facts file's bytes (a part of the search identity beside `WORLD_FACTS_FORMAT`, ADR-026 section 5). */
export function worldFactsSha256(): string {
  return createHash("sha256").update(readFileSync(WORLD_FACTS_PATH)).digest("hex");
}

export * from "./history-facts.ts";
export * from "./held-facts.ts";
export * from "./set-facts.ts";

/** The history-facts module's file path: its own file, so neither the reader's hash nor the world facts' hash moves with it. */
export const HISTORY_FACTS_PATH = join(dirname(fileURLToPath(import.meta.url)), "history-facts.ts");

/** SHA-256 of the history-facts file's bytes (a part of the `probe-outcome/1` identity beside `HISTORY_FACTS_FORMAT`, ADR-022 E-22.5.3). */
export function historyFactsSha256(): string {
  return createHash("sha256").update(readFileSync(HISTORY_FACTS_PATH)).digest("hex");
}
