// The question which team the bot plays with, for a person at a terminal. It only asks and gives a checked team back: it starts no
// server and no bot, so every program that starts the bot can ask in the same words. A team of the person's own is named by its
// file alone, and is written down only when the person says so.
import { randomInt } from "node:crypto";
import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { createInterface } from "node:readline";
import type { Readable } from "node:stream";
import { type Engine, importPaste, type PokemonSet, resolveFormat, type RulesSnapshot, teamFixtures, TeamImportError, validateTeam } from "@areneon/showdown-bridge";

export interface BotTeam {
  /** As the format plays it: the validator has filled in what the text left out. */
  team: PokemonSet[];
  /** What the person is told the team is. For a team of their own never what is in it. */
  label: string;
}

/** A team made up for testing: its text may be shown. */
export interface MadeUpTeam {
  label: string;
  paste: string;
}

export interface TeamMenuOptions {
  engine: Engine;
  snapshot: RulesSnapshot;
  format: string;
  input: TeamInput;
  print(line: string): void;
  madeUp: { listed: readonly MadeUpTeam[]; random: readonly MadeUpTeam[] };
  /**
   * The folder of the person's own team files. Give it only in the owner's own terminal, never in an agent's session. Absent: no
   * file of theirs is listed, and no pasted team can be kept.
   */
  folder?: string;
  /** Why a legal team cannot be played all the same, for example a Pokémon the network does not know. */
  refuse?(team: PokemonSet[]): string | undefined;
}

/** The lines a person types. */
export interface TeamInput {
  /** The next line, or undefined when there will be none. */
  next(): Promise<string | undefined>;
  /** Whether no line comes for `ms`. */
  quiet(ms: number): Promise<boolean>;
  /** Forgets the lines that are in already. */
  drop(): void;
  close(): void;
}

/** Longer than the pause between two pieces of one paste, shorter than a person notices. */
const PASTE_PAUSE_MS = 300;

export function teamInput(from: Readable): TeamInput {
  const lines: string[] = [];
  let closed = false;
  let changed: (() => void)[] = [];
  const tell = (): void => {
    const told = changed;
    changed = [];
    for (const wake of told) wake();
  };
  const reader = createInterface({ input: from, terminal: false });
  reader.on("line", (line) => {
    lines.push(line);
    tell();
  });
  reader.on("close", () => {
    closed = true;
    tell();
  });
  const change = (): Promise<void> => new Promise((wake) => changed.push(wake));
  return {
    async next() {
      while (lines.length === 0 && !closed) await change();
      return lines.shift();
    },
    async quiet(ms) {
      if (lines.length > 0) return false;
      let timer: ReturnType<typeof setTimeout> | undefined;
      await Promise.race([change(), new Promise((done) => (timer = setTimeout(done, ms)))]);
      clearTimeout(timer);
      return lines.length === 0;
    },
    drop: () => void lines.splice(0),
    close: () => reader.close(),
  };
}

/** The made-up teams of the format in `fixtures/`: the ones written by hand are listed, the generated ones are for a random draw. */
export function madeUpTeams(engine: Engine, format: string): TeamMenuOptions["madeUp"] {
  const fixtures = teamFixtures(format);
  const listed = ["legal-synthetic.txt", "legal-opponent.txt"].map((file) => {
    const paste = fixtures.paste(file);
    return { label: `made up: ${importPaste(engine, paste).map((set) => set.species).join(", ")}`, paste };
  });
  const generated = readFileSync(join(fixtures.dir, "datasets", "fixtures-v1", "teams-dev.jsonl"), "utf8").trim().split("\n");
  return { listed, random: generated.map((line) => ({ label: "a random made-up team", paste: (JSON.parse(line) as { paste: string }).paste })) };
}

/**
 * The main checkout of the one at `repo`: a worktree names it in its `.git` file. The owner's own files lie there, whichever
 * worktree the program runs from.
 */
export function mainCheckout(repo: string): string {
  const git = join(repo, ".git");
  if (statSync(git, { throwIfNoEntry: false })?.isFile() !== true) return repo;
  const worktree = /^gitdir: (.+)$/m.exec(readFileSync(git, "utf8"))?.[1] ?? "";
  const shared = dirname(dirname(worktree));
  return basename(shared) === ".git" ? dirname(shared) : repo;
}

/** The text in the form the engine writes itself, where a copy from a page or a terminal differs only in its layout. */
const tidy = (text: string): string =>
  text
    .replace(/^\s*===.*===\s*$/gm, "")
    .replace(/^SPs:/gm, "EVs:")
    // A terminal that doubles line ends leaves an empty line inside a set.
    .replace(/\n\s*\n(?=(?:Ability|Level|Shiny|Gender|Happiness|EVs|IVs|Tera Type): |[A-Z][a-z]+ Nature|- )/g, "\n");

/** The checked team, or what is wrong with it in words for the person. */
export function readBotTeam(options: Pick<TeamMenuOptions, "engine" | "snapshot" | "format" | "refuse">, text: string): { team: PokemonSet[] } | { problems: string[] } {
  const { engine, snapshot, format } = options;
  let team: PokemonSet[];
  try {
    team = importPaste(engine, tidy(text));
  } catch (error) {
    if (!(error instanceof TeamImportError)) throw error;
    return { problems: ["This is not a team in the form that Showdown exports.", ...(error.lines.length === 0 ? [] : [`Not understood: ${error.lines.slice(0, 3).join(" / ")}`])] };
  }
  const { valid, problems } = validateTeam(engine, resolveFormat(engine, format, snapshot), team);
  if (!valid) return { problems };
  const refused = options.refuse?.(team);
  return refused === undefined ? { team } : { problems: [refused] };
}

/** The names of the person's own team files. A link or a folder is none. */
function ownFiles(folder: string | undefined): string[] {
  if (folder === undefined) return [];
  try {
    return readdirSync(folder, { withFileTypes: true }).filter((entry) => entry.isFile() && entry.name.endsWith(".txt")).map(({ name }) => name).sort();
  } catch {
    return []; // There is no such folder yet.
  }
}

/**
 * Asks which team the bot plays with until one is chosen that it can play. With `now`, Enter keeps the team it has; without, Enter
 * takes the first one. Undefined when the input has ended.
 */
export async function chooseBotTeam(options: TeamMenuOptions, now?: BotTeam): Promise<BotTeam | undefined> {
  const { print, input, madeUp, folder } = options;
  for (;;) {
    const files = ownFiles(folder);
    const listed = [
      ...madeUp.listed.map(({ label, paste }) => ({ label, text: () => paste })),
      ...files.map((name) => ({ label: `your file ${name}`, text: () => readFileSync(join(folder as string, name), "utf8") })),
    ];
    print("");
    print("Which team should the bot play with?");
    listed.forEach(({ label }, i) => print(`  ${i + 1}  ${label}`));
    print("  p  paste a team");
    print("  r  a random made-up team");
    print(`Type a number or a letter and press Enter. Enter alone: ${now === undefined ? "team 1" : `keep ${now.label}`}.`);
    const line = await input.next();
    if (line === undefined) return undefined;
    const answer = line.trim().toLowerCase();
    if (answer === "" && now !== undefined) return now;
    let chosen: { label: string; text: string; pasted?: true } | undefined;
    if (answer === "p") {
      const text = await pasted(options);
      if (text === undefined) return undefined;
      if (text === "") continue;
      chosen = { label: "the team you pasted", text, pasted: true };
    } else if (answer === "r") {
      const drawn = madeUp.random[randomInt(madeUp.random.length)] as MadeUpTeam;
      chosen = { label: drawn.label, text: drawn.paste };
    } else {
      const entry = /^\d+$/.test(answer) || answer === "" ? listed[Number(answer || "1") - 1] : undefined;
      if (entry === undefined) {
        print(`There is no choice "${line.trim().slice(0, 20)}".`);
        continue;
      }
      try {
        chosen = { label: entry.label, text: entry.text() };
      } catch {
        print("That file cannot be read.");
        continue;
      }
    }
    const read = readBotTeam(options, chosen.text);
    if ("problems" in read) {
      print("The bot cannot play with this team:");
      for (const problem of read.problems) print(`  - ${problem}`);
      continue;
    }
    const label = chosen.pasted === true && folder !== undefined ? await keep(options, folder, chosen.text) : chosen.label;
    return { team: read.team, label: label ?? chosen.label };
  }
}

/** The text of a pasted team; empty when the person goes back, undefined when the input has ended. */
async function pasted({ print, input }: TeamMenuOptions): Promise<string | undefined> {
  print("Paste the team as Showdown exports it, then press Enter on an empty line. To go back, type back.");
  const lines: string[] = [];
  for (;;) {
    const line = await input.next();
    if (line === undefined) return undefined;
    const word = line.trim().toLowerCase();
    if (word === "back") return "";
    if (word === "done") return lines.join("\n");
    lines.push(line);
    // An empty line stands between two Pokémon as well: it is the end only if nothing follows it.
    if (word === "" && lines.some((each) => each.trim() !== "") && (await input.quiet(PASTE_PAUSE_MS))) return lines.join("\n");
  }
}

/** Offers to keep a pasted team. Gives its label if it is kept. */
async function keep({ print, input }: TeamMenuOptions, folder: string, text: string): Promise<string | undefined> {
  input.drop();
  print("The bot can play with this team. To keep it for next time, type a name for it. Enter alone: do not keep it.");
  for (;;) {
    const name = (await input.next())?.trim() ?? "";
    if (name === "") return undefined;
    if (!/^[\p{L}\p{N}][\p{L}\p{N} _-]{0,39}$/u.test(name)) {
      print("Use letters, digits, spaces, - and _ only, at most 40. Another name, or Enter alone:");
      continue;
    }
    try {
      mkdirSync(folder, { recursive: true, mode: 0o700 });
      writeFileSync(join(folder, `${name}.txt`), `${text.trim()}\n`, { mode: 0o600, flag: "wx" });
    } catch (error) {
      print((error as NodeJS.ErrnoException).code === "EEXIST" ? "There is a team of this name already. Another name, or Enter alone:" : "The team could not be kept. Another name, or Enter alone:");
      continue;
    }
    print(`Kept on this computer as ${name}.txt.`);
    return `your file ${name}.txt`;
  }
}

/** Which team the bot has, and how to change it. */
export const teamStatus = (now: BotTeam, changeable = true): string => `The bot's team: ${now.label}.${changeable ? " To change it, type t and press Enter." : ""}`;

/**
 * Reads the terminal while the bot runs, until the input ends: `t` opens the menu. `asking` wraps the menu, so that the caller can
 * hold its own output back meanwhile. `state.now` is what the next battle is played with.
 */
export async function changeTeamOnRequest(options: TeamMenuOptions, state: { now: BotTeam }, asking: <T>(menu: () => Promise<T>) => Promise<T> = (menu) => menu()): Promise<void> {
  for (;;) {
    const line = await options.input.next();
    if (line === undefined) return;
    const word = line.trim().toLowerCase();
    if (word === "") continue;
    if (word !== "t") {
      options.print(teamStatus(state.now));
      continue;
    }
    await asking(async () => {
      const chosen = await chooseBotTeam(options, state.now);
      if (chosen === undefined) return;
      state.now = chosen;
      options.print(`${teamStatus(chosen)} It counts from the next battle you start.`);
    });
  }
}
