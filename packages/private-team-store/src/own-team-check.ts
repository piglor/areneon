// The check of the owner's own team files: can each be read, do the pinned engine's rules allow it, are
// its Stat Points spent, and which files are the same team or nearly the same line-up. The engine alone decides
// what is allowed. To say WHICH part of a Pokemon is refused, the engine is asked again with that part changed: the
// part whose change alone makes the Pokemon allowed is the one named. The result holds file, Pokemon and
// line numbers and fixed codes, never a word of a team.

import { canonicalTeamHash, type Engine, importPaste, type PokemonSet, type ResolvedFormat, TeamImportError, validateTeam } from "@areneon/showdown-bridge";
import { type LineUp, lineUp, nearCopyGroups, pointsOf } from "@areneon/team-dataset";
import { ImportPlanError } from "./import-error.ts";
import { parseStagedFile, type StagedFile } from "./staged-file.ts";

/** A Pokemon with fewer Stat Points than this counts as unfinished; two teams that share this many species are near copies. */
export const OWN_TEAM_RULES = { min_points: 64, shared_species: 5 } as const;

export const OWN_TEAM_PROBLEMS = {
  header: "the first line starts with # but is not a header this tool knows; delete the line",
  comment: "a line starts with #; delete the line",
  title_line: "this is a title line (=== ... ===); keep one team in a file and delete the line",
  points_label: "write the Stat Points on a line that starts with EVs:",
  line_not_read: "this line is not written the way Showdown exports it",
  not_a_team: "the file cannot be read as one team; look for a missing or an extra empty line between two Pokemon",
  team_size: "the team has too few or too many Pokemon",
  same_species: "the same Pokemon is in the team more than once",
  same_item: "two or more Pokemon hold the same item",
  nickname: "the nickname is not allowed",
  item: "the item is not allowed",
  ability: "the ability is not allowed",
  moves: "a move is not allowed, or there are too many moves",
  points: "the Stat Points are not allowed: too many in one stat or in total, or none at all",
  pokemon: "the Pokemon is not allowed in this format, or more than one part of it is wrong",
  other_rule: "the team breaks another rule of the format",
  points_missing: `fewer than ${OWN_TEAM_RULES.min_points} Stat Points are spent`,
  repeated: "the same team is already in an earlier file",
} as const;
export type OwnTeamProblemCode = keyof typeof OWN_TEAM_PROBLEMS;

export interface OwnTeamProblem {
  readonly code: OwnTeamProblemCode;
  /** The 1-based Pokemon at fault, when one is. */
  readonly pokemon?: number;
  /** The 1-based line of the file, when one is at fault. */
  readonly line?: number;
  /** The 1-based earlier file that holds the same team. */
  readonly file?: number;
}

export interface OwnTeamsReport {
  /** One entry per file, in the order given; an empty list is a ready team. */
  readonly files: readonly (readonly OwnTeamProblem[])[];
  readonly ready: number;
  /** Groups of two or more ready files (1-based) whose line-ups are near copies, directly or through each other. */
  readonly alike: readonly (readonly number[])[];
  /** Ready files, counting each group of near copies once. */
  readonly line_ups: number;
}

const readProblem = (error: unknown, text: string): OwnTeamProblem => {
  if (error instanceof ImportPlanError) return error.code === "header_malformed" ? { code: "header", line: 1 } : { code: "comment", line: text.split(/\r\n?|\n/).findIndex((l, i) => i > 0 && l.trimStart().startsWith("#")) + 1 };
  const refused = error instanceof TeamImportError ? (error.lines[0] ?? /^\s*===.*$/m.exec(text)?.[0].trim()) : undefined;
  if (refused === undefined) return { code: "not_a_team" };
  const line = text.split(/\r\n?|\n/).findIndex((l) => l.trim() === refused.trim()) + 1;
  const code = refused.startsWith("===") ? "title_line" : /^(SPs|Stat Points)\s*:/i.test(refused) ? "points_label" : "line_not_read";
  return line === 0 ? { code } : { code, line };
};

/** Ask the engine about each Pokemon alone, and about each changed copy of a refused one. */
function pokemonProblem(engine: Engine, format: ResolvedFormat, set: PokemonSet): OwnTeamProblemCode | null {
  const validator = engine.sim.TeamValidator.get(format.formatId);
  const allowed = (change: Partial<PokemonSet>): boolean => validator.validateSet(structuredClone({ ...set, ...change }), {}) === null;
  if (allowed({})) return null;
  const species = engine.sim.Dex.mod(engine.sim.Dex.formats.get(format.formatId).mod).species.get(set.species) as { name: string; abilities?: Record<string, string> };
  if (allowed({ name: species.name })) return "nickname";
  if (allowed({ item: "" })) return "item";
  if (allowed({ evs: { hp: 1, atk: 0, def: 0, spa: 0, spd: 0, spe: 0 } })) return "points";
  if (set.moves.some((_, i) => allowed({ moves: set.moves.filter((_move, k) => k !== i) }))) return "moves";
  if (Object.values(species.abilities ?? {}).some((ability) => allowed({ ability }))) return "ability";
  return "pokemon";
}

function ruleProblems(engine: Engine, format: ResolvedFormat, sets: readonly PokemonSet[]): OwnTeamProblem[] {
  const verdict = validateTeam(engine, format, structuredClone([...sets]));
  if (verdict.valid) return [];
  const alone = sets.flatMap((set, i): OwnTeamProblem[] => {
    const code = pokemonProblem(engine, format, set);
    return code === null ? [] : [{ code, pokemon: i + 1 }];
  });
  // The rules about the team as a whole, by the fixed beginning of the engine's own sentence (which holds no team content).
  const says = (sentence: RegExp): boolean => verdict.problems.some((problem) => sentence.test(problem));
  const whole: OwnTeamProblem[] = [];
  if (says(/^You (must bring at least|may only bring up to) /)) whole.push({ code: "team_size" });
  if (says(/^You are limited to one of each Pokemon by Species Clause/)) whole.push({ code: "same_species" });
  if (says(/^You are limited to \d+ of each item by Item Clause/)) whole.push({ code: "same_item" });
  return whole.length + alone.length > 0 ? [...whole, ...alone] : [{ code: "other_rule" }];
}

/** Check the files, in the order given. Reads nothing and prints nothing. */
export function checkOwnTeams(engine: Engine, format: ResolvedFormat, files: readonly StagedFile[]): OwnTeamsReport {
  const mod = engine.sim.Dex.formats.get(format.formatId).mod;
  const first = new Map<string, number>();
  const ready: { file: number; lineUp: LineUp }[] = [];
  const problems = files.map(({ text }, i): OwnTeamProblem[] => {
    let sets: PokemonSet[];
    try {
      sets = importPaste(engine, parseStagedFile(text, i + 1).paste);
    } catch (error) {
      return [readProblem(error, text)];
    }
    const found = ruleProblems(engine, format, sets);
    sets.forEach((set, k) => {
      if (pointsOf(set) < OWN_TEAM_RULES.min_points && !found.some((p) => p.pokemon === k + 1)) found.push({ code: "points_missing", pokemon: k + 1 });
    });
    const hash = canonicalTeamHash(sets);
    const earlier = first.get(hash);
    if (earlier === undefined) first.set(hash, i + 1);
    else found.push({ code: "repeated", file: earlier });
    if (found.length === 0) ready.push({ file: i + 1, lineUp: lineUp(engine, mod, sets) });
    return found;
  });
  const groups = nearCopyGroups(ready.map((team) => team.lineUp), OWN_TEAM_RULES.shared_species);
  return {
    files: problems,
    ready: ready.length,
    alike: groups.filter((group) => group.length > 1).map((group) => group.map((i) => (ready[i] as { file: number }).file)),
    line_ups: groups.length,
  };
}

const count = (n: number, one: string, many = `${one}s`): string => `${n} ${n === 1 ? one : many}`;

/** The report in plain words, one string a line. */
export function reportLines(report: OwnTeamsReport): string[] {
  const lines = [`Checked ${count(report.files.length, "file")}: ${report.ready} ready, ${report.files.length - report.ready} to fix.`];
  report.files.forEach((problems, i) => {
    for (const { code, pokemon, line, file } of problems) {
      const where = [`File ${i + 1}`, ...(pokemon === undefined ? [] : [`Pokemon ${pokemon}`]), ...(line === undefined ? [] : [`line ${line}`])].join(", ");
      lines.push(`  ${where}: ${OWN_TEAM_PROBLEMS[code]}${file === undefined ? "" : ` (file ${file})`}.`);
    }
  });
  lines.push(`Different line-ups among the ready teams: ${report.line_ups}.`);
  for (const group of report.alike) {
    lines.push(`  Files ${group.join(", ")} are alike (${OWN_TEAM_RULES.shared_species} or more of the same Pokemon); they count as one line-up.`);
  }
  if (report.files.length > 0) lines.push("Files are numbered in name order. To see which file is number 12, run this in the folder with the teams: LC_ALL=C ls *.txt | sed -n 12p");
  return lines;
}
