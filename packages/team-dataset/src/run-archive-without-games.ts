// Storing a run without its games: the decisions, the Episodes and the records of refused games stay on the machine
// (`holdsGames`). The index of each generation names them with their hashes, of one without games too, and the pull writes that list beside the rebuilt run, where the
// loop reads which files may be missing (`areneon_ml.loop.left_out`). Nothing else may be.
//
// It is a rule of the run and not of one command: the note `<run-dir>.push/without-games.json` says so to every later push from this
// directory, the one of `release` included, and a pull writes it on the next machine.
//
// What such a push takes is a fixed list. A file of a generation that is neither on it nor one that holds games ends the push: it is
// not known what it holds.

import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { ARCHIVED_RUN_CONFIG, generationName, holdsGames, type RunArchiveIndex } from "@areneon/showdown-bridge";
import { parse, RunArchiveError } from "./run-archive.ts";

const NOTE = "without-games.json";
const noteFile = (runDir: string): string => join(`${runDir}.push`, NOTE);

/** Whether this run is stored without its games. */
export const isWithoutGames = (runDir: string): boolean => existsSync(noteFile(runDir));

/** From now on this run is stored without its games. */
export function noteWithoutGames(runDir: string): void {
  mkdirSync(`${runDir}.push`, { recursive: true });
  writeFileSync(noteFile(runDir), '{"format":"run-without-games/1"}\n', { flush: true });
}

/** The same for a run at its first push: refused when the run reads games again, or has been stored with them. */
export function chooseWithoutGames(runDir: string, confirmed: boolean): void {
  if (isWithoutGames(runDir)) return;
  const { ppo } = parse(join(runDir, ARCHIVED_RUN_CONFIG)) as { ppo?: { search_distill?: unknown } };
  if (ppo?.search_distill !== undefined) throw new RunArchiveError("games_needed");
  if (confirmed) throw new RunArchiveError("games_rule_changed");
  noteWithoutGames(runDir);
}

/** The files of a generation that hold no games. A new one is added here once it is known what is in it. */
const KNOWN = /^(?:manifest|generation|training-set|train-report|team-set|training-teams|plan|league-run|learner-path|native-ledger-delta|native-history|served-weights|inference-env|environment-change|learner-[0-9]+|records\/(?:battle|preview))\.json$|^learner-[0-9]+\.safetensors$|^backend-events\.jsonl$/;

/** Split the files of a generation, by their paths in its directory, into those that are stored and those that stay. */
export function splitGames(names: readonly string[]): { stored: string[]; games: string[] } {
  const games = names.filter(holdsGames);
  const stored = names.filter((name) => !holdsGames(name));
  if (!stored.every((name) => KNOWN.test(name))) throw new RunArchiveError("games_file_unknown");
  return { stored, games };
}

type RefusedCounts = NonNullable<RunArchiveIndex["left_out"]>["refused_games"];

/** The games with a record in a generation, by cause, each once: as `areneon_ml.loop.refused_games` counts them. */
export function countRefused(generationDir: string): RefusedCounts {
  const dir = join(generationDir, "refused-games");
  const games = { candidate_list: new Set<number>(), refused_choice: new Set<number>() };
  for (const name of existsSync(dir) ? readdirSync(dir).filter((file) => file.endsWith(".json")) : []) {
    const { cause, game } = JSON.parse(readFileSync(join(dir, name), "utf8")) as { cause: string; game: number };
    if (cause === "candidate_list" || cause === "refused_choice") games[cause].add(game);
  }
  return { refused_choice: games.refused_choice.size, wrong_list: games.candidate_list.size };
}

export const leftOutFile = (runDir: string): string => `${runDir}.left-out.json`;

/** Write the list of what a rebuilt run lacks, for the loop: every generation that was stored without its games. */
export function writeLeftOut(path: string, indexes: readonly RunArchiveIndex[]): void {
  const generations = Object.fromEntries(
    indexes.flatMap(({ generation, left_out: left }) => {
      if (left === undefined) return [];
      const own = `generations/${generationName(generation)}/`.length;
      return [[String(generation), { files: Object.fromEntries(left.files.map((file) => [file.path.slice(own), file.sha256])), refused_games: left.refused_games }]];
    }),
  );
  writeFileSync(`${path}.partial`, `${JSON.stringify({ format: "run-left-out/1", generations })}\n`, { flush: true });
  renameSync(`${path}.partial`, path);
}
