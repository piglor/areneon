// What the practice tests share: a small design on the committed fixture dataset and made-up answers for a run with no engine.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { DATASETS_DIR } from "../src/fixtures.ts";
import type { Decision } from "../src/preview-practice/decision.ts";
import type { PracticeDesign } from "../src/preview-practice/design.ts";
import type { GameJob, GameScore } from "../src/preview-practice/games.ts";
import type { Ask, HiddenCheck, Job } from "../src/preview-practice/jobs.ts";
import { FORMAT } from "./support.ts";

export const DATASETS = DATASETS_DIR(FORMAT);
export const HASHES = readFileSync(join(DATASETS, "fixtures-v1/teams-validation.jsonl"), "utf8")
  .trim()
  .split("\n")
  .map((line) => JSON.parse(line) as { canonical_team_hash: string; paste: string })
  .filter((team) => !team.paste.includes("Ability: Illusion"))
  .map((team) => team.canonical_team_hash);

export const smallDesign = (change: Partial<PracticeDesign> = {}, games: Partial<PracticeDesign["games"]> = {}): PracticeDesign => ({
  schema_version: 1,
  key: "test/1",
  format_id: FORMAT,
  showdown_commit: "0".repeat(40),
  pair: { preview: "1".repeat(64), battle: "2".repeat(64), sample_policy_id: "policy:x", encoder_version: "enc" },
  halves: [
    { half: "uniform", dataset_id: "fixtures-v1", dataset_hash: "3".repeat(64), prior: "generator-matched" },
    { half: "role-set", dataset_id: "fixtures-v1", dataset_hash: "3".repeat(64), prior: "role-sets" },
  ],
  games: { network_choices: 4, random_choices: 4, rounds: 2, scoring: 1, network_scoring: 2, draw_limit: 6, ...games },
  timed_decisions: 1,
  fallback_limit: 1,
  earlier_teams: [],
  matchups: [
    { half: "uniform", own: HASHES[0] as string, foe: HASHES[1] as string, seat: "p1" },
    { half: "role-set", own: HASHES[2] as string, foe: HASHES[3] as string, seat: "p2" },
  ],
  ...change,
});

export interface Fakes {
  opponents?: (matchup: number) => number;
  hidden?: HiddenCheck;
  score?: (game: GameJob) => Partial<GameScore>;
}

/** Answers every job at once, without an engine; `asked` collects the jobs. */
export function fakeAsk(design: PracticeDesign, fakes: Fakes = {}): { ask: Ask; asked: Job[] } {
  const asked: Job[] = [];
  const ask = (job: Job): Promise<unknown> => {
    asked.push(job);
    if (job.kind === "teams") {
      const { seat, own, foe } = design.matchups[job.matchup] as PracticeDesign["matchups"][number];
      return Promise.resolve({ view: { seat, team: [{ species: own }], channel: [`|poke|p1|${job.matchup}|`] }, foe: [{ species: foe }] });
    }
    if (job.kind === "decide") {
      const count = fakes.opponents?.(job.matchup) ?? design.games.rounds;
      const choices = ["1234", "1235", "1236", "1245", "3456", "3465", "4512", "5612"].map((order, k) => ({ order, source: k < 4 ? "network" : "random", prior_ppm: 1 }));
      return Promise.resolve({ choices, opponents: Array.from({ length: count }, (_, k) => [{ species: `guess-${k}` }]), draws: { asked: count, refused: {}, invalid: 0 } } as unknown as Decision);
    }
    if (job.kind === "hidden-check") return Promise.resolve(fakes.hidden ?? "same");
    if (job.kind !== "game") throw new Error(`no made-up answer for ${job.kind}`);
    return Promise.resolve({ score2: 2, own_order: job.game.order ?? "1234", foe_order: "4321", turns: 5, ...fakes.score?.(job.game) });
  };
  return { ask: ask as Ask, asked };
}
