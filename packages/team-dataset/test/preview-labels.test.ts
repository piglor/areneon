import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { keptBack, type LabelDesign, labelSeed, type MatchDesign, matchSeed, type QueryDesign, readLabelDesign, readMatchDesign, readQueryDesign } from "../src/preview-labels/designs.ts";
import { type LaneOptions, runLabels, runMatches, runQueries } from "../src/preview-labels/run.ts";
import { readArguments } from "../src/preview-practice/command.ts";
import { type BaseDesign, decisionStream, practiceSeed, scoringSeed, viewSeed } from "../src/preview-practice/design.ts";
import type { GameScore } from "../src/preview-practice/games.ts";
import type { Ask, Job } from "../src/preview-practice/jobs.ts";
import { smallDesign } from "./preview-practice-support.ts";

const { schema_version, key, format_id, showdown_commit, pair, halves, earlier_teams } = smallDesign();
const base: BaseDesign = {
  ...{ schema_version, key, format_id, showdown_commit, pair, halves, earlier_teams },
  matchups: Array.from({ length: 8 }, (_, k) => ({ half: k % 2 === 0 ? "uniform" : "role-set", own: `own-${k}`, foe: `foe-${k}`, seat: k % 4 < 2 ? "p1" : "p2" })),
};
const labels: LabelDesign = { ...base, choices: { network: 1, random: 1 }, kept_back_every: 2 };
const queries: QueryDesign = { ...base, queries: [{ id: "full-0", matchup: 0 }, { id: "blind-0", matchup: 0, six: ["A", "B"] }] };
const matches: MatchDesign = { ...base, opponent_pair: { ...pair, sample_policy_id: "policy:other" } };

/** Answers from nothing; a score may be changed per game. */
async function run<D extends BaseDesign>(play: (o: LaneOptions<D>) => Promise<void>, design: D, finished: string[] = [], change: (job: Job) => Partial<GameScore> = () => ({}), units?: number) {
  const asked: Job[] = [];
  const lines: string[] = [];
  const progress: [number, number][] = [];
  const ask = (job: Job): Promise<unknown> => {
    asked.push(job);
    if (job.kind === "choices") {
      const { seat } = design.matchups[job.matchup] as BaseDesign["matchups"][number];
      const choices = ["1234", "5612"].map((order) => ({ order, source: "network", prior_ppm: 1 }));
      return Promise.resolve({ teams: { view: { seat, team: ["ours"], channel: ["shown"] }, foe: ["hidden sets"] }, choices });
    }
    if (job.kind === "query") return Promise.resolve({ asked: job.six ?? "the real six" });
    return Promise.resolve({ score2: 2, own_order: job.kind === "game" ? job.game.order : "1234", foe_order: "4321", turns: 3, ...change(job) });
  };
  await play({ design, ask: ask as Ask, processes: 3, ...(units === undefined ? {} : { units }), finished, line: (text) => lines.push(text), progress: (...at) => progress.push(at) });
  return { asked, lines, rows: lines.map((text) => JSON.parse(text) as Record<string, unknown> & { id: string }), progress };
}

describe("label games", () => {
  it("play every choice once on the matchup's one seed and write our view, choices and results", async () => {
    const { rows, asked, progress } = await run(runLabels, labels);
    expect(rows.map((r) => r.id).sort()).toEqual(base.matchups.map((_, m) => `label-${m}`));
    const games = asked.flatMap((job) => (job.kind === "game" ? [job.game] : []));
    expect(games).toHaveLength(16);
    expect(new Set(games.map((g) => g.seed)).size).toBe(8);
    expect(progress.at(-1)).toEqual([16, 16]);
    expect(rows.find((r) => r.id === "label-0")).toEqual({ id: "label-0", half: "uniform", kept_back: false, view: { seat: "p1", team: ["ours"], channel: ["shown"] }, choices: expect.any(Array), scores: [2, 2], failed: [false, false] });
  });

  it("a line holds nothing of the opponent's sets or of what it chose", async () => {
    const { lines } = await run(runLabels, labels);
    const leaks = (text: string): boolean => /hidden sets|4321|foe-/.test(text);
    expect(lines.some(leaks)).toBe(false);
    expect(leaks(JSON.stringify({ ...JSON.parse(lines[0] as string), foe_order: "4321" }))).toBe(true); // the check does see a leak
  });

  it("go on after a stop without playing a game twice", async () => {
    const { lines } = await run(runLabels, labels);
    const { rows, asked, progress } = await run(runLabels, labels, lines.slice(0, 5));
    expect(rows).toHaveLength(3);
    expect(asked.filter((job) => job.kind === "game")).toHaveLength(6);
    expect(progress[0]).toEqual([12, 16]);
  });

  it("stop after the first so many matchups when asked to, and go on later", async () => {
    const first = await run(runLabels, labels, [], undefined, 3);
    expect(first.rows.map((r) => r.id).sort()).toEqual(["label-0", "label-1", "label-2"]);
    expect(first.progress.at(-1)).toEqual([6, 6]);
    const { rows } = await run(runLabels, labels, first.lines);
    expect(rows).toHaveLength(5);
  });

  it("mark a game lost to a failure of the policy, and refuse an order not played or an opponent that reacts", async () => {
    const { rows } = await run(runLabels, labels, [], (job) => (job.kind === "game" && job.game.order === "5612" ? { forfeit: "own", score2: 0 } : {}));
    expect(rows[0]).toMatchObject({ scores: [2, 0], failed: [false, true] });
    const broken = await run(runLabels, labels, [], (job) => (job.kind === "game" && job.game.order === "1234" ? { incident: "invalid_team", own_order: "", foe_order: "", score2: 0 } : {}));
    expect(broken.rows[0]).toMatchObject({ failed: [true, false] });
    await expect(run(runLabels, labels, [], () => ({ own_order: "6543" }))).rejects.toThrow(/not the one played/);
    await expect(run(runLabels, labels, [], (job) => (job.kind === "game" ? { foe_order: job.game.order as string } : {}))).rejects.toThrow(/changed with our choice/);
  });

  it("keep back whole matchups, the same share of each half", () => {
    const kept = base.matchups.map((_, m) => keptBack(labels, m));
    expect(kept).toEqual([false, false, true, true, false, false, true, true]);
  });
});

describe("queries and matches", () => {
  it("write one line per query, with the stand-in six where one is named", async () => {
    const { rows } = await run(runQueries, queries);
    expect(rows).toEqual([{ id: "full-0", query: { asked: "the real six" } }, { id: "blind-0", query: { asked: ["A", "B"] } }]);
  });

  it("play every matchup of a match twice, once with the pairs exchanged", async () => {
    const { rows, asked } = await run(runMatches, matches, [], (job) => (job.kind === "match" && job.exchanged ? { score2: 0, forfeit: "foe" } : {}));
    expect(rows).toHaveLength(8);
    expect(rows[0]).toEqual({ id: "match-0", half: "uniform", scores: [2, 0], forfeits: 1, incidents: 0 });
    expect(asked.filter((job) => job.kind === "match" && job.matchup === 0)).toHaveLength(2);
  });
});

describe("the designs", () => {
  it("give every kind of game seeds of its own", () => {
    const seeds = Array.from({ length: 50 }, (_, m) => [labelSeed(key, m), matchSeed(key, m), viewSeed(key, m), scoringSeed(key, m, 0), practiceSeed(decisionStream(key, m), 0)]).flat();
    expect(new Set([...seeds, matchSeed("another", 0)]).size).toBe(251);
  });

  it("are refused when they could not be played as written", () => {
    expect(readLabelDesign(labels)).toBe(labels);
    expect(() => readLabelDesign({ ...labels, choices: { network: 0, random: 4 } })).toThrow(/choices/);
    expect(() => readLabelDesign({ ...labels, kept_back_every: 1 })).toThrow(/trained on/);
    expect(() => readLabelDesign({ ...labels, earlier_teams: ["own-3"] })).toThrow(/earlier test/);
    const again = { ...queries, matchups: [base.matchups[0], base.matchups[0]] };
    expect(readQueryDesign(again)).toBe(again); // the finished test's teams each meet several opponents
    expect(() => readQueryDesign({ ...queries, queries: [{ id: "x", matchup: 9 }] })).toThrow(/names no matchup/);
    expect(() => readQueryDesign({ ...queries, queries: [queries.queries[0], queries.queries[0]] })).toThrow(/share an id/);
    expect(readMatchDesign(matches)).toBe(matches);
    expect(() => readMatchDesign(base)).toThrow(/needs an opponent pair/);
    expect(() => readMatchDesign({ ...matches, opponent_pair: pair })).toThrow(/against itself/);
  });

  it("are chosen on the command line", () => {
    const dir = mkdtempSync(join(tmpdir(), "areneon-labels-"));
    const file = join(dir, "d.json");
    writeFileSync(file, JSON.stringify(labels));
    const argv = ["--design", file, "--run-dir", "r", "--datasets", "d", "--python", "p", "--out", "o"];
    expect(readArguments([...argv, "--kind", "labels"]).design).toEqual(labels);
    expect(readArguments([...argv, "--kind", "labels", "--units", "4"]).units).toBe(4);
    expect(() => readArguments([...argv, "--kind", "labels", "--units", "0"])).toThrow(/--units/);
    expect(() => readArguments([...argv, "--kind", "matches"])).toThrow(/opponent pair/);
    expect(() => readArguments([...argv, "--kind", "other"])).toThrow(/one of practice, labels/);
    rmSync(dir, { recursive: true });
  });
});
