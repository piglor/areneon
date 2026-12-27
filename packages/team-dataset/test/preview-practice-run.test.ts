import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { EXIT_STOPPED, type Host, practiceMain, readArguments, servePractice } from "../src/preview-practice/command.ts";
import { digest, type PracticeDesign, PracticeError, practiceSeed, decisionStream } from "../src/preview-practice/design.ts";
import type { GameJob, GameScore } from "../src/preview-practice/games.ts";
import type { Ask, Job } from "../src/preview-practice/jobs.ts";
import { openOutput } from "../src/preview-practice/output.ts";
import { type Child, type Reply, startProcesses } from "../src/preview-practice/processes.ts";
import { keptChoices, plannedGames, runPractice } from "../src/preview-practice/run.ts";
import type { Setup } from "../src/preview-practice/setup.ts";
import { type Fakes, fakeAsk, smallDesign } from "./preview-practice-support.ts";

const design = smallDesign();
type Row = Record<string, unknown> & { id: string };

async function run(from: PracticeDesign, fakes: Fakes = {}, finished: string[] = []): Promise<{ rows: Row[]; lines: string[]; asked: Job[]; done: number }> {
  const { ask, asked } = fakeAsk(from, fakes);
  const lines: string[] = [];
  let clock = 0;
  let done = 0;
  await runPractice({ design: from, ask, processes: 2, finished, machine: "here", line: (text) => lines.push(text), progress: (n) => (done = n), now: () => (clock += 10) });
  return { rows: lines.map((text) => JSON.parse(text) as Row), lines, asked, done };
}
const games = (asked: Job[]) => asked.flatMap((job) => (job.kind === "game" ? [job] : []));

describe("runPractice", () => {
  it("plays every unit once: practice against the guesses, scoring against the real opponent", async () => {
    const { rows, asked, done } = await run(design);
    expect(rows.map((r) => r.id).sort()).toEqual(["decision-0", "decision-1", "practice-0-0", "practice-0-1", "practice-1-0", "practice-1-1", "scoring-0-0", "scoring-1-0"]);
    expect(done).toBe(plannedGames(design));
    const played = games(asked);
    expect(played).toHaveLength(2 * (8 * 3 + 2));
    const real = played.filter((job) => (job.game.foe[0]?.species as string).length === 64);
    expect(real).toHaveLength(2 * (8 + 2));
    expect(real.filter((job) => job.game.order === null)).toHaveLength(4);
    const practiceSeeds = new Set(played.filter((job) => !real.includes(job)).map((job) => job.game.seed));
    expect(practiceSeeds.size).toBe(4);
    expect(real.some((job) => practiceSeeds.has(job.game.seed))).toBe(false);
    // the network's first scoring game shares the choices' seed, its second has one of its own
    expect(new Set(real.filter((job) => job.half === "uniform").map((job) => job.game.seed)).size).toBe(2);
    expect(rows.find((r) => r.id === "decision-0")?.timing).toEqual({ machine: "here", processes: 2, decide_ms: 10, round_ms: [20, 30] });
    expect(rows.find((r) => r.id === "decision-1")?.timing).toBeUndefined();
    expect(rows.find((r) => r.id === "scoring-0-0")).toMatchObject({ scores: Array(8).fill(2), foe_order: "4321", forfeits: [], network: [{ score: 2, order: "1234" }, { score: 2, order: "1234" }] });
  });

  it("goes on after a stop without deciding or playing anything again", async () => {
    const { lines } = await run(design);
    const kept = lines.filter((text) => !text.includes('"scoring-1-0"') && !text.includes('"practice-0-1"'));
    const { rows, asked, done } = await run(design, {}, kept);
    expect(rows.map((r) => r.id).sort()).toEqual(["practice-0-1", "scoring-1-0"]);
    expect(asked.every((job) => job.kind === "game")).toBe(true);
    expect(done).toBe(plannedGames(design));
  });

  it("a decision whose opponents could not be drawn plays its scoring games only", async () => {
    const { rows } = await run(design, { opponents: (m) => (m === 0 ? 1 : 2), hidden: "unavailable" });
    expect(rows.filter((r) => r.id.startsWith("practice-0"))).toHaveLength(0);
    expect(rows.some((r) => r.id === "scoring-0-0")).toBe(true);
    expect(rows.find((r) => r.id === "decision-0")?.timing).toMatchObject({ round_ms: [] });
  });

  it("stops when more decisions fall back than the design allows, and again on the same lines", async () => {
    await expect(run(design, { opponents: () => 0 })).rejects.toThrow(/2 decisions fell back, more than 1/);
    const lost: Fakes = { score: (game) => ((game.foe[0]?.species as string).startsWith("guess") ? { forfeit: "own" } : {}) };
    await expect(run(design, lost)).rejects.toThrow(/fell back/);
    const { lines } = await run({ ...design, fallback_limit: 2 }, lost);
    await expect(run(design, {}, lines)).rejects.toThrow(/fell back/);
  });

  it("counts the network's own failures in scoring games", async () => {
    const { rows } = await run(design, { score: (game) => (game.order === null ? { forfeit: "foe" } : {}) });
    expect(rows.find((r) => r.id === "scoring-0-0")?.forfeits).toEqual(["foe", "foe"]);
  });

  it("a game that cannot be finished is written down and does not stop the run", async () => {
    const incident = { incident: "policy_protocol", own_order: "", foe_order: "", score2: 0 } as const;
    const scoring = await run(design, { score: (game) => (game.order === null || game.order === "1235" ? ((game.foe[0]?.species as string).startsWith("guess") ? {} : incident) : {}) });
    const row = scoring.rows.find((r) => r.id === "scoring-0-0") as Row;
    expect(row).toMatchObject({ incidents: Array(3).fill("policy_protocol"), foe_order: "4321", forfeits: [] });
    expect(scoring.done).toBe(plannedGames(design));
    // In practice it makes the decision fall back.
    const practice: Fakes = { score: (game) => ((game.foe[0]?.species as string).startsWith("guess") ? incident : {}) };
    await expect(run(design, practice)).rejects.toThrow(/fell back/);
    const { rows } = await run({ ...design, fallback_limit: 2 }, practice);
    expect(rows.find((r) => r.id === "practice-0-0")).toMatchObject({ foe_order: "", incidents: Array(8).fill("policy_protocol") });
  });

  it("refuses a decision that changes with the opponent's hidden sets, and an opponent that reacts to our choice", async () => {
    await expect(run(design, { hidden: "changed" })).rejects.toThrow(/hidden sets/);
    await expect(run(design, { score: (game) => ({ foe_order: game.order ?? "4321" }) })).rejects.toThrow(/changed with our choice/);
    await expect(run(design, { score: () => ({ own_order: "6543" }) })).rejects.toThrow(/not the one played/);
  });
});

/** Results that depend on the battle and our choice only, so that a full and a scheduled run see the same games. */
const byGame = (game: GameJob): Partial<GameScore> => ({ score2: (Number.parseInt(digest([game.seed, game.order]).slice(0, 6), 16) % 3) as 0 | 1 | 2 });
const SCHEDULE = [{ rounds: 2, choices: 8 }, { rounds: 1, choices: 4 }, { rounds: 3, choices: 2 }];
const FULL = { rounds: 6, draw_limit: 8, scoring: 2, network_scoring: 4 };
const scheduled = smallDesign({}, { ...FULL, schedule: SCHEDULE });
const practiceRows = (rows: Row[]) => rows.filter((r) => r.id.startsWith("practice-")).sort((a, b) => a.id.localeCompare(b.id));

describe("a schedule that drops weak choices", () => {
  it("is not needed: a design without one gives the bytes it always gave", async () => {
    const plain = smallDesign({}, { rounds: 4, draw_limit: 8 });
    const { lines } = await run(plain, { score: (game) => ({ score2: (Number.parseInt(game.seed.slice(-1), 16) % 3) as 0 | 1 | 2 }) });
    expect(createHash("sha256").update(lines.join("\n")).digest("hex")).toBe("9cfe248c63b7d244edd77a166234f38088ba095f12c3099063117e165086bd19");
    expect(digest(plain)).toBe("62089d0b8ccb2a63386b259d9109726590c300d4701c26968d4034356459d471");
  });

  it("plays exactly the games it names; a dropped choice gets no more", async () => {
    const { rows, asked, done } = await run(scheduled, { score: byGame });
    const full = practiceRows((await run(smallDesign({}, FULL), { score: byGame })).rows);
    for (const [m] of scheduled.matchups.entries()) {
      const mine = practiceRows(rows).filter((r) => r.id.startsWith(`practice-${m}-`)).map((r) => r.scores as (number | null)[]);
      const all = full.filter((r) => r.id.startsWith(`practice-${m}-`)).map((r) => r.scores as number[]);
      const best = (among: number[], rounds: number, n: number): number[] => {
        const sum = (c: number): number => all.slice(0, rounds).reduce((t, scores) => t + (scores[c] as number), 0);
        return [...among].sort((a, b) => sum(b) - sum(a) || a - b).slice(0, n);
      };
      const eight = [0, 1, 2, 3, 4, 5, 6, 7];
      const four = best(eight, 2, 4);
      const two = best(four, 3, 2);
      const played = [eight, eight, four, two, two, two];
      expect(mine).toEqual(all.map((scores, r) => scores.map((score, c) => (played[r]?.includes(c) ? score : null))));
      const asks = Array.from({ length: 6 }, (_, r) => games(asked).filter((job) => job.game.seed === practiceSeed(decisionStream(scheduled.key, m), r)).length);
      expect(asks).toEqual([8, 8, 4, 2, 2, 2]);
    }
    expect(plannedGames(scheduled)).toBe(2 * (16 + 4 + 6 + 16 + 4));
    expect(done).toBe(plannedGames(scheduled));
    expect(games(asked)).toHaveLength(plannedGames(scheduled));
    expect((rows.find((r) => r.id === "decision-0")?.timing as { round_ms: number[] }).round_ms).toHaveLength(6);
  });

  it("chooses the same whatever order the games finish in, and after a stop at any line", async () => {
    const first = await run(scheduled, { score: byGame });
    const wanted = practiceRows(first.rows);
    for (const salt of [1, 2, 3]) {
      const { ask } = fakeAsk(scheduled, { score: byGame });
      const late: Ask = async (job) => {
        const answer = await ask(job);
        await new Promise((resolve) => setTimeout(resolve, job.kind === "game" ? Number.parseInt(digest([salt, job.game.seed, job.game.order]).slice(0, 4), 16) % 9 : 0));
        return answer;
      };
      const lines: string[] = [];
      await runPractice({ design: scheduled, ask: late, processes: 2, finished: [], machine: "here", line: (text) => lines.push(text), progress: () => undefined, now: () => 0 });
      const rows = lines.map((text) => JSON.parse(text) as Row);
      expect(practiceRows(rows)).toEqual(wanted);
    }
    for (let cut = 1; cut < first.lines.length; cut += 3) {
      const kept = first.lines.slice(0, cut);
      const { rows, done } = await run(scheduled, { score: byGame }, kept);
      expect(practiceRows([...kept.map((text) => JSON.parse(text) as Row), ...rows])).toEqual(wanted);
      expect(done).toBe(plannedGames(scheduled));
    }
  });

  it("never looks at a scoring game: other results there change no practice game", async () => {
    const real = (game: GameJob): boolean => (game.foe[0]?.species as string).length === 64;
    const usual = practiceRows((await run(scheduled, { score: byGame })).rows);
    const other = await run(scheduled, { score: (game) => (real(game) ? { score2: (2 - (byGame(game).score2 as number)) as 0 | 1 | 2 } : byGame(game)) });
    expect(practiceRows(other.rows)).toEqual(usual);
  });

  it("keeps the better choices, the earlier one of two equal ones, in their own order", () => {
    expect(keptChoices([[0, 2, 1, 2], [2, 2, 1, 0]], 2)).toEqual([0, 1]);
    expect(keptChoices([[0, 0, 2, 2], [null, null, 0, 2]], 1)).toEqual([3]);
    expect(keptChoices([[2, 1, 0], [null, 0, 1]], 2)).toEqual([1, 2]);
  });
});

describe("the output file and the command", () => {
  const dirs: string[] = [];
  const folder = (): string => {
    const dir = mkdtempSync(join(tmpdir(), "areneon-practice-"));
    dirs.push(dir);
    return dir;
  };
  afterEach(() => {
    for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
  });

  it("drops a line cut short, keeps the finished ones and refuses another design's file", () => {
    const file = join(folder(), "out.jsonl");
    openOutput(file, design).append('{"id":"a"}');
    writeFileSync(file, `${readFileSync(file, "utf8")}{"id":"b`);
    const again = openOutput(file, design);
    expect(again.finished).toEqual(['{"id":"a"}']);
    again.append('{"id":"c"}');
    expect(openOutput(file, design).finished).toEqual(['{"id":"a"}', '{"id":"c"}']);
    expect(() => openOutput(file, { ...design, key: "other" })).toThrow(/another design/);
  });

  /** A child process that answers from the fakes. */
  const child = (fakes: Fakes = {}, first: Reply = { kind: "ready" }): Child & { emit(event: string, value: unknown): void; killed: number } => {
    const { ask } = fakeAsk(design, fakes);
    const listeners = new Map<string, (value: unknown) => void>();
    const self = {
      killed: 0,
      emit: (event: string, value: unknown) => listeners.get(event)?.(value),
      on: (event: string, listener: (value: unknown) => void) => listeners.set(event, listener),
      send: (job: Job) => {
        void ask(job).then((value) => setTimeout(() => self.emit("message", { kind: "answer", value }), 0));
        return true;
      },
      kill: () => {
        self.killed += 1;
        return true;
      },
    };
    setTimeout(() => self.emit("message", first), 0);
    return self as never;
  };
  const files = (dir: string, ...more: string[]): string[] => {
    const file = join(dir, "design.json");
    writeFileSync(file, JSON.stringify(design));
    return ["--design", file, "--run-dir", "r", "--datasets", "d", "--python", "p", "--out", join(dir, "out.jsonl"), ...more];
  };
  const host = (make: () => Child, log: string[] = [], onSignal: Host["onSignal"] = () => undefined): Host => ({ fork: make, log: (text) => log.push(text), onSignal });

  it("plays to the end, ends its processes and says so", async () => {
    const dir = folder();
    const children: ReturnType<typeof child>[] = [];
    const log: string[] = [];
    const make = () => {
      children.push(child());
      return children.at(-1) as Child;
    };
    expect(await practiceMain(files(dir, "--processes", "3"), host(make, log))).toBe(0);
    expect(children).toHaveLength(3);
    expect(children.every((c) => c.killed === 1)).toBe(true);
    expect(log.at(-1)).toBe("finished");
    expect(log.some((text) => /^52 of 52 done, .* a second/.test(text))).toBe(true);
    expect(await practiceMain(files(dir), host(() => child()))).toBe(0); // nothing is left to play
  });

  it("stops at a signal or when the time is up, and the same command goes on", async () => {
    const dir = folder();
    const log: string[] = [];
    expect(await practiceMain(files(dir), host(() => child(), log, (stop) => setTimeout(stop, 15)))).toBe(EXIT_STOPPED);
    expect(log.at(-1)).toMatch(/goes on from here/);
    expect(await practiceMain(files(dir, "--minutes", "0"), host(() => child()))).toBe(EXIT_STOPPED);
    expect(await practiceMain(files(dir, "--minutes", "5"), host(() => child()))).toBe(0);
  });

  it("fails when a process reports an error or ends", async () => {
    await expect(practiceMain(files(folder()), host(() => child({}, { kind: "error", message: "no engine" })))).rejects.toThrow(/no engine/);
    const one = child();
    const pool = startProcesses(1, () => one);
    await pool.ready;
    const answer = pool.ask({ kind: "teams", matchup: 0 });
    one.emit("exit", 1);
    await expect(answer).rejects.toThrow(/ended \(1\)/);
    await expect(pool.ask({ kind: "teams", matchup: 0 })).rejects.toThrow(/ended/);
  });

  it("refuses arguments it cannot use", () => {
    const dir = folder();
    expect(readArguments(files(dir, "--machine", "m", "--processes", "2"))).toMatchObject({ processes: 2, machine: "m", minutes: Infinity, files: { run_dir: "r" } });
    expect(() => readArguments([])).toThrow(/--design is required/);
    expect(() => readArguments(files(dir, "--processes", "0"))).toThrow(PracticeError);
    expect(() => readArguments(files(dir, "--minutes", "soon"))).toThrow(PracticeError);
  });

  it("a game process answers its parent and reports what fails", async () => {
    const replies: Reply[] = [];
    let ask: (job: Job) => void = () => undefined;
    const setup = { design, choosers: new Map(), teams: new Map(), start: () => Promise.resolve(), close: () => Promise.resolve() } as Setup;
    await servePractice(files(folder()), { send: (reply) => replies.push(reply), on: (_event, listener) => (ask = listener) }, () => setup);
    ask({ kind: "teams", matchup: 0 });
    await new Promise((resolve) => setTimeout(resolve, 5));
    expect(replies).toEqual([{ kind: "ready" }, { kind: "error", message: "the design has no such half" }]);
  });
});
