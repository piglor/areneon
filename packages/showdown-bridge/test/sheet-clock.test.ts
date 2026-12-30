// The clock of the opponent sheet's cost in a play process: what it adds up, how a further game process leaves its figures and how the
// first one sums them. The figures of a real generation are in `team-dataset/test/generation-cli-sheet.test.ts`.
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { SHEET_CLOCK_FILE, SheetClock, SheetClockError, type SheetFigures } from "../src/sheet-clock.ts";

let dir: string;
beforeEach(() => void (dir = mkdtempSync(join(tmpdir(), "areneon-sheet-clock-"))));
afterEach(() => rmSync(dir, { recursive: true, force: true }));

/** A clock whose time goes on by `step` milliseconds at every reading. */
const ticking = (step: number): SheetClock => {
  let at = 0;
  return new SheetClock(() => (at += step));
};

describe("SheetClock", () => {
  it("adds up the blocks built during play, and the loading apart from it, in whole milliseconds rounded once", () => {
    const clock = ticking(0.4);
    expect(clock.play(() => "a")).toBe("a");
    clock.play(() => "b");
    clock.play(() => "c");
    expect(clock.load(() => 7)).toBe(7);
    clock.loaded(false);
    clock.loaded(true);
    expect(clock.figures()).toEqual({ blocks: 3, play_ms: 1, load_ms: 0, episodes: 2, rebuilt_episodes: 1 });
  });

  it("times work that throws and passes the error on; its block is not counted", () => {
    const clock = ticking(10);
    expect(() => clock.play(() => { throw new Error("x"); })).toThrow("x");
    expect(clock.figures()).toMatchObject({ blocks: 0, play_ms: 10 });
  });

  it("prints one line with its own figures and those the further game processes left", () => {
    const further = ticking(5);
    further.play(() => 0);
    mkdirSync(join(dir, "1"));
    further.leave(join(dir, "1"));
    const clock = ticking(3);
    clock.play(() => 0);
    clock.load(() => 0);
    clock.loaded(false);
    const lines: string[] = [];
    clock.report(dir, 2, (line) => void lines.push(line));
    expect(lines.map((line) => JSON.parse(line) as unknown)).toEqual([{ sheet_cost: { blocks: 2, play_ms: 8, load_ms: 3, episodes: 1, rebuilt_episodes: 0 } }]);
    lines.length = 0;
    clock.report(undefined, 1, (line) => void lines.push(line));
    expect(JSON.parse(lines[0] as string)).toEqual({ sheet_cost: { blocks: 1, play_ms: 3, load_ms: 3, episodes: 1, rebuilt_episodes: 0 } });
  });

  it("refuses a further process's figures that are missing or malformed", () => {
    const clock = new SheetClock();
    mkdirSync(join(dir, "1"));
    const report = (): void => clock.report(dir, 2, () => undefined);
    expect(report).toThrow(SheetClockError);
    const good: SheetFigures = { blocks: 1, play_ms: 1, load_ms: 0, episodes: 0, rebuilt_episodes: 0 };
    for (const bad of ["{", "null", "[]", JSON.stringify({ ...good, blocks: -1 }), JSON.stringify({ ...good, blocks: 0.5 }), JSON.stringify({ ...good, more: 1 }), JSON.stringify({ blocks: 1 })]) {
      writeFileSync(join(dir, "1", SHEET_CLOCK_FILE), bad);
      expect(report, bad).toThrow(SheetClockError);
    }
    writeFileSync(join(dir, "1", SHEET_CLOCK_FILE), JSON.stringify(good));
    expect(report).not.toThrow();
  });
});
