// The limits of a native run's helpers: the reviewed record, and a clock that does not run while the thread that reads the answers stands still.
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";
import { HELPER_LIMITS_FILE, HelperLimitsError, limitName, loadHelperLimits, watchLimit } from "../src/native-helper-limits.ts";

type Seen = { most_measured: number; factor: number };
interface LimitsRecord {
  format: string;
  source: string;
  limits: Record<string, Seen>;
}
const reviewed = (): LimitsRecord => JSON.parse(readFileSync(HELPER_LIMITS_FILE, "utf8")) as LimitsRecord;
const dir = mkdtempSync(join(tmpdir(), "areneon-helper-limits-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));
const write = (text: string): string => {
  const file = join(dir, "limits.json");
  writeFileSync(file, text);
  return file;
};
const pause = (ms: number): Promise<void> => new Promise((done) => setTimeout(done, ms));

describe("the record of the helper limits", () => {
  it("gives the most measured times the factor, for each kind of work", () => {
    const limits = loadHelperLimits();
    expect(limits).toEqual(Object.fromEntries(Object.entries(reviewed().limits).map(([kind, seen]) => [kind, seen.most_measured * seen.factor])));
    expect(limitName("sheet_task_ms", limits.sheet_task_ms)).toBe(`the limit sheet_task_ms = ${limits.sheet_task_ms} of config/native/helper-limits.v1.json`);
  });

  it("refuses a record of another shape, one with no wide factor, and one that cannot be read", () => {
    const refused = (record: unknown, said: string): void => {
      expect(() => loadHelperLimits(write(JSON.stringify(record)))).toThrow(said);
    };
    const task = (seen: unknown): object => ({ ...reviewed(), limits: { ...reviewed().limits, sheet_task_ms: seen } });
    expect(() => loadHelperLimits(join(dir, "none.json"))).toThrow("cannot be read");
    expect(() => loadHelperLimits(write("{"))).toThrow(HelperLimitsError);
    const { sheet_task_ms: _, ...fewer } = reviewed().limits;
    for (const bad of [null, [], { ...reviewed(), more: 1 }, { ...reviewed(), format: "x" }, { ...reviewed(), source: 1 }, { ...reviewed(), limits: [] }, { ...reviewed(), limits: fewer }]) refused(bad, "not a closed native-helper-limits/1 record");
    for (const bad of [7, {}, { most_measured: 0, factor: 9 }, { most_measured: 1.5, factor: 9 }, { most_measured: 7, factor: 4 }, { most_measured: 7, factor: 5.5 }, { most_measured: 7, factor: 9, more: 1 }]) refused(task(bad), "the helper limit sheet_task_ms");
    expect(loadHelperLimits(write(JSON.stringify(task({ most_measured: 7, factor: 5 })))).sheet_task_ms).toBe(35);
  });
});

describe("the clock of a limit", () => {
  it("calls once when the time is over, and never when it was stopped", async () => {
    const late: string[] = [];
    watchLimit(100, () => late.push("a"));
    const stop = watchLimit(100, () => late.push("b"));
    stop();
    await pause(400);
    expect(late).toEqual(["a"]);
  });

  it("does not count the time in which this thread does something else", async () => {
    const late: string[] = [];
    const stop = watchLimit(200, () => late.push("late"));
    const until = performance.now() + 600;
    while (performance.now() < until);
    for (let turn = 0; turn < 2; turn++) await new Promise((done) => setImmediate(done)); // an answer that came meanwhile is read here
    expect(late).toEqual([]);
    stop();
  });
});
