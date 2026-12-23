// The shards of a native-probe campaign as one stream: the order of one process, the common end, and what is refused.
import { appendFileSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";
import { mergedShards, ProbeShardError, type ShardLine } from "../src/native-probe-shards.ts";

const directory = mkdtempSync(join(tmpdir(), "probe-shards-"));
afterAll(() => rmSync(directory, { recursive: true, force: true }));

let files = 0;
/** A shard holding `battles`, each with its queries (named by a number) and its end; a battle given as `open` has no end yet. */
function shard(battles: readonly [battle: number, queries: number, open?: "open"][]): string {
  const path = join(directory, `shard-${files++}.jsonl`);
  const lines = battles.flatMap(([battle, queries, open]) => [...Array.from({ length: queries }, (_, n) => ({ battle, query: n })), ...(open === undefined ? [{ battle, done: true, queries, lines: queries, ability: 0 }] : [])]);
  writeFileSync(path, lines.map((line) => `${JSON.stringify(line)}\n`).join(""));
  return path;
}
const words = (lines: Iterable<ShardLine>): string[] => [...lines].map((line) => `${line.battle}${line.done === true ? " end" : `.${String(line.query)}`}`);

describe("the shards of a campaign as one stream", () => {
  it("come in the order of the battles, whatever the order of the files", () => {
    const [even, odd] = [shard([[0, 2], [2, 0], [4, 1]]), shard([[1, 1], [3, 2], [5, 1]])];
    const whole = ["0.0", "0.1", "0 end", "1.0", "1 end", "2 end", "3.0", "3.1", "3 end", "4.0", "4 end"];
    // Battle 5 is past the last battle that both have reached.
    expect(words(mergedShards([even, odd], () => undefined))).toEqual(whole);
    expect(words(mergedShards([odd, even], () => undefined))).toEqual(whole);
  });

  it("end with the last battle that every shard finished, and show every end to the check first", () => {
    const seen: number[] = [];
    const lines = mergedShards([shard([[0, 1], [2, 1], [4, 3, "open"]]), shard([[1, 1], [3, 1], [5, 1]])], (end) => seen.push(end.battle));
    const first = lines.next().value as ShardLine;
    expect([first.battle, seen]).toEqual([0, [0, 2, 1, 3, 5]]);
    expect(words(lines)).toEqual(["0 end", "1.0", "1 end", "2.0", "2 end"]);
    expect(words(mergedShards([shard([[0, 1, "open"]]), shard([[1, 1]])], () => undefined))).toEqual([]);
    const refuse = () => {
      throw new Error("another corpus");
    };
    expect(() => words(mergedShards([shard([[0, 1]])], refuse))).toThrow("another corpus");
  });

  it("are read no further than their part: a line torn behind it is no matter, one within it is refused", () => {
    const [one, two] = [shard([[0, 1], [2, 1]]), shard([[1, 1], [3, 1]])];
    for (const path of [one, two]) appendFileSync(path, '{"battle":9,"que');
    expect(words(mergedShards([one, two], () => undefined))).toEqual(["0.0", "0 end", "1.0", "1 end", "2.0", "2 end"]);
    const torn = shard([[0, 1]]);
    writeFileSync(torn, `{"battle":0,"que\n${readFileSync(torn, "utf8")}`);
    expect(() => words(mergedShards([torn], () => undefined))).toThrow(SyntaxError);
  });

  it("refuse a battle that two shards hold, and battles out of order", () => {
    expect(() => words(mergedShards([shard([[0, 1]]), shard([[0, 1]])], () => undefined))).toThrow(ProbeShardError);
    expect(() => words(mergedShards([shard([[2, 1], [1, 1], [3, 1]])], () => undefined))).toThrow("rising order");
  });

  it("refuse a battle that lost a query line or holds one twice", () => {
    const whole = [{ battle: 0, query: 0 }, { battle: 0, query: 1 }, { battle: 0, query: 2 }, { battle: 0, done: true, queries: 5, lines: 3, ability: 2 }].map((line) => JSON.stringify(line));
    const read = (lines: readonly string[]) => {
      const path = join(directory, `shard-${files++}.jsonl`);
      writeFileSync(path, `${lines.join("\n")}\n`);
      return words(mergedShards([path], () => undefined));
    };
    // Two of the five queries were the pinned probe's alone: they never had a line.
    expect(read(whole)).toHaveLength(4);
    expect(() => read(whole.toSpliced(1, 1))).toThrow("battle 0 has 2 query lines, and its end names 3");
    expect(() => read(whole.toSpliced(1, 0, whole[1] as string))).toThrow("battle 0 has 4 query lines, and its end names 3");
    expect(() => read([...whole.slice(0, 3), ...whole.slice(3), ...whole.slice(3)])).not.toThrow(); // nothing behind the last end is read
  });

  it("refuse an end without its counts before any query is read, past the common end too", () => {
    for (const lost of ["queries", "lines", "ability"]) {
      const end = Object.fromEntries(Object.entries({ battle: 1, done: true, queries: 1, lines: 1, ability: 0 }).filter(([name]) => name !== lost));
      const path = join(directory, `shard-${files++}.jsonl`);
      writeFileSync(path, `${JSON.stringify({ battle: 1, query: 0 })}\n${JSON.stringify(end)}\n`);
      expect(() => mergedShards([shard([[0, 1]]), path], () => undefined).next()).toThrow("the end of battle 1 does not name its counts");
    }
  });

  it("take a query whose text looks like an end for what it is", () => {
    const path = join(directory, "odd.jsonl");
    writeFileSync(path, `${JSON.stringify({ battle: 0, query: { note: { done: true } } })}\n${JSON.stringify({ battle: 0, done: true, queries: 1, lines: 1, ability: 0 })}\n\n`);
    const ends: ShardLine[] = [];
    expect([...mergedShards([path], (end) => ends.push(end))]).toHaveLength(2);
    expect(ends).toHaveLength(1);
  });
});
