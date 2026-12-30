// What the opponent sheet costs a play process: the time to build the blocks its seats attach to their queries, and the time to read or
// rebuild them when the training stream is written, with how many Episodes had to be rebuilt. A diagnostic: it reads the clock around the
// work and never changes a byte. The figures of a generation's processes are summed and printed as one line of the play command, from which
// the training loop makes `sheet_cost` of the run metrics; the blocks of natively played games are not here (their host and their writers
// time them).
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { type Json, jcs } from "./canonical-json.ts";

/** Integers: counts, and milliseconds summed over the processes. */
export interface SheetFigures {
  /** Blocks built for the queries of games played on Showdown, and the time that took. */
  blocks: number;
  play_ms: number;
  /** The time the stream writer spent on the blocks of its Episodes: reading the saved ones, or building them again. */
  load_ms: number;
  /** The Episodes it did that for, and those of them it had to build again, for want of a saved file it could use. */
  episodes: number;
  rebuilt_episodes: number;
}

const FIELDS = ["blocks", "play_ms", "load_ms", "episodes", "rebuilt_episodes"] as const satisfies readonly (keyof SheetFigures)[];

/** The figures a further game process leaves beside its shard file. */
export const SHEET_CLOCK_FILE = "sheet-cost.json";

/** A further game process that left no figures, or malformed ones. */
export class SheetClockError extends Error {
  override name = "SheetClockError";
}

function readFigures(path: string): SheetFigures {
  let found: unknown;
  try {
    found = JSON.parse(readFileSync(path, "utf8"));
  } catch (error) {
    throw new SheetClockError("a further game process left no readable opponent sheet figures", { cause: error });
  }
  const held = (typeof found === "object" && found !== null ? found : {}) as Record<string, unknown>;
  if (Object.keys(held).length !== FIELDS.length || !FIELDS.every((name) => Number.isSafeInteger(held[name]) && (held[name] as number) >= 0)) {
    throw new SheetClockError("the opponent sheet figures of a further game process are the known counts, each a whole number");
  }
  return held as unknown as SheetFigures;
}

export class SheetClock {
  readonly #now: () => number;
  #blocks = 0;
  #play = 0;
  #load = 0;
  #episodes = 0;
  #rebuilt = 0;

  constructor(now: () => number = () => performance.now()) {
    this.#now = now;
  }

  /** Builds one block for a query, timed. */
  play<T>(build: () => T): T {
    const began = this.#now();
    try {
      const block = build();
      this.#blocks++;
      return block;
    } finally {
      this.#play += this.#now() - began;
    }
  }

  /** Reads or builds blocks for the training stream, timed. */
  load<T>(work: () => T): T {
    const began = this.#now();
    try {
      return work();
    } finally {
      this.#load += this.#now() - began;
    }
  }

  /** One Episode of the stream has its blocks: saved ones, or `rebuilt`. */
  loaded(rebuilt: boolean): void {
    this.#episodes++;
    if (rebuilt) this.#rebuilt++;
  }

  figures(): SheetFigures {
    return { blocks: this.#blocks, play_ms: Math.round(this.#play), load_ms: Math.round(this.#load), episodes: this.#episodes, rebuilt_episodes: this.#rebuilt };
  }

  /** A further game process leaves its figures in its own directory. */
  leave(dir: string): void {
    writeFileSync(join(dir, SHEET_CLOCK_FILE), `${jcs(this.figures() as unknown as Json)}\n`);
  }

  /** Prints the generation's line: these figures and those the further processes left in `scratch/1` to `scratch/<processes - 1>`. */
  report(scratch: string | undefined, processes: number, print: (line: string) => void): void {
    const total = this.figures();
    for (let index = 1; scratch !== undefined && index < processes; index++) {
      const part = readFigures(join(scratch, String(index), SHEET_CLOCK_FILE));
      for (const name of FIELDS) total[name] += part[name];
    }
    print(jcs({ sheet_cost: total } as unknown as Json));
  }
}
