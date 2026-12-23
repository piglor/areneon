// The shards of a native-probe campaign read as one stream: their queries battle by battle, as a run in one process would have written
// them. A corpus of a million queries is gigabytes of text, so no shard is held in memory.
import type { ParsedMechanicsQuery } from "@areneon/showdown-bridge";
import { linesOf } from "./dataset-io.ts";

/** One line of a shard: an answered query, or a battle's end with its counts. */
export interface ShardLine {
  battle: number;
  corpus?: string;
  pool?: string;
  query?: ParsedMechanicsQuery;
  oracle?: unknown;
  done?: boolean;
  /** The queries the battle asked, those the native probe left to the pinned one included: they have no line. */
  queries?: number;
  /** The query lines the shard holds for the battle. */
  lines?: number;
  covered?: number;
  ability?: number;
}

/** The counts of a battle's end line. A line without one of them (a campaign of before they were written) is refused, never guessed at. */
export function endCounts(end: ShardLine): { queries: number; lines: number; ability: number } {
  const { queries, lines, ability } = end;
  for (const count of [queries, lines, ability]) if (!Number.isSafeInteger(count) || (count as number) < 0) throw new ProbeShardError(`the end of battle ${end.battle} does not name its counts`);
  return { queries, lines, ability } as { queries: number; lines: number; ability: number };
}

export class ProbeShardError extends Error {
  override name = "ProbeShardError";
}

function* shardLines(file: string, wanted: (text: string) => boolean = () => true): Generator<ShardLine> {
  for (const text of linesOf(file)) if (text !== "" && wanted(text)) yield JSON.parse(text) as ShardLine;
}

/**
 * The lines of `files` in the order of their battles, up to the last battle that every shard has finished; what a shard holds
 * after its part of them is not read, a torn line there included. A shard holds its battles in
 * rising order and no two hold the same one. `check` sees the end line of every battle first, those past the last one included.
 * A battle with more or fewer query lines than its end line names is refused: a line was lost or doubled.
 */
export function* mergedShards(files: readonly string[], check: (end: ShardLine) => void): Generator<ShardLine> {
  const ends = files.map((file) => {
    const battles: number[] = [];
    for (const line of shardLines(file, (text) => text.includes('"done":true'))) {
      if (line.done !== true) continue;
      check(line);
      endCounts(line);
      battles.push(line.battle);
    }
    return battles;
  });
  const last = Math.min(...ends.map((battles) => Math.max(-1, ...battles)));
  // `end`: the shard's last battle that is wanted. Nothing behind its end line is read.
  const open = files.map((file, i) => ({ lines: shardLines(file), next: null as ShardLine | null, battle: -1, end: Math.max(-1, ...(ends[i] as number[]).filter((battle) => battle <= last)) }));
  const step = (shard: (typeof open)[number]): void => {
    const over = shard.end === -1 || (shard.next?.done === true && shard.battle === shard.end);
    shard.next = over ? null : (shard.lines.next().value as ShardLine);
    if (shard.next !== null && shard.next.battle < shard.battle) throw new ProbeShardError("a shard's battles are not in rising order");
    if (shard.next !== null) shard.battle = shard.next.battle;
  };
  try {
    open.forEach(step);
    for (;;) {
      const waiting = open.filter((shard) => shard.next !== null);
      if (waiting.length === 0) return;
      const battle = Math.min(...waiting.map((shard) => shard.battle));
      const [shard, other] = waiting.filter((s) => s.battle === battle) as [(typeof open)[number], (typeof open)[number]?];
      if (other !== undefined) throw new ProbeShardError(`two shards hold battle ${battle}`);
      let held = 0;
      while (shard.next !== null && shard.battle === battle) {
        if (shard.next.done !== true) held += 1;
        else if (held !== endCounts(shard.next).lines) throw new ProbeShardError(`battle ${battle} has ${held} query lines, and its end names ${endCounts(shard.next).lines}`);
        yield shard.next;
        step(shard);
      }
    }
  } finally {
    for (const shard of open) shard.lines.return(undefined);
  }
}
