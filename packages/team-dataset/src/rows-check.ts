// The damage row check of an attempt (the probe-rows shadow, `native-rows-shadow.ts`) on several threads. Every sampled Episode is compared by the same function
// as without threads, and the parts are put together in the Episodes' order: the report is the one a single thread gives, but for `ms`, which is then the sum over the threads.
// The threads get the whole sample at the start and take the Episodes from a shared counter, so they work on while the play process is busy with something else.
// The threads live for one check. One that fails or ends fails the check (`check-threads.ts`), so an attempt is never judged on fewer Episodes than were sampled.
import { existsSync } from "node:fs";
import { join } from "node:path";
import type { RowsEpisode, SidecarRowsReport } from "@areneon/showdown-bridge";
import { ThreadPool } from "./check-threads.ts";
import type { RowsAnswer, RowsServiceSpec, RowsTask } from "./rows-service.ts";

export class RowsCheckError extends Error {
  override name = "RowsCheckError";
}

/** Compares the rows files of `episodes` in `dir` on `threads` threads (no more than there are Episodes). `module`: test seam, the module whose `createRowsService` the threads run. */
export async function compareRowsOnThreads(threads: number, spec: RowsServiceSpec, episodes: readonly RowsEpisode[], dir: string, module: string = new URL("./rows-service.ts", import.meta.url).href): Promise<SidecarRowsReport> {
  const report: SidecarRowsReport = { episodes: 0, rows: 0, without_sidecar: 0, differences: [], ms: 0 };
  const pool = new ThreadPool<RowsServiceSpec, RowsTask, RowsAnswer[]>(threads < 1 ? threads : Math.min(threads, Math.max(1, episodes.length)), spec, { module, factory: "createRowsService", one: "a thread that checks the damage rows", all: "threads that check the damage rows", error: RowsCheckError });
  try {
    const next = new SharedArrayBuffer(Int32Array.BYTES_PER_ELEMENT);
    const answers = (await Promise.all(Array.from({ length: pool.size }, () => pool.ask({ episodes, dir, next })))).flat().sort((a, b) => a.at - b.at);
    if (answers.length !== episodes.length || answers.some(({ at }, index) => at !== index)) throw new RowsCheckError("the threads that check the damage rows did not answer for each Episode once");
    // An Episode that cannot be compared is told by its place, as the check without threads stops at the first one.
    for (const answer of answers) {
      if ("failure" in answer) throw Object.assign(new Error(answer.failure.message), { name: answer.failure.name });
      report.episodes += answer.report.episodes;
      report.rows += answer.report.rows;
      report.without_sidecar += answer.report.without_sidecar;
      report.differences.push(...answer.report.differences);
      report.ms += answer.report.ms;
    }
    return report;
  } finally {
    await pool.close();
  }
}

/** The report over `episodes` of reports that share them out: the sums, and the differences in the Episodes' order. */
export function joinRows(episodes: readonly RowsEpisode[], parts: readonly SidecarRowsReport[]): SidecarRowsReport {
  const place = new Map(episodes.map(({ hash }, index) => [hash, index]));
  const sum = (of: "episodes" | "rows" | "without_sidecar" | "ms"): number => parts.reduce((total, part) => total + part[of], 0);
  const differences = parts.flatMap((part) => part.differences).sort((a, b) => (place.get(a.episode_hash) as number) - (place.get(b.episode_hash) as number));
  return { episodes: sum("episodes"), rows: sum("rows"), without_sidecar: sum("without_sidecar"), differences, ms: sum("ms") };
}

/** A comparison that has begun. */
export interface EarlyRows {
  /** Resolves when what has begun reads no file any more, whatever it found. */
  ended: Promise<unknown>;
  /** To be called when every rows file is written: compares the Episodes that had none at the start and gives the report over all of them, as a comparison that starts then. */
  report: () => Promise<SidecarRowsReport>;
}

/** Starts the comparison of the Episodes that have their rows file now, before the pass that writes the missing ones. */
export function earlyRows(compare: (episodes: readonly RowsEpisode[], dir: string) => Promise<SidecarRowsReport>, episodes: readonly RowsEpisode[], dir: string): EarlyRows {
  const there = new Set(episodes.filter(({ hash }) => existsSync(join(dir, `${hash}.rows.json`))));
  const first = compare([...there], dir);
  return {
    ended: first.catch(() => undefined),
    report: async () => {
      const begun = await first;
      const others = episodes.filter((episode) => !there.has(episode));
      return others.length === 0 ? begun : joinRows(episodes, [begun, await compare(others, dir)]);
    },
  };
}
