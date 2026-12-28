// The damage row check of an attempt (the probe-rows shadow, `native-rows-shadow.ts`) on several threads. Every sampled Episode is one task, compared by the same function
// as without threads, and the parts are put together in the Episodes' order: the report is the one a single thread gives, but for `ms`, which is then the sum over the threads.
// The threads live for one check. One that fails or ends fails the check (`check-threads.ts`), so an attempt is never judged on fewer Episodes than were sampled.
import type { RowsEpisode, SidecarRowsReport } from "@areneon/showdown-bridge";
import { ThreadPool } from "./check-threads.ts";
import type { RowsAnswer, RowsServiceSpec, RowsTask } from "./rows-service.ts";

export class RowsCheckError extends Error {
  override name = "RowsCheckError";
}

/** Compares the rows files of `episodes` in `dir` on `threads` threads (no more than there are Episodes). `module`: test seam, the module whose `createRowsService` the threads run. */
export async function compareRowsOnThreads(threads: number, spec: RowsServiceSpec, episodes: readonly RowsEpisode[], dir: string, module: string = new URL("./rows-service.ts", import.meta.url).href): Promise<SidecarRowsReport> {
  const report: SidecarRowsReport = { episodes: 0, rows: 0, without_sidecar: 0, differences: [], ms: 0 };
  const pool = new ThreadPool<RowsServiceSpec, RowsTask, RowsAnswer>(threads < 1 ? threads : Math.min(threads, Math.max(1, episodes.length)), spec, { module, factory: "createRowsService", one: "a thread that checks the damage rows", all: "threads that check the damage rows", error: RowsCheckError });
  try {
    // An Episode that cannot be compared is told by its place, as the check without threads stops at the first one.
    for (const answer of await Promise.all(episodes.map((episode) => pool.ask({ episode, dir })))) {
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
