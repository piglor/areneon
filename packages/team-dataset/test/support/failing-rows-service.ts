// A rows service for the threads of `rows-check.test.ts`: the real one, but at one Episode the thread ends or fails, as its spec says.
import type { ThreadService } from "../../src/check-threads.ts";
import { createRowsService as real, type RowsAnswer, type RowsServiceSpec, type RowsTask } from "../../src/rows-service.ts";

export interface FailingRowsSpec extends RowsServiceSpec {
  /** The hash of the Episode it does not answer for. */
  at: string;
  how: "ends" | "throws" | "forgets";
}

export function createRowsService(spec: FailingRowsSpec): ThreadService<RowsTask, RowsAnswer[]> {
  const service = real(spec);
  return {
    close: () => service.close(),
    async answer(task) {
      let reached = false;
      const episodes = task.episodes.map((episode) =>
        episode.hash !== spec.at
          ? episode
          : {
              hash: episode.hash,
              get path(): string {
                reached = true;
                return episode.path;
              },
            },
      );
      const answers = await service.answer({ ...task, episodes });
      if (!reached) return answers;
      if (spec.how === "forgets") return answers.slice(1);
      if (spec.how === "ends") process.exit(0);
      setImmediate(() => {
        throw new Error("x");
      });
      return new Promise<never>(() => undefined);
    },
  };
}
