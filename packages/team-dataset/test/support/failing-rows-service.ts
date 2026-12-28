// A rows service for the threads of `rows-check.test.ts`: the real one, but at one Episode the thread ends or fails, as its spec says.
import type { ThreadService } from "../../src/check-threads.ts";
import { createRowsService as real, type RowsAnswer, type RowsServiceSpec, type RowsTask } from "../../src/rows-service.ts";

export interface FailingRowsSpec extends RowsServiceSpec {
  /** The hash of the Episode it does not answer for. */
  at: string;
  how: "ends" | "throws";
}

export function createRowsService(spec: FailingRowsSpec): ThreadService<RowsTask, RowsAnswer> {
  const service = real(spec);
  return {
    close: () => service.close(),
    async answer(task) {
      if (task.episode.hash !== spec.at) return service.answer(task);
      if (spec.how === "ends") process.exit(0);
      setImmediate(() => {
        throw new Error("x");
      });
      return new Promise<never>(() => undefined);
    },
  };
}
