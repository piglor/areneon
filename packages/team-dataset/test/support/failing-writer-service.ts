// A writer service for the threads of `writer-pool.test.ts`: the real one, but at one game the thread ends or fails, as its spec says.
import type { ThreadService } from "../../src/check-threads.ts";
import { createWriterService as real, type ReadAnswer, type WriterAnswer, type WriterServiceSpec, type WriterTask } from "../../src/writer-service.ts";

export interface FailingWriterSpec extends WriterServiceSpec {
  /** The game it does not answer for. */
  at: number;
  how: "ends" | "throws";
}

export function createWriterService(spec: FailingWriterSpec): ThreadService<WriterTask, WriterAnswer | ReadAnswer> {
  const service = real(spec);
  return {
    close: () => service.close(),
    async answer(task) {
      const answer = await service.answer(task);
      const game = task === "rest" || "line" in task ? undefined : "held" in task ? task.plan_index : task.record.plan_index;
      if (game !== spec.at) return answer;
      if (spec.how === "ends") process.exit(0);
      setImmediate(() => {
        throw new Error("x");
      });
      return new Promise<never>(() => undefined);
    },
  };
}
