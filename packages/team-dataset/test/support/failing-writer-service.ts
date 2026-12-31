// A writer service for the threads of `writer-pool.test.ts`: the real one, but at one game the thread ends or fails, as its spec says.
import type { RecordTask } from "@areneon/showdown-bridge";
import type { ThreadService } from "../../src/check-threads.ts";
import { createWriterService as real, type WriterAnswer, type WriterServiceSpec } from "../../src/writer-service.ts";

export interface FailingWriterSpec extends WriterServiceSpec {
  /** The game it does not answer for. */
  at: number;
  how: "ends" | "throws";
}

export function createWriterService(spec: FailingWriterSpec): ThreadService<RecordTask, WriterAnswer> {
  const service = real(spec);
  return {
    close: () => service.close(),
    async answer(task) {
      const answer = await service.answer(task);
      if (task.record.plan_index !== spec.at) return answer;
      if (spec.how === "ends") process.exit(0);
      setImmediate(() => {
        throw new Error("x");
      });
      return new Promise<never>(() => undefined);
    },
  };
}
