// The writers of a generation's finished native games, each in a thread of its own (`writer-service.ts`), so that several games are written at once and none of it holds
// the thread that plays. The play process hands out one record at a time and puts together what comes back; which thread wrote a game, and when, changes no file.
// A thread that fails or ends fails every record that waits (`check-threads.ts`), and with them the attempt: a game is never left unwritten or half checked.
// The threads load while the first games are played and end with the last written game: they and their digest processes are gone before the checks and the update.
import type { RecordWriter } from "@areneon/showdown-bridge";
import { ThreadPool } from "./check-threads.ts";
import { errorOf, type WriterAnswer, type WriterServiceSpec } from "./writer-service.ts";

export class WriterPoolError extends Error {
  override name = "WriterPoolError";
}

export interface WriterThreads {
  write: RecordWriter;
  /** The milliseconds recomputing digests took in all threads so far. */
  digestMs(): number;
  /** Ends the threads and their digest processes and waits for them. */
  close(): Promise<void>;
}

/** `writers` threads. `module`: test seam, the module whose `createWriterService` they run. */
export function writerThreads(writers: number, spec: WriterServiceSpec, module: string = new URL("./writer-service.ts", import.meta.url).href): WriterThreads {
  const pool = new ThreadPool<WriterServiceSpec, Parameters<RecordWriter>[0], WriterAnswer>(writers, spec, { module, factory: "createWriterService", one: "a thread that writes native games", all: "threads that write native games", error: WriterPoolError });
  pool.warm();
  let digest_ms = 0;
  return {
    async write(task) {
      let answer: WriterAnswer;
      try {
        answer = await pool.ask(task);
      } catch (error) {
        // The attempt's directory is removed next: no thread may still write into it.
        await pool.close();
        throw error;
      }
      digest_ms += answer.digest_ms;
      if ("failure" in answer) throw errorOf(answer.failure);
      return answer.written;
    },
    digestMs: () => digest_ms,
    close: () => pool.close(),
  };
}
