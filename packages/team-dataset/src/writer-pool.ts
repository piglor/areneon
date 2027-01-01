// The writers of a generation's finished native games, each in a thread of its own (`writer-service.ts`), so that several games are written at once and none of it holds
// the thread that plays. The play process hands out one record at a time and puts together what comes back; which thread wrote a game, and when, changes no file.
// A thread that fails or ends fails every record that waits (`check-threads.ts`), and with them the attempt: a game is never left unwritten or half checked.
// The threads load while the first games are played and end with the last written game: they and their digest processes are gone before the checks and the update.
//
// Kept threads (`keptWriterThreads`) live as long as the process. Each attempt borrows them and gives them back where it would end them: then none is at a game and no
// digest process is left, but the engine, the feature set and the compiled code stay. They also read the line of each finished game themselves (`read`), so the play
// process only cuts the lines. The thread that read a game holds its record and writes it; until then it takes no other.
import { type HeldRecord, isHeld, jcs, type Json, type RecordWriter } from "@areneon/showdown-bridge";
import { type Seat, ThreadPool } from "./check-threads.ts";
import { type ReadRecord, readRecord, type RecordReader } from "./held-record.ts";
import { WaveHostError } from "./native-wave-host.ts";
import { errorOf, type ReadAnswer, type WriterAnswer, type WriterServiceSpec, type WriterTask } from "./writer-service.ts";

export class WriterPoolError extends Error {
  override name = "WriterPoolError";
}

export interface WriterThreads {
  write: RecordWriter;
  /** Reads a finished game's line in the thread that will write it; only kept threads do. */
  read?: RecordReader;
  /** The milliseconds recomputing digests took in all threads so far. */
  digestMs(): number;
  /** Ends the threads, or gives kept ones back, and their digest processes, and waits for them. */
  close(): Promise<void>;
}

type Pool = ThreadPool<WriterServiceSpec, WriterTask, WriterAnswer | ReadAnswer>;

const SERVICE = new URL("./writer-service.ts", import.meta.url).href;
const poolOf = (writers: number, spec: WriterServiceSpec, module: string): Pool =>
  new ThreadPool(writers, spec, { module, factory: "createWriterService", one: "a thread that writes native games", all: "threads that write native games", error: WriterPoolError });

/** The threads of `pool` as one attempt uses them. */
function lend(pool: Pool, keep: boolean): WriterThreads {
  pool.warm();
  let digest_ms = 0;
  const seats = new WeakMap<HeldRecord, Seat<WriterTask, WriterAnswer | ReadAnswer>>();
  const read: RecordReader = async (line) => {
    const { answer, seat } = await pool.sit({ line });
    if ("head" in answer) {
      const record: ReadRecord = readRecord(line, answer.head, seat.leave);
      seats.set(record, seat);
      return record;
    }
    seat.leave();
    throw new WaveHostError((answer as { refused: string }).refused);
  };
  return {
    async write({ record, ...game }) {
      let answer: WriterAnswer;
      try {
        if (isHeld(record)) {
          const seat = seats.get(record);
          if (seat === undefined) throw new WriterPoolError("a game is held by no thread that writes native games");
          answer = (await seat.ask({ held: game, plan_index: record.plan_index })) as WriterAnswer;
          seat.leave();
        } else answer = (await pool.ask({ ...game, record })) as WriterAnswer;
      } catch (error) {
        // The attempt's directory is removed next: no thread may still write into it.
        await pool.close();
        throw error;
      }
      digest_ms += answer.digest_ms;
      if ("failure" in answer) throw errorOf(answer.failure);
      return answer.written;
    },
    ...(keep ? { read } : {}),
    digestMs: () => digest_ms,
    close: () => (keep ? pool.rest("rest") : pool.close()),
  };
}

/** `writers` threads for one attempt. `module`: test seam, the module whose `createWriterService` they run. */
export const writerThreads = (writers: number, spec: WriterServiceSpec, module: string = SERVICE): WriterThreads => lend(poolOf(writers, spec, module), false);

let kept: { key: string; pool: Pool } | undefined;
/** Ends when whoever asked last has given the threads back. */
let given: Promise<void> = Promise.resolve();

/**
 * The process's threads that write native games, for one attempt: those of the attempt before, or new ones when they failed or another number, config, engine, feature
 * set or set of known teams is asked for. One attempt has them at a time, in the order of asking: a round that plays beside
 * the checks of the one before it waits until that one has given them back.
 */
export async function keptWriterThreads(writers: number, spec: WriterServiceSpec, module: string = SERVICE): Promise<WriterThreads> {
  const key = jcs([writers, module, spec as unknown as Json]);
  const mine = Promise.withResolvers<undefined>();
  const earlier = given;
  given = mine.promise;
  await earlier;
  try {
    const before = kept;
    const same = before !== undefined && before.key === key && !before.pool.failed;
    if (!same) await before?.pool.close(); // the old threads' memory is free before the new ones start
    kept = same ? before : { key, pool: poolOf(writers, spec, module) };
    const threads = lend(kept.pool, true);
    let back: Promise<void> | undefined;
    return { ...threads, close: () => (back ??= threads.close().finally(() => mine.resolve(undefined))) };
  } catch (error) {
    mine.resolve(undefined); // who got none keeps nobody waiting
    throw error;
  }
}

/** Ends the kept threads; the next attempt gets new ones. */
export async function endKeptWriters(): Promise<void> {
  const ended = kept;
  kept = undefined;
  await ended?.pool.close();
}
