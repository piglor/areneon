// Threads that replay the shadow check's games beside each other (`native-wave-host.ts`). What a game's replays give does not depend on the thread, the number of threads or
// the order they finish in, and the play process still compares every game of the sample itself, in the sample's order. A thread that fails or ends fails the pool, and with it
// every game that waits (`check-threads.ts`): the shadow check then fails, it never goes on with fewer games. A native engine that does not answer fails by its own time limit, as in the play process.
//
// The threads start with `warm`, when the games are played, and end with `close`, so they hold no memory while a wave plays or the learner trains.
import { ThreadPool } from "./check-threads.ts";
import { type ReplayAnswer, type Replayed, type ReplaySpec, type ReplayTask, WaveHostError } from "./native-wave-host.ts";

export class ReplayPoolError extends Error {
  override name = "ReplayPoolError";
}

export class ReplayPool {
  readonly #threads: ThreadPool<ReplaySpec, ReplayTask, ReplayAnswer>;

  /** `module` and `grace_ms`: test seams, the module whose `createReplayService` the threads run and how long one may take to end. */
  constructor(size: number, spec: ReplaySpec, module: string = new URL("./native-wave-host.ts", import.meta.url).href, grace_ms?: number) {
    this.#threads = new ThreadPool(size, spec, { module, factory: "createReplayService", one: "a thread that replays the shadow's games", all: "threads that replay the shadow's games", error: ReplayPoolError }, grace_ms);
  }

  get size(): number {
    return this.#threads.size;
  }

  /** Starts the threads, unless they run or the pool has ended. */
  warm(): void {
    this.#threads.warm();
  }

  /** The game's replays, by the first thread that is free; a failure has the name and the words it would have in this thread. */
  async replay(task: ReplayTask): Promise<Replayed> {
    const answer = await this.#threads.ask(task);
    if ("replayed" in answer) return answer.replayed;
    throw answer.failure.name === "WaveHostError" ? new WaveHostError(answer.failure.message) : Object.assign(new Error(answer.failure.message), { name: answer.failure.name });
  }

  /** Lets every thread end its native engines, ends the threads and waits for them. Safe to call twice. */
  close(): Promise<void> {
    return this.#threads.close();
  }
}
