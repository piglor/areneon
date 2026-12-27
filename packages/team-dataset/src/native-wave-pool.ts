// Threads that replay the shadow check's games beside each other (`native-wave-host.ts`). What a game's replays give does not depend on the thread, the number of threads or
// the order they finish in, and the play process still compares every game of the sample itself, in the sample's order. A thread that fails or ends fails the pool, and with it
// every game that waits: the shadow check then fails, it never goes on with fewer games. A native engine that does not answer fails by its own time limit, as in the play process.
//
// The threads start with `warm`, when the games are played, and end with `close`, so they hold no memory while a wave plays or the learner trains.
// A worker is a `data:` module that imports `native-wave-host.ts` and only wires messages to it, so no worker script sits outside the coverage gate.
import { Worker } from "node:worker_threads";
import { type ReplayAnswer, type Replayed, type ReplaySpec, type ReplayTask, WaveHostError } from "./native-wave-host.ts";

export class ReplayPoolError extends Error {
  override name = "ReplayPoolError";
}

const workerSource = (module: string): URL =>
  new URL(
    "data:text/javascript," +
      encodeURIComponent(
        `import { parentPort, workerData } from "node:worker_threads";` +
          `const { createReplayService } = await import(${JSON.stringify(module)});` +
          `const service = createReplayService(workerData);` +
          `parentPort.on("message", async (task) => {` +
          `if (task === "end") { await service.close(); parentPort.close(); } else parentPort.postMessage(await service.answer(task)); });`,
      ),
  );

interface Waiting {
  task: ReplayTask;
  resolve: (replayed: Replayed) => void;
  reject: (error: Error) => void;
}

/** One thread and the game it is at. */
interface Held {
  worker: Worker;
  at?: Waiting | undefined;
}

/** How long a thread may take to end its native engines before it is ended itself. */
const CLOSE_GRACE_MS = 10_000;

export class ReplayPool {
  readonly size: number;
  readonly #spec: ReplaySpec;
  readonly #module: string;
  readonly #graceMs: number;
  #threads: Held[] = [];
  #queue: Waiting[] = [];
  #failure: ReplayPoolError | undefined;
  #closing = false;

  /** `module` and `grace_ms`: test seams, the module whose `createReplayService` the threads run and how long one may take to end. */
  constructor(size: number, spec: ReplaySpec, module: string = new URL("./native-wave-host.ts", import.meta.url).href, grace_ms = CLOSE_GRACE_MS) {
    if (!Number.isInteger(size) || size < 1) throw new ReplayPoolError("the number of replay threads is a whole number of at least 1");
    this.size = size;
    this.#spec = spec;
    this.#module = module;
    this.#graceMs = grace_ms;
  }

  /** Starts the threads, unless they run or the pool has ended. */
  warm(): void {
    if (this.#failure !== undefined || this.#threads.length > 0) return;
    this.#threads = Array.from({ length: this.size }, () => {
      const held: Held = { worker: new Worker(workerSource(this.#module), { workerData: this.#spec }) };
      held.worker.on("message", (answer: ReplayAnswer) => this.#settle(held, answer));
      held.worker.on("error", () => this.#fail("a thread that replays the shadow's games failed"));
      held.worker.on("exit", () => this.#fail("a thread that replays the shadow's games ended"));
      held.worker.unref();
      return held;
    });
  }

  /** The game's replays, by the first thread that is free; a failure has the name and the words it would have in this thread. */
  replay(task: ReplayTask): Promise<Replayed> {
    this.warm();
    if (this.#failure !== undefined) return Promise.reject(this.#failure);
    return new Promise((resolve, reject) => {
      this.#queue.push({ task, resolve, reject });
      this.#deal();
    });
  }

  #deal(): void {
    for (const held of this.#threads) {
      if (held.at !== undefined) continue;
      held.at = this.#queue.shift();
      if (held.at === undefined) return;
      held.worker.ref();
      held.worker.postMessage(held.at.task);
    }
  }

  #settle(held: Held, answer: ReplayAnswer): void {
    const { at } = held;
    if (at === undefined) return; // the pool ended meanwhile, and the game was told so
    held.at = undefined;
    held.worker.unref();
    if ("replayed" in answer) at.resolve(answer.replayed);
    else at.reject(answer.failure.name === "WaveHostError" ? new WaveHostError(answer.failure.message) : Object.assign(new Error(answer.failure.message), { name: answer.failure.name }));
    this.#deal();
  }

  /** Ends the pool with its first failure: every game that waits hears it, and so does every later one. */
  #end(message: string): void {
    this.#failure ??= new ReplayPoolError(message);
    const waiting = [...this.#threads.flatMap(({ at }) => at ?? []), ...this.#queue];
    for (const held of this.#threads) held.at = undefined;
    this.#queue = [];
    for (const { reject } of waiting) reject(this.#failure);
  }

  /** A thread that ends while the pool closes is no failure, and the others still have their native engines to end. */
  #fail(message: string): void {
    if (this.#closing) return;
    this.#end(message);
    for (const { worker } of this.#threads) void worker.terminate();
  }

  /** Lets every thread end its native engines, ends the threads and waits for them. Safe to call twice. */
  async close(): Promise<void> {
    this.#closing = true;
    this.#end("the threads that replay the shadow's games are closed");
    await Promise.all(
      this.#threads.map(async ({ worker }) => {
        if (worker.threadId < 0) return; // it has ended
        const ended = new Promise((resolve) => worker.once("exit", resolve));
        worker.ref();
        worker.postMessage("end");
        const late = setTimeout(() => void worker.terminate(), this.#graceMs);
        await ended;
        clearTimeout(late);
      }),
    );
  }
}
