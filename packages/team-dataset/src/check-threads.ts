// Threads that do the parts of a check of a generation beside each other: the shadow check's replays (`native-wave-pool.ts`) and the damage rows' comparison (`rows-check.ts`).
// What a task gives does not depend on the thread, the number of threads or the order they finish in. A thread that fails or ends fails the pool, and with it every task
// that waits: the check then fails, it never goes on with fewer tasks.
// A worker is a `data:` module that imports the check's own module and only wires messages to it, so no worker script sits outside the coverage gate.
import { Worker } from "node:worker_threads";

/** What runs in a thread: made once from the pool's spec, it answers one task at a time. */
export interface ThreadService<Task, Answer> {
  answer(task: Task): Promise<Answer>;
  /** Ends what it started and waits for it. */
  close(): Promise<void>;
}

/** What tells the pools apart. */
export interface ThreadPoolKind {
  /** The module the threads import, and the name of the function in it that makes a `ThreadService` from the spec. */
  module: string;
  factory: string;
  /** How an error names one thread and all of them. */
  one: string;
  all: string;
  error: new (message: string) => Error;
}

const workerSource = ({ module, factory }: ThreadPoolKind): URL =>
  new URL(
    "data:text/javascript," +
      encodeURIComponent(
        `import { parentPort, workerData } from "node:worker_threads";` +
          `const { ${factory} } = await import(${JSON.stringify(module)});` +
          `const service = ${factory}(workerData);` +
          `parentPort.on("message", async (task) => {` +
          `if (task === "end") { await service.close(); parentPort.close(); } else parentPort.postMessage(await service.answer(task)); });`,
      ),
  );

interface Waiting<Task, Answer> {
  task: Task;
  resolve: (answer: Answer) => void;
  reject: (error: Error) => void;
}

/** One thread and the task it is at. */
interface Held<Task, Answer> {
  worker: Worker;
  at?: Waiting<Task, Answer> | undefined;
}

/** How long a thread may take to end what it started before it is ended itself. */
const CLOSE_GRACE_MS = 10_000;

export class ThreadPool<Spec, Task, Answer> {
  readonly size: number;
  readonly #spec: Spec;
  readonly #kind: ThreadPoolKind;
  readonly #graceMs: number;
  #threads: Held<Task, Answer>[] = [];
  #queue: Waiting<Task, Answer>[] = [];
  #failure: Error | undefined;
  #closing = false;

  constructor(size: number, spec: Spec, kind: ThreadPoolKind, grace_ms = CLOSE_GRACE_MS) {
    if (!Number.isInteger(size) || size < 1) throw new kind.error(`the number of ${kind.all} is a whole number of at least 1`);
    this.size = size;
    this.#spec = spec;
    this.#kind = kind;
    this.#graceMs = grace_ms;
  }

  /** Starts the threads, unless they run or the pool has ended. */
  warm(): void {
    if (this.#failure !== undefined || this.#threads.length > 0) return;
    this.#threads = Array.from({ length: this.size }, () => {
      const held: Held<Task, Answer> = { worker: new Worker(workerSource(this.#kind), { workerData: this.#spec }) };
      held.worker.on("message", (answer: Answer) => this.#settle(held, answer));
      held.worker.on("error", () => this.#fail(`${this.#kind.one} failed`));
      held.worker.on("exit", () => this.#fail(`${this.#kind.one} ended`));
      held.worker.unref();
      return held;
    });
  }

  /** The answer to a task, from the first thread that is free. */
  ask(task: Task): Promise<Answer> {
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

  #settle(held: Held<Task, Answer>, answer: Answer): void {
    const { at } = held;
    if (at === undefined) return; // the pool ended meanwhile, and the task was told so
    held.at = undefined;
    held.worker.unref();
    at.resolve(answer);
    this.#deal();
  }

  /** Ends the pool with its first failure: every task that waits hears it, and so does every later one. */
  #end(message: string): void {
    this.#failure ??= new this.#kind.error(message);
    const waiting = [...this.#threads.flatMap(({ at }) => at ?? []), ...this.#queue];
    for (const held of this.#threads) held.at = undefined;
    this.#queue = [];
    for (const { reject } of waiting) reject(this.#failure);
  }

  /** A thread that ends while the pool closes is no failure, and the others still have what they started to end. */
  #fail(message: string): void {
    if (this.#closing) return;
    this.#end(message);
    for (const { worker } of this.#threads) void worker.terminate();
  }

  /** Lets every thread end what it started, ends the threads and waits for them. Safe to call twice. */
  async close(): Promise<void> {
    this.#closing = true;
    this.#end(`the ${this.#kind.all} are closed`);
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
