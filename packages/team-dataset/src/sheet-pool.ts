// Worker threads that build the opponent sheet blocks of a native attempt's written Episodes (`sheet-service.ts`), so the rebuild does not hold the thread that plays.
// The blocks of an Episode are a pure function of the Episode and the run's setup, so neither the number of threads nor the order they finish in changes a byte:
// the writer that asked waits for its own Episode's blocks. A thread that fails or ends fails the pool, and with it every Episode that waits: the attempt is void.
// Threads end with their process, however it ends, and an idle one does not keep the process alive.
// A worker is a `data:` module that imports `sheet-service.ts` and only wires messages to it, so no worker script sits outside the coverage gate.
import { Worker } from "node:worker_threads";
import { type EpisodeSheets, jcs, type Json, type SheetBuild, type SheetTask, type TrainingRunConfig } from "@areneon/showdown-bridge";
import type { SheetAnswer, SheetRequest, SheetServiceSpec } from "./sheet-service.ts";

export class SheetPoolError extends Error {
  override name = "SheetPoolError";
}

const workerSource = (module: string): URL =>
  new URL(
    "data:text/javascript," +
      encodeURIComponent(
        `import { parentPort, workerData } from "node:worker_threads";` +
          `const { createSheetService } = await import(${JSON.stringify(module)});` +
          `const service = createSheetService(workerData);` +
          `parentPort.on("message", (request) => parentPort.postMessage(service.answer(request)));`,
      ),
  );

interface Waiting {
  worker: number;
  resolve: (built: EpisodeSheets & { ms: number }) => void;
  reject: (error: Error) => void;
}

export class SheetPool {
  readonly size: number;
  readonly #workers: Worker[] = [];
  readonly #load: number[] = [];
  readonly #waiting = new Map<number, Waiting>();
  #next = 0;
  #failure: SheetPoolError | undefined;

  /** `module`: a test seam, the module whose `createSheetService` the threads run. */
  constructor(size: number, spec: SheetServiceSpec, module: string = new URL("./sheet-service.ts", import.meta.url).href) {
    if (!Number.isInteger(size) || size < 1) throw new SheetPoolError("the number of sheet workers is a whole number of at least 1");
    this.size = size;
    for (let at = 0; at < size; at++) {
      const worker = new Worker(workerSource(module), { workerData: spec });
      worker.on("message", (answer: SheetAnswer) => this.#settle(answer));
      worker.on("error", () => this.#fail("an opponent sheet worker failed"));
      worker.on("exit", () => this.#fail("an opponent sheet worker ended"));
      worker.unref();
      this.#workers.push(worker);
      this.#load.push(0);
    }
  }

  get failed(): boolean {
    return this.#failure !== undefined;
  }

  #settle(answer: SheetAnswer): void {
    const waiting = this.#waiting.get(answer.id);
    if (waiting === undefined) return; // the pool failed meanwhile
    this.#waiting.delete(answer.id);
    this.#load[waiting.worker] = (this.#load[waiting.worker] as number) - 1;
    if (this.#load[waiting.worker] === 0) (this.#workers[waiting.worker] as Worker).unref();
    if ("defect" in answer) waiting.reject(new SheetPoolError(answer.defect));
    else waiting.resolve(answer.built);
  }

  #fail(message: string): void {
    this.#failure ??= new SheetPoolError(message);
    for (const waiting of this.#waiting.values()) waiting.reject(this.#failure);
    this.#waiting.clear();
    // One thread less would only make the rest slower and hide the fault.
    for (const worker of this.#workers) void worker.terminate();
  }

  /** The blocks of one Episode of `generation`, from the least loaded thread. */
  build(generation: number, task: SheetTask): Promise<EpisodeSheets & { ms: number }> {
    if (this.#failure !== undefined) return Promise.reject(this.#failure);
    return new Promise((resolve, reject) => {
      const id = this.#next++;
      const at = this.#load.indexOf(Math.min(...this.#load));
      const worker = this.#workers[at] as Worker;
      this.#waiting.set(id, { worker: at, resolve, reject });
      this.#load[at] = (this.#load[at] as number) + 1;
      worker.ref();
      worker.postMessage({ id, generation, task } satisfies SheetRequest);
    });
  }

  /** Ends every thread and waits for them. Safe to call twice. */
  async close(): Promise<void> {
    this.#fail("the opponent sheet workers are closed");
    await Promise.all(this.#workers.map((worker) => worker.terminate()));
  }
}

let shared: { key: string; pool: SheetPool } | undefined;

/** The process's one pool for `key` (a session keeps its threads from generation to generation); another key, or a pool that failed, gets new threads. */
export async function sharedSheetPool(key: string, make: () => SheetPool): Promise<SheetPool> {
  if (shared !== undefined && (shared.key !== key || shared.pool.failed)) {
    const old = shared.pool;
    shared = undefined;
    await old.close();
  }
  return (shared ??= { key, pool: make() }).pool;
}

/** Builds the sheet blocks of a generation's writers in `workers` threads, which load while the generation plays. */
export async function sheetBuild(config: TrainingRunConfig, workers: number, generation: number): Promise<SheetBuild> {
  const pool = await sharedSheetPool(jcs([workers, config as unknown as Json]), () => new SheetPool(workers, { config }));
  return (task) => pool.build(generation, task);
}
