// Worker threads that build the opponent sheet blocks of a native attempt's written Episodes (`sheet-service.ts`), so the rebuild does not hold the thread that plays.
// The blocks of an Episode are a pure function of the Episode and the run's setup, so neither the number of threads nor the order they finish in changes a byte:
// the writer that asked waits for its own Episode's blocks. A thread that fails or ends fails the pool, and with it every Episode that waits: the attempt is void.
// So does a thread that hangs or whose heap grows without end (`native-helper-limits.ts`): every thread is ended, a hung one in the middle of its work.
// Threads end with their process, however it ends, and an idle one does not keep the process alive.
// A worker is a `data:` module that imports `sheet-service.ts` and only wires messages to it, so no worker script sits outside the coverage gate.
import { Worker } from "node:worker_threads";
import { type BuiltSheets, jcs, type Json, type SheetBuild, type SheetTask, type TrainingRunConfig } from "@areneon/showdown-bridge";
import { type HelperLimits, limitName, loadHelperLimits, watchLimit } from "./native-helper-limits.ts";
import type { SheetAnswer, SheetRequest, SheetServiceSpec, TrapScenarios } from "./sheet-service.ts";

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
          `parentPort.on("message", (request) => parentPort.postMessage(service.answer(request)));` +
          `parentPort.postMessage("ready");`,
      ),
  );

interface Waiting {
  resolve: (built: BuiltSheets) => void;
  reject: (error: Error) => void;
}

/** One thread: it loads, then answers what it was asked in order. */
interface Held {
  worker: Worker;
  ready: boolean;
  waiting: Map<number, Waiting>;
  /** Stops the clock of what the thread is doing now. */
  stop: () => void;
}

type SheetLimits = Pick<HelperLimits, "sheet_start_ms" | "sheet_task_ms" | "sheet_heap_mib">;

export class SheetPool {
  readonly size: number;
  readonly #threads: Held[] = [];
  readonly #limits: SheetLimits;
  #next = 0;
  #failure: SheetPoolError | undefined;

  /** `module` and `limits`: test seams, the module whose `createSheetService` the threads run and what they may take. */
  constructor(size: number, spec: SheetServiceSpec, module: string = new URL("./sheet-service.ts", import.meta.url).href, limits: SheetLimits = loadHelperLimits()) {
    if (!Number.isInteger(size) || size < 1) throw new SheetPoolError("the number of sheet workers is a whole number of at least 1");
    this.size = size;
    this.#limits = limits;
    for (let at = 0; at < size; at++) {
      const worker = new Worker(workerSource(module), { workerData: spec, resourceLimits: { maxOldGenerationSizeMb: limits.sheet_heap_mib } });
      const held: Held = { worker, ready: false, waiting: new Map(), stop: () => undefined };
      worker.on("message", (answer: SheetAnswer | "ready") => this.#settle(held, answer));
      worker.on("error", (error: NodeJS.ErrnoException) => this.#fail(error.code === "ERR_WORKER_OUT_OF_MEMORY" ? `an opponent sheet worker passed ${limitName("sheet_heap_mib", limits.sheet_heap_mib)}` : "an opponent sheet worker failed"));
      worker.on("exit", () => this.#fail("an opponent sheet worker ended"));
      worker.unref();
      this.#threads.push(held);
      this.#watch(held);
    }
  }

  get failed(): boolean {
    return this.#failure !== undefined;
  }

  /** The clock of what the thread does next: to load, or the oldest task it has. A task waits its turn without a clock. */
  #watch(held: Held): void {
    held.stop();
    if (held.ready && held.waiting.size === 0) return;
    const kind = held.ready ? "sheet_task_ms" : "sheet_start_ms";
    held.stop = watchLimit(this.#limits[kind], () => this.#fail(`an opponent sheet worker hangs: it passed ${limitName(kind, this.#limits[kind])}`));
  }

  #settle(held: Held, answer: SheetAnswer | "ready"): void {
    if (this.#failure !== undefined) return;
    if (answer === "ready") held.ready = true;
    else {
      const { resolve, reject } = held.waiting.get(answer.id) as Waiting;
      held.waiting.delete(answer.id);
      if (held.waiting.size === 0) held.worker.unref();
      if ("defect" in answer) reject(new SheetPoolError(answer.defect));
      else resolve(answer.built);
    }
    this.#watch(held);
  }

  #fail(message: string): void {
    this.#failure ??= new SheetPoolError(message);
    // One thread less would only make the rest slower and hide the fault.
    for (const { worker, waiting, stop } of this.#threads) {
      stop();
      for (const { reject } of waiting.values()) reject(this.#failure);
      waiting.clear();
      void worker.terminate();
    }
  }

  /** The blocks of one Episode of `generation`, from the least loaded thread. */
  build(generation: number, task: SheetTask): Promise<BuiltSheets> {
    if (this.#failure !== undefined) return Promise.reject(this.#failure);
    return new Promise((resolve, reject) => {
      const id = this.#next++;
      const held = this.#threads.reduce((least, other) => (other.waiting.size < least.waiting.size ? other : least));
      held.waiting.set(id, { resolve, reject });
      if (held.ready && held.waiting.size === 1) this.#watch(held);
      held.worker.ref();
      held.worker.postMessage({ id, generation, task } satisfies SheetRequest);
    });
  }

  /** Ends every thread and waits for them. Safe to call twice. */
  async close(): Promise<void> {
    this.#fail("the opponent sheet workers are closed");
    await Promise.all(this.#threads.map(({ worker }) => worker.terminate()));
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

/** Which trapping scenarios the rebuild of the sheet blocks plays: `all` (the default) or `needed` (`trap-effects.ts`). A run's start settings say it. */
export const TRAP_SCENARIOS_ENV = "ARENEON_TRAP_SCENARIOS";
export function trapScenariosOf(env: Readonly<Record<string, string | undefined>>): TrapScenarios {
  const asked = env[TRAP_SCENARIOS_ENV] ?? "all";
  if (asked !== "all" && asked !== "needed") throw new SheetPoolError(`${TRAP_SCENARIOS_ENV} is all or needed`);
  return asked;
}

/** Builds the sheet blocks of a generation's writers in `workers` threads, which load while the generation plays. */
export async function sheetBuild(config: TrainingRunConfig, workers: number, generation: number, scenarios: TrapScenarios = trapScenariosOf(process.env)): Promise<SheetBuild> {
  const pool = await sharedSheetPool(jcs([workers, scenarios, config as unknown as Json]), () => new SheetPool(workers, { config, scenarios }));
  return (task) => pool.build(generation, task);
}
