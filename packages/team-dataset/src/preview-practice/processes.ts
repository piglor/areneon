// The game-playing processes and the queue in front of them. Each process holds its own engine and policy worker and answers one job at a
// time; jobs are handed out in the order they were asked for. A process that fails or ends fails the run: nothing is retried here,
// because a finished unit is kept and the same command goes on from it.

import type { ChildProcess } from "node:child_process";
import { PracticeError } from "./design.ts";
import type { Ask, Job } from "./jobs.ts";

export type Reply = { readonly kind: "ready" } | { readonly kind: "answer"; readonly value: unknown } | { readonly kind: "error"; readonly message: string };

/** The part of a child process the queue uses. */
export type Child = Pick<ChildProcess, "send" | "on" | "kill">;

interface Waiting {
  readonly job: Job;
  resolve(value: unknown): void;
  reject(error: Error): void;
}

export class Stopped extends Error {
  override name = "Stopped";
}

export interface Processes {
  readonly ask: Ask;
  /** Resolves when every process is ready to play. */
  readonly ready: Promise<undefined>;
  /** Refuse the jobs that have not started, and new ones. */
  stop(): void;
  close(): void;
}

export function startProcesses(count: number, fork: (index: number) => Child): Processes {
  const queue: Waiting[] = [];
  const idle: number[] = [];
  const running = new Map<number, Waiting>();
  let ended: Error | undefined;
  let started = 0;
  const ready = Promise.withResolvers<undefined>();
  const next = (): void => {
    while (queue.length > 0 && idle.length > 0) {
      const index = idle.shift() as number;
      const waiting = queue.shift() as Waiting;
      running.set(index, waiting);
      (children[index] as Child).send(waiting.job as never);
    }
  };
  const refuse = (error: Error): void => {
    ended ??= error;
    for (const waiting of queue.splice(0)) waiting.reject(error);
  };
  const failed = (error: Error): void => {
    refuse(error);
    for (const waiting of running.values()) waiting.reject(error);
    running.clear();
    ready.reject(error);
  };
  const children = Array.from({ length: count }, (_, index) => {
    const child = fork(index);
    child.on("message", (reply: Reply) => {
      if (reply.kind === "error") return failed(new PracticeError(`a game process failed: ${reply.message}`));
      if (reply.kind === "ready") {
        started += 1;
        if (started === count) ready.resolve(undefined);
      } else {
        running.get(index)?.resolve(reply.value);
        running.delete(index);
      }
      idle.push(index);
      next();
    });
    child.on("exit", (code) => failed(new PracticeError(`a game process ended (${String(code)})`)));
    return child;
  });
  return {
    ready: ready.promise,
    ask: ((job: Job) =>
      new Promise<unknown>((resolve, reject) => {
        if (ended !== undefined) return reject(ended);
        queue.push({ job, resolve, reject });
        next();
      })) as Ask,
    stop: () => refuse(new Stopped("stopped before every game was played")),
    close: () => {
      for (const child of children) child.kill();
    },
  };
}

/** The other side: answer the parent's jobs one after another. */
export async function serve(parent: { send(reply: Reply): void; on(event: "message", listener: (job: Job) => void): void }, open: () => Promise<(job: Job) => Promise<unknown>>): Promise<void> {
  const attempt = async (work: () => Promise<Reply>): Promise<void> => {
    try {
      parent.send(await work());
    } catch (error) {
      parent.send({ kind: "error", message: (error as Error).message });
    }
  };
  let handle: ((job: Job) => Promise<unknown>) | undefined;
  parent.on("message", (job) => void attempt(async () => ({ kind: "answer", value: await (handle as NonNullable<typeof handle>)(job) })));
  await attempt(async () => {
    handle = await open();
    return { kind: "ready" };
  });
}
