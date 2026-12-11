// The wave host as a child process (ADR-032 section 1): one JSON request line on its stdin, then its answer as JSON lines on its stdout (`parseWaveEvent`).
// Nothing but the request reaches the child through the pipe and nothing but its lines is read back; its stderr goes to `onStderr` (default: dropped).
// A child that cannot start, exits with a code or a signal, or says something unreadable is a `WaveHostError` naming the rule that broke, never a message of the child.
import { type ChildProcess, spawn } from "node:child_process";
import { createInterface } from "node:readline";
import { parseWaveEvent, type WaveEvent, type WaveHost, WaveHostError, type WaveRequest } from "./native-wave-host.ts";

export interface ProcessWaveHostOptions {
  command: string;
  args?: readonly string[];
  env?: NodeJS.ProcessEnv;
  cwd?: string;
  onStderr?: (line: string) => void;
}

const ignore = (): void => undefined;

export function processWaveHost(options: ProcessWaveHostOptions): WaveHost {
  const children = new Set<ChildProcess>();
  return {
    async *play(request: WaveRequest): AsyncGenerator<WaveEvent> {
      const child = spawn(options.command, [...(options.args ?? [])], { stdio: ["pipe", "pipe", "pipe"], ...(options.env === undefined ? {} : { env: options.env }), ...(options.cwd === undefined ? {} : { cwd: options.cwd }) });
      children.add(child);
      const ended = new Promise<{ code: number | null; signal: NodeJS.Signals | null }>((resolve, reject) => {
        child.once("error", () => reject(new WaveHostError("the wave host process could not be started")));
        child.once("close", (code, signal) => resolve({ code, signal }));
      });
      ended.catch(ignore); // read below; an unread rejection must not end the process
      child.stdin.on("error", ignore); // a child that exits before reading its request: its exit says why
      createInterface({ input: child.stderr }).on("line", (line) => options.onStderr?.(line));
      child.stdin.end(`${JSON.stringify(request)}\n`);
      try {
        for await (const line of createInterface({ input: child.stdout })) {
          let value: unknown;
          try {
            value = JSON.parse(line);
          } catch {
            throw new WaveHostError("a wave host line is not JSON");
          }
          yield parseWaveEvent(value);
        }
        const { code, signal } = await ended;
        if (signal !== null) throw new WaveHostError(`the wave host was stopped by signal ${signal}`);
        if (code !== 0) throw new WaveHostError(`the wave host exited with code ${String(code)}`);
      } finally {
        children.delete(child);
        if (child.exitCode === null && child.signalCode === null) child.kill("SIGKILL");
      }
    },
    close(): Promise<void> {
      for (const child of children) child.kill("SIGKILL");
      children.clear();
      return Promise.resolve();
    },
  };
}
