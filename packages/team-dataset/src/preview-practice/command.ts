// The command line of `scripts/preview-practice.ts`: the parent that hands out the games, and the processes that play them.

import { readFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { type PracticeDesign, PracticeError, readDesign } from "./design.ts";
import { answer } from "./jobs.ts";
import { openOutput } from "./output.ts";
import { type Child, serve, startProcesses, Stopped } from "./processes.ts";
import { runPractice } from "./run.ts";
import { openSetup, type Setup, type SetupFiles } from "./setup.ts";

export const EXIT_STOPPED = 75;
const PROGRESS_MS = 60_000;

interface Arguments {
  readonly design: PracticeDesign;
  readonly files: SetupFiles;
  readonly out: string;
  readonly processes: number;
  readonly machine: string;
  readonly minutes: number;
}

export function readArguments(argv: readonly string[]): Arguments {
  const text = { type: "string" } as const;
  const { values } = parseArgs({ args: [...argv], options: { design: text, "run-dir": text, datasets: text, python: text, out: text, processes: text, machine: text, minutes: text } });
  const need = (name: keyof typeof values): string => {
    const value = values[name];
    if (value === undefined) throw new PracticeError(`--${name} is required`);
    return value;
  };
  const processes = Number(values.processes ?? 1);
  const minutes = Number(values.minutes ?? Infinity);
  if (!Number.isInteger(processes) || processes < 1 || !(minutes >= 0)) throw new PracticeError("--processes and --minutes are positive numbers");
  return {
    design: readDesign(JSON.parse(readFileSync(need("design"), "utf8"))),
    files: { run_dir: need("run-dir"), datasets_dir: need("datasets"), python: need("python") },
    out: need("out"),
    processes,
    machine: values.machine ?? "unnamed",
    minutes,
  };
}

export interface Host {
  fork(): Child;
  log(text: string): void;
  onSignal(stop: () => void): void;
}

export async function practiceMain(argv: readonly string[], host: Host): Promise<number> {
  const { design, out, processes: count, machine, minutes } = readArguments(argv);
  const { finished, append } = openOutput(out, design);
  const pool = startProcesses(count, () => host.fork());
  host.onSignal(() => pool.stop());
  const timer = Number.isFinite(minutes) ? setTimeout(() => pool.stop(), minutes * 60_000) : undefined;
  try {
    await pool.ready;
    const start = performance.now();
    let first: number | undefined;
    let told = -PROGRESS_MS;
    await runPractice({
      design,
      ask: pool.ask,
      processes: count,
      finished,
      machine,
      line: append,
      now: () => performance.now(),
      progress: (done, planned) => {
        const at = performance.now() - start;
        first ??= done;
        if (at - told < PROGRESS_MS && done < planned) return;
        told = at;
        const rate = (done - first) / (at / 1000);
        host.log(`${done} of ${planned} games${rate > 0 ? `, ${rate.toFixed(2)} a second, about ${Math.ceil((planned - done) / rate / 60)} minutes left` : ""}`);
      },
    });
    host.log("every game is played");
    return 0;
  } catch (error) {
    if (!(error instanceof Stopped)) throw error;
    host.log("stopped; the same command goes on from here");
    return EXIT_STOPPED;
  } finally {
    clearTimeout(timer);
    pool.close();
  }
}

export async function servePractice(argv: readonly string[], parent: Parameters<typeof serve>[0], open: (design: PracticeDesign, files: SetupFiles) => Setup = openSetup): Promise<void> {
  const { design, files } = readArguments(argv);
  await serve(parent, async () => {
    const setup = open(design, files);
    await setup.start();
    return (job) => answer(setup, job);
  });
}
