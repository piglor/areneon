// The command line of `scripts/preview-practice.ts`: the parent that hands out the games, and the processes that play them.

import { readFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { readLabelDesign, readMatchDesign, readQueryDesign } from "../preview-labels/designs.ts";
import { runLabels, runMatches, runQueries } from "../preview-labels/run.ts";
import { type BaseDesign, PracticeError, readDesign } from "./design.ts";
import { answer } from "./jobs.ts";
import { openOutput } from "./output.ts";
import { type Child, serve, startProcesses, Stopped } from "./processes.ts";
import { type RunOptions, runPractice } from "./run.ts";
import { openSetup, type PlayedDesign, type Setup, type SetupFiles } from "./setup.ts";

export const EXIT_STOPPED = 75;
const PROGRESS_MS = 60_000;

type Options = Omit<RunOptions, "design"> & { readonly units?: number };
const experiment = <D extends BaseDesign>(read: (value: unknown) => D, run: (o: Options & { design: D }) => Promise<void>) => (value: unknown): { design: PlayedDesign; run(o: Options): Promise<void> } => {
  const design = read(value);
  return { design, run: (o) => run({ ...o, design }) };
};
/** What `--kind` may be: how its design is read, and what is played. */
const KINDS = {
  practice: experiment(readDesign, runPractice),
  labels: experiment(readLabelDesign, runLabels),
  queries: experiment(readQueryDesign, runQueries),
  matches: experiment(readMatchDesign, runMatches),
};

interface Arguments {
  readonly design: PlayedDesign;
  readonly run: (o: Options) => Promise<void>;
  readonly files: SetupFiles;
  readonly out: string;
  readonly processes: number;
  readonly machine: string;
  readonly minutes: number;
  readonly units?: number;
}

export function readArguments(argv: readonly string[]): Arguments {
  const text = { type: "string" } as const;
  const { values } = parseArgs({ args: [...argv], options: { kind: text, design: text, "run-dir": text, "opponent-run-dir": text, datasets: text, python: text, out: text, processes: text, machine: text, minutes: text, units: text } });
  const need = (name: keyof typeof values): string => {
    const value = values[name];
    if (value === undefined) throw new PracticeError(`--${name} is required`);
    return value;
  };
  const processes = Number(values.processes ?? 1);
  const minutes = Number(values.minutes ?? Infinity);
  const units = values.units === undefined ? undefined : Number(values.units);
  if (units !== undefined && !(Number.isInteger(units) && units > 0)) throw new PracticeError("--units is a positive number");
  if (!Number.isInteger(processes) || processes < 1 || !(minutes >= 0)) throw new PracticeError("--processes and --minutes are positive numbers");
  const kind = values.kind ?? "practice";
  if (!Object.hasOwn(KINDS, kind)) throw new PracticeError(`--kind is one of ${Object.keys(KINDS).join(", ")}`);
  return {
    ...KINDS[kind as keyof typeof KINDS](JSON.parse(readFileSync(need("design"), "utf8"))),
    files: { run_dir: need("run-dir"), ...(values["opponent-run-dir"] === undefined ? {} : { opponent_run_dir: values["opponent-run-dir"] }), datasets_dir: need("datasets"), python: need("python") },
    out: need("out"),
    processes,
    machine: values.machine ?? "unnamed",
    minutes,
    ...(units === undefined ? {} : { units }),
  };
}

export interface Host {
  fork(): Child;
  log(text: string): void;
  onSignal(stop: () => void): void;
}

export async function practiceMain(argv: readonly string[], host: Host): Promise<number> {
  const { design, run, out, processes: count, machine, minutes, units } = readArguments(argv);
  const { finished, append } = openOutput(out, design);
  const pool = startProcesses(count, () => host.fork());
  host.onSignal(() => pool.stop());
  const timer = Number.isFinite(minutes) ? setTimeout(() => pool.stop(), minutes * 60_000) : undefined;
  try {
    await pool.ready;
    const start = performance.now();
    let first: number | undefined;
    let told = -PROGRESS_MS;
    await run({
      ask: pool.ask,
      processes: count,
      finished,
      machine,
      ...(units === undefined ? {} : { units }),
      line: append,
      now: () => performance.now(),
      progress: (done, planned) => {
        const at = performance.now() - start;
        first ??= done;
        if (at - told < PROGRESS_MS && done < planned) return;
        told = at;
        const rate = (done - first) / (at / 1000);
        host.log(`${done} of ${planned} done${rate > 0 ? `, ${rate.toFixed(2)} a second, about ${Math.ceil((planned - done) / rate / 60)} minutes left` : ""}`);
      },
    });
    host.log("finished");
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

export async function servePractice(argv: readonly string[], parent: Parameters<typeof serve>[0], open: (design: PlayedDesign, files: SetupFiles) => Setup = openSetup): Promise<void> {
  const { design, files } = readArguments(argv);
  await serve(parent, async () => {
    const setup = open(design, files);
    await setup.start();
    return (job) => answer(setup, job);
  });
}
