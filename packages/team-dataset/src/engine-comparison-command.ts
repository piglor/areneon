// The command line of the comparison, shared by the script for public teams and the owner's own one, which brings the pool with their teams.

import { readFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { Worker } from "node:worker_threads";
import { type Engine, loadEngine, OwnerSessionError, type PoolSource, readTrainingRunConfig } from "@areneon/showdown-bridge";
import { type ComparisonCounts, ComparisonError, comparisonPlan, type ComparisonTask, compareEngines } from "./engine-comparison.ts";

export interface ComparisonPorts {
  /** Asked before any other file is read. */
  source: () => Promise<PoolSource>;
  /** Whether `source` holds the owner's teams. */
  owners: boolean;
  /** The module that plays one part: it gets the task as `workerData` and posts the counts. */
  thread: URL;
  engine?: Engine;
  out?: (text: string) => void;
  err?: (text: string) => void;
}

/** Plays one part in a thread. What went wrong in it is not passed on: it can quote a team. */
export function playInThread(thread: URL, task: ComparisonTask): Promise<ComparisonCounts> {
  return new Promise((resolve, reject) => {
    const failed = (): void => reject(new ComparisonError("a part of the comparison failed; the reason is withheld because it can name a team"));
    // Its own output is held back for the same reason.
    const worker = new Worker(thread, { workerData: task, stdout: true, stderr: true });
    worker.once("message", resolve);
    worker.once("error", failed);
    worker.once("exit", failed);
  });
}

/** The exit code: 0 for no difference, 1 for one or more, 2 when nothing can be said. */
export async function comparisonMain(argv: readonly string[], ports: ComparisonPorts): Promise<number> {
  const { out = console.log, err = console.error } = ports;
  try {
    const source = await ports.source();
    const { values } = parseArgs({ args: [...argv], options: { config: { type: "string" }, ledger: { type: "string" }, battles: { type: "string", default: "10000" }, processes: { type: "string", default: "4" } } });
    const [battles, processes] = [Number(values.battles), Number(values.processes)];
    if (values.config === undefined || values.ledger === undefined || !Number.isSafeInteger(battles) || battles < 1 || !Number.isSafeInteger(processes) || processes < 1) {
      throw new ComparisonError("--config CONFIG.json --ledger LEDGER.jsonl [--battles 10000] [--processes 4]");
    }
    const config = readTrainingRunConfig(JSON.parse(readFileSync(values.config, "utf8")));
    if (!ports.owners && config.private_pool !== undefined) throw new ComparisonError("this config names the owner's teams: they start the comparison with their own command");
    const engine = ports.engine ?? loadEngine();
    const plan = comparisonPlan({ config, pool: source(engine, config), ledger: readFileSync(values.ledger, "utf8"), engine });
    const report = await compareEngines(plan, battles, processes, (task) => playInThread(ports.thread, task));
    out(JSON.stringify(report, null, 2));
    return report.differing_battles === 0 ? 0 : 1;
  } catch (error) {
    const known = error instanceof ComparisonError || error instanceof OwnerSessionError;
    err(`compare-engines: ${known ? error.message : "failed before a battle was played; the reason is withheld because it can name a team"}`);
    return 2;
  }
}
