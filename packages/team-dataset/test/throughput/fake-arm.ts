// A stand-in arm for the throughput harness tests: a process tree with a known amount of CPU burnt and known counts, run as
//   node fake-arm.ts --children N --burn-ms M --hold-ms H --games G --decisions D [--report FILE] [--exit CODE] [--survivor]
// --stages name=ms,... is the stage list the report carries (default burn=0). Every process burns M ms of CPU (it spins until process.cpuUsage() says so), the root waits H ms without CPU, then writes an ArmReport.
import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
import { Worker } from "node:worker_threads";
import { parseArgs } from "node:util";

const { values } = parseArgs({
  options: {
    children: { type: "string", default: "0" },
    "burn-ms": { type: "string", default: "0" },
    "hold-ms": { type: "string", default: "0" },
    games: { type: "string", default: "0" },
    decisions: { type: "string", default: "0" },
    report: { type: "string" },
    exit: { type: "string", default: "0" },
    survivor: { type: "boolean", default: false },
    "survivor-file": { type: "string" },
    leaf: { type: "boolean", default: false },
    gpu: { type: "boolean", default: false },
    // the wave arm's stand-ins: the command line a wave launcher is named by, the stages it reports (name=ms,...), a thread that burns CPU beside the main one, and the environment it was given
    "native-wave": { type: "boolean", default: false },
    stages: { type: "string", default: "burn=0" },
    "thread-burn-ms": { type: "string", default: "0" },
    "echo-env": { type: "string" },
    // the inference service and the Rust workers of a wave arm with workers: a child named like the service, and N children whose program is named areneon-wave-worker, each burning CPU
    "service-burn-ms": { type: "string", default: "-1" },
    workers: { type: "string", default: "0" },
    // the worker count the launcher reports (a real launcher repeats the harness's native_workers)
    "workers-arg": { type: "string" },
    "worker-burn-ms": { type: "string", default: "0" },
  },
});

const burn = (ms: number): void => {
  const target = ms * 1000;
  for (let usage = process.cpuUsage(); usage.user + usage.system < target; usage = process.cpuUsage()) {
    // spin
  }
};
const sleep = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));

const burnMs = Number(values["burn-ms"]);
if (values.leaf === true) {
  burn(burnMs);
  process.exit(0);
}

const self = process.argv[1] as string;
const children = Array.from({ length: Number(values.children) }, () => new Promise<void>((resolve) => spawn(process.execPath, [self, "--leaf", "--burn-ms", String(burnMs)], { stdio: "ignore" }).on("exit", () => resolve())));
const serviceBurn = Number(values["service-burn-ms"]);
const service = serviceBurn < 0 ? [] : [new Promise<void>((resolve) => spawn(process.execPath, ["-e", `const end = ${serviceBurn * 1000}; while (process.cpuUsage().user + process.cpuUsage().system < end) {}`, "areneon_ml.native_play.service"], { stdio: "ignore" }).on("exit", () => resolve()))];
const workers = Array.from({ length: Number(values.workers) }, () => new Promise<void>((resolve) => spawn(process.execPath, [self, "--leaf", "--burn-ms", values["worker-burn-ms"] as string], { stdio: "ignore", argv0: "areneon-wave-worker" }).on("exit", () => resolve())));
if (values.survivor === true) {
  const stray = spawn(process.execPath, ["-e", "setTimeout(() => {}, 60000)"], { stdio: "ignore" }); // outlives the arm, in its process group
  stray.unref();
  if (values["survivor-file"] !== undefined) writeFileSync(values["survivor-file"], String(stray.pid));
}
// a thread that spins until it has used that much CPU of its own (the GPU-issuing thread of a wave host): its CPU is part of the process's
const threadBurnMs = Number(values["thread-burn-ms"]);
const thread = threadBurnMs === 0 ? Promise.resolve() : new Promise<void>((resolve) => new Worker(`const end = ${threadBurnMs * 1000}; while (process.threadCpuUsage().user + process.threadCpuUsage().system < end) {}`, { eval: true }).on("exit", () => resolve()));
burn(burnMs);
await Promise.all([...children, ...service, ...workers, thread]);
if (values["echo-env"] !== undefined) writeFileSync(values["echo-env"], JSON.stringify({ rayon: process.env.RAYON_NUM_THREADS, native: process.env.ARENEON_NATIVE_THREADS }));
await sleep(Number(values["hold-ms"]));
if (values.report !== undefined) {
  const hash = (c: string): string => c.repeat(64);
  writeFileSync(
    values.report,
    JSON.stringify({
      schema_version: 1,
      arm: { id: "fake", label: "Fake arm", parameters: [{ name: "children", value: Number(values.children) }, ...(values["workers-arg"] === undefined ? [] : [{ name: "native_workers", value: Number(values["workers-arg"]) }])] },
      plan: { pool_id: "fake-pool", pool_hash: hash("1"), plan_hash: null, config_hash: null },
      counts: { games: Number(values.games), games_forfeited: 0, games_on_showdown: 0, decisions: Number(values.decisions), scripted_decisions: 0 },
      phases: [{ name: "play", kind: "play", wall_ms: Number(values["hold-ms"]), cpu_ms: null }],
      stages: values.stages
        .split(",")
        .map((pair) => ({ name: pair.split("=")[0] as string, ms: Number(pair.split("=")[1]) }))
        .sort((a, b) => (a.name < b.name ? -1 : 1)),
      gpu_used: values.gpu === true,
    }),
  );
}
process.exit(Number(values.exit));
