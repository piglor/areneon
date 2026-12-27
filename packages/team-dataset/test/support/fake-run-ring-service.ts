// A stand-in for the inference service, in both of its lifetimes. Started as the driver starts it (`--run-id`, `--workers`, `--environment-dir`, `--stdio-base`, fixed
// arguments, `--preview` and `--battle`), it starts one fake session worker per `--workers` on its descriptors.
// Without `--control` it serves until its workers have exited (a worker ends when its input does). With `--control` it also speaks `service-control/1` on stdin and
// stdout: `reload` (replies `reloaded` with the digest of each role, which is also what the workers stamp), `status`, `stop` (or the end of stdin).
// ARGV_LOG: a file the start arguments go to; CONTROL_LOG: a file every control line received goes to. MODE: `ok`; `refuse-at-<g>` answers the reload of generation g with
// `refused` and keeps serving; `gate-fails-at-<g>` answers it `refused` and exits 1 (as a failed gate); `garbage-at-<g>` answers it with a line that is not JSON;
// `unasked-failed-at-<g>` answers it, then says `failed` unasked and exits 1; `die-at-<g>` is killed by itself right after that reload's reply; `traceback-die-at-<g>` writes a traceback to stderr and exits 1 on that reload, unanswered; `late-traceback-die-at-<g>` exits 1 on that reload, unanswered, while a process it left behind writes the traceback to stderr a moment after; `crash` exits 5 at once;
// `hang` never answers a reload; `worker-crash-at-<g>` makes the workers exit 3 on the request of generation g.
import { spawn, type ChildProcess } from "node:child_process";
import { createHash } from "node:crypto";
import { appendFileSync, closeSync, writeFileSync } from "node:fs";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";

const argv = process.argv.slice(2);
if (process.env.ARGV_LOG !== undefined) appendFileSync(process.env.ARGV_LOG, `${JSON.stringify(argv)}\n`);
const value = (name: string): string => argv[argv.indexOf(name) + 1] as string;
const mode = process.env.MODE ?? "ok";
const at = (name: string): number | undefined => (mode.startsWith(`${name}-at-`) ? Number(mode.slice(name.length + 4)) : undefined);
if (mode === "crash") {
  process.stderr.write("fake service: a worker could not map its ring\n");
  process.exit(5);
}
const digest = (role: string, id: string): string => createHash("sha256").update(`${role}:${id}`).digest("hex");
const served = (preview: string, battle: string): { preview: string; battle: string } => ({ preview: digest("preview", preview), battle: digest("battle", battle) });
const servedFile = `${value("--environment-dir")}/served.json`;
const publish = (now: { preview: string; battle: string }): void => writeFileSync(servedFile, JSON.stringify(now));
const count = Number(value("--workers"));
writeFileSync(`${value("--environment-dir")}/inference-env.json`, JSON.stringify({ workers: count }));
publish(served(value("--preview"), value("--battle")));
process.stderr.write(`dir ${value("--environment-dir")}\n`);
const control = argv.includes("--control");
if (!control) process.stderr.write(`pid ${process.pid}\n`);
const base = Number(value("--stdio-base"));
const worker = fileURLToPath(new URL("./fake-wave-session-process.ts", import.meta.url));
const children: ChildProcess[] = Array.from({ length: count }, (_, i) => {
  const child = spawn(process.execPath, [worker], { stdio: [base + 2 * i, base + 2 * i + 1, "inherit"], env: { ...process.env, SERVED_FILE: servedFile, MODE: mode } });
  for (const fd of [base + 2 * i, base + 2 * i + 1]) closeSync(fd);
  return child;
});
const ended = Promise.all(children.map((child) => new Promise<number>((resolve) => child.once("close", (code) => resolve(code ?? 1)))));
const stop = (code: number): never => {
  for (const child of children) child.kill("SIGTERM");
  process.exit(code);
};
const reply = (document: unknown): void => void process.stdout.write(`${JSON.stringify(document)}\n`);
if (!control) {
  const codes = await ended;
  process.exit(codes.some((code) => code !== 0) ? 1 : 0);
} else {
  process.stderr.write(`pid ${process.pid}\n`);
  for await (const line of createInterface({ input: process.stdin })) {
    if (process.env.CONTROL_LOG !== undefined) appendFileSync(process.env.CONTROL_LOG, `${line}\n`);
    const request = JSON.parse(line) as { kind: string; generation?: number; preview?: string; battle?: string };
    if (request.kind === "stop") stop(0);
    if (request.kind === "status") {
      reply({ kind: "status", workers_alive: true, replays: 0 });
      continue;
    }
    const generation = request.generation as number;
    if (mode === "hang") continue;
    if (at("traceback-die") === generation) {
      // The control channel ends first and the traceback comes a moment later, as a Python service's does when its interpreter shuts down.
      process.stdout.end();
      setTimeout(() => {
        process.stderr.write("Traceback (most recent call last):\nRuntimeError: CUDA out of memory\n", () => process.exit(1));
      }, 150);
      continue;
    }
    if (at("late-traceback-die") === generation) {
      // The service is gone before its traceback is written: a process it started, which outlives it, holds stderr open and writes it.
      const late = spawn("sh", ["-c", `sleep ${process.env.LATE_S ?? "0.15"}; echo 'Traceback (most recent call last):' >&2; echo 'RuntimeError: CUDA out of memory' >&2`], { stdio: ["ignore", "ignore", "inherit"], detached: true });
      late.unref();
      process.exit(1);
    }
    if (at("held-stderr-die") === generation) {
      // The service is gone, and a process it left behind never closes stderr: the test ends that process (its pid is a line of stderr).
      const holder = spawn("sleep", ["600"], { stdio: ["ignore", "ignore", "inherit"], detached: true });
      holder.unref();
      process.stderr.write(`pid ${holder.pid}\n`, () => process.exit(1));
      continue;
    }
    if (at("refuse") === generation) {
      reply({ kind: "refused", rule: "an id is refused" });
      continue;
    }
    if (at("gate-fails") === generation) {
      reply({ kind: "refused", rule: "RinvFailed: the gate failed" });
      stop(1);
    }
    if (at("garbage") === generation) {
      process.stdout.write("not json\n");
      continue;
    }
    if (process.env.FIXED_REPLY !== undefined) {
      reply(JSON.parse(process.env.FIXED_REPLY));
      continue;
    }
    const now = served(request.preview as string, request.battle as string);
    publish(now);
    reply({ kind: "reloaded", generation, gate: generation === 1 ? "full" : "probe", passed: true, served: now });
    if (at("unasked-failed") === generation) {
      reply({ kind: "failed", rule: "RuntimeError: a forward failed" });
      stop(1);
    }
    if (at("die") === generation) process.kill(process.pid, "SIGKILL");
  }
  stop(0); // the end of stdin
}
