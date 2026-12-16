// A stand-in for the inference service: what the real one does with its descriptors, with the fake wave process as every worker. It is started as the driver
// starts the service (`--run-id`, `--workers`, `--environment-dir`, `--stdio-base`, plus fixed arguments), starts one worker per `--workers` on its descriptors
// `stdio-base + 2i` and `+ 1`, waits for them, and exits 1 if one failed (as the service names a failed worker). MODE is the workers' (see fake-wave-process.ts) except
// `service-crash` (exit 5 at once, no worker), `service-fail` (workers ok, exit 1), `service-signal` (kills itself) and `service-hang` (pid on stderr, waits).
// ARGV_LOG names a file the arguments are appended to (one JSON line).
import { spawn } from "node:child_process";
import { appendFileSync, closeSync } from "node:fs";
import { fileURLToPath } from "node:url";

const argv = process.argv.slice(2);
if (process.env.ARGV_LOG !== undefined) appendFileSync(process.env.ARGV_LOG, `${JSON.stringify(argv)}\n`);
const value = (name: string): string => argv[argv.indexOf(name) + 1] as string;
const mode = process.env.MODE ?? "ok";
if (mode === "service-crash") {
  process.stderr.write("fake service: a worker could not map its ring\n");
  process.exit(5);
}
if (mode === "service-signal") process.kill(process.pid, "SIGKILL");
if (mode === "service-hang") {
  process.stderr.write(`pid ${process.pid}\n`);
  setInterval(() => undefined, 1000);
} else {
  const count = Number(value("--workers"));
  // The ring name the real service gives worker i, held to what the worker accepts (`ring_name_ok` of worker/mod.rs): a leading slash, a lowercase hex run id of at most 32, a decimal index.
  for (let i = 0; i < count; i++) if (!/^\/areneon-ring-[0-9a-f]{1,32}-[0-9]+$/.test(`/areneon-ring-${value("--run-id")}-${i}`)) process.exit(6);
  const base = Number(value("--stdio-base"));
  const worker = fileURLToPath(new URL("./fake-wave-process.ts", import.meta.url));
  const codes = await Promise.all(
    Array.from({ length: count }, (_, i) => {
      const workerMode = mode === "service-fail" || mode === "service-late-signal" ? "ok" : mode === "linger" ? "crash" : mode === "worker-one-crashes" ? (i === 1 ? "crash" : "ok") : mode;
      const child = spawn(process.execPath, [worker], { stdio: [base + 2 * i, base + 2 * i + 1, "inherit"], env: { ...process.env, MODE: workerMode } });
      for (const fd of [base + 2 * i, base + 2 * i + 1]) closeSync(fd); // as the real service: the driver sees end of file when the worker dies
      return new Promise<number>((resolve) => child.once("close", (code) => resolve(code ?? 1)));
    }),
  );
  if (mode === "service-late-signal") process.kill(process.pid, "SIGKILL");
  if (mode === "linger") {
    process.stderr.write(`pid ${process.pid}\n`);
    setInterval(() => undefined, 1000);
  } else process.exit(mode === "service-fail" || codes.some((code) => code !== 0) ? 1 : 0);
}
