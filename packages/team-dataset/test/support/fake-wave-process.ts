// A stand-in for the wave host process: reads the request line, answers by MODE (an environment variable): `ok` records and a done line, `crash` one record
// then exit 3, `signal` kills itself, `garbage` a line that is not JSON, `unknown` a line with an unknown kind, `stderr` a line on stderr first, `hang` its pid on stderr, one record, then waits.
// ARGV_LOG names a file its arguments are appended to (one JSON line), unless it was started with none (as a worker of the fake service).
import { appendFileSync } from "node:fs";
import { createInterface } from "node:readline";
import { parseWaveRequest } from "../../src/native-wave-request.ts";
import { recordFor, stepsFor } from "./fake-wave-host.ts";

const argv = process.argv.slice(2);
if (process.env.ARGV_LOG !== undefined && argv.length > 0) appendFileSync(process.env.ARGV_LOG, `${JSON.stringify(argv)}\n`);
const lines = createInterface({ input: process.stdin });
const first = await new Promise<string>((resolve) => lines.once("line", resolve));
lines.close();
// The request is read through the protocol's own checks: a request a real host could not rebuild is a failure here too.
const request = parseWaveRequest(JSON.parse(first));
const say = (value: unknown): void => void process.stdout.write(`${JSON.stringify(value)}\n`);
const record = (entry: (typeof request.entries)[number]) => ({ kind: "record", record: recordFor(entry, request), steps: stepsFor(entry) });
const mode = process.env.MODE ?? "ok";
if (mode === "stderr") process.stderr.write("a line on stderr\n");
if (mode === "hang") process.stderr.write(`pid ${process.pid}\n`);
if (mode === "garbage") process.stdout.write("not json\n");
else if (mode === "unknown") say({ kind: "banana" });
else if (mode === "signal") process.kill(process.pid, "SIGKILL");
else {
  const [entry, ...rest] = request.entries;
  if (entry !== undefined) say(record(entry));
  if (mode === "crash") process.exit(3);
  if (mode === "hang") setInterval(() => undefined, 1000);
  else {
    for (const more of rest) say(record(more));
    say({ kind: "done", games: request.entries.length + (mode === "wrongcount" ? 1 : 0), ...(mode === "reports" ? { seat_reports: [] } : {}), ...(mode === "stages" ? { stats: { cycles: request.threads }, stages: { engine_ns: 1, reducer_encoder_ns: 2, policy_ns: 3, sampler_ns: 4 } } : {}) });
  }
}
if (mode === "afterdone") say({ kind: "done", games: request.entries.length });
