// A stand-in for the wave host process: reads the request line, answers by MODE (an environment variable): `ok` records and a done line, `crash` one record
// then exit 3, `signal` kills itself, `garbage` a line that is not JSON, `unknown` a line with an unknown kind, `stderr` a line on stderr first, `hang` its pid on stderr, one record, then waits.
import { createInterface } from "node:readline";
import { recordFor, stepsFor } from "./fake-wave-host.ts";

const lines = createInterface({ input: process.stdin });
const first = await new Promise<string>((resolve) => lines.once("line", resolve));
lines.close();
const request = JSON.parse(first) as { attempt: number; ledger_hash: string; entries: { game: number; seed: string; teams: { p1: number; p2: number } }[] };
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
    say({ kind: "done", games: request.entries.length });
  }
}
