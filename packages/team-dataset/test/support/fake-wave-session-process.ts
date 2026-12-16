// A stand-in for the Rust worker in session mode (`--requests session`): it serves one `wave-request/1` line after another until its input ends, answering each with
// its records and a done line. The weights it was served are read from `SERVED_FILE` at every request (as the real worker reads the environment file again), and stamped
// into each record's channels, so a record shows which weights played it. MODE: `ok`; `crash-at-<generation>` exits 3 after the first record of that generation's request.
import { readFileSync } from "node:fs";
import { createInterface } from "node:readline";
import { parseWaveRequest } from "../../src/native-wave-request.ts";
import { recordFor } from "./fake-wave-host.ts";

const mode = process.env.MODE ?? "ok";
const parent = process.ppid;
// As the real worker dies with its service (PR_SET_PDEATHSIG): this one polls for it.
setInterval(() => {
  try {
    process.kill(parent, 0);
  } catch {
    process.exit(4);
  }
}, 50).unref();
const say = (value: unknown): void => void process.stdout.write(`${JSON.stringify(value)}\n`);
for await (const line of createInterface({ input: process.stdin })) {
  const request = parseWaveRequest(JSON.parse(line));
  await new Promise((resolve) => setTimeout(resolve, Number(process.env.DELAY_MS ?? 0)));
  const stamp = readFileSync(process.env.SERVED_FILE as string, "utf8");
  let first = true;
  for (const entry of request.entries) {
    const record = recordFor(entry, request);
    say({ kind: "record", record: { ...record, channels: { ...record.channels, fake_served: stamp, fake_generation: request.generation } } });
    if (first && mode === `crash-at-${request.generation}`) process.exit(3);
    first = false;
  }
  say({ kind: "done", games: request.entries.length });
}
