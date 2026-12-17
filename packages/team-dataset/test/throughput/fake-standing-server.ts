// A stand-in for `python -m areneon_ml.loop.native_standing --serve`: one request line in, one reply line out, until its input ends. A request for generation 0 is answered with an error; a request for generation 13 makes it exit (a server that is killed).
import { writeFileSync } from "node:fs";
import { createInterface } from "node:readline";

const burn = (ms: number): void => {
  for (let usage = process.cpuUsage(); usage.user + usage.system < ms * 1000; usage = process.cpuUsage()) {
    // busy: the server's CPU is what the harness counts
  }
};
burn(Number(process.env.FAKE_START_MS ?? "0"));
for await (const line of createInterface({ input: process.stdin })) {
  const request = JSON.parse(line) as { generation: number; state_out: string };
  if (request.generation === 13) process.exit(9);
  if (request.generation === 0) {
    process.stdout.write(`${JSON.stringify({ error: "native-standing: --generation must be at least 1" })}\n`);
    continue;
  }
  if (process.env.FAKE_REPLY === "garbage") {
    process.stdout.write("not json\n");
    continue;
  }
  if (process.env.FAKE_REPLY === "wrong") {
    process.stdout.write(`${JSON.stringify({ state: "/other.json" })}\n`);
    continue;
  }
  burn(Number(process.env.FAKE_BUILD_MS ?? "0"));
  writeFileSync(request.state_out, `${process.pid} ${request.generation}\n`);
  process.stdout.write(`${JSON.stringify({ state: request.state_out })}\n`);
}
