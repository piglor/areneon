// Spike. Starts and ends the shadow's replay threads as a long run does, and prints the process's memory. Throwaway: never merged.
//   node [--no-wasm-code-gc] packages/team-dataset/scripts/thread-memory.ts <first round> <rounds> <threads>
import { loadEngine } from "@areneon/showdown-bridge";
import { ReplayPool } from "../src/native-wave-pool.ts";

const [first, rounds, threads] = process.argv.slice(2).map(Number) as [number, number, number];
const spec = { showdown_commit: loadEngine(process.env.SHOWDOWN_DIR || undefined).commit, backend_commit: "none", commands: {} };
const mib = (bytes: number): number => Math.round(bytes / 1024 / 1024);
const show = (round: number): void => {
  const m = process.memoryUsage();
  console.log(JSON.stringify({ round, rss: mib(m.rss), heap: mib(m.heapUsed), external: mib(m.external), seconds: Math.round(process.uptime()) }));
};
show(first);
for (let round = first + 1; round <= rounds; round++) {
  const pool = new ReplayPool(threads, spec, undefined, 120_000);
  pool.warm();
  await pool.close(); // each thread answers the end only after it has loaded its files
  if (round % 25 === 0 || round === rounds) show(round);
}
