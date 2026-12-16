// A process that holds a run-lifetime ring host over the fake service and plays a slow wave, closing the host when it is signalled (as a session does). Not a test.
// Prints `ready` once the wave is in play, and the run id and scratch directory of the service first.
import { closeOnSignals } from "@areneon/showdown-bridge";
import { fileURLToPath } from "node:url";
import { runRingHost } from "../../src/native-wave-run-ring.ts";
import { requestOf, selfEntry } from "./wave-pool.ts";

const host = runRingHost({
  command: process.execPath,
  args: [fileURLToPath(new URL("./fake-run-ring-service.ts", import.meta.url))],
  workers: 2,
  run_dir: "/r",
  env: { ...process.env, MODE: "ok", DELAY_MS: "60000" },
  run_id: () => process.env.RUN_ID as string,
  onStderr: (line) => void ((line.startsWith("pid ") || line.startsWith("dir ")) && process.stdout.write(`${line}\n`)),
});
closeOnSignals(() => host.close());
const ids = { preview: "a".repeat(64), battle: "b".repeat(64) };
await host.begin({ generation: 1, ...ids });
const playing = (async () => {
  for await (const event of host.wave.play(requestOf([selfEntry(0), selfEntry(1)], { generation: 1, attempt: 1, ledger_hash: "l" }, 2))) void event;
})();
playing.catch(() => undefined);
process.stdout.write("ready\n");
await new Promise(() => undefined);
