// One thread of `compare-engines.ts`: plays its part of the comparison and posts the counts. The teams come through memory, never a file.
import { fileURLToPath } from "node:url";
import { parentPort, workerData } from "node:worker_threads";
import { nativeBattleBackend, nativeServerCommand } from "@areneon/native-engine-bridge";
import { loadEngine, PINNED_NINJASK_COMMIT } from "@areneon/showdown-bridge";
import { compareBattlesOf, type ComparisonTask } from "../src/engine-comparison.ts";

const engine = loadEngine();
const { ARENEON_NINJASK_PYTHON: python = "", ARENEON_NINJASK_PYTHONPATH: module = "", ARENEON_NINJASK_DATA: data = "" } = process.env;
const started: { closeAndWait(): Promise<void> }[] = [];
try {
  const counts = await compareBattlesOf(engine, workerData as ComparisonTask, (format) => {
    // Quiet: a crash of the engine could print a team, and the server's stderr would go past this thread to the terminal.
    const command = { ...nativeServerCommand({ repoRoot: fileURLToPath(new URL("../../../", import.meta.url)), python, module, data, format }), quiet: true };
    const backend = nativeBattleBackend(engine, { command, backend_commit: PINNED_NINJASK_COMMIT, mode: "natural", judge: "all" });
    started.push(backend);
    return backend;
  });
  parentPort?.postMessage(counts);
} finally {
  await Promise.all(started.map((backend) => backend.closeAndWait()));
}
