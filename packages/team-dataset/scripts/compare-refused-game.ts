// Plays the kept record of a refused game again, on the pinned Showdown and on the installed native engine, and says where the two first differ:
//   node packages/team-dataset/scripts/compare-refused-game.ts <run>/generations/g000012/refused-games/game-7-0123456789ab.json
// The native module is named by ARENEON_NINJASK_PYTHON, ARENEON_NINJASK_PYTHONPATH and ARENEON_NINJASK_DATA, as for a run. Exit code 1: it could not be played.
import { fileURLToPath } from "node:url";
import { nativeBattleBackend, nativeServerCommand } from "@areneon/native-engine-bridge";
import { loadEngine, PINNED_NINJASK_COMMIT } from "@areneon/showdown-bridge";
import { replayCommand } from "../src/refused-game-cli.ts";

const engine = loadEngine();
const { ARENEON_NINJASK_PYTHON: python = "", ARENEON_NINJASK_PYTHONPATH: module = "", ARENEON_NINJASK_DATA: data = "" } = process.env;
const started: { closeAndWait(): Promise<void> }[] = [];
try {
  const text = await replayCommand(process.argv.slice(2), {
    engine,
    open: ({ format_id }) => {
      const command = nativeServerCommand({ repoRoot: fileURLToPath(new URL("../../../", import.meta.url)), python, module, data, format: format_id });
      const backend = nativeBattleBackend(engine, { command, backend_commit: PINNED_NINJASK_COMMIT, mode: "natural", judge: "all" });
      started.push(backend);
      return backend;
    },
  });
  process.stdout.write(`${text}\n`);
} catch (error) {
  process.stderr.write(`${(error as Error).message}\n`);
  process.exitCode = 1;
} finally {
  await Promise.all(started.map((backend) => backend.closeAndWait()));
}
