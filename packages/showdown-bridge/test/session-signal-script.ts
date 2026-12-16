// A session process whose native runner has a run-lifetime host that leaves a scratch directory (SIGNAL_DIR/scratch) and a marker when it begins a generation, removes the
// scratch directory and leaves another marker when it is closed, and whose generation never ends: a signal is the only way out. Not a test.
import { existsSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { runGenerationCli } from "../src/generation-cli.ts";
import { trainingTeamPool } from "../src/league-generation.ts";

const dir = process.env.SIGNAL_DIR as string;
const runner = Object.assign(() => new Promise<never>(() => undefined), {
  run_host: () => ({
    begin: () => {
      mkdirSync(join(dir, "scratch"), { recursive: true });
      writeFileSync(join(dir, "begun"), "");
      return Promise.resolve({ handle: {}, served: { preview: "1".repeat(64), battle: "2".repeat(64) } });
    },
    close: () => {
      rmSync(join(dir, "scratch"), { recursive: true, force: true });
      writeFileSync(join(dir, existsSync(join(dir, "scratch")) ? "closed-with-scratch" : "closed"), "");
      return Promise.resolve();
    },
  }),
});
process.exitCode = await runGenerationCli(process.argv.slice(2), console.log, (engine, config) => trainingTeamPool(engine, config.generation.excluded_abilities), process.argv[1], undefined, undefined, undefined, runner as never);
process.exit();
