// The M-C measurement window's gates: `preconditions` (refuses to start) and `verdict` (ratio and go/no-go of a finished window).
// See docs/training-run.md, "The M-C measurement window", and `src/throughput/mc-window.ts`.
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { runMcWindowCli } from "../src/throughput/mc-window-cli.ts";

process.exitCode = runMcWindowCli(process.argv.slice(2), {
  out: (line) => console.log(line),
  err: (line) => console.error(line),
  repoRoot: fileURLToPath(new URL("../../..", import.meta.url)),
  env: process.env,
  run: (command, args, cwd) => {
    const result = spawnSync(command, [...args], { cwd, encoding: "utf8", maxBuffer: 1 << 26 });
    return { code: result.status ?? 1, stdout: result.stdout ?? "" };
  },
});
