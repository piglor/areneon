// For the test of a session whose driver dies. Not a test. `driver`: starts a session process, asks it for one generation and waits (it is killed there), or with
// ORPHAN_CLOSE=1 closes the session's input and lives on. Without it: that session, whose generation writes one line to ORPHAN_DIR/written every few
// milliseconds for a second and then leaves ORPHAN_DIR/finished.
import { spawn } from "node:child_process";
import { appendFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { runSession } from "../src/generation-session.ts";

const dir = process.env.ORPHAN_DIR as string;
if (process.argv[2] === "driver") {
  const session = spawn(process.execPath, [process.argv[1] as string], { stdio: ["pipe", "pipe", "inherit"] });
  session.stdout.resume();
  writeFileSync(join(dir, "session.pid"), String(session.pid));
  session.stdin.write(`${JSON.stringify({ kind: "generation", generation: 1, preview: "p", battle: "b", policy_id: "q", out: dir })}\n`);
  if (process.env.ORPHAN_CLOSE === "1") session.stdin.end();
  setInterval(() => undefined, 1000);
} else {
  const play = async (): Promise<number> => {
    for (const end = Date.now() + 1000; Date.now() < end; ) {
      appendFileSync(join(dir, "written"), "x\n");
      await new Promise((resolve) => setTimeout(resolve, 5));
    }
    writeFileSync(join(dir, "finished"), "");
    return 0;
  };
  process.exitCode = await runSession({ input: createInterface({ input: process.stdin }), print: console.log, play });
  await new Promise((resolve) => setTimeout(resolve, 2000)); // a run that takes long to close: an orphan does not wait for it
  process.exit();
}
