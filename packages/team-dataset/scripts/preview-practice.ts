// Plays the Team Preview practice experiment (docs/colab-preview-practice.md):
//   node packages/team-dataset/scripts/preview-practice.ts --design FILE --run-dir DIR --datasets DIR --python FILE --out FILE
//        [--kind practice|labels|queries|matches] [--processes N] [--machine NAME] [--minutes M] [--units U]
// It starts N copies of itself that play, and writes one line per finished unit to --out. Run the same command again to go on.
// Exit code: 0 every game is played, 75 stopped before that (the time is up, or a signal), 1 a failure.
import { fork } from "node:child_process";
import { fileURLToPath } from "node:url";
import { practiceMain, servePractice } from "../src/preview-practice/command.ts";

const args = process.argv.slice(2);
if (process.send === undefined) {
  const child = () => fork(fileURLToPath(import.meta.url), args, { serialization: "advanced", detached: true });
  process.exitCode = await practiceMain(args, { fork: child, log: (text) => console.log(text), onSignal: (stop) => ["SIGTERM", "SIGINT"].forEach((s) => process.on(s, stop)) });
} else {
  process.on("disconnect", () => process.exit()); // the parent is gone
  await servePractice(args, { send: (reply) => process.send?.(reply), on: (event, listener) => process.on(event, listener as never) });
}
