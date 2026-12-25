// A play unit as a process, on the stand-in engine of the share tests: it answers the launcher's requests and leaves its share in the exchange as a real one does.
// `UNIT_FAULTS` is a JSON list: what goes wrong in which attempt and share, the n-th time it is given out (default: every time).
import { appendFileSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { runSession } from "../../../showdown-bridge/src/generation-session.ts";
import { playUnitTask, unitTaskOf, type UnitTask } from "../../src/native-unit.ts";
import { client, code_commit, common, digest, pair, root, standIn } from "../native-share-support.ts";

export interface UnitFault {
  attempt?: number;
  share: number;
  n?: number;
  /** `lost`: the process is killed while it plays the share. `silent`: it says it is done and left nothing. `weights`: it served other weights. The others: what its engine does. */
  fault: "lost" | "silent" | "weights" | "crash" | "differs" | "wrong";
}
const environment = JSON.parse(readFileSync(root("fixtures/native-loop/inference-env-in-process.json"), "utf8")) as unknown;
const [kind, log] = process.argv.slice(2) as [string, string];
const faults = JSON.parse(process.env.UNIT_FAULTS ?? "[]") as UnitFault[];

process.exitCode = await runSession({
  input: createInterface({ input: process.stdin }),
  print: console.log,
  play: async (request) => {
    const task = unitTaskOf(JSON.parse(readFileSync(request.native_state as string, "utf8"))) as UnitTask;
    const { attempt, shares } = task.order;
    const fault = faults.find((one) => (one.attempt ?? 1) === attempt && one.share === task.share && (one.n ?? task.n) === task.n)?.fault;
    appendFileSync(log, `${JSON.stringify({ pid: process.pid, kind, attempt, share: task.share, n: task.n, device: process.env.CUDA_VISIBLE_DEVICES })}\n`);
    writeFileSync(join(request.out, "served-weights.json"), fault === "weights" ? "other" : "served");
    if (kind === "native") writeFileSync(join(request.out, "inference-env.json"), JSON.stringify(environment));
    writeFileSync(request.native_summary as string, JSON.stringify({ wave: task.share }));
    if (fault === "silent") return 0;
    const games = [0, 2, 4].filter((game) => game % shares === task.share);
    const backend = standIn(fault === "crash" ? { crash: true } : fault === "differs" ? { differs: games } : fault === "wrong" ? { wrong: games } : {});
    const lost: typeof backend = {
      ...backend,
      async *play(...asked) {
        for await (const one of backend.play(...asked)) {
          yield one;
          process.kill(process.pid, "SIGKILL"); // a game of the share is on the disk
        }
      },
    };
    const { options, standing: _standing, ...rest } = common(fault === "lost" ? lost : backend);
    try {
      await playUnitTask({
        ...rest, options: { ...options, client: client() }, task, pair, code_commit, audit: { digest },
        environment_path: join(request.out, "inference-env.json"), service_environment: () => environment, service_started: () => true, scratch: join(request.out, "replay"), machine: () => environment,
      });
      return 0;
    } catch (error) {
      console.error((error as Error).message);
      return 1;
    }
  },
});
process.exit();
