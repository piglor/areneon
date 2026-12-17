// What a window of generations (plan format `mc-window/4`) needs from the host beyond the checkout and the run: the pinned engine's build, the native engine's
// build (the probe binary and its format export), the wave worker's identity (its hash and the fork commit it was built for, recorded in the journal line) and a
// visible GPU. The facts are read by `mc-window.ts preconditions` (files and two probes, `git rev-parse` in the engine checkout and `nvidia-smi`); the checks are pure.
import { ACTIVE_FORMAT } from "@areneon/showdown-bridge";
import { accessSync, constants, readFileSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { createHash } from "node:crypto";
import type { Check, WindowPlan } from "./mc-window.ts";

export interface HostFacts {
  /** The engine checkout: whether `dist/sim/index.js` (what `make showdown` builds) is there, and its `git rev-parse HEAD` (null when unreadable) and whether `git status --porcelain` there is empty. */
  engine: { built: boolean; head: string | null; clean: boolean };
  /** The native engine's install (`--module-root`): the probe binary is an executable file, and the format export it reads is there. */
  ninjask: { probe_ready: boolean; format_export: boolean };
  /** The wave worker beside the extension: the SHA-256 of its bytes and the fork commit its `build.json` names; null when it cannot be read. */
  worker: { sha256: string; fork_commit: string | null } | null;
  /** The GPU names `nvidia-smi` lists; null when it fails or lists none. */
  gpus: string[] | null;
}

/** The native engine's format export the wave host reads (`--dex`). */
export const FORMAT_EXPORT = `data/format/${ACTIVE_FORMAT}.json`;

const isFile = (path: string, mode: number): boolean => {
  try {
    accessSync(path, mode);
    return statSync(path).isFile();
  } catch {
    return false;
  }
};

/** Reads the host's facts: `run` is the CLI's command runner (a program's exit code and stdout). */
export function readHostFacts(input: { showdownRoot: string; moduleRoot: string; extensionDir: string; run: (command: string, args: readonly string[]) => { code: number; stdout: string } }): HostFacts {
  const install = dirname(input.extensionDir);
  const worker = ((): HostFacts["worker"] => {
    try {
      const sha256 = createHash("sha256").update(readFileSync(join(install, "bin", "areneon-wave-worker"))).digest("hex");
      const build = (JSON.parse(readFileSync(join(install, "build.json"), "utf8")) as { fork_commit?: unknown }).fork_commit;
      return { sha256, fork_commit: typeof build === "string" ? build : null };
    } catch {
      return null;
    }
  })();
  const head = input.run("git", ["-C", input.showdownRoot, "rev-parse", "HEAD"]);
  const status = input.run("git", ["-C", input.showdownRoot, "status", "--porcelain"]);
  const smi = input.run("nvidia-smi", ["--query-gpu=name", "--format=csv,noheader"]);
  const gpus = smi.code === 0 ? smi.stdout.split("\n").map((line) => line.trim()).filter((line) => line !== "") : [];
  return {
    engine: { built: isFile(join(input.showdownRoot, "dist", "sim", "index.js"), constants.R_OK), head: head.code === 0 && head.stdout.trim() !== "" ? head.stdout.trim() : null, clean: status.code === 0 && status.stdout.trim() === "" },
    ninjask: { probe_ready: isFile(join(input.moduleRoot, "target", "release", "ninjask-probe"), constants.X_OK), format_export: isFile(join(input.moduleRoot, FORMAT_EXPORT), constants.R_OK) },
    worker,
    gpus: gpus.length > 0 ? gpus : null,
  };
}

const pass = (name: string, detail: string): Check => ({ name, ok: true, detail });
const fail = (name: string, detail: string): Check => ({ name, ok: false, detail });

/** The host's checks, in the runbook's order. The worker record is asked for only when the plan plays through Rust workers. */
export function hostChecks(plan: WindowPlan, pinned: { showdown: string }, host: HostFacts | undefined): Check[] {
  if (host === undefined) return [fail("host", "the host's facts were not read")];
  const { engine, ninjask, worker, gpus } = host;
  const checks: Check[] = [];
  checks.push(
    !engine.built
      ? fail("engine build", "the pinned Showdown is not built (run `make showdown`; dist/sim/index.js is missing from the engine checkout)")
      : engine.head === null
        ? fail("engine build", "the engine checkout's commit cannot be read")
        : engine.head !== pinned.showdown
          ? fail("engine build", `the engine checkout is at ${engine.head.slice(0, 8)}, not the pinned ${pinned.showdown.slice(0, 8)} (run \`git submodule update --init vendor/pokemon-showdown\` and \`make showdown\`)`)
          : !engine.clean
            ? fail("engine build", "the engine checkout has uncommitted changes (or its status cannot be read): the pinned Showdown must be clean")
            : pass("engine build", `Showdown ${pinned.showdown.slice(0, 8)} is checked out clean and built`),
  );
  checks.push(
    !ninjask.probe_ready
      ? fail("ninjask build", "target/release/ninjask-probe is not an executable file under the native module root (scripts/fetch-native-module.sh installs it)")
      : !ninjask.format_export
        ? fail("ninjask build", `${FORMAT_EXPORT} is missing under the native module root`)
        : pass("ninjask build", "the native probe and its format export are installed"),
  );
  if (plan.native_workers > 0) {
    checks.push(
      worker === null
        ? fail("wave worker record", "areneon-wave-worker cannot be hashed (it is missing or unreadable beside the wave host's extension)")
        : worker.fork_commit === null
          ? fail("wave worker record", "the worker's build.json names no fork commit: its identity cannot be recorded")
          : pass("wave worker record", `areneon-wave-worker sha256 ${worker.sha256.slice(0, 16)}, fork commit ${worker.fork_commit.slice(0, 8)}`),
    );
  }
  checks.push(gpus === null ? fail("GPU", "nvidia-smi lists no GPU (the native arm's policy runs on one)") : pass("GPU", `${gpus.length} visible: ${gpus.join(", ")}`));
  return checks;
}
