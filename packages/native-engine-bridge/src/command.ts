// How the native battle server is started (the one definition both commands and the tests use): the interpreter, the server script, the
// format export and a MINIMAL environment, in which RAYON_NUM_THREADS is ALWAYS set. The engine's batch runs on a rayon pool that
// spins when it is given every core: measured, a default pool costs 20 times the CPU of one thread for the same games (#1533), so
// "no setting" is not a state a run can be in.
import { join } from "node:path";
import type { NativeProbeCommand } from "@areneon/showdown-bridge";

export class NativeCommandError extends Error {
  override name = "NativeCommandError";
}

/** The threads of the engine's pool unless a run says otherwise: one. */
export const DEFAULT_NATIVE_THREADS = 1;

export interface NativeServerInput {
  repoRoot: string;
  /** The Python 3.12 interpreter the module was built for. */
  python: string;
  /** The directory `make ninjask` assembled the Python package in (`PYTHONPATH`). */
  module: string;
  /** The directory of the format exports (`make ninjask` writes `<data>/format/<format>.json`). */
  data: string;
  format: string;
  /** Threads of the engine's pool; default `DEFAULT_NATIVE_THREADS`. */
  threads?: number | undefined;
}

export function nativeServerCommand(input: NativeServerInput): NativeProbeCommand {
  const threads = input.threads ?? DEFAULT_NATIVE_THREADS;
  if (!Number.isSafeInteger(threads) || threads < 1) throw new NativeCommandError("the engine's thread count is an integer of at least 1");
  return {
    bin: input.python,
    prefix: [join(input.repoRoot, "packages/native-engine-bridge/python/battle_server.py")],
    dex: join(input.data, "format", `${input.format}.json`),
    env: { PYTHONPATH: input.module, RAYON_NUM_THREADS: String(threads) },
  };
}
