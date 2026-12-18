import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { ACTIVE_FORMAT, loadEngine, type NativeProbeCommand } from "@areneon/showdown-bridge";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
export const SERVER = join(ROOT, "packages/native-engine-bridge/python/battle_server.py");
export const FORMAT = ACTIVE_FORMAT;
const PY = process.env.ARENEON_NINJASK_PYTHON;
const DATA = process.env.ARENEON_NINJASK_DATA;
const MODULE = process.env.ARENEON_NINJASK_PYTHONPATH;

/** Whether the built module and a Python 3.12 are given (the `ninjask` CI job requires them; elsewhere the real-engine tests skip). */
export const REQUIRED = process.env.ARENEON_REQUIRE_NINJASK === "1";
/** The interpreter's version as `[major, minor]`, or null when it cannot be run: the module is built for CPython 3.12 (abi3), and an older one fails on an undefined symbol. */
export function pythonVersion(bin: string | undefined): [number, number] | null {
  if (bin === undefined) return null;
  const run = spawnSync(bin, ["-c", "import sys; print(sys.version_info[0], sys.version_info[1])"], { encoding: "utf8" });
  const found = run.status === 0 ? /^(\d+) (\d+)/.exec(run.stdout) : null;
  return found === null ? null : [Number(found[1]), Number(found[2])];
}
const VERSION = pythonVersion(PY);
/** Whether the interpreter is CPython 3.12 or newer. */
export const PYTHON_OK = VERSION !== null && (VERSION[0] > 3 || (VERSION[0] === 3 && VERSION[1] >= 12));
/** The message of a module-required run whose interpreter is too old. */
export const PYTHON_MESSAGE = `ARENEON_NINJASK_PYTHON must be CPython 3.12 or newer (the native module is built for 3.12); got ${VERSION === null ? "no runnable interpreter" : `${VERSION[0]}.${VERSION[1]}`}`;
export const HAVE_NATIVE = PYTHON_OK && PY !== undefined && DATA !== undefined && MODULE !== undefined && existsSync(join(DATA, "format", `${FORMAT}.json`));

export const nativeCommand = (): NativeProbeCommand => ({ bin: PY as string, prefix: [SERVER], dex: join(DATA as string, "format", `${FORMAT}.json`), env: { PYTHONPATH: MODULE as string } });
export const engine = loadEngine();
/** The fork's commit as the gitlink names it (any 40-hex value serves a test that does not read a ledger). */
export const COMMIT = "63b789094ffb77dad98bc726834f3d4751279215";
