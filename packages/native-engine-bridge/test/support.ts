import { existsSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { loadEngine, type NativeProbeCommand } from "@areneon/showdown-bridge";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
export const SERVER = join(ROOT, "packages/native-engine-bridge/python/battle_server.py");
export const FORMAT = "gen9championsvgc2026regmc";
const PY = process.env.ARENEON_NINJASK_PYTHON;
const DATA = process.env.ARENEON_NINJASK_DATA;
const MODULE = process.env.ARENEON_NINJASK_PYTHONPATH;

/** Whether the built module and a Python 3.12 are given (the `ninjask` CI job requires them; elsewhere the real-engine tests skip). */
export const REQUIRED = process.env.ARENEON_REQUIRE_NINJASK === "1";
export const HAVE_NATIVE = PY !== undefined && DATA !== undefined && MODULE !== undefined && existsSync(join(DATA, "format", `${FORMAT}.json`));

export const nativeCommand = (): NativeProbeCommand => ({ bin: PY as string, prefix: [SERVER], dex: join(DATA as string, "format", `${FORMAT}.json`), env: { PYTHONPATH: MODULE as string } });
export const engine = loadEngine();
/** The fork's commit as the gitlink names it (any 40-hex value serves a test that does not read a ledger). */
export const COMMIT = "63b789094ffb77dad98bc726834f3d4751279215";
