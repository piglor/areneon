import { PINNED_SHOWDOWN_COMMIT } from "./engine.ts";
import { PINNED_NINJASK_COMMIT } from "./ninjask-pin.ts";

/**
 * The suffix of the native ledgers of the live pins: the Showdown commit first, then the fork's, eight hex digits each. A ledger binds
 * both pins and the readers refuse another, so every ledger of the live pins is committed under this suffix and a pin bump moves the
 * name with it (the ledgers are then rebuilt at the new pins; the files of the pins before stay beside them as history).
 */
export const NATIVE_LEDGER_SUFFIX = `${PINNED_SHOWDOWN_COMMIT.slice(0, 8)}-${PINNED_NINJASK_COMMIT.slice(0, 8)}`;

/** The suffix of the damage kernel's ledger and effects record: it binds no fork, only the Showdown commit. */
export const KERNEL_LEDGER_SUFFIX = PINNED_SHOWDOWN_COMMIT.slice(0, 8);

const NATIVE_LEDGER_FILES = {
  "probe-ledger": ["native-probe.admission", "jsonl"],
  "probe-report": ["native-probe.admission-report", "json"],
  "battle-form": ["native-battle.routing", "jsonl"],
  "battle-report": ["native-battle.admission-report", "json"],
} as const;

export type NativeLedgerFile = keyof typeof NATIVE_LEDGER_FILES;

/** The repository path of a native ledger file of the live pins: `config/backends/<format>.<name>.<suffix>.<ext>`. */
export function nativeLedgerPath(format: string, file: NativeLedgerFile): string {
  const [name, extension] = NATIVE_LEDGER_FILES[file];
  return `config/backends/${format}.${name}.${NATIVE_LEDGER_SUFFIX}.${extension}`;
}
