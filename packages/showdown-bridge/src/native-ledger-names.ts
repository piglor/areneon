import { PINNED_SHOWDOWN_COMMIT } from "./engine.ts";
import { PINNED_NINJASK_COMMIT } from "./ninjask-pin.ts";

/**
 * The suffix of the native ledgers of the live pins: the Showdown commit first, then the fork's, eight hex digits each. A ledger binds
 * both pins and the readers refuse another, so every ledger of the live pins is committed under this suffix and a pin bump moves the
 * name with it (the ledgers are then rebuilt at the new pins; the files of the pins before stay beside them as history).
 */
export const NATIVE_LEDGER_SUFFIX = `${PINNED_SHOWDOWN_COMMIT.slice(0, 8)}-${PINNED_NINJASK_COMMIT.slice(0, 8)}`;

/**
 * The first twelve hex digits of the admission hash of the live native-battle ledger, when it is not the first one built at the live
 * pins: a ledger rebuilt at the same pins (a larger corpus) is committed beside the first under `<suffix>-<hash12>`, and the first stays
 * unchanged. Empty: the battle files carry the pins' suffix alone. A pin bump empties it.
 */
export const NATIVE_BATTLE_LEDGER = "c661b677a5db";

/** The suffix of a native-battle routing form and report at the live pins: the pins' suffix, then the ledger's hash prefix when there is one. */
export const battleLedgerSuffix = (hash12: string): string => (hash12 === "" ? NATIVE_LEDGER_SUFFIX : `${NATIVE_LEDGER_SUFFIX}-${hash12}`);

/** The suffix of the live native-battle routing form and report. */
export const NATIVE_BATTLE_LEDGER_SUFFIX = battleLedgerSuffix(NATIVE_BATTLE_LEDGER);

/**
 * The first twelve hex digits of the admission hash of the live probe ledger for the damage features: its fresh corpus holds the queries
 * of `probe-damage/2` alone, which are those of `probe-damage/1` and more. It stands beside the probe ledger of every query kind and
 * admits no `move_outcome`. A pin bump needs a new one.
 */
export const NATIVE_DAMAGE_LEDGER = "71491115a060";

/** The suffix of the damage features' probe ledger and report. */
export const NATIVE_DAMAGE_LEDGER_SUFFIX = `${NATIVE_LEDGER_SUFFIX}-${NATIVE_DAMAGE_LEDGER}`;

/** The suffix of the damage kernel's ledger and effects record: it binds no fork, only the Showdown commit. */
export const KERNEL_LEDGER_SUFFIX = PINNED_SHOWDOWN_COMMIT.slice(0, 8);

const NATIVE_LEDGER_FILES = {
  "probe-ledger": ["native-probe.admission", "jsonl"],
  "probe-report": ["native-probe.admission-report", "json"],
  "damage-ledger": ["native-probe.admission", "jsonl"],
  "damage-report": ["native-probe.admission-report", "json"],
  "battle-form": ["native-battle.routing", "jsonl"],
  "battle-report": ["native-battle.admission-report", "json"],
} as const;

export type NativeLedgerFile = keyof typeof NATIVE_LEDGER_FILES;

/** The repository path of a native ledger file of the live pins: `config/backends/<format>.<name>.<suffix>.<ext>` (the battle files take `NATIVE_BATTLE_LEDGER_SUFFIX`, the damage features' `NATIVE_DAMAGE_LEDGER_SUFFIX`). */
export function nativeLedgerPath(format: string, file: NativeLedgerFile): string {
  const [name, extension] = NATIVE_LEDGER_FILES[file];
  const suffix = file.startsWith("battle-") ? NATIVE_BATTLE_LEDGER_SUFFIX : file.startsWith("damage-") ? NATIVE_DAMAGE_LEDGER_SUFFIX : NATIVE_LEDGER_SUFFIX;
  return `config/backends/${format}.${name}.${suffix}.${extension}`;
}
