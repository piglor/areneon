// The `--features-config` file of the native inference service: what its workers build the damage feature rows with, for one run config.
// The files are named relative to the repository root with the SHA-256 of their bytes (a worker refuses other bytes); the format export and
// the two services (the pinned probe with whole replies, the validator) are this machine's.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { type Engine, featureSetup, NATIVE_LEDGER_SUFFIX, NATIVE_PROBE_FORMAT, PINNED_NINJASK_COMMIT, type TrainingRunConfig } from "@areneon/showdown-bridge";
import { REPO_ROOT } from "./fixtures.ts";
import { readProbeLedger } from "./native-probe-route.ts";

export class NativeFeaturesConfigError extends Error {
  override name = "NativeFeaturesConfigError";
}

const FILES = ["ledger", "form_table", "mechanics"] as const;

interface Service {
  program: string;
  args: string[];
}

export interface NativeFeaturesConfig {
  /** The probe ledger the run names: what it admits is answered in the worker, everything else by the pinned probe. */
  ledger: string;
  form_table: string;
  mechanics: string;
  sha256: Record<(typeof FILES)[number], string>;
  probe_commit: string;
  showdown_commit: string;
  /** The closed format's export: every query names the closed format, in open-sheet games too. */
  probe_dex: string;
  pinned: Service;
  legality: Service;
  /** How many pinned probe processes each worker may start (operational: it changes no answer). */
  pinned_processes: number;
}

/** The run's native probe entry (`generation.backends`), when it has one. */
export const probeBackendOf = (config: TrainingRunConfig) => config.generation.backends?.find((entry) => entry.kind === "probe-native");

/** The committed probe ledger of the live pins with this admission hash: its name carries the hash's first twelve digits. */
export const probeLedgerPath = (format: string, admissionHash: string): string => `config/backends/${format}.native-probe.admission.${NATIVE_LEDGER_SUFFIX}-${admissionHash.slice(0, 12)}.jsonl`;

/**
 * The features configuration of `config`, whose rows a worker builds. `ninjaskData` is the directory of the fork's format exports. Refused:
 * a run without the `candidate_features` option; one whose set this checkout computes another hash for; one that does not name its probe
 * ledger, or names one that is not committed or not of the live pins.
 */
export function nativeFeaturesConfig(engine: Engine, config: TrainingRunConfig, ninjaskData: string, pinnedProcesses = 1): NativeFeaturesConfig {
  const { format_id } = config;
  if (featureSetup(engine, config) === undefined) throw new NativeFeaturesConfigError("the run's encoder does not read candidate_features: its service takes no --features-config");
  const entry = probeBackendOf(config);
  if (entry === undefined) throw new NativeFeaturesConfigError("the run names no native probe ledger (a probe-native entry of generation.backends)");
  const paths = { ledger: probeLedgerPath(format_id, entry.admission_hash), form_table: `fixtures/showdown/${format_id}/form-table.json`, mechanics: `config/mechanics/${format_id}.json` };
  let bytes: Buffer[];
  try {
    bytes = FILES.map((file) => readFileSync(join(REPO_ROOT, paths[file])));
  } catch {
    throw new NativeFeaturesConfigError("the probe ledger the run names is not a committed ledger of the live pins");
  }
  try {
    readProbeLedger((bytes[0] as Buffer).toString("utf8"), engine, { backend_format: NATIVE_PROBE_FORMAT, backend_commit: PINNED_NINJASK_COMMIT }, { admission_hash: entry.admission_hash });
  } catch (error) {
    throw new NativeFeaturesConfigError(`the probe ledger the run names: ${(error as Error).message.split("\n")[0]}`);
  }
  if (entry.backend_format !== NATIVE_PROBE_FORMAT || entry.backend_commit !== PINNED_NINJASK_COMMIT) throw new NativeFeaturesConfigError("the run names another native probe than the live one");
  if (!Number.isInteger(pinnedProcesses) || pinnedProcesses < 1 || pinnedProcesses > 16) throw new NativeFeaturesConfigError("a worker starts from 1 to 16 pinned probe processes");
  const service = (script: string, ...more: string[]): Service => ({ program: process.execPath, args: [join(REPO_ROOT, "packages/showdown-bridge/scripts", script), ...more] });
  return {
    ...paths,
    sha256: Object.fromEntries(FILES.map((file, i) => [file, createHash("sha256").update(bytes[i] as Buffer).digest("hex")])) as NativeFeaturesConfig["sha256"],
    probe_commit: PINNED_NINJASK_COMMIT,
    showdown_commit: engine.commit,
    probe_dex: join(ninjaskData, "format", `${format_id}.json`),
    pinned: service("probe-service.ts", "--whole"),
    legality: service("legality-service.ts"),
    pinned_processes: pinnedProcesses,
  };
}

/**
 * Whether the service of a native wave builds the rows of the run's feature set with the probe ledger the run names. `command` is the
 * service command of a wave of Rust workers, undefined for a wave on another host (none builds feature rows). Throws the rule that is
 * broken; a run without a feature set passes. The file is held to what this checkout makes for the config in everything a row or a route
 * depends on.
 */
export function checkFeaturesServed(engine: Engine, config: TrainingRunConfig, command: readonly string[] | undefined): void {
  if (config.model.encoder.options?.candidate_features === undefined) return;
  if (command === undefined) throw new NativeFeaturesConfigError("the run reads candidate_features, which only a native wave of Rust workers (--native-workers) builds natively");
  const at = command.indexOf("--features-config");
  const file = at < 0 ? command.find((arg) => arg.startsWith("--features-config="))?.slice("--features-config=".length) : command[at + 1];
  if (file === undefined) throw new NativeFeaturesConfigError("the run reads candidate_features: its service command needs --features-config");
  let given: Partial<NativeFeaturesConfig>;
  try {
    given = JSON.parse(readFileSync(file, "utf8")) as Partial<NativeFeaturesConfig>;
  } catch {
    throw new NativeFeaturesConfigError("the --features-config file cannot be read");
  }
  const { sha256, probe_commit, showdown_commit } = nativeFeaturesConfig(engine, config, "");
  const same = FILES.every((name) => given.sha256?.[name] === sha256[name]) && given.probe_commit === probe_commit && given.showdown_commit === showdown_commit;
  if (!same) throw new NativeFeaturesConfigError("the --features-config file was written for another run config or checkout: write it again");
}
