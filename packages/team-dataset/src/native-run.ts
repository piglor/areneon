// The native generation runner of the Python driver (ADR-032 section 7, N7 S7f): reads the driver's standing (the ledger in force, the routing
// policy, the run's event log, the committed generations' native entities), resumes it, plays the generation through `playNativeGeneration`
// on the real native engine and hands back the summary the driver stages and records. It appends to no log and writes nothing but the
// generation's own files: the events are the driver's, under the run lock.
//
// The native engine is the Ninjask module the `native-module.yml` artifact provides (`scripts/fetch-native-module.sh`); its interpreter,
// package and data directories are named by ARENEON_NINJASK_PYTHON, ARENEON_NINJASK_PYTHONPATH and ARENEON_NINJASK_DATA (as the CI job and
// the campaign set them). The tensor audit's encoder runs in Python and is not wired to this process yet: the audit is off here, and the
// summary says so (`tensor_audit.mode` "off"), until the batched loop (L5) records the digests the writers recompute.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { readBackendAdmission } from "@areneon/differential";
import { readInteractionClasses } from "@areneon/differential/battle";
import { nativeServerCommand, resumeStanding, type ResumeInput } from "@areneon/native-engine-bridge";
import { type GenerationOptions, type NativeGenerationRunner, readFormTable } from "@areneon/showdown-bridge";
import { applyLedgerDelta, type LedgerDelta } from "./native-ledger-delta.ts";
import { playNativeGeneration } from "./native-generation.ts";
import { nativeHost } from "./native-host.ts";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));

export class NativeRunError extends Error {
  override name = "NativeRunError";
}

const need = (name: string): string => {
  const value = process.env[name];
  if (value === undefined || value === "") throw new NativeRunError(`${name} names the built native module and is not set`);
  return value;
};

/** Wall-clock seconds, the generation's event clock. */
export const nowSeconds = (): number => Math.floor(Date.now() / 1000);

/**
 * The native generation runner. `probe_batch` is the batched mechanics call of the candidate features' seam (default: the pinned engine's own
 * probe, inline); a native probe router plugs in here (a later slice), never changing an answer.
 */
export const nativeRunnerWith = (ports: { probe_batch?: NonNullable<GenerationOptions["probe_batch"]> } = {}): NativeGenerationRunner => async (context) => {
  const { engine, config, generation, out } = context;
  const backend = (config.generation.backends ?? [])[0];
  if (backend === undefined) throw new NativeRunError("the run config declares no native battle backend");
  const state = context.state as ResumeInput & { last_committed: number; ledger_delta?: LedgerDelta | null; writers?: number; threads?: number };
  const root = readBackendAdmission(state.ledger, { showdown_commit: engine.commit });
  // The ledger in force: the root with the run-time revocations the driver kept (the log holds only their hash, which resumeStanding checks).
  const ledger = state.ledger_delta === undefined || state.ledger_delta === null ? root : applyLedgerDelta(root, state.ledger_delta);
  const standing = resumeStanding({ ...state, ledger });
  const forms = readFormTable(JSON.parse(readFileSync(join(ROOT, "fixtures/showdown", config.format_id, "form-table.json"), "utf8")), { showdown_commit: engine.commit, format_id: config.format_id });
  const classes = readInteractionClasses(JSON.parse(readFileSync(join(ROOT, "config/differential/battle-interaction-classes.v1.json"), "utf8")));
  const host = nativeHost({
    engine,
    command: nativeServerCommand({ repoRoot: ROOT, python: need("ARENEON_NINJASK_PYTHON"), module: need("ARENEON_NINJASK_PYTHONPATH"), data: need("ARENEON_NINJASK_DATA"), format: config.format_id, threads: state.threads }),
    backend_commit: backend.backend_commit,
    format_id: config.format_id,
    teams: context.pool.teams,
    max_turns: config.generation.max_turns,
  });
  try {
    const ran = await playNativeGeneration({
      options: {
        engine,
        config,
        generation,
        policy_id: context.policy_id,
        client: context.client,
        pool: context.pool,
        ...(context.features === undefined ? {} : { features: context.features }),
        ...(ports.probe_batch === undefined ? {} : { probe_batch: ports.probe_batch }),
        ...(context.seam?.on_seam_stats === undefined ? {} : { on_seam_stats: context.seam.on_seam_stats }),
      },
      routed_policy_id: context.routed_policy_id,
      out,
      standing,
      root_ledger: root,
      backend: host,
      forms,
      classes,
      writers: state.writers ?? 2,
      now: nowSeconds,
      last_committed: state.last_committed,
    });
    return { training_set_hash: ran.result.training_set_hash, examples: ran.result.set.examples, summary: ran.summary };
  } finally {
    await host.close();
  }
};

export const nativeGenerationRunner: NativeGenerationRunner = nativeRunnerWith();
