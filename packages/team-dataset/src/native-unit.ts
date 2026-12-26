// A play unit: a play process that is given one share of a generation at a time instead of a whole one. The launcher (`native-units.ts`) starts it with the
// flags of the run and names the share in the state file of the request. The unit leaves the share, or the record that it failed, in the exchange.
//
// A failure is stored before the process ends with it. A unit that ends and has stored neither a share nor a failure is lost, and its share is given out again.
import { execFileSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import type { Standing } from "@areneon/native-engine-bridge";
import type { ShareManifest, ShareOrder } from "@areneon/showdown-bridge";
import { NativeHostFailure, type NativeShare, type NativeShareInput, playNativeShare, playShowdownShare, replayShadowGames, shareFailure } from "./native-share.ts";
import { type Copy, localExchange } from "./share-exchange.ts";
import { machineEnvironment, nativeShareManifest, playEnvironment } from "./share-manifest-writer.ts";

/** What a unit is asked to do: field `unit` of the state file. */
export interface UnitTask {
  /** The directory of the exchange. */
  exchange: string;
  order: ShareOrder;
  share: number;
  /** Which time the share is given out (its issue record). */
  n: number;
  /** The run's standing in the attempt. */
  standing: Standing;
  /** The interpreter of the policy workers: it says what this machine is when no inference service does. */
  worker_python: string;
  /** Where the records of refused games go: the generation's own directory, which outlives the share's. */
  refused_games: string;
  /** Replay these games for the shadow, and leave no share. The share is played again for it, so it can fail now although it was finished before. */
  replay?: number[];
}

/** The task a state file carries; undefined for a state that asks for a whole generation. */
export const unitTaskOf = (state: unknown): UnitTask | undefined => (state as { unit?: UnitTask }).unit;

/** Whether this process has finished a native share: its first one is audited in full, as a run's first generation in a new process is. */
const proven = { yet: false };
/** Forgets it: what a process that starts again knows. */
export function forgetProof(): void {
  proven.yet = false;
}

export interface UnitInput extends Omit<NativeShareInput, "order" | "share" | "dir" | "attempt" | "standing"> {
  task: UnitTask;
  /** Where the inference service writes what it runs on when it plays a game, and how to ask it when it played none of this share. */
  environment_path: string;
  service_environment: () => unknown;
  /** Whether that service has shown that it can play; one that never did is a wrong set-up, which stops the run. */
  service_started: () => boolean;
  /** A directory for what is not kept. */
  scratch: string;
  /** Test seam: this machine without a service (default: asked of the task's interpreter). */
  machine?: () => unknown;
}

/** Asks an interpreter what machine it runs on. No GPU is visible to it: games on Showdown are played by policy workers on the processor. */
const machineOf = (python: string): unknown => JSON.parse(execFileSync(python, ["-I", "-m", "areneon_ml.native_play.machine"], { encoding: "utf8", env: { ...process.env, CUDA_VISIBLE_DEVICES: "" } }));

/** A share without a native game asks its service for nothing, so only this shows that the service is gone. */
function ofLiveService(environment: unknown, started: boolean): unknown {
  if (environment === undefined) throw new (started ? NativeHostFailure : Error)("the inference service was gone when the share was finished");
  return environment;
}

export async function playUnitTask(input: UnitInput): Promise<void> {
  const { task, environment_path, service_environment, service_started, scratch, machine = () => machineOf(task.worker_python), ...rest } = input;
  const { order, share, n } = task;
  const exchange = localExchange(task.exchange);
  const copy: Copy = { generation: order.generation, attempt: order.attempt, share, n };
  const share_input: NativeShareInput = { ...rest, order, share, dir: exchange.files(copy), attempt: order.attempt, standing: task.standing, audit: { ...rest.audit, everything: !proven.yet } };
  try {
    if (task.replay !== undefined) {
      exchange.replayed(copy, await replayShadowGames({ ...share_input, dir: scratch, audit: rest.audit }, task.replay));
      return;
    }
    const native = order.play.kind === "native";
    const played = native ? await playNativeShare(share_input) : await playShowdownShare(share_input);
    const environment: ShareManifest["environment"] = native ? playEnvironment(existsSync(environment_path) ? JSON.parse(readFileSync(environment_path, "utf8")) : ofLiveService(service_environment(), service_started())) : machineEnvironment(machine());
    // The share first: a difference is acted on by its evidence.
    exchange.finish(copy, await nativeShareManifest({ order, share, dir: share_input.dir, played, environment }));
    if ("shadow" in played) {
      proven.yet = true;
      const difference = await shareFailure(order, share, { played: played as NativeShare });
      if (difference !== null) exchange.fail(difference);
    }
  } catch (error) {
    const failure = await shareFailure(order, share, { error });
    if (failure !== null) exchange.fail(failure);
    throw error;
  }
}
