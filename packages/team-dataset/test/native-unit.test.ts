// A play unit leaves a share, or the record that it failed, in the exchange. The native engine is a stand-in (the pinned Showdown).
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { NativeAuditError, type ShareOrder } from "@areneon/showdown-bridge";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { forgetProof, playUnitTask, type UnitInput, type UnitTask, unitTaskOf } from "../src/native-unit.ts";
import { NativeHostFailure } from "../src/native-share.ts";
import { localExchange } from "../src/share-exchange.ts";
import { checkShare } from "../src/share-checks.ts";
import { ShareEnvironmentError } from "../src/share-manifest-writer.ts";
import { root as repository, shareInput, standIn } from "./native-share-support.ts";

const environment = JSON.parse(readFileSync(repository("fixtures/native-loop/inference-env-in-process.json"), "utf8")) as Record<string, unknown>;
let dir: string;
beforeEach(() => {
  forgetProof();
  dir = mkdtempSync(join(tmpdir(), "areneon-unit-"));
});
afterEach(() => rmSync(dir, { recursive: true, force: true }));

interface Asked extends Partial<UnitInput> {
  share?: number;
  order?: Partial<ShareOrder>;
  replay?: number[];
  engine?: Parameters<typeof standIn>[0];
}
/** What a unit is given for one share of two. */
async function unit({ share = 0, order, replay, engine, ...change }: Asked = {}): Promise<{ input: UnitInput; task: UnitTask }> {
  const { order: made, share: asked, dir: _dir, standing, attempt: _attempt, ...rest } = await shareInput(join(dir, "none"), 2, share, standIn(engine), order === undefined ? {} : { order });
  const task: UnitTask = { exchange: join(dir, "exchange"), order: made, share: asked, n: 0, standing: JSON.parse(JSON.stringify(standing)), worker_python: "python3", refused_games: join(dir, "refused-games"), ...(replay === undefined ? {} : { replay }) };
  return { task, input: { ...rest, task, environment_path: join(dir, "inference-env.json"), service_environment: () => environment, service_started: () => true, scratch: join(dir, "scratch"), machine: () => environment, ...change } };
}
const exchange = () => localExchange(join(dir, "exchange"));

describe("a play unit", () => {
  it("plays its share into the exchange, whole and clean", async () => {
    const { input, task } = await unit({ share: 1 });
    writeFileSync(input.environment_path, JSON.stringify(environment));
    await playUnitTask({ ...input, service_environment: () => expect.unreachable("the wave wrote it") });
    const found = exchange().finished(task.order).get(1);
    const { manifest, dir: files } = found as { manifest: { environment: never }; dir: string };
    const { play, run_key, run_config_hash, generation, attempt, pair, plan_hash, games, code_commit } = task.order;
    const own = { run_key, run_config_hash, generation, attempt, pair, plan_hash, games, code_commit, play: { ...play, native_games: [0, 2, 4] } } as never;
    expect(await checkShare(manifest, { order: task.order, own, share: 1, environment: manifest.environment, dir: files })).toEqual(manifest);
    expect(exchange().failures(1)).toEqual([]);
  });

  it("audits its first share in full whatever the order asks for, and the next ones as ordered", async () => {
    const audit = { kind: "sampled", stride: 4 } as const;
    const ordered = async (n: number): Promise<object> => {
      const { input, task } = await unit();
      const asked = { ...task, n, order: { ...task.order, play: { ...task.order.play, audit } as ShareOrder["play"] } };
      await playUnitTask({ ...input, task: asked });
      return JSON.parse(readFileSync(join(exchange().files({ ...asked.order, share: 0, n }), "..", "manifest.json"), "utf8")).play as object;
    };
    expect(await ordered(0)).toHaveProperty("extra_audit");
    expect(await ordered(1)).not.toHaveProperty("extra_audit");
    expect(exchange().finished((await unit()).task.order).size).toBe(1); // the two copies agree
  });

  it.each([
    ["host_failure", { crash: true }, NativeHostFailure],
    ["tensor_difference", { wrong: [0] }, NativeAuditError],
  ] as const)("stores a %s before it ends with it, and no share", async (rule, engine, kind) => {
    const { input, task } = await unit({ engine });
    await expect(playUnitTask(input)).rejects.toThrow(kind);
    expect(exchange().failures(1)).toMatchObject([{ rule, share: 0, attempt: 1 }]);
    expect(exchange().finished(task.order).size).toBe(0);
    expect(existsSync(exchange().files({ ...task.order, share: 0, n: 0 }))).toBe(false);
  });

  it("stores the share with its evidence and the failure when Showdown differs", async () => {
    const { input, task } = await unit({ engine: { differs: true } });
    await playUnitTask(input);
    expect(exchange().failures(1)).toMatchObject([{ rule: "shadow_difference" }]);
    expect(exchange().finished(task.order).get(0)?.manifest).toMatchObject({ play: { shadow: { differing: [0, 2, 4] } } });
  });

  it("stores a failure when it cannot say what it runs on", async () => {
    const { input } = await unit({ service_environment: () => ({ ...environment, r_inv: { result: "failed" } }) });
    await expect(playUnitTask(input)).rejects.toThrow(ShareEnvironmentError);
    expect(exchange().failures(1)).toMatchObject([{ rule: "other" }]);
  });

  it("plays a share on Showdown without an inference service", async () => {
    const { input, task } = await unit({ order: { play: { kind: "showdown" } }, service_environment: () => expect.unreachable("no service runs") });
    await playUnitTask({ ...input, task: { ...task, standing: { ...task.standing, mode: "showdown" } } });
    const { manifest } = exchange().finished(task.order).get(0) as { manifest: { play: object; environment: object } };
    expect(manifest.play).toEqual({ kind: "showdown" });
    expect(manifest.environment).toMatchObject({ device: { kind: "cpu" } });
    expect(manifest.environment).not.toHaveProperty("r_inv");
  });

  it("asks the policy workers' interpreter what the machine is, without the GPU in sight", async () => {
    const python = join(dir, "python");
    writeFileSync(python, `#!/bin/sh\n[ -z "$CUDA_VISIBLE_DEVICES" ] && [ "$*" = "-I -m areneon_ml.native_play.machine" ] && cat <<'END'\n${JSON.stringify(environment)}\nEND\n`, { mode: 0o755 });
    const { input, task } = await unit({ order: { play: { kind: "showdown" } } });
    const { machine: _machine, ...rest } = input;
    await playUnitTask({ ...rest, task: { ...task, worker_python: python } });
    expect(exchange().finished(task.order).size).toBe(1);
  });

  it("replays games for the shadow and leaves no share", async () => {
    const { input, task } = await unit({ replay: [2], order: {} });
    mkdirSync(join(dir, "exchange"));
    await playUnitTask(input);
    const replays = exchange().replays({ ...task.order, share: 0, n: 0 });
    expect(replays?.map(({ evidence, episodes }) => [evidence.game, episodes.length])).toEqual([["game-2", 2]]);
    expect(exchange().finished(task.order).size).toBe(0);
    expect(existsSync(input.scratch)).toBe(false);
  });

  it("stores a host failure when the service of a share without native games is gone", async () => {
    const { input } = await unit({ service_environment: () => undefined });
    await expect(playUnitTask(input)).rejects.toThrow(NativeHostFailure);
    expect(exchange().failures(1)).toMatchObject([{ rule: "host_failure" }]);
  });

  it("stores no host failure for a service that never played: that stops the run", async () => {
    const { input } = await unit({ service_environment: () => undefined, service_started: () => false });
    await expect(playUnitTask(input)).rejects.toThrow("the inference service was gone");
    expect(exchange().failures(1)).toMatchObject([{ rule: "other" }]);
  });

  it.each([
    ["tensor_difference", { wrong: [0] }, NativeAuditError],
    ["host_failure", { crash: true }, NativeHostFailure],
  ] as const)("stores a %s it meets in a replay, although the share was finished before", async (rule, engine, kind) => {
    const good = await unit();
    await playUnitTask(good.input);
    const { input, task } = await unit({ replay: [2], engine });
    await expect(playUnitTask({ ...input, task: { ...task, n: 1 } })).rejects.toThrow(kind);
    expect(exchange().failures(1)).toMatchObject([{ rule, share: 0 }]);
    expect(exchange().replays({ ...task.order, share: 0, n: 1 })).toBeUndefined();
  });

  it("is asked for by the state file alone", () => {
    expect(unitTaskOf({ ledger: {} })).toBeUndefined();
    expect(unitTaskOf({ unit: { share: 1 } })).toEqual({ share: 1 });
  });
});
