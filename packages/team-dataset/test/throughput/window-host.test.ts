// The host's checks of a window of generations, over facts given directly (the collector's reads are in mc-window-cli.test.ts).
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { readWindowPlan } from "../../src/throughput/mc-window.ts";
import { type HostFacts, hostChecks } from "../../src/throughput/window-host.ts";

const repo = new URL("../../../../", import.meta.url).pathname;
const plan = readWindowPlan(readFileSync(join(repo, "config/throughput/mc-window-generations.json"), "utf8"));
const pinned = { showdown: "27c735b68cf257c2c0c2d369c098d6a35ce7bdfa" };
const good: HostFacts = { engine: { built: true, head: pinned.showdown, clean: true }, ninjask: { probe_ready: true, format_export: true }, worker: { sha256: "ab".repeat(32), fork_commit: "c".repeat(40) }, gpus: ["GPU"] };
const failed = (host: HostFacts | undefined, p = plan): string[] => hostChecks(p, pinned, host).filter((c) => !c.ok).map((c) => c.name);

describe("the host's checks", () => {
  it("pass for a built engine at the pin, the native build, a hashed worker and a visible GPU", () => {
    expect(failed(good)).toEqual([]);
    expect(hostChecks(plan, pinned, good).map((c) => c.name)).toEqual(["engine build", "ninjask build", "wave worker record", "GPU"]);
  });
  it("refuse facts that were never read", () => {
    expect(failed(undefined)).toEqual(["host"]);
  });
  it("say when the engine's commit cannot be read, and when the worker's build record names no fork commit", () => {
    expect(failed({ ...good, engine: { built: true, head: null, clean: true } })).toEqual(["engine build"]);
    const unnamed = hostChecks(plan, pinned, { ...good, worker: { sha256: "ab".repeat(32), fork_commit: null } });
    expect(unnamed.find((c) => c.name === "wave worker record")).toMatchObject({ ok: false, detail: expect.stringContaining("names no fork commit") });
    expect(failed({ ...good, engine: { built: true, head: pinned.showdown, clean: false } })).toEqual(["engine build"]);
  });
  it("ask for no worker record when the plan plays through the in-process host", () => {
    expect(hostChecks({ ...plan, native_workers: 0 }, pinned, { ...good, worker: null }).map((c) => c.name)).toEqual(["engine build", "ninjask build", "GPU"]);
  });
});
