// The wave backend's forced-mode verdict (ADR-032 L5a): "equal" when the forced backend replays the trace without a difference, "differs" when it does not,
// and the forced backend is built once and closed with the host. The engine and the comparison are stand-ins: this is the backend's mapping, not the engine.
import type { GamePlan } from "@areneon/showdown-bridge";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { scriptedHost, recordFor, stepsFor } from "./support/fake-wave-host.ts";

const compare = vi.hoisted(() => vi.fn());
vi.mock("@areneon/differential/battle", async (original) => ({ ...(await original<object>()), compareBattles: compare }));
vi.mock("@areneon/showdown-bridge", async (original) => ({ ...(await original<object>()), recordBattleTrace: vi.fn(async () => ({ trace: { battle_id: "game-10" } })), replayActor: vi.fn(() => ({})) }));
import { waveDefaults } from "./support/wave-pool.ts";
const { waveBackend } = await import("../src/native-wave-host.ts");

const CTX = { generation: 1, attempt: 1, ledger_hash: "ledger" };
const entry = { game: 10, seed: `sodium,${"0".repeat(32)}`, teams: { p1: 0, p2: 1 }, opponent: "self", policy_seat: "both", baseline_seed: 0 } as unknown as GamePlan;

const played = async (closeAndWait: () => Promise<void>) => {
  const built = vi.fn(() => ({ closeAndWait }) as never);
  const host = scriptedHost([{ kind: "record", record: recordFor(entry, CTX), steps: stepsFor(entry) }, { kind: "done", games: 1 }]);
  const backend = waveBackend({ host, format_id: "f", ...waveDefaults, max_turns: 100, backend_commit: "c".repeat(40), policy_id: "policy:x", threads: 1, forced: built });
  for await (const _ of backend.play([entry], null as never, CTX)) void _;
  return { backend, built };
};

describe("waveBackend forced", () => {
  beforeEach(() => compare.mockReset());

  it("says equal when the forced backend finds no difference and differs when it finds one, building it once and closing it with the host", async () => {
    const closeAndWait = vi.fn(async () => undefined);
    const { backend, built } = await played(closeAndWait);
    compare.mockReturnValueOnce([{ difference: null }]).mockReturnValueOnce([{ difference: { step: 3 } }]);
    expect(await backend.forced("game-10")).toBe("equal");
    expect(await backend.forced("game-10")).toBe("differs");
    expect(built).toHaveBeenCalledTimes(1);
    await backend.close();
    expect(closeAndWait).toHaveBeenCalledTimes(1);
  });

  it("says differs when the comparison returns no result", async () => {
    const { backend } = await played(async () => undefined);
    compare.mockReturnValueOnce([]);
    expect(await backend.forced("game-10")).toBe("differs");
  });
});
