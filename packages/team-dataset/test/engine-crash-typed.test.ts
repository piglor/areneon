// The pinned engine's own internal throw (#1636): the harness types it, so every loop that plays a game (a training generation, a progress
// evaluation) sees an incident of a known class, never an untyped Error. The throw was reached by battle 172218 (unplayable-case.ts) on upstream
// Showdown 7244fe8e; the pinned fork refuses the pass that led to it, so the throw is injected here into the engine's omniscient stream.
import { ACTIVE_FORMAT, EngineCrashError, type Engine, loadEngine, playGame, runBattle } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { scripted, UNPLAYABLE_CHOICES, UNPLAYABLE_SEED, UNPLAYABLE_TEAMS } from "./unplayable-case.ts";

const ENGINE_ERROR = "Choices are done immediately after a request";
const real = loadEngine();
/** The pinned engine whose omniscient stream carries `Choices are done immediately after a request` out after its first chunk. */
const engine: Engine = {
  ...real,
  sim: {
    ...real.sim,
    getPlayerStreams: (battleStream) => {
      const streams = real.sim.getPlayerStreams(battleStream);
      const omniscient = new Proxy(streams.omniscient, {
        get(target, key) {
          if (key === Symbol.asyncIterator) {
            return async function* () {
              for await (const chunk of target) {
                yield chunk;
                throw new Error(ENGINE_ERROR);
              }
            };
          }
          const value = Reflect.get(target, key, target) as unknown;
          return typeof value === "function" ? value.bind(target) : value;
        },
      });
      return { ...streams, omniscient };
    },
  },
};
const options = (over: { p2?: ReturnType<typeof scripted> | (() => never); engine?: Engine } = {}) => ({
  engine: over.engine ?? engine,
  formatId: ACTIVE_FORMAT,
  seed: UNPLAYABLE_SEED,
  teams: UNPLAYABLE_TEAMS,
  actors: { p1: scripted(UNPLAYABLE_CHOICES.p1), p2: over.p2 ?? scripted(UNPLAYABLE_CHOICES.p2) },
  maxTurns: 100,
});

describe("the engine's own throw in a game", () => {
  it("is a typed EngineCrashError from runBattle, with the engine's message kept whole and no record", async () => {
    const error = await runBattle(options()).then(() => undefined, (e: unknown) => e);
    expect(error).toBeInstanceOf(EngineCrashError);
    expect((error as Error).message).toBe(ENGINE_ERROR);
    expect((error as Error).cause).toBeInstanceOf(Error);
  }, 120_000);
  it("is an incident of class engine_crash from playGame, and no game record", async () => {
    const played = await playGame(options());
    expect(played.record).toBeNull();
    expect(played.outcome).toEqual({ kind: "incident", incident: "engine_crash", message: expect.stringContaining(ENGINE_ERROR) });
  }, 120_000);
  it("is not what an actor's own failure is (negative control)", async () => {
    const boom = (): never => {
      throw new Error("an actor broke");
    };
    const played = await playGame(options({ p2: boom, engine: real }));
    expect(played.outcome).toMatchObject({ kind: "incident", incident: "unclassified" });
  }, 120_000);
});
