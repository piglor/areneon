import { describe, expect, it } from "vitest";
import { settleFaints } from "../src/engine-faints.ts";
import { EngineError } from "../src/engine.ts";

describe("settleFaints", () => {
  it("calls resolveFaints where the engine has it, and never faintMessages beside it", () => {
    const calls: string[] = [];
    settleFaints({ resolveFaints: () => calls.push("resolve"), faintMessages: () => calls.push("messages") });
    expect(calls).toEqual(["resolve"]);
  });

  it("calls faintMessages on an older engine", () => {
    const calls: string[] = [];
    settleFaints({ faintMessages: () => calls.push("messages") });
    expect(calls).toEqual(["messages"]);
  });

  it("refuses a battle with neither", () => {
    expect(() => settleFaints({})).toThrow(EngineError);
  });
});
