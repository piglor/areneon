import { basename } from "node:path";
import { readdirSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { committedBattles } from "../src/battle-trace-corpus.ts";
import { recordBattleTrace } from "../src/battle-trace.ts";
import { loadEngine } from "../src/engine.ts";
import { loadScriptedCorpus, SCRIPTED_DIR, scriptedActor, ScriptEndedError } from "../src/scripted-corpus.ts";

const engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
const files = loadScriptedCorpus();

describe("the scripted battles", () => {
  it("are synthetic, named by their files, and only given by name", () => {
    expect(files.length).toBeGreaterThan(0);
    expect(files.map((f) => `${f.id}.json`)).toEqual(readdirSync(SCRIPTED_DIR).map((f) => basename(f)).sort());
    expect(files.every((f) => f.data_class === "synthetic")).toBe(true);
    expect(committedBattles(["scripted"]).map((b) => b.spec.battle_id)).toEqual(files.map((f) => `scripted/${f.id}`));
    expect(committedBattles().some((b) => b.corpus === "scripted")).toBe(false);
  });

  it.each(files.map((f, i) => [f.id, f, i] as const))("%s plays its whole script and prints the interaction it was written for", async (_id, file, i) => {
    const { trace } = await recordBattleTrace(engine, (committedBattles(["scripted"])[i] as ReturnType<typeof committedBattles>[number]).spec);
    const played = trace.steps.flatMap((s) => s.actions).filter((a) => a.kind === "choice");
    for (const seat of ["p1", "p2"] as const) expect(played.filter((a) => a.seat === seat).map((a) => a.choice)).toEqual(file.choices[seat]);
    const lines = trace.steps.flatMap((s) => s.channels.p1);
    const at = lines.findIndex((_, k) => file.shows.every((line, j) => lines[k + j] === line));
    expect(at, "the lines are not in the battle one after the other").toBeGreaterThanOrEqual(0);
  });

  it("an actor gives its choices in order and refuses to go on past its script", () => {
    const actor = scriptedActor(["team 1234", "move 1"]);
    const ask = (): unknown => actor({ player: "p1" } as never, {} as never);
    expect([ask(), ask()]).toEqual(["team 1234", "move 1"]);
    expect(ask).toThrow(ScriptEndedError);
    expect(ask).toThrow("the script has 2 choices");
  });
});
