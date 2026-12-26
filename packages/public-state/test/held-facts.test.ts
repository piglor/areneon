import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { createHeldFacts, HELD_FACTS_FORMAT, HeldFactsError, type HeldFacts } from "../src/held-facts.ts";
import { fixtures, openFixtures, readJson, ROOT } from "./support.ts";

interface Cases {
  format: string;
  mega_abilities: Record<string, string>;
  absent: Omit<HeldFacts, "name">;
  cases: { id: string; says: string; player: string; steps: { lines: string[]; foes: (Partial<HeldFacts> & { name: string })[] }[] }[];
}
const file = readJson(join(ROOT, "fixtures", "held-facts", "cases.json")) as Cases;
const data = { mega_abilities: file.mega_abilities };

describe("held facts: the shared cases", () => {
  it("are of this format", () => {
    expect(file.format).toBe(HELD_FACTS_FORMAT);
  });

  it.each(file.cases.map((one) => [one.id, one] as const))("%s", (_, one) => {
    const tracker = createHeldFacts(one.player, data);
    for (const [k, step] of one.steps.entries()) {
      for (const line of step.lines) tracker.feed(line);
      expect(tracker.snapshot(), `${one.says} (step ${k + 1})`).toEqual(step.foes.map((foe) => ({ ...file.absent, ...foe })));
    }
  });
});

describe("held facts: what the tracker refuses and ignores", () => {
  it("refuses an unknown player and a line of the other player's half", () => {
    expect(() => createHeldFacts("p3", data)).toThrow(HeldFactsError);
    expect(() => createHeldFacts("p1", data).feed("|split|p2")).toThrow(HeldFactsError);
  });

  it("says nothing from lines that place no opposing Pokemon", () => {
    const tracker = createHeldFacts("p1", data);
    for (const line of ["", "|", "|-ability", "|swap|p1a: Persian|1", "|swap|p2: Snorlax|1", "|switch|p2: Snorlax|Snorlax|100/100", "|replace|p2a: Zoroark|Zoroark", "|request|{}", "|-message|item: x"]) tracker.feed(line);
    expect(tracker.snapshot()).toEqual([]);
    tracker.feed("|switch|p2a: Snorlax|Snorlax, L50|100/100");
    tracker.feed("|swap|p2a: Snorlax|1");
    expect(tracker.snapshot()).toMatchObject([{ name: "Snorlax", position: "b" }]);
  });
});

describe("held facts: every committed channel", () => {
  it("are the same for whole and for repeated reading, and never touch the player's own side", () => {
    for (const { id, player, lines } of [...fixtures(), ...openFixtures()]) {
      const [once, stepped] = [createHeldFacts(player, data), createHeldFacts(player, data)];
      for (const line of lines) once.feed(line);
      for (const line of lines) {
        stepped.feed(line);
        stepped.snapshot();
      }
      expect(stepped.snapshot(), id).toEqual(once.snapshot());
      const foe = player === "p1" ? "p2" : "p1";
      const names = new Set(lines.map((line) => new RegExp(`(?:^|\\|)(?:\\[of\\] )?${foe}[a-c]?: ([^|]*)`).exec(line)?.[1]));
      for (const one of once.snapshot()) expect(names.has(one.name), `${id} ${one.name}`).toBe(true);
    }
  });

  it("imports nothing", () => {
    expect(readFileSync(join(ROOT, "packages", "public-state", "src", "held-facts.ts"), "utf8")).not.toMatch(/^\s*import\b|\bimport\(|\brequire\(/m);
  });
});
