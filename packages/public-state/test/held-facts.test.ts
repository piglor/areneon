import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { createHeldFacts, HELD_FACTS_CORRECTED, HELD_FACTS_FORMAT, HeldFactsError, type HeldFacts } from "../src/held-facts.ts";
import { fixtures, openFixtures, readJson, ROOT } from "./support.ts";

type Foes = (Partial<HeldFacts> & { name: string })[];
interface Cases {
  format: string;
  corrected_format: string;
  mega_abilities: Record<string, string>;
  absent: Omit<HeldFacts, "name">;
  cases: { id: string; says: string; player: string; steps: { lines: string[]; foes: Foes; foes_3?: Foes }[] }[];
}
const file = readJson(join(ROOT, "fixtures", "held-facts", "cases.json")) as Cases;
const data = { mega_abilities: file.mega_abilities };

describe("held facts: the shared cases", () => {
  it("are of these formats, and the first is the default", () => {
    expect([file.format, file.corrected_format]).toEqual([HELD_FACTS_FORMAT, HELD_FACTS_CORRECTED]);
    const lines = file.cases.find((one) => one.id === "illusion-beside-the-one-shown")!.steps.flatMap((step) => step.lines);
    const [plain, first, corrected] = [createHeldFacts("p1", data), createHeldFacts("p1", data, HELD_FACTS_FORMAT), createHeldFacts("p1", data, HELD_FACTS_CORRECTED)];
    for (const line of lines) for (const tracker of [plain, first, corrected]) tracker.feed(line);
    expect(plain.snapshot()).toEqual(first.snapshot());
    expect(plain.snapshot()).not.toEqual(corrected.snapshot());
  });

  it.each(([HELD_FACTS_FORMAT, HELD_FACTS_CORRECTED] as const).flatMap((format) => file.cases.map((one) => [format, one.id, one] as const)))("%s %s", (format, _, one) => {
    const tracker = createHeldFacts(one.player, data, format);
    for (const [k, step] of one.steps.entries()) {
      for (const line of step.lines) tracker.feed(line);
      expect(tracker.snapshot(), `${one.says} (step ${k + 1})`).toEqual(((format === HELD_FACTS_CORRECTED ? step.foes_3 : undefined) ?? step.foes).map((foe) => ({ ...file.absent, ...foe })));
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

describe("held facts: the corrected format on committed battles", () => {
  const after = (player: string, lines: readonly string[], format: typeof HELD_FACTS_FORMAT | typeof HELD_FACTS_CORRECTED): HeldFacts[][] => {
    const tracker = createHeldFacts(player, data, format);
    return lines.map((line) => (tracker.feed(line), tracker.snapshot()));
  };
  const b50 = readJson(join(ROOT, "fixtures", "showdown", "gen9championsvgc2026regmc", "search-fidelity", "b50.json")).channels.p1.lines as string[];

  it("gives the same facts after every line of a channel in which no disguise ends", () => {
    const quiet = [...fixtures(), ...openFixtures()].filter(({ lines }) => !lines.some((line) => line.startsWith("|replace|")));
    expect(quiet.length).toBeGreaterThan(100);
    for (const { id, player, lines } of quiet) expect(after(player, lines, HELD_FACTS_CORRECTED), id).toEqual(after(player, lines, HELD_FACTS_FORMAT));
    // The comparison sees a difference where a disguise ends beside the Pokemon it copies.
    expect(after("p1", b50, HELD_FACTS_CORRECTED)).not.toEqual(after("p1", b50, HELD_FACTS_FORMAT));
  });

  it("knows the ability and the moves that the real Pokemon showed after its disguise was gone (b50)", () => {
    const scrafty = (format: typeof HELD_FACTS_FORMAT | typeof HELD_FACTS_CORRECTED) => after("p1", b50, format).at(-1)!.filter((one) => one.name === "Scrafty");
    expect(scrafty(HELD_FACTS_FORMAT)).toMatchObject([{ own_ability: null, own_moves: [] }]);
    expect(scrafty(HELD_FACTS_CORRECTED)).toMatchObject([{ own_ability: "moxie", own_moves: ["counter", "foulplay", "facade", "doubleedge"] }]);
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
