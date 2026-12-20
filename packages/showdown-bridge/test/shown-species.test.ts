// The species the pinned engine announces each species as (#1757): the committed tables equal a fresh export of the engine's own
// details method, and the export refuses an engine whose details name no species.
import { readFileSync } from "node:fs";
import { readShownSpecies, shownSpecies, shownSpeciesPath } from "@areneon/public-state";
import { describe, expect, it } from "vitest";
import { type Engine, EngineError, loadEngine } from "../src/engine.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { exportShownSpecies } from "../src/shown-species.ts";

const engine = loadEngine();
// The formats whose belief views read a committed table: the active regulation and the history one beside it.
const FORMATS = [GOLDEN_FORMAT, "gen9championsvgc2026regmc"];

describe("the shown-species tables of the pinned engine", () => {
  it.each(FORMATS)("%s: the committed table equals a fresh export byte for byte", (format) => {
    const fresh = exportShownSpecies(engine, format);
    expect(`${JSON.stringify(fresh, null, 2)}\n`).toBe(readFileSync(shownSpeciesPath(format), "utf8"));
    expect(readShownSpecies(JSON.parse(readFileSync(shownSpeciesPath(format), "utf8")))).toEqual(fresh);
    expect(shownSpecies(format)).toEqual(fresh.shown_as);
  });

  it("names the hidden forme of the active format's roster as the species the engine announces (Greninja-Bond as Greninja)", () => {
    const table = shownSpecies(GOLDEN_FORMAT);
    expect(table.greninjabond).toBe("greninja");
    // A Mega forme or a regional forme is announced as itself: only the engine's hidden formes are listed.
    expect(table.greninjamega).toBeUndefined();
    expect(Object.entries(table).every(([id, shown]) => id !== shown)).toBe(true);
  });

  it("refuses an unknown format", () => {
    expect(() => exportShownSpecies(engine, "gen9nothing")).toThrow(EngineError);
  });

  it("refuses an engine whose details name no species of the mod", () => {
    const doctored = { ...engine, sim: { ...engine.sim, Pokemon: { prototype: { getUpdatedDetails: () => "Nothing At All, L50" } } } } as unknown as Engine;
    expect(() => exportShownSpecies(doctored, GOLDEN_FORMAT)).toThrow("the engine's details name no species of the mod");
  });
});
