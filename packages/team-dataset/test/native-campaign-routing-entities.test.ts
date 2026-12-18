// The routing entity set against the pinned engine's own form table (ADR-031 erratum E31-1): chains of formes and moves that set
// abilities, on the committed golden table; the composition root joins the bridge's table with the core's `routingEntities`.
import { readFileSync } from "node:fs";
import { routingEntities } from "@areneon/differential/battle";
import { ACTIVE_FORMAT, exportFormTable, GOLDEN_FORMAT, loadEngine, readFormTable } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";

const engine = loadEngine();
const forms = readFormTable(JSON.parse(readFileSync(new URL(`../../../fixtures/showdown/${ACTIVE_FORMAT}/form-table.json`, import.meta.url), "utf8")), { showdown_commit: engine.commit, format_id: GOLDEN_FORMAT });
const team = (species: string, item: string, ability: string, moves: string[] = ["Protect"]) => ({ teams: { p1: [{ name: "", species, item, ability, moves }], p2: [{ name: "", species: "Pikachu", item: "", ability: "Static", moves: ["Protect"] }] } }) as never;

describe("routing entities from the golden form table", () => {
  it("equals a fresh export", () => {
    expect(forms).toEqual(exportFormTable(engine, GOLDEN_FORMAT));
  });
  it("reaches Zygarde-Complete and its Mega with Aura Break from Zygarde or Zygarde-10% with Power Construct and Zygardite", () => {
    for (const species of ["Zygarde", "Zygarde-10%"]) {
      expect(routingEntities(team(species, "Zygardite", "Power Construct"), forms)).toEqual(expect.arrayContaining(["species:zygardecomplete", "species:zygardemega", "ability:aurabreak"]));
    }
    expect(routingEntities(team("Zygarde", "", "Power Construct"), forms)).not.toContain("species:zygardemega");
  });
  it("reaches the ability Simple Beam and Worry Seed set, and Struggle in every game", () => {
    const ids = routingEntities(team("Whimsicott", "", "Prankster", ["Simple Beam", "Worry Seed"]), forms);
    expect(ids).toEqual(expect.arrayContaining(["ability:simple", "ability:insomnia", "move:struggle"]));
    expect(routingEntities(team("Pikachu", "", "Static"), forms)).toContain("move:struggle");
  });
});
